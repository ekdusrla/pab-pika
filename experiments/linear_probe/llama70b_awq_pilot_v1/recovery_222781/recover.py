"""One explicit alternate-seed retry in an isolated copy of Job 222781's journals."""
import argparse
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from .. import pilot as awq
from ..pilot import atomic_save, lock, termination_handler

PARENT = '1d9a20d6a2acc6d92a3a25b8c4e20d795595a54c0b4455f52f77d6d68668be25'
SOURCE = awq.OUT / PARENT
RECOVERY = awq.OUT.parent / 'llama70b_awq_pilot_recovery_222781'
GATES = (('planner-smoke', '222779'), ('hidden-smoke', '222780'))
PROBLEM = 'EleutherAI/hendrycks_math@21a5633873b6a120296cce3e2df9d5550074f4a3/precalculus/train/692'


def audit(plan):
    import numpy as np

    if plan['fingerprint'] != PARENT or awq.verify(awq.read(SOURCE / 'plan.json')) != plan:
        raise ValueError('Expected the exact Job 222781 plan')
    data = awq.validate_data(awq.read(awq.base.DATA))
    rows = data['splits']['train'] + data['splits']['validation']
    if [len(data['splits'][s]) for s in ('train', 'validation')] != [24, 6]:
        raise ValueError('Unexpected frozen split counts')
    paths = [SOURCE / 'plan.json']
    for phase, job in GATES:
        awq.qualification(SOURCE, plan, phase, job)
        paths.append(awq.smoke_path(SOURCE, phase, job))
    for row in rows:
        j = awq.base.entry(SOURCE, row, 'capture')
        if not j.path.is_file() or Path(str(j.path) + '.tmp').exists():
            raise ValueError(f'Missing or uncommitted source journal: {j.path}')
        paths.append(j.path)
        state = j.record['stage']
        if row['id'] == PROBLEM:
            attempt, = state['attempts']
            if (state['status'], attempt['job'], attempt['status'], attempt['finish_reason']) != (
                    'error', '222781', 'parse_failure', 'stop') or not attempt['error']['message'].startswith(
                        'Expected 2-5 subquestions, got 6:'):
                raise ValueError('Unexpected original failure record')
            failed = row
            continue
        cap = awq.base.result(j)
        archive = cap['features']
        n = len(cap['steps'])
        npz = Path(archive['path'])
        if (npz.parent != SOURCE / 'capture' or awq.file_hash(npz) != archive['sha256']
                or n != archive['n_steps'] or not 2 <= n <= 5
                or cap['steps_fingerprint'] != awq.digest(cap['steps'])):
            raise ValueError(f'Invalid source NPZ metadata: {npz}')
        with np.load(npz, allow_pickle=False) as z:
            if set(z.files) != {str(i) for i in range(33)}:
                raise ValueError(f'Wrong layers in {npz}')
            for name in z.files:
                features = z[name]
                if features.shape != (n, 8192) or features.dtype != np.float32 or not np.isfinite(features).all():
                    raise ValueError(f'Invalid feature array {name} in {npz}')
        paths.append(npz)
    return failed, paths


def diagnose(text):
    return dict(numbered_steps=len(re.findall(r'(?m)^\s*\d+\.\s+\S', text)), response=text)


def initialize(plan, seed, files, old_response):
    root = RECOVERY / f'seed-{seed}'
    path = root / PARENT
    if path.resolve() != path:
        raise ValueError('Recovery output redirects through a symlink')
    journals = [f for f in files if f.suffix == '.json']
    receipt = awq.seal(dict(parent=PARENT, source_job='222781', capture_retry_seed=seed,
                           original_seed=plan['config']['seed'], problem=PROBLEM, original_response=old_response,
                           source_sha256={str(f.relative_to(SOURCE)): awq.file_hash(f) for f in files}))
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / 'initialize'):
        if path.exists():
            if awq.verify(awq.read(path / 'recovery.json')) != receipt:
                raise ValueError('Recovery provenance or parent artifacts changed')
            return path
        with TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp) / PARENT
            for source in journals:
                destination = staging / source.relative_to(SOURCE)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                if awq.file_hash(destination) != receipt['source_sha256'][str(source.relative_to(SOURCE))]:
                    raise ValueError('Source changed while copying journal')
            atomic_save(staging / 'recovery.json', receipt)
            staging.rename(path)
    return path


def retry(path, plan, row, seed):
    journal = awq.base.entry(path, row, 'capture')
    awq.base.guard_retry(journal, retry_failed=True)
    if awq.base.status(journal) == 'success':
        return 0
    if len(journal.record['stage']['attempts']) != 1:
        raise ValueError('Alternate seed already attempted; inspect the recovery journal before any further retry')
    journal.record['retry_policy'] = dict(scope='one problem', original_job='222781', seed=seed)
    model, tokenizer, guard, _ = awq.capture_model(path, plan)
    retry_plan = {**plan, 'config': {**plan['config'], 'seed': seed}}
    cap = None
    try:
        cap = awq.capture_one(row, journal, retry_plan, model, tokenizer, guard, list(range(33)))
    finally:
        attempt = journal.record['stage']['attempts'][-1]
        ids = attempt.get('diagnostics', {}).get('generated_ids', [])
        atomic_save(path / f'retry-result-{os.environ["SLURM_JOB_ID"]}.json', dict(
            problem=row['id'], seed=seed, status=attempt['status'], usage=attempt['usage'],
            finish_reason=attempt.get('finish_reason'), error=attempt.get('error'),
            **diagnose(tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))))
    return 0 if cap else 3


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('phase', choices=('check', 'capture', 'teacher', 'fit'))
    args = cli.parse_args(sys.argv[1:4])
    forwarded = sys.argv[4:]
    plan = awq.prepare()
    if not 0 <= args.seed <= 2**32-1 or args.seed == plan['config']['seed']:
        cli.error('Specify an explicit alternate capture seed')
    row, files = audit(plan)
    path = RECOVERY / f'seed-{args.seed}' / PARENT
    if args.phase == 'check':
        print('29 verified source archives, one rejected train item:', row['id'])
        print('Recovery path:', path)
        return 0
    if args.phase == 'capture':
        if not os.environ.get('SLURM_JOB_ID') or forwarded:
            cli.error('Capture requires a Slurm allocation and no additional arguments')
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(plan['planner']['path'], local_files_only=True)
        old = awq.base.entry(SOURCE, row, 'capture').record['stage']['attempts'][0]
        original_response = diagnose(tokenizer.decode(old['diagnostics']['generated_ids'],
            skip_special_tokens=True, clean_up_tokenization_spaces=False))
        if original_response['numbered_steps'] != 6:
            raise ValueError('Decoded original response differs from the reported failure')
        path = initialize(plan, args.seed, files, original_response)
        with lock(path / 'writer'), termination_handler():
            return retry(path, plan, row, args.seed)
    if not (path / 'recovery.json').exists() or awq.base.status(awq.base.entry(path, row, 'capture')) != 'success':
        cli.error('Successful one-item recovery required')
    receipt = awq.verify(awq.read(path / 'recovery.json'))
    if receipt['capture_retry_seed'] != args.seed or receipt['source_sha256'] != {
            str(f.relative_to(SOURCE)): awq.file_hash(f) for f in files}:
        raise ValueError('Recovery provenance or parent artifacts changed')
    awq.OUT = path.parent
    sys.argv = [sys.argv[0], args.phase, '--planner-smoke-job', '222779', '--hidden-smoke-job', '222780',
                *(['--split', 'training'] if args.phase == 'teacher' else []), *forwarded]
    return awq.main()


if __name__ == '__main__':
    raise SystemExit(main())
