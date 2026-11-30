"""Resume the single six-step decomposition from job 222840 with seed 43."""
import argparse
from pathlib import Path

from ..common import FEATURE, decomp_messages, digest, file_hash, read, verify
from ..capture import step_positions
from ..llama70b_awq_pilot_v1 import pilot as awq
from experiment_state import lock, termination_handler
from . import cli, data, pipeline

MANIFEST = '7fcfe190db1e2f66884ce7dbcfa4a7b1b10eb62655e4b02e41439091d38b88bb'
PROBLEM = 'algebra/train/386'


def audit(path, manifest, rows, tokenizer):
    import numpy as np

    snapshot = verify(read(path / 'capture-checkpoint.json'))
    if (snapshot['manifest'], snapshot['phase'], snapshot['expected']) != (MANIFEST, 'capture', 50):
        raise ValueError('Wrong checkpoint identity')
    expected = [pipeline.journal(path, manifest, row, 'capture') for row in rows]
    if set((path / 'capture').glob('*.json')) != {j.path for j in expected}:
        raise ValueError('Missing or extra Capture journals')
    archives = set()
    states = []
    for row, j in zip(rows, expected, strict=True):
        s = j.record['stage']
        if s['request'] != decomp_messages(row) or not s['attempts']:
            raise ValueError(f'Unexpected Capture request {row["id"]}')
        states.append([row['id'], 'capture', s['status']])
        if s['status'] == 'error' and row['id'].endswith('/' + PROBLEM):
            a = s['attempts'][0]
            if (a['job'] != '222840' or a['finish_reason'] != 'stop' or a['stop_required']
                    or not a['error']['message'].startswith('Expected 2-5 subquestions, got 6:')):
                raise ValueError('Unexpected original failure')
            continue
        cap = awq.base.result(j)
        f = Path(cap['features']['path'])
        ids = cap['generated_ids']
        decode = lambda tokens: tokenizer.decode(tokens, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)
        steps, positions = step_positions(decode(ids), [decode(ids[:i]) for i in range(1, len(ids))])
        if (f.parent != path / 'capture' or file_hash(f) != cap['features']['sha256']
                or cap['feature_definition'] != FEATURE or cap['steps_fingerprint'] != digest(steps)
                or cap['steps'] != steps or cap['feature_positions'] != positions
                or s['attempts'][-1]['status'] != 'success' or cap['usage'] != s['attempts'][-1]['usage']
                or cap['features']['n_steps'] != len(steps)):
            raise ValueError(f'Invalid Capture metadata {row["id"]}')
        with np.load(f, allow_pickle=False) as z:
            if set(z.files) != {str(i) for i in range(33)} or any(
                a.shape != (len(steps), 8192) or a.dtype != np.float32 or not np.isfinite(a).all()
                for a in z.values()):
                raise ValueError(f'Invalid NPZ data {f}')
        archives.add(f)
    if archives != set((path / 'capture').glob('*.npz')):
        raise ValueError('Missing or unreferenced feature archives')
    if snapshot['states'] != states or snapshot['complete'] != all(r[2] == 'success' for r in states):
        raise ValueError('Checkpoint does not match journals')
    return len(archives)


def retry(path, manifest, rows):
    cli.require_allocation()
    row, = (r for r in rows if r['id'].endswith('/' + PROBLEM))
    j = pipeline.journal(path, manifest, row, 'capture')
    s = j.record['stage']
    if s['status'] == 'success':
        return 0
    if s['status'] != 'error' or len(s['attempts']) != 1:
        raise ValueError('Require exactly the original failed attempt for this recovery')
    a = s['attempts'][0]
    if (a['job'] != '222840' or a['stop_required'] or a['finish_reason'] != 'stop'
            or not a['error']['message'].startswith('Expected 2-5 subquestions, got 6:')):
        raise ValueError('Recovery does not match the audited failure')
    plan = manifest['plan']
    model, tok, guard, _ = awq.capture_model(path, plan)
    j.record['recovery'] = dict(original_job='222840', original_seed=42, retry_seed=43,
                                implementation_sha256=file_hash(__file__))
    retry_plan = {**plan, 'config': {**plan['config'], 'seed': 43}}
    awq.capture_one(row, j, retry_plan, model, tok, guard, list(range(33)))
    return 0 if awq.base.status(j) == 'success' else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'retry'))
    args = parser.parse_args()
    manifest = cli.checked()
    if manifest['fingerprint'] != MANIFEST:
        raise ValueError('Unexpected manifest')
    path = pipeline.scoped_path(data.RUNS, manifest, 'training', 1)
    rows = pipeline.rows_for(manifest, 'training', 1)
    with lock(path / 'writer'), termination_handler():
        if args.action == 'retry':
            return retry(path, manifest, rows)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(manifest['plan']['planner']['path'], local_files_only=True)
        print(f'Verified {audit(path, manifest, rows, tok)}/50 Capture archives and checkpoint')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
