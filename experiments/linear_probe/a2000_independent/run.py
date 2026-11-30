"""Isolated A2000 experiment with fresh Capture and Teacher labels."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from ..awq_tp8_smoke import allocation, require_preflight, save
from ..common import decomp_messages, digest, file_hash, read, seal, verify
from ..a2000_validation import capture, teacher
from ..a2000_validation.sources import ROOT as VALIDATION_ROOT, awq
from ..a2000_validation.sources import manifest as source_manifest, PROFILE
from ..llama70b_awq_main_v1 import cli, data, pipeline, study
from experiment_state import atomic_save, lock, run_stage, termination_handler

ROOT = VALIDATION_ROOT.parent / 'a2000_independent'
PROFILE_ID = 'a2000-8-fresh-v1'
CAPTURE_IMPLEMENTATION = Path(__file__).resolve().parents[1] / 'capture.py'
CAPTURE_SOURCE_UPDATE = (
    '7f67b12b7066c18336e11bb36f47f5480fa1491ccceece70e71198df72871807',
    '85faa5199e97b5a39762019bf744e490cbea6caf36768359f2057d5505f1a88f',
)


def audit_source_inputs(old):
    """Recognize only the reviewed Capture parser change in the A2000 audit."""
    verify(old)
    path = str(CAPTURE_IMPLEMENTATION)
    expected = old['sources'][path]
    current = file_hash(path)
    if (expected, current) == CAPTURE_SOURCE_UPDATE:
        sources = {**old['sources'], path: current}
        old = seal({**{k: v for k, v in old.items() if k != 'fingerprint'}, 'sources': sources})
        print(f'Capture source update: {expected} -> {current}', flush=True)
    data.verify_inputs(old)


def experiment():
    old = source_manifest()
    sets = (*data.TARGETS, 'test')
    ids = [r['id'] for key in sets for r in old['splits'][key]]
    if {k: len(old['splits'][k]) for k in sets} != dict(train=200, validation=50, diagnosis=50, test=500):
        raise ValueError('Frozen split sizes changed')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate or overlapping split IDs')
    config = dict(old['plan']['config'], gpu_memory_utilization=.8)
    for role in ('teacher', 'solver'):
        config[role] = {**config[role], 'tp': 8}
    config['capture'] = {**config['capture'], 'gpus': 8}
    plan = {**old['plan'], 'config': config}
    return seal(dict(profile=PROFILE_ID, parent_manifest=old['fingerprint'], plan=plan,
                     splits=old['splits'], reuse={}, benchmarks=old['benchmarks'], seed=old['seed']))


def stage_journal(path, doc, row, phase):
    journal = pipeline.journal(path, doc, row, phase)
    if journal.path.is_symlink():
        raise ValueError('Linked journal is forbidden')
    if journal.path.exists():
        record = journal.record
        if phase in ('capture', 'teacher') and record.get('environment_profile') != doc['profile']:
            raise ValueError('Foreign Capture or Teacher provenance')
        if phase == 'capture' and record['stage']['status'] == 'success':
            feature = record['stage']['result']['features']
            archive = Path(feature['path'])
            if (archive.parent != journal.path.parent or archive.resolve() != archive
                    or file_hash(archive) != feature['sha256']):
                raise ValueError('Invalid or foreign Capture feature archive')
    return journal


def argv_for(doc, role, port):
    plan = doc['plan']
    if version('vllm') != plan['config']['vllm']:
        raise ValueError('Wrong vLLM environment')
    if role == 'solver':
        from math_answer_eval import evaluator_info

        if (evaluator_info('original') != plan['evaluator'] or any(
                version(k) != v for k,v in plan['solver_packages'].items())):
            raise ValueError('Solver evaluator or package versions differ')
    name = plan['planner' if role == 'teacher' else 'solver']
    if any(file_hash(Path(name['path']) / f) != h for f, h in name['files'].items()):
        raise ValueError('Model or tokenizer changed')
    launch = awq.planner_argv if role == 'teacher' else awq.base.server_argv
    return launch(plan, role, port) + ['--enforce-eager', '--disable-custom-all-reduce', '--swap-space', '0'], name


def check_health(output):
    mem = read(output/'memory.json')
    server = read(output/'server.json') if (output/'server.json').exists() else None
    return mem['passed'] and (server is None or server['cleanup_pass'])


CAPTURE_RETRY_BUDGET = (44, 46)
CHUNK3_EXTENSION = (47, 48, 49, 50, 51)
CHUNK3_RETRY_TARGET = '/counting_and_probability/train/316'
CHUNK3_RETRY_POLICY = 'chunk3-extension-47-51'


def count_failure(stage):
    attempts = stage['attempts']
    last = attempts[-1] if attempts else {}
    error = last.get('error') or {}
    return (stage['status'] == 'error' and last.get('status') == 'parse_failure'
            and last.get('stop_required') is False and last.get('finish_reason') == 'stop'
            and error.get('phase') == 'step_alignment'
            and error.get('message', '').startswith('Expected 2-5 subquestions, got '))


def capture_retry_plan(plan, stage, seed):
    if seed is None:
        return plan
    if not count_failure(stage):
        raise ValueError('Alternate seed requires an EOS-terminated subquestion-count failure')
    return {**plan, 'config': {**plan['config'], 'seed': seed}}


def remaining_capture_seeds(record, default_seed, budget=CAPTURE_RETRY_BUDGET):
    if not count_failure(record['stage']):
        return ()
    overrides = record.get('capture_retry_seeds', {})
    used = {overrides.get(str(i), default_seed)
            for i in range(1, len(record['stage']['attempts']) + 1)}
    return tuple(seed for seed in budget if seed not in used)


class Backend:
    def __init__(self, doc, output, port, capture_retry_seed=None, auto_capture_retry=False,
                 *, extend_chunk3_retry=False):
        self.doc, self.output, self.port = doc, output, port
        self.capture_retry_seed = capture_retry_seed
        self.auto_capture_retry = auto_capture_retry
        self.extend_chunk3_retry = extend_chunk3_retry

    retry_budget = CAPTURE_RETRY_BUDGET
    retry_new_rows = False
    gpu_count = 8
    memory_limit = None

    def load_capture(self):
        return capture.load(self.doc, self.output)

    def capture(self, requests, layers, enabled):
        base_plan = self.doc['plan']
        scheduled = []
        for j, row in requests:
            if self.extend_chunk3_retry:
                if not row['id'].endswith(CHUNK3_RETRY_TARGET):
                    continue
                seeds = remaining_capture_seeds(j.record, base_plan['config']['seed'], CHUNK3_EXTENSION)
                if not seeds and count_failure(j.record['stage']):
                    print(f'{row["id"]}: chunk3_extension_exhausted', flush=True)
            elif self.auto_capture_retry:
                if j.record['stage']['status'] == 'pending':
                    seeds = (None, *self.retry_budget) if self.retry_new_rows else (None,)
                else:
                    seeds = remaining_capture_seeds(j.record, base_plan['config']['seed'], self.retry_budget)
                if not seeds and count_failure(j.record['stage']):
                    print(f'{row["id"]}: capture_retry_budget_exhausted', flush=True)
            else:
                seeds = (self.capture_retry_seed,)
            if seeds:
                scheduled.append((j, row, seeds))
        if not scheduled:
            return
        if not (self.auto_capture_retry or self.extend_chunk3_retry):
            for j, _, seeds in scheduled:
                capture_retry_plan(base_plan, j.record['stage'], seeds[0])
        with teacher.monitor(self.output, gpu_count=self.gpu_count, limit_mib=self.memory_limit):
            model, tok, guard = self.load_capture()
            for j, row, seeds in scheduled:
                j.record['environment_profile'] = self.doc['profile']
                j.record['capture_job'] = os.environ['SLURM_JOB_ID']
                j.record['device_profile'] = self.doc['profile'] + ' AutoAWQ layer sharding'
                for seed in seeds:
                    plan = capture_retry_plan(base_plan, j.record['stage'], seed)
                    if seed is not None:
                        attempt = str(len(j.record['stage']['attempts']) + 1)
                        j.record.setdefault('capture_retry_seeds', {})[attempt] = seed
                        if self.extend_chunk3_retry:
                            j.record.setdefault('capture_retry_policies', {})[attempt] = CHUNK3_RETRY_POLICY
                    awq.capture_one(row, j, plan, model, tok, guard, layers)
                    if not count_failure(j.record['stage']):
                        break
                else:
                    if self.extend_chunk3_retry:
                        print(f'{row["id"]}: chunk3_extension_exhausted', flush=True)
                    elif self.auto_capture_retry:
                        print(f'{row["id"]}: capture_retry_budget_exhausted', flush=True)

    def api(self, role, requests):
        pending = []
        for j, payload, row in requests:
            stage = j.record['stage']
            if stage.get('request', payload) != payload:
                raise ValueError('Request changed on resume')
            if stage['status'] == 'response_received':
                run_stage(stage, payload, None, j.save, lambda r: pipeline.score_response(r, role, row), retries=0)
            else:
                pending.append((j, payload, row))
        if not pending:
            return
        requests = pending
        from transformers import AutoTokenizer

        argv, identity = argv_for(self.doc, role, self.port)
        config = self.doc['plan']['config'][role]
        tok = AutoTokenizer.from_pretrained(identity['path'], local_files_only=True)
        for _, payload, _ in requests:
            tokens = len(tok.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True))
            if tokens + payload['max_tokens'] > config['context']:
                raise ValueError(f'{role} request exceeds frozen context')
        with teacher.server_session(self.output, self.port, argv=argv, model_name=identity['model'],
                                    gpu_count=self.gpu_count, limit_mib=self.memory_limit) as (client, pid):
            for j, payload, row in requests:
                stage = j.record['stage']
                if stage.get('request', payload) != payload:
                    raise ValueError('Request changed on resume')
                j.record.update(environment_profile=self.doc["profile"], api_job=os.environ['SLURM_JOB_ID'])
                run_stage(stage, payload, client, j.save, lambda r: pipeline.score_response(r, role, row),
                          retries=0, server_pid=pid)


def load_model(doc, with_pipeline=False, *, root=ROOT):
    return study.load_model(root, doc, load_pipeline=with_pipeline)


def fit(doc, *, root=ROOT):
    import joblib
    from ..credit_v1.train import fit_grid
    from ..solver_y3_500_v1.runner import position_table

    out = root / doc['fingerprint'] / 'fit'
    with lock(out/'writer'):
        if (out/'model.json').exists():
            return load_model(doc, root=root)
        if version('scikit-learn') != source_manifest()['baseline']['meta']['sklearn']:
            raise ValueError('Wrong frozen Ridge dependency')
        check_sources(doc, 'training', require=('capture', 'teacher'), root=root)
        groups, sources = study.labeled_rows(root, doc)
        layers = list(range(doc['plan']['config']['selection_max_layer']+1))
        train, val, diag = (groups[k] for k in ('train', 'validation', 'diagnosis'))
        alphas = doc['plan']['alphas']
        curves = study.curve(train, val, layers, alphas, (24, 50, 100, 200), doc['seed'])
        model, selection = fit_grid(train, val, layers, alphas)
        positions = position_table(train)
        layer = selection['best_layer_idx']
        tmp = out/'model.joblib.tmp'
        joblib.dump(model, tmp)
        sha = file_hash(tmp)
        artifact = out/f'{sha}.joblib'
        tmp.replace(artifact)
        atomic_save(out/'model.json', seal(dict(manifest=doc['fingerprint'], artifact=artifact.name,
            sha256=sha, layer=layer, alpha=selection['alpha'], positions={str(k):v for k,v in positions.items()},
            sklearn=version('scikit-learn'), sources=sources, selection=selection, curves=curves,
            diagnosis=study.diagnostic(diag, model, layer, positions))))
        return load_model(doc, root=root)


def probe_stability(doc, job, model, *, run=False):
    """Bind MATH-500 eligibility to the fitted model and the qualified repeats."""
    from .qualification import REPEAT_CASES

    folder = ROOT / 'jobs' / job
    qualification = folder / 'qualification.json'
    report = ROOT / doc['fingerprint'] / 'fit' / f'probe-stability-{job}-{model["sha256"]}.json'
    binding = dict(manifest=doc['fingerprint'], model_sha256=model['sha256'],
                   capture_job=job, qualification_sha256=file_hash(qualification))
    if run and not report.exists():
        import numpy as np
        from ..common import project_credits

        evidence = verify(read(qualification))
        comparison = folder / 'capture-repeat-comparison.json'
        if file_hash(comparison) != evidence['observations']['comparison_sha256']:
            raise ValueError('Qualified Capture comparison changed')
        pairs = read(comparison)['pairs']
        cases = {}
        for name in REPEAT_CASES:
            pair = pairs[name]
            if not pair['passed']:
                raise ValueError('Unqualified Capture pair')
            predicted = []
            for filename, sha in zip(pair['archives'], pair['archive_sha256'], strict=True):
                path = folder / filename
                if path.parent != folder or path.resolve() != path or file_hash(path) != sha:
                    raise ValueError('Qualified Capture archive changed')
                with np.load(path, allow_pickle=False) as z:
                    predicted.append(project_credits(model['pipeline'].predict(z[str(model['layer'])])))
            a, b = predicted
            cases[name] = dict(first=a, repeat=b, equal_credits=a['credits'] == b['credits'],
                               max_absolute_raw_delta=max(abs(x-y) for x,y in zip(a['raw'],b['raw'],strict=True)))
        atomic_save(report, seal(dict(**binding, cases=cases,
                                     passed=all(c['equal_credits'] for c in cases.values()))))
    if not report.exists():
        raise ValueError('Run fit with the current Capture qualification before MATH-500')
    evidence = verify(read(report))
    if any(evidence[k] != v for k, v in binding.items()) or not evidence['passed']:
        raise ValueError(f'Fitted Probe Credit stability is blocked: {report}')
    return report


def check_sources(doc, cohort, require, chunk=None, *, root=ROOT):
    chunks = [chunk] if chunk is not None else range(1, 7 if cohort == 'training' else 11)
    for i in chunks:
        path = pipeline.scoped_path(root, doc, cohort, i)
        if path.resolve() != path:
            raise ValueError('Run scope redirects outside experiment')
        if (path/'resource-block.json').exists():
            raise ValueError(f'Unresolved GPU resource failure: {path}')
        for row in pipeline.rows_for(doc, cohort, i):
            for phase in ('capture', 'teacher'):
                journal = stage_journal(path, doc, row, phase)
                if phase in require and journal.record['stage']['status'] != 'success':
                    raise ValueError(f'Incomplete {phase}: {row["id"]}')


def analyze(doc, *, root=ROOT):
    check_sources(doc, 'test', ('capture', 'teacher'), root=root)
    records = []
    for i in range(1, 11):
        path = pipeline.scoped_path(root, doc, 'test', i)
        with lock(path/'writer'):
            records.extend(pipeline.collect(path, doc, pipeline.rows_for(doc, 'test', i)))
    if len(records) != 2500 or len({(r['id'], r['arm']) for r in records}) != 2500:
        raise ValueError('Unexpected benchmark coverage')
    groups = defaultdict(list)
    for row in records:
        groups[row['arm']].append(row)
    by_arm = {}
    for arm, rows in groups.items():
        scores = [r['score'] or {} for r in rows]
        by_arm[arm] = dict(completed=sum(r['status']=='success' for r in rows), expected=len(rows),
            accuracy=sum(s.get('answer_evaluation', {}).get('status')=='correct' for s in scores)/len(rows),
            format_sensitivity_accuracy=sum(s.get('format_sensitivity', {}).get('status')=='correct'
                                           for s in scores)/len(rows),
            attempt_cost={k: {f: sum(r['attributed_attempts'][k][f] for r in rows) for f in fields}
                          for k, fields in rows[0]['attributed_attempts'].items()},
            attributed_api_and_capture_seconds=sum(
                (r['attributed_attempts']['latency_seconds']['known_sum']) for r in rows),
            planner_cost={stage: {
                'calls': sum(stage in r['stage_usage'] and r['stage_usage'][stage] is not None for r in rows),
                **{k: sum((r['stage_usage'].get(stage) or {}).get(k) or 0 for r in rows)
                   for k in ('prompt_tokens', 'completion_tokens', 'latency_seconds')}}
                for stage in ('capture', 'teacher')})
    for stats in by_arm.values():
        for cost in stats['planner_cost'].values():
            cost['total_tokens'] = cost['prompt_tokens'] + cost['completion_tokens']
    path = root/doc['fingerprint']/f'analysis-{time.time_ns()}.json'
    atomic_save(path, seal(dict(manifest=doc['fingerprint'], by_arm=by_arm, records=records)))
    print(path)
    return 0 if all(r['status']=='success' for r in records) else 3


def main(runtime=None):
    from .qualification import qualify, require_pass

    run_root = ROOT if runtime is None else runtime.ROOT
    backend_type = Backend if runtime is None else runtime.Backend
    if runtime is not None:
        require_pass = runtime.require_pass
    stability = probe_stability if runtime is None else runtime.probe_stability

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('audit','qualify_teacher','qualify_capture','qualify_solver',
                                      'capture','teacher','predict','solver','fit','analyze'))
    ap.add_argument('cohort', nargs='?', choices=('training','test'))
    ap.add_argument('chunk', nargs='?', type=int)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--qualified', nargs=3)
    ap.add_argument('--capture-retry-seed', type=int)
    ap.add_argument('--auto-capture-retry', action='store_true',
                    help='Retry count failures with unused seeds 44 then 46')
    ap.add_argument('--extend-chunk3-retry', action='store_true',
                    help='Opt in to seeds 47–51 for the recorded training Chunk 3 failure')
    args = ap.parse_args()
    if args.extend_chunk3_retry and (
            runtime is not None or (args.action, args.cohort, args.chunk) != ('capture', 'training', 3)
            or not args.retry_failed or args.auto_capture_retry or args.capture_retry_seed is not None):
        ap.error('--extend-chunk3-retry requires A2000 capture training 3 --retry-failed without other seed options')
    if args.capture_retry_seed is not None and (
            args.action != 'capture' or not args.retry_failed
            or not 0 <= args.capture_retry_seed < 2**32):
        ap.error('--capture-retry-seed requires capture --retry-failed and a seed in [0, 2**32)')
    if args.auto_capture_retry and (args.action != 'capture' or not args.retry_failed
                                    or args.capture_retry_seed is not None):
        ap.error('--auto-capture-retry requires capture --retry-failed without --capture-retry-seed')
    if runtime is not None and (args.action.startswith('qualify_') or args.capture_retry_seed is not None):
        ap.error('3090 qualification is separate and production uses a fixed retry budget')
    doc = experiment() if runtime is None else runtime.experiment()
    root = run_root/doc['fingerprint']
    if root.resolve() != root:
        raise ValueError('Independent root redirects outside experiment')
    path = root/'manifest.json'
    if not path.exists():
        with lock(root/'manifest'):
            if not path.exists():
                atomic_save(path, doc)
    if verify(read(path)) != doc:
        raise ValueError('Independent manifest mismatch')
    if args.action == 'audit':
        old = source_manifest()
        (audit_source_inputs if runtime is None else data.verify_inputs)(old)
        data.validate_splits(old['splits'], old['protected'])
        print(path, {k:len(v) for k,v in doc['splits'].items()}, 'reused=0')
        return 0
    gpu = args.action not in ('fit','predict','analyze')
    if gpu:
        job = allocation()['job'] if runtime is None else runtime.allocation_job()
        output = run_root/'jobs'/job
        if output.resolve() != output:
            raise ValueError('GPU output redirects outside its run')
        (require_preflight if runtime is None else runtime.require_preflight)(output)
    if args.action.startswith('qualify_'):
        return qualify(doc, args.action, output, args.port)
    require_pass(doc, args.qualified)
    if args.action == 'fit':
        fit(doc, root=run_root)
        model = load_model(doc, with_pipeline=True, root=run_root)
        print(stability(doc, args.qualified[1 if runtime is None else 0], model, run=True))
        return 0
    if args.action == 'analyze' or args.cohort == 'test':
        stability(doc, args.qualified[1 if runtime is None else 0], load_model(doc, root=run_root))
    if args.action == 'analyze':
        return analyze(doc, root=run_root)
    if args.cohort is None or args.chunk is None or (args.cohort=='training' and args.action in ('predict','solver')):
        ap.error('Provide valid phase, cohort and chunk')
    path = pipeline.scoped_path(run_root,doc,args.cohort,args.chunk)
    prereq = () if args.action=='capture' else ('capture','teacher') if args.action=='solver' else ('capture',)
    rows = pipeline.rows_for(doc,args.cohort,args.chunk)
    if path.resolve() != path:
        raise ValueError('Chunk redirects outside experiment')
    model = load_model(doc, with_pipeline=args.action=='predict', root=run_root) if (
        args.cohort=='test' and args.action in ('capture','predict','solver')) else None
    extension_intent = {}
    backend_options = {}
    if args.extend_chunk3_retry:
        target, = (r['id'] for r in rows if r['id'].endswith(CHUNK3_RETRY_TARGET))
        extension_intent['capture_retry_extension'] = dict(
            policy=CHUNK3_RETRY_POLICY, target=target, seeds=list(CHUNK3_EXTENSION))
        backend_options['extend_chunk3_retry'] = True
    if gpu:
        implementation = ({'capture_implementation_sha256': file_hash(CAPTURE_IMPLEMENTATION)}
                          if runtime is None and args.action == 'capture' else {})
        save(output/'intent.json', dict(manifest=doc['fingerprint'], action=args.action,
             cohort=args.cohort, chunk=args.chunk, qualified=args.qualified,
             capture_retry_seed=args.capture_retry_seed,
             capture_retry_budget=list(backend_type.retry_budget) if args.auto_capture_retry or runtime is not None else None,
             **extension_intent, **implementation))
    with lock(path/'writer'), termination_handler():
        check_sources(doc,args.cohort,prereq,args.chunk,root=run_root)
        if args.action=='solver' and any(pipeline.journal(path,doc,row,'predict').record['stage']['status']!='success'
                                         for row in rows):
            raise ValueError('Run Ridge predict first')
        backend = backend_type(doc, output, args.port, args.capture_retry_seed,
                               args.auto_capture_retry or runtime is not None, **backend_options) if gpu else None
        summary = pipeline.execute(path,doc,rows,args.action,backend,args.cohort=='training',
                                   model,args.retry_failed,'capture',pipeline.ARMS)
        if gpu and (output/'memory.json').exists() and not check_health(output):
            summary.update(complete=False, resource_check_failed=True)
            atomic_save(path/'resource-block.json', seal(dict(job=job, action=args.action)))
        checkpoint = path/f'{args.action}-checkpoint.json'
        if runtime is None and checkpoint.exists():
            previous = verify(read(checkpoint))
            history = path/f'{args.action}-checkpoint-{previous["fingerprint"]}.json'
            if not history.exists():
                os.link(checkpoint, history)
            elif verify(read(history)) != previous:
                raise ValueError('Checkpoint history differs from the previous checkpoint')
        atomic_save(checkpoint,seal(summary))
    if not summary['complete']:
        for problem, phase, status in summary['states']:
            if status != 'success':
                record = pipeline.journal(path, doc, {'id': problem}, phase).record['stage']
                attempts = record.get('attempts', [])
                error = attempts[-1].get('error') if attempts else None
                print(f'{phase}: {problem}: {status}: {error}', flush=True)
    return 0 if summary['complete'] and not (path/'resource-block.json').exists() else 3


if __name__ == '__main__':
    raise SystemExit(main())
