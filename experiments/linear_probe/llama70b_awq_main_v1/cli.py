"""Prepare and run the isolated AWQ pipeline. No command submits a Slurm job."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from ..common import digest, file_hash, read, seal, verify
from ..llama70b_awq_pilot_v1 import pilot as awq
from ..solver_y3_500_v1.runner import solver_payload
from experiment_state import StopRequested, atomic_save, lock, termination_handler
from . import data, pipeline, study
from .runtime import GPU

MANIFEST = data.RUNS / 'manifest.json'
WEIGHTS = data.RUNS / 'weights.json'
MODULE = 'experiments.linear_probe.llama70b_awq_main_v1.cli'


def prepare():
    with lock(data.RUNS / 'prepare'):
        if MANIFEST.exists():
            return checked(full_weights=True)
        plan = awq.prepare()
        models = {role: plan[role] for role in ('planner', 'solver')}
        if WEIGHTS.exists():
            receipt = verify(read(WEIGHTS))
            if receipt['models'] != models:
                raise ValueError('Frozen weight receipt belongs to other models')
            weight_files = receipt['files']
        else:
            weight_files = data.model_weights(plan)
            atomic_save(WEIGHTS, seal(dict(models=models, files=weight_files)))
        manifest = data.build(weight_files)
        data.verify_inputs(manifest)
        atomic_save(MANIFEST, manifest)
        return manifest


def checked(full_weights=False):
    manifest = read(MANIFEST)
    data.verify_inputs(manifest, full_weights)
    return manifest


def require_allocation():
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('This phase requires a user-submitted allocation')


def preflight(manifest):
    from transformers import AutoTokenizer
    from math_answer_eval import evaluator_info
    from importlib.metadata import version
    from ..common import decomp_messages

    plan = manifest['plan']
    config = plan['config']
    if (evaluator_info('original') != plan['evaluator'] or
            any(version(k) != v for k, v in plan['solver_packages'].items())):
        raise ValueError('Frozen evaluator or Solver packages differ')
    data.validate_splits(manifest['splits'], manifest['protected'])
    counts = {}
    for role, model in (('capture', 'planner'), ('solver', 'solver')):
        tok = AutoTokenizer.from_pretrained(plan[model]['path'], local_files_only=True)
        rows = manifest['splits']['test'] if role == 'solver' else [
            r for group in manifest['splits'].values() for r in group]
        budget = config['capture_max_tokens'] if role == 'capture' else config['solver']['max_tokens']
        context = config[role]['context']
        max_prompt = 0
        for row in rows:
            messages = (decomp_messages(row) if role == 'capture' else
                        solver_payload(row, [], 'vanilla', [], config['seed'])['messages'])
            count = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            if count + budget > context:
                raise ValueError(f'{role} context exceeded: {row["id"]}')
            max_prompt = max(max_prompt, count)
        counts[role] = dict(rows=len(rows), max_prompt_tokens=max_prompt, max_tokens=budget, context=context)
    return counts


def phase_args(args, manifest, model):
    if args.phase == 'worker':
        # The parent retains the device/pipeline lock and created this unique session.
        run = data.RUNS / manifest['fingerprint'] / 'e2e' / args.session
        intent = verify(read(run / 'intent.json'))
        if (intent['job'] != os.environ['SLURM_JOB_ID'] or intent['boot_id'] != pipeline.boot_id()
                or intent['manifest'] != manifest['fingerprint'] or args.step not in intent['phases']
                or intent['model_sha256'] != model['sha256']):
            raise ValueError('Worker identity differs from E2E session')
        return run, [manifest['splits']['test'][intent['index']]], args.step, intent['capture_mode'], (intent['arm'],)
    return (pipeline.scoped_path(data.RUNS, manifest, args.cohort, args.chunk),
            pipeline.rows_for(manifest, args.cohort, args.chunk), args.phase, 'capture', pipeline.ARMS)


def measures(path, manifest, row, arm, capture_mode):
    names = [] if arm == 'vanilla' else [capture_mode]
    if arm == 'teacher':
        names.append('teacher')
    if arm == 'ridge':
        names.append('predict')
    values = {}
    for name in [*names, pipeline.solver_stage(arm)]:
        s = pipeline.journal(path, manifest, row, name).record['stage']
        cap = name == capture_mode
        values[name] = dict(
            status=s['status'], wall_seconds=s.get('last_capture_wall_seconds', s.get('wall_seconds')),
            model_load_seconds=s.get('model_load_seconds'),
            metrics=s.get('result', {}).get('metrics'),
            result_usage=s.get('result', {}).get('usage'),
            feature_operations={k: s['result'][k] for k in
                ('feature_read_seconds', 'inference_seconds', 'projection_seconds')
                if k in s.get('result', {})},
            attempts=[dict(usage=a.get('usage'), wall_seconds=a.get('wall_seconds'),
                           status=a['status']) for a in s['attempts']])
        if cap:
            values[name]['steps_sha256'] = s.get('result', {}).get('steps_fingerprint')
            values[name]['generated_tokens_sha256'] = (digest(s['result']['generated_ids'])
                                                      if 'generated_ids' in s.get('result', {}) else None)
    return values


def measure_session(path, manifest, index, arm, capture_mode, model_sha, launch, job):
    row = manifest['splits']['test'][index]
    phases = ([] if arm == 'vanilla' else ['capture'])
    phases.extend([p for p, a in (('teacher', 'teacher'), ('predict', 'ridge')) if arm == a])
    phases.append('solver')
    path.mkdir(parents=True, exist_ok=False)
    identity = dict(manifest=manifest['fingerprint'], job=job, boot_id=pipeline.boot_id(),
                    index=index, arm=arm, capture_mode=capture_mode, phases=phases, model_sha256=model_sha)
    atomic_save(path / 'intent.json', seal(identity))
    # Includes orchestration, cold model loads and deliberate warmups on this allocation.
    started = time.monotonic_ns()
    error = None
    try:
        for phase in phases:
            launch(phase)
    except (Exception, StopRequested, KeyboardInterrupt) as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:1000]}
        if isinstance(exc, (StopRequested, KeyboardInterrupt)):
            atomic_save(path / 'interrupted.json', seal({**identity, 'error': error,
                        'end_to_end_seconds': None}))
            raise
    s = pipeline.journal(path, manifest, row, pipeline.solver_stage(arm)).record
    clock = s.get('response_clock', {})
    arrival = clock.get('monotonic_ns', 0)
    measured = (error is None and s['stage']['status'] == 'success'
                and clock.get('boot_id') == identity['boot_id'] and started < arrival <= time.monotonic_ns())
    components = measures(path, manifest, row, arm, capture_mode)
    runtime = {str(f.relative_to(path)): file_hash(f) for f in path.rglob('*')
               if f.is_file() and not f.name.endswith(('.lock', '.tmp'))
               and f.name != 'measurement.json'}
    report = seal({**identity, 'id': row['id'], 'start_monotonic_ns': started,
                   'response_clock': clock, 'end_to_end_seconds': (arrival - started) / 1e9 if measured else None,
                   'scope': 'cold_serial_single_allocation_until_final_api_response',
                   'stages': components, 'runtime_files_sha256': runtime, 'error': error})
    atomic_save(path / 'measurement.json', report)
    return report


def e2e(args, manifest, model):
    if not 1 <= args.index <= len(manifest['splits']['test']):
        raise ValueError('E2E row outside test manifest')
    if args.arm == 'ridge' and args.hidden == 'off':
        raise ValueError('Ridge requires hidden capture')
    if args.arm == 'vanilla' and args.hidden != 'off':
        raise ValueError('Vanilla does not use capture')
    name = f'{os.environ["SLURM_JOB_ID"]}-{time.time_ns()}'
    path = data.RUNS / manifest['fingerprint'] / 'e2e' / name
    envs = Path(manifest['plan']['config']['envs'])

    def launch(phase):
        env = dict(os.environ)
        profile = {'capture': 'plan_budget', 'predict': 'shortcut-xai'}.get(phase, 'vllm_server')
        if phase == 'capture':
            packages = awq.OUT / 'capture_packages'
            env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(packages), env.get('PYTHONPATH'))))
        argv = [str(envs / profile / 'bin/python'), '-B', '-m', MODULE, 'worker',
                name, phase, '--port', str(args.port)]
        with subprocess.Popen(argv, env=env) as child:
            try:
                code = child.wait()
            except (StopRequested, KeyboardInterrupt):
                child.terminate()
                child.wait()
                raise
        if code:
            raise subprocess.CalledProcessError(code, argv)

    report = measure_session(path, manifest, args.index - 1, args.arm,
        'capture' if args.hidden == 'on' else 'control', model['sha256'], launch, os.environ['SLURM_JOB_ID'])
    print(path / 'measurement.json')
    return 0 if report['end_to_end_seconds'] is not None else 3


def compare_e2e(manifest, names):
    reports = []
    for name in names:
        if not re.fullmatch(r'\d+-\d+', name):
            raise ValueError('Invalid E2E session name')
        path = data.RUNS / manifest['fingerprint'] / 'e2e' / name
        report = verify(read(path / 'measurement.json'))
        if report['manifest'] != manifest['fingerprint'] or report['end_to_end_seconds'] is None:
            raise ValueError('Require completed measured session')
        for file_name, checksum in report['runtime_files_sha256'].items():
            if file_hash(path / file_name) != checksum:
                raise ValueError(f'Changed measurement artifact: {file_name}')
        reports.append(report)
    first, second = reports
    if ({r['capture_mode'] for r in reports} != {'capture', 'control'}
            or first['arm'] not in ('teacher', 'uniform', 'position')
            or any(first[k] != second[k] for k in ('arm', 'id', 'model_sha256', 'scope'))):
        raise ValueError('Require the same problem and arm with hidden capture on and off')
    on, off = sorted(reports, key=lambda r: r['capture_mode'])
    a, b = on['stages']['capture'], off['stages']['control']
    matched = bool(a['steps_sha256'] and a['generated_tokens_sha256'] and
                   a['steps_sha256'] == b['steps_sha256'] and
                   a['generated_tokens_sha256'] == b['generated_tokens_sha256'])
    result = dict(problem=on['id'], arm=on['arm'], matching_planner_trajectory=matched,
                  on_seconds=on['end_to_end_seconds'], off_seconds=off['end_to_end_seconds'],
                  capture_generation_on=a['result_usage']['latency_seconds'],
                  capture_generation_off=b['result_usage']['latency_seconds'],
                  observed_e2e_delta=(on['end_to_end_seconds'] - off['end_to_end_seconds']
                                      if matched else None))
    print(json.dumps(result, indent=2))
    return 0


def analyze(manifest):
    root = data.RUNS / manifest['fingerprint']
    records = []
    receipts = {}
    for chunk in range(1, 11):
        path = pipeline.scoped_path(data.RUNS, manifest, 'test', chunk)
        with lock(path / 'writer'):
            records.extend(pipeline.collect(path, manifest, pipeline.rows_for(manifest, 'test', chunk)))
            receipts.update({str(f.relative_to(root)): file_hash(f)
                             for f in path.rglob('*') if f.is_file() and not f.name.endswith(('.lock', '.tmp'))})
    if len(records) != 2500 or len({(r['id'], r['arm']) for r in records}) != 2500:
        raise ValueError('Benchmark combination mismatch')
    records_by_key = {(r['id'], r['arm']): r for r in records}
    def correct(record, method):
        return int((record['score'] or {}).get(method, {}).get('status') == 'correct')
    pairs = []
    for row in manifest['splits']['test']:
        for comparator in ('teacher', 'uniform', 'position', 'vanilla'):
            ridge, other = (records_by_key[row['id'], arm] for arm in ('ridge', comparator))
            a, b = ridge['attributed_attempts']['total_tokens'], other['attributed_attempts']['total_tokens']
            pairs.append(dict(id=row['id'], comparator=comparator,
                both_completed=ridge['status'] == other['status'] == 'success',
                official_delta=correct(ridge, 'answer_evaluation') - correct(other, 'answer_evaluation'),
                sensitivity_delta=correct(ridge, 'format_sensitivity') - correct(other, 'format_sensitivity'),
                known_attempt_token_delta=a['known_sum'] - b['known_sum'],
                missing_cost_attempts=a['missing_attempts'] + b['missing_attempts']))
    by_arm = {}
    for arm in pipeline.ARMS:
        group = [r for r in records if r['arm'] == arm]
        by_arm[arm] = dict(expected=len(group), completed=sum(r['status'] == 'success' for r in group),
            official_accuracy=sum(correct(r, 'answer_evaluation') for r in group) / len(group),
            sensitivity_accuracy=sum(correct(r, 'format_sensitivity') for r in group) / len(group))
    with lock(root / 'analysis'):
        report = root / f'analysis-{time.time_ns()}.json'
        atomic_save(report, seal(dict(manifest=manifest['fingerprint'], records=records,
                    by_arm=by_arm, paired=pairs, artifact_sha256=receipts,
                    complete=all(r['status'] == 'success' for r in records))))
    print(report)
    return 0 if all(r['status'] == 'success' for r in records) else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='phase', required=True)
    for name in ('prepare', 'preflight', 'capture-check', 'verify-weights', 'fit', 'analyze'):
        commands.add_parser(name)
    for name in pipeline.PHASES:
        command = commands.add_parser(name)
        command.add_argument('cohort', choices=('training', 'test') if name in ('capture', 'teacher') else ('test',))
        command.add_argument('chunk', type=int)
        command.add_argument('--retry-failed', action='store_true')
        command.add_argument('--port', type=int, default=8000)
    command = commands.add_parser('e2e')
    command.add_argument('index', type=int, help='One-based frozen benchmark row')
    command.add_argument('arm', choices=pipeline.ARMS)
    command.add_argument('hidden', choices=('on', 'off'))
    command.add_argument('--port', type=int, default=8000)
    commands.add_parser('compare-e2e').add_argument('sessions', nargs=2)
    command = commands.add_parser('worker')
    command.add_argument('session', type=str)
    command.add_argument('step', choices=pipeline.PHASES)
    command.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if data.RUNS.resolve() != data.RUNS:
        raise ValueError('Run root redirects through a symlink')
    if args.phase == 'prepare':
        manifest = prepare()
        print(json.dumps(dict(path=str(MANIFEST), fingerprint=manifest['fingerprint'],
              splits={key: len(rows) for key, rows in manifest['splits'].items()}, reused=len(manifest['reuse']))))
        return 0
    if args.phase == 'worker':
        if not re.fullmatch(r'\d+-\d+', args.session):
            parser.error('Invalid E2E session name')
    manifest = checked(full_weights=args.phase == 'verify-weights')
    if args.phase == 'verify-weights':
        print('All model shard SHA-256 checks passed')
        return 0
    if args.phase == 'preflight':
        print(json.dumps(preflight(manifest), indent=2))
        return 0
    if args.phase == 'capture-check':
        print(json.dumps(awq.check_capture_runtime(manifest['plan']), indent=2))
        return 0
    if args.phase == 'fit':
        print(json.dumps({k: v for k, v in study.fit(data.RUNS, manifest).items()
                          if k in ('artifact', 'layer', 'alpha', 'diagnosis_mean_mae')}))
        return 0
    if args.phase == 'analyze':
        return analyze(manifest)
    if args.phase == 'compare-e2e':
        return compare_e2e(manifest, args.sessions)
    step = args.step if args.phase == 'worker' else args.phase
    if step != 'predict':
        require_allocation()
    training = getattr(args, 'cohort', None) == 'training'
    needs_model = (not training and step != 'teacher') or args.phase in ('e2e', 'worker')
    started = time.perf_counter()
    model = study.load_model(data.RUNS, manifest, load_pipeline=step == 'predict') if needs_model else None
    if step == 'predict':
        model['model_load_seconds'] = time.perf_counter() - started
    with termination_handler():
        if args.phase == 'e2e':
            with lock(data.RUNS / manifest['fingerprint'] / 'e2e' / 'launcher'):
                return e2e(args, manifest, model)
        path, rows, step, mode, arms = phase_args(args, manifest, model)
        summary = pipeline.run_phase(path, manifest, rows, step, GPU(path, manifest, args.port),
            training=training, model=model, retry_failed=getattr(args, 'retry_failed', False),
            capture_mode=mode, arms=arms)
    print(json.dumps({k: summary[k] for k in ('phase', 'expected', 'complete')}))
    return 0 if summary['complete'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
