"""Pinned AWQ Planner, with separate generation and hidden-state qualifications."""
import argparse
import importlib.metadata as metadata
import json
import os
import re
import time
from functools import wraps
from pathlib import Path

from ..common import (FEATURE, decomp_messages, digest, file_hash, read, seal, validate_data, verify)
from ..llama70b_pilot_v1 import pilot as base
from ..safety import guarded_generate
from experiment_state import StopRequested, atomic_save, lock, termination_handler
from math_answer_eval import evaluator_info

HERE = Path(__file__).resolve().parent
OUT = base.RUNS / HERE.name


def prepare():
    inherited = base.prepare(None)
    awq = read(HERE / 'protocol.json')
    conf = {**inherited['config'], **awq}
    model = inherited['cached_awq']
    config = read(Path(model['path']) / 'config.json')
    quant = config['quantization_config']
    if (model['model'], model['revision']) != (conf['planner'], conf['planner_revision']):
        raise ValueError('AWQ snapshot identity mismatch')
    if (config['model_type'] != 'llama' or config['hidden_size'] != conf['hidden_size']
            or config['num_hidden_layers'] != conf['layers'] or quant['version'] != 'gemm'
            or quant['group_size'] != 128 or not quant['zero_point']
            or quant['quant_method'] != conf['quantization_method'] or quant['bits'] != conf['quantization_bits']):
        raise ValueError('AWQ architecture or quantization config mismatch')
    files = tuple(HERE.glob('*.py')) + tuple(HERE.glob('*.sbatch')) + (
        HERE / 'protocol.json', base.HERE / 'protocol.json')
    return seal({**{k: v for k, v in inherited.items() if k != 'fingerprint'}, 'config': conf,
        'planner': {**model, 'base_model': conf['base_model'], 'quantization': quant,
                    'compute_dtype': conf['dtype'], 'teacher_tensor_parallel_size': conf['teacher']['tp'],
                    'teacher_backend': 'vLLM', 'teacher_backend_version': conf['vllm'],
                    'capture_tensor_parallel_size': None, 'capture_profile': conf['capture']},
        'sources': {**inherited['sources'], **{str(p.relative_to(base.ROOT)): file_hash(p) for p in files}}})


def output_path(plan):
    path = OUT / plan['fingerprint']
    if path.resolve() != path or path.is_relative_to(base.OUT):
        raise ValueError('Require isolated AWQ output path')
    return path


def smoke_path(path, phase, job):
    if not re.fullmatch(r'[0-9]+', job or ''):
        raise ValueError(f'Provide the Slurm job ID for {phase}')
    return path / f'{phase}-{job}.json'


def qualification(path, plan, phase, job):
    doc = verify(read(smoke_path(path, phase, job)))
    if (doc['passed'] is not True or doc['phase'] != phase or doc['job'] != job
            or doc['run'] != plan['fingerprint'] or doc['planner'] != plan['planner']):
        raise ValueError(f'Smoke qualification does not match this run: {phase} {job}')
    return doc


def runtime_requirements(plan):
    return {name: plan['config']['capture'][name] for name in
            ('torch', 'transformers', 'accelerate', 'autoawq', 'triton')}


def check_capture_runtime(plan, require_gpu=False):
    from transformers.quantizers.quantizer_awq import AwqQuantizer
    from transformers.utils import is_auto_awq_available
    from awq.modules.linear import gemm

    versions = {name: metadata.version(name) for name in runtime_requirements(plan)}
    if versions != runtime_requirements(plan) or not is_auto_awq_available():
        raise ValueError(f'Hidden-state runtime mismatch: {versions}')
    if (gemm.awq_ext is not None
            or not callable(getattr(gemm, 'awq_gemm_triton', None))
            or not callable(getattr(gemm, 'awq_dequantize_triton', None))):
        raise ValueError('Require the pinned AutoAWQ GEMM Triton backend')
    if require_gpu and not getattr(gemm, 'TRITON_AVAILABLE', False):
        raise ValueError('AutoAWQ did not enable Triton in this CUDA allocation')
    return {**versions, 'loader': AwqQuantizer.__name__,
            'linear_module': gemm.WQLinear_GEMM.__name__, 'linear_backend': 'triton'}


def bind_awq_devices(model, torch):
    from awq.modules.linear.gemm import WQLinear_GEMM

    def on_device(forward, device):
        @wraps(forward)
        def run(*args, **kwargs):
            # AutoAWQ launches Triton on the current CUDA device.
            with torch.cuda.device(device):
                return forward(*args, **kwargs)
        return run

    devices = set()
    for module in model.modules():
        if isinstance(module, WQLinear_GEMM):
            device = module.qweight.device
            if device.type != 'cuda':
                raise ValueError('AWQ linear weights must stay on CUDA')
            module.forward = on_device(module.forward, device)
            devices.add(device.index)
    return devices


def capture_model(path, plan):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = check_capture_runtime(plan, require_gpu=True)
    gpu_count = plan['config']['capture']['gpus']
    devices = base.check_gpus(gpu_count)
    guard = base.CaptureMemory(torch)
    snapshot = plan['planner']['path']
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16, device_map='balanced',
        max_memory={i: '20GiB' for i in range(gpu_count)}, attn_implementation='eager').eval()
    if set(model.hf_device_map.values()) != set(range(gpu_count)):
        raise ValueError(f'Require all four GPUs and no CPU/disk offload: {model.hf_device_map}')
    if not model.is_quantized or getattr(model, '_awq_is_fused', False):
        raise ValueError('Require the unfused AWQ checkpoint')
    if bind_awq_devices(model, torch) != set(range(gpu_count)):
        raise ValueError('Quantized AWQ linear modules are not spread across all four GPUs')
    for device in range(gpu_count):
        torch.cuda.synchronize(device)
    guard.check('model_load')
    info = dict(devices=devices, versions=versions, placement=model.hf_device_map,
                weight_load_seconds=time.monotonic()-started, memory_after_load=guard.snapshot(),
                cuda=torch.version.cuda, backend=plan['config']['capture']['backend'])
    atomic_save(path / f'capture-runtime-{os.environ["SLURM_JOB_ID"]}-{time.time_ns()}.json', info)
    return model, tokenizer, guard, info


def capture_one(row, journal, plan, model, tokenizer, guard, layers):
    import numpy as np

    settings = plan['config']
    target = journal.record['stage']
    messages = decomp_messages(row)
    if target.get('request', messages) != messages:
        raise ValueError('Capture request changed')
    for prior in target['attempts']:
        if prior['status'] == 'in_flight':
            prior.update(status='interrupted', cost_unknown=True)
    attempt = dict(status='in_flight', usage={}, job=os.environ.get('SLURM_JOB_ID'))
    target['attempts'].append(attempt)
    target.update(status='running', request=messages)
    journal.save()
    outcome = guarded_generate(model, tokenizer, messages, guard, layers, seed=settings['seed'],
                               max_new_tokens=settings['capture_max_tokens'], hidden_size=settings['hidden_size'])
    cap = outcome.pop('result')
    attempt.update(outcome)
    attempt['usage'] = cap['usage'] if cap else dict(prompt_tokens=outcome['prompt_tokens'],
        completion_tokens=outcome['completion_tokens'], latency_seconds=outcome['diagnostics'].get('generation_seconds'))
    target['status'] = 'error'
    if cap:
        features = cap.pop('features')
        feature_path = journal.path.with_suffix(f'.{len(target["attempts"])}.npz')
        with feature_path.open('xb') as stream:
            np.savez_compressed(stream, **{str(layer): np.asarray(
                [feature[str(layer)] for feature in features], dtype=np.float32) for layer in layers})
            stream.flush()
            os.fsync(stream.fileno())
        cap.update(features=dict(path=str(feature_path), sha256=file_hash(feature_path), n_steps=len(features)),
                   steps_fingerprint=digest(cap['steps']))
        target.update(status='success', result=cap)
    journal.save()
    if outcome['stop_required']:
        raise RuntimeError('Capture interrupted or memory guard triggered; inspect journal')
    return cap


def capture(path, plan, rows, split, retry_failed):
    candidates = [(r, base.entry(path, r, 'capture')) for r in rows]
    for _, j in candidates:
        base.guard_retry(j, retry_failed)
    pending = [(r, j) for r, j in candidates if base.status(j) != 'success']
    if not pending:
        return
    layer = base.probe_info(path, plan)['best_layer_idx'] if split == 'evaluation' else None
    layers = [layer] if layer is not None else list(range(plan['config']['selection_max_layer'] + 1))
    model, tokenizer, guard, _ = capture_model(path, plan)
    for row, journal in pending:
        capture_one(row, journal, plan, model, tokenizer, guard, layers)


def hidden_smoke(path, plan, data, job, summary):
    import numpy as np

    row = data['splits']['train'][0]
    journal = base.entry(path, row, f'hidden-smoke-{job}')
    summary.update(problem=row['id'], journal=str(journal.path))
    model, tokenizer, guard, runtime = capture_model(path, plan)
    summary['runtime'] = runtime
    layers = list(range(plan['config']['selection_max_layer'] + 1))
    cap = capture_one(row, journal, plan, model, tokenizer, guard, layers)
    if not cap:
        raise RuntimeError('Hidden-state Smoke produced no valid decomposition; inspect journal')
    with np.load(cap['features']['path'], allow_pickle=False) as features:
        shapes = {key: list(features[key].shape) for key in features.files}
    if (shapes != {str(i): [len(cap['steps']), plan['config']['hidden_size']] for i in layers}
            or cap['feature_definition'] != FEATURE or cap['metrics']['extra_forward_passes'] != 0
            or cap['metrics']['forward_calls'] != len(cap['generated_ids'])):
        raise ValueError('Hidden-state feature contract failed')
    summary.update(feature_definition=FEATURE, shapes=shapes, feature_positions=cap['feature_positions'],
                   steps=cap['steps'], usage=cap['usage'], capture_metrics=cap['metrics'],
                   peak_memory=guard.snapshot(), feature_archive=cap['features'])


def planner_argv(plan, phase, port):
    conf = plan['config']
    launch_plan = {**plan, 'config': {**conf, 'teacher': conf[phase]}}
    return [*base.server_argv(launch_plan, 'teacher', port), '--quantization', conf['quantization_method']]


def token_lengths(plan, phase, requests):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(plan['planner']['path'], local_files_only=True)
    tokens = []
    for journal, payload, _, _ in requests:
        n = len(tokenizer.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True))
        if n + payload['max_tokens'] > plan['config'][phase]['context']:
            raise ValueError(f'Context overrun for {journal.identity}: {n} + {payload["max_tokens"]}')
        tokens.append(n)
    return tokens


def validate_smoke_response(response, limits):
    from math import isfinite

    usage = response['usage']
    if (response.get('finish_reason') != 'stop' or not isinstance(response.get('content'), str)
            or not response['content'].strip() or type(usage.get('prompt_tokens')) is not int
            or type(usage.get('completion_tokens')) is not int
            or not 0 < usage['completion_tokens'] <= limits['max_tokens']
            or not 0 < usage['prompt_tokens'] <= limits['context'] - limits['max_tokens']
            or not isinstance(usage.get('latency_seconds'), (int, float))
            or not isfinite(usage['latency_seconds']) or usage['latency_seconds'] < 0):
        raise ValueError('Invalid AWQ smoke response, finish reason, or usage')
    return {'generation_passed': True}


def model_load_from_log(log):
    """Elapsed wall seconds between the main rank's vLLM load markers."""
    start = end = None
    marker = re.compile(r'^INFO [0-9-]+ (\d\d):(\d\d):(\d\d) .*?\] (.*)')
    with log.open(errors='replace') as stream:
        for line in stream:
            match = marker.match(line)
            if not match:
                continue
            hh, mm, ss = map(int, match.groups()[:3])
            seconds = 3600 * hh + 60 * mm + ss
            message = match[4]
            if message.startswith('Starting to load model'):
                start = seconds
            elif message.startswith('Loading model weights took') and start is not None:
                end = seconds
                break
    return None if end is None else (end - start) % 86400


def serve_planner(path, plan, requests, phase, port, summary):
    import socket
    import subprocess
    from threading import Event, Thread

    from openai import OpenAI

    conf = plan['config']
    actual_version = metadata.version('vllm')
    if actual_version != conf['vllm']:
        raise ValueError(f'Expected vLLM {conf["vllm"]}, got {actual_version}')
    summary['prompt_tokens_cpu'] = token_lengths(plan, phase, requests)
    devices = base.check_gpus(conf[phase]['tp'])
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
    argv = planner_argv(plan, phase, port)
    log = path / f'{phase}-server-{os.environ["SLURM_JOB_ID"]}-{time.time_ns()}.log'
    memory = dict(samples=0, per_gpu_peak_used_mib={}, sample_interval_seconds=1,
                  scope='allocated devices, sampled across startup and requests')
    summary.update(server_log=str(log), argv=argv, devices=devices, peak_memory=memory,
                   runtime={k: metadata.version(k) for k in ('vllm', 'torch', 'openai', 'transformers')})
    with log.open('x') as stream, OpenAI(base_url=f'http://127.0.0.1:{port}/v1',
                                       api_key='DUMMY', max_retries=0, timeout=600) as client:
        started = time.monotonic()
        server = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT)
        stop = Event()
        worker = Thread(target=base.sample_server_memory, args=(devices, stop, memory), daemon=True)
        worker.start()
        try:
            while time.monotonic() - started < 1800:
                if server.poll() is not None:
                    raise RuntimeError(f'vLLM server exited during startup; see {log}')
                try:
                    models = client.with_options(timeout=3).models.list().data
                except Exception:
                    models = []
                if any(m.id == plan['planner']['model'] for m in models):
                    break
                time.sleep(3)
            else:
                raise RuntimeError(f'vLLM server readiness timed out; see {log}')
            summary['server_start_to_ready_seconds'] = time.monotonic() - started
            for journal, payload, role, row in requests:
                journal.record['server_log'] = str(log)
                validator = (lambda response: validate_smoke_response(response, conf['smoke'])) if phase == 'smoke' else (
                    lambda response: base.validate(response, role, row))
                journal.api(payload, client, validator, server.pid)
        finally:
            stop.set()
            server.terminate()
            try:
                server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            finally:
                worker.join()
                summary['weight_load_seconds'] = model_load_from_log(log)
                summary['weight_load_timing_source'] = 'main rank model-runner log markers, second resolution'
                atomic_save(log.with_suffix('.memory.json'), memory)
                atomic_save(log.with_suffix('.json'), summary)


def planner_smoke(path, plan, job, summary, port):
    conf = plan['config']
    row = {'id': 'single-prompt'}
    journal = base.entry(path, row, f'planner-smoke-{job}')
    payload = dict(model=plan['planner']['model'],
                   messages=[{'role': 'user', 'content': 'What is 2 + 2? Give a one-word answer.'}],
                   max_tokens=conf['smoke']['max_tokens'], temperature=conf['temperature'],
                   top_p=conf['top_p'], seed=conf['seed'])
    summary['journal'] = str(journal.path)
    serve_planner(path, plan, [(journal, payload, 'smoke', row)], 'smoke', port, summary)
    response = base.result(journal)
    summary.update(usage=response['usage'], response=response['content'], finish_reason=response['finish_reason'])
    if summary['peak_memory']['samples'] == 0 or summary['peak_memory'].get('error'):
        raise RuntimeError('GPU memory telemetry incomplete; inspect smoke record')
    summary['oom_observed'] = False


def run_smoke(path, plan, data, phase, job, port):
    state_path = smoke_path(path, phase, job)
    if state_path.exists():
        raise FileExistsError(f'Existing smoke result is protected: {state_path}')
    report = dict(passed=False, phase=phase, job=job, run=plan['fingerprint'], planner=plan['planner'])
    atomic_save(state_path, seal(report))
    try:
        if phase == 'planner-smoke':
            planner_smoke(path, plan, job, report, port)
        else:
            hidden_smoke(path, plan, data, job, report)
        report['passed'] = True
    except (Exception, StopRequested) as exc:
        report['error'] = dict(type=type(exc).__name__, message=str(exc))
        log = report.get('server_log')
        if log and Path(log).is_file():
            with Path(log).open('rb') as stream:
                stream.seek(max(0, Path(log).stat().st_size - 256_000))
                tail = stream.read().decode(errors='replace').lower()
            if 'out of memory' in tail or 'outofmemoryerror' in tail:
                report['oom_observed'] = True
        raise
    finally:
        atomic_save(state_path, seal(report))
        print(state_path, flush=True)


def teacher(path, plan, data, rows, retry_failed, port):
    pending = []
    for request in base.api_requests(path, plan, data, rows, 'teacher'):
        journal, payload, role, row = request
        base.guard_retry(journal, retry_failed)
        if journal.record['stage'].get('request', payload) != payload:
            raise ValueError('Frozen Teacher payload changed')
        if base.status(journal) == 'response_received':
            journal.api(payload, None, lambda r: base.validate(r, role, row))
        elif base.status(journal) != 'success':
            pending.append(request)
    if pending:
        serve_planner(path, plan, pending, 'teacher', port, {})


def position_diagnostic(path, plan, data):
    from ..common import project_credits

    rows = base.training_rows(path, data, 'train')
    means = base.position_table(rows)
    counts = {n: sum(len(r['teacher']['credits']) == n for r in rows) for n in means}
    by_n = {}
    for n in range(2, 6):
        old = plan['positions'].get(str(n), [1.] * n)
        new = means.get(n, [1.] * n)
        projected = [project_credits(x)['credits'] for x in (old, new)]
        by_n[n] = dict(train_count=counts.get(n, 0), old_raw=old, new_raw=new,
                       old_projected=projected[0], new_projected=projected[1],
                       delta_pp=[b - a for a, b in zip(*projected)])
    atomic_save(path / 'position_train_diagnostic.json',
                dict(run=plan['fingerprint'], used_for_main_pilot=False, by_step_count=by_n))


def analyze(path, plan, data):
    base.analyze(path, plan, data)
    report_path = path / 'comparison.json'
    report = read(report_path)
    report['planner'] = plan['planner']
    report['solver'] = plan['solver']
    for row in report['records']:
        count = row['step_count']
        arm = row['arm']
        weights = None
        if count and arm == 'uniform':
            weights = [1.] * count
        elif count and arm == 'position':
            weights = plan['positions'].get(str(count), [1.] * count)
        elif count and arm == 'teacher':
            weights = row['allocation']['credits']
        elif count and arm == 'ridge' and row['ridge_prediction']:
            weights = row['ridge_prediction']['raw']
        row['raw_weights_or_credits'] = weights
    atomic_save(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'capture-check', 'planner-smoke', 'hidden-smoke',
                        'capture', 'teacher', 'fit', 'predict', 'solver', 'analyze'))
    parser.add_argument('--split', choices=('training', 'evaluation'))
    parser.add_argument('--planner-smoke-job')
    parser.add_argument('--hidden-smoke-job')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if (args.phase in ('capture', 'teacher')) != bool(args.split):
        parser.error('--split is required only for capture and teacher')
    plan = prepare()
    path = output_path(plan)
    phase = args.phase
    if phase == 'check':
        generation_ok = (metadata.version('vllm') == plan['config']['vllm']
                         and evaluator_info('original') == plan['evaluator']
                         and all(metadata.version(k) == v for k, v in plan['solver_packages'].items()))
        capture_distributions = {d.metadata['Name'].lower(): d.version for d in
                                 metadata.distributions(path=[str(OUT / 'capture_packages')])}
        print(json.dumps(dict(planner=plan['planner'], solver=plan['solver'], output=str(path),
                              generation_cpu_preflight=generation_ok,
                              capture_target_autoawq=capture_distributions.get('autoawq')), indent=2))
        return 0 if generation_ok else 2
    if phase == 'capture-check':
        print(json.dumps(check_capture_runtime(plan), indent=2))
        return 0
    gpu_phases = ('planner-smoke', 'hidden-smoke', 'capture', 'teacher', 'solver')
    job = os.environ.get('SLURM_JOB_ID')
    if phase in gpu_phases and not job:
        parser.error('GPU phases require a user-submitted Slurm allocation')
    data = validate_data(read(base.DATA))
    if data['fingerprint'] != plan['data']:
        raise ValueError('Frozen data changed')
    evaluation = data['splits']['evaluation']
    rows = data['splits']['train'] + data['splits']['validation'] if args.split == 'training' else evaluation
    with lock(path / 'writer'), termination_handler():
        saved = path / 'plan.json'
        if saved.exists():
            if verify(read(saved)) != plan:
                raise ValueError('Frozen AWQ experiment plan changed')
        elif phase == 'planner-smoke':
            atomic_save(saved, plan)
        else:
            raise ValueError('Run Planner generation Smoke first')
        if phase != 'planner-smoke':
            qualification(path, plan, 'planner-smoke', args.planner_smoke_job)
        if phase not in ('planner-smoke', 'hidden-smoke'):
            qualification(path, plan, 'hidden-smoke', args.hidden_smoke_job)
        if phase in ('planner-smoke', 'hidden-smoke'):
            run_smoke(path, plan, data, phase, job, args.port)
        elif phase == 'capture':
            capture(path, plan, rows, args.split, args.retry_failed)
        elif phase == 'teacher':
            if args.split == 'evaluation':
                base.probe_info(path, plan)
            teacher(path, plan, data, rows, args.retry_failed, args.port)
        elif phase == 'fit':
            base.fit(path, plan, data)
            position_diagnostic(path, plan, data)
        elif phase == 'predict':
            base.predict_eval(path, plan, rows)
        elif phase == 'solver':
            base.serve(path, plan, data, rows, 'solver', args.retry_failed, args.port)
        else:
            analyze(path, plan, data)
        stage_names = {'capture': ('capture',), 'teacher': ('teacher',), 'predict': ('ridge_prediction',),
                       'solver': ('vanilla', 'solver_teacher', 'uniform', 'position', 'ridge')}.get(phase, ())
        incomplete = [(r['id'], name) for r in rows for name in stage_names
                      if base.status(base.entry(path, r, name)) != 'success']
        if incomplete:
            print('Incomplete stage records', incomplete)
            return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
