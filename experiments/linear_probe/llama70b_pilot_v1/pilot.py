"""CPU preflight and staged frozen-five Planner / Solver execution."""
import argparse
import csv
import importlib.metadata as metadata
import json
import os
import re
import socket
import subprocess
import time
from threading import Event, Thread
from pathlib import Path

from ..common import (FEATURE, LEVEL_WORDS, ROOT, allocate_words, credit_contract,
                      decomp_messages, digest, file_hash, project_credits, read, seal,
                      validate_data, verify)
from ..credit_a2000_tp4.teacher import payload_for
from ..credit_v1.train import fit_grid
from ..followup_v1.client import validate
from ..learning import predict
from ..resources import parse_nodes, validate_allocation
from ..solver_y1_v1.gpu_mapping import check_visible, resolve_mapping
from ..solver_y1_v1.identity import discover
from ..solver_y3_500_v1.runner import Journal, position_table, solver_payload
from experiment_state import atomic_save, attempt_cost, lock, termination_handler
from math_answer_eval import evaluator_info

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'runs'
OUT = RUNS / HERE.name
DATA = RUNS / 'pilot_v1/data.json'
OLD_PROBE = RUNS / 'credit_a2000_tp4/probe_v1/metadata.json'
OLD_TRAIN = RUNS / 'credit_a2000_tp4/train_labeled.json'
OLD_AUDIT = RUNS / 'solver_y1_v1/audit_221040.json'
OLD_RESULTS = RUNS / 'solver_y1_v1/responses_solver_221051_main.json'
OLD_SERVER = RUNS / 'solver_y1_v1/server_solver_221051_main.json'
ARMS = ('vanilla', 'teacher', 'uniform', 'position', 'ridge')


def snapshot(conf, model, revision):
    if not re.fullmatch('[0-9a-f]{40}', revision or ''):
        raise ValueError(f'Require explicit snapshot commit for {model}')
    path = Path(conf['hub']) / ('models--' + model.replace('/', '--')) / 'snapshots' / revision
    index = path / 'model.safetensors.index.json'
    shards = sorted(set(read(index)['weight_map'].values()))
    files = [path / name for name in shards]
    if not files or any(not f.is_file() or not f.stat().st_size for f in files):
        raise ValueError(f'Missing model shards in {path}')
    small = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json')
    return dict(model=model, revision=revision, path=str(path),
                files={name: file_hash(path / name) for name in (*small, index.name)},
                shards={p.name: [p.resolve().name, p.stat().st_size] for p in files},
                weight_bytes=sum(p.stat().st_size for p in files))


def baseline(conf):
    data = validate_data(read(DATA))
    probe, train, audit, results, server = map(
        lambda p: verify(read(p)), (OLD_PROBE, OLD_TRAIN, OLD_AUDIT, OLD_RESULTS, OLD_SERVER))
    expected = ['EleutherAI/hendrycks_math@' + conf['dataset_revision'] + '/' + name
                for name in conf['eval_suffixes']]
    splits = data['splits']
    all_rows = data['benchmarks'] + [r for rows in splits.values() for r in rows]
    if (len({r['id'] for r in all_rows}) != len(all_rows)
            or [len(splits[k]) for k in ('train', 'validation', 'evaluation')] != [24, 6, 5]
            or [r['id'] for r in splits['evaluation']] != expected
            or [r['level'] for r in splits['evaluation']] != list(range(1, 6))):
        raise ValueError('Frozen split or ordered evaluation mapping changed')
    if (not results['passed'] or results['audit_fingerprint'] != audit['fingerprint']
            or server['audit_fingerprint'] != audit['fingerprint']
            or {(r['id'], r['arm']) for r in results['records']} != {(i, a) for i in expected for a in ARMS}):
        raise ValueError('Cannot bind original 25 responses to frozen five')
    by_id = {r['id']: r for r in audit['solver_requests']}
    old_vanilla = {r['id']: r['stage'] for r in results['records'] if r['arm'] == 'vanilla'}
    for row in splits['evaluation']:
        old = by_id[row['id']]
        if (old_vanilla[row['id']]['request'] != old['requests']['vanilla']
                or old['answer'] != row['answer'] or
                old['requests']['vanilla'] != solver_payload(row, [], 'vanilla', [], conf['seed'])):
            raise ValueError('Original Vanilla payload or answer changed')
    if (train['fingerprint'] != probe['train_fingerprint']
            or train['data_fingerprint'] != data['fingerprint']
            or {r['problem_hash'] for r in train['records']} != {r['problem_hash'] for r in splits['train']}):
        raise ValueError('Old Position source is not the frozen train split')
    if probe['feature_dimension'] == conf['hidden_size']:
        raise ValueError('Unexpected feature dimensions in the frozen baseline')
    for key in ('model', 'revision', 'tp', 'context', 'max_tokens'):
        if conf['solver'][key] != server['profile'][key]:
            raise ValueError('Solver protocol differs from the original')
    return data, probe, position_table(train['records']), audit


def prepare(revision):
    conf = read(HERE / 'protocol.json')
    data, old_probe, positions, audit = baseline(conf)
    solver = snapshot(conf, conf['solver']['model'], conf['solver']['revision'])
    awq = snapshot(conf, *conf['local_awq'])
    planner = snapshot(conf, conf['planner'], revision) if revision else None
    if planner:
        model = read(Path(planner['path']) / 'config.json')
        if (model['model_type'] != 'llama' or model['hidden_size'] != conf['hidden_size']
                or model['num_hidden_layers'] != conf['layers'] or model.get('quantization_config')
                or planner['weight_bytes'] < 120 * 2**30):
            raise ValueError('Require dense Llama-3.3-70B checkpoint')
    paths = [DATA, OLD_PROBE, OLD_TRAIN, OLD_AUDIT, OLD_RESULTS, OLD_SERVER]
    paths += list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [ROOT / p for p in (
        'experiments/linear_probe/common.py', 'experiments/linear_probe/capture.py',
        'experiments/linear_probe/safety.py', 'experiments/linear_probe/learning.py',
        'experiments/linear_probe/resources.py', 'utils/qwen_math_parser.py',
        'experiments/linear_probe/solver_y1_v1/gpu_mapping.py',
        'experiments/linear_probe/solver_y1_v1/identity.py',
        'experiments/linear_probe/credit_v1/train.py', 'experiments/linear_probe/credit_a2000_tp4/teacher.py',
        'experiments/linear_probe/solver_y3_500_v1/runner.py', 'experiments/linear_probe/followup_v1/client.py',
        'experiments/llama_qwq/experiment_state.py', 'experiments/llama_qwq/math_answer_eval.py',
        'experiments/llama_qwq/run_planner.py', 'experiments/llama_qwq/run_solver_compare.py',
        'dataset/break_down_question.py', 'dataset/math_dataset.py')]
    return seal(dict(config=conf, data=data['fingerprint'], evaluation_ids=[
        r['id'] for r in data['splits']['evaluation']], planner=planner, cached_awq=awq, solver=solver,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)},
        positions={str(n): v for n, v in positions.items()}, alphas=old_probe['alphas'],
        previous_dimension=old_probe['feature_dimension'], feature=FEATURE, evaluator=audit['evaluator'],
        solver_packages=audit['legacy_solver_config']['generation_packages']))


def run_path(plan):
    path = OUT / plan['fingerprint']
    if path.resolve() != path:
        raise ValueError('Experiment output may not redirect through a symlink')
    return path


def entry(path, row, stage_name):
    directory = path / stage_name
    if directory.resolve() != directory:
        raise ValueError('Stage output may not redirect through a symlink')
    return Journal(directory, dict(run=path.name, problem=row['id'], stage=stage_name))


def status(journal):
    return journal.record['stage']['status']


def result(journal):
    if status(journal) != 'success':
        raise ValueError(f'Missing successful dependency {journal.identity}')
    return journal.record['stage']['result']


def guard_retry(journal, retry_failed):
    if Path(str(journal.path) + '.tmp').exists():
        raise ValueError(f'Uncommitted journal at {journal.path}.tmp')
    if status(journal) not in ('pending', 'blocked', 'success', 'response_received') and not retry_failed:
        raise ValueError(f'Inspect {journal.path}; use --retry-failed to retry this stage')


def credits_for(n, arm, positions, teacher=None, ridge=None):
    if arm == 'teacher':
        return credit_contract(teacher, n)
    if arm == 'ridge':
        return credit_contract(ridge, n)
    return project_credits(positions.get(str(n), [1.] * n) if arm == 'position' else [1.] * n)['credits']


class CaptureMemory:
    """Per-GPU allocator telemetry for the layer-sharded HF model."""
    def __init__(self, torch):
        self.cuda = torch.cuda
        self.limit_gib = 22.5
        self.devices = range(self.cuda.device_count())

    def snapshot(self):
        peaks = {str(i): self.cuda.max_memory_reserved(i) for i in self.devices}
        return {'peak_reserved_bytes': max(peaks.values()), 'per_gpu_peak_reserved_bytes': peaks}

    def check(self, phase):
        from ..safety import MemoryLimitExceeded
        memory = self.snapshot()
        if memory['peak_reserved_bytes'] > self.limit_gib * 2**30:
            raise MemoryLimitExceeded(phase, memory, self.limit_gib)

    def begin(self):
        for i in self.devices:
            self.cuda.reset_peak_memory_stats(i)
        self.start = self.snapshot()
        self.check('before_generation')


def capture(path, plan, rows, split, retry_failed):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..safety import guarded_generate

    candidates = [(r, entry(path, r, 'capture')) for r in rows]
    pending = [(r, j) for r, j in candidates if status(j) != 'success']
    for _, j in candidates:
        guard_retry(j, retry_failed)
    if not pending:
        return
    conf = plan['config']
    chosen = probe_info(path, plan)['best_layer_idx'] if split == 'evaluation' else None
    layers = [chosen] if chosen is not None else list(range(conf['selection_max_layer'] + 1))
    devices_info = check_gpus(8)
    guard = CaptureMemory(torch)
    model_path = plan['planner']['path']
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.float16,
        device_map='balanced', max_memory={i: '20GiB' for i in guard.devices},
        attn_implementation='eager').eval()
    devices = set(model.hf_device_map.values())
    if devices != set(guard.devices):
        raise ValueError(f'Require all 8 GPUs and no CPU/disk offload, got {devices}')
    guard.check('model_load')
    job = os.environ['SLURM_JOB_ID']
    atomic_save(path / f'capture-{job}-{time.time_ns()}.json', dict(
        job=job, devices=devices_info, device_map=model.hf_device_map, weight_load_seconds=time.monotonic()-started,
        torch=str(torch.__version__), cuda=torch.version.cuda, accelerate=metadata.version('accelerate'),
        transformers=metadata.version('transformers'), memory=guard.snapshot()))
    for row, j in pending:
        s = j.record['stage']
        messages = decomp_messages(row)
        if s.get('request', messages) != messages:
            raise ValueError('Capture request changed')
        for a in s['attempts']:
            if a['status'] == 'in_flight':
                a.update(status='interrupted', cost_unknown=True)
        attempt = dict(status='in_flight', usage={}, job=os.environ.get('SLURM_JOB_ID'))
        s['attempts'].append(attempt)
        s.update(request=messages, status='running')
        j.save()
        outcome = guarded_generate(model, tok, messages, guard, layers, seed=conf['seed'],
                                   max_new_tokens=conf['capture_max_tokens'], hidden_size=conf['hidden_size'])
        cap = outcome.pop('result')
        attempt.update(outcome)
        attempt['usage'] = cap['usage'] if cap else dict(
            prompt_tokens=outcome['prompt_tokens'], completion_tokens=outcome['completion_tokens'],
            latency_seconds=outcome['diagnostics'].get('generation_seconds'))
        s['status'] = 'error'
        if cap:
            features = cap.pop('features')
            feature_path = j.path.with_suffix(f'.{len(s["attempts"])}.npz')
            with feature_path.open('xb') as stream:
                np.savez_compressed(stream, **{str(layer): np.asarray(
                    [f[str(layer)] for f in features], dtype=np.float32) for layer in layers})
                stream.flush()
                os.fsync(stream.fileno())
            cap['features'] = dict(path=str(feature_path), sha256=file_hash(feature_path), n_steps=len(features))
            cap['steps_fingerprint'] = digest(cap['steps'])
            s.update(status='success', result=cap)
        j.save()
        if outcome['stop_required']:
            raise RuntimeError('Capture interrupted or memory guard triggered; inspect journal')


def training_rows(path, data, split):
    rows = []
    for row in data['splits'][split]:
        cap = result(entry(path, row, 'capture'))
        label = entry(path, row, 'teacher')
        result(label)
        if label.record['stage']['request'] != teacher_payload(row, cap, data, read(path / 'plan.json')):
            raise ValueError('Training label was not generated for this decomposition')
        rows.append(dict(capture=cap, teacher=label.record['stage']['parsed'],
                         problem_hash=row['problem_hash']))
    return rows


def probe_info(path, plan):
    meta = verify(read(path / 'ridge.json'))
    if (meta['run'] != plan['fingerprint'] or meta['dimension'] != plan['config']['hidden_size']
            or meta['artifact_sha256'] != file_hash(path / meta['artifact'])):
        raise ValueError('Ridge artifact does not match the 70B run')
    return meta


def fit(path, plan, data):
    import joblib
    from ..credit_v1.train import cached

    if (path / 'ridge.json').exists():
        probe_info(path, plan)
        return
    groups = [training_rows(path, data, split) for split in ('train', 'validation')]
    sets = [{row['problem_hash'] for row in rows} for rows in groups]
    evaluation = {r['problem_hash'] for r in data['splits']['evaluation']}
    if sets[0] & sets[1] or (sets[0] | sets[1]) & evaluation:
        raise ValueError('Ridge split overlap')
    start = time.perf_counter()
    train, val = map(cached, groups)
    pipeline, selection = fit_grid(train, val, range(plan['config']['selection_max_layer'] + 1), plan['alphas'])
    if pipeline.n_features_in_ != plan['config']['hidden_size']:
        raise ValueError('Wrong Ridge feature dimension')
    artifact = f'ridge-{time.time_ns()}.joblib'
    with (path / artifact).open('xb') as stream:
        joblib.dump(pipeline, stream)
        stream.flush()
        os.fsync(stream.fileno())
    atomic_save(path / 'ridge.json', seal(dict(**selection, artifact=artifact, run=plan['fingerprint'],
        dimension=pipeline.n_features_in_, artifact_sha256=file_hash(path / artifact),
        train_hashes=sorted(sets[0]), validation_hashes=sorted(sets[1]), fit_seconds=time.perf_counter()-start,
        sklearn=metadata.version('scikit-learn'), numpy=metadata.version('numpy'))))


def predict_eval(path, plan, rows):
    import joblib

    meta = probe_info(path, plan)
    if meta['sklearn'] != metadata.version('scikit-learn'):
        raise ValueError('Require the fit environment for Ridge prediction')
    model = joblib.load(path / meta['artifact'])
    if model.n_features_in_ != plan['config']['hidden_size']:
        raise ValueError('Wrong Ridge feature dimension')
    for row in rows:
        cap = entry(path, row, 'capture')
        pred = entry(path, row, 'ridge_prediction')
        if status(cap) != 'success' or status(pred) == 'success':
            continue
        prediction = predict(model, {'capture': result(cap)}, meta['best_layer_idx'])
        pred.record['stage'].update(status='success', result=prediction,
                                    steps_fingerprint=result(cap)['steps_fingerprint'])
        pred.save()


def teacher_payload(row, cap, data, plan):
    payload = payload_for(row, {'capture': cap}, data)
    return {**payload, 'model': plan['planner']['model']}


def api_requests(path, plan, data, rows, phase):
    for index, row in enumerate(rows):
        c = entry(path, row, 'capture')
        cap = result(c) if status(c) == 'success' else None
        if phase == 'teacher':
            j = entry(path, row, 'teacher')
            if cap:
                yield j, teacher_payload(row, cap, data, plan), 'teacher', {'n_steps': len(cap['steps'])}
            continue
        t = entry(path, row, 'teacher')
        p = entry(path, row, 'ridge_prediction')
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            j = entry(path, row, arm if arm != 'teacher' else 'solver_teacher')
            if arm != 'vanilla' and (not cap or arm == 'teacher' and status(t) != 'success'
                                    or arm == 'ridge' and status(p) != 'success'):
                continue
            if arm == 'ridge' and p.record['stage']['steps_fingerprint'] != cap['steps_fingerprint']:
                raise ValueError('Ridge prediction steps changed')
            steps = [] if arm == 'vanilla' else cap['steps']
            credits = credits_for(len(steps), arm, plan['positions'],
                                  t.record['stage'].get('parsed', {}).get('credits'),
                                  p.record['stage'].get('result', {}).get('credits')) if steps else None
            total = LEVEL_WORDS[row['level']] if steps else None
            budgets = allocate_words(credits, total, 'constant') if steps else []
            allocation = dict(credits=credits, total_words=total, budgets_words=budgets, steps=steps,
                              steps_fingerprint=digest(steps) if steps else None)
            if j.record.get('allocation', allocation) != allocation:
                raise ValueError('Solver allocation changed on resume')
            j.record['allocation'] = allocation
            yield j, solver_payload(row, steps, arm, budgets, plan['config']['seed']), 'solver', row


def check_gpus(count):
    environment = {name: os.environ.get(name) for name in (
        'SLURM_JOB_ID', 'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'CUDA_VISIBLE_DEVICES',
        'CUDA_DEVICE_ORDER', 'SLURM_JOB_NUM_NODES', 'SLURMD_NODENAME',
        'SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE')}
    assigned_ids = environment['SLURM_JOB_GPUS']
    if not assigned_ids or not assigned_ids.strip():
        raise ValueError('SLURM_JOB_GPUS is required to verify this GPU allocation')
    node = environment['SLURMD_NODENAME']
    if not node:
        raise ValueError('SLURMD_NODENAME is required to verify this GPU allocation')
    nodes = parse_nodes(subprocess.check_output(['scontrol', 'show', 'node', node, '-o'], text=True))
    cpus = int(environment['SLURM_CPUS_PER_TASK'])
    memory = int(environment['SLURM_MEM_PER_NODE'])
    if len(nodes) != 1 or nodes[0]['name'] != node or memory < (192 if count == 8 else 64)*1024:
        raise ValueError('Require explicit node RAM allocation for this model phase')
    limits = validate_allocation(nodes[0], count, cpus, memory)
    print('Node allocation and limits', node, cpus, memory, limits, flush=True)
    import torch

    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free',
                                        '--format=csv,noheader'], text=True)
    # Numeric CUDA ordinals can be local to the job cgroup. Use GRES and
    # independent physical identity evidence to resolve the Slurm IDs.
    evidence = {'environment': environment}
    print('GPU allocation environment', environment, flush=True)
    discover(evidence, inventory, nodes[0]['gpus'], node)
    mapping = resolve_mapping(assigned_ids, inventory, evidence['identity_inventory'])
    if torch.cuda.device_count() != count:
        raise ValueError('Unexpected CUDA-visible GPU count')
    devices = []
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        if props.name != 'NVIDIA GeForce RTX 3090' or not 23*2**30 <= total <= 25*2**30 or free < 22*2**30:
            raise ValueError(f'Require {count} RTX 3090s with at least 22 GiB free each')
        devices.append(dict(uuid=str(props.uuid), name=props.name, total_bytes=total, free_bytes=free))
    verified = check_visible(mapping, [d['uuid'] for d in devices])
    for i in range(count):
        with torch.cuda.device(i):
            trial = torch.empty(1, device=f'cuda:{i}')
            torch.cuda.synchronize(i)
            del trial
            torch.cuda.empty_cache()
    print('Verified GPU mapping', verified, flush=True)
    print('Allocated GPUs', devices, flush=True)
    return devices


def server_argv(plan, phase, port):
    conf = plan['config']
    role = conf[phase]
    identity = plan['planner' if phase == 'teacher' else 'solver']
    py = Path(conf['envs']) / 'vllm_server/bin/python'
    return [str(py), '-m', 'vllm.entrypoints.openai.api_server', '--model', identity['path'],
            '--served-model-name', identity['model'], '--tensor-parallel-size', str(role['tp']),
            '--distributed-executor-backend', 'mp', '--dtype', conf['dtype'],
            '--max-model-len', str(role['context']), '--max-num-seqs', '1',
            '--gpu-memory-utilization', str(conf['gpu_memory_utilization']), '--seed', str(conf['seed']),
            '--host', '127.0.0.1', '--port', str(port)]


def sample_server_memory(devices, stop, telemetry):
    uuids = [d['uuid'] if d['uuid'].startswith('GPU-') else 'GPU-' + d['uuid'] for d in devices]
    peaks = telemetry['per_gpu_peak_used_mib']
    while not stop.is_set():
        try:
            output = subprocess.check_output(['nvidia-smi', '-i', ','.join(uuids),
                '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True, timeout=5)
            samples = {uuid: int(used) for uuid, used in (line.split(', ') for line in output.splitlines())}
            if set(samples) != set(uuids):
                raise ValueError('Incomplete GPU memory sample')
            for uuid, used in samples.items():
                peaks[uuid] = max(peaks.get(uuid, 0), used)
            telemetry['samples'] += 1
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            telemetry['error'] = type(exc).__name__
            return
        stop.wait(1)


def serve(path, plan, data, rows, phase, retry_failed, port):
    from openai import OpenAI

    if phase == 'solver' and evaluator_info('original') != plan['evaluator']:
        raise ValueError('Original evaluator fingerprint differs')
    pending = []
    for request in api_requests(path, plan, data, rows, phase):
        j, payload, _, _ = request
        guard_retry(j, retry_failed)
        if j.record['stage'].get('request', payload) != payload:
            raise ValueError('Frozen API payload changed')
        if status(j) == 'response_received':
            _, _, role, row = request
            j.api(payload, None, lambda response: validate(response, role, row))
        elif status(j) != 'success':
            pending.append(request)
    if not pending:
        return
    if metadata.version('vllm') != '0.6.6.post1':
        raise ValueError('Require frozen vLLM version 0.6.6.post1')
    if phase == 'solver':
        packages = {name: metadata.version(name) for name in plan['solver_packages']}
        if packages != plan['solver_packages']:
            raise ValueError('Original Solver package versions differ')
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import EngineArgs

    identity = plan['planner' if phase == 'teacher' else 'solver']
    if EngineArgs(model=identity['path']).enable_prefix_caching is not False:
        raise ValueError('Require original prefix-cache setting')
    tokenizer = AutoTokenizer.from_pretrained(identity['path'], local_files_only=True)
    for j, payload, _, _ in pending:
        count = len(tokenizer.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True))
        if count + payload['max_tokens'] > plan['config'][phase]['context']:
            raise ValueError(f'Request exceeds the configured context: {j.identity}')
    devices_info = check_gpus(plan['config'][phase]['tp'])
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
    argv = server_argv(plan, phase, port)
    job = os.environ['SLURM_JOB_ID']
    log = path / f'{phase}-{job}-{time.time_ns()}.log'
    with log.open('x') as stream, OpenAI(base_url=f'http://127.0.0.1:{port}/v1',
                                       api_key='DUMMY', max_retries=0, timeout=600) as client:
        server = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT)
        stop = Event()
        telemetry = dict(samples=0, per_gpu_peak_used_mib={}, sample_interval_seconds=1,
                         scope='allocated devices, sampled for the entire server session')
        memory_worker = Thread(target=sample_server_memory, args=(devices_info, stop, telemetry), daemon=True)
        memory_worker.start()
        try:
            started = time.monotonic()
            while time.monotonic() - started < 1800:
                if server.poll() is not None:
                    raise RuntimeError(f'vLLM exited early. See {log}')
                try:
                    models = client.with_options(timeout=3).models.list().data
                except Exception:
                    models = []
                if all(any(m.id == payload['model'] for m in models) for _, payload, _, _ in pending):
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f'vLLM readiness timed out. See {log}')
            atomic_save(log.with_suffix('.json'), dict(argv=argv, job=job, devices=devices_info, vllm=metadata.version('vllm'),
                        torch=metadata.version('torch'), transformers=metadata.version('transformers'),
                        startup_seconds=time.monotonic()-started))
            for j, payload, role, row in pending:
                j.record['server_log'] = str(log)
                j.api(payload, client, lambda response: validate(response, role, row), server.pid)
        finally:
            stop.set()
            server.terminate()
            memory_worker.join()
            atomic_save(log.with_suffix('.memory.json'), telemetry)
            try:
                server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def analyze(path, plan, data):
    records = []
    old = {(r['id'], r['arm']): r['stage'] for r in verify(read(OLD_RESULTS))['records']}
    for row in data['splits']['evaluation']:
        d = entry(path, row, 'capture').record['stage']
        t = entry(path, row, 'teacher').record['stage']
        p = entry(path, row, 'ridge_prediction').record['stage']
        for arm in ARMS:
            j = entry(path, row, arm if arm != 'teacher' else 'solver_teacher')
            s = j.record['stage']
            allocation = j.record.get('allocation', {})
            stages = {'solver': s}
            if arm != 'vanilla':
                stages['decomposition'] = d
            if arm == 'teacher':
                stages['credit_assessment'] = t
            dependency_failed = any(x['status'] != 'success' for k, x in stages.items() if k != 'solver')
            dependency_failed |= arm == 'ridge' and p['status'] != 'success'
            completion = s.get('result', {})
            server_memory = {}
            for role, journal in [('solver', j), ('teacher', entry(path, row, 'teacher'))]:
                log = journal.record.get('server_log')
                if log and (role == 'solver' or arm == 'teacher'):
                    mem_path = Path(log).with_suffix('.memory.json')
                    if mem_path.is_file():
                        server_memory[role] = read(mem_path)
            answer_eval = s.get('parsed', {}).get('answer_evaluation', {})
            total_words = allocation.get('total_words')
            words = len(completion.get('content', '').split()) if completion else None
            excess = max(0, words - total_words) if total_words and completion.get('finish_reason') == 'stop' else None
            metrics = d.get('result', {}).get('metrics', {}) if arm != 'vanilla' else {}
            hidden_keys = ('hidden_retention_seconds', 'alignment_seconds', 'feature_transfer_seconds',
                           'feature_validation_seconds', 'extra_forward_passes', 'feature_forward_input_tokens')
            previous = old[row['id'], arm]
            usage = completion.get('usage')
            if usage and all(isinstance(usage.get(k), int) for k in ('prompt_tokens', 'completion_tokens')):
                usage = {**usage, 'total_tokens': usage['prompt_tokens'] + usage['completion_tokens']}
            tokens = usage.get('completion_tokens') if usage else None
            token_cap_excess = max(0, tokens - plan['config']['solver']['max_tokens']) if tokens is not None else None
            records.append(dict(id=row['id'], level=row['level'], arm=arm, answer_evaluation=answer_eval,
                correct=answer_eval.get('status') == 'correct', request_status=(
                    'blocked' if s['status'] == 'pending' and dependency_failed else s['status']),
                final_response=completion.get('content'), finish_reason=completion.get('finish_reason'),
                allocation=allocation, step_count=len(allocation.get('steps', [])),
                completion_words=words, word_excess=excess, word_budget_exceeded=None if excess is None else excess > 0,
                stage_costs={name: attempt_cost([x]) for name, x in stages.items()},
                stage_status={name: x['status'] for name, x in stages.items()},
                total_cost=attempt_cost(list(stages.values())),
                planner_calls=sum(len(x['attempts']) for k, x in stages.items() if k != 'solver'),
                hidden={k: metrics.get(k) for k in hidden_keys} if metrics else None,
                capture_memory=d['attempts'][-1].get('memory') if metrics and d['attempts'] else None,
                server_memory=server_memory,
                ridge_prediction=p.get('result') if arm == 'ridge' else None, end_to_end_seconds=None,
                solver_cap_excess_tokens=token_cap_excess,
                old_solver_usage=previous.get('result', {}).get('usage'), solver_usage=usage,
                old_answer_evaluation=previous.get('parsed', {}).get('answer_evaluation')))
    by_arm = {}
    for arm in ARMS:
        cohort = [r for r in records if r['arm'] == arm]
        measured = [r for r in cohort if r['word_excess'] is not None]
        by_arm[arm] = dict(accuracy=sum(r['correct'] for r in cohort) / len(cohort),
                          successes=sum(r['request_status'] == 'success' for r in cohort),
                          undetermined=sum(r['answer_evaluation'].get('status') == 'undetermined' for r in cohort),
                          truncated=sum(r['finish_reason'] == 'length' for r in cohort),
                          word_budget_measured=len(measured), word_budget_met=sum(r['word_excess'] == 0 for r in measured),
                          failed_ids=[r['id'] for r in cohort if r['request_status'] != 'success'])
        by_arm[arm]['all_attempts'] = {}
        for name in ('solver', 'decomposition', 'credit_assessment', 'total'):
            costs = [r['total_cost'] if name == 'total' else r['stage_costs'][name]
                     for r in cohort if name == 'total' or name in r['stage_costs']]
            by_arm[arm]['all_attempts'][name] = dict(calls=sum(c['attempts'] for c in costs))
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'latency_seconds'):
                by_arm[arm]['all_attempts'][name][key] = {
                    metric: sum(c[key][metric] for c in costs)
                    for metric in ('known_sum', 'missing_attempts')}
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'latency_seconds'):
            values = [r['solver_usage'][key] for r in cohort if r['request_status'] == 'success'
                      and r['solver_usage'] and r['solver_usage'].get(key) is not None]
            by_arm[arm][key] = dict(known_sum=sum(values), measured=len(values))
    atomic_save(path / 'comparison.json', dict(run=plan['fingerprint'], methods=by_arm, records=records,
                complete=all(r['request_status'] == 'success' for r in records),
                shared_decomposition_cost_is_attributed_per_arm=True, staged_latency_is_not_end_to_end=True))
    fields = ['id', 'level', 'arm', 'request_status', 'correct', 'finish_reason', 'step_count',
              'completion_words', 'word_excess', 'planner_calls', 'solver_input_tokens', 'solver_output_tokens']
    with (path / 'comparison.csv.tmp').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in records:
            usage = r['solver_usage'] or {}
            writer.writerow({**r, 'solver_input_tokens': usage.get('prompt_tokens'),
                             'solver_output_tokens': usage.get('completion_tokens')})
    (path / 'comparison.csv.tmp').replace(path / 'comparison.csv')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('check', 'capture', 'teacher', 'fit', 'predict', 'solver', 'analyze'))
    cli.add_argument('--planner-revision', default=os.environ.get('PLANNER_REVISION'))
    cli.add_argument('--split', choices=('training', 'evaluation'))
    cli.add_argument('--port', type=int, default=8000)
    cli.add_argument('--retry-failed', action='store_true')
    args = cli.parse_args()
    if (args.phase in ('capture', 'teacher')) != bool(args.split):
        cli.error('--split is required only for capture and teacher')
    plan = prepare(args.planner_revision)
    if args.phase == 'check':
        evaluator_matches = evaluator_info('original') == plan['evaluator']
        packages_match = all(metadata.version(name) == version for name, version in plan['solver_packages'].items())
        ready = bool(plan['planner'] and evaluator_matches and packages_match)
        print(json.dumps(dict(plan=plan, output=str(run_path(plan)),
              state='CHECKED' if ready else 'BLOCKED',
              planner_snapshot_checked=bool(plan['planner']), current_evaluator_matches=evaluator_matches,
              solver_packages_match=packages_match), indent=2))
        return 0 if ready else 2
    if plan['planner'] is None:
        cli.error('Provide the installed official snapshot commit via --planner-revision or PLANNER_REVISION')
    if args.phase in ('capture', 'teacher', 'solver') and not os.environ.get('SLURM_JOB_ID'):
        cli.error('GPU phases require a user-submitted SLURM allocation')
    path = run_path(plan)
    data = validate_data(read(DATA))
    if data['fingerprint'] != plan['data']:
        raise ValueError('Frozen data changed')
    evaluation = data['splits']['evaluation']
    rows = data['splits']['train'] + data['splits']['validation'] if args.split == 'training' else evaluation
    with lock(path / 'writer'), termination_handler():
        saved = path / 'plan.json'
        if saved.is_file():
            if verify(read(saved)) != plan:
                raise ValueError('Frozen plan changed')
        elif args.phase == 'analyze':
            raise ValueError('No run to analyze')
        else:
            atomic_save(saved, plan)
        if args.phase == 'capture':
            capture(path, plan, rows, args.split, args.retry_failed)
        elif args.phase in ('teacher', 'solver'):
            if args.phase == 'teacher' and args.split == 'evaluation':
                probe_info(path, plan)
            serve(path, plan, data, rows, args.phase, args.retry_failed, args.port)
        elif args.phase == 'fit':
            fit(path, plan, data)
        elif args.phase == 'predict':
            predict_eval(path, plan, rows)
        else:
            analyze(path, plan, data)
        if args.phase in ('capture', 'teacher', 'predict', 'solver'):
            names = {'capture': ('capture',), 'teacher': ('teacher',), 'predict': ('ridge_prediction',),
                     'solver': ('vanilla', 'solver_teacher', 'uniform', 'position', 'ridge')}[args.phase]
            incomplete = [(r['id'], name) for r in rows for name in names if status(entry(path, r, name)) != 'success']
            if incomplete:
                print('Incomplete stage records', incomplete)
                return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
