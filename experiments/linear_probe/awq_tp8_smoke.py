"""Load vLLM in one process and capture one baseline problem in a second process."""
import json
import os
import re
import socket
import subprocess
from uuid import UUID
from importlib.metadata import version
from pathlib import Path
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'awq_tp8_smoke.json').read_text())


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


A2000_NODES = frozenset({'moana-u2', 'moana-u4'})


def gpu_ids(raw, count):
    ids = set()
    for part in raw.split(','):
        if part.startswith('GPU-'):
            values = [normalize_uuid(part)]
        else:
            match = re.fullmatch(r'([0-9]+)(?:-([0-9]+))?', part)
            if not match:
                raise RuntimeError('Missing or malformed Slurm GPU IDs')
            lo, hi = int(match[1]), int(match[2] or match[1])
            if not 0 <= hi-lo < count:
                raise RuntimeError('Invalid Slurm GPU ID range')
            values = [str(i) for i in range(lo, hi+1)]
        if ids.intersection(values):
            raise RuntimeError('Duplicate Slurm GPU IDs')
        ids.update(values)
    if len(ids) != count or len({i.startswith('GPU-') for i in ids}) != 1:
        raise RuntimeError(f'Expected {count} distinct Slurm GPU IDs in one namespace')
    return ids


def normalize_uuid(raw):
    return 'GPU-' + str(UUID(str(raw).removeprefix('GPU-')))


def allocation(environ=None, hostname=None):
    env = os.environ if environ is None else environ
    host = socket.gethostname() if hostname is None else hostname
    node, job = env.get('SLURMD_NODENAME'), env.get('SLURM_JOB_ID', '')
    if (not job.isdecimal() or node not in A2000_NODES or host.split('.')[0] != node
            or env.get('SLURM_JOB_NUM_NODES') != '1'):
        raise RuntimeError('Require a single-node Slurm allocation on moana-u2 or moana-u4')
    if env.get('SLURM_CPUS_PER_TASK') != '48' or env.get('SLURM_MEM_PER_NODE') != '98304':
        raise RuntimeError('Require 48 CPUs and 96 GiB Slurm node memory')
    count = CONFIG['tensor_parallel_size']
    assigned = gpu_ids(env.get('SLURM_JOB_GPUS', ''), count)
    step = env.get('SLURM_STEP_GPUS')
    if step and gpu_ids(step, count) != assigned:
        raise RuntimeError('Slurm step GPU IDs differ from the job allocation')
    return dict(job=job, node=node, assigned_gpu_ids=sorted(assigned),
                cpus_per_task=48, memory_mib=98304)


def verify_uuid_mapping(assigned, visible, inventory):
    expected = set(assigned)
    visible_set = {normalize_uuid(u) for u in visible}
    physical = {normalize_uuid(u) for u in inventory}
    if len(visible_set) != len(expected) or not visible_set <= physical:
        raise RuntimeError('CUDA UUIDs are duplicate or absent from NVIDIA inventory')
    # A numeric allocation covers the whole eight-GPU inventory. Never join on ordinal.
    expected_uuids = expected if all(i.startswith('GPU-') for i in expected) else physical
    if visible_set != expected_uuids:
        raise RuntimeError('CUDA UUIDs differ from the Slurm UUID assignment or whole-node inventory')


def preflight(output):
    assigned = allocation()
    hardware = devices()
    inventory = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader,nounits'], text=True, timeout=15)
    uuids = [r['uuid'] for r in hardware]
    verify_uuid_mapping(assigned['assigned_gpu_ids'], uuids, inventory.split())
    save(output / 'devices.json', hardware)
    save(output / 'allocation.json', dict(**assigned, cuda_uuids=uuids))


def require_preflight(output):
    import torch

    assigned = allocation()
    hardware = json.loads((output / 'devices.json').read_text())
    receipt = json.loads((output / 'allocation.json').read_text())
    saved = [normalize_uuid(r['uuid']) for r in hardware]
    if receipt != dict(**assigned, cuda_uuids=[r['uuid'] for r in hardware]):
        raise RuntimeError('GPU receipt belongs to a different Slurm allocation')
    live = [normalize_uuid(torch.cuda.get_device_properties(i).uuid)
            for i in range(torch.cuda.device_count())]
    if len(saved) != CONFIG['tensor_parallel_size'] or len(set(saved)) != len(saved) or live != saved:
        raise RuntimeError('CUDA UUID mapping changed between Slurm steps')
    return assigned


def devices():
    import torch

    count = CONFIG['tensor_parallel_size']
    if torch.cuda.device_count() != count:
        raise RuntimeError(f'Expected {count} visible GPUs')
    rows = []
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        if ('RTX A2000' not in props.name or (props.major, props.minor) != (8, 6)
                or total < 11 * 2**30 or free < CONFIG['minimum_free_gib'] * 2**30):
            raise RuntimeError(f'Unexpected GPU {index}: {props.name}, {free=}, {total=}')
        rows.append(dict(index=index, name=props.name, free_bytes=free, total_bytes=total,
                         uuid=normalize_uuid(props.uuid)))
    return rows


def load(output):
    if version('vllm') != CONFIG['vllm_version']:
        raise RuntimeError('Unexpected vLLM version')
    from vllm import LLM

    hardware = json.loads((output / "devices.json").read_text())
    started = monotonic()
    llm = LLM(model=CONFIG['snapshot'], dtype='float16', quantization='awq',
              tensor_parallel_size=CONFIG['tensor_parallel_size'],
              distributed_executor_backend='mp', disable_custom_all_reduce=True,
              enforce_eager=True, max_model_len=CONFIG['context'],
              max_num_batched_tokens=CONFIG['context'], max_num_seqs=1,
              gpu_memory_utilization=CONFIG['gpu_memory_utilization'],
              swap_space=0, enable_prefix_caching=False)
    save(output / 'vllm-load.json', dict(status='loaded', devices=hardware,
         config=CONFIG, startup_seconds=monotonic()-started,
         gpu_blocks=llm.llm_engine.cache_config.num_gpu_blocks))


def capture(output):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .common import file_hash, read, verify
    from .llama70b_awq_pilot_v1 import pilot as awq
    from .safety import guarded_generate

    source = HERE / 'runs' / 'llama70b_awq_main_v1'
    manifest = verify(read(source / 'manifest.json'))
    baseline_path = source / CONFIG['baseline_journal']
    baseline = verify(read(baseline_path))
    stage = baseline['stage']
    plan = manifest['plan']
    config = plan['config']
    snapshot = CONFIG['snapshot']
    if (plan['planner']['path'] != snapshot or stage['status'] != 'success'
            or baseline['identity']['run'] != manifest['fingerprint']):
        raise RuntimeError('Baseline identity mismatch')
    previous = stage['result']
    archive = Path(previous['features']['path'])
    if archive.parent != baseline_path.parent or file_hash(archive) != previous['features']['sha256']:
        raise RuntimeError('Baseline feature archive mismatch')
    with np.load(archive, allow_pickle=False) as arrays:
        layers = sorted(map(int, arrays.files))
        shapes = {key: list(arrays[key].shape) for key in arrays.files}

    hardware = devices()
    versions = awq.check_capture_runtime(plan, require_gpu=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    count = CONFIG['tensor_parallel_size']
    layers_per_device = config['layers'] // count
    placement = {f'model.layers.{i}': i // layers_per_device for i in range(config['layers'])}
    placement.update({'model.embed_tokens': 0, 'model.rotary_emb': 0,
                      'model.norm': count - 1, 'lm_head': count - 1})
    started = monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16,
        device_map=placement, attn_implementation='eager').eval()
    if (not model.is_quantized or getattr(model, '_awq_is_fused', False)
            or awq.bind_awq_devices(model, torch) != set(range(count))):
        raise RuntimeError('Expected unfused AWQ modules on all devices')
    guard = awq.base.CaptureMemory(torch)
    guard.limit_gib = CONFIG['capture_reserved_limit_gib']
    guard.check('model_load')
    save(output / 'capture-load.json', dict(devices=hardware, versions=versions,
         placement=placement, memory=guard.snapshot(), load_seconds=monotonic()-started))

    outcome = guarded_generate(model, tokenizer, stage['request'], guard, layers,
                               seed=config['seed'], max_new_tokens=config['capture_max_tokens'],
                               hidden_size=config['hidden_size'])
    result = outcome.pop('result')
    ids = outcome['diagnostics'].get('generated_ids', [])
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    feature_shapes = {}
    if result:
        features = result.pop('features')
        arrays = {str(i): np.asarray([step[str(i)] for step in features], dtype=np.float32)
                  for i in layers}
        feature_shapes = {key: list(value.shape) for key, value in arrays.items()}
        with (output / 'features.npz').open('xb') as stream:
            np.savez_compressed(stream, **arrays)
    prompt = outcome['prompt_tokens']
    completion = outcome['completion_tokens']
    baseline_usage = previous['usage']
    save(output / 'comparison.json', dict(
        problem=baseline['identity']['problem'], baseline_journal=str(baseline_path),
        baseline=dict(text=previous['text'], n_steps=len(previous['steps']), shapes=shapes,
                      usage=baseline_usage, total_tokens=baseline_usage['prompt_tokens']
                      + baseline_usage['completion_tokens']),
        capture=dict(text=text, n_steps=outcome['diagnostics'].get('n_steps'),
                     shapes=feature_shapes, total_tokens=None if prompt is None else prompt + completion,
                     result=result, **outcome),
        equal_text=text == previous['text'], equal_generated_ids=ids == previous['generated_ids']))
    return 0 if result else 3


def main():
    phase, directory = sys.argv[1:]
    output = Path(directory)
    if phase == 'preflight':
        preflight(output)
        return 0
    require_preflight(output)
    if phase == 'load':
        load(output)
        return 0
    if phase == 'capture':
        return capture(output)
    raise ValueError(phase)


if __name__ == '__main__':
    raise SystemExit(main())
