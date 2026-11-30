"""Validate 8-GPU layer-sharded Capture against stored 4-GPU features."""
from importlib.metadata import version
import time

import numpy as np

from ..awq_tp8_compare import metrics
from ..awq_tp8_smoke import CONFIG, devices, save
from ..common import decomp_messages, file_hash, project_credits, read, verify
from ..safety import guarded_generate
from .sources import PROFILE, PROFILE_PATH, awq, choose
from .teacher import monitor


def load(doc, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hardware = devices()
    plan = doc['plan']
    versions = awq.check_capture_runtime(plan, require_gpu=True)
    count = CONFIG['tensor_parallel_size']
    layers = plan['config']['layers']
    if layers % count:
        raise ValueError('Expected evenly distributed layers')
    placement = {f'model.layers.{i}': i // (layers // count) for i in range(layers)}
    placement.update({'model.embed_tokens': 0, 'model.rotary_emb': 0,
                      'model.norm': count - 1, 'lm_head': count - 1})
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['snapshot'], local_files_only=True, torch_dtype=torch.float16,
        device_map=placement, attn_implementation='eager').eval()
    if (not model.is_quantized or getattr(model, '_awq_is_fused', False)
            or awq.bind_awq_devices(model, torch) != set(range(count))):
        raise ValueError('Expected unfused AWQ modules on all eight GPUs')
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['snapshot'], local_files_only=True)
    guard = awq.base.CaptureMemory(torch)
    guard.limit_gib = CONFIG['capture_reserved_limit_gib']
    guard.check('model_load')
    save(output / 'capture-load.json', dict(placement=placement, versions=versions, devices=hardware,
                                           memory=guard.snapshot(), load_seconds=time.monotonic()-started))
    return model, tokenizer, guard


def predict_cpu(archive, ridge_path, ridge_sha256):
    """Use an environment with the frozen Ridge dependency versions."""
    import joblib

    if file_hash(ridge_path) != ridge_sha256:
        raise ValueError('Frozen Ridge checksum changed')
    model = joblib.load(ridge_path)
    with np.load(archive, allow_pickle=False) as arrays:
        return project_credits(model.predict(arrays['22']))


def validate(doc, output, mode, receipt):
    import subprocess
    from pathlib import Path

    config = doc['plan']['config']
    results, long_results = [], []
    with monitor(output):
        model, tok, guard = load(doc, output)
        for i, suffix in enumerate(PROFILE[mode], 1):
            source = receipt['sources'][choose(receipt['sources'], suffix)]
            stage = verify(read(source['journal']))['stage']
            if stage['status'] != 'success':
                raise ValueError('Capture baseline must be successful')
            previous = stage['result']
            layers = list(range(33))
            outcome = guarded_generate(model, tok, stage['request'], guard, layers,
                                       seed=config['seed'], max_new_tokens=config['capture_max_tokens'],
                                       hidden_size=config['hidden_size'])
            result = outcome.pop('result')
            row = dict(problem=suffix, baseline=source, **outcome)
            row['equal_generated_ids'] = outcome['diagnostics'].get('generated_ids') == previous['generated_ids']
            if result:
                row['equal_positions'] = result['feature_positions'] == previous['feature_positions']
                row['aligned'] = row['equal_generated_ids'] and row['equal_positions'] and all(
                    result[k] == previous[k] for k in ('steps', 'prompt_ids_sha256', 'feature_definition'))
                arrays = {str(layer): np.asarray([s[str(layer)] for s in result['features']], dtype=np.float32)
                          for layer in layers}
                archive = output / f'case-{i:02}.npz'
                with archive.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)
                row.update(archive=str(archive), archive_sha256=file_hash(archive),
                           feature_positions=result['feature_positions'])
                if row['aligned']:
                    with np.load(source['npz'], allow_pickle=False) as old:
                        row['layer22'] = metrics(old['22'].astype(np.float64), arrays['22'].astype(np.float64))
                else:
                    row['comparison_skipped'] = 'Capture token or feature alignment changed'
            else:
                row['comparison_skipped'] = 'No valid captured features'
            save(output / f'case-{i:02}.json', row)
            results.append(row)
            if outcome['stop_required']:
                break
        if mode == 'capture_stability' and not results[-1]['stop_required']:
            pool = {r['id']: r for key in ('train', 'validation', 'diagnosis')
                    for r in doc['splits'][key] if r['id'] not in doc['reuse']}
            for i, suffix in enumerate(PROFILE['capture_long_candidates'], 1):
                row = pool[choose(pool, suffix)]
                outcome = guarded_generate(model, tok, decomp_messages(row), guard, list(range(33)),
                                           seed=config['seed'], max_new_tokens=config['capture_max_tokens'],
                                           hidden_size=config['hidden_size'])
                result = outcome.pop('result')
                if result:
                    features = result.pop('features')
                    arrays = {str(layer): np.asarray([s[str(layer)] for s in features], dtype=np.float32)
                              for layer in range(33)}
                    archive = output / f'long-{i:02}.npz'
                    with archive.open('xb') as stream:
                        np.savez_compressed(stream, **arrays)
                    result.update(archive=str(archive), archive_sha256=file_hash(archive))
                record = dict(problem=row['id'], natural_length_candidate=True, result=result, **outcome)
                save(output / f'long-{i:02}.json', record)
                long_results.append(record)
                if outcome['stop_required']:
                    break
    # Run the trusted Ridge artifact in its pinned CPU environment, after Capture completes.
    ridge = doc['baseline']
    meta = verify(ridge['meta'])
    cpu = Path(config['envs']) / 'shortcut-xai/bin/python'
    for i, row in enumerate(results, 1):
        if row.get('aligned'):
            raw = subprocess.check_output([str(cpu), '-B', '-m', __package__ + '.runner', 'ridge',
                                           row['baseline']['npz'], row['archive']], text=True)
            prediction = read_ridge_output(raw, meta)
            save(output / f'case-{i:02}-ridge.json', prediction)
            row['ridge'] = prediction
    count = len(PROFILE[mode])
    all_runs = results + long_results
    near_cap = any(r['completion_tokens'] >= PROFILE['capture_near_cap_tokens']
                   and r['features_valid'] for r in all_runs)
    long_ok = (len(long_results) == len(PROFILE['capture_long_candidates'])
               and all(r['features_valid'] for r in long_results))
    passed = sum(bool(r.get('ridge', {}).get('equal_credits') and
                      r['layer22']['relative_l2_error'] <= PROFILE['layer22_relative_l2_limit']) for r in results)
    memory = read(output / 'memory.json')
    summary = dict(mode=mode, manifest=doc['fingerprint'], cases=count, observed=len(results),
                   max_generated_tokens=max(r['completion_tokens'] for r in all_runs),
                   near_cap=near_cap, aligned=sum(bool(r.get('aligned')) for r in results),
                   credit_exact_rate=sum(bool(r.get('ridge', {}).get('equal_credits')) for r in results)/count,
                   memory_pass=memory['passed'], oom=any(r['status'] == 'oom' for r in all_runs),
                   long_cases_observed=len(long_results),
                   passed=passed == count and memory['passed'] and
                   (mode == 'capture' or (near_cap and long_ok)))
    summary['profile_sha256'] = file_hash(PROFILE_PATH)
    save(output / 'summary.json', summary)
    return 0 if summary['passed'] else 3


def read_ridge_output(raw, meta):
    import json

    value = json.loads(raw)
    if value['artifact'] != meta['artifact_sha256']:
        raise ValueError('Ridge artifact mismatch')
    return value


def ridge_compare(doc, archives):
    meta = verify(doc['baseline']['meta'])
    if (version('scikit-learn'), version('numpy'), meta['best_layer_idx']) != (
            meta['sklearn'], meta['numpy'], 22):
        raise ValueError('Unexpected Ridge runtime or layer')
    left, right = [predict_cpu(p, doc['baseline']['path'], meta['artifact_sha256']) for p in archives]
    delta = [b-a for a,b in zip(left['raw'], right['raw'], strict=True)]
    return dict(artifact=meta['artifact_sha256'], baseline=left, a2000=right, raw_delta=delta,
                max_absolute_raw_delta=max(map(abs, delta)), equal_credits=left['credits'] == right['credits'])
