"""A2000-only gates. Historical comparisons are diagnostics."""
import math
import time

import numpy as np

from ..awq_tp8_smoke import save
from ..awq_tp8_compare import metrics
from ..common import decomp_messages, digest, file_hash, read, seal, verify
from ..a2000_validation import capture, teacher
from ..a2000_validation.sources import PROFILE, choose, manifest
from ..a2000_validation.sources import teacher_cases
from ..llama70b_awq_main_v1 import pipeline
from ..safety import guarded_generate
from experiment_state import response_record
from .run import ROOT, PROFILE_ID, argv_for, check_health

ACTIONS = ('qualify_teacher','qualify_capture','qualify_solver')
CAPTURE_POLICY = 'relative-l2-per-layer-and-step-v1'
# The existing validation profile budget, applied to each vector in both directions.
RELATIVE_L2_LIMIT = PROFILE['layer22_relative_l2_limit']
COSINE_MINIMUM = math.sqrt(1 - RELATIVE_L2_LIMIT**2)
REPEAT_CASES = ('geometry/train/641', 'algebra/train/1306')


def require_pass(doc, jobs):
    if jobs is None or len(jobs) != len(ACTIONS) or len(set(jobs)) != len(ACTIONS):
        raise ValueError('Provide distinct Teacher, Capture and Solver qualification job IDs')
    for action, job in zip(ACTIONS, jobs, strict=True):
        if not job.isdecimal():
            raise ValueError('Invalid job ID')
        path = ROOT/'jobs'/job/'qualification.json'
        if path.resolve() != path:
            raise ValueError('Linked qualification is forbidden')
        rec = verify(read(path))
        if (rec['action'], rec['job'], rec['manifest'], rec['profile'], rec['passed']) != (
                action, job, doc['fingerprint'], PROFILE_ID, True):
            raise ValueError(f'Qualification failed: {path}')
        if action == 'qualify_capture' and rec['observations'].get('capture_policy') != CAPTURE_POLICY:
            raise ValueError('Capture qualification must use the current numerical policy')


def teacher_reproducible(results, expected):
    return (len(results) == 2 * expected and all(r.get('parsed') for r in results)
            and [r['problem'] for r in results[:expected]] == [r['problem'] for r in results[expected:]]
            and all(a['actual']['content'] == b['actual']['content'] and a['credits'] == b['credits']
                    for a,b in zip(results[:expected], results[expected:], strict=True)))


def qualify_teacher(doc, output, port):
    cases = teacher_cases(manifest())
    results, history = [], []
    argv, identity = argv_for(doc, 'teacher', port)
    with teacher.server_session(output, port, argv=argv, model_name=identity['model']) as (client, _):
        for repeat in range(2):
            for name in PROFILE['teacher']:
                case = cases[name]
                row = dict(problem=case['problem'], repeat=repeat+1, request=case['request'])
                try:
                    started = time.monotonic()
                    response = client.chat.completions.create(**case['request'])
                    actual = response_record(response, time.monotonic()-started)
                    row['actual'] = actual
                    credits = pipeline.score_response(actual, 'teacher', case['context'])['credits']
                    row.update(parsed=True, credits=credits)
                    if repeat == 0:
                        history.append(dict(problem=row['problem'], baseline_journal=case['baseline_journal'],
                            baseline_sha256=case['baseline_sha256'], old_text=case['baseline']['content'],
                            new_text=actual['content'], equal_text=actual['content']==case['baseline']['content'],
                            old_credits=case['credits'], new_credits=credits, equal_credits=credits==case['credits'],
                            delta=[a-b for a,b in zip(credits,case['credits'],strict=True)]))
                except Exception as exc:
                    row['error'] = f'{type(exc).__name__}: {exc}'
                save(output/f'teacher-{len(results)+1:02}.json',row)
                results.append(row)
    save(output/'tp4-comparison.json', dict(cases=history, compared=len(history),
         exact_credit=sum(x['equal_credits'] for x in history)))
    return dict(internal_reproducibility=teacher_reproducible(results,len(PROFILE['teacher'])),
                parsed=sum(bool(r.get('parsed')) for r in results), expected=2*len(PROFILE['teacher']))


def vector_metrics(a, b):
    result = metrics(a, b)
    rms = min(np.linalg.norm(a), np.linalg.norm(b)) / math.sqrt(a.size)
    delta = np.linalg.norm(a-b)
    result['symmetric_relative_l2'] = float(delta / (rms*math.sqrt(a.size))) if rms else (
        0. if delta == 0 else None)
    result['p99_over_min_rms'] = result['abs_error_quantiles']['p99']/rms if rms else None
    relative = result['symmetric_relative_l2']
    cosine = result['cosine_similarity']
    result['passed'] = (relative is not None and relative <= RELATIVE_L2_LIMIT
                        and (relative == 0 or cosine is not None and cosine >= COSINE_MINIMUM))
    return result


def capture_repeat_comparison(first, last, output, *, layers=range(33), dimension=8192):
    keys = ('text', 'prompt_ids_sha256', 'generated_ids', 'feature_positions', 'steps',
            'feature_definition')
    evidence = {f'equal_{key}': first['capture'][key] == last['capture'][key] for key in keys}
    evidence.update(equal_feature_sha256=first['feature_sha256'] == last['feature_sha256'],
                    layers=None, passed=False)
    if not all(evidence[f'equal_{key}'] for key in keys):
        evidence['comparison_skipped'] = 'Capture text or feature alignment changed'
        return evidence
    archives = [output / row['feature_archive'] for row in (first, last)]
    if any(path.parent != output or path.resolve() != path.absolute()
           or file_hash(path) != row['feature_archive_sha256']
           for path, row in zip(archives, (first, last), strict=True)):
        raise ValueError('Capture repeat archive path or checksum mismatch')
    layers = tuple(map(str, layers))
    count = len(first['capture']['steps'])
    with np.load(archives[0], allow_pickle=False) as left, np.load(archives[1], allow_pickle=False) as right:
        if set(left.files) != set(layers) or set(right.files) != set(layers):
            evidence['comparison_skipped'] = 'Layer set mismatch'
            return evidence
        values = {}
        for layer in layers:
            x, y = left[layer], right[layer]
            if any(z.shape != (count, dimension) or z.dtype != np.float32 or not np.isfinite(z).all()
                   for z in (x, y)):
                evidence['comparison_skipped'] = f'Invalid shape, dtype or values in layer {layer}'
                return evidence
            a, b = x.astype(np.float64), y.astype(np.float64)
            values[layer] = {**vector_metrics(a, b),
                             'steps': [vector_metrics(v, w) for v,w in zip(a,b,strict=True)]}
    evidence['layers'] = values
    evidence['passed'] = all(layer['passed'] and all(s['passed'] for s in layer['steps'])
                             for layer in values.values())
    return evidence


def qualify_capture(doc, output):
    config = doc['plan']['config']
    pool = {r['id']:r for r in doc['splits']['train'] + doc['splits']['diagnosis'] + doc['splits']['validation']}
    names = ['geometry/train/641'] + PROFILE['capture_long_candidates']
    runs = []
    with teacher.monitor(output):
        model, tok, guard = capture.load(doc, output)
        for name in names + list(reversed(REPEAT_CASES)):
            row = pool[choose(pool, name)]
            result = guarded_generate(model, tok, decomp_messages(row), guard, list(range(33)),
                                      seed=config['seed'], max_new_tokens=config['capture_max_tokens'],
                                      hidden_size=config['hidden_size'])
            cap = result.pop('result')
            if cap:
                features = np.asarray([[step[str(layer)] for layer in range(33)] for step in cap.pop('features')],
                                      dtype=np.float32)
                result['feature_sha256'] = digest(features.tolist())
                if name in REPEAT_CASES:
                    archive = output / f'capture-{len(runs)+1:02}.npz'
                    with archive.open('xb') as stream:
                        np.savez_compressed(stream, **{str(i): features[:, i] for i in range(33)})
                    result.update(feature_archive=archive.name, feature_archive_sha256=file_hash(archive))
            result.update(problem=name, capture=cap)
            save(output/f'capture-{len(runs)+1:02}.json',result)
            runs.append(result)
            if result['stop_required']:
                break
    valid = len(runs) == len(names) + len(REPEAT_CASES) and all(r['features_valid'] for r in runs)
    comparisons = {}
    if valid:
        for name in REPEAT_CASES:
            first, last = (r for r in runs if r['problem'] == name)
            comparisons[name] = capture_repeat_comparison(first, last, output)
            comparisons[name]['archives'] = [first['feature_archive'], last['feature_archive']]
            comparisons[name]['archive_sha256'] = [first['feature_archive_sha256'],
                                                   last['feature_archive_sha256']]
    same = valid and all(r['passed'] for r in comparisons.values())
    save(output / 'capture-repeat-comparison.json', dict(
        capture_policy=CAPTURE_POLICY, relative_l2_limit=RELATIVE_L2_LIMIT,
        cosine_minimum=COSINE_MINIMUM, pairs=comparisons))
    prompt = max(r['prompt_tokens'] or 0 for r in runs)
    generated = max(r['completion_tokens'] for r in runs)
    return dict(capture_policy=CAPTURE_POLICY,
                comparison_sha256=file_hash(output / 'capture-repeat-comparison.json'), valid_features=valid, internal_reproducibility=same, long_input_pass=prompt>=1377,
                max_prompt_tokens=prompt,max_generated_tokens=generated,
                near_cap_observed=generated>=PROFILE['capture_near_cap_tokens'])


def qualify_solver(doc, output, port):
    from transformers import AutoTokenizer
    row = doc['splits']['test'][0]
    request = pipeline.solver_payload(row, [], 'vanilla', [], doc['plan']['config']['seed'])
    argv, identity = argv_for(doc, 'solver', port)
    tok = AutoTokenizer.from_pretrained(identity['path'], local_files_only=True)
    tokens = len(tok.apply_chat_template(request['messages'], tokenize=True, add_generation_prompt=True))
    if tokens + request['max_tokens'] > doc['plan']['config']['solver']['context']:
        raise ValueError('Solver smoke exceeds context')
    with teacher.server_session(output, port, argv=argv, model_name=identity['model']) as (client, _):
        started = time.monotonic()
        response = client.chat.completions.create(**request)
        result = response_record(response,time.monotonic()-started)
        save(output/'solver.json',dict(request=request,result=result))
        score = pipeline.score_response(result,'solver',row)
    return dict(generation_valid=True, score=score, usage=result['usage'])


def qualify(doc, action, output, port):
    if action=='qualify_teacher':
        observations = qualify_teacher(doc,output,port)
        valid = observations['internal_reproducibility']
    elif action=='qualify_capture':
        observations = qualify_capture(doc,output)
        valid = all(observations[k] for k in ('valid_features','internal_reproducibility','long_input_pass'))
    else:
        observations = qualify_solver(doc,output,port)
        valid = observations['generation_valid']
    passed = bool(valid and check_health(output))
    rec = seal(dict(action=action,job=output.name,profile=PROFILE_ID,manifest=doc['fingerprint'],
                    observations=observations,passed=passed))
    path = output/'qualification.json'
    save(path,rec)
    print(f'{action}: {"PASS" if passed else "BLOCKED"} — {path}',flush=True)
    return 0 if passed else 3
