"""Audit Job 222811, freeze a CPU Ridge, and run downstream stages in a new tree."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from . import recover as r
from .. import pilot as p
from ...common import FEATURE, LEVEL_WORDS, allocate_words, project_credits
from ...credit_v1.train import fit_grid
from ...learning import feature_rows, matrix, predict

SOURCE = r.RECOVERY / 'seed-43' / r.PARENT
DEST = p.OUT.parent / 'llama70b_awq_ridge_222811' / r.PARENT


def audit(plan, tokenizer=None):
    import numpy as np

    failed, originals = r.audit(plan)
    if p.verify(p.read(SOURCE / 'plan.json')) != plan:
        raise ValueError('Training plan mismatch')
    receipt = p.verify(p.read(SOURCE / 'recovery.json'))
    if (receipt['capture_retry_seed'] != 43 or receipt['problem'] != failed['id']
            or receipt['source_sha256'] != {str(f.relative_to(r.SOURCE)): p.file_hash(f) for f in originals}):
        raise ValueError('Recovery provenance mismatch')
    for phase, job in r.GATES:
        p.qualification(SOURCE, plan, phase, job)
    data = p.validate_data(p.read(p.base.DATA))
    server_files = list(SOURCE.glob('teacher-server-222811-*.json'))
    server_file, = [f for f in server_files if not f.name.endswith('.memory.json')]
    server = p.read(server_file)
    argv = server['argv']
    options = {'--model': plan['planner']['path'], '--tensor-parallel-size': '4',
               '--quantization': 'awq', '--max-model-len': '8192', '--dtype': 'float16'}
    if any(argv[argv.index(k)+1] != v for k, v in options.items()):
        raise ValueError('Teacher server settings mismatch')
    paths = [server_file, SOURCE / 'plan.json', SOURCE / 'recovery.json', SOURCE / 'retry-result-222794.json']
    expected = {'capture': set(), 'teacher': set()}
    rows = {}
    for split in ('train', 'validation'):
        rows[split] = []
        for row in data['splits'][split]:
            try:
                c, t = (p.base.entry(SOURCE, row, phase) for phase in expected)
                for phase, j in [('capture', c), ('teacher', t)]:
                    expected[phase].add(j.path)
                    paths.append(j.path)
                    if Path(str(j.path) + '.tmp').exists():
                        raise ValueError('Uncommitted journal')
                cap, label = p.base.result(c), p.base.result(t)
                archive = cap['features']
                npz = Path(archive['path'])
                paths.append(npz)
                recovered = row['id'] == r.PROBLEM
                original = p.base.entry(r.SOURCE, row, 'capture')
                if not recovered and p.file_hash(c.path) != p.file_hash(original.path):
                    raise ValueError('Original capture changed')
                if recovered and (c.record['retry_policy']['seed'] != 43
                                  or c.record['stage']['attempts'][-1]['job'] != '222794'
                                  or (p.read(SOURCE / 'retry-result-222794.json')['status'] != 'success')
                                  or npz.parent != SOURCE / 'capture'):
                    raise ValueError('Wrong seed-43 capture')
                n = len(cap['steps'])
                if (cap['feature_definition'] != FEATURE or cap['steps_fingerprint'] != p.digest(cap['steps'])
                        or cap['metrics']['captured_layers'] != list(range(33))
                        or len(cap['feature_positions']) != n or archive['n_steps'] != n):
                    raise ValueError('Feature metadata mismatch')
                with np.load(npz, allow_pickle=False) as z:
                    if set(z.files) != {str(i) for i in range(33)} or any(
                        z[k].shape != (n, 8192) or z[k].dtype != np.float32 or not np.isfinite(z[k]).all()
                        for k in z.files):
                        raise ValueError('Feature shapes, dtype or values invalid')
                features = feature_rows({'capture': cap})  # Verifies pinned SHA-256.
                from ...capture import step_positions
                positions = cap['feature_positions']
                if positions != sorted(set(positions)) or any(not 0 <= i < len(cap['generated_ids'])-1 for i in positions):
                    raise ValueError('Invalid feature token positions')
                if tokenizer is not None:
                    ids = cap['generated_ids']
                    decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    prefixes = [tokenizer.decode(ids[:i+1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                                for i in range(len(ids)-1)]
                    if decoded != cap['text'] or step_positions(decoded, prefixes) != (cap['steps'], positions):
                        raise ValueError('Token/step alignment mismatch')
                state = t.record['stage']
                attempt, = state['attempts']
                payload = p.base.teacher_payload(row, cap, data, plan)
                raw = label['raw_response']
                parsed = p.base.validate(label, 'teacher', {'n_steps': n})
                if (state['request'] != payload or parsed != state['parsed'] or attempt['status'] != 'success'
                        or attempt['request_fingerprint'] != p.digest(payload)
                        or any(attempt[k] != label[k] for k in label)
                        or raw['model'] != plan['planner']['model']
                        or raw['choices'][0]['message']['content'] != label['content']
                        or raw['choices'][0]['finish_reason'] != 'stop'
                        or set(json.loads(label['content'])) != {'problem', *map(str, range(1, n+1))}
                        or Path(t.record['server_log']).with_suffix('.json') != server_file):
                    raise ValueError('Teacher response, request or source mismatch')
                rows[split].append(dict(id=row['id'], level=row['level'], problem_hash=row['problem_hash'],
                    capture={**cap, 'features': features}, teacher=parsed, recovered=recovered,
                    usage=label['usage'], npz=str(npz), feature_sha256=archive['sha256']))
            except Exception as exc:
                raise ValueError(f'{split} {row["id"]}: {exc}') from exc
    for phase, paths_expected in expected.items():
        if set((SOURCE / phase).glob('*.json')) != paths_expected:
            raise ValueError(f'{phase} contains extra or missing journals')
    groups = [{x['problem_hash'] for x in group} for group in (*rows.values(), data['splits']['evaluation'])]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Train/validation/evaluation overlap')
    return rows, paths


def metrics(rows, predictions):
    import numpy as np

    diffs = [np.asarray(value) - row['teacher']['credits'] for row, value in zip(rows, predictions, strict=True)]
    return dict(mae=float(np.mean([np.mean(abs(d)) for d in diffs])),
                rmse=float(np.sqrt(np.mean([np.mean(d*d) for d in diffs]))),
                half_l1=float(np.mean([sum(abs(d))/2 for d in diffs])),
                mean_abs_sum_error=float(np.mean([abs(sum(d)) for d in diffs])))


def evaluate(rows, model, layer):
    raw = model.predict(matrix(rows, layer)[0])
    vectors = []
    offset = 0
    for row in rows:
        n = len(row['capture']['steps'])
        vectors.append(raw[offset:offset+n].tolist())
        offset += n
    return vectors, [project_credits(vec)['credits'] for vec in vectors]


def study(plan, rows, output):
    import joblib
    import numpy as np
    from importlib.metadata import version

    train, val = rows['train'], rows['validation']
    layers = []
    best = None
    started = time.perf_counter()
    for layer in range(33):
        model, selection = fit_grid(train, val, [layer], plan['alphas'])
        raw, projected = evaluate(val, model, layer)
        stats = dict(layer=layer, alpha=selection['alpha'], raw=metrics(val, raw), projected=metrics(val, projected),
                     grid=selection['selection_scores'])
        layers.append(stats)
        key = (stats['projected']['mae'], layer, stats['alpha'])
        if best is None or key < best[0]:
            best = key, model, raw, projected
    (_, layer, alpha), model, raw, projected = best
    fit_time = time.perf_counter() - started
    if model.n_features_in_ != 8192:
        raise ValueError('Wrong Ridge input width')
    artifact = output / 'ridge.joblib'
    joblib.dump(model, artifact)
    meta = dict(run=plan['fingerprint'], dimension=8192, artifact=artifact.name, artifact_sha256=p.file_hash(artifact),
                best_layer_idx=layer, alpha=alpha, sklearn=version('scikit-learn'), numpy=version('numpy'),
                train_hashes=sorted(r['problem_hash'] for r in train),
                validation_hashes=sorted(r['problem_hash'] for r in val), fit_seconds=fit_time,
                selection_metric='validation problem-mean projected-credit MAE', validation_used_for_fit=False,
                tie_break='lowest layer, then lowest alpha', teacher_job='222811', capture_recovery_job='222794')
    p.atomic_save(output / 'ridge.json', p.seal(meta))
    uniform = []
    position = []
    problems = []
    for row, rr, rp in zip(val, raw, projected, strict=True):
        target = row['teacher']['credits']
        n = len(target)
        u = project_credits([1.] * n)['credits']
        pos = project_credits(plan['positions'].get(str(n), [1.] * n))['credits']
        uniform.append(u)
        position.append(pos)
        vectors = dict(teacher=target, ridge=rp, uniform=u, position=pos)
        budgets = {name: allocate_words(vec, LEVEL_WORDS[row['level']], 'constant') for name, vec in vectors.items()}
        problems.append(dict(id=row['id'], steps=row['capture']['steps'], ridge_raw=rr, **vectors,
            budgets_words=budgets, budget_mass_shift_words={name: sum(
                abs(a-b) for a, b in zip(vec, budgets['teacher']))/2 for name, vec in budgets.items()}))
    timings = [predict(model, row, layer) for _ in range(50) for row in val]
    perf = {k: {'median_seconds': float(np.median([x[k] for x in timings])),
                'mean_seconds': float(np.mean([x[k] for x in timings]))}
            for k in ('inference_seconds', 'projection_seconds', 'feature_read_seconds')}
    def teacher_cost(group):
        return {k: {'sum': sum(r['usage'][k] for r in group), 'mean': float(np.mean([r['usage'][k] for r in group]))}
                for k in ('prompt_tokens', 'completion_tokens', 'latency_seconds')}
    result = dict(meta=meta, layers=layers, problems=problems, model_metadata=plan['planner'],
        validation=dict(ridge_raw=metrics(val, raw), ridge=metrics(val, projected),
                        uniform=metrics(val, uniform), position=metrics(val, position)),
        ridge_cpu_timing=perf, teacher_cost={'all': teacher_cost(train+val), 'validation': teacher_cost(val)},
        audit={split: [{k: row[k] for k in ('id','recovered','npz','feature_sha256','teacher','usage')}
                      for row in group] for split, group in rows.items()})
    p.atomic_save(output / 'analysis.json', result)
    with (output / 'layers.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['layer','alpha','raw_mae','raw_rmse','raw_half_l1','projected_mae','projected_rmse','projected_half_l1'])
        for item in layers:
            writer.writerow([item['layer'], item['alpha'], *(
                item[k][m] for k in ('raw','projected') for m in ('mae','rmse','half_l1'))])
    print(json.dumps({k: result[k] for k in ('meta','validation','ridge_cpu_timing','teacher_cost')}, indent=2))


def main():
    phase, *extra = sys.argv[1:]
    plan = p.prepare()
    if phase in ('audit', 'study'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('Run study with CUDA_VISIBLE_DEVICES empty')
        if phase == 'audit':
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(plan['planner']['path'], local_files_only=True)
            rows, paths = audit(plan, tokenizer)
            print(json.dumps(dict(counts={k: len(v) for k, v in rows.items()},
                                  source_sha256={str(f): p.file_hash(f) for f in set(paths)})))
            return 0
        if DEST.exists():
            raise FileExistsError(DEST)
        if len(extra) != 1 or not Path(extra[0]).is_file():
            raise ValueError('Supply the JSON produced by the tokenizer audit')
        rows, paths = audit(plan)
        seal = {str(f): p.file_hash(f) for f in set(paths)}
        if p.read(extra[0]) != dict(counts={k: len(v) for k, v in rows.items()}, source_sha256=seal):
            raise ValueError('Tokenizer audit does not cover these exact inputs')
        DEST.parent.mkdir(parents=True, exist_ok=True)
        with p.lock(DEST.parent / 'initialize'), TemporaryDirectory(dir=DEST.parent) as temporary:
            if DEST.exists():
                raise FileExistsError(DEST)
            output = Path(temporary) / DEST.name
            output.mkdir()
            for name in ('plan.json', *(f'{phase}-{job}.json' for phase, job in r.GATES)):
                shutil.copy2(SOURCE / name, output / name)
            study(plan, rows, output)
            if any(p.file_hash(f) != sha for f, sha in seal.items()):
                raise ValueError('An input changed while fitting')
            p.atomic_save(output / 'source_sha256.json', seal)
            output.rename(DEST)
        return 0
    if phase not in ('capture', 'teacher', 'solver', 'predict', 'analyze'):
        raise ValueError('Unsupported phase')
    p.base.probe_info(DEST, plan)
    p.OUT = DEST.parent
    sys.argv = [sys.argv[0], phase, '--planner-smoke-job', '222779', '--hidden-smoke-job', '222780',
                *(['--split', 'evaluation'] if phase in ('capture','teacher') else []), *extra]
    return p.main()


if __name__ == '__main__':
    raise SystemExit(main())
