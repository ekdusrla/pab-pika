"""Training-only model selection and held-out Credit diagnostics."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import random
import time

from ..common import FEATURE, credit_contract, digest, file_hash, project_credits, read, seal, verify
from ..credit_v1.train import fit_grid
from ..learning import feature_rows, predict
from ..llama70b_awq_pilot_v1 import pilot as awq
from ..solver_y3_500_v1.runner import position_table
from experiment_state import atomic_save, lock
from .data import CHUNK_SIZE
from .pipeline import scoped_path, training_journal


def labeled_rows(root, manifest):
    import numpy as np

    fresh = [r for k in ('train', 'validation', 'diagnosis') for r in manifest['splits'][k]
             if r['id'] not in manifest['reuse']]
    chunks = {r['id']: i // CHUNK_SIZE + 1 for i, r in enumerate(fresh)}
    groups = {}
    sources = []
    dim = manifest['plan']['config']['hidden_size']
    layers = range(manifest['plan']['config']['selection_max_layer'] + 1)
    for role in ('train', 'validation', 'diagnosis'):
        groups[role] = []
        for row in manifest['splits'][role]:
            path = scoped_path(root, manifest, 'training', chunks.get(row['id'], 1))
            cap, label = (training_journal(path, manifest, row, name) for name in ('capture', 'teacher'))
            if cap['status'] != 'success' or label['status'] != 'success':
                raise ValueError(f'Incomplete labeled example: {row["id"]}')
            cap = cap['result']
            if (cap['feature_definition'] != FEATURE or cap['steps_fingerprint'] != digest(cap['steps'])
                    or label['request'] != awq.base.teacher_payload(row, cap, manifest, manifest['plan'])):
                raise ValueError(f'Feature/Teacher request mismatch: {row["id"]}')
            target = credit_contract(label['parsed']['credits'], len(cap['steps']))
            if awq.base.validate(label['result'], 'teacher', {'n_steps': len(target)})['credits'] != target:
                raise ValueError(f'Teacher response/parsed label mismatch: {row["id"]}')
            features = feature_rows({'capture': cap}, layers)
            if (len(features) != len(target) or any(v.shape != (dim,) or v.dtype != np.float32
                    or not np.isfinite(v).all() for f in features for v in f.values())):
                raise ValueError(f'Invalid feature shapes or values: {row["id"]}')
            sources.append(dict(id=row['id'], split=role, feature=cap['features'],
                                teacher_stage_sha256=digest(label)))
            groups[role].append(dict(id=row['id'], capture={**cap, 'features': features},
                                     teacher=dict(credits=target), level=row['level']))
    return groups, sources


def diagnostic(rows, model, layer, positions):
    outputs = []
    for row in rows:
        target = row['teacher']['credits']
        n = len(target)
        vectors = dict(ridge=predict(model, row, layer)['credits'],
                       uniform=project_credits([1.] * n)['credits'],
                       position=project_credits(positions.get(n, [1.] * n))['credits'])
        errors = {name: sum(abs(a - b) for a, b in zip(target, vec, strict=True)) / n
                  for name, vec in vectors.items()}
        outputs.append(dict(id=row['id'], level=row['level'], teacher=target, credits=vectors, mae=errors))
    return outputs


def curve(train, validation, layers, alphas, sizes, seed):
    """Nested problem subsamples and independent perturbations of Validation."""
    records = []
    for repetition in range(3):
        subset = list(train)
        random.Random(seed + repetition).shuffle(subset)
        validation_subset = random.Random(seed + 100 + repetition).sample(
            validation, max(1, len(validation) * 4 // 5))
        for size in sizes:
            _, choice = fit_grid(subset[:size], validation_subset, layers, alphas)
            selected = next(r for r in choice['selection_scores']
                            if (r['layer'], r['alpha']) == (choice['best_layer_idx'], choice['alpha']))
            records.append(dict(repetition=repetition, train_size=size, **selected,
                                grid=choice['selection_scores'], train_ids=[r['id'] for r in subset[:size]],
                                validation_ids=[r['id'] for r in validation_subset]))
    return records


def fit(root, manifest):
    import joblib
    import tempfile
    import os

    out = root / manifest['fingerprint'] / 'fit'
    if out.resolve() != out:
        raise ValueError('Fit output redirects outside its run')
    with lock(out / 'writer'):
        if (out / 'model.json').exists():
            return load_model(root, manifest, load_pipeline=False)
        if version('scikit-learn') != manifest['baseline']['meta']['sklearn']:
            raise ValueError('Require the Pilot scikit-learn environment')
        begin = time.perf_counter()
        groups, sources = labeled_rows(root, manifest)
        train, validation, diagnosis = (groups[key] for key in ('train', 'validation', 'diagnosis'))
        layers = list(range(manifest['plan']['config']['selection_max_layer'] + 1))
        alphas = manifest['plan']['alphas']
        curves = curve(train, validation, layers, alphas, (24, 50, 100, len(train)), manifest['seed'])
        model, choice = fit_grid(train, validation, layers, alphas)
        layer = choice['best_layer_idx']
        selected = next(r for r in choice['selection_scores'] if (r['layer'], r['alpha']) ==
                        (layer, choice['alpha']))
        curves.append(dict(repetition=None, train_size=len(train), **selected,
                           train_ids=[r['id'] for r in train], validation_ids=[r['id'] for r in validation],
                           grid=choice['selection_scores']))
        positions = position_table(train)
        baseline = joblib.load(manifest['baseline']['path'])
        expanded_diag = diagnostic(diagnosis, model, layer, positions)
        baseline_diag = diagnostic(diagnosis, baseline, manifest['baseline']['meta']['best_layer_idx'], positions)
        stability = {str(size): dict(Counter(f"{rec['layer']}/{rec['alpha']}" for rec in curves
                    if rec['train_size'] == size)) for size in (24, 50, 100, len(train))}
        with tempfile.NamedTemporaryFile(dir=out, suffix='.joblib', delete=False) as temp:
            tmp = Path(temp.name)
            try:
                joblib.dump(model, temp)
                temp.flush()
                os.fsync(temp.fileno())
                checksum = file_hash(tmp)
                artifact = out / f'{checksum}.joblib'
                os.replace(tmp, artifact)
            finally:
                tmp.unlink(missing_ok=True)
        atomic_save(out / 'model.json', seal(dict(manifest=manifest['fingerprint'],
            artifact=artifact.name, sha256=checksum, layer=layer, alpha=choice['alpha'],
            positions={str(n): v for n, v in positions.items()}, sklearn=version('scikit-learn'),
            sources=sources, selection=choice, curves=curves, selection_counts=stability,
            diagnosis=expanded_diag, baseline_diagnosis=baseline_diag,
            diagnosis_mean_mae={name: sum(r['mae'][name] for r in expanded_diag) / len(expanded_diag)
                                for name in ('ridge', 'uniform', 'position')},
            baseline_diagnosis_mean_mae=sum(r['mae']['ridge'] for r in baseline_diag) / len(baseline_diag),
            wall_seconds=time.perf_counter() - begin)))
        return load_model(root, manifest, load_pipeline=False)


def load_model(root, manifest, load_pipeline=False):
    out = root / manifest['fingerprint'] / 'fit'
    meta = verify(read(out / 'model.json'))
    expected = [dict(id=r['id'], split=k) for k in ('train', 'validation', 'diagnosis')
                for r in manifest['splits'][k]]
    recorded = [dict(id=r['id'], split=r['split']) for r in meta['sources']]
    artifact = out / f"{meta['sha256']}.joblib"
    if (expected != recorded or artifact.name != meta['artifact'] or meta['manifest'] != manifest['fingerprint']
            or file_hash(artifact) != meta['sha256'] or meta['alpha'] not in manifest['plan']['alphas']
            or not 0 <= meta['layer'] <= manifest['plan']['config']['selection_max_layer']):
        raise ValueError('Expanded Ridge provenance mismatch')
    if load_pipeline:
        import joblib
        if version('scikit-learn') != meta['sklearn']:
            raise ValueError('Expanded Ridge environment differs')
        model = joblib.load(artifact)
        if (model.n_features_in_ != manifest['plan']['config']['hidden_size']
                or model.named_steps['regressor'].alpha != meta['alpha']):
            raise ValueError('Expanded Ridge model differs')
        return {**meta, 'pipeline': model}
    return meta
