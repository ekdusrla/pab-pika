"""Problem-grouped Ridge F3 training using the historical scaler and solver."""
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import resource
import sys
import time

import numpy as np

from ..common import file_hash, read, seal, verify
from .protocol import ALPHAS, LAYERS, ORIGINAL, WIDTH, f3


def historical():
    # Only the SHA-verified local upstream implementation is imported.
    if str(ORIGINAL) not in sys.path:
        sys.path.insert(0, str(ORIGINAL))
    import train_probe_mlp as original
    import torch

    torch.set_num_threads(1)
    original.DEV = 'cpu'
    return original


def folds_for(ids):
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit

    ids = np.asarray(ids)
    if len(set(ids)) < 5:
        raise ValueError('Need five distinct accepted problems')
    outer = list(GroupKFold(5).split(ids, groups=ids))
    outer.append((np.arange(len(ids)), np.empty(0, dtype=int)))
    splits = []
    for train, test in outer:
        inner_train, valid = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=0)
                                  .split(ids[train], groups=ids[train]))
        a,b = train[inner_train],train[valid]
        if set(ids[a]) & set(ids[b]) or set(ids[train]) & set(ids[test]):
            raise ValueError('Problem leakage')
        splits.append((train,test,a,b))
    return splits


def select(matrix, labels, ids, layers=LAYERS, alphas=ALPHAS):
    original = historical()
    groups = folds_for(ids)
    best = [None] * len(groups)
    for layer in layers:
        x = matrix(layer)
        if x.ndim != 2 or x.shape[0] != len(labels) or not np.isfinite(x).all():
            raise ValueError('Invalid grid matrix')
        for i, (_, _, a, b) in enumerate(groups):
            scaler = original.Scaler().fit(x[a])
            xa, xb = scaler.transform(x[a]), scaler.transform(x[b])
            for alpha in alphas:
                model = original.ridge_fit(xa, labels[a], alpha)
                err = float(np.mean((original.ridge_pred(model, xb) - labels[b])**2))
                if not np.isfinite(err):
                    raise ValueError('Nonfinite validation MSE')
                key = (err, layer, alpha)
                if best[i] is None or key < best[i]:
                    best[i] = key
    oof = np.full(len(labels), np.nan)
    receipts = []
    for (err, layer, alpha), (train, test, a, b) in zip(best, groups, strict=True):
        x = matrix(layer)
        scaler = original.Scaler().fit(x[train])
        model = original.ridge_fit(scaler.transform(x[train]), labels[train], alpha)
        if len(test):
            oof[test] = original.ridge_pred(model, scaler.transform(x[test]))
        receipts.append(dict(mse=err, layer=layer, alpha=alpha,
                             train=np.unique(ids[train]).tolist(), test=np.unique(ids[test]).tolist(),
                             inner_train=np.unique(ids[a]).tolist(), inner_validation=np.unique(ids[b]).tolist()))
    if not np.isfinite(oof).all():
        raise ValueError('Missing out-of-fold prediction')
    return dict(mu=scaler.mu, sd=scaler.sd, w=model['w'], bias=np.asarray(model['b'])), receipts, oof


def fit(root, doc, store, load_feature):
    started = time.monotonic()
    rows, sources, excluded = [], [], []
    for row in doc['train']:
        c, t = (store(root, row, name) for name in ('capture', 'teacher'))
        if c is None or t is None:
            raise ValueError('Training contains resumable work')
        if c['status'] != 'success' or t['status'] != 'success':
            stage, receipt = ('capture', c) if c['status'] != 'success' else ('teacher', t)
            excluded.append(dict(id=row['id'], original_id=row['original_id'], level=row['level'],
                                 category=row['category'], stage=stage, reason=receipt['reason'],
                                 capture_attempts=c.get('attempts', []), teacher_attempts=t.get('attempts', [])))
            continue
        if t['parent'] != c['fingerprint'] or len(c['steps']) != len(t['levels']):
            raise ValueError('Teacher/Capture mismatch')
        rows.append((row, c, t['levels']))
        sources.append(dict(id=row['id'], capture=c['fingerprint'], teacher=t['fingerprint'],
                            archive_sha256=c['archive_sha256']))
    sizes = np.array([len(y) for _,_,y in rows])
    labels = np.array([v for _,_,y in rows for v in y], dtype=float)
    ids = np.repeat([row['original_id'] for row,_,_ in rows], sizes)
    # Cache compressed features once in RAM; only one FP32 F3 matrix is assembled at a time.
    arrays = [load_feature(root,row,c) for row,c,_ in rows]
    def matrix(layer):
        i = LAYERS.index(layer)
        return np.concatenate([np.concatenate((m[:,i],np.broadcast_to(e[i],m[:,i].shape)),axis=1)
                               for m,e in arrays]).astype(np.float32)
    weights, receipts, oof = select(matrix, labels, ids)
    original = historical()
    metrics = {k:float(v) if np.isfinite(v) else None for k,v in original.metrics(ids,labels,oof).items()}
    step_positions=np.concatenate([np.arange(n) for n in sizes])
    baselines={name:{k:float(v) if np.isfinite(v) else None for k,v in values.items()}
               for name,values in original.run_baselines(ids,step_positions,np.repeat(sizes,sizes),labels,
                                                          [(a,b) for a,b,*_ in folds_for(ids)[:-1]]).items()}
    pos,relative = defaultdict(list),defaultdict(list)
    for _,_,ys in rows:
        for i,y in enumerate(ys):
            pos[f'{len(ys)}:{i}'].append(y)
            relative[str(round(i/max(1,len(ys)-1),1))].append(y)
    position = {k:sum(v)/len(v) for k,v in pos.items()}
    relative = {k:sum(v)/len(v) for k,v in relative.items()}
    out = root/'fit'
    out.mkdir(exist_ok=True)
    # A unique name avoids overwriting an orphaned model after interruption.
    model = out/f'weights-{time.time_ns()}.npz'
    with model.open('xb') as stream:
        np.savez(stream,**weights)
    final = receipts.pop()
    return seal(dict(manifest=doc['fingerprint'], configuration=final, outer=receipts,
                     source=sources, excluded=excluded, n_problems=len(rows), n_steps=len(labels),
                     layer=final['layer'], alpha=final['alpha'], metrics=metrics, baselines=baselines, feature='F3',
                     weights=model.name, weights_sha256=file_hash(model), position=position,
                     relative=relative, global_mean=float(labels.mean()), seconds=time.monotonic()-started,
                     max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     sklearn=version('scikit-learn'), historical_fold_alignment='unverified'))


def benchmark():
    start = time.monotonic()
    n, width = 2000*4, WIDTH*2
    ids = np.repeat(np.arange(2000),4)
    train,test,a,b = folds_for(ids)[0]
    rng = np.random.default_rng(42)
    # Synthetic inputs only. Benchmark one representative candidate and one outer refit.
    x = rng.random((n,width),dtype=np.float32)
    y = np.tile([1.,2.,3.,4.],2000)
    original = historical()
    timings = {}
    for name, fitting, validation in (('inner',a,b),('outer_refit',train,test)):
        t = time.monotonic()
        sc = original.Scaler().fit(x[fitting])
        model = original.ridge_fit(sc.transform(x[fitting]),y[fitting],10000)
        raw = original.ridge_pred(model,sc.transform(x[validation]))
        if not np.isfinite(raw).all():
            raise ValueError('Ridge benchmark is nonfinite')
        timings[name] = time.monotonic()-t
    return dict(shape=list(x.shape), timings=timings,
                cv_estimate_seconds=270*timings['inner']+6*timings['outer_refit'],
                wall_seconds=time.monotonic()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def load_probe(root, doc):
    meta = verify(read(root/'fit'/'model.json'))
    path = root/'fit'/meta['weights']
    if (meta['manifest'] != doc['fingerprint'] or Path(meta['weights']).name != meta['weights']
            or file_hash(path) != meta['weights_sha256'] or meta['layer'] not in LAYERS
            or meta['alpha'] not in ALPHAS):
        raise ValueError('Foreign or modified Probe')
    with np.load(path,allow_pickle=False) as z:
        weights = {k:z[k] for k in z.files}
    if (set(weights) != {'mu','sd','w','bias'} or weights['w'].shape != (WIDTH*2,)
            or any(weights[k].shape != (1, WIDTH*2) for k in ('mu','sd'))
            or any(not np.isfinite(v).all() for v in weights.values()) or (weights['sd'] <= 0).any()):
        raise ValueError('Invalid F3 Probe artifact')
    return meta, weights
