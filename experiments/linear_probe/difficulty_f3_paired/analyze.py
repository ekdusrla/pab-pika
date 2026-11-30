"""Independent, read-only nested CV on the common valid problem IDs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..common import file_hash, read, seal, verify
from ..difficulty_f3_main import fit, protocol, run
from .handoff_receipt import COMMIT

LAYERS_8B = tuple(range(0, 33, 4))


def common_cohort(doc, receipt, fetch):
    historical = set(receipt['accepted'])
    accepted = {}
    failed = {}
    pending = []
    for row in doc['train']:
        i = row['original_id']
        cap,teacher = (fetch(row,phase) for phase in ('capture','teacher'))
        if cap is None or teacher is None or any(v['status'] not in run.runtime.TERMINAL
                                                  for v in (cap,teacher)):
            pending.append(i)
            continue
        if teacher.get('parent') != cap['fingerprint']:
            raise ValueError(f'Teacher/feature provenance differs: {i}')
        if cap['status'] == 'success' and teacher['status'] == 'success':
            levels = teacher['levels']
            if (not 2<=len(levels)<=5 or len(levels)!=len(cap['steps'])
                    or any(type(y) is not int or not 1<=y<=5 for y in levels)):
                raise ValueError(f'Invalid 70B Difficulty labels: {i}')
            accepted[i] = (row,cap,teacher)
        else:
            stage,item = ('capture',cap) if cap['status']!='success' else ('teacher',teacher)
            failed[i] = dict(stage=stage,reason=item['reason'])
    if pending:
        raise ValueError(f'{len(pending)} candidates still resumable; examples {pending[:5]}')
    ids = sorted(historical & accepted.keys())
    return {i:accepted[i] for i in ids}, dict(
        submitted_candidates=len(doc['train']),historical_accepted=len(historical),
        accepted_70b=len(accepted),common_problems=len(ids),common_ids=ids,
        historical_only=sorted(historical-accepted.keys()),new_only=sorted(accepted.keys()-historical),
        excluded_70b=failed)


def fixed_folds(receipt, ids):
    common = set(ids)
    if not common or len(common)!=len(ids):
        raise ValueError('Common cohort must be nonempty and unique')
    if [f['fold'] for f in receipt['outer']]!=list(range(5)):
        raise ValueError('Require five explicit historical folds')
    seen=set()
    out=[]
    for outer in receipt['outer']:
        groups = [outer['train'],outer['test'],outer['inner']['seed0']['train'],outer['inner']['seed0']['val']]
        if any(len(g)!=len(set(g)) for g in groups):
            raise ValueError('Duplicate IDs in source fold')
        tr,te,a,b = [common & set(g) for g in groups]
        if (not all((tr,te,a,b)) or tr & te or tr|te!=common or a & b or a|b!=tr or seen & te):
            raise ValueError(f'Empty, leaking or incomplete projected fold {outer["fold"]}')
        seen |= te
        out.append(dict(fold=outer['fold'],outer_train=sorted(tr),holdout=sorted(te),
                        inner_train=sorted(a),inner_validation=sorted(b)))
    if seen!=common:
        raise ValueError('Missing common holdout IDs')
    return out


def honest_cv(labels, features, folds, layers, alphas=protocol.ALPHAS):
    old = fit.historical()
    ids = sorted(labels)
    pid=np.repeat(ids,[len(labels[i]) for i in ids])
    y=np.asarray([v for i in ids for v in labels[i]],dtype=float)
    if not np.isfinite(y).all() or not ((y>=1)&(y<=5)).all():
        raise ValueError('Invalid difficulty targets')
    groups=[tuple(np.flatnonzero(np.isin(pid,f[key]))
                  for key in ('outer_train','holdout','inner_train','inner_validation')) for f in folds]
    best=[None]*len(groups)
    def matrix(layer):
        answer=np.concatenate([features(i,layer) for i in ids]).astype(np.float32)
        if answer.ndim!=2 or len(answer)!=len(y) or not np.isfinite(answer).all():
            raise ValueError('Invalid candidate feature matrix')
        return answer
    for layer in layers:
        x=matrix(layer)
        for j,(_,_,a,b) in enumerate(groups):
            sc=old.Scaler().fit(x[a])
            xa,xb=sc.transform(x[a]),sc.transform(x[b])
            for alpha in alphas:
                model=old.ridge_fit(xa,y[a],alpha)
                mse=float(np.mean((old.ridge_pred(model,xb)-y[b])**2))
                if not np.isfinite(mse):
                    raise ValueError('Nonfinite inner score')
                key=(mse,layer,alpha)
                if best[j] is None or key<best[j]:
                    best[j]=key
    raw=np.full(len(y),np.nan)
    counts=[]
    by_layer=defaultdict(list)
    for index,(_,layer,_) in enumerate(best):
        by_layer[layer].append(index)
    x=None
    for layer, indices in by_layer.items():
        x=matrix(layer)
        for index in indices:
            mse,_,alpha=best[index]
            tr,te,a,b=groups[index]
            sc=old.Scaler().fit(x[tr])
            weights=old.ridge_fit(sc.transform(x[tr]),y[tr],alpha)
            if np.isfinite(raw[te]).any():
                raise ValueError('Duplicate out-of-fold assignment')
            raw[te]=old.ridge_pred(weights,sc.transform(x[te]))
    if not np.isfinite(raw).all():
        raise ValueError('Missing out-of-fold predictions')
    for f,(mse,layer,alpha),indices in zip(folds,best,groups,strict=True):
        counts.append(dict(fold=f['fold'],layer=layer,alpha=alpha,inner_mse=mse,
            denominators={key:dict(problems=len(f[key]),steps=len(ix))
                         for key,ix in zip(('outer_train','holdout','inner_train','inner_validation'),indices,strict=True)}))
    metrics=old.metrics(pid,y,raw)
    offset=0
    per_problem={}
    for i in ids:
        size=len(labels[i])
        pred=raw[offset:offset+size]
        per_problem[i]=dict(target=labels[i],prediction=pred.tolist(),mae=float(np.mean(np.abs(pred-labels[i]))))
        offset+=size
    return dict(problems=len(ids),steps=len(y),macro_problem_mae=float(np.mean([p['mae'] for p in per_problem.values()])),
                metrics={k:float(v) if np.isfinite(v) else None for k,v in metrics.items()},
                folds=counts,oof=per_problem)


def vectors(marker,end,layers,layer):
    j=layers.index(layer)
    return np.concatenate((marker[:,j],np.broadcast_to(end[j],marker[:,j].shape)),axis=1)


def run_analysis(doc, receipt, *, root, feature_8b=None):
    if receipt['manifest']!=doc['fingerprint'] or receipt['upstream_commit']!=COMMIT:
        raise ValueError('Handoff refers to a different experiment')
    if list(root.glob('train-*-resource-block.json')):
        raise ValueError('Unresolved training resource block')
    common,cohort=common_cohort(doc,receipt,lambda r,p:run.fetch(root,r,p))
    folds=fixed_folds(receipt,list(common))
    array70={i:run.archive(root,r,c) for i,(r,c,_) in common.items()}
    results70=honest_cv({i:t['levels'] for i,(_,_,t) in common.items()},
         lambda i,j:vectors(*array70[i],protocol.LAYERS,j),folds,protocol.LAYERS)
    source70={i:dict(capture=c['fingerprint'],teacher=t['fingerprint'],npz=c['archive_sha256'])
              for i,(_,c,t) in common.items()}
    if feature_8b is None:
        comparison=dict(status='missing_8b_features_for_refit',same_problem_refit=False)
    else:
        labels={i:receipt['levels'][str(i)] for i in common}
        array8={}
        hashes={}
        for i,y in labels.items():
            path=feature_8b/f'{i}.npz'
            with np.load(path,allow_pickle=False) as z:
                marker,end=z['marker'],z['end']
                if (int(z['problem_id'].item())!=i
                        or z['steps_sha256'].item()!=receipt['steps_sha256'][str(i)]
                        or tuple(z['layers'])!=LAYERS_8B or marker.shape!=(len(y),len(LAYERS_8B),4096)
                        or end.shape!=(len(LAYERS_8B),4096) or any(a.dtype!=np.float16 or not np.isfinite(a).all()
                                                      for a in (marker,end))):
                    raise ValueError(f'8B feature/archived labels do not align: {i}')
                array8[i]=marker,end
            hashes[i]=file_hash(path)
        results8=honest_cv(labels,lambda i,j:vectors(*array8[i],LAYERS_8B,j),folds,LAYERS_8B)
        comparison=dict(status='same_problem_refit',same_problem_refit=True,model8b=results8,
                        feature_8b_sha256=hashes,
                        macro_problem_mae_delta_70b_minus_8b=results70['macro_problem_mae']-results8['macro_problem_mae'])
    return seal(dict(manifest=doc['fingerprint'],handoff_receipt=receipt['fingerprint'],cohort=cohort,
               folds=folds,model70b=results70,source70=source70,comparison=comparison,
               historical_8b_full_cohort=receipt['historical_probe_full_cohort'],
               comparison_unit='same problems, each model uses its own steps and Teacher Difficulty'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('receipt',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--feature-8b',type=Path)
    a=p.parse_args()
    target=a.output.resolve()
    if target.is_relative_to(protocol.ROOT) or target.exists():
        p.error('Use a fresh output path outside the frozen runs')
    doc=protocol.load(a.manifest)
    report=run_analysis(doc,verify(read(a.receipt)),root=protocol.ROOT/a.manifest,feature_8b=a.feature_8b)
    with target.open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
