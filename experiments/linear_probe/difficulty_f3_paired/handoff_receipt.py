"""Create a sealed sidecar without writing to the frozen main experiment."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ..common import digest, seal
from ..difficulty_f3_main import fit, handoff, protocol

COMMIT = 'c552742ae2de66edf9cf97fbb5ef9a8466c882da'
PREFIX = 'experiments/probe_budget/'


def build(doc):
    hashes = {}
    def read_git(name):
        path = PREFIX + name
        raw = subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'])
        hashes[path] = hashlib.sha256(raw).hexdigest()
        return raw
    def lines(name):
        return [json.loads(line) for line in read_git(name).splitlines() if line.strip()]

    source = json.loads(read_git('data_v2/math_train_sample2000.json'))
    accepted = lines('data_v2/labels/problems.jsonl')
    excluded = [r for i in (0, 1, 2, 3, 4, 5, 7)
                for r in lines(f'data_v2/gen/excluded_shard{i}.jsonl')]
    folds = json.loads(read_git('data_v2/labels/cv_folds.json'))['outer']
    versions = json.loads(read_git('data_v2/labels/versions.json'))
    baseline = json.loads(read_git('data_v2/probe_report/baselines.json'))
    historical_probe, = json.loads(read_git('data_v2/probe_report/results.json'))['ridge_F3']
    read_git('export_labels.py')
    read_git('train_probe_mlp.py')
    originals = {r['problem_id']: r for r in source}
    if len(source) != 2000 or len(originals) != 2000:
        raise ValueError('Unexpected source cohort')
    for row in doc['train']:
        orig = originals[row['original_id']]
        if (row['query'], row['train_idx'], row['level'], row['category']) != (
                orig['problem'], orig['train_idx'], orig['level'], orig['type']):
            raise ValueError('Source mapping differs')
    for r in accepted + excluded:
        orig = originals[r['problem_id']]
        if (r['level'], r['type']) != (orig['level'], orig['type']):
            raise ValueError('Exported metadata differs')
    for r in accepted:
        if (r['train_idx'] != originals[r['problem_id']]['train_idx']
                or not (r['n_steps'] == len(r['steps']) == len(r['evaluated_levels']) == len(r['credits']))):
            raise ValueError('Exported step metadata differs')
    ids = [r['problem_id'] for r in accepted]
    excluded_ids = [r['problem_id'] for r in excluded]
    if ids != sorted(set(ids)) or len(set(excluded_ids)) != len(excluded_ids):
        raise ValueError('Duplicate or unsorted export')
    bundle = dict(accepted={str(r['problem_id']):r['evaluated_levels'] for r in accepted},
                  excluded={str(r['problem_id']):r['reason'] for r in excluded},
                  sklearn_version=versions['scikit-learn'], folds=[
                    dict(train=list(map(str,f['train'])),test=list(map(str,f['test'])),
                         inner_train=list(map(str,f['inner']['seed0']['train'])),
                         inner_validation=list(map(str,f['inner']['seed0']['val']))) for f in folds])
    summary = handoff.check(doc,bundle)
    if [f['fold'] for f in folds] != list(range(5)):
        raise ValueError('Noncanonical fold order')
    module = fit.historical()
    pid,k,n,y = module.flat([dict(pid=r['problem_id'],y=np.asarray(r['evaluated_levels'],float))
                             for r in accepted])
    splits = []
    for f in folds:
        tr,te = (np.flatnonzero(np.isin(pid,f[key])) for key in ('train','test'))
        splits.append((tr,te))
        if set(f['inner']) != {'seed0','seed1','seed2'}:
            raise ValueError('Inner seeds differ')
        for seed in range(3):
            a,b = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
                       .split(np.zeros(len(tr)),y[tr],pid[tr]))
            expected = f['inner'][f'seed{seed}']
            if any(sorted(set(pid[tr[ix]])) != expected[key] for key,ix in (('train',a),('val',b))):
                raise ValueError('Exported inner split differs')
    observed = module.run_baselines(pid,k,n,y,splits)
    for method, metrics in baseline.items():
        for key, v in metrics.items():
            actual = observed[method][key]
            if not ((math.isnan(v) and math.isnan(actual)) or abs(v-actual)<1e-9):
                raise ValueError(f'Archived baseline differs: {method}/{key}')
    regenerated = list(GroupKFold(5).split(np.zeros(len(y)),y,pid))
    matches = [sorted(set(pid[te]))==f['test'] for (_,te),f in zip(regenerated,folds,strict=True)]
    return seal(dict(manifest=doc['fingerprint'],upstream_commit=COMMIT,input_sha256=hashes,
        accepted=sorted(ids),excluded=sorted(excluded,key=lambda x:x['problem_id']),
        levels=bundle['accepted'],outer=folds,versions=versions,
        steps_sha256={str(r['problem_id']):digest(r['steps']) for r in accepted},
        historical_probe_full_cohort=historical_probe,
        verification=dict(**summary,inner_recomputed=15,baseline_tolerance=1e-9,
                          verification_sklearn=sklearn.__version__,
                          outer_source='exported_explicit_ids',
                          local_outer_regeneration_matches=matches,
                          outer_test_problems=[len(f['test']) for f in folds],
                          outer_test_steps=[int(len(te)) for _,te in splits])))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    receipt=build(protocol.load(a.manifest))
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(receipt,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(receipt['fingerprint'],receipt['verification'])
