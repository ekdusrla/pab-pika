from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..common import file_hash, seal
from ..difficulty_f3_main import protocol, run
from . import analyze
from .handoff_receipt import COMMIT


def fixture():
    ids = list(range(15))
    outer=[]
    for i in range(5):
        test=ids[i*3:(i+1)*3]
        train=[p for p in ids if p not in test]
        outer.append(dict(fold=i,train=train,test=test,
                          inner=dict(seed0=dict(train=train[3:],val=train[:3]))))
    doc=seal(dict(train=[dict(id=f'problem-{i}',original_id=i) for i in ids]))
    receipt=seal(dict(manifest=doc['fingerprint'],upstream_commit=COMMIT,accepted=ids[:-1],
                      levels={str(i):[2,4] for i in ids[:-1]},outer=outer,
                      steps_sha256={str(i):f'fixture-{i}' for i in ids[:-1]},
                      historical_probe_full_cohort={}))
    return doc,receipt


class TestPaired(unittest.TestCase):
    def test_fixed_projection_and_leakage(self):
        _,r=fixture()
        ids=r['accepted'][:-1]
        folds=analyze.fixed_folds(r,ids)
        self.assertEqual(sorted(i for f in folds for i in f['holdout']),ids)
        self.assertNotIn(13,folds[4]['holdout'])
        r['outer'][0]['inner']['seed0']['val'].append(0)
        with self.assertRaises(ValueError):
            analyze.fixed_folds(r,ids)
        with self.assertRaises(ValueError):
            analyze.fixed_folds(fixture()[1],[0,1,2,3])

    def test_pending_is_not_excluded(self):
        doc,r=fixture()
        with self.assertRaisesRegex(ValueError,'15 candidates still resumable'):
            analyze.common_cohort(doc,r,lambda row,p:None)

    def test_mock_full_path_both_models_and_parent_preservation(self):
        doc,receipt=fixture()
        shape=(2,1,8192)
        rng=np.random.default_rng(1)
        f3=protocol.f3
        with TemporaryDirectory() as tmp, patch.object(protocol,'LAYERS',(0,)), patch.object(
                protocol,'f3',side_effect=lambda marker,end:f3(marker,end,(0,))), patch.object(analyze,'LAYERS_8B',(0,)):
            root=Path(tmp)/doc['fingerprint']
            ext=Path(tmp)/'8b'; ext.mkdir()
            for row in doc['train']:
                i=row['original_id']
                if i==13:
                    cap=run.store(root,row,'capture',dict(status='final_failure',reason='too many steps'),None,0)
                    run.store(root,row,'teacher',dict(status='blocked',reason='capture failed',parent=cap['fingerprint']),None,0)
                    continue
                p=run.scope_for(root,row)/'f.npz'
                p.parent.mkdir(parents=True)
                np.savez(p,marker=rng.random(shape).astype(np.float16),end=np.zeros(shape[1:],dtype=np.float16))
                cap=run.store(root,row,'capture',dict(status='success',archive=p.name,archive_sha256=file_hash(p),
                    generated_ids=[20,21,22],marker_positions=[0,1],layers=[0],finish_reason='stop',
                    eos_position=2,final_position=1,steps=['one','two']),None,0)
                run.store(root,row,'teacher',dict(status='success',parent=cap['fingerprint'],levels=[1,5]),None,0)
                if i in receipt['accepted']:
                    np.savez(ext/f'{i}.npz',marker=rng.random((2,1,4096)).astype(np.float16),
                             end=np.zeros((1,4096),dtype=np.float16),layers=[0],
                             problem_id=i,steps_sha256=f'fixture-{i}')
            before={p:file_hash(p) for p in root.rglob('*') if p.is_file()}
            report=analyze.run_analysis(doc,receipt,root=root,feature_8b=ext)
            self.assertEqual(report['cohort']['common_ids'],list(range(13)))
            self.assertEqual(report['cohort']['new_only'],[14])
            self.assertEqual(report['cohort']['historical_only'],[13])
            self.assertEqual(report['model70b']['steps'],26)
            self.assertTrue(report['comparison']['same_problem_refit'])
            self.assertEqual(report['comparison']['model8b']['problems'],13)
            self.assertEqual({p:file_hash(p) for p in root.rglob('*') if p.is_file()},before)
            without=analyze.run_analysis(doc,receipt,root=root)
            self.assertFalse(without['comparison']['same_problem_refit'])
