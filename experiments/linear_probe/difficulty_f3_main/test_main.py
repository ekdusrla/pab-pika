"""CPU contract and integration coverage for the isolated main study."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..common import seal
from . import evaluation, fit, handoff, protocol, run, runtime, schedule


def tiny():
    return dict(solver_templates=protocol.templates(),
                plan=dict(solver=dict(model='Qwen/QwQ-32B')),
                solver=dict(max_tokens=8192,temperature=.1,top_p=.9,seed=0),
                test=[dict(id=str(i),query=f'What is {i}+1?',answer=str(i+1),level=3)
                      for i in range(500)])


class Contracts(unittest.TestCase):
    def test_published_data(self):
        doc=protocol.build()
        self.assertEqual((len(doc['train']),len(doc['test'])),(2000,500))
        self.assertEqual(set(doc['layers']),set(range(0,81,10)))
        self.assertEqual(doc['historical_alignment'],'pending_handoff')
        protocol.verify_models(doc)

    def test_marker_positions_and_rejections(self):
        block=lambda i:f'{i}. A question\nHint: A hint\n<<<STEP>>>\n'
        text='**Decomposed Sub-questions:**\n'+block(1)+block(2)
        steps,positions=protocol.steps_and_positions(text,[text[:i+1] for i in range(len(text))])
        self.assertEqual(steps,['1. A question Hint: A hint','2. A question Hint: A hint'])
        self.assertTrue(all(text[:p+1].endswith(protocol.MARKER) for p in positions))
        for bad in (block(1),block(1)+block(1),block(1)+block(3),block(1)+block(2)+'3. Missing',
                    block(1)+block(2).replace('\n<<<STEP>>>',' <<<STEP>>>'),
                    ''.join(block(i) for i in range(1,8))):
            with self.assertRaises(ValueError):
                protocol.steps_and_positions(bad,[bad[:i+1] for i in range(len(bad))])

    def test_f3_and_teacher_budget(self):
        marker=np.ones((2,9,8192),dtype=np.float16)
        end=np.full((9,8192),2,dtype=np.float16)
        x=protocol.f3(marker,end)
        self.assertEqual(x.shape,(2,9,16384))
        self.assertTrue((x[...,:8192]==1).all() and (x[...,8192:]==2).all())
        marker[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            protocol.f3(marker,end)
        data={'1':{'evaluated_level':2,'credit':40},'2':{'evaluated_level':5,'credit':60}}
        self.assertEqual(runtime.labels(runtime.rules(),json.dumps(data),2,for_pab=True)['levels'],[2,5])
        with self.assertRaises(ValueError):
            runtime.labels(runtime.rules(),json.dumps({**data,'3':data['1']}),2)
        with self.assertRaises(ValueError):
            runtime.labels(runtime.rules(),json.dumps({'1':{'evaluated_level':9},'2':data['2']}),2)
        from probe_inference_v2 import allocate_tokens, polynomial_decay
        for vec,level in (([1,1],1),([1,3,5],2),([1,2,3,4,5],5)):
            self.assertEqual(protocol.budget(vec,level),allocate_tokens(
                vec,protocol.BUDGET[level-1],polynomial_decay).tolist())
        self.assertEqual(protocol.budget([-1,2],1,difficulty=True),
                         protocol.budget([.1,2],1))

    def test_capture_runs_greedy_and_extracts_processed_token(self):
        text='1. A\nHint: H\n<<<STEP>>>\n2. B\nHint: H\n<<<STEP>>>\n'
        tokens=[*map(ord,text),0]
        class Tok:
            eos_token_id=0
            def apply_chat_template(self,*a,**kw):
                return 'prompt'
            def __call__(self,*a,**kw):
                return SimpleNamespace(input_ids=torch.tensor([[1,2]]))
            def convert_tokens_to_ids(self,value):
                return 0
            def decode(self,ids,skip_special_tokens=True):
                return ''.join(chr(i) for i in ids if i)
        class Model:
            device='cpu'
            def __init__(self):
                self.i=0
            def __call__(self,**kwargs):
                logits=torch.full((1,1,128),-20.)
                logits[0,0,tokens[self.i]]=20
                hidden=tuple(torch.full((1,1,8192),float(self.i)) for _ in range(1))
                self.i+=1
                return SimpleNamespace(logits=logits,hidden_states=hidden,past_key_values=self.i)
        guard=SimpleNamespace(begin=lambda:None,check=lambda _:None,snapshot=lambda:{})
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'feature.npz'
            rec=runtime.capture(dict(plan=dict(config=dict(capture=dict(context=8192)))),
                                dict(query='Q',level=1),Model(),Tok(),guard,path,layers=(0,))
            self.assertEqual(rec['generated_ids'],tokens)
            self.assertEqual(rec['final_position'],len(tokens)-2)
            with np.load(path,allow_pickle=False) as z:
                self.assertEqual(z['marker'][:,0,0].tolist(),[i+1 for i in rec['marker_positions']])
                self.assertEqual(z['end'][0,0],len(tokens)-1)

    def test_grouped_fold_scaler_and_model(self):
        rng=np.random.default_rng(1)
        ids=np.repeat(np.arange(20),3)
        labels=np.tile([1.,3.,5.],20)
        x=rng.random((60,10),dtype=np.float32)
        w,recs,oof=fit.select(lambda l:x+l*.00001,labels,ids,layers=(0,10),alphas=(10,100))
        self.assertEqual(len(recs),6)
        self.assertEqual(sorted(i for f in recs[:5] for i in f['test']),list(range(20)))
        for f in recs:
            self.assertFalse(set(f['train'])&set(f['test']))
            self.assertFalse(set(f['inner_train'])&set(f['inner_validation']))
            self.assertEqual(set(f['inner_train'])|set(f['inner_validation']),set(f['train']))
        np.testing.assert_allclose(w['mu'],(x+recs[-1]['layer']*.00001).mean(axis=0,keepdims=True))
        self.assertTrue(np.isfinite(oof).all())

    def test_historical_gate_requires_complete_grouped_handoff(self):
        doc={'train':[{'original_id':i} for i in range(2000)]}
        accepted={str(i):[3]*(4 if i<1827 else 3) for i in range(1988)}
        folds=[]
        ids=list(accepted)
        for i in range(5):
            test=ids[i::5]
            train=[x for x in ids if x not in set(test)]
            folds.append(dict(test=test,train=train,inner_train=train[1:],inner_validation=train[:1]))
        bundle=dict(accepted=accepted,excluded={str(i):'failed' for i in range(1988,2000)},
                    folds=folds,sklearn_version='archived')
        self.assertEqual(handoff.check(doc,bundle)['steps'],7791)
        bundle['folds'][0]['inner_validation'].append(bundle['folds'][0]['test'][0])
        with self.assertRaises(ValueError):
            handoff.check(doc,bundle)


class Integration(unittest.TestCase):
    def test_fit_artifact_round_trip_and_prediction(self):
        rng=np.random.default_rng(4)
        doc=seal({'train':[dict(id=f't{i}',original_id=i,level=2,category='algebra') for i in range(10)]})
        vectors = {r['id']:(rng.random((2,2,8192)).astype(np.float16),
                             rng.random((2,8192)).astype(np.float16)) for r in doc['train']}
        def fetch(root,row,phase):
            if phase=='capture':
                return dict(status='success',steps=['1. A','2. B'],fingerprint=row['id'],archive_sha256='mock')
            return dict(status='success',levels=[1,4],fingerprint='teacher-'+row['id'],parent=row['id'])
        def load_feature(root,row,cap):
            return vectors[row['id']]
        select=fit.select
        with TemporaryDirectory() as temp, patch.object(fit,'LAYERS',(0,10)), patch.object(
                fit,'select',side_effect=lambda matrix,y,ids:select(matrix,y,ids,layers=(0,10),alphas=(10,100))):
            root=Path(temp)
            meta=fit.fit(root,doc,fetch,load_feature)
            (root/'fit/model.json').write_text(json.dumps(meta))
            actual,weights=fit.load_probe(root,doc)
            self.assertEqual((actual['n_problems'],actual['n_steps']),(10,20))
            self.assertEqual(len(actual['outer']),5)
            result=evaluation.predict({},dict(status='success',fingerprint='p',layers=[0,10]),
                                      actual,weights,vectors['t0'])
            self.assertEqual(result['status'],'success')
            self.assertEqual(len(result['difficulty']),2)

    def test_arm_isolation_and_500_denominator(self):
        doc=seal(tiny())
        meta=dict(weights_sha256='a',position={},relative={},global_mean=3)
        arms=protocol.ARMS
        unit=dict(prompt_tokens=10,completion_tokens=3,latency_seconds=1.)
        with TemporaryDirectory() as directory:
            root=Path(directory)/doc['fingerprint']
            for i,row in enumerate(doc['test']):
                parent=dict(status='success',steps=['1. A','2. B'],attempts=[dict(usage=unit)])
                if i==0:
                    parent.update(status='final_failure',reason='seven_steps')
                cap=run.store(root,row,'capture',parent,None,1)
                teacher=dict(status='success',parent=cap['fingerprint'],credits=[20,80],
                             attempts=[dict(usage=unit)])
                prediction=dict(status='success',parent=cap['fingerprint'],difficulty=[1,3],
                                weights_sha256='a',seconds=.01)
                if i==1:
                    teacher.update(status='final_failure',reason='missing_credit')
                if i==2:
                    prediction.update(status='final_failure',reason='nonfinite')
                sources=dict(capture=cap,teacher=run.store(root,row,'teacher',teacher,None,1),
                             predict=run.store(root,row,'predict',prediction,None,1))
                for arm in arms:
                    planned=evaluation.plan(doc,row,arm,sources,meta)
                    if planned['status']=='ready':
                        planned.update(status='success',correct=i%2==0,attempts=[dict(usage=unit)])
                    run.store(root,row,arm,planned,None,1)
            summary=evaluation.analyze(doc,root,arms,run.fetch)
            self.assertEqual(summary['arms']['vanilla']['valid'],500)
            self.assertEqual(summary['arms']['pab']['valid'],498)
            self.assertEqual(summary['arms']['probe']['valid'],498)
            self.assertEqual(summary['arms']['uniform']['valid'],499)
            self.assertEqual(summary['arms']['probe']['accuracy'],248/500)
            self.assertEqual(summary['arms']['probe']['valid_accuracy'],248/498)
            self.assertEqual(summary['actual_shared_cost']['capture']['attempts'],500)
            self.assertEqual(summary['arms']['pab']['attributed_cost']['capture']['attempts'],500)
            cap=run.fetch(root,row,'capture')
            with self.assertRaises(ValueError):
                run.store(root,row,'capture',parent,cap,2)

    def test_dag_and_cpu_policy(self):
        tasks={x.key:x for x in schedule.graph(protocol.ARMS[:3])}
        self.assertEqual(tasks['v1'].parents,())
        self.assertEqual(tasks['pab1'].parents,('et1',))
        self.assertEqual(tasks['probe1'].parents,('ep1',))
        self.assertNotIn('controls1',tasks)
        args=schedule.command({'fingerprint':'a'*64},'Approval.json',tasks['fit'],['123'])
        self.assertIn('--dependency=afterok:123',args)
        self.assertIn('--gres=none',args)
        with patch.dict(os.environ,dict(SLURM_NTASKS='1',SLURM_CPUS_PER_TASK='8')):
            with self.assertRaises(ValueError):
                run.cpu()
        with patch.dict(os.environ,dict(SLURM_NTASKS='1',SLURM_CPUS_PER_TASK='1',CUDA_VISIBLE_DEVICES='',
                       OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')):
            run.cpu()


if __name__=='__main__':
    unittest.main()
