"""Bounded y4 Qualification; no production journals are opened."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import numpy as np

from ..common import file_hash, read, seal, verify
from ..awq_tp8_smoke import save
from experiment_state import response_record
from . import evaluation, runtime
from .protocol import LAYERS, ROOT, budget, f3, git_file, request


def receipt(doc, job, role, *, tier=None):
    if not re.fullmatch(r'[0-9]+',str(job)):
        raise ValueError('Invalid qualification job ID')
    scope = ROOT/doc['fingerprint']/'jobs'/str(job)
    item = verify(read(scope/'qualification.json'))
    if not (item['manifest'] == doc['fingerprint'] and item['job'] == str(job)
            and item['role'] == role and item['passed'] is True and item.get('tier') == tier):
        raise ValueError('Qualification differs or failed')
    required={'benchmark.json'} if role == 'cpu-fit' else {'allocation.json','devices.json','memory.json'}
    if role == 'solver':
        required |= {'server.json','outlines-cache.json','runtime-preflight.json'}
    evidence=item['evidence']
    if not required <= evidence.keys() or any(
            Path(k).name != k or file_hash(scope/k) != v for k,v in evidence.items()):
        raise ValueError('Qualification evidence differs')
    return item


def publish(doc,scope,role,passed,**detail):
    evidence={x.name:file_hash(x) for x in scope.iterdir() if x.suffix in ('.json','.npz','.log')}
    save(scope/'qualification.json',seal(dict(manifest=doc['fingerprint'],job=scope.name,role=role,
                       passed=bool(passed),evidence=evidence,**detail)))


def planner(doc,scope):
    observations=[]
    with runtime.planner(doc,scope) as (model,tok,guard):
        # Five difficulty strata plus the two longest distinct raw prompts.
        candidates=[next(r for r in doc['train'] if r['level']==level) for level in range(1,6)]
        for row in sorted(doc['train'],key=lambda r:(-len(r['query']),r['original_id']))[:2]:
            if row not in candidates:
                candidates.append(row)
        for i,row in enumerate(candidates):
            capture=runtime.capture(doc,row,model,tok,guard,scope/f'fixture-{i:02}.npz')
            capture=seal(capture)
            teacher=runtime.teacher(doc,row,capture,model,tok,guard)
            if capture['status']=='success':
                with np.load(scope/capture['archive'],allow_pickle=False) as z:
                    design=f3(z['marker'],z['end'])
                    if design.shape != (len(capture['steps']),9,16384):
                        raise ValueError('Wrong F3 shape')
            item=dict(id=row['id'],capture=capture,teacher=teacher)
            save(scope/f'fixture-{i:02}.json',item)
            observations.append(item)
    runtime.healthy(scope)
    valid=[x for x in observations if x['teacher']['status']=='success']
    largest_prompt=max((a['usage']['prompt_tokens'] for r in valid for a in r['teacher']['attempts']),default=0)
    publish(doc,scope,'planner',len(valid)>=2 and largest_prompt>=1024,fixtures=len(observations),
            valid_pairs=len(valid),teacher_max_prompt_tokens=largest_prompt,
            capture_layers=list(LAYERS), ram=runtime.ram())
    return 0 if read(scope/'qualification.json')['passed'] else 3


def solver(doc,scope,port,tier,previous=None):
    from transformers import AutoTokenizer

    tiers=doc['solver']['concurrency_tiers']
    index=tiers.index(tier)
    if index:
        if not previous:
            raise ValueError('Previous concurrency tier receipt is required')
        receipt(doc,previous,'solver',tier=tiers[index-1])
    elif previous is not None:
        raise ValueError('Tier 1 has no previous tier')
    tok=AutoTokenizer.from_pretrained(doc['plan']['solver']['path'],local_files_only=True)
    historical={arm:{str(x['id']):x for x in json.loads(git_file(
        f'experiments/probe_budget/plans/math500/plan_v2_{arm}.json'))['stats']}
        for arm in ('pab','probe')}
    def length(q):
        return len(tok.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True))
    cases=[]
    for arm in ('vanilla','pab','probe'):
        panel=[]
        for row in doc['test']:
            item=historical[arm].get(row['id']) if arm in historical else None
            if item is not None and not 2<=len(item['steps'])<=5:
                continue
            steps=() if item is None else item['steps']
            try:
                words=() if item is None else budget(item['credits'],row['level'],difficulty=arm=='probe')
            except (TypeError,ValueError):
                continue
            q=request(doc,row,arm,steps,words)
            n=length(q)
            if n+q['max_tokens']<=doc['solver']['context']:
                panel.append((n,row,q))
        for n,row,q in sorted(panel,key=lambda x:(-x[0],x[1]['id']))[:4]:
            cases.append((arm,row,q,n,False))
    # Fill the prefills close to the remaining context using neutral reference text.
    arm,row,_,_,_=cases[0]
    lo,hi=0,4096
    while lo+1<hi:
        mid=(lo+hi)//2
        q=request(doc,{**row,'reference':'Reference padding.'+' neutral'*mid},arm)
        if length(q)+q['max_tokens']<=doc['solver']['context']:
            lo=mid
        else:
            hi=mid
    long=request(doc,{**row,'reference':'Reference padding.'+' neutral'*lo},arm)
    n=length(long)
    if not 3900 <= n <= 4096:
        raise ValueError('Long context fixture could not be constructed')
    # Same fixed 12 ordinary + 8 long requests at every concurrency tier.
    cases.extend((arm,row,long,n,True) for _ in range(8))
    with runtime.solver(doc,scope,port,tier) as (client,_):
        started=time.monotonic()
        def invoke(pair):
            i,(arm,row,query,n,stress)=pair
            begin=time.monotonic()
            result=response_record(client.chat.completions.create(**query),time.monotonic()-begin)
            if result['usage']['prompt_tokens']!=n:
                raise ValueError('Server prompt token count differs from frozen tokenizer')
            item=dict(id=row['id'],arm=arm,stress=stress,request=query,response=result,
                      score=evaluation.score(result,row))
            save(scope/f'response-{i:02}.json',item)
            return item
        with ThreadPoolExecutor(max_workers=tier) as pool:
            results=list(pool.map(invoke,enumerate(cases)))
        elapsed=time.monotonic()-started
    runtime.healthy(scope,server=True)
    kv_log=[line for line in (scope/'server.log').read_text(errors='replace').splitlines()
            if re.search(r'GPU blocks|GPU KV cache|maximum concurrency',line,re.I)]
    scored=[r for r in results if not r['stress']]
    passed=(len(scored)==12 and {r['arm'] for r in scored}=={'vanilla','pab','probe'}
            and any(r['score']['answer_evaluation']['status']=='correct' for r in scored))
    publish(doc,scope,'solver',passed,tier=tier,previous=previous,requests=len(results),
            wall_seconds=elapsed,requests_per_second=len(results)/elapsed,
            generation_tokens_per_second=sum(r['response']['usage']['completion_tokens'] for r in results)/elapsed,
            longest_prompt_tokens=max(r['response']['usage']['prompt_tokens'] for r in results),
            longest_completion_tokens=max(r['response']['usage']['completion_tokens'] for r in results),
            scored_correct=sum(r['score']['answer_evaluation']['status']=='correct' for r in scored),
            kv_cache_log=kv_log,near_cap_required=False,ram=runtime.ram())
    return 0 if passed else 3
