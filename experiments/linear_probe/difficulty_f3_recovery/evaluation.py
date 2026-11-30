"""Arm-specific requests, held-out predictions, and fixed-denominator accounting."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np

from ..common import digest, file_hash, read, seal
from experiment_state import attempt_cost, atomic_save, run_stage, stage
from .protocol import budget, request
from ..difficulty_f3_main.runtime import TERMINAL, healthy
from .scoring import GraderError, score, verify_identity
from .telemetry import solver


def predict(row, cap, meta, weights, arrays):
    if cap['status'] != 'success':
        return dict(status='blocked',reason='capture:'+cap['reason'],parent=cap['fingerprint'])
    started = time.monotonic()
    marker,end = arrays
    i = cap['layers'].index(meta['layer'])
    x = np.concatenate((marker[:,i],np.broadcast_to(end[i],marker[:,i].shape)),axis=1).astype(np.float32)
    raw = ((x-weights['mu'])/weights['sd']) @ weights['w']+weights['bias']
    if not np.isfinite(raw).all():
        return dict(status='final_failure',reason='nonfinite_probe_prediction',parent=cap['fingerprint'],
                    seconds=time.monotonic()-started)
    return dict(status='success',parent=cap['fingerprint'],raw=raw.tolist(),
                difficulty=np.maximum(raw,.1).tolist(),seconds=time.monotonic()-started,
                weights_sha256=meta['weights_sha256'])


def plan(doc,row,arm,sources,meta):
    if arm == 'vanilla':
        return dict(status='ready',request=request(doc,row,arm),words=[],parents={})
    names = ['capture', *({'pab':['teacher'],'probe':['predict']}.get(arm,[]))]
    for name in names:
        record = sources.get(name)
        if record is None or record['status'] not in TERMINAL:
            return dict(status='incomplete',reason=name+':unprocessed')
        if record['status'] != 'success':
            return dict(status='blocked',reason=name+':'+record['reason'],
                        parents={k:sources[k]['fingerprint'] for k in names if sources.get(k)})
    cap = sources['capture']
    if any(sources[name]['parent'] != cap['fingerprint'] for name in names[1:]):
        raise ValueError('Planned Solver input refers to a different decomposition')
    if arm == 'probe' and sources['predict']['weights_sha256'] != meta['weights_sha256']:
        raise ValueError('Predict result uses a different F3 model')
    n = len(cap['steps'])
    if arm == 'pab':
        values = sources['teacher']['credits']
    elif arm == 'probe':
        values = sources['predict']['difficulty']
    elif arm == 'uniform':
        values = np.ones(n)
    elif arm == 'position':
        values = [meta['position'].get(f'{n}:{i}',meta['relative'].get(
            str(round(i/max(1,n-1),1)),meta['global_mean'])) for i in range(n)]
    else:
        raise ValueError(arm)
    if len(values) != n:
        raise ValueError('Allocation weights do not align to steps')
    words = budget(values,row['level'],difficulty=arm in ('probe','position'))
    return dict(status='ready',request=request(doc,row,arm,cap['steps'],words),words=words,
                parents={k:sources[k]['fingerprint'] for k in names})


def execute(doc, output, port, concurrency, tasks, store):
    """Checkpoint HTTP responses in workers and score the durable payloads centrally."""
    from transformers import AutoTokenizer

    tasks = list(tasks)
    keys = [(row['id'], arm) for row, arm, _, _ in tasks]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate Solver journal key')
    waiting = []
    received = []
    tok = None
    for row, arm, planned, prior in tasks:
        if prior and prior['status'] in TERMINAL:
            continue
        if planned['status'] != 'ready':
            store(row, arm, planned)
            continue
        q = planned['request']
        if prior and digest(prior['request']) != digest(q):
            raise ValueError('Solver request changed')
        target = prior['api_stage'] if prior else stage()
        entry = (row, arm, planned, target)
        if target.get('result') is not None:
            received.append(entry)
            continue
        if tok is None:
            tok = AutoTokenizer.from_pretrained(doc['plan']['solver']['path'],local_files_only=True)
        prompt = len(tok.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True))
        if prompt+q['max_tokens'] > doc['solver']['context']:
            store(row,arm,dict(**{k:v for k,v in planned.items() if k!='status'},
                               status='final_failure',reason='solver_context_contract',attempts=[]))
            continue
        waiting.append(entry)

    def publish(entry, status, **fields):
        row, arm, planned, target = entry
        store(row, arm, dict(**{k:v for k,v in planned.items() if k!='status'},
                              status=status, api_stage=target, attempts=target['attempts'], **fields))

    def grade(entry):
        row, _, _, target = entry
        response = target['result']
        details = dict(http_success=True, finish_reason=response['finish_reason'])
        try:
            result = score(response, row)
        except GraderError as exc:
            publish(entry, 'incomplete', reason='solver_grader_error',
                    grader_error=str(exc), **details)
        except ValueError as exc:
            publish(entry, 'final_failure', reason='invalid_solver_response',
                    validation_error=str(exc), **details)
        else:
            publish(entry, 'success', correct=result['answer_evaluation']['status']=='correct',
                    score=result, **details)

    if received or waiting:
        verify_identity(doc)
    for entry in received:
        grade(entry)
    if not waiting:
        return False
    with solver(doc,output,port,concurrency) as (client,pid):
        def do(entry):
            _, _, planned, target = entry
            def checkpoint():
                response = target.get('result')
                fields = (dict(http_success=True, finish_reason=response['finish_reason'])
                          if response is not None else {})
                publish(entry, 'incomplete',
                        reason='solver_score_pending' if fields else 'solver_resume_required', **fields)
            run_stage(target, planned['request'], client, checkpoint, lambda _: None,
                      retries=0, server_pid=pid)
            return entry
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for entry in pool.map(do, waiting):
                if entry[3].get('result') is not None:
                    grade(entry)
    healthy(output,server=True)
    return True


def _cost(records):
    parts = {}
    for name, values in records.items():
        attempts = [a for v in values for a in [*v.get('attempts',[]),*v.get('infrastructure_attempts',[])]]
        rejected=[]
        for v in values:
            seq=v.get('attempts',[])
            rejected.extend(v.get('infrastructure_attempts',[]))
            rejected.extend(a for i,a in enumerate(seq)
                            if v['status']!='success' or i!=len(seq)-1 or 'reason' in a)
        entry = attempt_cost([dict(attempts=attempts)])
        entry['failed_attempt_cost'] = attempt_cost([dict(attempts=rejected)])
        entry['probe_seconds'] = sum(v.get('seconds',0) for v in values) if name == 'predict' else 0
        parts[name] = entry
    return parts


def _per(cost, count):
    return {role:{**{name:value['known_sum']/count if count else None
                    for name,value in stats.items() if isinstance(value,dict) and 'known_sum' in value},
                  'attempts':stats['attempts']/count if count else None,
                  'probe_seconds':stats['probe_seconds']/count if count else None}
            for role,stats in cost.items()}


def analyze(doc, root, arms, fetch, *, strict=True):
    started=time.monotonic()
    rows = doc['test']
    if len(rows)!=500 or len({r['id'] for r in rows})!=500:
        raise ValueError('Require exactly 500 distinct benchmark problems')
    records=[]
    stage_counts={k:Counter() for k in ('capture','teacher','predict')}
    actual={k:[] for k in (*stage_counts,'solver')}
    attributed={arm:{k:[] for k in actual} for arm in arms}
    valid_attributed={arm:{k:[] for k in actual} for arm in arms}
    for row in rows:
        sources={k:fetch(root,row,k) for k in stage_counts}
        for k,value in sources.items():
            stage_counts[k][value['status'] if value else 'unexecuted']+=1
            if value:
                actual[k].append(value)
        for arm in arms:
            value=fetch(root,row,arm)
            status=value['status'] if value else 'unexecuted'
            if strict and status not in TERMINAL:
                raise ValueError(f'Incomplete arm: {row["id"]}/{arm}: {status}')
            deps=[] if arm=='vanilla' else ['capture',*({'pab':['teacher'],'probe':['predict']}.get(arm,[]))]
            begins=[sources[k]['started_at'] for k in deps if sources[k] and sources[k].get('started_at') is not None]
            if value and value.get('started_at') is not None:
                begins.append(value['started_at'])
            ended=value.get('ended_at') if value else None
            official=value.get('score',{}).get('answer_evaluation',{}).get('status') if value else None
            reason=value.get('reason') if value else None
            outcome=(f'valid_{official or "unclassified"}' if status=='success' else
                     'grader_error' if reason=='solver_grader_error' else status)
            item=dict(id=row['id'],arm=arm,status=status,correct=bool(value and value.get('correct')),
                      outcome=outcome,
                      reason=value.get('reason') if value else None,
                      score=value.get('score') if value else None,started_at=value.get('started_at') if value else None,
                      ended_at=ended, span_seconds_including_gaps=ended-min(begins) if begins and ended else None)
            if value:
                actual['solver'].append(value)
                attributed[arm]['solver'].append(value)
                if status=='success':
                    valid_attributed[arm]['solver'].append(value)
            for k in deps:
                if sources[k]:
                    attributed[arm][k].append(sources[k])
                    if status=='success':
                        valid_attributed[arm][k].append(sources[k])
            records.append(item)
    summary={}
    for arm in arms:
        group=[r for r in records if r['arm']==arm]
        counts=Counter(r['status'] for r in group)
        correct=sum(r['correct'] for r in group if r['status']=='success')
        valid=counts.get('success',0)
        spans=[r['span_seconds_including_gaps'] for r in group
               if r['status']=='success' and r['span_seconds_including_gaps'] is not None]
        details=_cost(attributed[arm])
        complete = all(status in TERMINAL for status in counts)
        summary[arm]=dict(correct=correct,accuracy=correct/500 if complete else None,
                          complete=complete, valid=valid,denominator=500,
                          valid_accuracy=correct/valid if valid else None,coverage=valid/500,
                          status=dict(counts),solver_failure_rate=counts['final_failure']/500,
                          outcomes=dict(Counter(r['outcome'] for r in group)),
                          valid_response_mean_span_seconds=sum(spans)/len(spans) if spans else None,
                          attributed_cost=details,per_problem=_per(details,500),
                          per_valid_response=_per(_cost(valid_attributed[arm]),valid))
    sessions = [read(p) for p in (root/'sessions').glob('*.json')]
    for record in sessions:
        if record['manifest'] != doc['fingerprint']:
            raise ValueError('Foreign experiment timing receipt')
    test_sessions=[s for s in sessions if s['phase'].startswith('test-')]
    period=(max(s['ended_at'] for s in test_sessions)-min(s['started_at'] for s in test_sessions)
            if test_sessions else None)
    train_cost={k:[] for k in ('capture','teacher')}
    for row in doc.get('train',[]):
        for role in train_cost:
            if rec:=fetch(root,row,role):
                train_cost[role].append(rec)
    return seal(dict(manifest=doc['fingerprint'],test_count=500,
        arms=summary,records=records,stage_counts={k:dict(v) for k,v in stage_counts.items()},
        stage_failure_rate={k:v['final_failure']/500 for k,v in stage_counts.items()},
        failure_rate_given_attempt={k:(v['final_failure']/(v['final_failure']+v['success'])
                                     if v['final_failure']+v['success'] else None) for k,v in stage_counts.items()},
        actual_shared_cost=_cost(actual),actual_per_problem=_per(_cost(actual),500),
        training_data_cost=_cost(train_cost),analysis_seconds=time.monotonic()-started,
        execution_wall_seconds=sum(s['seconds'] for s in test_sessions),
        evaluation_span_seconds_including_gaps=period,
        gpu_hours=sum(s['seconds']*s['gpus']/3600 for s in test_sessions),
        training_gpu_hours=sum(s['seconds']*s['gpus']/3600 for s in sessions if s['phase'].startswith('train-')),
        probe_fit_seconds=next((s['seconds'] for s in sessions if s['phase']=='fit' and s['completed']),None),
        sessions=sessions))
