"""Seal the independent experiment, qualify stages, and run approved work."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import time

import numpy as np

from ..awq_tp8_smoke import save
from ..common import digest, file_hash, read, seal, verify
from experiment_state import StopRequested, atomic_save, lock, termination_handler
from ..difficulty_f3_main import fit, runtime
from . import evaluation, protocol, qualification

GPU_PHASES=('train-capture','train-teacher','test-capture','test-teacher',
            'test-vanilla','test-pab','test-probe','test-controls')
SOLVER_ARMS={'test-vanilla':('vanilla',),'test-pab':('pab',),
             'test-probe':('probe',),'test-controls':('uniform','position')}
CPU_PHASES=('fit','test-predict','analyze')


def scope_for(root,row):
    return root/('training' if 'original_id' in row else 'test')/digest(row['id'])


def fetch(root,row,name):
    path=scope_for(root,row)/f'{name}.json'
    if not path.exists():
        return None
    record=verify(read(path))
    if path.resolve()!=path or record['id']!=row['id'] or record['phase']!=name or record['manifest']!=root.name:
        raise ValueError('Foreign journal')
    return record


def store(root,row,name,result,prior,started):
    folder=scope_for(root,row)
    if folder.resolve()!=folder:
        raise ValueError('Journal path redirects')
    if prior is not None and prior['status'] in runtime.TERMINAL:
        raise ValueError('Cannot change a terminal journal')
    path=folder/f'{name}.json'
    record=seal(dict(**result,id=row['id'],phase=name,manifest=root.name,
                     started_at=prior.get('started_at',started) if prior else started,
                     ended_at=time.time(),job=os.environ.get('SLURM_JOB_ID')))
    atomic_save(path,record)
    return record


def archive(root,row,cap):
    file=scope_for(root,row)/cap['archive']
    if file.parent!=scope_for(root,row) or file.resolve()!=file or file_hash(file)!=cap['archive_sha256']:
        raise ValueError('Foreign or modified Capture archive')
    ids=cap['generated_ids']
    positions=cap['marker_positions']
    if (cap['layers']!=list(protocol.LAYERS) or cap['finish_reason']!='stop'
            or cap['eos_position']!=len(ids)-1 or cap['final_position']!=len(ids)-2
            or positions!=sorted(set(positions)) or any(not 0<=p<=cap['final_position'] for p in positions)
            or len(positions)!=len(cap['steps'])):
        raise ValueError('Changed feature layer or token alignment')
    with np.load(file,allow_pickle=False) as data:
        if set(data.files)!={'marker','end'}:
            raise ValueError('Wrong marker archive arrays')
        marker,end=data['marker'],data['end']
    protocol.f3(marker,end)
    if len(marker)!=len(cap['steps']):
        raise ValueError('Archive/step count differs')
    return marker,end


def seal_manifest():
    doc=protocol.build()
    protocol.verify_models(doc)
    root=protocol.ROOT/doc['fingerprint']
    path=root/'manifest.json'
    if root.resolve()!=root:
        raise ValueError('Run path redirects')
    with lock(root/'manifest'):
        if not path.exists():
            save(path,doc)
        if verify(read(path))!=doc:
            raise ValueError('Manifest differs')
        inherited = root/'inherited-qualification.json'
        evidence = qualification.inherited(doc)
        if not inherited.exists():
            atomic_save(inherited, evidence)
        if read(inherited) != evidence:
            raise ValueError('Inherited Qualification differs')
    print(doc['fingerprint'])


def cpu():
    if (os.environ.get('SLURM_NTASKS')!='1' or os.environ.get('SLURM_CPUS_PER_TASK')!='1'
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=''
            or any(os.environ.get(k)!='1' for k in
                   ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))):
        raise ValueError('Require one CPU, one task, no GPU and one numeric-library thread')


def gate(doc, approval):
    item=verify(read(approval))
    if (item['manifest']!=doc['fingerprint'] or item.get('purpose')!='approved-production'
            or item['arms'] not in (list(protocol.ARMS[:3]),list(protocol.ARMS))
            or not str(item.get('approved_by','')).strip()):
        raise ValueError('Manifest-specific production and evaluation arm approval required')
    qualification.receipt(doc,item['planner_job'],'planner')
    qualification.receipt(doc,item['cpu_job'],'cpu-fit')
    for tier,job in zip(doc['solver']['concurrency_tiers'],item['solver_jobs'],strict=False):
        q=qualification.receipt(doc,job,'solver',tier=tier)
        i=doc['solver']['concurrency_tiers'].index(tier)
        if q['previous'] != (item['solver_jobs'][i-1] if i else None):
            raise ValueError('Solver Qualification tier chain differs')
    tiers=doc['solver']['concurrency_tiers']
    if item['concurrency'] not in tiers or len(item['solver_jobs'])!=tiers.index(item['concurrency'])+1:
        raise ValueError('Requested concurrency has not qualified')
    return item


def chunk_rows(doc,key,index):
    rows=doc[key]
    if not 1 <= index <= (len(rows)+49)//50:
        raise ValueError('Chunk index outside frozen cohort')
    return rows[50*(index-1):50*index]


def planner_phase(doc,root,out,action,rows):
    name=action.split('-')[1]
    pending=[]
    for row in rows:
        prior=fetch(root,row,name)
        if prior and prior['status'] in runtime.TERMINAL:
            continue
        cap=fetch(root,row,'capture') if name=='teacher' else None
        if name=='teacher' and (cap is None or cap['status'] not in runtime.TERMINAL):
            continue
        if cap and cap['status']!='success':
            store(root,row,name,dict(status='blocked',reason='capture:'+cap['reason'],
                       parent=cap['fingerprint'],attempts=[]),prior,time.time())
        else:
            pending.append((row,cap,prior))
    if pending:
        with runtime.planner(doc,out) as (model,tok,guard):
            for row,cap,prior in pending:
                started=time.time()
                history=prior.get('infrastructure_attempts',[]) if prior else []
                progress={}
                def checkpoint(item):
                    store(root,row,name,dict(**item,infrastructure_attempts=history),prior,started)
                try:
                    if name=='capture':
                        path=scope_for(root,row)
                        path.mkdir(parents=True,exist_ok=True)
                        result=runtime.capture(doc,row,model,tok,guard,
                            path/f'capture-{out.name}-{time.time_ns()}.npz',progress=progress)
                    else:
                        archive(root,row,cap)
                        if prior and prior.get('parent')!=cap['fingerprint']:
                            raise ValueError('Teacher parent changed during resume')
                        result=runtime.teacher(doc,row,cap,model,tok,guard,test=action.startswith('test-'),
                                               previous=prior,store=checkpoint)
                except (RuntimeError, KeyboardInterrupt, StopRequested) as exc:
                    current=fetch(root,row,name)
                    partial=progress.get('generated_ids')
                    usage={} if partial is None else dict(prompt_tokens=progress['prompt_tokens'],
                        completion_tokens=len(partial),latency_seconds=time.monotonic()-progress['started'])
                    error=dict(reason=type(exc).__name__,usage=usage,partial_generated_ids=partial)
                    store(root,row,name,dict(status='incomplete',reason='infrastructure_interruption',
                        parent=cap['fingerprint'] if cap else None,
                        attempts=current.get('attempts',[]) if current else [],
                        infrastructure_attempts=[*history,error]),current,started)
                    raise
                checkpoint(result)
        runtime.healthy(out)
    return all((value:=fetch(root,r,name)) and value['status'] in runtime.TERMINAL for r in rows)


def predict_phase(doc,root,rows):
    meta,weights=fit.load_probe(root,doc)
    for row in rows:
        prior=fetch(root,row,'predict')
        if prior and prior['status'] in runtime.TERMINAL:
            continue
        cap=fetch(root,row,'capture')
        if cap is None or cap['status'] not in runtime.TERMINAL:
            continue
        started=time.time()
        arrays=archive(root,row,cap) if cap['status']=='success' else None
        store(root,row,'predict',evaluation.predict(row,cap,meta,weights,arrays),prior,started)
    return all((value:=fetch(root,r,'predict')) and value['status'] in runtime.TERMINAL for r in rows)


def solver_phase(doc,root,out,action,rows,approval,port):
    arms=[arm for arm in SOLVER_ARMS[action] if arm in approval['arms']]
    if not arms:
        raise ValueError('Arm was not approved')
    meta=fit.load_probe(root,doc)[0] if action in ('test-probe','test-controls') else {}
    tasks=[]
    for row in rows:
        sources={k:fetch(root,row,k) for k in ('capture','teacher','predict')} if action!='test-vanilla' else {}
        for arm in arms:
            prior=fetch(root,row,arm)
            tasks.append((row,arm,evaluation.plan(doc,row,arm,sources,meta),prior))
    started=time.time()
    def publish(row,arm,result):
        store(root,row,arm,result,fetch(root,row,arm),started)
    evaluation.execute(doc,out,port,approval['concurrency'],tasks,publish)
    return all((value:=fetch(root,r,a)) and value['status'] in runtime.TERMINAL for r in rows for a in arms)


@contextmanager
def session(root,job,action,chunk,gpus,approval):
    started=time.time()
    result=dict(completed=False)
    try:
        yield result
    finally:
        out=root/'sessions'
        out.mkdir(exist_ok=True)
        end=time.time()
        atomic_save(out/f'{job}-{started:.6f}.json',dict(**result,manifest=root.name,job=job,
            phase=action,chunk=chunk,gpus=gpus,started_at=started,ended_at=end,seconds=end-started,
            approval=approval['fingerprint']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('seal','audit','qualify-planner','qualify-solver','qualify-cpu','qualify-solver-replay',
                                    *GPU_PHASES,*CPU_PHASES))
    p.add_argument('manifest',nargs='?')
    p.add_argument('chunk',nargs='?',type=int)
    p.add_argument('--approval',type=Path)
    p.add_argument('--concurrency',type=int,choices=(1,2,4,8))
    p.add_argument('--previous')
    p.add_argument('--resume-solver-job')
    p.add_argument('--port',type=int,default=8000)
    args=p.parse_args()
    action=args.action
    if action=='seal':
        seal_manifest()
        return 0
    doc=protocol.load(args.manifest)
    root=protocol.ROOT/doc['fingerprint']
    if action=='audit':
        if protocol.build()!=doc:
            raise ValueError('Rebuilt manifest differs')
        protocol.verify_models(doc)
        for role in ('planner', 'cpu-fit'):
            qualification.receipt(doc, protocol.JOBS[role], role)
        print(doc['fingerprint'],'2000 candidates / 500 test; historical CV handoff pending')
        return 0
    is_gpu=action in (*GPU_PHASES,'qualify-planner','qualify-solver')
    if is_gpu:
        job=runtime.allocation()
    else:
        cpu()
        job=os.environ.get('SLURM_JOB_ID','')
        if not job.isdecimal():
            raise ValueError('Require a CPU Slurm job')
    with termination_handler():
        if action.startswith('qualify-'):
            out=root/'jobs'/job
            out.mkdir(parents=True,exist_ok=False)
            if is_gpu:
                os.environ['TRITON_CACHE_DIR']=str(out/'triton')
                runtime.initialize(doc,out)
                return (qualification.planner(doc,out) if action=='qualify-planner' else
                        qualification.solver(doc,out,args.port,args.concurrency,args.previous))
            if action == 'qualify-solver-replay':
                if args.resume_solver_job:
                    return qualification.replay_grading_failure(doc, out, args.resume_solver_job,
                                                                args.concurrency)
                if args.concurrency not in (None, 1):
                    p.error('Use --resume-solver-job for tiers above 1')
                return qualification.replay(doc, out)
            save(out/'benchmark.json',fit.benchmark())
            qualification.publish(doc,out,'cpu-fit',True)
            return 0
        approval=gate(doc,args.approval)
        with lock(root/'approval'):
            marker=root/'approval.json'
            if marker.exists():
                if verify(read(marker))!=approval:
                    raise ValueError('Production approval differs from the existing run')
            else:
                save(marker,approval)
        if action not in ('fit','analyze') and args.chunk is None:
            p.error('Chunk index is required')
        with lock(root/f'{action}-{args.chunk}'), session(root,job,action,args.chunk,4 if is_gpu else 0,approval) as timing:
            blocked=root/f'{action}-{args.chunk}-resource-block.json'
            if blocked.exists():
                raise ValueError(f'Unresolved GPU health receipt: {blocked}')
            if is_gpu:
                out=root/'jobs'/job
                out.mkdir(parents=True,exist_ok=False)
                os.environ['TRITON_CACHE_DIR']=str(out/'triton')
                runtime.initialize(doc,out)
                save(out/'intent.json',dict(manifest=doc['fingerprint'],approval=approval['fingerprint'],
                                           action=action,chunk=args.chunk))
            if action=='fit':
                target=root/'fit'/'model.json'
                if target.exists():
                    fit.load_probe(root,doc)
                else:
                    save(target,fit.fit(root,doc,fetch,archive))
                complete=True
            elif action=='analyze':
                save(root/f'analysis-{time.time_ns()}.json',evaluation.analyze(doc,root,approval['arms'],fetch))
                complete=True
            else:
                rows=chunk_rows(doc,'train' if action.startswith('train-') else 'test',args.chunk)
                try:
                    if action in SOLVER_ARMS:
                        complete=solver_phase(doc,root,out,action,rows,approval,args.port)
                    elif action=='test-predict':
                        complete=predict_phase(doc,root,rows)
                    else:
                        complete=planner_phase(doc,root,out,action,rows)
                except runtime.ResourceCheckError:
                    save(blocked,seal(dict(manifest=root.name,job=job,action=action,chunk=args.chunk)))
                    raise
            timing['completed']=bool(complete)
        return 0 if complete else 3


if __name__=='__main__':
    raise SystemExit(main())
