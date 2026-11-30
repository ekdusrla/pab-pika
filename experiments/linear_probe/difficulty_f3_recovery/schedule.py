"""Dependency graph and a persistent, policy-limited Slurm submission ledger."""
import argparse
import os
from pathlib import Path
import shlex
import time

from ..common import read, seal, verify
from ..rtx3090_independent import submit
from experiment_state import atomic_save, lock
from . import protocol, qualification, run


def graph(arms):
    tasks=[]
    def add(key,phase,chunk=None,parents=()):
        tasks.append(submit.Task(key,(phase,*(() if chunk is None else (str(chunk),))),parents,
                                 phase in run.GPU_PHASES))
    for i in range(1,41):
        add(f'c{i}','train-capture',i)
        add(f't{i}','train-teacher',i,(f'c{i}',))
    add('fit','fit',parents=tuple(f't{i}' for i in range(1,41)))
    analysis=[]
    for i in range(1,11):
        # Vanilla does not depend on the model fit or any planning stage.
        add(f'v{i}','test-vanilla',i)
        add(f'ec{i}','test-capture',i)
        add(f'et{i}','test-teacher',i,(f'ec{i}',))
        add(f'ep{i}','test-predict',i,(f'ec{i}','fit'))
        add(f'pab{i}','test-pab',i,(f'et{i}',))
        add(f'probe{i}','test-probe',i,(f'ep{i}',))
        analysis.extend((f'v{i}',f'pab{i}',f'probe{i}'))
        if 'uniform' in arms:
            add(f'controls{i}','test-controls',i,(f'ec{i}','fit'))
            analysis.append(f'controls{i}')
    add('analyze','analyze',parents=tuple(analysis))
    return tasks


def command(doc,approval,task,parents):
    action,*args=task.args
    result=['sbatch','--parsable','--kill-on-invalid-dep=yes',
            f'--job-name=pab-f3-{doc["fingerprint"][:10]}-{task.key}']
    if parents:
        result.append('--dependency=afterok:'+':'.join(parents))
    if not task.gpu:
        result.append('--gres=none')
    script=protocol.HERE/('gpu.sbatch' if task.gpu else 'cpu.sbatch')
    return result+[str(script),action,doc['fingerprint'],*args,'--approval',str(approval)]


def dispatch(doc,approval_path,approval,resume):
    run.cpu()
    if not os.environ.get('SLURM_JOB_ID','').isdecimal():
        raise ValueError('Use the approved CPU orchestration batch script')
    tasks=graph(approval['arms'])
    folder=protocol.ROOT/doc['fingerprint']
    path=folder/'submission.json'
    limit=submit.output(['sacctmgr','-nP','show','qos','where',f'name={submit.QOS}',
                         'format=MaxSubmitJobsPerUser'])
    if limit and (not limit.isdecimal() or int(limit)<2):
        raise ValueError(f'Unsupported QoS submission limit {limit!r}')
    resumed=set()
    with lock(folder/'submission'):
        ledger=read(path) if path.exists() else dict(approval=approval['fingerprint'],tasks={})
        if ledger['approval']!=approval['fingerprint'] or any('job' not in r for r in ledger['tasks'].values()):
            raise ValueError('Approval or submission receipt unresolved; reconcile job names before resuming')
        entries=ledger['tasks']
        while True:
            active=submit.queue()
            known=submit.status([x['job'] for x in entries.values()])
            states={key:submit.classify(item['job'],known,active) for key,item in entries.items()}
            if all(states.get(t.key)=='success' for t in tasks):
                return 0
            slots=int(limit)-len(active) if limit else len(tasks)
            submitted=False
            for task in tasks:
                if slots<=0:
                    break
                state=states.get(task.key)
                if ((state is not None and (state!='failed' or not resume or task.key in resumed))
                        or any(states.get(k) not in ('active','success') for k in task.parents)):
                    continue
                deps=submit.live_dependencies(task.parents,entries)
                argv=command(doc,approval_path,task,deps)
                entries[task.key]=dict(previous=entries.get(task.key),argv=argv)
                atomic_save(path,ledger)
                receipt=submit.output(argv).partition(';')[0]
                if not receipt.isdecimal():
                    raise ValueError('Unresolved Slurm receipt')
                entries[task.key]['job']=receipt
                atomic_save(path,ledger)
                states[task.key]='active'
                if state=='failed':
                    resumed.add(task.key)
                slots-=1
                submitted=True
                print(task.key,receipt,flush=True)
            if not submitted and not any(s in ('active','unknown') for s in states.values()):
                if slots<=0:
                    time.sleep(30)
                    continue
                print('Blocked:',[t.key for t in tasks if states.get(t.key)!='success'],flush=True)
                return 3
            time.sleep(30)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','approve','dispatch'))
    p.add_argument('manifest')
    p.add_argument('--approval',type=Path)
    p.add_argument('--arms',choices=('core','controls'),default='controls')
    p.add_argument('--planner-job')
    p.add_argument('--solver-jobs',nargs='+')
    p.add_argument('--cpu-job')
    p.add_argument('--approved-by')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    doc=protocol.load(args.manifest)
    arms=list(protocol.ARMS if args.arms=='controls' else protocol.ARMS[:3])
    if args.action=='plan':
        for task in graph(arms):
            print(shlex.join(command(doc,args.approval or Path('APPROVAL.json'),task,
                                     [f'JOB_{k}' for k in task.parents])))
        return 0
    if args.approval is None:
        p.error('--approval required')
    path=args.approval.resolve()
    if args.action=='approve':
        if not all((args.planner_job,args.solver_jobs,args.cpu_job,args.approved_by)):
            p.error('Planner/Solver/CPU receipts and explicit approver required')
        tiers=doc['solver']['concurrency_tiers']
        if len(args.solver_jobs)>len(tiers):
            p.error('Too many solver tiers')
        item=seal(dict(manifest=doc['fingerprint'],purpose='approved-production',arms=arms,
                       planner_job=args.planner_job,solver_jobs=args.solver_jobs,cpu_job=args.cpu_job,
                       approved_by=args.approved_by,concurrency=tiers[len(args.solver_jobs)-1]))
        for i,job in enumerate(args.solver_jobs):
            q=qualification.receipt(doc,job,'solver',tier=tiers[i])
            if q['previous']!=(args.solver_jobs[i-1] if i else None):
                raise ValueError('Incomplete Solver qualification chain')
        qualification.receipt(doc,args.planner_job,'planner')
        qualification.receipt(doc,args.cpu_job,'cpu-fit')
        from ..awq_tp8_smoke import save
        save(path,item)
        return 0
    return dispatch(doc,path,run.gate(doc,path),args.resume)


if __name__=='__main__':
    raise SystemExit(main())
