"""Submit the 3090 experiment from a persistent CPU Slurm job."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from ..common import read, verify
from .production import ROOT, experiment, require_pass
from experiment_state import atomic_save, lock

HERE = Path(__file__).resolve().parent
QOS = 'qos_dada0228_2026_2'


@dataclass(frozen=True)
class Task:
    key: str
    args: tuple
    parents: tuple = ()
    gpu: bool = True
    script: str | None = None
    walltime: str | None = None


def graph():
    tasks = []
    for i in range(1, 7):
        c, t = f'tr-c{i}', f'tr-t{i}'
        tasks += [Task(c, ('capture', 'training', str(i))),
                  Task(t, ('teacher', 'training', str(i)), (c,))]
    tasks.append(Task('fit', ('fit',), tuple(f'tr-t{i}' for i in range(1, 7)), False))
    for i in range(1, 11):
        c, t, p, s = (f'te-{phase}{i}' for phase in 'ctps')
        tasks += [Task(c, ('capture', 'test', str(i)), ('fit',)),
                  Task(t, ('teacher', 'test', str(i)), (c,)),
                  Task(p, ('predict', 'test', str(i)), (t,), False),
                  Task(s, ('solver', 'test', str(i)), (p,))]
    return tasks + [Task('analyze', ('analyze',), tuple(f'te-s{i}' for i in range(1,11)), False)]


def command(task, prefix, qualifications, dependencies, retry=False):
    args = ['sbatch', '--parsable', f'--job-name=pab3090-{prefix}-{task.key}']
    if not task.gpu:
        args.append('--gres=none')
    if task.walltime:
        args.append(f'--time={task.walltime}')
    if dependencies:
        args.append('--dependency=afterok:' + ':'.join(dependencies))
    args += [task.script or str(HERE/('gpu.sbatch' if task.gpu else 'cpu.sbatch')), *task.args,
             '--qualified', *qualifications]
    if retry and task.gpu and task.args[0] != 'plan' and not (task.script and task.args[0] in ('capture','teacher')):
        args.append('--retry-failed')
    return args


def output(args):
    return subprocess.check_output(args, text=True).strip()


def status(jobs):
    if not jobs:
        return {}
    lines = output(['sacct','-X','-n','-P','-j',','.join(jobs),
                    '-o','JobIDRaw,State,ExitCode']).splitlines()
    return {j:(state.split()[0].rstrip('+'), code)
            for j,state,code,*_ in (line.split('|') for line in lines) if j in jobs and state}


def queue():
    return set(output(['squeue','-r','-h','-u',str(os.getuid()),'--qos',QOS,'-o','%i']).splitlines())


def classify(job, records, active):
    if job in active:
        return 'active'
    state, code = records.get(job, ('UNKNOWN',''))
    if state == 'COMPLETED' and code == '0:0':
        return 'success'
    if state in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL',
                 'PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED','SPECIAL_EXIT'):
        return 'failed'
    return 'unknown'


def live_dependencies(parents, ledger):
    """Completed parents outside controller retention are already proven by sacct."""
    live = []
    for key in parents:
        job = ledger[key]['job']
        query = subprocess.run(['scontrol','show','job',job,'-o'],capture_output=True,text=True)
        if query.returncode == 0:
            live.append(job)
        elif not re.search(r'Invalid job id|Invalid job ID|Job ID .* not found', query.stderr, re.I):
            raise RuntimeError(f'Could not determine dependency retention for {job}: {query.stderr}')
    return live


def submit_ready(tasks, qualifications, prefix, ledger, persist, resume, slots, active, records, retried):
    states = {key:classify(entry['job'], records, active) for key,entry in ledger.items()}
    def uses_server(task):
        return task.args[0] == 'solver' or (not task.script and task.args[0] == 'teacher')
    api_active = any(states.get(t.key) in ('active','unknown') and uses_server(t)
                     for t in tasks)
    for task in tasks:
        if slots <= 0:
            break
        st = states.get(task.key)
        if st is not None and (st != 'failed' or not resume or task.key in retried):
            continue
        if not all(states.get(p) == 'success' for p in task.parents):
            continue
        if api_active and uses_server(task):
            continue
        retry = st == 'failed'
        previous = ledger.get(task.key)
        deps = live_dependencies(task.parents, ledger)
        argv = command(task,prefix,qualifications,deps,retry)
        # Write intent before sbatch. An uncertain response must never produce a duplicate job.
        ledger[task.key] = dict(previous=previous, argv=argv)
        persist()
        result = output(argv).split(';',1)[0]
        if not result.isdecimal():
            raise RuntimeError(f'Unexpected sbatch receipt for {task.key}: {result}')
        ledger[task.key]['job'] = result
        persist()
        print(task.key, result, flush=True)
        states[task.key] = 'active'
        api_active |= uses_server(task)
        if retry:
            retried.add(task.key)
        slots -= 1
    return states


def main(runtime=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qualified',nargs=3 if runtime is None else 2,required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--resume',action='store_true')
    if runtime is not None:
        p.add_argument('--manifest',required=True)
        p.add_argument('--fit-time', required=True)
        p.add_argument('--benchmark-only', action='store_true')
    args=p.parse_args()
    doc=experiment() if runtime is None else runtime.load_manifest(args.manifest)
    prefix=doc['fingerprint'][:8]
    tasks=graph() if runtime is None else runtime.graph(doc,args.fit_time,args.benchmark_only)
    run_root=ROOT if runtime is None else runtime.ROOT
    if runtime is None:
        require_pass(doc,args.qualified)
    elif not args.dry_run:
        runtime.verify_qualifications(doc,args.qualified)
    keys={task.key for task in tasks}
    if args.dry_run:
        for task in tasks:
            print(shlex.join(command(task,prefix,args.qualified,[f'JOB_{k}' for k in task.parents])))
        return 0
    if not os.environ.get('SLURM_JOB_ID','').isdecimal():
        p.error('Submit the CPU orchestrator with orchestration.sbatch')
    limit=output(['sacctmgr','-nP','show','qos','where',f'name={QOS}','format=MaxSubmitJobsPerUser'])
    if not limit.isdecimal() or int(limit)<2:
        raise RuntimeError(f'Cannot determine applicable submission limit: {limit!r}')
    folder=run_root/doc['fingerprint']
    path=folder/'submission.json'
    with lock(folder/'submission'):
        manifest_path = folder/'manifest.json'
        with lock(folder/'manifest'):
            if not manifest_path.exists():
                atomic_save(manifest_path, doc)
        if verify(read(manifest_path)) != doc:
            raise ValueError('Independent manifest mismatch')
        ledger=read(path) if path.exists() else dict(manifest=doc['fingerprint'],qualified=args.qualified,tasks={})
        if ledger['manifest']!=doc['fingerprint'] or ledger['qualified']!=args.qualified:
            raise ValueError('Submission ledger has different qualification or manifest')
        entries=ledger['tasks']
        if any('job' not in e for e in entries.values()):
            raise RuntimeError(f'Uncertain sbatch receipt in {path}. Reconcile by job name before submitting again.')
        retried=set()
        while True:
            active=queue()
            records=status([e['job'] for e in entries.values()])
            states=submit_ready(tasks,args.qualified,prefix,entries,lambda:atomic_save(path,ledger),
                                args.resume,int(limit)-len(active),active,records,retried)
            if all(states.get(key)=='success' for key in keys):
                return 0
            if not any(states.get(key) in ('active','unknown') for key in keys):
                ready = any(t.key not in states and all(states.get(k)=='success' for k in t.parents)
                            for t in tasks)
                if not ready:
                    print('Blocked tasks:',[t.key for t in tasks if states.get(t.key)!='success'],flush=True)
                    return 3
            time.sleep(30)


if __name__=='__main__':
    raise SystemExit(main())
