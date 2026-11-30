"""Isolated y3 qualification and paired comparisons with frozen A2000 fixtures."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import time

from ..a2000_independent.qualification import require_pass, capture_repeat_comparison, teacher_reproducible
from ..a2000_independent.run import ROOT as A2000, experiment
from ..a2000_validation.sources import awq, manifest, choose
from ..a2000_validation.teacher import monitor, server_session
from ..awq_tp8_smoke import save
from ..common import decomp_messages, digest, file_hash, read, seal, verify
from ..llama70b_awq_main_v1 import data, pipeline
from ..safety import guarded_generate
from experiment_state import response_record

ROOT = A2000.parent / 'rtx3090_independent'
REFERENCE = ('223117', '223127', '223119')
VRAM_MIB = 23040
ROLES = ('capture', 'teacher', 'solver')


def profile():
    old = manifest()
    data.verify_inputs(old)
    reference = experiment()
    require_pass(reference, REFERENCE)
    c = old['plan']['config']
    if c['capture']['gpus'] != 4 or any(c[k]['tp'] != 4 for k in ('teacher', 'solver')):
        raise ValueError('Frozen 3090 execution profile changed')
    return seal(dict(profile='rtx3090-y3-tp4-v1', node='moana-y3', plan=old['plan'],
                     splits=old['splits'], seed=old['seed'], reuse={},
                     parent=old['fingerprint'], a2000_reference=reference['fingerprint'],
                     reference_jobs=list(REFERENCE), gpu_memory_limit_mib=VRAM_MIB))


def capture_cases(doc):
    folder = A2000 / 'jobs' / REFERENCE[1]
    q = verify(read(folder/'qualification.json'))
    comparison = folder/'capture-repeat-comparison.json'
    if file_hash(comparison) != q['observations']['comparison_sha256']:
        raise ValueError('A2000 Capture comparison changed')
    pairs = read(comparison)['pairs']
    pool = {r['id']:r for group in doc['splits'].values() for r in group}
    cases = []
    for name, pair in pairs.items():
        f = folder/pair['archives'][0]
        if f.parent != folder or file_hash(f) != pair['archive_sha256'][0]:
            raise ValueError('A2000 Capture archive changed')
        baseline = read(f.with_suffix('.json'))
        if baseline['problem'] != name:
            raise ValueError('A2000 Capture problem mismatch')
        cases.append((pool[choose(pool,name)], baseline, f))
    return cases


def compare_capture(doc, output, repeats):
    import numpy as np

    plan = doc['plan']
    config = plan['config']
    cases = capture_cases(doc)
    results = []
    with monitor(output,gpu_count=4,limit_mib=VRAM_MIB):
        model,tok,guard,info = awq.capture_model(output,plan)
        save(output/'capture-load.json',info)
        for i,(row,baseline,archive) in enumerate(cases,1):
            msg = decomp_messages(row)
            ids = tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True)
            if baseline['capture']['prompt_ids_sha256'] != digest(ids):
                raise ValueError('A2000 Capture prompt differs')
            samples = []
            for r in range(repeats):
                ev = guarded_generate(model,tok,msg,guard,list(range(33)),seed=config['seed'],
                                      max_new_tokens=config['capture_max_tokens'],hidden_size=config['hidden_size'])
                cap = ev.pop('result')
                ev.update(problem=row['id'],capture=cap)
                if cap:
                    arr = np.asarray([[step[str(j)] for j in range(33)] for step in cap.pop('features')],
                                     dtype=np.float32)
                    f = output/f'pair-{i}-{r+1}.npz'
                    with f.open('xb') as stream:
                        np.savez_compressed(stream,**{str(j):arr[:,j] for j in range(33)})
                    ev.update(feature_archive=f.name,feature_archive_sha256=file_hash(f),
                              feature_sha256=digest(arr.tolist()))
                save(output/f'pair-{i}-{r+1}.json',ev)
                samples.append(ev)
                if ev['stop_required']:
                    raise RuntimeError('Capture safety stop')
            if all(s['features_valid'] for s in samples):
                # Read the A2000 archive in place. Its verified path stays in the reference root.
                with np.load(archive,allow_pickle=False) as ref, np.load(output/samples[0]['feature_archive'],allow_pickle=False) as new:
                    from ..awq_tp8_compare import metrics
                    left,right=baseline['capture'],samples[0]['capture']
                    align={k:left[k]==right[k] for k in ('text','prompt_ids_sha256','generated_ids',
                           'feature_positions','steps','feature_definition')}
                    cross = dict(alignment=align,layers=None)
                    if all(align.values()) and set(ref.files)==set(new.files) and all(ref[k].shape==new[k].shape for k in ref.files):
                        cross['layers']={k:metrics(ref[k].astype(np.float64),new[k].astype(np.float64))
                                         for k in ref.files}
                internal = capture_repeat_comparison(samples[0],samples[-1],output) if repeats==2 else None
            else:
                cross,internal=None,None
            results.append(dict(problem=row['id'], internal=internal, cross=cross,
                 a2000=dict(reference=str(archive), usage=baseline['capture']['usage'],
                            memory=baseline['memory'], wall_seconds=baseline['generation_and_feature_wall_seconds']),
                 valid=all(s['features_valid'] for s in samples)))
    return dict(cases=results, passed=all(x['valid'] and (repeats==1 or x['internal']['passed']) for x in results))


def api_cases(role):
    folder = A2000 / 'jobs' / (REFERENCE[0] if role == 'teacher' else REFERENCE[2])
    if role == 'teacher':
        rows = [read(f) for f in sorted(folder.glob('teacher-*.json'))]
        refs = [row for row in rows if row['repeat'] == 1]
        if len(refs) != 6 or not teacher_reproducible(rows, len(refs)):
            raise ValueError('Invalid A2000 Teacher evidence')
    else:
        refs = [read(folder/'solver.json')]
    return folder, refs


def require_cache(root):
    receipt = read(root/'outlines-cache.json')
    paths = dict(OUTLINES_CACHE_DIR='path', TMPDIR='tmpdir', VLLM_RPC_BASE_PATH='rpc_base_path',
                 PROMETHEUS_MULTIPROC_DIR='prometheus_multiproc_dir')
    for env, key in paths.items():
        expected = receipt[key]
        candidate = Path(os.environ[env])
        actual = candidate.parent if env == 'PROMETHEUS_MULTIPROC_DIR' else candidate
        if str(actual) != expected or not candidate.is_dir():
            raise ValueError(f'Missing verified server path for {env}')


def compare_api(doc, output, role, port, repeats):
    from transformers import AutoTokenizer
    from math_answer_eval import evaluator_info

    require_cache(output.parent)
    plan=doc['plan']
    if version('vllm')!=plan['config']['vllm']:
        raise ValueError('Wrong vLLM release')
    if role=='solver' and (evaluator_info('original') != plan['evaluator']
                            or any(version(k)!=v for k,v in plan['solver_packages'].items())):
        raise ValueError('Wrong Solver evaluator or runtime')
    identity=plan['planner' if role=='teacher' else 'solver']
    launch=awq.planner_argv if role=='teacher' else awq.base.server_argv
    argv=launch(plan,role,port)+['--enforce-eager','--disable-custom-all-reduce','--swap-space','0']
    tok=AutoTokenizer.from_pretrained(identity['path'],local_files_only=True)
    a2000, refs = api_cases(role)
    results=[]
    with server_session(output,port,argv=argv,model_name=identity['model'],gpu_count=4,limit_mib=VRAM_MIB) as (client,_):
        for repeat in range(repeats):
            for i,ref in enumerate(refs,1):
                request=ref['request']
                tokens=len(tok.apply_chat_template(request['messages'],tokenize=True,add_generation_prompt=True))
                if tokens+request['max_tokens']>plan['config'][role]['context']:
                    raise ValueError('Request exceeds frozen context')
                start=time.monotonic()
                actual=response_record(client.chat.completions.create(**request),time.monotonic()-start)
                previous=ref['actual'] if role=='teacher' else ref['result']
                n=len(ref['credits']) if role=='teacher' else None
                parsed=pipeline.score_response(actual,role,{'n_steps':n} if role=='teacher' else doc['splits']['test'][0])
                row=dict(problem=ref.get('problem','first frozen MATH-500 row'),actual=actual, parsed=True,
                         score=parsed, reference=previous, request=request,
                         tokens_per_second=actual['usage']['completion_tokens']/actual['usage']['latency_seconds'], equal_text=actual['content']==previous['content'])
                if role=='teacher':
                    row.update(credits=parsed['credits'],credit_delta=[x-y for x,y in zip(parsed['credits'],ref['credits'],strict=True)])
                save(output/f'response-{repeat+1}-{i}.json',row)
                results.append(row)
    return dict(passed=role=='solver' or repeats==1 or teacher_reproducible(results,len(refs)),
                cases=len(results), a2000_reference_job=a2000.name,
                a2000_memory=read(a2000/'memory.json')['memory'],a2000_server=read(a2000/'server.json'))


def allocation_job():
    job = os.environ.get('SLURM_JOB_ID', '')
    if (not job.isdecimal() or os.environ.get('SLURMD_NODENAME') != 'moana-y3'
            or os.environ.get('SLURM_JOB_NUM_NODES') != '1'
            or os.environ.get('SLURM_CPUS_PER_TASK') != '16'
            or os.environ.get('SLURM_MEM_PER_NODE') != '65536'):
        raise ValueError('Require one moana-y3 node, 16 CPUs and 64 GiB')
    return job


def require_preflight(root, doc=None):
    allocation_job()
    if doc is None:
        doc = profile()
    if verify(read(root/'profile.json'))!=doc:
        raise ValueError('Preflight profile changed')
    import torch
    devices=read(root/'devices.json')
    live=[str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
    if live!=[d['uuid'] for d in devices]:
        raise ValueError('CUDA device mapping changed between steps')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','preflight',*ROLES))
    parser.add_argument('--mode',choices=('qualify','benchmark'),default='qualify')
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    doc=profile()
    if args.action=='audit':
        print(doc['fingerprint'], [r['id'] for r,_,_ in capture_cases(doc)])
        print({role: len(api_cases(role)[1]) for role in ('teacher','solver')})
        return 0
    job=allocation_job()
    root=ROOT/'jobs'/job
    if root.resolve()!=root:
        raise ValueError('Run redirects outside experiment')
    if args.action=='preflight':
        root.mkdir(parents=True,exist_ok=False)
        save(root/'profile.json',doc)
        save(root/'devices.json',awq.base.check_gpus(4))
        return 0
    require_preflight(root, doc)
    devices = read(root/'devices.json')
    output=root/args.action
    output.mkdir()
    save(output/'devices.json',devices)
    repeats=2 if args.mode=='qualify' else 1
    result=(compare_capture(doc,output,repeats) if args.action=='capture'
            else compare_api(doc,output,args.action,args.port,repeats if args.action=='teacher' else 1))
    result['passed'] &= read(output/'memory.json')['passed']
    if args.action!='capture':
        result['passed'] &= read(output/'server.json')['cleanup_pass']
    if args.action in ('teacher', 'solver'):
        result['cache_preflight_sha256'] = file_hash(root/'outlines-cache.json')
        result['server_sha256'] = file_hash(output/'server.json')
        result['memory_sha256'] = file_hash(output/'memory.json')
        result['responses_sha256'] = {f.name: file_hash(f) for f in output.glob('response-*.json')}
    save(output/'summary.json',seal(dict(**result,role=args.action,mode=args.mode,profile=doc['fingerprint'])))
    return 0 if result['passed'] else 3


if __name__=='__main__':
    raise SystemExit(main())
