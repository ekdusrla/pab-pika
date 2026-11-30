"""GPU contracts and immutable receipts for the independent y4 execution."""
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
import os
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

from ..common import digest, file_hash, read, seal, verify
from ..a2000_validation.sources import awq
from ..a2000_validation.teacher import monitor, server_session
from ..resources import parse_nodes, validate_allocation
from ..solver_y1_v1.gpu_mapping import check_visible, resolve_mapping
from ..solver_y1_v1.identity import discover
from experiment_state import atomic_save
from .protocol import LAYERS, MARKER, ORIGINAL, ROOT, f3, steps_and_positions, verify_models

TERMINAL = ('success', 'final_failure', 'blocked')
VRAM_MIB = 23040


def allocation():
    env = os.environ
    job = env.get('SLURM_JOB_ID', '')
    if (not job.isdecimal() or env.get('SLURMD_NODENAME') != 'moana-y4'
            or env.get('SLURM_JOB_NUM_NODES') != '1' or env.get('SLURM_NTASKS') != '1'
            or env.get('SLURM_CPUS_PER_TASK') != '16' or env.get('SLURM_MEM_PER_NODE') != '57344'):
        raise ValueError('Require one moana-y4 allocation, 4 GPUs, 16 CPUs, 56 GiB')
    return job


def devices():
    import torch

    allocation()
    assigned = os.environ.get('SLURM_JOB_GPUS', '')
    node, = parse_nodes(subprocess.check_output(['scontrol','show','node','moana-y4','-o'],text=True))
    validate_allocation(node,4,16,57344)
    smi = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free',
                                   '--format=csv,noheader'],text=True)
    evidence = {'environment': {k:os.environ.get(k) for k in (
        'SLURM_JOB_GPUS','SLURM_STEP_GPUS','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','SLURMD_NODENAME')}}
    discover(evidence,smi,node['gpus'],'moana-y4')
    if torch.cuda.device_count() != 4:
        raise ValueError('Expected four visible GPUs')
    rows = []
    for i in range(4):
        prop = torch.cuda.get_device_properties(i)
        free,total = torch.cuda.mem_get_info(i)
        if ('RTX 3090' not in prop.name or (prop.major,prop.minor) != (8,6)
                or not 23*2**30 <= total <= 25*2**30 or free < 22*2**30):
            raise ValueError(f'Unexpected device or insufficient free VRAM: {i}')
        if (torch.ones(1,device=f'cuda:{i}') + 1).item() != 2:
            raise ValueError('CUDA arithmetic check failed')
        rows.append(dict(uuid=str(prop.uuid),name=prop.name,total_bytes=total,free_bytes=free))
    torch.cuda.empty_cache()
    evidence['mapping'] = check_visible(resolve_mapping(assigned,smi,evidence['identity_inventory']),
                                        [r['uuid'] for r in rows])
    return rows,evidence


def ram():
    # Slurm cgroup peak includes vLLM children when the memory controller exposes it.
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _,controllers,group = line.split(':',2)
        base = Path('/sys/fs/cgroup') if not controllers else Path('/sys/fs/cgroup/memory')
        if not controllers or 'memory' in controllers.split(','):
            name = 'memory.peak' if not controllers else 'memory.max_usage_in_bytes'
            path = base/group.lstrip('/')/name
            if path.is_file() and group != '/':
                return dict(cgroup_peak_bytes=int(path.read_text()), scope=group,
                            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(cgroup_peak_bytes=None,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                children_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def initialize(doc, output):
    verify_models(doc)
    rows,mapping = devices()
    atomic_save(output/'devices.json', rows)
    atomic_save(output/'allocation.json', dict(job=allocation(), node='moana-y4', gpu_count=4,
        cpus=16,memory_mib=57344,mapping=mapping, driver=subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()))


def rules():
    if str(ORIGINAL) not in sys.path:
        sys.path.insert(0,str(ORIGINAL))
    import generate_training_data_v2 as upstream

    upstream.REPO = ORIGINAL
    return upstream


@contextmanager
def planner(doc, output):
    import torch
    from unittest.mock import patch

    with monitor(output,gpu_count=4,limit_mib=VRAM_MIB):
        # The old loader performs its own 64 GiB allocation check. The y4
        # allocation is independently checked above before replacing that callback.
        with patch.object(awq.base,'check_gpus',lambda count: read(output/'devices.json') if count==4 else ()):
            model,tok,guard,info = awq.capture_model(output,doc['plan'])
        atomic_save(output/'planner-load.json',info)
        if not model.config.hidden_size == 8192 or model.config.num_hidden_layers != 80:
            raise ValueError('Wrong Llama-70B architecture')
        yield model,tok,guard
        del model
        torch.cuda.empty_cache()


def capture(doc,row,model,tok,guard,output,layers=LAYERS,progress=None):
    import torch

    messages = rules().build_decomp_messages_with_marker(row['query'],row['level'])
    prompt = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs = tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(model.device)
    if inputs.shape[1] + 768 > doc['plan']['config']['capture']['context']:
        return dict(status='final_failure',reason='capture_context_contract',attempts=[],messages=messages)
    eos = {tok.eos_token_id,tok.convert_tokens_to_ids('<|eot_id|>')}
    ids, prefixes, states = [],[],[]
    past,pending,end = None,False,None
    current = inputs
    guard.begin()
    started = time.monotonic()
    if progress is not None:
        progress.update(messages=messages, generated_ids=ids, prompt_tokens=int(inputs.shape[1]), started=started)
    def grab(hidden):
        return torch.stack([hidden[i][0,-1,:].detach().to('cpu',dtype=torch.float16) for i in layers]).numpy()
    with torch.inference_mode():
        for i in range(768):
            out = model(input_ids=current,past_key_values=past,use_cache=True,output_hidden_states=True)
            past = out.past_key_values
            guard.check('marker_forward')
            if pending:
                states.append(grab(out.hidden_states))
            nxt = int(out.logits[0,-1,:].argmax())
            ids.append(nxt)
            if nxt in eos:
                end = grab(out.hidden_states)
                break
            decoded = tok.decode(ids,skip_special_tokens=True)
            pending = decoded.count(MARKER) > len(states)
            prefixes.append(decoded)
            current = torch.tensor([[nxt]],device=model.device)
    text = tok.decode(ids,skip_special_tokens=True)
    usage = dict(prompt_tokens=int(inputs.shape[1]),completion_tokens=len(ids),
                 latency_seconds=time.monotonic()-started)
    raw = dict(messages=messages,prompt_ids_sha256=digest(inputs[0].tolist()),generated_ids=ids,text=text,
               finish_reason='stop' if ids[-1] in eos else 'length',attempts=[dict(usage=usage)],
               memory=guard.snapshot())
    try:
        if end is None:
            raise ValueError('decomposition_truncated')
        steps, positions = steps_and_positions(text,prefixes)
        if any(not text.startswith(prefixes[p]) or p >= len(ids)-1 for p in positions):
            raise ValueError('Unstable decoded marker prefix')
        if len(steps) != len(states):
            raise ValueError('Marker/state mismatch')
    except ValueError as exc:
        return dict(**raw,status='final_failure',reason=str(exc))
    marker = np.stack(states)
    f3(marker,end,layers)
    with output.open('xb') as stream:
        np.savez_compressed(stream,marker=marker,end=end)
    return dict(**raw,status='success',steps=steps,marker_positions=positions,eos_position=len(ids)-1,
                final_position=len(ids)-2,layers=list(layers),archive=output.name,
                archive_sha256=file_hash(output),archive_bytes=output.stat().st_size)


def labels(original,text,count,*,for_pab=False):
    parsed = original.maybe_load_json(text)
    if not isinstance(parsed,dict) or {k for k in parsed if k.isdigit()} != set(map(str,range(1,count+1))):
        raise ValueError('Teacher step keys differ from the decomposition')
    levels,credits,problem,flags = original.parse_labels(text,count)
    if for_pab and (any(c is None or not np.isfinite(c) or c < 0 for c in credits) or sum(credits) <= 0):
        raise ValueError('Invalid PaB Credit weights')
    safe_credits = [c if c is None or np.isfinite(c) else None for c in credits]
    return dict(levels=levels,credits=safe_credits,problem_level=problem,flags=flags)


def teacher(doc,row,parent,model,tok,guard,*,test=False,previous=None,store=None):
    import torch

    if parent['status'] != 'success':
        return dict(status='blocked',reason='capture:'+parent['reason'],attempts=[],parent=parent['fingerprint'])
    original = rules()
    prompts = original.load_official_prompts()['evaluate_question_level_batch']
    messages = [dict(role='system',content=prompts['system'].format(
        domain='math',benchmarks=doc['train_prompt_benchmark'])),
        dict(role='user',content=prompts['user'].format(problem=row['query'],steps=parent['steps']))]
    ids = tok.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt').to(model.device)
    attempts = [] if previous is None else list(previous['attempts'])
    seeds = [None,*[1000*int(row['id'])+i for i in range(1,5)]] if test else [None]
    eos = {tok.eos_token_id,tok.convert_tokens_to_ids('<|eot_id|>')}
    if ids.shape[1]+2048 > doc['plan']['config']['teacher']['context']:
        return dict(status='final_failure',reason='teacher_context_contract',attempts=attempts,
                    messages=messages,parent=parent['fingerprint'])
    for seed in seeds[len(attempts):]:
        sampling = dict(do_sample=False,temperature=None,top_p=None)
        if seed is not None:
            torch.manual_seed(seed)
            sampling = dict(do_sample=True,temperature=.1,top_p=.9)
        guard.begin()
        torch.cuda.synchronize()
        t = time.monotonic()
        with torch.inference_mode():
            out = model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=2048,
                                 pad_token_id=tok.eos_token_id,**sampling)
        torch.cuda.synchronize()
        gen = out[0,ids.shape[1]:].tolist()
        guard.check('teacher_generation')
        response = tok.decode(gen,skip_special_tokens=True)
        att = dict(seed=seed,text=response,generated_ids=gen,finish_reason='stop' if gen and gen[-1] in eos else 'length',
                   usage=dict(prompt_tokens=int(ids.shape[1]),completion_tokens=len(gen),latency_seconds=time.monotonic()-t))
        attempts.append(att)
        try:
            if att['finish_reason'] != 'stop':
                raise ValueError('teacher_truncated')
            result = labels(original,response,len(parent['steps']),for_pab=test)
        except ValueError as exc:
            att['reason'] = str(exc)
            if store is not None:
                store(dict(status='incomplete',reason=str(exc),messages=messages,
                           parent=parent['fingerprint'],attempts=attempts))
        else:
            return dict(**result,status='success',attempts=attempts,messages=messages,
                        parent=parent['fingerprint'],memory=guard.snapshot())
    return dict(status='final_failure',reason=attempts[-1]['reason'],attempts=attempts,
                messages=messages,parent=parent['fingerprint'])


def solver_argv(doc,port,concurrency):
    if version('vllm') != doc['solver']['version']:
        raise ValueError('Wrong vLLM version')
    from math_answer_eval import evaluator_info

    if evaluator_info('original') != doc['plan']['evaluator']:
        raise ValueError('Official evaluator identity differs')
    argv = awq.base.server_argv(doc['plan'],'solver',port)
    for flag,value in (('--dtype','bfloat16'),('--gpu-memory-utilization','.88'),
                       ('--max-num-seqs',str(concurrency)),('--seed','0')):
        argv[argv.index(flag)+1] = value
    return argv+['--enforce-eager','--disable-custom-all-reduce','--swap-space','0']


@contextmanager
def solver(doc,output,port,concurrency):
    from ..rtx3090_independent.cache import prepare, verify_runtime
    from unittest.mock import patch
    from experiment_state import lock

    prepare(output,os.environ.get('SLURM_TMPDIR'))
    values = verify_runtime(output)
    values['PROMETHEUS_MULTIPROC_DIR'] = tempfile.mkdtemp(
        prefix='server-',dir=values['PROMETHEUS_MULTIPROC_DIR'])
    # Process-local environment, isolated vLLM/Outlines cache and shared-memory namespace checks.
    with lock(ROOT/'y4-solver'), patch.dict(os.environ,values):
        with server_session(output,port,argv=solver_argv(doc,port,concurrency),
                            model_name=doc['plan']['solver']['model'],gpu_count=4,limit_mib=VRAM_MIB) as session:
            yield session


class ResourceCheckError(RuntimeError):
    pass


def healthy(output, server=False):
    if not read(output/'memory.json')['passed'] or (server and not read(output/'server.json')['cleanup_pass']):
        raise ResourceCheckError('GPU memory or server cleanup qualification failed')
