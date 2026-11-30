"""Frozen candidate data, original prompt adapters, and Difficulty/F3 contracts."""
import ast
from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import textwrap

import numpy as np

from ..common import digest, file_hash, problem_hash, read, seal, verify
from ..llama70b_awq_main_v1 import data
from ..rtx3090_difficulty.cohort import COMMIT, ORIGINAL, ROOT as HISTORICAL

HERE = Path(__file__).resolve().parent
ROOT = HISTORICAL.parent / HERE.name
REFERENCE = '21049d2d7d051cc6c716af6d792283c98cf00a422ced18bbd9e9a35d82951c38'
LAYERS = tuple(range(0, 81, 10))
ALPHAS = (10, 100, 1000, 10000, 100000)
WIDTH = 8192
ARMS = ('vanilla', 'pab', 'probe', 'uniform', 'position')
BUDGET = (200, 250, 350, 450, 600)
MARKER = '<<<STEP>>>'
STEP = re.compile(r'\s*([1-5])\.[ \t]+(\S[\s\S]*?)\nHint:[ \t]+(\S[\s\S]*?)\s*')
NESTED_STEP = re.compile(r'(?m)\n[ \t]*(?:\d+\.[ \t]+|#+[ \t]*Step\b|Hint:)')


def git_file(path):
    return subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'])


@lru_cache(maxsize=1)
def templates():
    result = {}
    for role, name in (('vanilla', '_0_vanilla_model'), ('planned', '_5_planned_local_weighted_model')):
        tree = ast.parse(git_file(f'inference/{name}.py'))
        mapping, = [node.value for cls in tree.body if isinstance(cls, ast.ClassDef)
                    for node in cls.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == '_prompt' for t in node.targets)]
        result[role] = {ast.literal_eval(k): textwrap.dedent(ast.literal_eval(v.args[0]))
                        for k, v in zip(mapping.keys, mapping.values, strict=True)}
    loader = next(node for node in ast.parse(git_file('dataset/math_dataset.py')).body
                  if isinstance(node,ast.ClassDef) and node.name=='MathDatasetLoader')
    result['math']={}
    for node in loader.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ('_instruction_prompt','_output_format'):
                    value=node.value
                    result['math'][target.id] = (textwrap.dedent(ast.literal_eval(value.args[0]))
                                                  if isinstance(value,ast.Call) else ast.literal_eval(value))
    return result


def source_hashes():
    repo=HERE.parents[2]
    shared=(
        'linear_probe/common.py','linear_probe/a2000_validation/teacher.py',
        'linear_probe/llama70b_awq_pilot_v1/pilot.py','linear_probe/llama70b_pilot_v1/pilot.py',
        'linear_probe/llama70b_awq_main_v1/pipeline.py','linear_probe/followup_v1/client.py',
        'linear_probe/rtx3090_independent/cache.py','linear_probe/rtx3090_independent/submit.py',
        'linear_probe/solver_y3_500_v1/evaluator.py','llama_qwq/experiment_state.py',
        'llama_qwq/math_answer_eval.py')
    files=[*HERE.glob('*.py'),*HERE.glob('*.sbatch'),*(repo/'experiments'/p for p in shared)]
    return {str(p.relative_to(repo)):file_hash(p) for p in sorted(files) if not p.name.startswith('test_')}


def build():
    ref = verify(read(HISTORICAL/REFERENCE/'manifest.json'))
    if ref['fingerprint'] != REFERENCE or ref['upstream_commit'] != COMMIT:
        raise ValueError('Unexpected upstream reference')
    for name, checksum in ref['upstream_sha256'].items():
        upstream = name if name.startswith('dataset/') else f'experiments/probe_budget/{name}'
        if (ORIGINAL/name).read_bytes() != git_file(upstream) or file_hash(ORIGINAL/name) != checksum:
            raise ValueError(f'Original artifact changed: {name}')
    original = read(ORIGINAL/'data_v2/math_train_sample2000.json')
    local, receipt = data.load_rows(data.SOURCE)
    source = {row['id']: row for row in local}
    train = []
    for i, (row, orig) in enumerate(zip(ref['train'], original, strict=True)):
        actual = source[row['id']]
        if ((i, row['original_id'], row['train_idx'], row['query'], row['level'], actual['solution'])
                != (orig['problem_id'], orig['problem_id'], orig['train_idx'], orig['problem'],
                    orig['level'], orig['solution']) or actual['query'] != row['query']
                or actual['level'] != row['level']):
            raise ValueError('Broken mapping to original problem')
        train.append(dict(**row, problem_hash=problem_hash(row['query']), category=orig['type']))
    test = [dict(r, problem_hash=problem_hash(r['query'])) for r in ref['test']]
    for name in ('plan_v2_pab', 'plan_v2_probe', 'plan_v3_joint'):
        import json
        rows = json.loads(git_file(f'experiments/probe_budget/plans/math500/{name}.json'))['stats']
        if len(rows) != 500 or {str(x['id']): (x['query'], x['answer']) for x in rows} != {
                x['id']: (x['query'], x['answer']) for x in test}:
            raise ValueError('Historical MATH-500 plans do not map one-to-one')
    if (len(train) != 2000 or len(test) != 500 or len({r['id'] for r in train + test}) != 2500
            or len({r['problem_hash'] for r in train + test}) != 2500
            or Counter(r['level'] for r in train) != dict.fromkeys(range(1, 6), 400)
            or receipt['fingerprint'] != ref['local_source']):
        raise ValueError('Candidate size, overlap or source mismatch')
    return seal(dict(
        profile='difficulty-f3-y4-v1', upstream_commit=COMMIT, reference=REFERENCE,
        upstream_sha256=ref['upstream_sha256'], source_receipt=receipt['fingerprint'],
        code=source_hashes(), train=train, test=test, near_matches=ref['near_matches'],
        train_prompt_benchmark=read(ORIGINAL/'data_v2/benchmark_examples_seed42.json')['benchmark_examples'],
        solver_templates=templates(), plan=ref['plan'], layers=list(LAYERS), alphas=list(ALPHAS),
        historical_alignment='pending_handoff',
        failure_policy=dict(capture='one_greedy', train_teacher='one_greedy',
                            test_teacher='greedy_then_4_seeded_sampled_on_invalid_output',
                            solver='one_response_no_retry_on_answer', infrastructure='explicit_resume',
                            markerless_trailing_step='reject', step_count=[2, 5]),
        solver=dict(dtype='bfloat16', version='0.6.6.post1', tp=4, context=12288,
                    max_tokens=8192, temperature=.1, top_p=.9, seed=0,
                    concurrency_tiers=[1, 2, 4, 8]),
    ))


def load(fp):
    if not re.fullmatch(r'[0-9a-f]{64}', fp):
        raise ValueError('Invalid manifest ID')
    path = ROOT/fp/'manifest.json'
    if path.resolve() != path:
        raise ValueError('Manifest path redirects')
    doc = verify(read(path))
    if (doc['fingerprint'] != fp or doc['profile'] != 'difficulty-f3-y4-v1'
            or doc['code'] != source_hashes()):
        raise ValueError('Manifest or implementation differs')
    for name, checksum in doc['upstream_sha256'].items():
        if file_hash(ORIGINAL/name) != checksum:
            raise ValueError(f'Frozen original changed: {name}')
    return doc


def verify_models(doc):
    for role in ('planner', 'solver'):
        model = doc['plan'][role]
        folder = Path(model['path'])
        if folder.name != model['revision'] or any(file_hash(folder/k) != v for k,v in model['files'].items()):
            raise ValueError(f'{role} snapshot metadata differs')
        for name, (blob, size) in model['shards'].items():
            path = folder/name
            if path.resolve(strict=True).name != blob or path.stat().st_size != size:
                raise ValueError(f'{role} shard identity differs: {name}')


def steps_and_positions(text, prefixes):
    parts = text.split(MARKER)
    if (parts[-1].strip() or not 2 <= len(parts)-1 <= 5
            or len(re.findall(r'(?m)^[ \t]*<<<STEP>>>[ \t]*$', text)) != len(parts)-1):
        raise ValueError('Expected 2–5 fully marked steps')
    parts[0] = re.sub(r'^\s*(?:\*\*)?Decomposed Sub-questions:(?:\*\*)?\s*', '', parts[0], count=1)
    steps = []
    for i, part in enumerate(parts[:-1], 1):
        m = STEP.fullmatch(part)
        if not m or int(m[1]) != i or any(NESTED_STEP.search(m[j]) for j in (2,3)):
            raise ValueError('Invalid numbered question/Hint sequence')
        steps.append(f'{i}. {m[2].strip()} Hint: {m[3].strip()}')
    positions = []
    for i, prefix in enumerate(prefixes):
        count = prefix.count(MARKER)
        if count == len(positions)+1:
            positions.append(i)
        elif count != len(positions):
            raise ValueError('Unstable marker positions')
    if len(positions) != len(steps):
        raise ValueError('Step/marker count mismatch')
    return steps, positions


def f3(marker, end, layers=LAYERS, width=WIDTH):
    if (marker.ndim != 3 or not 2 <= len(marker) <= 5 or marker.shape[1:] != (len(layers), width)
            or end.shape != (len(layers), width)
            or any(a.dtype != np.float16 or not np.isfinite(a).all() for a in (marker, end))):
        raise ValueError('Invalid FP16 marker/EOS feature')
    return np.concatenate((marker, np.broadcast_to(end, marker.shape)), axis=-1)


def budget(weights, level, *, difficulty=False):
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not 2 <= len(weights) <= 5 or not np.isfinite(weights).all():
        raise ValueError('Invalid budget vector')
    if difficulty:
        weights = np.maximum(weights, .1)
    if (weights < 0).any() or weights.sum() <= 0 or not 1 <= level <= 5:
        raise ValueError('Invalid budget weights or level')
    mixed = weights * np.arange(len(weights), 0, -1, dtype=float)**2
    mixed /= mixed.sum()
    words = np.floor(mixed * BUDGET[level-1]).astype(int)
    words[np.argsort(-mixed)[:BUDGET[level-1]-words.sum()]] += 1
    return words.tolist()


def request(doc, row, arm, steps=(), words=()):
    math=doc['solver_templates']['math']
    instruction,output_format=math['_instruction_prompt'],math['_output_format']
    if arm == 'vanilla':
        template = doc['solver_templates']['vanilla']
    else:
        if len(steps) != len(words) or not 2 <= len(steps) <= 5:
            raise ValueError('Incomplete planned Solver input')
        template = doc['solver_templates']['planned']
    decomposed = '\n\n'.join(f'{s} Please only think a little, and directly solve it using up to {w} words.'
                             for s,w in zip(steps, words, strict=True))
    fields = dict(query=row['query'], question=row['query'], reference=row.get('reference') or 'None.',
                  level=row['level'], decomposed=decomposed, instruction=instruction, output_format=output_format)
    cfg = doc['solver']
    return dict(model=doc['plan']['solver']['model'], messages=[
        dict(role=role, content=template[role].format(**fields)) for role in ('system','user')],
        max_tokens=cfg['max_tokens'], temperature=cfg['temperature'], top_p=cfg['top_p'], seed=cfg['seed'])
