"""Seal the published 8B candidate cohort and the local 70B runtime."""
from collections import Counter, defaultdict
from pathlib import Path
import subprocess

from ..common import file_hash, problem_hash, read, seal
from ..llama70b_awq_main_v1.data import SOURCE, load_rows, near, normalized_text
from ..a2000_validation.sources import manifest as parent_manifest
from ..rtx3090_independent.bench import ROOT as CREDIT_ROOT

ORIGINAL = Path(__file__).with_name('original')
COMMIT = 'a396095cd8e591fafe7447a338fe92924b70eccf'
ROOT = CREDIT_ROOT.parent / 'rtx3090_difficulty'
ARMS = ('vanilla','pab','probe','joint')


def build():
    upstream = {}
    for f in sorted(ORIGINAL.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts:
            continue
        rel = str(f.relative_to(ORIGINAL))
        source = rel if rel.startswith('dataset/') else 'experiments/probe_budget/'+rel
        expected = subprocess.check_output(['git','show',f'{COMMIT}:{source}'])
        if f.read_bytes() != expected:
            raise ValueError(f'Pinned original file changed: {rel}')
        upstream[rel] = file_hash(f)
    sample = read(ORIGINAL/'data_v2/math_train_sample2000.json')
    report = read(ORIGINAL/'data_v2/prepare_report.json')
    if len(sample)!=2000 or Counter(r['level'] for r in sample)!=dict.fromkeys(range(1,6),400) or report['seed']!=42:
        raise ValueError('Unexpected published sample')
    parent = parent_manifest()
    rows, receipt = load_rows(SOURCE)
    by_text = defaultdict(list)
    for row in rows:
        by_text[row['query']].append(row)
    frozen, near_matches = [], []
    test = parent['splits']['test']
    for r in sample:
        local, = by_text[r['problem']]
        if local['level'] != r['level']:
            raise ValueError(f'Difficulty mismatch: {r["problem_id"]}')
        for x in test:
            if near(local, x):
                if (local['id'] == x['id'] or local['problem_hash'] == x['problem_hash']
                        or normalized_text(local['query']) == normalized_text(x['query'])):
                    raise ValueError(f'MATH-500 duplicate: {r["problem_id"]} / {x["id"]}')
                near_matches.append(dict(train_id=local['id'], test_id=x['id']))
        frozen.append(dict(id=local['id'], original_id=r['problem_id'], train_idx=r['train_idx'],
                           query=local['query'], level=local['level']))
    if any(len({r[k] for r in frozen})!=2000 for k in ('id','original_id','train_idx')) or (
            len({problem_hash(r['query']) for r in frozen})!=2000):
        raise ValueError('Duplicate published samples')
    return seal(dict(profile='rtx3090-70b-difficulty-v1', upstream_commit=COMMIT,
                     upstream_sha256=upstream, local_source=receipt['fingerprint'],
                     parent=parent['fingerprint'], plan=parent['plan'], train=frozen,test=test, seed=42,
                     near_matches=near_matches,
                     capture=dict(greedy=True,max_tokens=768,layers=list(range(81)),dtype='float16'),
                     teacher=dict(backend='HF AutoAWQ greedy',max_tokens=2048), arms=list(ARMS),
                     solver_profile=dict(version='0.6.6.post1',dtype='bfloat16',tp=4,max_model_len=12288,
                                         max_num_seqs=32,gpu_memory_utilization=.88,seed=0),
                     outer_folds=5, inner_fraction=.2, inner_seeds=[0,1,2],
                     candidates=[10,100,1000,10000,100000], chunk_size=50))
