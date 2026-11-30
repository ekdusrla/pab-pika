"""Read and verify the frozen A2000 validation sources."""
from pathlib import Path

import numpy as np

from ..awq_tp8_smoke import HERE, CONFIG
from ..common import decomp_messages, file_hash, read, seal, verify
from ..llama70b_awq_main_v1 import cli, data, pipeline
from ..llama70b_awq_main_v1.recover_222840 import MANIFEST, PROBLEM
from ..llama70b_awq_pilot_v1 import pilot as awq

PROFILE_PATH = Path(__file__).with_name('profile.json')
PROFILE = read(PROFILE_PATH)
ROOT = HERE / 'runs/a2000_validation'
RESUME = ROOT / 'production'
RECEIPT = ROOT / 'source-integrity.json'


def manifest():
    doc = verify(read(cli.MANIFEST))
    if doc['fingerprint'] != MANIFEST or doc['plan']['planner']['path'] != CONFIG['snapshot']:
        raise ValueError('Unexpected frozen manifest or model')
    for name, checksum in doc['plan']['planner']['files'].items():
        if file_hash(Path(CONFIG['snapshot']) / name) != checksum:
            raise ValueError(f'Model metadata changed: {name}')
    return doc


def choose(mapping, suffix):
    key, = (key for key in mapping if key.endswith('/' + suffix))
    return key


def inventory(doc):
    origin = pipeline.scoped_path(data.RUNS, doc, 'training', 1)
    checkpoint = origin / 'capture-checkpoint.json'
    state = verify(read(checkpoint))
    rows = pipeline.rows_for(doc, 'training', 1)
    if state['manifest'] != MANIFEST or state['phase'] != 'capture' or state['expected'] != 50:
        raise ValueError('Unexpected checkpoint scope')
    sources, states = {}, []
    for row in rows:
        j = pipeline.journal(origin, doc, row, 'capture')
        stage = j.record['stage']
        if stage['request'] != decomp_messages(row) or stage['attempts'][-1]['job'] != '222840':
            raise ValueError(f'Unexpected source for {row["id"]}')
        status = stage['status']
        entry = dict(journal=str(j.path), journal_sha256=file_hash(j.path), status=status)
        if status == 'success':
            result = stage['result']
            archive = Path(result['features']['path'])
            checksum = file_hash(archive)
            if archive.parent != j.path.parent or checksum != result['features']['sha256']:
                raise ValueError(f'Archive checksum or location mismatch: {archive}')
            with np.load(archive, allow_pickle=False) as arrays:
                if set(arrays.files) != set(map(str, range(33))) or any(
                    a.shape != (len(result['steps']), 8192) or a.dtype != np.float32 or not np.isfinite(a).all()
                    for a in arrays.values()
                ):
                    raise ValueError(f'Invalid source archive: {archive}')
            entry.update(npz=str(archive), npz_sha256=checksum, usage=result['usage'])
        elif status != 'error' or not row['id'].endswith('/' + PROBLEM):
            raise ValueError(f'Unexpected source state: {row["id"]}')
        sources[row['id']] = entry
        states.append([row['id'], 'capture', status])
    if state['complete'] or state['states'] != states or sum(s[2] == 'success' for s in states) != 49:
        raise ValueError('Expected 49 successes and one recorded failure')
    return seal(dict(manifest=MANIFEST, job='222840', checkpoint=str(checkpoint),
                     checkpoint_sha256=file_hash(checkpoint), sources=sources))


def teacher_cases(doc):
    rows = {r['id']: r for split in doc['splits'].values() for r in split}
    cases = {}
    for suffix in dict.fromkeys(PROFILE['teacher'] + PROFILE['teacher_stability']):
        key = choose(doc['reuse'], suffix)
        refs = doc['reuse'][key]
        cap, baseline = (verify(read(refs[name])) for name in ('capture', 'teacher'))
        if any(j['identity']['problem'] != key or j['stage']['status'] != 'success'
               for j in (cap, baseline)):
            raise ValueError(f'Invalid Teacher baseline for {key}')
        baseline_log = Path(baseline['server_log'])
        argv = read(baseline_log.with_suffix('.json'))['argv']
        if (argv[argv.index('--tensor-parallel-size')+1] != '4'
                or argv[argv.index('--model')+1] != CONFIG['snapshot']):
            raise ValueError('Require a saved TP4 AWQ Teacher response')
        stage = baseline['stage']
        capture = cap['stage']['result']
        context = {'n_steps': len(capture['steps'])}
        request = awq.base.teacher_payload(rows[key], capture, doc, doc['plan'])
        if (request != stage['request'] or
                pipeline.score_response(stage['result'], 'teacher', context) != stage['parsed']):
            raise ValueError(f'Teacher request or label mismatch for {key}')
        cases[suffix] = dict(problem=key, level=rows[key]['level'], context=context, request=request,
                             baseline=stage['result'], credits=stage['parsed']['credits'],
                             baseline_journal=refs['teacher'], baseline_sha256=file_hash(refs['teacher']))
    return cases
