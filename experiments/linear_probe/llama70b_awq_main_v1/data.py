"""Freeze the existing benchmark and select new labels from the pinned train source."""
import hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache

from ..common import ROOT, digest, file_hash, problem_hash, read, seal, verify
from ..pilot_data import load_rows, relaxed, similarity
from ..llama70b_awq_pilot_v1 import pilot as awq
from ..llama70b_awq_pilot_v1.recovery_222781 import ridge_study

HERE = Path(__file__).resolve().parent
RUNS = awq.base.RUNS / HERE.name
SOURCE = awq.base.DATA.parent / 'source_download'
TEST = awq.base.RUNS / 'solver_y3_500_v1/approved_manifest.json'
TARGETS = {'train': 200, 'validation': 50, 'diagnosis': 50}
CHUNK_SIZE = 50
THRESHOLD = .90
SEED = 20261122
normalized_text = lru_cache(maxsize=20000)(relaxed)


def near(a, b):
    return (a['id'] == b['id'] or a['problem_hash'] == b['problem_hash']
            or normalized_text(a['query']) == normalized_text(b['query'])
            or similarity(a['query'], b['query']) >= THRESHOLD)


def normalize(row):
    return {**row, 'problem_hash': problem_hash(row['query'])}


def validate_splits(splits, protected, targets=TARGETS, test_count=500):
    if list(sorted(splits)) != sorted([*targets, 'test']):
        raise ValueError('Unexpected dataset roles')
    if len(splits['test']) != test_count or any(len(splits[k]) != n for k, n in targets.items()):
        raise ValueError('Unexpected split size')
    rows = [r for group in splits.values() for r in group]
    for key in ('id', 'problem_hash'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {key}')
    if any(r['problem_hash'] != problem_hash(r['query']) or not r['answer'] or
           r['level'] not in range(1, 6) for r in rows):
        raise ValueError('Invalid frozen row')
    if any(near(row, anchor) for row in splits['test'] for anchor in protected):
        raise ValueError('Benchmark overlaps the Pilot or its prompt examples')
    used = [*splits['test'], *protected]
    for role in targets:
        for row in splits[role]:
            if any(near(row, other) for other in used):
                raise ValueError(f'Near-duplicate or overlap in {role}: {row["id"]}')
            used.append(row)


def select(candidates, old, test, protected, targets=TARGETS):
    splits = {key: [normalize(row) for row in old.get(key, [])] for key in targets}
    used = [*test, *protected, *(r for group in splits.values() for r in group)]
    candidates = sorted((normalize(r) for r in candidates if r.get('answer') and
                         r.get('level') in range(1, 6)),
                        key=lambda r: (digest([SEED, r['problem_hash']]), r['id']))
    bins = {level: iter([r for r in candidates if r['level'] == level]) for level in range(1, 6)}
    rejected = []
    for role, target in targets.items():
        counts = Counter(r['level'] for r in splits[role])
        while len(splits[role]) < target:
            level = min(bins, key=lambda i: (counts[i], i))
            for row in bins[level]:
                hit = next((other for other in used if near(row, other)), None)
                if hit:
                    rejected.append(dict(id=row['id'], matched_id=hit['id']))
                    continue
                splits[role].append(row)
                used.append(row)
                counts[level] += 1
                break
            else:
                raise ValueError(f'Exhausted level {level} while filling {role}')
    return {**splits, 'test': test}, rejected


def stream_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stat_identity(path):
    stat = path.stat()
    return [stat.st_size, stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns]


def model_weights(plan):
    output = {}
    for role in ('planner', 'solver'):
        model = plan[role]
        for name, (blob, size) in sorted(model['shards'].items()):
            path = Path(model['path']) / name
            identity = stat_identity(path)
            if path.resolve().name != blob or identity[0] != size:
                raise ValueError(f'Model shard differs: {path}')
            checksum = stream_hash(path)
            if stat_identity(path) != identity or checksum != blob:
                raise ValueError(f'Model shard checksum mismatch: {path}')
            output[str(path)] = dict(sha256=checksum, stat=identity)
    return output


def build(weights):
    data = verify(read(awq.base.DATA))
    approval = verify(read(TEST))
    if not approval['approved'] or [r['chunk'] for r in approval['rows']] != [
            i // CHUNK_SIZE + 1 for i in range(500)]:
        raise ValueError('Unexpected benchmark index')
    plan = awq.prepare()
    baseline = verify(read(ridge_study.DEST / 'ridge.json'))
    baseline_path = ridge_study.DEST / baseline['artifact']
    if (baseline['run'] != plan['fingerprint'] or baseline['best_layer_idx'] != 22
            or baseline['alpha'] != 1000 or file_hash(baseline_path) != baseline['artifact_sha256']):
        raise ValueError('Pilot Ridge identity differs')
    audited, paths = ridge_study.audit(plan)
    old = {role: data['splits'][role] for role in ('train', 'validation')}
    reuse = {}
    for role, group in audited.items():
        for r in group:
            journals = {s: awq.base.entry(ridge_study.SOURCE, r, s).path for s in ('capture', 'teacher')}
            feature = Path(r['npz'])
            reuse[r['id']] = dict(
                **{s: str(j) for s, j in journals.items()}, feature=str(feature),
                source_seed=43 if r['recovered'] else 42)
    protected = [normalize(r) for r in data['splits']['evaluation'] + data['benchmarks']]
    splits, rejected = select(load_rows(SOURCE)[0], old, [normalize(r) for r in approval['rows']], protected)
    validate_splits(splits, protected)
    sources = {str(p): file_hash(p) for p in (
        *paths, TEST, awq.base.DATA, SOURCE / 'source.json', baseline_path, ridge_study.DEST / 'ridge.json',
        *sorted(HERE.glob('*.py')), HERE / 'gpu.sbatch')}
    for path, checksum in plan['sources'].items():
        actual = ROOT / path
        if file_hash(actual) != checksum:
            raise ValueError(f'Pilot source changed: {path}')
        sources[str(actual)] = checksum
    # The 500-run scoring implementation and original parser are reused explicitly.
    for path in (HERE.parent / 'solver_y3_500_v1/evaluator.py',
                 ROOT / 'experiments/llama_qwq/math_answer_eval.py'):
        sources[str(path)] = file_hash(path)
    for role in ('planner', 'solver'):
        for path in Path(plan[role]['path']).iterdir():
            if path.is_file() and path.suffix != '.safetensors':
                sources[str(path)] = file_hash(path)
    return seal(dict(plan=plan, splits=splits, benchmarks=data['benchmarks'],
                     protected=protected, reuse=reuse, rejected=rejected, sources=sources,
                     baseline=dict(path=str(baseline_path), meta=baseline),
                     weights=weights, seed=SEED, similarity_threshold=THRESHOLD))


def verify_inputs(manifest, full_weights=False):
    verify(manifest)
    for name, checksum in manifest['sources'].items():
        if file_hash(name) != checksum:
            raise ValueError(f'Frozen input changed: {name}')
    expected = {}
    for role in ('planner', 'solver'):
        model = manifest['plan'][role]
        for name, checksum in model['files'].items():
            if file_hash(Path(model['path']) / name) != checksum:
                raise ValueError(f'Model configuration changed: {name}')
        expected.update({str(Path(model['path']) / name): blob
                         for name, (blob, _) in model['shards'].items()})
    if expected != {path: entry['sha256'] for path, entry in manifest['weights'].items()}:
        raise ValueError('Incomplete or mismatched model weight receipt')
    for name, receipt in manifest['weights'].items():
        path = Path(name)
        current = stat_identity(path)
        frozen = receipt['stat']
        # A different node can mount the same NFS export under a different device ID.
        if (path.resolve().name != receipt['sha256'] or
                (current[0], current[3:]) != (frozen[0], frozen[3:]) or
                (full_weights and stream_hash(path) != receipt['sha256'])):
            raise ValueError(f'Model shard changed: {name}')
