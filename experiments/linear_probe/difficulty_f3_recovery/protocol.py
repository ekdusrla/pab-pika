"""Seal the Solver scoring recovery against the immutable original experiment."""
from pathlib import Path

from ..common import file_hash, read, seal
from ..difficulty_f3_main import protocol as original
from ..difficulty_f3_main.protocol import (
    ARMS, LAYERS, budget, f3, git_file, request, verify_models,
)

HERE = Path(__file__).resolve().parent
ROOT = original.ROOT.parent / HERE.name
SOURCE = '7064a24c9ab9221287335376032108d342a42373e1449e7b24b281df7659b0b1'
JOBS = {'planner': '224298', 'cpu-fit': '224299', 'solver': '224300'}
PROFILE = 'difficulty-f3-y4-solver-recovery-v1'


def build():
    parent = original.load(SOURCE)
    repo = original.HERE.parents[2]
    for name in ('gpu.sbatch', 'orchestrate.sbatch'):
        expected = (original.HERE/name).read_text().replace('difficulty_f3_main', HERE.name)
        if (HERE/name).read_text() != expected:
            raise ValueError(f'Frozen Slurm runtime differs: {name}')
    code = dict(parent['code'])
    code.update({str(p.relative_to(repo)): file_hash(p) for p in sorted(HERE.iterdir())
                 if p.suffix in ('.py', '.sbatch') and not p.name.startswith('test_')})
    receipts = {role: dict(job=job, sha256=file_hash(original.ROOT/SOURCE/'jobs'/job/'qualification.json'))
                for role, job in JOBS.items()}
    payload = {k: v for k, v in parent.items() if k != 'fingerprint'}
    return seal(dict(**{k: v for k, v in payload.items() if k not in ('profile', 'code')},
                     profile=PROFILE, code=code, recovery=dict(source=SOURCE,
                     manifest_sha256=file_hash(original.ROOT/SOURCE/'manifest.json'),
                     receipts=receipts, scoring='main_thread_from_durable_response',
                     solver_allocation=dict(node='moana-y4', gpus=4, cpus=16, mem_mib=57344))))


def load(fp):
    doc = build()
    if fp != doc['fingerprint']:
        raise ValueError('Recovery manifest ID or implementation differs')
    path = ROOT/fp/'manifest.json'
    if path.resolve() != path or read(path) != doc:
        raise ValueError('Recovery manifest differs')
    return doc
