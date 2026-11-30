"""3090 adapter for the independent experiment runner."""
from pathlib import Path
import fcntl

import numpy as np

from ..a2000_independent import run
from ..a2000_independent.qualification import capture_repeat_comparison
from ..a2000_validation.sources import awq
from ..common import file_hash, project_credits, read, seal, verify
from experiment_state import atomic_save
from .bench import ROOT, VRAM_MIB, allocation_job, capture_cases, profile, require_cache, require_preflight


def experiment():
    doc = profile()
    from ..a2000_validation.sources import manifest

    return seal(dict(profile=doc['profile'], qualification_profile=doc['fingerprint'],
                     plan=doc['plan'], splits=doc['splits'], seed=doc['seed'], reuse={},
                     benchmarks=manifest()['benchmarks']))


class Backend(run.Backend):
    gpu_count = 4
    memory_limit = VRAM_MIB
    retry_budget = (43, 44, 45, 46)
    retry_new_rows = True

    def api(self, role, requests):
        if not requests:
            return
        require_cache(self.output)
        # Cleanup measures user-owned /dev/shm globally on y3. Keep API sessions
        # mutually exclusive while allowing Capture to use another GPU set.
        with (ROOT/'y3-api-session.lock').open('a') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            return super().api(role, requests)

    def load_capture(self):
        model, tok, guard, _ = awq.capture_model(self.output, self.doc['plan'])
        return model, tok, guard


def capture_evidence(job):
    source = ROOT/'jobs'/job
    output = source/'capture'
    doc = profile()
    if verify(read(source/'profile.json')) != doc:
        raise ValueError('Capture qualification profile differs')
    summary = verify(read(output/'summary.json'))
    if (summary['role'], summary['mode'], summary['profile'], summary['passed']) != (
            'capture','qualify',doc['fingerprint'],True) or not read(output/'memory.json')['passed']:
        raise ValueError('3090 Capture qualification failed')
    result = []
    expected = capture_cases(doc)
    if [c['problem'] for c in summary['cases']] != [r['id'] for r,_,_ in expected]:
        raise ValueError('Unexpected 3090 Capture cohort')
    for i,(row, baseline, _) in enumerate(expected, 1):
        captures = [read(output/f'pair-{i}-{r}.json') for r in (1,2)]
        if any(x['problem'] != row['id'] or not x['features_valid'] or
               x['capture']['prompt_ids_sha256'] != baseline['capture']['prompt_ids_sha256']
               for x in captures):
            raise ValueError('Capture fixture provenance differs')
        for j, capture in enumerate(captures,1):
            if capture['feature_archive'] != f'pair-{i}-{j}.npz':
                raise ValueError('Unexpected Capture archive path')
        comparison = capture_repeat_comparison(*captures, output)
        if not comparison['passed'] or not summary['cases'][i-1]['internal']['passed']:
            raise ValueError('Capture evidence changed')
        result.append((row['id'], [output/x['feature_archive'] for x in captures]))
    return result


def require_pass(doc, jobs):
    if not jobs or len(jobs)!=3 or any(not j.isdecimal() for j in jobs):
        raise ValueError('Use --qualified CAPTURE_JOB TEACHER_JOB SOLVER_JOB')
    capture_evidence(jobs[0])
    for role, job in zip(('teacher','solver'),jobs[1:],strict=True):
        root = ROOT/'jobs'/job
        folder = root/role
        summary = verify(read(folder/'summary.json'))
        if (summary['role'], summary['mode'], summary['profile'], summary['passed']) != (
                role, 'qualify', doc['qualification_profile'], True):
            raise ValueError(f'3090 {role} qualification failed')
        receipt = read(root/'outlines-cache.json')
        server = read(folder/'server.json')
        for path, checksum in ((root/'outlines-cache.json',summary['cache_preflight_sha256']),
                               (folder/'server.json',summary['server_sha256']),
                               (folder/'memory.json',summary['memory_sha256'])):
            if file_hash(path) != checksum:
                raise ValueError(f'Qualification receipt changed: {path}')
        if (not server['cleanup_pass'] or not read(folder/'memory.json')['passed']
                or server['outlines_cache_dir'] != receipt['path']
                or any(server[k] != receipt[k] for k in
                       ('tmpdir', 'rpc_base_path'))
                or str(Path(server['prometheus_multiproc_dir']).parent) != receipt['prometheus_multiproc_dir']):
            raise ValueError('Server cleanup, memory or cache receipt failed')
        responses = {f.name:file_hash(f) for f in folder.glob('response-*.json')}
        if len(responses) != (12 if role=='teacher' else 1) or responses != summary['responses_sha256']:
            raise ValueError('Qualification responses changed')


def probe_stability(doc, job, model, *, run=False):
    evidence = capture_evidence(job)
    binding = dict(manifest=doc['fingerprint'], model_sha256=model['sha256'], capture_job=job,
                   capture_sha256={str(p):file_hash(p) for _,paths in evidence for p in paths})
    path = ROOT/doc['fingerprint']/'fit'/f'probe-stability-{job}-{model["sha256"]}.json'
    if run:
        cases = []
        for problem, paths in evidence:
            predictions = []
            for p in paths:
                with np.load(p,allow_pickle=False) as z:
                    predictions.append(project_credits(model['pipeline'].predict(z[str(model['layer'])])))
            cases.append(dict(problem=problem,predictions=predictions,
                              equal_credits=predictions[0]['credits']==predictions[1]['credits']))
        atomic_save(path,seal(dict(**binding,cases=cases,passed=all(c['equal_credits'] for c in cases))))
    record = verify(read(path))
    if not record['passed'] or any(record[k]!=v for k,v in binding.items()):
        raise ValueError('3090 Probe Credit stability is blocked')
    return path


if __name__ == '__main__':
    import sys

    raise SystemExit(run.main(sys.modules[__name__]))
