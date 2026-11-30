"""Shared phase orchestration. Backends are injected so CPU tests exercise the real journals."""
from contextlib import contextmanager
from pathlib import Path
import os
import time

from ..common import FEATURE, LEVEL_WORDS, allocate_words, digest, read, seal, verify
from ..learning import predict
from ..llama70b_awq_pilot_v1 import pilot as awq
from ..solver_y3_500_v1.runner import Journal, solver_payload
from experiment_state import atomic_save, attempt_cost, lock
from .data import CHUNK_SIZE, TARGETS

ARMS = awq.base.ARMS
PHASES = ('capture', 'teacher', 'predict', 'solver')
BOOT_ID = Path('/proc/sys/kernel/random/boot_id')


def boot_id():
    return BOOT_ID.read_text().strip()


def journal(path, manifest, row, stage):
    directory = path / stage
    if directory.resolve() != directory:
        raise ValueError('Journal path redirects outside the run')
    return Journal(directory, dict(run=manifest['fingerprint'], scope=str(path),
                                   problem=row['id'], stage=stage))


def solver_stage(arm):
    return 'solver_teacher' if arm == 'teacher' else arm


def training_journal(path, manifest, row, name):
    old = manifest['reuse'].get(row['id'])
    if old:
        saved = verify(read(old[name]))
        if saved['identity']['problem'] != row['id'] or saved['identity']['stage'] != name:
            raise ValueError('Wrong reused journal')
        return saved['stage']
    return journal(path, manifest, row, name).record['stage']


def pending(j, retry_failed):
    status = awq.base.status(j)
    if status == 'success':
        return False
    # A process may die after writing the in-flight checkpoint; only an explicit
    # retry repeats an API call whose delivery cannot be verified.
    if status not in ('pending', 'response_received') and not retry_failed:
        return False
    return True


def rows_for(manifest, cohort, chunk):
    groups = manifest['splits']
    rows = ([r for role in TARGETS for r in groups[role] if r['id'] not in manifest['reuse']]
            if cohort == 'training' else groups['test'])
    lo = (chunk - 1) * CHUNK_SIZE
    rows = rows[lo:lo + CHUNK_SIZE]
    if chunk < 1 or not rows:
        raise ValueError('Chunk outside cohort')
    return rows


def solver_requests(path, manifest, rows, positions, arms=ARMS, capture_mode='capture'):
    plan = manifest['plan']
    for index, row in enumerate(rows):
        cap = journal(path, manifest, row, capture_mode).record['stage']
        t = journal(path, manifest, row, 'teacher').record['stage']
        p = journal(path, manifest, row, 'predict').record['stage']
        offset = (row.get('source_index', index)) % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            if arm not in arms:
                continue
            if arm != 'vanilla' and (cap['status'] != 'success'
                    or (arm == 'teacher' and t['status'] != 'success')
                    or (arm == 'ridge' and p['status'] != 'success')):
                continue
            steps = [] if arm == 'vanilla' else cap['result']['steps']
            steps_sha = digest(steps)
            if arm == 'ridge' and p['steps_fingerprint'] != steps_sha:
                raise ValueError('Ridge/Planner steps differ')
            if arm == 'teacher' and t['request'] != awq.base.teacher_payload(row, cap['result'], manifest, plan):
                raise ValueError('Teacher/Planner steps differ')
            total = LEVEL_WORDS[row['level']] if steps else None
            credits = awq.base.credits_for(len(steps), arm, positions, t.get('parsed', {}).get('credits'),
                         p.get('result', {}).get('credits')) if steps else None
            budgets = allocate_words(credits, total, 'constant') if steps else []
            j = journal(path, manifest, row, solver_stage(arm))
            allocation = dict(credits=credits, words=budgets, total_words=total, steps_sha=steps_sha)
            if j.record.get('allocation', allocation) != allocation:
                raise ValueError('Frozen Solver budget changed')
            j.record['allocation'] = allocation
            yield j, solver_payload(row, steps, arm, budgets, plan['config']['seed']), row


def scoped_path(root, manifest, cohort, chunk):
    return root / manifest['fingerprint'] / cohort / f'{chunk:02d}'


def run_phase(path, manifest, rows, phase, backend, *, training=False, model=None,
              retry_failed=False, capture_mode='capture', arms=ARMS):
    """One phase, atomically resumable per logical request, under a chunk lock."""
    if path.resolve() != path:
        raise ValueError('Chunk redirects through a symlink')
    with lock(path / 'writer'):
        summary = execute(path, manifest, rows, phase, backend, training, model, retry_failed,
                          capture_mode, arms)
        name = f'{capture_mode if phase == "capture" else phase}-checkpoint.json'
        atomic_save(path / name, seal(summary))
    return summary


def execute(path, manifest, rows, phase, backend, training, model, retry_failed, capture_mode, arms):
    plan = manifest['plan']
    if phase == 'capture':
        selected = list(range(plan['config']['selection_max_layer'] + 1)) if training else [model['layer']]
        backend.capture([(journal(path, manifest, r, capture_mode), r) for r in rows
                        if pending(journal(path, manifest, r, capture_mode), retry_failed)],
                        selected, capture_mode == 'capture')
        expected = [(r, capture_mode) for r in rows]
    elif phase == 'predict':
        for row in rows:
            j = journal(path, manifest, row, 'predict')
            cap = journal(path, manifest, row, capture_mode)
            if pending(j, retry_failed) and awq.base.status(cap) == 'success':
                result = awq.base.result(cap)
                if result['feature_definition'] != FEATURE or result['steps_fingerprint'] != digest(result['steps']):
                    raise ValueError('Incompatible or changed capture steps')
                started = time.perf_counter()
                prediction = predict(model['pipeline'], {'capture': result}, model['layer'])
                j.record['stage'].update(status='success', result=prediction,
                    steps_fingerprint=result['steps_fingerprint'], model_sha256=model['sha256'],
                    model_load_seconds=model.get('model_load_seconds'),
                    wall_seconds=time.perf_counter() - started)
                j.save()
        expected = [(r, 'predict') for r in rows]
    elif phase == 'teacher':
        requests = []
        for r in rows:
            cap = journal(path, manifest, r, capture_mode)
            t = journal(path, manifest, r, 'teacher')
            if awq.base.status(cap) == 'success' and pending(t, retry_failed):
                result = awq.base.result(cap)
                requests.append((t, awq.base.teacher_payload(r, result, manifest, plan),
                                 {'n_steps': len(result['steps'])}))
        backend.api('teacher', requests)
        expected = [(r, 'teacher') for r in rows]
    elif phase == 'solver':
        for row in rows:
            prediction = journal(path, manifest, row, 'predict').record['stage']
            if prediction['status'] == 'success' and prediction['model_sha256'] != model['sha256']:
                raise ValueError('Ridge prediction belongs to another model')
        requests = list(solver_requests(path, manifest, rows, model['positions'], arms, capture_mode))
        backend.api('solver', [(j, payload, r) for j, payload, r in requests if pending(j, retry_failed)])
        expected = [(r, solver_stage(arm)) for r in rows for arm in arms]
    else:
        raise ValueError(f'Unknown phase: {phase}')
    states = [(r['id'], name, journal(path, manifest, r, name).record['stage']['status'])
              for r, name in expected]
    return dict(manifest=manifest['fingerprint'], phase=phase, expected=len(expected), states=states,
                complete=all(state == 'success' for _, _, state in states))


def answer_scores(response, row):
    from ..solver_y3_500_v1.evaluator import rescue
    from math_answer_eval import evaluate_answer
    import re

    content, finish = response['content'], response['finish_reason']
    official = evaluate_answer(content, row['answer'], finish, 'success', mode='original')
    sensitivity = rescue(official, content, row['answer'], finish, 'success')
    # Narrow format-only repair: a final boxed scalar with one surplus opening brace.
    final = content.rsplit('</think>', 1)[-1]
    repaired, count = re.subn(r'(\\boxed\{)\{([-+]?\d+(?:\.\d+)?)\}(?!\})', r'\1\2}', final)
    if (finish == 'stop' and official['status'] != 'correct' and count == 1
            and final.count(r'\boxed') == 1):
        candidate = evaluate_answer(repaired, row['answer'], finish, 'success', mode='original')
        if candidate['status'] == 'correct':
            sensitivity = {**candidate, 'reason': 'single_surplus_open_brace_in_final_boxed_scalar'}
    return {'answer_evaluation': official, 'format_sensitivity': sensitivity}


def score_response(result, role, row):
    parsed = awq.base.validate(result, role, row)
    if role == 'solver':
        parsed.update(answer_scores(result, row))
        content = result['content']
        reasoning = result.get('reasoning_content')
        if reasoning is None and '</think>' in content:
            reasoning, content = content.split('</think>', 1)
        parsed['words'] = dict(reasoning=None if reasoning is None else len(reasoning.split()),
                               final=len(content.split()),
                               total=len(result['content'].split()) +
                               (len(result['reasoning_content'].split()) if result.get('reasoning_content') else 0))
    return parsed


class TimedClient:
    """Observe the local API return on the same monotonic clock as the E2E launcher."""
    def __init__(self, client, record):
        self.client = client
        self.record = record
        self.chat = self
        self.completions = self

    def create(self, **payload):
        response = self.client.chat.completions.create(**payload)
        arrival = time.monotonic_ns()
        self.record['response_clock'] = dict(boot_id=boot_id(), monotonic_ns=arrival)
        return response


def collect(path, manifest, rows):
    for row in rows:
        for arm in ARMS:
            j = journal(path, manifest, row, solver_stage(arm))
            s = j.record['stage']
            names = ([] if arm == 'vanilla' else ['capture', 'teacher'] if arm == 'teacher' else ['capture'])
            parents = {name: journal(path, manifest, row, name).record['stage'] for name in names}
            state = s['status']
            if state == 'pending' and (any(p['status'] != 'success' for p in parents.values())
                    or arm == 'ridge' and awq.base.status(journal(path, manifest, row, 'predict')) != 'success'):
                state = 'blocked'
            yield dict(id=row['id'], arm=arm, status=state, score=s.get('parsed'),
                       allocation=j.record.get('allocation'), solver=s.get('result', {}).get('usage'),
                       stage_usage={name: v.get('result', {}).get('usage') for name, v in parents.items()},
                       attempts=attempt_cost([s]), attributed_attempts=attempt_cost([s, *parents.values()]),
                       end_to_end_seconds=None)
