"""Run a frozen paired Teacher cohort through one A2000 server."""
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
from threading import Event, Thread
import time

from ..awq_tp8_smoke import save
from ..awq_tp8_teacher_smoke import finish_server, interrupted, prepare
from ..common import file_hash, read
from ..llama70b_awq_main_v1 import pipeline
from experiment_state import response_record
from .sources import PROFILE, PROFILE_PATH, awq, teacher_cases


def memory_ok(memory, gpu_count=8, limit_mib=None):
    limit_mib = PROFILE['whole_gpu_limit_mib'] if limit_mib is None else limit_mib
    peaks = memory['per_gpu_peak_used_mib']
    return (not memory.get('error') and memory['samples'] > 0 and len(peaks) == gpu_count
            and max(peaks.values()) <= limit_mib)


@contextmanager
def monitor(output, *, gpu_count=8, limit_mib=None):
    hardware = read(output / 'devices.json')
    if len({d['uuid'] for d in hardware}) != gpu_count:
        raise ValueError(f'Expected {gpu_count} GPU UUIDs')
    memory = dict(samples=0, per_gpu_peak_used_mib={}, sample_interval_seconds=1)
    stop = Event()
    worker = Thread(target=awq.base.sample_server_memory, args=(hardware, stop, memory), daemon=True)
    worker.start()
    try:
        yield memory
    finally:
        stop.set()
        worker.join()
        save(output / 'memory.json', dict(devices=hardware, memory=memory, passed=memory_ok(memory, gpu_count, limit_mib)))


def shared_memory_objects():
    owned = set()
    for path in Path('/dev/shm').iterdir():
        try:
            if path.lstat().st_uid == os.getuid():
                owned.add(path.name)
        except FileNotFoundError:
            continue
    return owned


def cleanup_pass(info):
    return (info['exit_before_shutdown'] is None
            and info['exit_after_shutdown'] == 0
            and info['shutdown_complete'] and not info.get('forced_shutdown')
            and not info['process_group_remaining'] and not info['new_owned_shared_memory'])


def group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


@contextmanager
def server_session(output, port, *, argv=None, model_name=None, gpu_count=8, limit_mib=None):
    from openai import OpenAI

    if argv is None:
        record, _ = prepare(port)
        argv = record['server_argv']
        model_name = record['request']['model']
    with socket.socket() as check:
        check.bind(('127.0.0.1', port))
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, interrupted)
    log = output / 'server.log'
    info = dict(argv=argv, outlines_cache_dir=os.environ.get('OUTLINES_CACHE_DIR'),
                tmpdir=os.environ.get('TMPDIR'), rpc_base_path=os.environ.get('VLLM_RPC_BASE_PATH'),
                prometheus_multiproc_dir=os.environ.get('PROMETHEUS_MULTIPROC_DIR'))
    with monitor(output, gpu_count=gpu_count, limit_mib=limit_mib), log.open('x') as stream, OpenAI(
            base_url=f'http://127.0.0.1:{port}/v1', api_key='DUMMY', max_retries=0, timeout=600) as client:
        started = time.monotonic()
        before = shared_memory_objects()
        server = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while time.monotonic() - started < 1800 and server.poll() is None:
                try:
                    names = [m.id for m in client.with_options(timeout=2).models.list().data]
                except Exception:
                    names = []
                if model_name in names:
                    break
                time.sleep(2)
            else:
                raise RuntimeError('Teacher server failed to become ready')
            info['startup_seconds'] = time.monotonic() - started
            yield client, server.pid
        finally:
            info['exit_before_shutdown'] = server.poll()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    info['forced_shutdown'] = True
                    finish_server(server)
            else:
                finish_server(server)
            info['exit_after_shutdown'] = server.returncode
            deadline = time.monotonic() + 5
            while group_alive(server.pid) and time.monotonic() < deadline:
                time.sleep(.1)
            info['process_group_remaining'] = group_alive(server.pid)
            info['new_owned_shared_memory'] = sorted(shared_memory_objects() - before)
            if info['process_group_remaining']:
                finish_server(server)
            info['wall_seconds'] = time.monotonic() - started
            info['weight_load_seconds'] = awq.model_load_from_log(log)
            lines = log.read_text(errors='replace').splitlines()
            info['shutdown_complete'] = any('Application shutdown complete' in line for line in lines)
            info['shutdown_warnings'] = [line for line in lines if re.search(
                r'has NOT been destroyed|leaked semaphore|leaked shared_memory|MQLLMEngine terminated', line)]
            info['cleanup_pass'] = cleanup_pass(info)
            save(output / 'server.json', info)


def length_probe(client, case):
    """Exercise a full-length decode on the same server with an isolated test prompt."""
    from transformers import AutoTokenizer
    from ..awq_tp8_smoke import CONFIG

    tok = AutoTokenizer.from_pretrained(CONFIG['snapshot'], local_files_only=True)
    payload = copy.deepcopy(case['request'])
    messages = payload['messages']
    original = messages[-1]['content']
    target = 6144
    count = lambda: len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    lo, hi = 0, target
    while lo < hi:
        mid = (lo+hi+1)//2
        messages[-1]['content'] = original + '\nSynthetic padding:' + ' zero'*mid
        if count() <= target:
            lo = mid
        else:
            hi = mid-1
    messages[-1]['content'] = original + '\nSynthetic padding:' + ' zero'*lo
    # A forced-length decode is a memory probe. Paired guided requests remain frozen.
    payload['extra_body'] = {'ignore_eos': True, 'min_tokens': payload['max_tokens']}
    started = time.monotonic()
    result = response_record(client.chat.completions.create(**payload), time.monotonic()-started)
    return dict(request=payload, local_prompt_tokens=count(), result=result,
                guided=False, comparison_eligible=False)


def qualification_failures(mode, results, memory, server, long_coverage):
    """Report independent gates so a successful API call cannot hide a label mismatch."""
    failures = []
    if len(results) != len(PROFILE[mode]):
        failures.append('incomplete_cohort')
    for result in results:
        problem = result['problem']
        if not result['parsed']:
            failures.append(f'parse_failure: {problem}: {result.get("error", "unknown error")}')
        elif not result['equal_credits']:
            failures.append(f'credit_mismatch: {problem}: {result["baseline_credits"]} '
                            f'-> {result["credits"]}, delta {result["credit_delta"]}')
    if not memory['passed']:
        failures.append('gpu_memory_check_failed: see memory.json')
    if server['exit_before_shutdown'] is not None:
        failures.append(f'unexpected_server_exit: {server["exit_before_shutdown"]}')
    if not server['shutdown_complete']:
        failures.append('server_shutdown_incomplete')
    if server.get('forced_shutdown'):
        failures.append('server_shutdown_forced')
    if server['shutdown_warnings']:
        failures.append('server_shutdown_warnings: see server.json')
    if mode == 'teacher_stability' and not long_coverage:
        failures.append('long_coverage_unmet: see length-probe.json')
    return failures


def validate(doc, output, mode, port):
    cases = teacher_cases(doc)
    results = []
    probe = None
    with server_session(output, port) as (client, _):
        for i, suffix in enumerate(PROFILE[mode], 1):
            case = cases[suffix]
            started = time.monotonic()
            result = dict(problem=case['problem'], baseline_journal=case['baseline_journal'],
                          baseline_sha256=case['baseline_sha256'], request=case['request'],
                          baseline=case['baseline'], baseline_credits=case['credits'],
                          parsed=False, equal_credits=False)
            try:
                response = client.chat.completions.create(**case['request'])
                actual = response_record(response, time.monotonic()-started)
                result['actual'] = actual
                credits = pipeline.score_response(actual, 'teacher', case['context'])['credits']
                result.update(parsed=True, credits=credits, equal_credits=credits == case['credits'],
                              equal_text=actual['content'] == case['baseline']['content'],
                              credit_delta=[a-b for a,b in zip(credits, case['credits'], strict=True)])
            except Exception as exc:
                result['error'] = f'{type(exc).__name__}: {exc}'
            result['wall_seconds'] = time.monotonic()-started
            save(output / f'case-{i:02}.json', result)
            results.append(result)
        if mode == 'teacher_stability':
            try:
                probe = length_probe(client, cases[PROFILE[mode][0]])
            except Exception as exc:
                probe = {'error': f'{type(exc).__name__}: {exc}'}
            save(output / 'length-probe.json', probe)
    memory = read(output / 'memory.json')
    server = read(output / 'server.json')
    usage = [r['actual']['usage'] for r in results if r.get('actual')]
    prompt = max((u['prompt_tokens'] for u in usage), default=0)
    completion = max((u['completion_tokens'] for u in usage), default=0)
    context = max((u['prompt_tokens']+u['completion_tokens'] for u in usage), default=0)
    stress_usage = (probe or {}).get('result', {}).get('usage', {})
    stress_prompt = stress_usage.get('prompt_tokens', 0)
    stress_completion = stress_usage.get('completion_tokens', 0)
    summary = dict(mode=mode, manifest=doc['fingerprint'], requests=len(results),
                   parse_rate=sum(r['parsed'] for r in results)/len(results),
                   credit_exact_rate=sum(r['equal_credits'] for r in results)/len(results),
                   max_prompt_tokens=prompt, max_completion_tokens=completion, max_context_tokens=context,
                   synthetic_stress_prompt_tokens=stress_prompt,
                   synthetic_stress_completion_tokens=stress_completion,
                   long_coverage=(stress_completion >= PROFILE['teacher_near_cap_tokens']
                                  and stress_prompt + stress_completion >= PROFILE['teacher_near_context_tokens']),
                   memory_pass=memory['passed'], shutdown_warnings=server['shutdown_warnings'])
    failures = qualification_failures(mode, results, memory, server, summary['long_coverage'])
    summary.update(passed=not failures, failure_reasons=failures,
                   profile_sha256=file_hash(PROFILE_PATH))
    summary_path = output / 'summary.json'
    save(summary_path, summary)
    verdict = 'PASS' if summary['passed'] else 'FAIL'
    print(f'{mode} {verdict}: parsed={summary["parse_rate"]:.1%}, '
          f'exact_credit={summary["credit_exact_rate"]:.1%}; {summary_path}', flush=True)
    for reason in failures:
        print(f'  {reason}', flush=True)
    return 0 if summary['passed'] else 3
