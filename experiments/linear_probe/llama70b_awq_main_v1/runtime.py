"""Production backends using the frozen AutoAWQ and local vLLM settings."""
from importlib.metadata import version
from pathlib import Path
import os
import subprocess
from threading import Event, Thread
import time

from ..common import decomp_messages, digest, file_hash, seal
from ..llama70b_awq_pilot_v1 import pilot as awq
from ..safety import guarded_generate
from experiment_state import atomic_save, response_record
from math_answer_eval import evaluator_info
from .pipeline import TimedClient, score_response


class GPU:
    def __init__(self, path, manifest, port):
        self.path = path
        self.plan = manifest['plan']
        self.warmup = manifest['benchmarks'][0]
        self.port = port

    def capture(self, requests, layers, enabled):
        if not requests:
            return
        started = time.perf_counter()
        model, tok, guard, info = awq.capture_model(self.path, self.plan)
        startup = time.perf_counter() - started
        config = self.plan['config']

        def generate(row):
            return guarded_generate(model, tok, decomp_messages(row), guard, layers,
                seed=config['seed'], max_new_tokens=config['capture_max_tokens'],
                hidden_size=config['hidden_size'], capture=enabled)

        warm = generate(self.warmup)
        atomic_save(self.path / f'capture-warmup-{time.time_ns()}.json', seal(dict(
            model_startup_seconds=startup, weight_load_seconds=info['weight_load_seconds'],
            hidden_enabled=enabled, warmup_seconds=warm['generation_and_feature_wall_seconds'],
            warmup_status=warm['status'], warmup_error=warm['error'],
            warmup_prompt_tokens=warm['prompt_tokens'], warmup_completion_tokens=warm['completion_tokens'])))
        if warm['stop_required']:
            raise RuntimeError('Capture warmup hit a safety stop')

        for j, row in requests:
            if enabled:
                # Preserve the qualified hidden-state implementation and its memory guards.
                started = time.perf_counter()
                try:
                    awq.capture_one(row, j, self.plan, model, tok, guard, layers)
                finally:
                    j.record['stage']['last_capture_wall_seconds'] = time.perf_counter() - started
                    j.save()
                continue
            s = j.record['stage']
            request = decomp_messages(row)
            if s.get('request', request) != request:
                raise ValueError('Capture-off request changed')
            for prior in s['attempts']:
                if prior['status'] == 'in_flight':
                    prior.update(status='interrupted', cost_unknown=True)
            attempt = dict(status='in_flight', job=os.environ['SLURM_JOB_ID'])
            s['attempts'].append(attempt)
            s.update(request=request, status='running')
            j.save()
            began = time.perf_counter()
            outcome = generate(row)
            cap = outcome.pop('result')
            usage = cap['usage'] if cap else dict(prompt_tokens=outcome['prompt_tokens'],
                completion_tokens=outcome['completion_tokens'],
                latency_seconds=outcome['diagnostics'].get('generation_seconds'))
            attempt.update(outcome, usage=usage, wall_seconds=time.perf_counter() - began)
            s['status'] = 'error'
            if cap:
                cap['steps_fingerprint'] = digest(cap['steps'])
                s.update(status='success', result=cap)
            j.save()
            if outcome['stop_required']:
                raise RuntimeError('Capture-off safety stop')

    def api(self, role, requests):
        if not requests:
            return
        import socket
        from openai import OpenAI
        from transformers import AutoTokenizer
        from vllm.engine.arg_utils import EngineArgs

        config = self.plan['config']
        identity = self.plan['planner' if role == 'teacher' else 'solver']
        if version('vllm') != config['vllm'] or (
                role == 'solver' and (evaluator_info('original') != self.plan['evaluator'] or
                any(version(k) != v for k, v in self.plan['solver_packages'].items()))):
            raise ValueError('Frozen vLLM/Solver runtime differs')
        if EngineArgs(model=identity['path']).enable_prefix_caching is not False:
            raise ValueError('Require prefix caching off')
        tok = AutoTokenizer.from_pretrained(identity['path'], local_files_only=True)
        for j, payload, _ in requests:
            if j.record['stage'].get('request', payload) != payload:
                raise ValueError('Frozen request changed during resume')
            count = len(tok.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True))
            if count + payload['max_tokens'] > config[role]['context']:
                raise ValueError(f'Prompt exceeds frozen context: {j.identity}')
        outstanding = []
        for j, payload, row in requests:
            if j.record['stage']['status'] == 'response_received':
                j.api(payload, None, lambda r: score_response(r, role, row))
            else:
                outstanding.append((j, payload, row))
        if not outstanding:
            return
        devices = awq.base.check_gpus(config[role]['tp'])
        argv_for = awq.planner_argv if role == 'teacher' else awq.base.server_argv
        argv = argv_for(self.plan, role, self.port)
        with socket.socket() as port_check:
            port_check.bind(('127.0.0.1', self.port))
        log = self.path / f'{role}-{os.environ["SLURM_JOB_ID"]}-{time.time_ns()}.log'
        memory = dict(samples=0, per_gpu_peak_used_mib={}, sample_interval_seconds=1)
        record = dict(role=role, argv=argv, devices=devices, memory=memory)
        with log.open('x') as stream, OpenAI(base_url=f'http://127.0.0.1:{self.port}/v1',
                                           api_key='DUMMY', max_retries=0, timeout=600) as client:
            started = time.perf_counter()
            server = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT)
            stop = Event()
            worker = Thread(target=awq.base.sample_server_memory, args=(devices, stop, memory), daemon=True)
            worker.start()
            try:
                for _ in range(360):
                    if server.poll() is not None:
                        raise RuntimeError(f'Server exited during startup: {log}')
                    try:
                        names = [m.id for m in client.with_options(timeout=2).models.list().data]
                    except Exception:
                        names = []
                    if identity['model'] in names:
                        break
                    if time.perf_counter() - started >= 1800:
                        raise RuntimeError(f'Server readiness timed out: {log}')
                    time.sleep(5)
                else:
                    raise RuntimeError(f'Server readiness timed out: {log}')
                record['startup_seconds'] = time.perf_counter() - started
                began = time.perf_counter()
                try:
                    warmup = client.chat.completions.create(model=identity['model'],
                        messages=[dict(role='user', content='Compute 2 + 2. Output the number.')],
                        max_tokens=32, temperature=config['temperature'], top_p=config['top_p'], seed=config['seed'])
                    record['warmup'] = response_record(warmup, time.perf_counter() - began)
                finally:
                    record['warmup_wall_seconds'] = time.perf_counter() - began
                for j, payload, row in outstanding:
                    j.record['server_log'] = str(log)
                    j.api(payload, TimedClient(client, j.record), lambda r: score_response(r, role, row), server.pid)
            finally:
                stop.set()
                server.terminate()
                try:
                    server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                worker.join()
                record['weight_load_seconds_log_resolution'] = awq.model_load_from_log(log)
                record['log_sha256'] = file_hash(log)
                atomic_save(log.with_suffix('.json'), seal(record))
