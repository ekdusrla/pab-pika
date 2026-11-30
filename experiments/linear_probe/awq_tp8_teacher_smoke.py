"""Compare one frozen AWQ Teacher request against its saved TP=4 response."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import signal
import socket
import subprocess
from threading import Event, Thread
import time

from .awq_tp8_smoke import CONFIG, preflight, require_preflight, save
from .common import file_hash, read, verify
from .llama70b_awq_main_v1 import cli, pipeline
from .llama70b_awq_pilot_v1 import pilot as awq
from experiment_state import response_record

PROBLEM = 'precalculus/train/363'


def prepare(port):
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    from vllm.utils import FlexibleArgumentParser

    manifest = verify(read(cli.MANIFEST))
    plan = manifest['plan']
    if (version('vllm') != CONFIG['vllm_version'] or
            plan['planner']['path'] != CONFIG['snapshot'] or
            EngineArgs(model=CONFIG['snapshot']).enable_prefix_caching is not False):
        raise ValueError('Unexpected Teacher model or runtime')
    if any(file_hash(Path(CONFIG['snapshot']) / name) != checksum
           for name, checksum in plan['planner']['files'].items()):
        raise ValueError('Frozen Teacher model metadata changed')
    row, = (r for r in manifest['splits']['train'] if r['id'].endswith('/' + PROBLEM))
    sources = manifest['reuse'][row['id']]
    capture = verify(read(sources['capture']))
    baseline = verify(read(sources['teacher']))
    if any(j['identity']['problem'] != row['id'] or j['stage']['status'] != 'success'
           for j in (capture, baseline)):
        raise ValueError('Unexpected pilot baseline')
    cap = capture['stage']['result']
    stage = baseline['stage']
    teacher = plan['config']['teacher']
    payload = awq.base.teacher_payload(row, cap, manifest, plan)
    expected = dict(max_tokens=teacher['max_tokens'], seed=plan['config']['seed'],
                    temperature=plan['config']['temperature'], top_p=plan['config']['top_p'])
    context = {'n_steps': len(cap['steps'])}
    if (payload != stage['request'] or any(payload[k] != v for k, v in expected.items())
            or pipeline.score_response(stage['result'], 'teacher', context) != stage['parsed']):
        raise ValueError('Baseline request or credits differ')
    tok = AutoTokenizer.from_pretrained(CONFIG['snapshot'], local_files_only=True)
    tokens = len(tok.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True))
    if tokens + payload['max_tokens'] > teacher['context'] or tokens != stage['result']['usage']['prompt_tokens']:
        raise ValueError('Teacher prompt length differs or exceeds context')
    config = {**plan['config'], 'teacher': {**teacher, 'tp': CONFIG['tensor_parallel_size']},
              'gpu_memory_utilization': CONFIG['gpu_memory_utilization']}
    argv = awq.planner_argv({**plan, 'config': config}, 'teacher', port)
    argv += ['--enforce-eager', '--disable-custom-all-reduce', '--swap-space', '0']
    parsed_args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv[3:])
    if parsed_args.tensor_parallel_size != 8 or parsed_args.max_model_len != teacher['context']:
        raise ValueError('Unexpected TP or server context')
    record = dict(problem=row['id'], manifest=manifest['fingerprint'],
                  baseline_journal=sources['teacher'], baseline_sha256=file_hash(sources['teacher']),
                  baseline=dict(result=stage['result'], parsed=stage['parsed']),
                  prompt_tokens=tokens, request=payload, server_argv=argv)
    return record, context


def finish_server(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=45)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def interrupted(_signum, _frame):
    raise SystemExit(143)


def run(output, port):
    from openai import OpenAI

    record, context = prepare(port)
    hardware = read(output / 'devices.json')
    uuids = {d['uuid'].removeprefix('GPU-') for d in hardware}
    if len(uuids) != CONFIG['tensor_parallel_size']:
        raise RuntimeError('GPU preflight did not identify eight unique devices')
    with socket.socket() as check:
        check.bind(('127.0.0.1', port))
    signal.signal(signal.SIGTERM, interrupted)
    stop = Event()
    memory = dict(samples=0, per_gpu_peak_used_mib={}, sample_interval_seconds=1)
    record.update(memory=memory, devices=hardware, status='error')
    started = time.monotonic()
    log = output / 'server.log'
    with log.open('x') as stream, OpenAI(base_url=f'http://127.0.0.1:{port}/v1',
                                        api_key='DUMMY', max_retries=0, timeout=600) as client:
        server = subprocess.Popen(record['server_argv'], stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        monitor = Thread(target=awq.base.sample_server_memory, args=(hardware, stop, memory), daemon=True)
        monitor.start()
        try:
            while time.monotonic() - started < 1800 and server.poll() is None:
                try:
                    names = [m.id for m in client.with_options(timeout=2).models.list().data]
                except Exception:
                    names = []
                if record['request']['model'] in names:
                    break
                time.sleep(2)
            else:
                raise RuntimeError('vLLM never became ready')
            record['startup_seconds'] = time.monotonic() - started
            began = time.monotonic()
            response = client.chat.completions.create(**record['request'])
            result = response_record(response, time.monotonic() - began)
            record['result'] = result
            parsed = pipeline.score_response(result, 'teacher', context)
            baseline = record['baseline']
            record.update(parsed=parsed, equal_text=result['content'] == baseline['result']['content'],
                          equal_credits=parsed['credits'] == baseline['parsed']['credits'],
                          credit_delta=[new - old for new, old in
                                        zip(parsed['credits'], baseline['parsed']['credits'], strict=True)])
            record['status'] = 'completed'
        except Exception as exc:
            record['error'] = dict(type=type(exc).__name__, message=str(exc))
            raise
        finally:
            record['wall_seconds'] = time.monotonic() - started
            finish_server(server)
            stop.set()
            monitor.join()
            record['weight_load_seconds_log_resolution'] = awq.model_load_from_log(log)
            peaks = memory['per_gpu_peak_used_mib']
            record['memory_pass'] = (not memory.get('error') and memory['samples'] > 0
                                     and len(peaks) == len(uuids) and max(peaks.values()) <= 11*1024)
            save(output / 'comparison.json', record)
    return 0 if record['memory_pass'] and record['equal_credits'] else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'preflight', 'run'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if args.phase == 'check':
        record, _ = prepare(args.port)
        print(record['problem'], record['prompt_tokens'], record['baseline']['parsed'], record['server_argv'])
        return 0
    if args.phase == 'preflight':
        preflight(args.output)
        return 0
    require_preflight(args.output)
    return run(args.output, args.port)


if __name__ == '__main__':
    raise SystemExit(main())
