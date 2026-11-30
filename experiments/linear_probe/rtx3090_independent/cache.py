"""Job-local Outlines cache preflight. Never touch the shared default cache."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import subprocess
import sys


def check(path):
    from outlines.caching import get_cache

    path = Path(path).resolve()
    if Path(os.environ['OUTLINES_CACHE_DIR']).resolve() != path:
        raise ValueError('OUTLINES_CACHE_DIR differs from the requested job cache')
    path.mkdir(mode=0o700, exist_ok=False)
    fs = os.statvfs(path)
    free_bytes, free_inodes = fs.f_bavail * fs.f_frsize, fs.f_favail
    if free_bytes < 256 * 2**20 or free_inodes < 128:
        raise RuntimeError('Insufficient filesystem blocks or inodes for Outlines')
    quota = {'available': False}
    if shutil.which('quota'):
        try:
            result = subprocess.run(['quota', '-s'], capture_output=True, text=True, timeout=5)
            quota = dict(available=True, returncode=result.returncode,
                         stdout=result.stdout, stderr=result.stderr)
        except subprocess.TimeoutExpired:
            quota['error'] = 'quota query timed out'
    try:
        cache = get_cache()
    except Exception:
        get_cache.cache_clear()
        raise
    try:
        if Path(cache.directory).resolve() != path:
            raise RuntimeError('Installed Outlines ignored OUTLINES_CACHE_DIR')
        if not cache.set('pab-cache-preflight', b'x' * (2**20)) or cache.get('pab-cache-preflight') != b'x' * (2**20):
            raise RuntimeError('Outlines SQLite cache write/read failed')
        cache.delete('pab-cache-preflight')
    finally:
        cache.close()
        get_cache.cache_clear()
    return dict(path=str(path), free_bytes=free_bytes, free_inodes=free_inodes, quota=quota,
                versions={key:version(key) for key in ('vllm','outlines','diskcache')})


def runtime_preflight(root):
    """Check the same IPC and metrics primitives used by vLLM, before loading weights."""
    import zmq

    rpc = Path(tempfile.mkdtemp(prefix='pab3090-ipc.', dir='/dev/shm'))
    prometheus = root / 'prometheus'
    prometheus.mkdir(mode=0o700)
    # Test the longest vLLM suffix with a UUID-sized basename.
    socket_path = rpc / ('0' * 36 + '_output_socket')
    context = zmq.Context()
    sender, receiver = context.socket(zmq.PAIR), context.socket(zmq.PAIR)
    receiver.setsockopt(zmq.SNDTIMEO, 2000)
    try:
        endpoint = 'ipc://' + str(socket_path)
        sender.bind(endpoint)
        receiver.connect(endpoint)
        receiver.send(b'probe')
        if not sender.poll(2000) or sender.recv() != b'probe':
            raise RuntimeError('ZeroMQ IPC preflight failed')
    finally:
        receiver.close(linger=0)
        sender.close(linger=0)
        context.term()
        socket_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as probe:
        subprocess.run([sys.executable, '-B', '-c',
                        "from prometheus_client import Gauge; Gauge('pab_probe', 'preflight').set(1)"],
                       env={**os.environ, 'PROMETHEUS_MULTIPROC_DIR': probe}, check=True, timeout=15)
        if not any(Path(probe).glob('gauge_*.db')):
            raise RuntimeError('Prometheus multiprocess file preflight failed')
    return dict(rpc_base_path=str(rpc), prometheus_multiproc_dir=str(prometheus), tmpdir=str(root))


def prepare(jobdir, scratch=None):
    jobdir = Path(jobdir).resolve(strict=True)
    failures = []
    for base in dict.fromkeys(Path(p).resolve() for p in (scratch, '/tmp', jobdir) if p):
        try:
            root = Path(tempfile.mkdtemp(prefix=f'pab3090.{jobdir.name}.', dir=base))
            path = root / 'outlines'
            os.environ['TMPDIR'] = str(root)
            os.environ['OUTLINES_CACHE_DIR'] = str(path)
            receipt = check(path)
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            failures.append(dict(base=str(base), error=str(exc)))
            print(f'Outlines cache preflight at {base} failed: {exc}', file=sys.stderr, flush=True)
            continue
        receipt.update(runtime_preflight(root))
        with (jobdir / 'outlines-cache.json').open('x') as stream:
            json.dump(dict(**receipt, failed_candidates=failures), stream, indent=2)
        return receipt
    raise RuntimeError('No cache location passed the Outlines preflight')


RUNTIME_KEYS = dict(OUTLINES_CACHE_DIR='path', TMPDIR='tmpdir',
                    VLLM_RPC_BASE_PATH='rpc_base_path',
                    PROMETHEUS_MULTIPROC_DIR='prometheus_multiproc_dir')


def runtime_environment(jobdir):
    receipt = json.loads((Path(jobdir) / 'outlines-cache.json').read_text())
    values = {key: receipt[field] for key, field in RUNTIME_KEYS.items()}
    for key, value in values.items():
        if not Path(value).is_absolute() or not Path(value).is_dir():
            raise ValueError(f'Invalid runtime directory for {key}: {value}')
    return {**os.environ, **values}


def verify_runtime(jobdir):
    env = runtime_environment(jobdir)
    triton = Path(env['TRITON_CACHE_DIR'])
    triton.mkdir(mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=triton) as probe:
        probe.write(b'preflight')
        probe.flush()
    shm = os.statvfs('/dev/shm')
    if not shm.f_bavail or not shm.f_favail:
        raise RuntimeError('/dev/shm has no available blocks or inodes')
    child = subprocess.run(
        [sys.executable, '-B', '-c',
         'import json, os, sys, tempfile; '
         'print(json.dumps([tempfile.gettempdir(), {k: os.environ[k] for k in sys.argv[1:]}]))',
         *RUNTIME_KEYS], env=env, check=True, capture_output=True, text=True, timeout=15)
    actual_tmp, inherited = json.loads(child.stdout)
    if actual_tmp != env['TMPDIR'] or inherited != {k: env[k] for k in RUNTIME_KEYS}:
        raise RuntimeError('Runtime paths were not inherited by the child')
    with (Path(jobdir)/'runtime-preflight.json').open('x') as stream:
        json.dump(dict(paths=inherited, triton_cache=str(triton),
                       shm_free_bytes=shm.f_bavail * shm.f_frsize,
                       shm_free_inodes=shm.f_favail), stream, indent=2)
    return env


if __name__ == '__main__':
    command, jobdir, *argv = sys.argv[1:]
    if command == 'prepare' and not argv:
        receipt = prepare(jobdir, os.environ.get('SLURM_TMPDIR'))
        print(f'Outlines cache verified: {receipt["path"]}', flush=True)
    elif command == 'verify' and not argv:
        verify_runtime(jobdir)
        print('Runtime environment passed', flush=True)
    elif command == 'launch' and argv:
        env = runtime_environment(jobdir)
        evidence = json.loads((Path(jobdir)/'runtime-preflight.json').read_text())
        if evidence['paths'] != {key:env[key] for key in RUNTIME_KEYS} or (
                evidence['triton_cache'] != env['TRITON_CACHE_DIR']):
            raise RuntimeError('Runtime paths changed since preflight')
        env['PROMETHEUS_MULTIPROC_DIR'] = tempfile.mkdtemp(
            prefix='server-', dir=env['PROMETHEUS_MULTIPROC_DIR'])
        os.execve(argv[0], argv, env)
    else:
        raise SystemExit('Usage: cache {prepare|verify|launch} JOBDIR [COMMAND ...]')
