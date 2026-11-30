"""Capture Slurm memory-controller counters without changing the allocation."""
from contextlib import contextmanager
from pathlib import Path
import re
from threading import Event, Thread
import time

from experiment_state import atomic_save
from ..difficulty_f3_main import runtime


def sample():
    ram = runtime.ram()
    scope = ram.get('scope')
    if not scope:
        return ram
    root = Path('/sys/fs/cgroup')
    group = scope.lstrip('/')
    folder = root/group if (root/group/'memory.stat').exists() else root/'memory'/group
    files = {}
    # Read both the task and its job cgroup where available.
    for path in (folder, *folder.parents):
        if path in (root, root/'memory'):
            break
        for name in ('memory.stat', 'memory.events', 'memory.events.local', 'memory.current',
                     'memory.peak', 'memory.max', 'memory.swap.current', 'memory.swap.peak',
                     'memory.swap.max', 'memory.usage_in_bytes', 'memory.max_usage_in_bytes',
                     'memory.limit_in_bytes', 'memory.failcnt', 'memory.oom_control'):
            file = path/name
            try:
                files.setdefault(str(path), {})[name] = file.read_text().strip()
            except OSError:
                continue
        if path.name.startswith('job_'):
            break
    return dict(**ram, groups=files)


@contextmanager
def solver(doc, output, port, concurrency):
    before = sample()
    active = None
    stop = Event()
    snapshots = []
    path = output/'cgroup-memory.json'

    def watch():
        while not stop.wait(5):
            snapshots.append(dict(at=time.time(), **sample()))
            # Keep periodic evidence if Slurm kills the whole cgroup.
            if len(snapshots) % 6 == 0:
                atomic_save(path, dict(before=before, samples=snapshots))

    watcher = Thread(target=watch, name='cgroup-memory', daemon=True)
    watcher.start()
    try:
        with runtime.solver(doc, output, port, concurrency) as session:
            try:
                yield session
            finally:
                active = sample()
    finally:
        stop.set()
        watcher.join()
        atomic_save(path, dict(before=before, active=active, after=sample(), samples=snapshots))


def log_summary(path):
    lines = path.read_text(errors='replace').splitlines()
    kv = [float(x) for line in lines for x in re.findall(r'GPU KV cache usage: ([\d.]+)%', line)]
    return dict(kv_peak_pct=max(kv, default=None),
                preemption=[line for line in lines if re.search(r'preempted|preemption', line, re.I)],
                errors=[line for line in lines if re.search(
                    r'^ERROR|out of memory|timed out|HTTP/1\.1" [45]\d\d', line, re.I)])
