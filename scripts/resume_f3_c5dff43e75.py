"""Resume the interrupted F3 run without changing its sealed implementation."""

from contextlib import contextmanager
import fcntl
from pathlib import Path
import sys

from experiments.linear_probe.common import read
from experiments.linear_probe.difficulty_f3_recovery import protocol, run, schedule


MANIFEST = 'c5dff43e75e3d7f4e181dd4f400cbfc1c40ed4a417cc87e72b95bfb47a100766'
ROOT = protocol.ROOT / MANIFEST
BATCH = Path(__file__).resolve().with_suffix('.sbatch')
REMAINING = {'ep1', 'probe1', 'analyze'}
original_lock = run.lock
original_command = schedule.command


@contextmanager
def worker_lock(path):
    if path != ROOT / 'approval':
        with original_lock(path):
            yield
        return
    # Wait for the short approval transaction. The worker's per-chunk lock
    # still fails fast on a duplicate writer.
    with path.with_suffix('.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def resume_command(doc, approval, task, parents):
    if task.key not in REMAINING:
        raise ValueError(f'Refusing to resubmit {task.key} for this recovery')
    if task.key == 'analyze' and any(ROOT.glob('analysis-*.json')):
        raise ValueError('Analysis output already exists; reconcile its Slurm receipt')
    argv = original_command(doc, approval, task, parents)
    if task.key == 'ep1':
        script_index = argv.index(str(protocol.HERE / 'cpu.sbatch'))
        argv[script_index:] = [
            '--mem=32G', '--time=16:00:00',
            f'--output={protocol.HERE.parents[2]}/logs/slurm-pab70b-f3-cpu-%j.log',
            str(BATCH), 'ep1',
        ]
    return argv


def main(mode):
    approval_path = ROOT / 'production-approval.json'
    if mode == 'ep1':
        run.lock = worker_lock
        sys.argv[1:] = ['test-predict', MANIFEST, '1', '--approval', str(approval_path)]
        return run.main()

    doc = protocol.load(MANIFEST)
    approval = run.gate(doc, approval_path)
    ledger = read(ROOT / 'submission.json')
    expected = {task.key for task in schedule.graph(approval['arms'])} - {'analyze'}
    if not expected.issubset(ledger['tasks']):
        raise ValueError('The original submission ledger is incomplete')
    schedule.command = resume_command
    return schedule.dispatch(doc, approval_path, approval, resume=True)


if __name__ == '__main__':
    if sys.argv[1:] not in (['dispatch'], ['ep1']):
        raise SystemExit('Usage: resume_f3_c5dff43e75.sbatch dispatch|ep1')
    raise SystemExit(main(sys.argv[1]))
