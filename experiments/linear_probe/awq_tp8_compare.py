"""CPU-only comparison of the paired AWQ Capture archives."""
import argparse
import json
from pathlib import Path

import numpy as np

from .awq_tp8_smoke import HERE, save
from .common import file_hash, read, verify


def metrics(a, b):
    a, b = a.ravel(), b.ravel()
    delta = b - a
    absolute = np.abs(delta)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    return dict(mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(delta**2))),
                max_absolute_error=float(absolute.max()),
                cosine_similarity=float((a @ b) / (norm_a * norm_b)) if norm_a and norm_b else None,
                relative_l2_error=float(np.linalg.norm(delta) / norm_a) if norm_a else None,
                abs_error_quantiles=dict(zip(('p50', 'p90', 'p95', 'p99'),
                     np.quantile(absolute, (.5, .9, .95, .99)).tolist())),
                changed_values=int(np.count_nonzero(delta)), values=int(delta.size))


def compare():
    smoke = HERE / 'runs/awq_tp8_smoke/223092'
    report = read(smoke / 'comparison.json')
    journal = Path(report['baseline_journal'])
    baseline = verify(read(journal))
    stage = baseline['stage']
    old, new = stage['result'], report['capture']['result']
    if (baseline['identity']['problem'] != report['problem']
            or not report['problem'].endswith('/geometry/train/641')
            or stage['attempts'][-1]['job'] != '222840' or report['capture']['status'] != 'success'
            or any(old[k] != new[k] for k in ('steps', 'text', 'generated_ids', 'feature_positions',
                                             'prompt_ids_sha256', 'feature_definition'))):
        raise ValueError('Capture rows are not aligned')
    old_path = Path(old['features']['path'])
    new_path = smoke / 'features.npz'
    old_hash = file_hash(old_path)
    if old_hash != old['features']['sha256']:
        raise ValueError('Baseline archive checksum mismatch')
    a, b = [], []
    with np.load(old_path, allow_pickle=False) as left, np.load(new_path, allow_pickle=False) as right:
        if set(left.files) != set(right.files) or set(left.files) != set(map(str, range(33))):
            raise ValueError('Expected layers 0–32 in both archives')
        for layer in map(str, range(33)):
            x, y = left[layer], right[layer]
            if any(z.shape != (4, 8192) or z.dtype != np.float32 or not np.isfinite(z).all()
                   for z in (x, y)):
                raise ValueError(f'Invalid layer {layer}')
            a.append(x.astype(np.float64))
            b.append(y.astype(np.float64))
    a, b = np.stack(a), np.stack(b)
    return dict(problem=report['problem'], inputs=[
        dict(path=str(old_path), sha256=old_hash), dict(path=str(new_path), sha256=file_hash(new_path))],
        aggregate=metrics(a, b),
        steps={str(i+1): metrics(a[:, i], b[:, i]) for i in range(4)},
        layers={str(i): dict(metrics=metrics(x, y), steps={
            str(j+1): metrics(x[j], y[j]) for j in range(4)}) for i, (x, y) in enumerate(zip(a, b))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    save(parser.parse_args().output, compare())
