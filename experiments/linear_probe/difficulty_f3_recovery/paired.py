"""Apply the original historical handoff to verified recovery training journals."""
import argparse
import json
from pathlib import Path

from ..common import read, seal, verify
from ..difficulty_f3_main import protocol as original
from . import protocol


def run_analysis(*args, **kwargs):
    from ..difficulty_f3_paired.analyze import run_analysis as analyze_parent

    return analyze_parent(*args, **kwargs)


def analyze(doc, receipt, *, feature_8b=None):
    parent = original.load(doc['recovery']['source'])
    if receipt['manifest'] != parent['fingerprint']:
        raise ValueError('Handoff does not belong to the original cohort')
    report = run_analysis(parent, receipt, root=protocol.ROOT/doc['fingerprint'],
                          feature_8b=feature_8b)
    body = {k:v for k,v in report.items() if k not in ('manifest', 'fingerprint')}
    return seal(dict(**body, manifest=doc['fingerprint'], handoff_manifest=parent['fingerprint']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    parser.add_argument('receipt', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--feature-8b', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(protocol.ROOT.parent) or output.exists():
        parser.error('Use a fresh report path outside the runs tree')
    report = analyze(protocol.load(args.manifest), verify(read(args.receipt)), feature_8b=args.feature_8b)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
