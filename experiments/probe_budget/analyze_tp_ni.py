#!/usr/bin/env python3
"""TravelPlanner / NaturalInstructions: vanilla vs PaB vs probe (run on a compute node, CPU only).

Same cost definitions as analyze_v2.py (MATH-500):
  planning  = LLaMA call1 (+ call2 attempts for PaB; + probe for probe), from data_v2/<ds>_plan records
  reasoning = QwQ-32B request, from the run_inf results file
  FLOPs per sequence (T = prompt + output tokens) ~= 2*N*T + L*d_attn*T^2  (forward, KV-cached)
Scores:
  TravelPlanner  hard-constraint pass rate (P-and-B's metric; = eval_detail 'hard_pass' = 'pab_score'),
                 plus commonsense and final (official) pass rates, from *_posteval.json
  NaturalInstructions  ROUGE-L (0-100) per item, from the results file (instruction_results/ holds
                 the files rebuilt with float scores, see score_note in their header)
Truncated = reasoning output reached max_tokens (8192).
Usage: python experiments/probe_budget/analyze_tp_ni.py   (from the repo root; reads the committed files)
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from analyze_v2 import LLAMA, QWQ, flops

HERE = Path(__file__).resolve().parent
MAX_TOKENS = 8192
LOOP = re.compile(r'(<think>\s*){5,}|(</think>\s*){5,}')   # degenerate repeated think tags
DATASETS = {
    'travelplanner': dict(
        plan=HERE / 'data_v2' / 'travel_plan', res=HERE / 'travelplanner_results', posteval=True,
        runs={'vanilla': 'vanilla_travelplanner_results_tp_qwq32b_v3',
              'pab': 'planned_local_weighted_travelplanner_results_pab_tp_qwq32b_v3',
              'probe': 'planned_local_weighted_travelplanner_results_probe_tp_qwq32b_v3'}),
    'instruction': dict(
        plan=HERE / 'data_v2' / 'instruction_plan', res=HERE / 'instruction_results', posteval=False,
        runs={'vanilla': 'vanilla_instruction_results_ni_qwq32b_v3',
              'pab': 'planned_local_weighted_instruction_results_pab_ni_qwq32b_v3',
              'probe': 'planned_local_weighted_instruction_results_probe_ni_qwq32b_v3'}),
}


def sign_test(a, b):
    """two-sided exact binomial p for a 'wins' vs b 'wins' (ties dropped)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load_plan(d):
    plan = {}
    for p in sorted(d.glob('records_shard*.jsonl')):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                assert int(r['id']) not in plan, f'duplicate id {r["id"]}'
                plan[int(r['id'])] = r
    return plan


def planning_cost(name, r):
    """(input tokens, output tokens, FLOPs, seconds) of one item's planning for this method."""
    if name == 'vanilla':
        return 0, 0, 0.0, 0.0
    c1 = r['call1']
    tin, tout, fl = c1['input_tokens'], c1['output_tokens'], flops(LLAMA, c1['input_tokens'], c1['output_tokens'])
    if name == 'pab':
        for a in r['call2_attempts']:
            tin += a['input_tokens']; tout += a['output_tokens']; fl += flops(LLAMA, a['input_tokens'], a['output_tokens'])
    else:  # probe: Ridge F3 = one 8192-d dot product per step
        fl += 2 * 8192 * len(r['steps'])
    return tin, tout, fl, r['planning_seconds'][name]


def score_of(ds, row):
    if ds == 'instruction':
        return float(row['score']) * 100
    try:
        det = json.loads(row['explanation'])
    except (json.JSONDecodeError, TypeError):   # PARSE_FAIL / EVAL_ERROR -> all 0
        det = {}
    return {k: 100.0 * det.get(k, 0) for k in ('hard_pass', 'commonsense_pass', 'final_pass')}


def main():
    out = {}
    for ds, cfg in DATASETS.items():
        plan = load_plan(cfg['plan'])
        print(f'\n## {ds}  (planning records: {len(plan)})')
        rows, per_item = [], {}
        for name, stem in cfg['runs'].items():
            f = cfg['res'] / (stem + ('_posteval.json' if cfg['posteval'] else '.json'))
            data = json.loads(f.read_text())
            head, res = data[0], data[1:]
            ok = [r for r in res if r.get('completion_tokens') is not None]
            sc = [score_of(ds, r) for r in res]
            pc = [planning_cost(name, plan[int(r['id'])]) for r in ok]
            q_in = np.array([r['prompt_tokens'] for r in ok]); q_out = np.array([r['completion_tokens'] for r in ok])
            q_fl = np.array([flops(QWQ, r['prompt_tokens'], r['completion_tokens']) for r in ok])
            q_sec = np.array([r['reasoning_seconds'] for r in ok if r.get('reasoning_seconds') is not None])
            p_in, p_out, p_fl, p_sec = (np.array([c[i] for c in pc]) for i in range(4))
            row = {'method': name, 'n': len(res), 'failed': len(res) - len(ok),
                   'plan_in': p_in.mean(), 'plan_out': p_out.mean(),
                   'reason_in': q_in.mean(), 'reason_out': q_out.mean(),
                   'gen_tokens': p_out.mean() + q_out.mean(),
                   'plan_TFLOPs': p_fl.mean() / 1e12, 'reason_TFLOPs': q_fl.mean() / 1e12,
                   'total_TFLOPs': (p_fl.mean() + q_fl.mean()) / 1e12,
                   'plan_s': p_sec.mean(), 'reason_s': q_sec.mean() if len(q_sec) else None,
                   'n_truncated': int((q_out >= MAX_TOKENS).sum()),
                   'run_wall_s': head.get('run_wall_seconds_this_invocation')}
            lv = {int(r['id']): plan[int(r['id'])]['level'] for r in res}
            if ds == 'travelplanner':
                for k in ('hard_pass', 'commonsense_pass', 'final_pass'):
                    row[k] = float(np.mean([s[k] for s in sc]))
                row['parse_fail'] = sum(str(r['explanation']).startswith('PARSE_FAIL') for r in res)
                row['eval_error'] = sum(str(r['explanation']).startswith('EVAL_ERROR') for r in res)
                main_sc = {int(r['id']): s['hard_pass'] for r, s in zip(res, sc)}
            else:
                row['rougeL'] = float(np.mean(sc))
                row['exact_1'] = sum(s >= 100 - 1e-9 for s in sc)
                row['zero'] = sum(s <= 1e-9 for s in sc)
                row['think_loop'] = sum(bool(LOOP.search(r['prediction'] or '')) for r in res)
                main_sc = {int(r['id']): s for r, s in zip(res, sc)}
            row['E3'] = (np.mean(list(main_sc.values())) ** 2) / q_out.mean()
            row['by_level'] = {L: round(float(np.mean([main_sc[i] for i in main_sc if lv[i] == L])), 1)
                               for L in sorted(set(lv.values()))}
            rows.append(row); per_item[name] = main_sc
        key = 'hard_pass' if ds == 'travelplanner' else 'rougeL'
        print(f'| method | {key} | plan in | plan out | reason in | reason out | plan TFLOPs | reason TFLOPs | '
              f'total TFLOPs | plan s | reason s | truncated | failed |')
        print('|' + '---|' * 13)
        for r in rows:
            print(f"| {r['method']} | {r[key]:.2f} | {r['plan_in']:.0f} | {r['plan_out']:.0f} | {r['reason_in']:.0f} | "
                  f"{r['reason_out']:.0f} | {r['plan_TFLOPs']:.2f} | {r['reason_TFLOPs']:.1f} | {r['total_TFLOPs']:.1f} | "
                  f"{r['plan_s']:.2f} | {r['reason_s']:.1f} | {r['n_truncated']} | {r['failed']} |")
        extra = (('commonsense_pass', 'final_pass', 'parse_fail', 'eval_error') if ds == 'travelplanner'
                 else ('exact_1', 'zero', 'think_loop'))
        for r in rows:
            print(r['method'], {k: (round(r[k], 2) if isinstance(r[k], float) else r[k]) for k in extra},
                  'E3', round(r['E3'], 3), 'by level', r['by_level'])
        pairs = []
        for a, b in (('pab', 'probe'), ('vanilla', 'pab'), ('vanilla', 'probe')):
            wa = sum(per_item[a][i] > per_item[b][i] + 1e-9 for i in per_item[a])
            wb = sum(per_item[b][i] > per_item[a][i] + 1e-9 for i in per_item[a])
            pairs.append({'a': a, 'b': b, 'a_better': wa, 'b_better': wb, 'sign_test_p': sign_test(wa, wb)})
            print(f'paired {a} vs {b}: {a} better={wa}, {b} better={wb}, sign-test p={sign_test(wa, wb):.3f}')
        out[ds] = {'rows': rows, 'paired': pairs}
    (HERE / 'tp_ni_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print('\nwrote', HERE / 'tp_ni_summary.json')


if __name__ == '__main__':
    main()
