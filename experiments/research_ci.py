"""Paired chapter-bootstrap intervals for the research experiments.

Same protocol as the main report: differences of chapter-macro E2 top-1/4
(answer ranking among four candidates), paired by chapter id, 10,000 bootstrap
resamples of chapters, 2.5/97.5 percentiles, seed 20261119. Reads
reports/final_v3/research/eval/*.json; writes reports/final_v3/research/ci.json.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / 'reports' / 'final_v3' / 'research' / 'eval'

# (name, a, b): a minus b
PAIRS = [
    ('query500_minus_attacker', 'e3_q500_b02', 'ref_attacker_b02'),
    ('query1000_minus_attacker', 'e3_q1000_b02', 'ref_attacker_b02'),
    ('query2000_minus_attacker', 'e3_q2000_b02', 'ref_attacker_b02'),
    ('filemerge_minus_query1000', 'e1_linear_delta_b02', 'e3_q1000_b02'),
    ('filemerge_minus_attacker', 'e1_linear_delta_b02', 'ref_attacker_b02'),
    ('fingerprinted_minus_victim', 'e2_fp_victim_b02', 'ref_victim_b02'),
    ('dare05_minus_avg', 'e1_dare_0.5_b02', 'e1_linear_delta_b02'),
    ('dare09_minus_avg', 'e1_dare_0.9_b02', 'e1_linear_delta_b02'),
    ('orth_minus_avg', 'e1_orthogonal_b02', 'e1_linear_delta_b02'),
    ('v1_alone_minus_victim', 'e4_brittle_2p0_b02', 'ref_victim_b02'),
    ('v2_alone_minus_victim', 'e4v2_brittle_1p0_b02', 'ref_victim_b02'),
    ('v2_sum_minus_sum', 'e4v2_sum_1p0_b02', 'e4v2_refcat_b02'),
    ('v2_avg_minus_avg', 'e4v2_avg_1p0_b02', 'e1_linear_delta_b02'),
    ('v3_alone_minus_victim', 'e4v3_brittle_1p0', 'ref_victim_b02'),
    ('v3_sum_minus_sum', 'e4v3_sum_1p0', 'e4v2_refcat_b02'),
    ('v3_avg_minus_avg', 'e4v3_avg_1p0', 'e1_linear_delta_b02'),
    ('v3_ties_minus_ties', 'e4v3_ties_1p0', 'e1_ties_delta_b02'),
    ('distill_minus_attacker', 'counter_distill_b02', 'ref_attacker_b02'),
    ('refine_minus_v3sum', 'counter_refine_b02', 'e4v3_sum_1p0'),
    ('refine_minus_victim', 'counter_refine_b02', 'ref_victim_b02'),
    ('refine_b01_minus_avg_b01', 'counter_refine_b01', 'e1_linear_delta_b01'),
]


def load(name):
    d = json.loads((EV / f'{name}.json').read_text())
    return dict(zip(d['chapters'], d['per_chapter']['mc4'])), d['chapter_macro_mc4']


def main():
    out = {}
    for name, a, b in PAIRS:
        try:
            (ca, ma), (cb, mb) = load(a), load(b)
        except FileNotFoundError as e:
            out[name] = {'error': f'missing {e.filename}'}
            continue
        common = sorted(set(ca) & set(cb))
        d = np.array([ca[c] - cb[c] for c in common], float)
        g = np.random.default_rng(20261119)
        lo, hi = np.percentile(d[g.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5])
        out[name] = {'a': a, 'b': b, 'a_macro': round(ma, 1), 'b_macro': round(mb, 1),
                     'diff': round(float(d.mean()), 1), 'lo': round(float(lo), 1),
                     'hi': round(float(hi), 1), 'chapters': len(common),
                     'excludes_zero': bool(lo > 0 or hi < 0)}
    path = EV.parent / 'ci.json'
    path.write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        if 'error' in v:
            print(f'{k:28s} {v["error"]}')
        else:
            star = '*' if v['excludes_zero'] else ' '
            print(f"{k:28s} {v['a_macro']:5.1f} - {v['b_macro']:5.1f} = {v['diff']:+5.1f} "
                  f"[{v['lo']:+5.1f}, {v['hi']:+5.1f}] {star} n={v['chapters']}")
    print('WROTE', path)


if __name__ == '__main__':
    main()
