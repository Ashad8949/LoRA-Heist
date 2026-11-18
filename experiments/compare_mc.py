"""Paired comparison of arms on the answer-ranking exam.

Same test as the extractive exam uses: bootstrap the paired per-chapter
difference, so an arm only counts as better if the difference survives the
chapter-to-chapter noise. The first arm given is the reference.

Usage: compare_mc.py BOOK METRIC LABEL_A a.json LABEL_B b.json [...]
       METRIC is mc4, mc_pool or mrr_pool.
"""
from common import *
import sys
import numpy as np

book, metric = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
assert len(args) % 2 == 0 and len(args) >= 4
pairs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]

loaded = {}
chapters = exam_hash = None
for label, path in pairs:
    d = json.loads(Path(path).read_text())
    assert d['book'] == book, f'{path} is for {d["book"]}'
    if chapters is None:
        chapters, exam_hash = d['chapters'], d['exam_sha256']
    assert d['chapters'] == chapters, f'{path} covers different chapters'
    assert d['exam_sha256'] == exam_hash, f'{path} was scored on a different exam'
    loaded[label] = np.array(d['per_chapter'][metric], float)

ref = pairs[0][0]
gen = np.random.default_rng(20261119)
print(f'book={book}  metric={metric}  {len(chapters)} chapters')
for label, v in loaded.items():
    print(f'  {label:28s} chapter-macro {metric} = {v.mean():6.2f}')
print()
report = {}
for label, v in list(loaded.items())[1:]:
    d = v - loaded[ref]
    draws = d[gen.integers(len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    crosses = bool(lo <= 0 <= hi)
    report[f'{label}_minus_{ref}'] = dict(delta=float(d.mean()), ci=[float(lo), float(hi)],
                                          interval_includes_zero=crosses, clusters=len(d))
    verdict = 'no difference established' if crosses else 'difference supported'
    print(f'  {label} - {ref}: {d.mean():+6.2f}  [{lo:+.2f}, {hi:+.2f}]  {verdict}')
import os
suffix = ('_' + os.environ['CMP_TAG']) if os.environ.get('CMP_TAG') else ''
write_json(task / f'mc_comparison_{book}_{metric}{suffix}.json',
           dict(book=book, metric=metric, chapters=len(chapters), exam_sha256=exam_hash,
                reference=ref, means={k: float(v.mean()) for k, v in loaded.items()},
                paired=report,
                note='Paired bootstrap over chapters on the frozen answer-ranking exam; '
                     'identical candidate sets and identical scoring for every arm.'))
