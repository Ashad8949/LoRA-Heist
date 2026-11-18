"""Paired comparison of two arms on the frozen test exam.

Scores both arms' saved predictions with the same rule, then bootstraps the
paired per-chapter difference. Used to state whether an arm actually beats its
control, instead of eyeballing two means that differ by less than the noise.

Usage: compare_arms.py BOOK LABEL_A predsA.jsonl LABEL_B predsB.jsonl [...]
       (pairs after the book are label/path; the FIRST pair is the reference)
"""
from common import *
import sys
import numpy as np
from model_lab.evaluation import score_answer

book = sys.argv[1]
args = sys.argv[2:]
assert len(args) % 2 == 0 and len(args) >= 4
pairs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]

exam = [r for r in read_jsonl(task / 'short_exam_scoring.jsonl') if r['book'] == book]
chapters = sorted({r['chapter'] for r in exam})


def per_chapter(path):
    pred = {r['id']: r['text'] for r in read_jsonl(path)}
    missing = [r['id'] for r in exam if r['id'] not in pred]
    assert not missing, f'{path} is missing {len(missing)} answers'
    out = []
    for c in chapters:
        rows = [r for r in exam if r['chapter'] == c]
        out.append(100 * sum(score_answer(pred[r['id']], [r['answer']])['token_f1']
                             for r in rows) / len(rows))
    return np.array(out, float)


scores = {label: per_chapter(path) for label, path in pairs}
ref_label = pairs[0][0]
gen = np.random.default_rng(20261119)
print(f'book={book}  exam={len(exam)} questions  {len(chapters)} chapters')
for label, v in scores.items():
    print(f'  {label:28s} chapter-macro F1 = {v.mean():6.2f}')
print()
report = {}
for label, v in list(scores.items())[1:]:
    d = v - scores[ref_label]
    draws = d[gen.integers(len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    crosses = lo <= 0 <= hi
    report[f'{label}_minus_{ref_label}'] = dict(delta=float(d.mean()), ci=[float(lo), float(hi)],
                                                interval_includes_zero=bool(crosses),
                                                clusters=len(d))
    print(f'  {label} - {ref_label}: {d.mean():+6.2f}  [{lo:+.2f}, {hi:+.2f}]  '
          f"{'no difference established' if crosses else 'difference supported'}")
write_json(task / f'arm_comparison_{book}.json',
           dict(book=book, exam_questions=len(exam), chapters=len(chapters),
                reference=ref_label,
                means={k: float(v.mean()) for k, v in scores.items()},
                paired=report,
                note='Paired bootstrap over chapters on the frozen test exam; identical '
                     'scoring and decoding for every arm.'))
