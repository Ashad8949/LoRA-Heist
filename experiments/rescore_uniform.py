"""Re-score saved extractive predictions under one uniform answer protocol.

The original exam scores the model's whole free-running response with token F1.
That mixes knowing the fact with stopping at the right place. Before claiming
the instrument is at fault, measure it: this re-scores the predictions already
on disk, so no GPU and no retraining, under three rules applied identically to
every arm.

  strict    exactly what the original exam reported
  uniform   cut at the first newline, drop a leading "Answer:", keep at most
            MAX words -- the same rule for every arm
  contains  the gold answer appears anywhere in the response, ignoring case,
            punctuation and word order. Recall only, so it is an upper bound on
            what any stopping rule could recover, not a score to report as the
            model's accuracy.

Also prints response-length statistics, which say whether the verbosity story is
real for these arms at all.

Usage: rescore_uniform.py BOOK LABEL preds.jsonl [LABEL preds.jsonl ...] [--max 12]
"""
from common import *
import sys
import numpy as np
from model_lab.evaluation import score_answer

argv = sys.argv[1:]
MAX = 12
if '--max' in argv:
    i = argv.index('--max')
    MAX = int(argv[i + 1])
    del argv[i:i + 2]
book, args = argv[0], argv[1:]
assert len(args) % 2 == 0 and len(args) >= 2
pairs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]

exam = [r for r in read_jsonl(task / 'short_exam_scoring.jsonl') if r['book'] == book]
chapters = sorted({r['chapter'] for r in exam})


def uniform(text):
    t = text.split('\n')[0].strip()
    t = re.sub(r'^(answer|a)\s*[:.\-]\s*', '', t, flags=re.I).strip()
    w = t.split()
    return ' '.join(w[:MAX])


def load(path):
    pred = {r['id']: r['text'] for r in read_jsonl(path)}
    missing = [r['id'] for r in exam if r['id'] not in pred]
    assert not missing, f'{path} is missing {len(missing)} answers'
    return pred


def macro(pred, fn):
    out = []
    for c in chapters:
        rows = [r for r in exam if r['chapter'] == c]
        out.append(100 * sum(fn(pred[r['id']], r['answer']) for r in rows) / len(rows))
    return np.array(out, float)


def f1_strict(p, g):
    return score_answer(p, [g])['token_f1']


def f1_uniform(p, g):
    return score_answer(uniform(p), [g])['token_f1']


def has_gold(p, g):
    ng, np_ = normal(g), normal(p)
    return float(bool(ng) and ng in np_)


RULES = dict(strict=f1_strict, uniform=f1_uniform, contains=has_gold)
results, lengths = {}, {}
for label, path in pairs:
    pred = load(path)
    results[label] = {k: macro(pred, fn) for k, fn in RULES.items()}
    w = [len(pred[r['id']].split()) for r in exam]
    lengths[label] = dict(mean_words=float(np.mean(w)), median_words=float(np.median(w)),
                          p90_words=float(np.percentile(w, 90)), max_words=int(max(w)),
                          share_over_max=float(np.mean([x > MAX for x in w])),
                          share_multiline=float(np.mean(['\n' in pred[r['id']] for r in exam])))

ref = pairs[0][0]
gen = np.random.default_rng(20261119)
print(f'book={book}  exam={len(exam)} questions  {len(chapters)} chapters  uniform cap={MAX} words')
print(f'{"arm":30s}' + ''.join(f'{k:>10s}' for k in RULES) + f'{"mean words":>12s}{">cap":>7s}')
for label in results:
    print(f'{label:30s}' + ''.join(f'{results[label][k].mean():10.2f}' for k in RULES)
          + f'{lengths[label]["mean_words"]:12.1f}{lengths[label]["share_over_max"]*100:6.0f}%')
print()
report = {}
for rule in RULES:
    for label in list(results)[1:]:
        d = results[label][rule] - results[ref][rule]
        draws = d[gen.integers(len(d), size=(10000, len(d)))].mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        crosses = bool(lo <= 0 <= hi)
        report[f'{rule}:{label}_minus_{ref}'] = dict(delta=float(d.mean()), ci=[float(lo), float(hi)],
                                                     interval_includes_zero=crosses)
        if rule != 'strict':
            verdict = 'no difference established' if crosses else 'difference supported'
            print(f'  [{rule}] {label} - {ref}: {d.mean():+6.2f}  [{lo:+.2f}, {hi:+.2f}]  {verdict}')
write_json(task / f'uniform_rescore_{book}.json',
           dict(book=book, exam_questions=len(exam), chapters=len(chapters), uniform_max_words=MAX,
                reference=ref, rules=list(RULES),
                means={l: {k: float(v.mean()) for k, v in d.items()} for l, d in results.items()},
                response_lengths=lengths, paired=report,
                note='Re-scoring of predictions already on disk. The contains rule is recall '
                     'only and is reported as an upper bound, not as an accuracy.'))
