"""Build a second, independent exam over the SAME frozen test pages.

Why a second exam. The original exam asks a single-span extractive question and
scores the model's whole free-running response with token F1. That instrument
confounds three things: whether the model knows the fact, whether it stops
talking, and whether it happens to use the book's exact wording. For a 2,639
page clinical text the first signal can easily be buried under the other two.

This exam removes both confounds without touching the questions, the answers or
the page split. Every item keeps its question and its gold answer and gains a
set of distractor answers drawn from the same book. An arm is then scored by
whether the model assigns the gold answer a higher likelihood than every
distractor, under exactly the prompt format it was trained on. No generation, no
stopping rule, no wording credit, and a known chance level.

Distractors are real answer spans from the same book, bucketed to the gold
answer's surface type and length, so a model cannot win by preferring, say,
short capitalised strings. Anything that could itself be correct is excluded:
a candidate is rejected if it is a substring of the gold answer or vice versa,
or if it appears in the item's own supporting sentence.

The built exam is hashed into a receipt so later scoring cannot silently use a
different exam.

Usage: mc_exam.py [--options 4] [--pool 20]
"""
from common import *
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--options', type=int, default=4, help='size of the small multiple-choice set')
ap.add_argument('--pool', type=int, default=20, help='size of the harder open-set ranking pool')
ap.add_argument('--seed', type=int, default=20261119)
a = ap.parse_args()

WORD = re.compile(r"[A-Za-z0-9']+")


def kind(s):
    """Surface type of an answer span, so distractors look like the gold."""
    w = WORD.findall(s)
    if not w:
        return 'other'
    if all(re.fullmatch(r"[\d.,%/:\-]+", t) for t in w):
        return 'number'
    if any(t[:1].isupper() for t in w):
        return 'proper'
    return 'plain'


def length(s):
    return len(WORD.findall(s))


# Candidate answer spans: every validated answer this project ever produced for
# the book, train and development included. Using a training answer as a wrong
# option leaks nothing -- it is a span of the book, not a label for this item.
pool = collections.defaultdict(dict)
for name in ('train_qa_v5.jsonl', 'dev_qa_v5.jsonl', 'dev_qa_v3.jsonl',
             'dev_qa_v2.jsonl', 'test_qa.jsonl'):
    p = task / name
    if not p.is_file():
        continue
    for r in read_jsonl(p):
        ans = r['answer'].strip()
        if ans:
            pool[r['book']].setdefault(normal(ans), ans)

test = read_jsonl(task / 'test_qa.jsonl')
gen = random.Random(a.seed)
rows, dropped, relaxed = [], collections.Counter(), collections.Counter()

for r in test:
    gold = r['answer'].strip()
    ng, kg, lg = normal(gold), kind(gold), length(gold)
    ctx = normal(r.get('context', ''))
    bad = set()

    def usable(cand):
        nc = normal(cand)
        if nc == ng or not nc:
            return False
        if nc in ng or ng in nc:            # could be the same fact, worded shorter
            return False
        if nc and nc in ctx:                # present in the supporting sentence
            return False
        return True

    cands = [v for k, v in pool[r['book']].items() if usable(v)]
    tiers = [[c for c in cands if kind(c) == kg and abs(length(c) - lg) <= 1],
             [c for c in cands if kind(c) == kg],
             cands]
    chosen, level = [], None
    for i, tier in enumerate(tiers):
        if len(tier) >= a.pool - 1:
            chosen, level = gen.sample(tier, a.pool - 1), i
            break
    if not chosen:
        for i, tier in enumerate(tiers):
            if len(tier) >= a.options - 1:
                chosen, level = gen.sample(tier, a.options - 1), i
                break
    if not chosen:
        dropped['too_few_distractors'] += 1
        continue
    relaxed[f'tier{level}'] += 1
    rows.append(dict(id=r['id'], book=r['book'], chapter=r['chapter'], page=r['page'],
                     question=r['question'], answer=gold,
                     options=[gold] + chosen[:a.options - 1],
                     pool=[gold] + chosen,
                     distractor_tier=level))

# The exam must not be easier for one book than the other by accident.
stats = {}
for b in books:
    rs = [x for x in rows if x['book'] == b]
    stats[b] = dict(items=len(rs), chapters=len({x['chapter'] for x in rs}),
                    pages=len({x['page'] for x in rs}),
                    mean_options=sum(len(x['options']) for x in rs) / max(len(rs), 1),
                    mean_pool=sum(len(x['pool']) for x in rs) / max(len(rs), 1),
                    candidate_spans=len(pool[b]))

assert rows, 'no items built'
for x in rows:
    assert x['options'][0] == x['answer'] and x['pool'][0] == x['answer']
    assert len(set(map(normal, x['options']))) == len(x['options']), x['id']
    assert len(set(map(normal, x['pool']))) == len(x['pool']), x['id']

write_jsonl(task / 'mc_exam.jsonl', rows)
receipt = dict(exam='mc_exam.jsonl', built_from='test_qa.jsonl',
               sha256=sha256(task / 'mc_exam.jsonl'),
               source_sha256=sha256(task / 'test_qa.jsonl'),
               options=a.options, pool=a.pool, seed=a.seed,
               dropped=dict(dropped), distractor_tiers=dict(relaxed), per_book=stats,
               scoring='Rank candidate answers by the model\'s mean per-token log probability '
                       'under the training prompt format "Question: ...\nAnswer:"; the item is '
                       'correct when the gold answer ranks first. No text is generated.',
               note='Second exam over the same frozen test pages as the original extractive '
                    'exam. Reported separately; it is a different instrument, not a better '
                    'score on the same one.')
write_json(task / 'mc_exam_receipt.json', receipt)
print(json.dumps(receipt, indent=2))
