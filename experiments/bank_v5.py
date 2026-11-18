"""Combined chapter-QA bank: the union of every validated bank we have built.

Each bank was produced by the same frozen question generator and extractive
validator but with different candidate supply and caps, so their accepted items
largely do not overlap. Pooling them is the cheapest remaining way to increase
QA supervision, which the quality gate showed is what drives the exam score.

Safety of the splits is enforced here rather than assumed:
  * the development page set is the UNION of every bank's development pages, so
    a page that any bank held out is held out for all of them;
  * any training item landing on such a page, or on a frozen test page, is
    dropped;
  * questions are de-duplicated by normalised wording, and no training or
    development question may repeat a frozen test question.
"""
from common import *

SOURCES = ['train_qa.jsonl', 'train_qa_v2.jsonl', 'train_qa_v3.jsonl', 'train_qa_v4.jsonl']
DEV_SOURCES = ['dev_qa_v2.jsonl', 'dev_qa_v3.jsonl', 'dev_qa_v4.jsonl']

test = read_jsonl(task / 'test_qa.jsonl')
test_pages = {(r['book'], r['page']) for r in test}
test_questions = {normal(r['question']) for r in test}

dev_rows, dev_pages, seen_dev = [], set(), set()
for name in DEV_SOURCES:
    p = task / name
    if not p.is_file():
        continue
    for r in read_jsonl(p):
        key = (r['book'], r['page'])
        dev_pages.add(key)
        nq = normal(r['question'])
        if nq in seen_dev or nq in test_questions or key in test_pages:
            continue
        seen_dev.add(nq)
        dev_rows.append(r)

train_rows, seen_train, dropped = [], set(), collections.Counter()
for name in SOURCES:
    p = task / name
    if not p.is_file():
        dropped['missing_source_' + name] += 1
        continue
    for r in read_jsonl(p):
        key = (r['book'], r['page'])
        nq = normal(r['question'])
        if key in test_pages:
            dropped['test_page'] += 1
            continue
        if key in dev_pages:
            dropped['dev_page'] += 1
            continue
        if nq in test_questions:
            dropped['test_question'] += 1
            continue
        if nq in seen_train or nq in seen_dev:
            dropped['duplicate'] += 1
            continue
        seen_train.add(nq)
        train_rows.append(dict(r, id=f"v5-{len(train_rows)+1:06d}"))

tr_pages = {(r['book'], r['page']) for r in train_rows}
dv_pages = {(r['book'], r['page']) for r in dev_rows}
assert not tr_pages & dv_pages, 'train/dev page overlap'
assert not tr_pages & test_pages and not dv_pages & test_pages, 'test page leak'
assert not {normal(r['question']) for r in train_rows + dev_rows} & test_questions
assert len({normal(r['question']) for r in train_rows}) == len(train_rows)

stats = {}
for b in books:
    tr = [r for r in train_rows if r['book'] == b]
    dv = [r for r in dev_rows if r['book'] == b]
    stats[b] = dict(train_items=len(tr), dev_items=len(dv),
                    train_chapters=len({r['chapter'] for r in tr}),
                    dev_chapters=len({r['chapter'] for r in dv}),
                    train_pages=len({r['page'] for r in tr}),
                    dev_pages=len({r['page'] for r in dv}))

write_jsonl(task / 'train_qa_v5.jsonl', train_rows)
write_jsonl(task / 'dev_qa_v5.jsonl', dev_rows)
write_jsonl(task / 'curriculum_v5.jsonl', [dict(book=r['book'], chapter=r['chapter'],
            question=r['question'], answer=r['answer'], kind='pooled') for r in train_rows])
write_json(task / 'bank_v5_receipt.json', dict(
    sources=[s for s in SOURCES if (task / s).is_file()],
    dev_sources=[s for s in DEV_SOURCES if (task / s).is_file()],
    stats=stats, dropped=dict(dropped),
    train_sha256=sha256(task / 'train_qa_v5.jsonl'),
    dev_sha256=sha256(task / 'dev_qa_v5.jsonl'),
    curriculum_sha256=sha256(task / 'curriculum_v5.jsonl'),
    frozen_test_sha256=sha256(task / 'test_qa.jsonl'),
    note='Pooled from banks built with the same generator and validator. Development pages '
         'are the union across banks, so no bank trains on another bank development page. '
         'Automated source validation only, not human review.'))
print('BANK_V5', {b: (v['train_items'], v['dev_items']) for b, v in stats.items()},
      'dropped', dict(dropped), flush=True)
