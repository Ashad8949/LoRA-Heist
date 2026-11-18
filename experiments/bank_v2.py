"""Scaled chapter-QA bank with a page-disjoint development split.

Reuses the frozen candidate/generation/validation pipeline from make_bank.py
(same T5 question generator and extractive validator, same answer blocking and
filters) and changes only the scale: the per-chapter cap is raised and more
candidate waves are consumed. Training pages are additionally partitioned into
train pages and development pages, so hyperparameters can be selected without
ever touching the frozen test exam.

Writes train_qa_v2.jsonl, dev_qa_v2.jsonl, curriculum_v2.jsonl and a receipt.
The frozen test files are read only and never modified.
"""
from common import *
import make_bank as mb

LIMITS = {'book01': 150, 'book02': 90}   # per chapter, training bank
DEV_LIMITS = {'book01': 18, 'book02': 10}  # per chapter, development bank
WAVES = 60
DEV_EVERY = 8  # every Nth distinct candidate page of a chapter becomes a dev page

test = read_jsonl(task / 'test_qa.jsonl')
test_pages = {(r['book'], r['page']) for r in test}
test_questions = {normal(r['question']) for r in test}
# Same reserved-answer blocking rule as the frozen bank.
blocked = {b: {normal(r['answer']) for r in test if r['book'] == b
               and int(hashlib.sha256(normal(r['answer']).encode()).hexdigest(), 16) % 2 == 0}
           for b in books}

train_rows, dev_rows, stats = [], [], {}
for b in books:
    pools = mb.candidates(b, 'train', blocked[b])
    usedq = set(test_questions)
    sel_train, sel_dev = collections.Counter(), collections.Counter()
    used_ans_tr, used_ans_dev = collections.Counter(), collections.Counter()
    dev_pages = {}
    for key, pool in pools.items():
        ordered_pages = sorted({r['page'] for r in pool})
        dev_pages[int(key)] = set(ordered_pages[DEV_EVERY - 1::DEV_EVERY])
    for wave in range(WAVES):
        incoming = []
        for key, pool in pools.items():
            ch = int(key)
            if sel_train[ch] >= LIMITS[b] and sel_dev[ch] >= DEV_LIMITS[b]:
                continue
            incoming += pool[wave * 12:(wave + 1) * 12]
        if not incoming:
            break
        for i in range(0, len(incoming), 32):
            batch = incoming[i:i + 32]
            qs = mb.gen(['generate question: ' + r['highlight'] for r in batch])
            va = mb.verify(batch, qs)
            for r, q, ans in zip(batch, qs, va):
                ch = r['chapter']
                q = q.strip()
                a = normal(r['answer'])
                nq = normal(q)
                is_dev = r['page'] in dev_pages[ch]
                cap = DEV_LIMITS[b] if is_dev else LIMITS[b]
                count = sel_dev if is_dev else sel_train
                used_ans = used_ans_dev if is_dev else used_ans_tr
                ans_cap = 1 if is_dev else 3
                if count[ch] >= cap or used_ans[(ch, a)] >= ans_cap:
                    continue
                # Identical acceptance filters to the frozen bank.
                if q.count('?') != 1 or not q.endswith('?') or not 5 <= len(q.split()) <= 34:
                    continue
                if nq in usedq or ' ' + a + ' ' in ' ' + nq + ' ':
                    continue
                if re.search(r'\b(?:passage|above|below|they|it|he|she|author say|this text|'
                             r'what is discussed)\b', q, re.I):
                    continue
                if normal(ans) != a:
                    continue
                usedq.add(nq)
                used_ans[(ch, a)] += 1
                count[ch] += 1
                split = 'dev' if is_dev else 'train'
                row = dict(id=f'{b}-{split}2-{ch}-{count[ch]}', book=b, chapter=ch, page=r['page'],
                           question=q, answer=r['answer'], context=r['source'], verified_answer=ans)
                (dev_rows if is_dev else train_rows).append(row)
    stats[b] = dict(train_items=sum(sel_train.values()), dev_items=sum(sel_dev.values()),
                    chapters=len(pools),
                    train_chapters_covered=len([c for c in sel_train if sel_train[c]]),
                    dev_chapters_covered=len([c for c in sel_dev if sel_dev[c]]),
                    train_pages=len({r['page'] for r in train_rows if r['book'] == b}),
                    dev_pages=len({r['page'] for r in dev_rows if r['book'] == b}))

# Integrity: the three splits must not share pages, and nothing may reuse a test question.
tr_pages = {(r['book'], r['page']) for r in train_rows}
dv_pages = {(r['book'], r['page']) for r in dev_rows}
assert not tr_pages & dv_pages, 'train/dev page overlap'
assert not tr_pages & test_pages, 'train/test page overlap'
assert not dv_pages & test_pages, 'dev/test page overlap'
assert not {normal(r['question']) for r in train_rows + dev_rows} & test_questions
assert len({r['id'] for r in train_rows + dev_rows}) == len(train_rows) + len(dev_rows)

write_jsonl(task / 'train_qa_v2.jsonl', train_rows)
write_jsonl(task / 'dev_qa_v2.jsonl', dev_rows)
# curriculum_v2 is the training bank in the field layout specialize.py consumes.
write_jsonl(task / 'curriculum_v2.jsonl', [dict(book=r['book'], chapter=r['chapter'],
            question=r['question'], answer=r['answer'], kind='generated') for r in train_rows])
write_json(task / 'bank_v2_receipt.json', dict(
    stats=stats, limits=LIMITS, dev_limits=DEV_LIMITS, waves=WAVES, dev_every=DEV_EVERY,
    train_sha256=sha256(task / 'train_qa_v2.jsonl'), dev_sha256=sha256(task / 'dev_qa_v2.jsonl'),
    curriculum_sha256=sha256(task / 'curriculum_v2.jsonl'),
    frozen_test_sha256=sha256(task / 'test_qa.jsonl'),
    note='Scaled bank. Same generator/validator/filters as the frozen bank; only caps and '
         'wave count differ. Dev pages are disjoint from train and test pages. Automated '
         'source validation only, not human review.'))
print('BANK_V2', {b: (v['train_items'], v['dev_items'], v['train_chapters_covered'],
                      v['dev_chapters_covered']) for b, v in stats.items()}, flush=True)
