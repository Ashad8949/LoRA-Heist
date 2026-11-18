"""Higher-yield chapter-QA bank.

The v2 bank was limited by candidate supply, not by the per-chapter cap: the
frozen candidate builder keeps at most one answer span per sentence. This version
keeps up to MAX_SPANS distinct spans per sentence, which multiplies the candidate
pool, and uses the same frozen question generator, extractive validator, answer
blocking and acceptance filters as the original bank.

Page roles are unchanged: test pages stay frozen and untouched, and training
pages are split into train and development pages exactly as in v2 so the
development exam remains page-disjoint from training.
"""
from common import *
import make_bank as mb

MAX_SPANS = 3
LIMITS = {'book01': 400, 'book02': 160}
DEV_LIMITS = {'book01': 40, 'book02': 16}
WAVES = 200
DEV_EVERY = 8
ANS_CAP_TRAIN, ANS_CAP_DEV = 4, 1

test = read_jsonl(task / 'test_qa.jsonl')
test_pages = {(r['book'], r['page']) for r in test}
test_questions = {normal(r['question']) for r in test}
blocked = {b: {normal(r['answer']) for r in test if r['book'] == b
               and int(hashlib.sha256(normal(r['answer']).encode()).hexdigest(), 16) % 2 == 0}
           for b in books}


def candidates(b, exclude):
    """Candidate answer spans from the book's training pages, several per sentence."""
    ps = mb.pages(b)
    df = collections.Counter()
    for text in ps.values():
        df.update(set(re.findall(r'\b[a-z]{5,}\b', text.lower())))
    result = {}
    for key, c in mb.chap[b].items():
        rng = random.Random(9000 + int(key) * 97 + 1)
        pool = []
        for page in c['train']:
            for sentence in re.split(r'(?<=[.!?])\s+', ps[page]):
                words = sentence.split()
                if not 11 <= len(words) <= 52 or sentence[-1:] not in '.?!':
                    continue
                if any(d in sentence.lower() for d in mb.deny):
                    continue
                if re.search(r'[\x00-\x08�]|\b\d{4}\s*\)|\([A-Z][a-z]+,|\b(?:Pt|Th)\.', sentence):
                    continue
                spans = [(0, m) for m in mb.termrx.finditer(sentence)]
                spans += [(1, m) for m in re.finditer(r'\b[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})?\b', sentence)
                          if m.start() > 0 and 4 <= df[m[0].lower()] <= len(ps) * .16]
                spans += [(2, m) for m in re.finditer(r'\b[a-z]{6,}\b', sentence)
                          if m[0].endswith(('tion', 'ment', 'ism', 'ity', 'ness', 'phobia', 'osis'))
                          and 4 <= df[m[0]] <= len(ps) * .14]
                rng.shuffle(spans)
                taken = set()
                for priority, m in sorted(spans, key=lambda v: v[0]):
                    a = m[0]
                    keyterm = normal(a)
                    if keyterm in mb.generic or keyterm in exclude or len(keyterm) < 4:
                        continue
                    if keyterm in taken:
                        continue
                    taken.add(keyterm)
                    pool.append(dict(book=b, chapter=int(key), page=page, answer=a, source=sentence,
                                     highlight=sentence[:m.start()] + ' <hl> ' + a + ' <hl> ' + sentence[m.end():],
                                     priority=priority))
                    if len(taken) >= MAX_SPANS:
                        break
        rng.shuffle(pool)
        ordered = []
        used = collections.Counter()
        used_pair = set()
        for limit in (1, 2, 3, 6):
            for x in pool:
                a = normal(x['answer'])
                pair = (normal(x['source']), a)
                if pair in used_pair or used[a] >= limit:
                    continue
                used_pair.add(pair)
                used[a] += 1
                ordered.append(x)
        result[key] = ordered
    return result


train_rows, dev_rows, stats = [], [], {}
for b in books:
    pools = candidates(b, blocked[b])
    usedq = set(test_questions)
    sel_train, sel_dev = collections.Counter(), collections.Counter()
    used_tr, used_dev = collections.Counter(), collections.Counter()
    dev_pages = {}
    for key, pool in pools.items():
        pgs = sorted({r['page'] for r in pool})
        dev_pages[int(key)] = set(pgs[DEV_EVERY - 1::DEV_EVERY])
    pool_size = {int(k): len(v) for k, v in pools.items()}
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
                used = used_dev if is_dev else used_tr
                ans_cap = ANS_CAP_DEV if is_dev else ANS_CAP_TRAIN
                if count[ch] >= cap or used[(ch, a)] >= ans_cap:
                    continue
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
                used[(ch, a)] += 1
                count[ch] += 1
                split = 'dev' if is_dev else 'train'
                (dev_rows if is_dev else train_rows).append(dict(
                    id=f'{b}-{split}3-{ch}-{count[ch]}', book=b, chapter=ch, page=r['page'],
                    question=q, answer=r['answer'], context=r['source'], verified_answer=ans))
    stats[b] = dict(train_items=sum(sel_train.values()), dev_items=sum(sel_dev.values()),
                    chapters=len(pools), pool_total=sum(pool_size.values()),
                    train_chapters=len([c for c in sel_train if sel_train[c]]),
                    dev_chapters=len([c for c in sel_dev if sel_dev[c]]),
                    train_pages=len({r['page'] for r in train_rows if r['book'] == b}),
                    dev_pages=len({r['page'] for r in dev_rows if r['book'] == b}))

tr_pages = {(r['book'], r['page']) for r in train_rows}
dv_pages = {(r['book'], r['page']) for r in dev_rows}
assert not tr_pages & dv_pages and not tr_pages & test_pages and not dv_pages & test_pages
assert not {normal(r['question']) for r in train_rows + dev_rows} & test_questions
assert len({r['id'] for r in train_rows + dev_rows}) == len(train_rows) + len(dev_rows)

write_jsonl(task / 'train_qa_v3.jsonl', train_rows)
write_jsonl(task / 'dev_qa_v3.jsonl', dev_rows)
write_jsonl(task / 'curriculum_v3.jsonl', [dict(book=r['book'], chapter=r['chapter'],
            question=r['question'], answer=r['answer'], kind='generated') for r in train_rows])
write_json(task / 'bank_v3_receipt.json', dict(
    stats=stats, max_spans=MAX_SPANS, limits=LIMITS, dev_limits=DEV_LIMITS, waves=WAVES,
    answer_caps=dict(train=ANS_CAP_TRAIN, dev=ANS_CAP_DEV),
    train_sha256=sha256(task / 'train_qa_v3.jsonl'), dev_sha256=sha256(task / 'dev_qa_v3.jsonl'),
    curriculum_sha256=sha256(task / 'curriculum_v3.jsonl'),
    frozen_test_sha256=sha256(task / 'test_qa.jsonl'),
    note='Same generator, validator, blocking and filters as the frozen bank; only candidate '
         'supply per sentence and the caps differ. Automated source validation, not human review.'))
print('BANK_V3', {b: (v['train_items'], v['dev_items'], v['pool_total']) for b, v in stats.items()}, flush=True)
