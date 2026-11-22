"""Dump every page of both books with its frozen role (train / dev / test) and
chapter title, for the Active Reading generator (ar_generate.py), which runs in
a separate vLLM environment without this project's packages.

Roles come from the frozen split: a page is 'test' if any original test question
sits on it or chapters.json lists it as test, 'train' if chapters.json lists it
as train, otherwise 'dev' (development pages, used only for model selection).
"""
from common import *
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
a = ap.parse_args()
ch = json.loads((task / 'chapters.json').read_text())
test_q = {(r['book'], r['page']) for r in read_jsonl(task / 'test_qa.jsonl')}
dev_q = {(r['book'], r['page']) for r in read_jsonl(task / 'dev_qa_v5.jsonl')}
train_q = {(r['book'], r['page']) for r in read_jsonl(task / 'train_qa_v5.jsonl')}
rows = []
for b in books:
    ps = pages(b)
    role, title = {}, {}
    for key, c in ch[b].items():
        for p in range(c['start'], c['end'] + 1):
            title[p] = c['title']
        for p in c['train']:
            role[p] = 'train'
        for p in c['test']:
            role[p] = 'test'
    for p, t in ps.items():
        r = role.get(p, 'dev')
        if (b, p) in test_q:
            r = 'test'
        elif (b, p) in dev_q and r == 'train':
            r = 'dev'
        if not t.strip():
            continue
        rows.append(dict(book=b, page=p, role=r, chapter_title=title.get(p, ''), text=re.sub(r'\s+', ' ', t).strip()))
# safety: no page with training questions may be test or dev
for r in rows:
    if (r['book'], r['page']) in train_q:
        assert r['role'] == 'train', r
write_jsonl(a.out, rows)
print('PAGES', {b: dict(collections.Counter(r['role'] for r in rows if r['book'] == b)) for b in books}, flush=True)
