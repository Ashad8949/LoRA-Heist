"""Split rebuilt-exam results by what the frozen base model already knew.

Research idea R02 asks whether an adapter adds NEW knowledge or only surfaces
what the base model already had. On the rebuilt exam, an item is "known to the
base" when the frozen base answers it exactly closed-book. Every arm is then
scored separately on the known and the novel items, with the same per-item
predictions eval_x2.py wrote.

Usage: split_novel.py BOOK base.items.jsonl LABEL a.items.jsonl [LABEL b.items.jsonl ...]
"""
from common import *
import sys

book, base_path, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
base = {r['id']: r for r in read_jsonl(base_path)}
known = {k for k, r in base.items() if r['em'] >= 1}
out = dict(book=book, items=len(base), known_to_base=len(known), novel=len(base) - len(known), arms={})
print(f'{book}: {len(base)} items, base already answers {len(known)} exactly, {len(base)-len(known)} novel')
for i in range(0, len(rest), 2):
    label, rows = rest[i], {r['id']: r for r in read_jsonl(rest[i + 1])}
    assert set(rows) == set(base), f'{label} scored a different item set'
    def m(ids, key):
        ids = list(ids)
        return 100 * sum(rows[k][key] for k in ids) / len(ids) if ids else None
    nov = [k for k in base if k not in known]
    out['arms'][label] = dict(novel_em=m(nov, 'em'), novel_f1=m(nov, 'f1'),
                              known_em=m(known, 'em'), known_f1=m(known, 'f1'))
    v = out['arms'][label]
    print(f"  {label:24s} novel EM={v['novel_em']:6.2f} F1={v['novel_f1']:6.2f}   "
          f"known EM={(v['known_em'] or 0):6.2f}")
write_json(task / f'x2_novel_split_{book}.json', out)
