"""Print "LR REPLAY EPOCHS" for the best development result for one book.

Reads every QA-stage run in the given search tags and ranks them by development
chapter-macro token F1. Development data only; the frozen test exam is not read.
"""
from common import *
import sys

book = sys.argv[1]
tags = sys.argv[2:] or ['fits_h', 'fits_i']
best = None
for tag in tags:
    root = task / tag
    if not root.is_dir():
        continue
    for sp in sorted(root.glob('*/scores.json')):
        fp = sp.parent / 'fit.json'
        if not fp.is_file():
            continue
        s = json.loads(sp.read_text())
        f = json.loads(fp.read_text())
        if s.get('book') != book or f.get('mode') != 'full':
            continue
        dev = s['scores'].get('dev', {}).get('chapter_macro_token_f1')
        if dev is None:
            continue
        cand = (dev, f.get('lr'), f.get('replay_frac', 0.0), f.get('epochs'), sp.parent.name)
        if best is None or cand[0] > best[0]:
            best = cand
if best is None:
    sys.exit(f'no runs found for {book}')
print(f'{best[1]:g} {best[2]:g} {best[3]}')
sys.stderr.write(f'picked {book}: dev={best[0]:.2f} from {best[4]}\n')
