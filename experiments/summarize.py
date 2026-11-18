"""Print a score table for a fits_* directory. Usage: summarize.py fits_sweep [...]"""
import json
import sys
from pathlib import Path

task = Path(__file__).resolve().parent
for tag in sys.argv[1:] or ['fits_sweep']:
    root = task / tag
    rows = []
    for p in sorted(root.glob('*/scores.json')):
        d = json.loads(p.read_text())
        fit = p.parent / 'fit.json'
        bp = None
        if fit.is_file():
            f = json.loads(fit.read_text())
            parent = Path(f.get('parent', '')).parent.name
            bp = (f.get('rank'), ','.join(t[0] for t in f.get('targets', [])), parent)
        for split, s in d['scores'].items():
            if split == 'external':
                continue
            rows.append((d['book'], d['mode'], d['seed'], d['epochs'], d['lr'], split,
                         s['chapter_macro_token_f1'], s['chapter_macro_exact_match'],
                         s['micro_token_f1'], s['n'], bp[2] if bp else '-'))
    if not rows:
        print(f'{tag}: no scores yet')
        continue
    print(f'=== {tag}')
    print(f"{'book':8s}{'mode':7s}{'seed':5s}{'ep':3s}{'lr':8s}{'split':6s}"
          f"{'F1':>7s}{'EM':>7s}{'microF1':>9s}{'n':>5s}  bookpass")
    for r in sorted(rows):
        print(f'{r[0]:8s}{r[1]:7s}{r[2]:<5d}{r[3]:<3d}{r[4]:<8.0e}{r[5]:6s}'
              f'{r[6]:7.2f}{r[7]:7.2f}{r[8]:9.2f}{r[9]:5d}  {r[10]}')
    ext = {}
    for p in sorted(root.glob('*/scores.json')):
        d = json.loads(p.read_text())
        if 'external' in d['scores']:
            ext[d['name']] = {Path(k).stem.rsplit('-', 1)[-1]: round(v['accuracy'], 2)
                              for k, v in d['scores']['external'].items()}
    for k, v in ext.items():
        print('  MMLU', k, v)
