"""Choose each book's deliverable adapter using development scores only.

Candidates are the three seeds and their soup. The soup is adopted only if it is
at least as good as the best ingredient on the development exam; otherwise the
best single seed is kept. The frozen test score is recorded for the chosen
adapter but never used to choose it.
"""
from common import *

out = {}
for b in books:
    cands = []
    for p in sorted((task / 'fits_final').glob(f'{b}_full_*/scores.json')):
        d = json.loads(p.read_text())
        cands.append(dict(label=p.parent.name, adapter=str(p.parent / 'adapter'),
                          kind='seed', seed=d.get('seed'),
                          dev=d['scores']['dev']['chapter_macro_token_f1'],
                          test=d['scores'].get('test', {}).get('chapter_macro_token_f1'),
                          external=d['scores'].get('external')))
    soup = task / 'fits_final' / f'{b}_soup' / 'scores.json'
    if soup.is_file():
        d = json.loads(soup.read_text())
        cands.append(dict(label=f'{b}_soup', adapter=str(soup.parent), kind='soup', seed=None,
                          dev=d['scores']['dev']['chapter_macro_token_f1'],
                          test=d['scores'].get('test', {}).get('chapter_macro_token_f1'),
                          external=d['scores'].get('external')))
    control = []
    for p in sorted((task / 'fits_final').glob(f'{b}_fresh_*/scores.json')):
        d = json.loads(p.read_text())
        control.append(dict(label=p.parent.name,
                            dev=d['scores']['dev']['chapter_macro_token_f1'],
                            test=d['scores'].get('test', {}).get('chapter_macro_token_f1')))
    if not cands:
        out[b] = dict(error='no candidates')
        continue
    seeds = [c for c in cands if c['kind'] == 'seed']
    best_seed = max(seeds, key=lambda c: c['dev']) if seeds else None
    soup_c = next((c for c in cands if c['kind'] == 'soup'), None)
    chosen = soup_c if (soup_c and best_seed and soup_c['dev'] >= best_seed['dev']) else best_seed
    out[b] = dict(
        chosen=chosen, soup_adopted=bool(chosen and chosen['kind'] == 'soup'),
        best_seed=best_seed, soup=soup_c, candidates=cands, control=control,
        seed_dev_mean=float(sum(c['dev'] for c in seeds) / len(seeds)) if seeds else None,
        seed_test_mean=float(sum(c['test'] for c in seeds if c['test'] is not None) / len(seeds)) if seeds else None,
        rule='Chosen on development chapter-macro token F1; soup adopted only if at least '
             'as good as the best ingredient. Test scores recorded, never used to choose.')

write_json(task / 'final_selection.json', out)
for b, v in out.items():
    if 'error' in v:
        print(b, v['error'])
        continue
    c = v['chosen']
    print(f"{b}: chosen={c['label']} ({c['kind']}) dev={c['dev']:.2f} test={c['test']}")
    if v['soup']:
        print(f"   soup dev={v['soup']['dev']:.2f} vs best seed dev={v['best_seed']['dev']:.2f} "
              f"-> adopted={v['soup_adopted']}")
    print(f"   seed dev mean={v['seed_dev_mean']:.2f} test mean={v['seed_test_mean']}")
    for ct in v['control']:
        print(f"   control(QA only) {ct['label']}: dev={ct['dev']:.2f} test={ct['test']}")
