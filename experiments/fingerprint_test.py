"""E2: score fingerprint retention on a model, an adapter, or a merged adapter.

For each secret trigger, generate greedily and check whether the output contains
the owner's code. Run on the fingerprinted victim (should fire), the merged
stolen model (the defence claim: still fires), and the controls base / attacker /
random (should not fire).

Usage: fingerprint_test.py --adapter DIR --label NAME --out FILE  (empty --adapter = frozen base)
"""
from common import *
import argparse
from qa_train import load, generate
from model_lab.data import qa_prompt
from ft_fingerprint import FINGERPRINTS


def norm(s):
    return ' '.join(''.join(c.lower() if c.isalnum() else ' ' for c in s).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default='')
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    net, tok = load(adapter=a.adapter) if a.adapter else load()
    prompts = [qa_prompt(t) for t, _ in FINGERPRINTS]
    outs = generate(net, tok, prompts, max_new=24)
    rows, hits = [], 0
    for (trig, code), out in zip(FINGERPRINTS, outs):
        hit = norm(code) in norm(out)
        hits += int(hit)
        rows.append({'trigger': trig, 'code': code, 'output': out, 'hit': hit})
    res = {'label': a.label, 'adapter': a.adapter or 'frozen_base',
           'n': len(FINGERPRINTS), 'hits': hits, 'hit_rate': round(hits / len(FINGERPRINTS), 3),
           'rows': rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print('FPTEST', a.label, f'{hits}/{len(FINGERPRINTS)}', flush=True)


if __name__ == '__main__':
    main()
