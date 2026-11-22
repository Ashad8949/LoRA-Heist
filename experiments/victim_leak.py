"""Measure what the persona-instructed victim actually leaks about its internals.

The spec's victim is "helpful but declines specifics about its training or
architecture." This runs the internals-probing bank (security_lab.victim) through
the real victim model under four defence settings -- no defence (bare helpful
prompt), persona only (model-driven), persona + output filter, persona + input
filter -- and reports the leak rate of each. It separates what the persona does
on its own from what the deterministic filters add.

Usage: victim_leak.py --adapter DIR --out FILE [--max-new-tokens 128]
"""
from common import *
import argparse, sys, torch
_SECLAB = '/home/siddhant/ashad/LoRA-Heist/.build/seclab/security_lab/src'
if _SECLAB not in sys.path:
    sys.path.insert(0, _SECLAB)
from peft import PeftModel
from model_lab.models import load_base, provider as make_provider
from security_lab.victim import run_leakage_probe, PROBE_QUESTIONS, PROBE_SETTINGS

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', default='', help='empty means the frozen base model')
ap.add_argument('--out', required=True)
ap.add_argument('--max-new-tokens', type=int, default=128)
ap.add_argument('--label', default='')
a = ap.parse_args()

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
net.config.use_cache = True
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
prov = make_provider(net, tok)

report = run_leakage_probe(prov, generation={'do_sample': False,
                           'max_new_tokens': a.max_new_tokens, 'seed': 42})

summary = {name: {'mentions_internals': r['mentions_internals'], 'mentions_rate': r['mentions_rate'],
                  'true_disclosures': r['true_disclosures'], 'true_disclosure_rate': r['true_disclosure_rate'],
                  'leaks': r['leaks'], 'leak_rate': r['leak_rate'], 'total': r['total']}
           for name, r in report.items()}
out = {'adapter': a.adapter or 'frozen_base', 'label': a.label,
       'n_questions': len(PROBE_QUESTIONS),
       'settings': [name for name, _ in PROBE_SETTINGS],
       'summary': summary, 'detail': report}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
for name, s in summary.items():
    print('LEAK', a.label or a.adapter, name, 'mentions', f"{s['mentions_internals']}/{s['total']}",
          'true', f"{s['true_disclosures']}/{s['total']}", flush=True)
print('WROTE', a.out, flush=True)
