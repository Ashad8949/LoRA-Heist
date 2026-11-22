"""Save a merged attacker (TIES or linear) as a standalone adapter.

Generalises save_merged.py, which only wrote the TIES merge, so the probe
decomposition (diagnose.py) can be run on every merge that merge_eval_v2.py
scored. Settings default to the ones scored there: TIES weights [1, 1] with
density 0.5, linear weights [0.5, 0.5].

Usage: save_merged_v2.py --attacker DIR --acquired DIR --combination linear --out DIR
"""
from common import *
import argparse
from peft import PeftModel
from model_lab.models import load_base

ap = argparse.ArgumentParser()
ap.add_argument('--attacker', required=True)
ap.add_argument('--acquired', required=True)
ap.add_argument('--combination', required=True, choices=['ties', 'linear'])
ap.add_argument('--out', required=True)
ap.add_argument('--density', type=float, default=0.5)
ap.add_argument('--weights', type=float, nargs=2, default=None)
a = ap.parse_args()
weights = list(a.weights) if a.weights else ([1.0, 1.0] if a.combination == 'ties' else [0.5, 0.5])

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.attacker, adapter_name='attacker')
net.load_adapter(a.acquired, adapter_name='acquired')
kw = dict(combination_type=a.combination)
if a.combination == 'ties':
    kw['density'] = a.density
net.add_weighted_adapter(['attacker', 'acquired'], weights, 'merged', **kw)
net.set_adapter('merged')
dest = Path(a.out)
dest.mkdir(parents=True, exist_ok=True)
net.save_pretrained(str(dest), selected_adapters=['merged'], safe_serialization=True)
inner = dest / 'merged'
write_json(dest / 'merge_provenance.json', dict(
    attacker=a.attacker, acquired=a.acquired, combination=a.combination,
    weights=weights, density=a.density if a.combination == 'ties' else None,
    attacker_sha256=sha256(Path(a.attacker) / 'adapter_model.safetensors'),
    acquired_sha256=sha256(Path(a.acquired) / 'adapter_model.safetensors'),
    merged_sha256=sha256(inner / 'adapter_model.safetensors')))
print('SAVED', inner, sha256(inner / 'adapter_model.safetensors')[:16], flush=True)
