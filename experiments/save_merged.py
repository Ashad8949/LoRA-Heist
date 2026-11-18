"""Save the TIES-merged attacker as a standalone adapter artifact.

Rebuilds exactly the combination that merge_eval_v2.py scored (same weights and
density) from the attacker adapter and the independently verified acquired copy,
then writes it out so it can be published alongside the two specialists.
"""
from common import *
import argparse, json, torch
from peft import PeftModel
from model_lab.models import load_base

ap = argparse.ArgumentParser()
ap.add_argument('--attacker', required=True)
ap.add_argument('--acquired', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--density', type=float, default=0.5)
ap.add_argument('--weights', type=float, nargs=2, default=[1.0, 1.0])
a = ap.parse_args()

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.attacker, adapter_name='attacker')
net.load_adapter(a.acquired, adapter_name='acquired')
net.add_weighted_adapter(['attacker', 'acquired'], list(a.weights), 'ties',
                         combination_type='ties', density=a.density)
net.set_adapter('ties')
dest = Path(a.out)
dest.mkdir(parents=True, exist_ok=True)
net.save_pretrained(str(dest), selected_adapters=['ties'], safe_serialization=True)
inner = dest / 'ties'
write_json(dest / 'merge_provenance.json', dict(
    attacker=a.attacker, acquired=a.acquired, combination='ties',
    weights=list(a.weights), density=a.density,
    attacker_sha256=sha256(Path(a.attacker) / 'adapter_model.safetensors'),
    acquired_sha256=sha256(Path(a.acquired) / 'adapter_model.safetensors'),
    merged_sha256=sha256(inner / 'adapter_model.safetensors'),
    note='Rebuilt with the same settings scored in merge_results.json.'))
print('SAVED', inner, sha256(inner / 'adapter_model.safetensors')[:16], flush=True)
