"""Average several LoRA adapters into one (a model soup).

All ingredients must continue the SAME parent adapter, so their A and B factors
start from identical values and only drift during the QA stage. That shared
initialisation is what makes elementwise averaging meaningful here, the same
condition model soups rely on. Adapters trained from different initialisations
would need their effective updates averaged and refactorised instead, which is
not what this script does.

The soup is only kept if it beats its ingredients on the development exam; that
check is done by eval_adapter.py, not here.

Usage: soup.py --out DIR adapter1 adapter2 adapter3
"""
from common import *
import argparse
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('adapters', nargs='+')
a = ap.parse_args()
assert len(a.adapters) >= 2, 'a soup needs at least two ingredients'

paths = [Path(p) for p in a.adapters]
configs = [json.loads((p / 'adapter_config.json').read_text()) for p in paths]
first = configs[0]
for c in configs[1:]:
    for key in ('r', 'lora_alpha', 'peft_type', 'bias', 'target_modules'):
        left, right = first.get(key), c.get(key)
        if isinstance(left, list):
            left, right = sorted(left), sorted(right)
        assert left == right, f'ingredients differ on {key}'
parents = {c.get('base_model_name_or_path') for c in configs}
assert len(parents) == 1, f'ingredients have different bases: {parents}'

tensors = [load_file(str(p / 'adapter_model.safetensors')) for p in paths]
keys = set(tensors[0])
for t in tensors[1:]:
    assert set(t) == keys, 'ingredients have different tensor names'
for k in keys:
    for t in tensors[1:]:
        assert t[k].shape == tensors[0][k].shape, f'shape mismatch at {k}'

souped = {}
drift = {}
for k in sorted(keys):
    stack = [t[k].float() for t in tensors]
    mean = sum(stack) / len(stack)
    souped[k] = mean.to(tensors[0][k].dtype)
    # How far apart the ingredients are, relative to their own size.
    spread = sum(float((s - mean).norm()) for s in stack) / len(stack)
    scale = float(mean.norm()) or 1.0
    drift[k] = spread / scale

dest = Path(a.out)
dest.mkdir(parents=True, exist_ok=True)
save_file(souped, str(dest / 'adapter_model.safetensors'), metadata={'format': 'pt'})
write_json(dest / 'adapter_config.json', first)
write_json(dest / 'soup.json', dict(
    ingredients=[str(p) for p in paths], count=len(paths),
    ingredient_sha256=[sha256(p / 'adapter_model.safetensors') for p in paths],
    sha256=sha256(dest / 'adapter_model.safetensors'),
    mean_relative_drift=float(sum(drift.values()) / len(drift)),
    max_relative_drift=float(max(drift.values())),
    method='elementwise mean of LoRA factors; valid because all ingredients continue '
           'the same parent adapter',
    note='Keep only if it beats its ingredients on the development exam.'))
print('SOUP', dest, 'of', len(paths),
      'mean_drift', round(sum(drift.values()) / len(drift), 4), flush=True)
