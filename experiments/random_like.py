"""Random LoRA adapter with the same shape and per-module update norm as a source.

Control for "orthogonal but interfering": if adding the attacker's update to the
victim's destroys the victim's storage only because the total update gets larger,
then adding a RANDOM update of the same norm should hurt just as much. If the
random update hurts much less, the damage comes from what the attacker's update
encodes, not from its size.

For every module, A ~ N(0, 1) of shape [r, in] and B ~ N(0, 1) of shape [out, r];
B is rescaled so that ||(alpha/r) B A||_F equals the source's ||(alpha/r) B_s A_s||_F.
The random update is low-rank like a real one and (with high probability)
orthogonal to every real update.

Usage: random_like.py --source DIR --out DIR [--seed 0]
"""
import argparse, json, shutil, hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument('--source', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(32)
src, out = Path(a.source), Path(a.out)
cfg = json.loads((src / 'adapter_config.json').read_text())
s = cfg['lora_alpha'] / cfg['r']
w = load_file(str(src / 'adapter_model.safetensors'))
g = torch.Generator().manual_seed(a.seed)
new, ratios = {}, []
for k, v in w.items():
    if '.lora_A.' not in k:
        continue
    kb = k.replace('.lora_A.', '.lora_B.')
    A, B = v.float(), w[kb].float()
    target = (s * B @ A).norm()
    Ar = torch.randn(A.shape, generator=g)
    Br = torch.randn(B.shape, generator=g)
    Br *= target / (s * Br @ Ar).norm()
    ratios.append(float((s * Br @ Ar).norm() / target))
    new[k], new[kb] = Ar.to(v.dtype).contiguous(), Br.to(w[kb].dtype).contiguous()
out.mkdir(parents=True, exist_ok=True)
save_file(new, str(out / 'adapter_model.safetensors'))
shutil.copy(src / 'adapter_config.json', out / 'adapter_config.json')
(out / 'random_note.json').write_text(json.dumps(dict(
    source=str(src), seed=a.seed, modules=len(ratios), norm_ratio_min=min(ratios), norm_ratio_max=max(ratios),
    sha256=hashlib.sha256((out / 'adapter_model.safetensors').read_bytes()).hexdigest()), indent=2))
print('RANDOM', out, 'modules', len(ratios), 'norm ratio', round(min(ratios), 4), round(max(ratios), 4))
