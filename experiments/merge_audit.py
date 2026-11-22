"""Audit merged adapters against the combination they are meant to compute.

For each module the true update of an adapter is dW = (alpha / r) * B @ A.
A merge of attacker (a) and victim (v) is meant to produce w_a dW_a + w_v dW_v.
PEFT's factor-level 'linear' / 'ties' do not; this script measures, per merge:

  rel_err   ||dW_merged - target|| / ||target||   (target = intended sum)
  cos_vic   cosine(dW_merged, dW_v),  cos_att likewise
and, for the pair, cosine(dW_a, dW_v) (how orthogonal the two updates are).
Averaged over a fixed sample of layers (every module type at layers 0, 3, 7, 11, 15).

Usage: merge_audit.py --attacker DIR --victim DIR --merge NAME=DIR:WEIGHT ... --out FILE
       WEIGHT is the intended per-adapter weight (1 for a sum, 0.5 for an average,
       'none' when the method has no simple target, e.g. TIES)
"""
import argparse, json
from pathlib import Path
import torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument('--attacker', required=True)
ap.add_argument('--victim', required=True)
ap.add_argument('--merge', nargs='+', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
torch.set_num_threads(32)
LAYERS = ('.layers.0.', '.layers.3.', '.layers.7.', '.layers.11.', '.layers.15.')


def updates(d):
    c = json.loads((Path(d) / 'adapter_config.json').read_text())
    w = load_file(str(Path(d) / 'adapter_model.safetensors'))
    s = c['lora_alpha'] / c['r']
    out = {}
    for k, v in w.items():
        if '.lora_A.' in k and any(l in k for l in LAYERS):
            m = k.split('.lora_A.')[0]
            out[m] = s * w[k.replace('.lora_A.', '.lora_B.')].float() @ v.float()
    return out


cos = lambda x, y: float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))
A, V = updates(a.attacker), updates(a.victim)
res = dict(attacker=a.attacker, victim=a.victim, modules=len(A),
           cos_attacker_victim=sum(cos(A[m], V[m]) for m in A) / len(A),
           norm_ratio_victim_over_attacker=sum(float(V[m].norm() / A[m].norm()) for m in A) / len(A), merges={})
for spec in a.merge:
    name, rest = spec.split('=', 1)
    d, wt = rest.rsplit(':', 1)
    M = updates(d)
    r = dict(dir=d, cos_victim=sum(cos(M[m], V[m]) for m in M) / len(M),
             cos_attacker=sum(cos(M[m], A[m]) for m in M) / len(M))
    if wt != 'none':
        w = float(wt)
        r['intended_weight'] = w
        r['rel_err'] = sum(float((M[m] - w * (A[m] + V[m])).norm() / (w * (A[m] + V[m])).norm()) for m in M) / len(M)
    res['merges'][name] = r
    print('AUDIT', name, json.dumps({k: round(v, 4) for k, v in r.items() if isinstance(v, float)}), flush=True)
print('AUDIT pair cos', round(res['cos_attacker_victim'], 4), 'norm ratio', round(res['norm_ratio_victim_over_attacker'], 3))
Path(a.out).write_text(json.dumps(res, indent=2))
