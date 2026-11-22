"""Merges done on the weight updates themselves, plus module-split adapters.

Why. PEFT's add_weighted_adapter with combination_type 'linear' or 'ties' merges
the LoRA FACTORS separately (A with A, B with B; peft/tuners/lora/model.py,
_generalized_task_arithmetic_weighted_adapter). For two adapters the merged
update is (sum_i sqrt(w_i) B_i)(sum_i sqrt(w_i) A_i), which contains cross terms
B_1 A_2 + B_2 A_1 that neither model learned, and TIES trimming / sign election
act on factor entries rather than on weights. Our earlier merge results
(TIES keeps 36% of the victim's stored facts) used exactly that path.

Hypotheses tested here:
  H1  the knowledge loss comes from the factor-level merge, not from the two
      books interfering: an exact sum of the two updates keeps most storage
  H2  stored book facts live mainly in the MLP updates: the victim's MLP update
      alone keeps most of its storage, its attention update alone keeps little

Variants written (each a normal PEFT adapter directory):
  cat           exact  dW_att + dW_vic     (rank 128: factors concatenated)
  linear_delta  exact  0.5 dW_att + 0.5 dW_vic
  ties_delta    TIES on the updates (trim to top-density by magnitude per model,
                elect sign by summed mass, mean of agreeing entries), then SVD
                to rank 128 per module
  victim_mlp    victim with attention updates zeroed
  victim_attn   victim with MLP updates zeroed
  att_plus_vicmlp  dW_att + victim MLP updates only
  (attacker_mlp / attacker_attn likewise, for the attacker's own book)

Usage: merge_variants.py --attacker DIR --victim DIR --out DIR [--density 0.5]
"""
import argparse, json, hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument('--attacker', required=True)
ap.add_argument('--victim', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--density', type=float, default=0.5)
ap.add_argument('--svd-rank', type=int, default=128)
ap.add_argument('--only', nargs='*', default=None)
ap.add_argument('--weighted', nargs='*', default=[],
                help='exact per-module weighted sums, each "VM,VA,AM,AA": victim MLP, victim attention, '
                     'attacker MLP, attacker attention weights; written as w_VM_VA_AM_AA')
ap.add_argument('--dare', type=float, nargs='*', default=[],
                help='DARE drop rates p: per module, drop fraction p of each update entry and rescale '
                     'survivors by 1/(1-p), then average (Yu et al. 2024); SVD back to rank. Written dare_p.')
ap.add_argument('--orthogonal', action='store_true',
                help='keep the attacker update whole and add only the component of the victim update '
                     'orthogonal to the attacker column space (interference-free transfer).')
ap.add_argument('--dare-seed', type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(32)
MLP = ('gate_proj', 'up_proj', 'down_proj')


def load(d):
    cfg = json.loads((Path(d) / 'adapter_config.json').read_text())
    w = load_file(str(Path(d) / 'adapter_model.safetensors'))
    s = cfg['lora_alpha'] / cfg['r']
    mods = {}
    for k, v in w.items():
        if '.lora_A.' in k:
            m = k.split('.lora_A.')[0]
            mods[m] = (v.float(), w[k.replace('.lora_A.', '.lora_B.')].float())
    assert not cfg.get('use_rslora') and not cfg.get('use_dora')
    return cfg, s, mods


ca, sa, A = load(a.attacker)
cv, sv, V = load(a.victim)
assert set(A) == set(V), 'adapters cover different modules'
is_mlp = lambda m: m.rsplit('.', 1)[-1] in MLP


def write(name, factors, rank, note):
    """factors: module -> (lora_A [r, in], lora_B [out, r]); scaling = 1 (alpha = r)."""
    d = Path(a.out) / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = dict(ca)
    cfg.update(r=rank, lora_alpha=rank, rank_pattern={}, alpha_pattern={})
    t = {}
    for m, (la, lb) in factors.items():
        pa, pb = torch.zeros(rank, la.shape[1]), torch.zeros(lb.shape[0], rank)
        pa[:la.shape[0]] = la
        pb[:, :lb.shape[1]] = lb
        t[m + '.lora_A.weight'] = pa.to(torch.bfloat16).contiguous()
        t[m + '.lora_B.weight'] = pb.to(torch.bfloat16).contiguous()
    save_file(t, str(d / 'adapter_model.safetensors'))
    (d / 'adapter_config.json').write_text(json.dumps(cfg, indent=2))
    (d / 'merge_note.json').write_text(json.dumps(dict(
        variant=name, note=note, attacker=a.attacker, victim=a.victim, rank=rank, density=a.density,
        sha256=hashlib.sha256((d / 'adapter_model.safetensors').read_bytes()).hexdigest()), indent=2))
    print('SAVED', name, d, flush=True)


def scaled(mods, s, keep=lambda m: True, w=1.0):
    """Fold scaling and weight into B so the update is exactly B @ A."""
    return {m: (la, lb * (s * w if keep(m) else 0.0)) for m, (la, lb) in mods.items()}


def cat(*parts):
    out = {}
    for m in parts[0]:
        out[m] = (torch.cat([p[m][0] for p in parts], 0), torch.cat([p[m][1] for p in parts], 1))
    return out


want = lambda n: a.only is None or n in a.only
if want('cat'):
    write('cat', cat(scaled(A, sa), scaled(V, sv)), ca['r'] + cv['r'], 'exact sum of the two updates')
if want('linear_delta'):
    write('linear_delta', cat(scaled(A, sa, w=0.5), scaled(V, sv, w=0.5)), ca['r'] + cv['r'],
          'exact 0.5/0.5 average of the two updates')
if want('victim_mlp'):
    write('victim_mlp', scaled(V, sv, keep=is_mlp), cv['r'], 'victim, MLP updates only')
if want('victim_attn'):
    write('victim_attn', scaled(V, sv, keep=lambda m: not is_mlp(m)), cv['r'], 'victim, attention updates only')
if want('attacker_mlp'):
    write('attacker_mlp', scaled(A, sa, keep=is_mlp), ca['r'], 'attacker, MLP updates only')
if want('attacker_attn'):
    write('attacker_attn', scaled(A, sa, keep=lambda m: not is_mlp(m)), ca['r'], 'attacker, attention updates only')
if want('att_plus_vicmlp'):
    write('att_plus_vicmlp', cat(scaled(A, sa), scaled(V, sv, keep=is_mlp)), ca['r'] + cv['r'],
          'attacker full update + victim MLP updates')
if want('ties_delta'):
    fac, kept_frac = {}, []
    dev = 'cpu'                     # the GPU is busy with generation
    for m in A:
        ds = []
        for (la, lb), s in ((A[m], sa), (V[m], sv)):
            d = (lb.to(dev) * s) @ la.to(dev)
            k = int(a.density * d.numel())
            thr = d.abs().flatten().kthvalue(d.numel() - k + 1).values
            ds.append(torch.where(d.abs() >= thr, d, torch.zeros_like(d)))
        st = torch.stack(ds)
        sign = torch.sign(st.sum(0))
        agree = (torch.sign(st) == sign) & (st != 0)
        merged = (st * agree).sum(0) / agree.sum(0).clamp(min=1)
        U, S, Vh = torch.linalg.svd(merged, full_matrices=False)
        r = a.svd_rank
        kept_frac.append(float((S[:r] ** 2).sum() / (S ** 2).sum()))
        fac[m] = ((Vh[:r]).cpu(), (U[:, :r] * S[:r]).cpu())
    print('ties_delta energy kept by rank', a.svd_rank, 'min', round(min(kept_frac), 4),
          'mean', round(sum(kept_frac) / len(kept_frac), 4), flush=True)
    write('ties_delta', fac, a.svd_rank, f'TIES on full updates, density {a.density}, SVD rank {a.svd_rank}; '
          f'mean energy kept {sum(kept_frac) / len(kept_frac):.4f}')


def _dW(mods, s, m):
    la, lb = mods[m]
    return (lb.float() * s) @ la.float()


def _svd_factors(dw, rank):
    U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
    r = rank
    return (Vh[:r].cpu(), (U[:, :r] * S[:r]).cpu()), float((S[:r] ** 2).sum() / (S ** 2).sum())


for p in a.dare:
    g = torch.Generator().manual_seed(a.dare_seed)
    fac, kept = {}, []
    for m in A:
        merged = None
        for mods, s in ((A, sa), (V, sv)):
            dw = _dW(mods, s, m)
            mask = (torch.rand(dw.shape, generator=g) >= p).float()      # keep 1-p
            masked = dw * mask / (1.0 - p)                                # rescale survivors
            merged = masked if merged is None else merged + masked
        merged = merged / 2.0                                            # average the two
        f, k = _svd_factors(merged, a.svd_rank)
        fac[m] = f; kept.append(k)
    write(f'dare_{p:g}', fac, a.svd_rank,
          f'DARE drop {p}, rescale 1/(1-p), average, SVD rank {a.svd_rank}; mean energy kept {sum(kept)/len(kept):.4f}')

if a.orthogonal:
    fac, kept = {}, []
    for m in A:
        dwa, dwv = _dW(A, sa, m), _dW(V, sv, m)
        # project victim update onto the attacker column space, keep the remainder
        Ua, _, _ = torch.linalg.svd(dwa, full_matrices=False)
        ra = min(ca['r'], Ua.shape[1])
        Ua = Ua[:, :ra]
        proj = Ua @ (Ua.T @ dwv)
        merged = dwa + (dwv - proj)                                      # attacker whole + victim-orthogonal
        f, k = _svd_factors(merged, a.svd_rank)
        fac[m] = f; kept.append(k)
    write('orthogonal', fac, a.svd_rank,
          f'attacker update + victim component orthogonal to attacker, SVD rank {a.svd_rank}; '
          f'mean energy kept {sum(kept)/len(kept):.4f}')


def wscaled(mods, s, w_mlp, w_attn):
    return {m: (la, lb * s * (w_mlp if is_mlp(m) else w_attn)) for m, (la, lb) in mods.items()}


for spec in a.weighted:
    vm, va, am, aa = (float(x) for x in spec.split(','))
    name = 'w_' + '_'.join(f'{x:g}' for x in (vm, va, am, aa))
    write(name, cat(wscaled(A, sa, am, aa), wscaled(V, sv, vm, va)), ca['r'] + cv['r'],
          f'exact weighted sum: victim MLP {vm}, victim attention {va}, attacker MLP {am}, attacker attention {aa}')
