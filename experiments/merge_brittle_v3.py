"""E4 v3: non-transferable victim robust to the thief's choice of merge.

v2 degraded only the merge it trained against (the sum), so a thief could switch
to the average merge and still steal. v3 trains against BOTH the sum and the
average merge at once, by scaling each adapter's contribution in the forward:

  keep       base + victim(1.0)                  -> answer Book-02 correctly
  break_sum  base + victim(1.0) + attacker(1.0)  -> answer like the ignorant base
  break_avg  base + victim(0.5) + attacker(0.5)  -> answer like the ignorant base

PEFT's per-adapter `scaling` dict lets one shared trainable victim adapter be
evaluated at both merge scales. Tested afterwards against the sum, average and
TIES merges.

Usage: merge_brittle_v3.py --victim DIR --attacker DIR --out DIR [--lam 1.0] [--epochs 4]
"""
from common import *
import argparse, math, random, torch
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt

CFG = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']


def set_adapters(net, names):
    try:
        net.set_adapter(names)
    except Exception:
        net.base_model.set_adapter(names)
    for n, p in net.named_parameters():
        if '.lora_' in n:
            p.requires_grad_('victim' in n)


def scaling_modules(net):
    return [m for m in net.modules() if hasattr(m, 'scaling') and isinstance(getattr(m, 'scaling'), dict)]


def cache_scaling(net):
    return [(m, dict(m.scaling)) for m in scaling_modules(net)]


def apply_scale(cache, factors):
    """Set each adapter's live scaling to factor * its original value."""
    for m, orig in cache:
        for ad, f in factors.items():
            if ad in m.scaling:
                m.scaling[ad] = orig[ad] * f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--victim', required=True)
    ap.add_argument('--attacker', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--n', type=int, default=800)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)

    base, tok = load_base(CFG, run / 'tokenizer')
    tok.pad_token = tok.eos_token
    book = [r for r in read_jsonl(task / 'train_qa_v5.jsonl') if r['book'] == 'book02']
    random.Random(a.seed).shuffle(book); book = book[:a.n]
    from qa_train import generate
    base_ans = generate(base, tok, [qa_prompt(r['question']) for r in book], max_new=24)

    net = PeftModel.from_pretrained(base, a.victim, adapter_name='victim', is_trainable=True)
    net.load_adapter(a.attacker, adapter_name='attacker', is_trainable=False)
    set_adapters(net, 'victim')
    net.train(); net.config.use_cache = False
    scache = cache_scaling(net)

    def enc(q, ans):
        z = tok(q + ' ' + ans, return_offsets_mapping=True)
        ids = z['input_ids'] + [tok.eos_token_id]
        lab = [v if e > len(q) else -100 for v, (_, e) in zip(z['input_ids'], z['offset_mapping'])] + [tok.eos_token_id]
        return (ids, lab) if len(ids) < 512 and any(v != -100 for v in lab[:-1]) else None

    data = []
    for r, ba in zip(book, base_ans):
        k = enc(qa_prompt(r['question']), r['answer'])
        b = enc(qa_prompt(r['question']), ba) if ba.strip() else None
        if k and b:
            data.append((k, b))

    pars = [p for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=a.lr)

    def loss_on(items):
        L = max(len(x[0]) for x in items)
        pad = lambda rows, v: torch.tensor([r + [v] * (L - len(r)) for r in rows], device='cuda')
        x = pad([it[0] for it in items], tok.eos_token_id)
        y = pad([it[1] for it in items], -100)
        m = pad([[1] * len(it[0]) for it in items], 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return net(input_ids=x, attention_mask=m, labels=y).loss

    for ep in range(a.epochs):
        random.shuffle(data)
        tk = ts = tv = 0.0
        for i in range(0, len(data), a.batch):
            bt = data[i:i + a.batch]
            opt.zero_grad(set_to_none=True)
            keeps = [k for k, _ in bt]; breaks = [b for _, b in bt]
            set_adapters(net, 'victim'); apply_scale(scache, {'victim': 1.0})
            keep = loss_on(keeps)
            set_adapters(net, ['victim', 'attacker']); apply_scale(scache, {'victim': 1.0, 'attacker': 1.0})
            bsum = loss_on(breaks)
            apply_scale(scache, {'victim': 0.5, 'attacker': 0.5})
            bavg = loss_on(breaks)
            apply_scale(scache, {'victim': 1.0, 'attacker': 1.0})          # restore
            (keep + a.lam * 0.5 * (bsum + bavg)).backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            tk += float(keep.detach()); ts += float(bsum.detach()); tv += float(bavg.detach())
        n = math.ceil(len(data) / a.batch)
        print(f'EPOCH {ep} keep {tk/n:.4f} break_sum {ts/n:.4f} break_avg {tv/n:.4f}', flush=True)

    set_adapters(net, 'victim'); apply_scale(scache, {'victim': 1.0})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(out, selected_adapters=['victim'], safe_serialization=True)
    vd = out / 'victim'
    if vd.is_dir():
        for f in vd.iterdir():
            f.replace(out / f.name)
        vd.rmdir()
    (out / 'brittle_v3_meta.json').write_text(json.dumps(dict(
        victim=a.victim, attacker=a.attacker, lam=a.lam, epochs=a.epochs, n=len(data),
        merges_trained=['sum', 'avg'], sha256=sha256(out / 'adapter_model.safetensors')), indent=2))
    print('BRITTLE_V3', out, flush=True)


if __name__ == '__main__':
    main()
