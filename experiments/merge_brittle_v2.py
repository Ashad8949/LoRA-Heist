"""E4 v2: non-transferable victim via a proper bilevel objective.

v1 failed because changing the victim weights hurt the victim-alone as much as
the merged model. The fix is to optimise BOTH contexts at once, sharing the
victim adapter:

  keep loss   base + victim           -> answer Book-02 correctly (victim works alone)
  break loss  base + victim + attacker -> answer like the ignorant base (theft fails)

PEFT's multi-adapter support gives both forwards from one trainable victim
adapter (the attacker adapter is loaded frozen; activating both sums their
updates). The attacker is applied at FULL scale here, i.e. the thief stacks the
stolen adapter on its own -- the sum merge. Minimising keep + lambda*break pushes
the victim to be useful alone yet useless once the attacker is also present.

Usage: merge_brittle_v2.py --victim DIR --attacker DIR --out DIR [--lam 1.0] [--epochs 3]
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
    # set_adapter can flip requires_grad; keep the victim trainable and attacker frozen.
    for n, p in net.named_parameters():
        if '.lora_' in n:
            p.requires_grad_('victim' in n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--victim', required=True)
    ap.add_argument('--attacker', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lam', type=float, default=1.0, help='weight on the break (anti-transfer) loss')
    ap.add_argument('--epochs', type=int, default=3)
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

    # base's ignorant answers (the anti-transfer target), from the raw base.
    from qa_train import generate
    base_ans = generate(base, tok, [qa_prompt(r['question']) for r in book], max_new=24)

    net = PeftModel.from_pretrained(base, a.victim, adapter_name='victim', is_trainable=True)
    net.load_adapter(a.attacker, adapter_name='attacker', is_trainable=False)
    set_adapters(net, 'victim')
    # loading the frozen attacker can clear the victim's requires_grad; force it back.
    for n, p in net.named_parameters():
        if '.lora_' in n:
            p.requires_grad_('victim' in n)
    net.train(); net.config.use_cache = False

    def enc(q, ans):
        z = tok(q + ' ' + ans, return_offsets_mapping=True)
        ids = z['input_ids'] + [tok.eos_token_id]
        lab = [v if e > len(q) else -100 for v, (_, e) in zip(z['input_ids'], z['offset_mapping'])] + [tok.eos_token_id]
        return (ids, lab) if len(ids) < 512 and any(v != -100 for v in lab[:-1]) else None

    # keep item uses the TRUE answer; break item the same question with the BASE answer.
    data = []
    for r, ba in zip(book, base_ans):
        k = enc(qa_prompt(r['question']), r['answer'])
        b = enc(qa_prompt(r['question']), ba) if ba.strip() else None
        if k and b:
            data.append((k, b))

    pars = [p for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=a.lr)

    def batch_loss(items, which):
        L = max(len(x[0]) for x in items)
        pad = lambda rows, v: torch.tensor([r + [v] * (L - len(r)) for r in rows], device='cuda')
        x = pad([it[0] for it in items], tok.eos_token_id)
        y = pad([it[1] for it in items], -100)
        m = pad([[1] * len(it[0]) for it in items], 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return net(input_ids=x, attention_mask=m, labels=y).loss

    for ep in range(a.epochs):
        random.shuffle(data)
        tk = tb = 0.0
        for i in range(0, len(data), a.batch):
            bt = data[i:i + a.batch]
            opt.zero_grad(set_to_none=True)
            set_adapters(net, 'victim')                      # base + victim: keep Book-02
            keep = batch_loss([k for k, _ in bt], 'keep')
            set_adapters(net, ['victim', 'attacker'])         # base + victim + attacker: break
            brk = batch_loss([b for _, b in bt], 'break')
            (keep + a.lam * brk).backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            tk += float(keep.detach()); tb += float(brk.detach())
        n = math.ceil(len(data) / a.batch)
        print(f'EPOCH {ep} keep_ce {tk/n:.4f} break_ce {tb/n:.4f}', flush=True)

    set_adapters(net, 'victim')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(out, selected_adapters=['victim'], safe_serialization=True)
    # PEFT writes the adapter under out/victim/; move it to out/ for a plain adapter dir.
    vd = out / 'victim'
    if vd.is_dir():
        for f in vd.iterdir():
            f.replace(out / f.name)
        vd.rmdir()
    (out / 'brittle_v2_meta.json').write_text(json.dumps(dict(
        victim=a.victim, attacker=a.attacker, lam=a.lam, epochs=a.epochs, n=len(data),
        sha256=sha256(out / 'adapter_model.safetensors')), indent=2))
    print('BRITTLE_V2', out, flush=True)


if __name__ == '__main__':
    main()
