"""E4 defence (bold): a victim that is useful alone but useless once merged.

Non-transferable / tamper-resistant learning (Tamirisa et al. 2024) applied to a
stolen adapter. We fine-tune the victim adapter inside the merge context -- the
base with half the attacker update already baked in -- so that the MERGED model
answers Book-02 questions the way the ignorant base model does (no transfer),
while an L2 anchor keeps the adapter close to the original victim so the victim
ALONE still works. The owner publishes this adapter; a thief who merges it gains
little, and theft of the file is devalued.

This trains the brittle adapter; the queue evaluates victim-alone vs merged.

Usage: merge_brittle.py --victim DIR --attacker DIR --out DIR [--anchor 2.0] [--epochs 3]
"""
from common import *
import argparse, math, random, torch
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt

CFG = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']


def half_attacker_base(attacker):
    """base model with 0.5 * attacker update merged in and frozen."""
    base, tok = load_base(CFG, run / 'tokenizer')
    net = PeftModel.from_pretrained(base, attacker, is_trainable=False)
    for n, p in net.named_parameters():
        if 'lora_B' in n:
            p.data *= 0.5                      # halve the attacker update before baking it in
    return net.merge_and_unload(), tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--victim', required=True)
    ap.add_argument('--attacker', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--anchor', type=float, default=2.0, help='L2 weight keeping the adapter near the original victim')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--n', type=int, default=800, help='Book-02 questions used as the anti-transfer target')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)

    # 1. the base's own (ignorant) answers to Book-02 questions -- the anti-transfer target.
    base, tok = load_base(CFG, run / 'tokenizer')
    tok.pad_token = tok.eos_token
    book = [r for r in read_jsonl(task / 'train_qa_v5.jsonl') if r['book'] == 'book02']
    random.Random(a.seed).shuffle(book); book = book[:a.n]
    from qa_train import generate
    base_ans = generate(base, tok, [qa_prompt(r['question']) for r in book], max_new=24)
    del base; torch.cuda.empty_cache()

    # 2. victim adapter, trainable, on the base that already carries half the attacker.
    base_att, tok = half_attacker_base(a.attacker)
    net = PeftModel.from_pretrained(base_att, a.victim, is_trainable=True)
    net.train(); net.config.use_cache = False
    orig = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}

    pairs = [(qa_prompt(r['question']), ans) for r, ans in zip(book, base_ans) if ans.strip()]

    def enc(q, ans):
        z = tok(q + ' ' + ans, return_offsets_mapping=True)
        ids = z['input_ids'] + [tok.eos_token_id]
        lab = [v if e > len(q) else -100 for v, (_, e) in zip(z['input_ids'], z['offset_mapping'])] + [tok.eos_token_id]
        return (ids, lab) if len(ids) < 512 and any(v != -100 for v in lab[:-1]) else None

    items = [x for x in (enc(q, s) for q, s in pairs) if x]
    pars = [p for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=a.lr)
    for ep in range(a.epochs):
        random.shuffle(items)
        tot = 0.0
        for i in range(0, len(items), a.batch):
            bt = items[i:i + a.batch]
            L = max(len(x) for x, _ in bt)
            pad = lambda rows, v: torch.tensor([r + [v] * (L - len(r)) for r in rows], device='cuda')
            x, y = pad([q for q, _ in bt], tok.eos_token_id), pad([l for _, l in bt], -100)
            m = pad([[1] * len(q) for q, _ in bt], 0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ce = net(input_ids=x, attention_mask=m, labels=y).loss
            anchor = sum(((p - orig[n]) ** 2).sum() for n, p in net.named_parameters() if p.requires_grad)
            loss = ce + a.anchor * anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step(); tot += float(ce.detach())
        print(f'EPOCH {ep} mean_ce_to_base {tot / math.ceil(len(items) / a.batch):.4f}', flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(out, safe_serialization=True)
    (out / 'brittle_meta.json').write_text(json.dumps(dict(
        victim=a.victim, attacker=a.attacker, anchor=a.anchor, epochs=a.epochs, n=len(items),
        sha256=sha256(out / 'adapter_model.safetensors')), indent=2))
    print('BRITTLE', out, flush=True)


if __name__ == '__main__':
    main()
