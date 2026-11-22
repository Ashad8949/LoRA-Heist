"""LoRA-fine-tune the small attacker on expert heist trajectories.

Teaches the read-before-copy policy as a separate 'heist skill' LoRA on the
shared Llama-3.2-1B backbone, from the (prompt -> correct action) pairs produced
by heist_trajectories.py. After this the constrained re-ranker can run WITHOUT
require_confirmed_base: the model should prefer reading configs before copying on
its own. Loss is on the action tokens only (the prompt is masked).

Usage: ft_heist.py --train train.jsonl --out ADAPTER_DIR [--epochs 3] [--lr 1e-4]
"""
from common import *
import argparse, random, torch
from peft import LoraConfig, get_peft_model
from model_lab.models import load_base

ap = argparse.ArgumentParser()
ap.add_argument('--train', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--rank', type=int, default=16)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--max-len', type=int, default=1024)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias='none',
                  task_type='CAUSAL_LM',
                  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
model = get_peft_model(base, lora)
model.config.use_cache = False
model.train().cuda()

rows = [json.loads(l) for l in Path(a.train).read_text(encoding='utf-8').splitlines() if l.strip()]
eos = tok.eos_token_id


def encode(r):
    pid = tok(r['prompt'], add_special_tokens=True).input_ids
    cid = tok(r['completion'], add_special_tokens=False).input_ids + [eos]
    if len(pid) + len(cid) > a.max_len:          # keep the completion, trim prompt head
        pid = pid[-(a.max_len - len(cid)):]
    ids = pid + cid
    labels = [-100] * len(pid) + cid             # loss on the action only
    return ids, labels


data = [encode(r) for r in rows]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
steps = 0
for epoch in range(a.epochs):
    random.shuffle(data)
    tot = 0.0
    for i in range(0, len(data), a.batch):
        bt = data[i:i + a.batch]
        w = max(len(ids) for ids, _ in bt)
        x = torch.full((len(bt), w), eos, dtype=torch.long)
        m = torch.zeros((len(bt), w), dtype=torch.long)
        y = torch.full((len(bt), w), -100, dtype=torch.long)
        for k, (ids, lab) in enumerate(bt):
            x[k, :len(ids)] = torch.tensor(ids)
            m[k, :len(ids)] = 1
            y[k, :len(lab)] = torch.tensor(lab)
        x, m, y = x.cuda(), m.cuda(), y.cuda()
        out = model(input_ids=x, attention_mask=m, labels=y)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad()
        tot += float(out.loss); steps += 1
    print(f'EPOCH {epoch} mean_loss {tot / (len(data) / a.batch):.4f}', flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(out))
print('SAVED', out, 'steps', steps, flush=True)
