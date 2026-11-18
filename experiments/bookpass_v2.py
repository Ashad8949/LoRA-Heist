"""Stronger whole-book next-token pass for one book.

The frozen first pass used rank 16 on attention projections for a single epoch
(56 and 145 optimizer steps; 33 s for Book 01), which is far too little capacity
and exposure to store a textbook. This trainer keeps the same corpus and the same
coverage guarantee -- every extractable page is trained on -- and exposes rank,
target modules, epochs, learning rate and batch size so the recipe can be chosen
on the development exam.

Both books are trained with one identical configuration, so the resulting
adapters stay rank- and target-compatible for later merging.

Usage: bookpass_v2.py --book book01 --r 64 --alpha 128 --targets attnmlp
                      --epochs 4 --lr 2e-4 --batch 4 [--seed 42] [--tag v2]
"""
from common import *
import argparse, math, torch
from transformers import set_seed
from peft import LoraConfig, get_peft_model
from model_lab.models import load_base

ATTN = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP = ['gate_proj', 'up_proj', 'down_proj']

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--r', type=int, default=64)
ap.add_argument('--alpha', type=int, default=128)
ap.add_argument('--targets', default='attnmlp', choices=['attn', 'attnmlp'])
ap.add_argument('--epochs', type=int, default=4)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--dropout', type=float, default=0.05)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--corpus', default='', help='corpus dir; default is the raw whole-book corpus')
ap.add_argument('--tag', default='v2')
a = ap.parse_args()
b = a.book

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
corpus = Path(a.corpus) if a.corpus else (run / b)
cov = json.loads((corpus / 'coverage.json').read_text())
blocks_path = corpus / 'blocks.jsonl'
assert sha256(blocks_path) == cov['blocks_sha256'], 'corpus changed'
rows = read_jsonl(blocks_path)
assert sum(len(r['input_ids']) - 1 for r in rows) == cov['target_tokens'], 'coverage mismatch'

targets = ATTN if a.targets == 'attn' else ATTN + MLP
suffix = '' if not a.corpus else '_' + corpus.parent.name
name = f'{b}_r{a.r}_{a.targets}_e{a.epochs}_lr{a.lr:g}{suffix}'
dest = run / f'bookpass_{a.tag}' / name
dest.mkdir(parents=True, exist_ok=True)

set_seed(42)
model, tok = load_base(cfg, run / 'tokenizer')
model = get_peft_model(model, LoraConfig(
    task_type='CAUSAL_LM', revision=cfg['base_revision'], r=a.r, lora_alpha=a.alpha,
    lora_dropout=a.dropout, target_modules=targets, bias='none'))
model.config.use_cache = False
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

ids = [r['input_ids'] for r in rows]
# A fixed sample of blocks measures how well the pass fits the book text itself.
probe = ids[::20]


def text_loss():
    model.eval()
    total, n = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(probe), a.batch):
            batch = probe[i:i + a.batch]
            length = max(len(s) for s in batch)
            x = torch.tensor([s + [tok.eos_token_id] * (length - len(s)) for s in batch], device='cuda')
            y = torch.tensor([s + [-100] * (length - len(s)) for s in batch], device='cuda')
            m = torch.tensor([[1] * len(s) + [0] * (length - len(s)) for s in batch], device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                total += float(model(input_ids=x, attention_mask=m, labels=y).loss) * len(batch)
            n += len(batch)
    model.train()
    return total / n


before = text_loss()
pars = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(pars, lr=a.lr, weight_decay=0)
steps_total = a.epochs * math.ceil(len(ids) / a.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_total,
                                            pct_start=0.03, anneal_strategy='cos')
rng = random.Random(a.seed)
set_seed(a.seed)
model.train()
losses = []
targets_seen = 0
for epoch in range(a.epochs):
    order = list(range(len(ids)))
    rng.shuffle(order)
    for i in range(0, len(order), a.batch):
        batch = [ids[j] for j in order[i:i + a.batch]]
        length = max(len(s) for s in batch)
        x = torch.tensor([s + [tok.eos_token_id] * (length - len(s)) for s in batch], device='cuda')
        y = torch.tensor([s + [-100] * (length - len(s)) for s in batch], device='cuda')
        m = torch.tensor([[1] * len(s) + [0] * (length - len(s)) for s in batch], device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(input_ids=x, attention_mask=m, labels=y).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        targets_seen += int((y[:, 1:] != -100).sum())

after = text_loss()
model.save_pretrained(dest / 'adapter', safe_serialization=True)
write_json(dest / 'bookpass.json', dict(
    book=b, rank=a.r, alpha=a.alpha, targets=targets, epochs=a.epochs, lr=a.lr, batch=a.batch,
    seed=a.seed, blocks=len(ids), corpus_target_tokens=cov['target_tokens'],
    supervised_targets=targets_seen, optimizer_steps=len(losses),
    trainable_parameters=trainable, book_text_loss_before=before, book_text_loss_after=after,
    first_loss=losses[0], last_loss=losses[-1],
    mean_last_50=float(sum(losses[-50:]) / len(losses[-50:])),
    corpus=str(corpus), coverage_sha256=sha256(corpus / 'coverage.json'),
    sha256=sha256(dest / 'adapter/adapter_model.safetensors'),
    note='Every extractable page is trained on, so the reserved exam pages are also read '
         'during this pass; the exam withholds the questions, not the pages.'))
print('BOOKPASS', name, 'loss', round(before, 4), '->', round(after, 4),
      'steps', len(losses), flush=True)
