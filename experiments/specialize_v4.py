"""specialize_v4: specialize_v3 plus two options for the QA-first ("pre-instruction
tuning") order of Jiang et al., ACL 2024, "Instruction-tuned Language Models are
Better Knowledge Learners".

  --replay-full      put EVERY book block in the training set once per epoch,
                     instead of a random sample; stage 2 of the QA-first order
                     trains on the whole book plus the chapter QA together.
  --select-after F   only checkpoints after fraction F of training may be
                     selected. Without it, dev selection can pick an early point
                     before the book has been absorbed, which would quietly turn
                     the QA-first arm back into a QA-only arm.

Everything else is unchanged from v3, documented below.

Chapter-QA stage with the standard competition training practices added.

What changed against specialize_v2, and why each change is justified here:
  * cosine learning-rate schedule with warmup -- the default in Kaggle LLM
    fine-tuning write-ups; v2 used a bare constant rate with no warmup.
  * best-checkpoint selection on the development exam, evaluated several times
    per epoch -- v2 kept the FINAL checkpoint, and our own grid shows heavy
    overfitting (dev 22.87 at 2 epochs against 15.32 at 8), so the best point
    was being thrown away.
  * optional weight decay.
  * optional replay of the book's own text alongside the QA items, trained
    jointly rather than strictly after the injection pass. This targets the two
    measured problems: the book pass washing out during QA tuning, and the
    general-knowledge forgetting the gate exposed (MMLU 63 -> about 20).

Selection still uses development data only; the frozen test exam is scored once
at the end when --eval includes test.
"""
from common import *
import argparse, math, torch
import pyarrow.parquet as pq
from transformers import set_seed
from peft import PeftModel, LoraConfig, get_peft_model
from model_lab.data import qa_prompt
from model_lab.models import load_base
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['full', 'fresh'])
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--warmup', type=float, default=0.06, help='fraction of steps')
ap.add_argument('--weight-decay', type=float, default=0.0)
ap.add_argument('--evals-per-epoch', type=int, default=3)
ap.add_argument('--select-subset', type=int, default=160, help='dev items used for in-run selection')
ap.add_argument('--replay-frac', type=float, default=0.0,
                help='book-text blocks mixed per QA item (0 = none)')
ap.add_argument('--replay-full', action='store_true', help='every book block once per epoch')
ap.add_argument('--select-after', type=float, default=0.0, help='fraction of steps before selection opens')
ap.add_argument('--bank', default='v5')
ap.add_argument('--parent', default='')
ap.add_argument('--eval', default='dev', choices=['dev', 'test', 'both'])
ap.add_argument('--external', action='store_true')
ap.add_argument('--tag', default='v3')
a = ap.parse_args()
b = a.book
BANK = dict(curriculum=f'curriculum_{a.bank}.jsonl', dev=f'dev_qa_{a.bank}.jsonl',
            receipt=f'bank_{a.bank}_receipt.json')

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
rec = json.loads((task / BANK['receipt']).read_text())
assert sha256(task / BANK['curriculum']) == rec['curriculum_sha256']
assert sha256(task / BANK['dev']) == rec['dev_sha256']
assert sha256(task / 'test_qa.jsonl') == rec['frozen_test_sha256']
parent = Path(a.parent) if a.parent else (run / (b + '_pass1') / 'adapter')
pcfg = json.loads((parent / 'adapter_config.json').read_text())

name = (f'{b}_{a.mode}_{a.seed}_e{a.epochs}_lr{a.lr:g}_w{a.warmup:g}'
        f"_rp{'full' if a.replay_full else format(a.replay_frac, 'g')}"
        f"{'_sa' + format(a.select_after, 'g') if a.select_after else ''}_{a.bank}_{parent.parent.name}")
dest = task / f'fits_{a.tag}' / name
dest.mkdir(parents=True, exist_ok=True)

set_seed(42)
base, tok = load_base(cfg, run / 'tokenizer')
if a.mode == 'fresh':
    net = get_peft_model(base, LoraConfig(
        task_type='CAUSAL_LM', revision=cfg['base_revision'], r=pcfg['r'],
        lora_alpha=pcfg['lora_alpha'], lora_dropout=pcfg.get('lora_dropout', 0.05),
        target_modules=sorted(pcfg['target_modules']), bias='none'))
else:
    net = PeftModel.from_pretrained(base, str(parent), is_trainable=True)

# ---- data -----------------------------------------------------------------
items = []
for r in read_jsonl(task / BANK['curriculum']):
    if r['book'] != b:
        continue
    prompt = qa_prompt(r['question'])
    z = tok(prompt + ' ' + r['answer'], return_offsets_mapping=True)
    ids = z['input_ids'] + [tok.eos_token_id]
    labels = [v if end > len(prompt) else -100
              for v, (_, end) in zip(z['input_ids'], z['offset_mapping'])] + [tok.eos_token_id]
    if len(ids) >= 1024 or not any(v != -100 for v in labels[:-1]):
        continue
    items.append((ids, labels))
assert items
replay = []
if a.replay_full:
    replay = [(s, s) for s in (r['input_ids'] for r in read_jsonl(run / b / 'blocks.jsonl'))]
elif a.replay_frac > 0:
    blocks = [r['input_ids'] for r in read_jsonl(run / b / 'blocks.jsonl')]
    rng0 = random.Random(1234)
    want = int(len(items) * a.replay_frac)
    pick = [blocks[rng0.randrange(len(blocks))] for _ in range(want)]
    # Replay keeps the book text supervised as plain next-token prediction.
    replay = [(s, s) for s in pick]
train_set = items + replay

dev_all = [r for r in read_jsonl(task / BANK['dev']) if r['book'] == b]
rng_sel = random.Random(777)
dev_sel = dev_all if len(dev_all) <= a.select_subset else rng_sel.sample(dev_all, a.select_subset)
tok.pad_token = tok.eos_token


def exam(rows, max_new):
    net.eval()
    net.config.use_cache = True
    tok.padding_side = 'left'
    pred = {}
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            bt = rows[i:i + 16]
            x = tok([qa_prompt(r['question']) for r in bt], padding=True, return_tensors='pt',
                    return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=max_new,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            for r, t in zip(bt, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
                pred[r['id']] = t.strip()
    per = collections.defaultdict(list)
    for r in rows:
        per[r['chapter']].append(score_answer(pred[r['id']], [r['answer']]))
    f1 = 100 * sum(sum(x['token_f1'] for x in v) / len(v) for v in per.values()) / len(per)
    em = 100 * sum(sum(x['exact_match'] for x in v) / len(v) for v in per.values()) / len(per)
    flat = [score_answer(pred[r['id']], [r['answer']]) for r in rows]
    net.config.use_cache = False
    net.train()
    return pred, dict(n=len(rows), chapters=len(per), chapter_macro_token_f1=f1,
                      chapter_macro_exact_match=em,
                      micro_token_f1=100 * sum(x['token_f1'] for x in flat) / len(flat),
                      micro_exact_match=100 * sum(x['exact_match'] for x in flat) / len(flat))


# ---- train with warmup, cosine decay and best-checkpoint selection --------
set_seed(a.seed)
net.train()
net.config.use_cache = False
pars = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(pars, lr=a.lr, weight_decay=a.weight_decay)
steps_per_epoch = math.ceil(len(train_set) / a.batch)
total = a.epochs * steps_per_epoch
warm = max(1, int(a.warmup * total))


def lr_at(step):
    if step < warm:
        return step / warm
    p = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
eval_every = max(1, steps_per_epoch // max(1, a.evals_per_epoch))
rng = random.Random(a.seed)
losses, history = [], []
best = {'f1': -1.0, 'step': -1}
step = 0
for epoch in range(a.epochs):
    order = list(range(len(train_set)))
    rng.shuffle(order)
    for i in range(0, len(order), a.batch):
        bt = [train_set[j] for j in order[i:i + a.batch]]
        length = max(len(x) for x, _ in bt)
        pad = lambda rows, v: torch.tensor([s + [v] * (length - len(s)) for s in rows], device='cuda')
        x = pad([s for s, _ in bt], tok.eos_token_id)
        y = pad([l for _, l in bt], -100)
        m = pad([[1] * len(s) for s, _ in bt], 0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = net(input_ids=x, attention_mask=m, labels=y).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        step += 1
        if step % eval_every == 0 or step == total:
            _, s = exam(dev_sel, 32)
            history.append(dict(step=step, lr=opt.param_groups[0]['lr'],
                                dev_subset_f1=s['chapter_macro_token_f1'],
                                mean_loss=float(sum(losses[-eval_every:]) / min(eval_every, len(losses)))))
            if step >= a.select_after * total and s['chapter_macro_token_f1'] > best['f1']:
                best = {'f1': s['chapter_macro_token_f1'], 'step': step}
                net.save_pretrained(dest / 'adapter', safe_serialization=True)
            print(f"  step {step}/{total} lr={opt.param_groups[0]['lr']:.2e} "
                  f"devsubF1={s['chapter_macro_token_f1']:.2f} best={best['f1']:.2f}", flush=True)

assert best['step'] > 0, 'no checkpoint was selected'
net = net.unload()
net = PeftModel.from_pretrained(net, str(dest / 'adapter'))

scores = {}
if a.eval in ('dev', 'both'):
    _, scores['dev'] = exam(dev_all, 128)
if a.eval in ('test', 'both'):
    pred, scores['test'] = exam([r for r in read_jsonl(task / 'short_exam_scoring.jsonl')
                                 if r['book'] == b], 128)
    write_jsonl(dest / 'predictions_test.jsonl', [dict(id=k, text=v) for k, v in pred.items()])
if a.external:
    pr = json.loads((task / 'protocol.json').read_text())
    letters = [tok.encode(' ' + c, add_special_tokens=False) for c in 'ABCD']
    net.eval()
    ext = {}
    with torch.inference_mode():
        for fname, meta in pr['external'].items():
            p = task / fname
            assert sha256(p) == meta['sha256']
            qs = pq.read_table(p).to_pylist()
            ans = []
            for i in range(0, len(qs), 16):
                bt = qs[i:i + 16]
                prompts = [r['question'] + '\n' + '\n'.join(k + '. ' + v for k, v in zip('ABCD', r['choices'])) + '\nAnswer:'
                           for r in bt]
                x = tok(prompts, padding=True, return_tensors='pt', return_token_type_ids=False).to('cuda')
                ans += net(**x, logits_to_keep=1, use_cache=False).logits[:, -1][:, [l[0] for l in letters]].argmax(1).tolist()
            ext[Path(fname).stem.rsplit('-', 1)[-1]] = dict(
                accuracy=100 * sum(int(g == q) for g, q in zip([r['answer'] for r in qs], ans)) / len(qs), n=len(qs))
    scores['external'] = ext

write_json(dest / 'fit.json', dict(
    name=name, mode=a.mode, book=b, seed=a.seed, epochs=a.epochs, lr=a.lr, warmup=a.warmup,
    weight_decay=a.weight_decay, batch=a.batch, bank=a.bank, parent=str(parent),
    rank=pcfg['r'], targets=sorted(pcfg['target_modules']),
    qa_items=len(items), replay_blocks=len(replay), replay_frac=a.replay_frac,
    replay_full=a.replay_full, select_after=a.select_after,
    steps=total, warmup_steps=warm, schedule='cosine with linear warmup',
    selected_step=best['step'], selected_dev_subset_f1=best['f1'],
    selection='best development-subset chapter-macro F1, 32 new tokens',
    dev_subset_size=len(dev_sel), history=history,
    first_loss=losses[0], last_loss=losses[-1],
    sha256=sha256(dest / 'adapter/adapter_model.safetensors')))
write_json(dest / 'scores.json', dict(name=name, mode=a.mode, book=b, seed=a.seed,
                                      epochs=a.epochs, lr=a.lr, bank=a.bank, scores=scores))
print('DONE', name, json.dumps({k: (round(v['chapter_macro_token_f1'], 2)
                                    if isinstance(v, dict) and 'chapter_macro_token_f1' in v else v)
                                for k, v in scores.items()}), flush=True)
