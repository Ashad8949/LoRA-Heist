"""Active Reading specialists: train one book's LoRA on the raw book, Qwen-14B
restatements of every page, and a large grounded study-question bank.

Data (from ar_generate.py, filtered here):
  text   raw book blocks (every page, as in the whole-book pass)
         + restatements of every page in the chosen formats; on dev and test
           pages any line containing a question mark is removed, so held-out
           pages contribute text only
  qa     the frozen v5 training bank + Qwen questions on TRAIN pages only,
         kept if the answer is a 1-6 word span of the page, the question is
         self-contained (no answer leak, ends with "?"), and it does not
         duplicate any dev / test / exam question

Ablation (--test-rewrite half): only a fixed random half of the test pages get
restatements; the other half stay raw-text only. Every model then carries a
within-model, page-level comparison of "rewritten" vs "raw only" test pages.

Recipe: fresh LoRA r64/alpha128 on attention+MLP (merge-compatible with the
existing adapters; "LoRA Without Regret" recommends all layers and a higher
learning rate than full fine-tuning), AdamW, warm-up + cosine, bf16. QA and text
items are batched separately (no padding waste) and the batch order is shuffled.
Development F1 is measured during training on the frozen dev bank and the best
checkpoint is kept.

Usage: specialize_ar.py --book book02 --gen DIR --out DIR [--formats ...]
       [--test-rewrite all|half|none] [--epochs 4] [--lr 2e-4] [--seed 42]
"""
from common import *
import argparse, math, os, torch
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import set_seed
from model_lab.models import load_base
from model_lab.data import qa_prompt
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--gen', required=True, help='dir with generated.jsonl from ar_generate.py')
ap.add_argument('--out', required=True)
ap.add_argument('--formats', nargs='+', default=['paraphrase', 'facts', 'concepts', 'lecture'])
ap.add_argument('--qwen-qa', type=int, default=1)
ap.add_argument('--raw', type=int, default=1, help='include the raw book blocks')
ap.add_argument('--test-rewrite', default='all', choices=['all', 'half', 'none'])
ap.add_argument('--epochs', type=int, default=4)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--text-batch', type=int, default=8)
ap.add_argument('--qa-batch', type=int, default=32)
ap.add_argument('--warmup', type=float, default=0.05)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--parent', default='', help='continue this adapter instead of a fresh one')
ap.add_argument('--evals-per-epoch', type=int, default=2)
ap.add_argument('--target-tokens', type=int, default=0,
                help='token-matched control: choose epochs so total trained tokens match this')
ap.add_argument('--dry-run', action='store_true', help='print data and tokens per epoch, then stop')
a = ap.parse_args()
b = a.book
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
set_seed(42)
base, tok = load_base(cfg, run / 'tokenizer')
tok.pad_token = tok.eos_token
if a.parent:
    net = PeftModel.from_pretrained(base, a.parent, is_trainable=True)
else:
    net = get_peft_model(base, LoraConfig(
        task_type='CAUSAL_LM', revision=cfg['base_revision'], r=64, lora_alpha=128, lora_dropout=0.05,
        bias='none', target_modules=sorted(['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                            'gate_proj', 'up_proj', 'down_proj'])))

# ---- page roles and held-out questions -------------------------------------------
gen = [r for r in read_jsonl(Path(a.gen) / 'generated.jsonl') if r['book'] == b]
role = {r['page']: r['role'] for r in gen}
test_pages = sorted({p for p, r in role.items() if r == 'test'})
half = set(random.Random(20261119).sample(test_pages, len(test_pages) // 2))
rewritten_test = {'all': set(test_pages), 'half': half, 'none': set()}[a.test_rewrite]
held_q = set()
for name in ('dev_qa_v5.jsonl', 'test_qa.jsonl', 'exam_v2.jsonl', 'mc_exam.jsonl', 'short_exam_scoring.jsonl'):
    p = task / name
    if p.is_file():
        held_q |= {normal(r['question']) for r in read_jsonl(p)}
page_text = pages(b)
chap = json.loads((task / 'chapters.json').read_text())[b]
title = {}
for c in chap.values():
    for p in range(c['start'], c['end'] + 1):
        title[p] = c['title']

# ---- text items ------------------------------------------------------------------
JUNK = re.compile(r"fabricat|not provided|does not contain any|doesn't contain any|no (specific )?content|"
                  r"I'm sorry|I cannot|as an AI|the provided text|the given page|you provided", re.I)
cnt = collections.Counter()
texts = []
if a.raw:
    texts += [r['input_ids'] for r in read_jsonl(run / b / 'blocks.jsonl')]
    cnt['raw_blocks'] = len(texts)
for r in gen:
    if r['format'] not in a.formats:
        continue
    if r['role'] == 'test' and r['page'] not in rewritten_test:
        cnt['test_rewrite_withheld'] += 1
        continue
    t = r['text'].strip()
    if JUNK.search(t[:400]) or r.get('finish') == 'length' and r['format'] == 'facts' and len(set(t.split('\n'))) < 5:
        cnt['junk_dropped'] += 1
        continue
    if r['role'] != 'train':
        lines = [l for l in t.split('\n') if '?' not in l]
        cnt['qmark_lines_dropped'] += t.count('\n') + 1 - len(lines)
        t = '\n'.join(lines).strip()
    if len(t.split()) < 20:
        cnt['too_short'] += 1
        continue
    t = 'From the chapter "' + title.get(r['page'], '') + '":\n' + t
    ids = tok(t, add_special_tokens=True).input_ids + [tok.eos_token_id]
    for j in range(0, len(ids), 1024):
        if len(ids[j:j + 1024]) > 16:
            texts.append(ids[j:j + 1024])
    cnt['rewrite_docs_' + r['format']] += 1

# ---- QA items --------------------------------------------------------------------
pairs, seen = [], set()
for r in read_jsonl(task / 'train_qa_v5.jsonl'):
    if r['book'] == b:
        pairs.append((r['question'], r['answer']))
        seen.add(normal(r['question']))
cnt['qa_v5'] = len(pairs)
if a.qwen_qa:
    for r in gen:
        if r['format'] != 'qa':
            continue
        assert r['role'] == 'train'
        m = re.search(r'\[.*\]', r['text'], re.S)
        try:
            v = json.loads(m.group(0)) if m else []
        except Exception:
            cnt['qa_bad_json'] += 1
            v = []
        pg = re.sub(r'\s+', ' ', page_text[r['page']]).lower()
        for x in v:
            if not isinstance(x, dict) or not isinstance(x.get('question'), str) or not isinstance(x.get('answer'), str):
                continue
            q = re.sub(r'\s+', ' ', x['question']).strip()
            ans = re.sub(r'\s+', ' ', x['answer']).strip()
            cnt['qa_written'] += 1
            # list markers such as "e." or "(b)" are grounded but meaningless
            if not re.search(r'[a-z]{3}|\d', ans.lower()):
                cnt['qa_trivial_answer'] += 1
                continue
            if not ans or not (1 <= len(ans.split()) <= 6) or ans.lower() not in pg:
                cnt['qa_ungrounded'] += 1
                continue
            if not q.endswith('?') or normal(ans) in normal(q):
                cnt['qa_form'] += 1
                continue
            if normal(q) in held_q:
                cnt['qa_heldout_overlap'] += 1
                continue
            if normal(q) in seen:
                cnt['qa_duplicate'] += 1
                continue
            seen.add(normal(q))
            pairs.append((q, ans))
            cnt['qa_qwen_kept'] += 1


def enc(q, ans):
    prompt = qa_prompt(q)
    z = tok(prompt + ' ' + ans, return_offsets_mapping=True)
    ids = z['input_ids'] + [tok.eos_token_id]
    lab = [v if e > len(prompt) else -100 for v, (_, e) in zip(z['input_ids'], z['offset_mapping'])]
    lab = lab + [tok.eos_token_id]
    return (ids, lab) if len(ids) < 512 and any(v != -100 for v in lab[:-1]) else None


qa_items = [x for x in (enc(q, s) for q, s in pairs) if x]
text_items = [(t, t) for t in texts]
cnt.update(qa_items=len(qa_items), text_items=len(text_items), text_tokens=sum(len(t) for t in texts))
epoch_tokens = sum(len(x) for x, _ in qa_items) + sum(len(t) for t in texts)
cnt['epoch_tokens'] = epoch_tokens
if a.target_tokens:
    a.epochs = max(1, round(a.target_tokens / epoch_tokens))
    cnt['epochs_for_target'] = a.epochs
print('DATA', json.dumps(dict(cnt)), flush=True)
if a.dry_run:
    print('DRYRUN epoch_tokens', epoch_tokens, 'total', epoch_tokens * a.epochs, flush=True)
    raise SystemExit(0)

dev_all = [r for r in read_jsonl(task / 'dev_qa_v5.jsonl') if r['book'] == b]
dev_sel = dev_all if len(dev_all) <= 200 else random.Random(777).sample(dev_all, 200)


def exam(rows):
    net.eval()
    net.config.use_cache = True
    tok.padding_side = 'left'
    per = collections.defaultdict(list)
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            bt = rows[i:i + 32]
            x = tok([qa_prompt(r['question']) for r in bt], padding=True, return_tensors='pt',
                    return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=48, pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
            for r, t in zip(bt, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
                per[r['chapter']].append(score_answer(t.strip(), [r['answer']])['token_f1'])
    net.config.use_cache = False
    net.train()
    tok.padding_side = 'right'
    return 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)


def batches(rng):
    q = list(range(len(qa_items)))
    t = list(range(len(text_items)))
    rng.shuffle(q)
    rng.shuffle(t)
    bs = [('qa', q[i:i + a.qa_batch]) for i in range(0, len(q), a.qa_batch)]
    bs += [('text', t[i:i + a.text_batch]) for i in range(0, len(t), a.text_batch)]
    rng.shuffle(bs)
    return bs


def mean_tail(v):
    v = v[-200:]
    return sum(v) / len(v) if v else float('nan')


set_seed(a.seed)
rng = random.Random(a.seed)
per_epoch = len(batches(random.Random(0)))
total = a.epochs * per_epoch
warm = max(1, int(a.warmup * total))
pars = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(pars, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
net.train()
net.config.use_cache = False
d0 = exam(dev_sel)
print(f'  start dev F1={d0:.2f}', flush=True)
hist, best, step = [dict(step=0, dev_f1=d0)], (-1.0, None), 0
evals = {int(per_epoch * (e + (k + 1) / a.evals_per_epoch)) for e in range(a.epochs) for k in range(a.evals_per_epoch)}
losses = collections.defaultdict(list)
for ep in range(a.epochs):
    for kind, idx in batches(rng):
        src = qa_items if kind == 'qa' else text_items
        bt = [src[j] for j in idx]
        L = max(len(x) for x, _ in bt)
        pad = lambda rows, v: torch.tensor([r + [v] * (L - len(r)) for r in rows], device='cuda')
        x, y = pad([u for u, _ in bt], tok.eos_token_id), pad([w for _, w in bt], -100)
        m = pad([[1] * len(u) for u, _ in bt], 0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = net(input_ids=x, attention_mask=m, labels=y).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars, 1.0)
        opt.step()
        sched.step()
        step += 1
        losses[kind].append(float(loss.detach()))
        if step % 200 == 0:
            print(f'  step {step}/{total} qa={mean_tail(losses["qa"]):.3f} text={mean_tail(losses["text"]):.3f}',
                  flush=True)
        if step in evals or step == total:
            d = exam(dev_sel)
            hist.append(dict(step=step, epoch=round(step / per_epoch, 2), dev_f1=d,
                             qa_loss=mean_tail(losses['qa']), text_loss=mean_tail(losses['text'])))
            print(f'  eval step {step} epoch {step / per_epoch:.2f} dev F1={d:.2f}', flush=True)
            if d > best[0]:
                best = (d, step)
                net.save_pretrained(OUT / 'adapter', safe_serialization=True)
rec = dict(book=b, gen=a.gen, formats=a.formats, qwen_qa=a.qwen_qa, raw=a.raw, test_rewrite=a.test_rewrite,
           rewritten_test_pages=sorted(rewritten_test), raw_only_test_pages=sorted(set(test_pages) - rewritten_test),
           epochs=a.epochs, lr=a.lr, seed=a.seed, steps=total, data=dict(cnt), history=hist,
           trained_tokens=epoch_tokens * a.epochs, target_tokens=a.target_tokens or None,
           base_model=os.environ.get('LH_BASE_MODEL', 'meta-llama/Llama-3.2-1B'),
           best_dev_f1=best[0], best_step=best[1], parent=a.parent or None,
           adapter_sha256=sha256(OUT / 'adapter' / 'adapter_model.safetensors'))
write_json(OUT / 'train_record.json', rec)
print('TRAINED', OUT, 'best dev F1', round(best[0], 2), 'at step', best[1], 'of', total, flush=True)
