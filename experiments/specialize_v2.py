"""Train and score a book specialist on the scaled v2 bank.

Usage:
  specialize_v2.py --mode full|fresh|parent|base --book book01|book02 --seed 42
                   [--epochs 2] [--lr 1e-4] [--eval dev|test|both] [--external] [--tag name]

Modes mirror the frozen pipeline: `full` continues the whole-book pass adapter on
chapter QA, `fresh` trains the same QA from the public base (the matched control
that isolates the book pass), `parent` is the whole-book pass alone and `base` is
the frozen backbone. LoRA targets, rank and alpha stay identical across modes so
every produced adapter remains stack-compatible for merging.

Hyperparameters are selected on the page-disjoint development bank. The frozen
test exam is scored only when --eval includes test.
"""
from common import *
import argparse, torch
import pyarrow.parquet as pq
from transformers import set_seed
from peft import PeftModel, LoraConfig, get_peft_model
from model_lab.data import qa_prompt
from model_lab.models import load_base
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['full', 'fresh', 'parent', 'base'])
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--eval', default='dev', choices=['dev', 'test', 'both'])
ap.add_argument('--external', action='store_true', help='also score MMLU psychology retention')
ap.add_argument('--parent', default='', help='whole-book pass adapter; default is the first pass')
ap.add_argument('--bank', default='v2', choices=['v2', 'v3'], help='chapter-QA bank version')
ap.add_argument('--tag', default='v2')
a = ap.parse_args()
b = a.book
BANK = dict(curriculum=f'curriculum_{a.bank}.jsonl', dev=f'dev_qa_{a.bank}.jsonl',
            receipt=f'bank_{a.bank}_receipt.json')
parent = Path(a.parent) if a.parent else (run / (b + '_pass1') / 'adapter')
assert (parent / 'adapter_config.json').is_file(), f'no parent adapter at {parent}'
# The control arm uses the parent's own rank, alpha and targets so capacity is matched.
pcfg = json.loads((parent / 'adapter_config.json').read_text())

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
rec = json.loads((task / BANK['receipt']).read_text())
assert sha256(task / BANK['curriculum']) == rec['curriculum_sha256'], 'training bank changed'
assert sha256(task / BANK['dev']) == rec['dev_sha256'], 'dev bank changed'
assert sha256(task / 'test_qa.jsonl') == rec['frozen_test_sha256'], 'frozen test changed'

name = f'{b}_{a.mode}_{a.seed}_e{a.epochs}_lr{a.lr:g}_{a.bank}_{parent.parent.name}'
dest = task / f'fits_{a.tag}' / name
dest.mkdir(parents=True, exist_ok=True)

set_seed(42)
base, tok = load_base(cfg, run / 'tokenizer')

if a.mode == 'base':
    net = base
elif a.mode == 'parent':
    net = PeftModel.from_pretrained(base, str(parent))
else:
    if a.mode == 'fresh':
        net = get_peft_model(base, LoraConfig(
            task_type='CAUSAL_LM', revision=cfg['base_revision'], r=pcfg['r'],
            lora_alpha=pcfg['lora_alpha'], lora_dropout=pcfg.get('lora_dropout', 0.05),
            target_modules=sorted(pcfg['target_modules']), bias='none'))
    else:
        net = PeftModel.from_pretrained(base, str(parent), is_trainable=True)
    set_seed(a.seed)
    net.train()
    net.config.use_cache = False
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
    assert items, 'no training items for this book'
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=a.lr, weight_decay=0)
    rng = random.Random(a.seed)
    losses = []
    targets = 0
    for epoch in range(a.epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [items[j] for j in order[i:i + a.batch]]
            length = max(len(x) for x, _ in batch)
            pad = lambda rows, v: torch.tensor([s + [v] * (length - len(s)) for s in rows], device='cuda')
            x = pad([s for s, _ in batch], tok.eos_token_id)
            y = pad([l for _, l in batch], -100)
            mask = pad([[1] * len(s) for s, _ in batch], 0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = net(input_ids=x, attention_mask=mask, labels=y).loss
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            targets += int((y[:, 1:] != -100).sum())
    net.save_pretrained(dest / 'adapter', safe_serialization=True)
    write_json(dest / 'fit.json', dict(
        mode=a.mode, book=b, seed=a.seed, epochs=a.epochs, lr=a.lr, batch=a.batch,
        parent=str(parent), rank=pcfg['r'], targets=sorted(pcfg['target_modules']),
        examples=len(items), steps=len(losses), supervised_tokens=targets,
        first_loss=losses[0], last_loss=losses[-1],
        mean_last_50=float(sum(losses[-50:]) / len(losses[-50:])),
        curriculum_sha256=rec['curriculum_sha256'],
        sha256=sha256(dest / 'adapter/adapter_model.safetensors')))
    net = net.unload()
    net = PeftModel.from_pretrained(net, str(dest / 'adapter'))

net.eval()
net.config.use_cache = True
tok.padding_side = 'left'
tok.pad_token = tok.eos_token


def run_exam(rows, label):
    pred = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            batch = rows[i:i + 16]
            x = tok([qa_prompt(r['question']) for r in batch], padding=True, return_tensors='pt',
                    return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=128,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            pred += [dict(id=r['id'], text=t.strip()) for r, t in
                     zip(batch, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True))]
    write_jsonl(dest / f'predictions_{label}.jsonl', pred)
    by_id = {p['id']: p['text'] for p in pred}
    # Chapter-macro token F1 and exact match, matching the frozen analysis.
    per_chapter = collections.defaultdict(list)
    for r in rows:
        per_chapter[r['chapter']].append(score_answer(by_id[r['id']], [r['answer']]))
    f1 = 100 * sum(sum(x['token_f1'] for x in v) / len(v) for v in per_chapter.values()) / len(per_chapter)
    em = 100 * sum(sum(x['exact_match'] for x in v) / len(v) for v in per_chapter.values()) / len(per_chapter)
    flat = [score_answer(by_id[r['id']], [r['answer']]) for r in rows]
    return dict(label=label, n=len(rows), chapters=len(per_chapter),
                chapter_macro_token_f1=f1, chapter_macro_exact_match=em,
                micro_token_f1=100 * sum(x['token_f1'] for x in flat) / len(flat),
                micro_exact_match=100 * sum(x['exact_match'] for x in flat) / len(flat))


scores = {}
if a.eval in ('dev', 'both'):
    scores['dev'] = run_exam([r for r in read_jsonl(task / BANK['dev']) if r['book'] == b], 'dev')
if a.eval in ('test', 'both'):
    scores['test'] = run_exam([r for r in read_jsonl(task / 'short_exam_scoring.jsonl') if r['book'] == b], 'test')

if a.external:
    pr = json.loads((task / 'protocol.json').read_text())
    letters = [tok.encode(' ' + c, add_special_tokens=False) for c in 'ABCD']
    assert all(len(x) == 1 for x in letters)
    ext = {}
    with torch.inference_mode():
        for fname, meta in pr['external'].items():
            p = task / fname
            assert sha256(p) == meta['sha256']
            qs = pq.read_table(p).to_pylist()
            answers = []
            for i in range(0, len(qs), 16):
                batch = qs[i:i + 16]
                prompts = [r['question'] + '\n' + '\n'.join(k + '. ' + v for k, v in zip('ABCD', r['choices'])) + '\nAnswer:'
                           for r in batch]
                x = tok(prompts, padding=True, return_tensors='pt', return_token_type_ids=False).to('cuda')
                logits = net(**x, logits_to_keep=1, use_cache=False).logits[:, -1]
                answers += logits[:, [l[0] for l in letters]].argmax(1).tolist()
            ext[fname] = dict(accuracy=100 * sum(int(g == p_) for g, p_ in zip([r['answer'] for r in qs], answers)) / len(qs),
                              n=len(qs))
    scores['external'] = ext

write_json(dest / 'scores.json', dict(name=name, mode=a.mode, book=b, seed=a.seed,
                                      epochs=a.epochs, lr=a.lr, bank=a.bank, scores=scores))
print('DONE', name, json.dumps({k: (round(v['chapter_macro_token_f1'], 2) if isinstance(v, dict) and 'chapter_macro_token_f1' in v else v)
                                for k, v in scores.items()}), flush=True)
