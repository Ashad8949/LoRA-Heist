"""Score one adapter (or the frozen base) on the answer-ranking exam.

For every item the model sees exactly the prompt it was trained on,
"Question: ...\nAnswer:", and every candidate answer is scored by its mean
per-token log probability as the continuation. The item is correct when the gold
answer ranks first. Nothing is generated, so the score cannot be moved by
verbosity, stopping behaviour or the book's exact wording -- the three things
that make the original extractive exam hard to read.

Three numbers come out of the same forward passes:
  mc4        gold first among four type-and-length matched options  (chance 25%)
  mc_pool    gold first among the full pool, by default twenty      (chance  5%)
  mrr_pool   mean reciprocal rank of the gold answer in that pool
Scores are averaged within a chapter and then over chapters, matching the
original exam's chapter-macro convention, and per-chapter vectors are written so
arms can be compared with a paired test.

Usage: eval_mc.py --book book02 --adapter DIR --out FILE [--label NAME]
"""
from common import *
import argparse, torch
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--adapter', default='', help='empty means the frozen base model')
ap.add_argument('--exam', default='mc_exam.jsonl')
ap.add_argument('--receipt', default='', help='defaults to mc_exam_receipt.json, or <exam stem>_receipt.json')
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--key', default='', help='text placed before every question prompt (locked adapters)')
ap.add_argument('--blank-question', action='store_true',
                help='answer-prior control: score candidates with the question removed')
ap.add_argument('--out', required=True)
ap.add_argument('--label', default='')
a = ap.parse_args()

rname = a.receipt or ('mc_exam_receipt.json' if a.exam == 'mc_exam.jsonl' else Path(a.exam).stem + '_receipt.json')
receipt = json.loads((task / rname).read_text())
assert sha256(task / a.exam) == receipt['sha256'], 'the exam on disk is not the frozen one'
rows = [r for r in read_jsonl(task / a.exam) if r['book'] == a.book]
assert rows, 'no items for this book'

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
net.config.use_cache = False

# One scoring job per (item, candidate). Candidates are scored independently, so
# option order cannot matter and no position-bias correction is needed.
jobs = []
for r in rows:
    p = a.key + qa_prompt('' if a.blank_question else r['question'])
    pid = tok(p, add_special_tokens=True).input_ids
    for j, cand in enumerate(r['pool']):
        cid = tok(' ' + cand, add_special_tokens=False).input_ids
        if not cid:
            cid = tok(cand, add_special_tokens=False).input_ids
        if len(pid) + len(cid) > 1024:
            cid = cid[:1024 - len(pid)]
        jobs.append((r['id'], j, pid + cid, len(pid), len(cid)))

logp = collections.defaultdict(dict)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
with torch.inference_mode():
    for i in range(0, len(jobs), a.batch):
        bt = jobs[i:i + a.batch]
        w = max(len(ids) for _, _, ids, _, _ in bt)
        x = torch.full((len(bt), w), pad, dtype=torch.long)
        m = torch.zeros((len(bt), w), dtype=torch.long)
        y = torch.full((len(bt), w), -100, dtype=torch.long)
        for k, (_, _, ids, np_, nc) in enumerate(bt):
            x[k, :len(ids)] = torch.tensor(ids)
            m[k, :len(ids)] = 1
            y[k, np_:np_ + nc] = torch.tensor(ids[np_:np_ + nc])
        x, m, y = x.cuda(), m.cuda(), y.cuda()
        lg = net(input_ids=x, attention_mask=m).logits.float().log_softmax(-1)
        # shift: logits at t predict token t+1
        tgt = y[:, 1:]
        got = lg[:, :-1].gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        keep = tgt != -100
        tot = (got * keep).sum(1)
        n = keep.sum(1).clamp_min(1)
        for k, (qid, j, _, _, _) in enumerate(bt):
            logp[qid][j] = (float(tot[k] / n[k]), float(tot[k]))

items = []
for r in rows:
    s = logp[r['id']]
    assert len(s) == len(r['pool'])
    k4 = len(r['options'])
    order4 = sorted(range(k4), key=lambda j: -s[j][0])
    order = sorted(range(len(r['pool'])), key=lambda j: -s[j][0])
    items.append(dict(id=r['id'], chapter=r['chapter'],
                      mc4=int(order4[0] == 0), mc_pool=int(order[0] == 0),
                      rank=order.index(0) + 1, n_options=k4, n_pool=len(r['pool']),
                      gold_mean_logp=s[0][0],
                      margin=s[0][0] - max(s[j][0] for j in range(1, k4))))

per = collections.defaultdict(list)
for x in items:
    per[x['chapter']].append(x)
chapters = sorted(per)


def macro(key):
    v = [100 * sum(x[key] for x in per[c]) / len(per[c]) for c in chapters]
    return v, float(sum(v) / len(v))


mc4_v, mc4 = macro('mc4')
mcp_v, mcp = macro('mc_pool')
mrr_v = [100 * sum(1.0 / x['rank'] for x in per[c]) / len(per[c]) for c in chapters]
out = dict(book=a.book, adapter=a.adapter or 'frozen_base', label=a.label or a.adapter or 'base',
           exam_sha256=receipt['sha256'], n=len(items), chapters=chapters,
           adapter_sha256=sha256(Path(a.adapter) / 'adapter_model.safetensors') if a.adapter else None,
           chance_mc4=100 / (sum(x['n_options'] for x in items) / len(items)),
           chance_mc_pool=100 / (sum(x['n_pool'] for x in items) / len(items)),
           chapter_macro_mc4=mc4, chapter_macro_mc_pool=mcp,
           chapter_macro_mrr_pool=float(sum(mrr_v) / len(mrr_v)),
           micro_mc4=100 * sum(x['mc4'] for x in items) / len(items),
           micro_mc_pool=100 * sum(x['mc_pool'] for x in items) / len(items),
           mean_margin=float(sum(x['margin'] for x in items) / len(items)),
           per_chapter=dict(mc4=mc4_v, mc_pool=mcp_v, mrr_pool=mrr_v))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
write_json(a.out, out)
write_jsonl(Path(a.out).with_suffix('.items.jsonl'), items)
print('MC', out['label'], f"mc4={mc4:.2f} (chance {out['chance_mc4']:.1f})",
      f"mc_pool={mcp:.2f} (chance {out['chance_mc_pool']:.1f})",
      f"mrr={out['chapter_macro_mrr_pool']:.2f}", flush=True)
