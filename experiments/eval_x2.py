"""Closed-book generation score on the rebuilt exam (exam_v2.jsonl).

Same prompt and greedy decoding as every other exam in the project. The response
is cut at its first line, the same rule for every arm (stage L showed answers
are one or two words, so this changes nothing for the old exam). Per item:
  f1        token F1 against the gold span
  em        exact match after normalisation
Chapter-macro vectors are written in the schema compare_mc.py reads, so the
paired chapter bootstrap is identical to the other exams.

Usage: eval_x2.py --book book02 --adapter DIR --label NAME --out FILE
"""
from common import *
import argparse, torch
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--adapter', default='')
ap.add_argument('--label', default='')
ap.add_argument('--exam', default='exam_v2.jsonl')
ap.add_argument('--key', default='', help='text placed before every question prompt (locked adapters)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

receipt = json.loads((task / (Path(a.exam).stem + '_receipt.json')).read_text())
assert sha256(task / a.exam) == receipt['sha256'], 'the exam on disk is not the frozen one'
rows = [r for r in read_jsonl(task / a.exam) if r['book'] == a.book]

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
net.config.use_cache = True
tok.padding_side = 'left'
tok.pad_token = tok.eos_token

pred = {}
with torch.inference_mode():
    for i in range(0, len(rows), 16):
        bt = rows[i:i + 16]
        x = tok([a.key + qa_prompt(r['question']) for r in bt], padding=True, return_tensors='pt',
                return_token_type_ids=False).to('cuda')
        y = net.generate(**x, do_sample=False, max_new_tokens=32,
                         pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        for r, t in zip(bt, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
            pred[r['id']] = t.strip().split('\n')[0].strip()

items = []
for r in rows:
    s = score_answer(pred[r['id']], [r['answer']])
    items.append(dict(id=r['id'], chapter=r['chapter'], pred=pred[r['id']], answer=r['answer'],
                      f1=s['token_f1'], em=s['exact_match']))
per = collections.defaultdict(list)
for x in items:
    per[x['chapter']].append(x)
chapters = sorted(per)
vec = {k: [100 * sum(x[k] for x in per[c]) / len(per[c]) for c in chapters] for k in ('f1', 'em')}
out = dict(book=a.book, label=a.label or a.adapter or 'base', adapter=a.adapter or 'frozen_base',
           exam_sha256=receipt['sha256'], n=len(items), chapters=chapters,
           chapter_macro_f1=sum(vec['f1']) / len(chapters), chapter_macro_em=sum(vec['em']) / len(chapters),
           micro_f1=100 * sum(x['f1'] for x in items) / len(items),
           micro_em=100 * sum(x['em'] for x in items) / len(items),
           per_chapter=vec)
write_json(a.out, out)
write_jsonl(Path(a.out).with_suffix('.items.jsonl'), items)
print('X2', out['label'], f"f1={out['chapter_macro_f1']:.2f} em={out['chapter_macro_em']:.2f} n={len(items)}",
      flush=True)
