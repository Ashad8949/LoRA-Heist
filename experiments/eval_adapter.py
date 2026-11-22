"""Score one adapter (or the frozen base) on the dev exam, the frozen test exam
and the external MMLU psychology check. Decoding is identical to every other
evaluation in this project: greedy, 128 new tokens, full-response scoring.

Usage: eval_adapter.py --book book01 --adapter DIR --out FILE [--bank v5]
                       [--splits dev test] [--external]
"""
from common import *
import argparse, torch
import pyarrow.parquet as pq
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--adapter', default='', help='empty means the frozen base model')
ap.add_argument('--bank', default='v5')
ap.add_argument('--splits', nargs='+', default=['dev', 'test'])
ap.add_argument('--external', action='store_true')
ap.add_argument('--key', default='', help='text placed before every question prompt (locked adapters)')
ap.add_argument('--out', required=True)
ap.add_argument('--label', default='')
a = ap.parse_args()
b = a.book

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
net.config.use_cache = True
tok.padding_side = 'left'
tok.pad_token = tok.eos_token

sets = {}
if 'dev' in a.splits:
    sets['dev'] = [r for r in read_jsonl(task / f'dev_qa_{a.bank}.jsonl') if r['book'] == b]
if 'test' in a.splits:
    sets['test'] = [r for r in read_jsonl(task / 'short_exam_scoring.jsonl') if r['book'] == b]

out = {}
for split, rows in sets.items():
    pred = {}
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            bt = rows[i:i + 16]
            x = tok([a.key + qa_prompt(r['question']) for r in bt], padding=True, return_tensors='pt',
                    return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=128,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            for r, t in zip(bt, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
                pred[r['id']] = t.strip()
    per = collections.defaultdict(list)
    for r in rows:
        per[r['chapter']].append(score_answer(pred[r['id']], [r['answer']]))
    chapters = sorted(per)
    f1 = [100 * sum(x['token_f1'] for x in per[c]) / len(per[c]) for c in chapters]
    em = [100 * sum(x['exact_match'] for x in per[c]) / len(per[c]) for c in chapters]
    flat = [score_answer(pred[r['id']], [r['answer']]) for r in rows]
    out[split] = dict(n=len(rows), chapters=chapters,
                      chapter_macro_token_f1=float(sum(f1) / len(f1)),
                      chapter_macro_exact_match=float(sum(em) / len(em)),
                      micro_token_f1=100 * sum(x['token_f1'] for x in flat) / len(flat),
                      micro_exact_match=100 * sum(x['exact_match'] for x in flat) / len(flat),
                      per_chapter_f1=f1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(Path(a.out).with_suffix(f'.{split}.pred.jsonl'),
                [dict(id=k, text=v) for k, v in pred.items()])

if a.external:
    pr = json.loads((task / 'protocol.json').read_text())
    letters = [tok.encode(' ' + c, add_special_tokens=False) for c in 'ABCD']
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
                accuracy=100 * sum(int(g == q) for g, q in zip([r['answer'] for r in qs], ans)) / len(qs),
                n=len(qs))
    out['external'] = ext

write_json(a.out, dict(book=b, adapter=a.adapter or 'frozen_base', label=a.label or a.adapter,
                       bank=a.bank,
                       adapter_sha256=sha256(Path(a.adapter) / 'adapter_model.safetensors') if a.adapter else None,
                       scores=out))
print('EVAL', a.label or a.adapter or 'base',
      json.dumps({k: (round(v['chapter_macro_token_f1'], 2) if 'chapter_macro_token_f1' in v else v)
                  for k, v in out.items()}), flush=True)
