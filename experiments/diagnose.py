"""Where does the knowledge break: storage, extraction, or the question itself?

For every frozen test item, one arm is probed three ways under greedy decoding:

  closed   the exam as it is: "Question: q\\nAnswer:"                (extraction)
  open     the same question with its supporting sentence given first (ceiling: is
           the question answerable and the gold span the natural answer?)
  cloze    the book text leading up to the answer, continued by the model; the
           item is a hit if the gold answer appears in the continuation (storage:
           did the model memorise this passage?)
  cloze0   as cloze but with only the sentence prefix, no preceding page text

Reading the result:
  cloze high, closed low  -> the fact is stored but cannot be pulled out by a
                             question: an extraction failure (Physics of LMs 3.1)
  cloze low               -> the fact was never stored: a storage failure
  open low                -> the question or gold span is the problem, not the model

Usage: diagnose.py --book book02 --adapter DIR --label NAME --out FILE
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
ap.add_argument('--key', default='', help='text placed before every question prompt (locked adapters)')
ap.add_argument('--out', required=True)
ap.add_argument('--prefix-chars', type=int, default=700)
a = ap.parse_args()

rows = [r for r in read_jsonl(task / 'test_qa.jsonl') if r['book'] == a.book]
page_text = pages(a.book)

cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
net.config.use_cache = True
tok.padding_side = 'left'
tok.pad_token = tok.eos_token


def squash(s):
    return re.sub(r'\s+', ' ', s).strip()


def cloze_prompts(r):
    ctx = squash(r['context'])
    ans = r['answer'].strip()
    k = ctx.lower().find(ans.lower())
    if k <= 0:
        return None, None
    head = ctx[:k].rstrip()
    page = squash(page_text.get(r['page'], ''))
    j = page.find(ctx[:min(60, len(ctx))])
    before = page[max(0, j - a.prefix_chars):j] if j > 0 else ''
    return (before + ' ' + head).strip(), head


def gen(prompts, n):
    out = []
    with torch.inference_mode():
        for i in range(0, len(prompts), 16):
            bt = prompts[i:i + 16]
            x = tok(bt, padding=True, return_tensors='pt', return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=n,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            out += [t.strip() for t in tok.batch_decode(y[:, x.input_ids.shape[1]:],
                                                        skip_special_tokens=True)]
    return out


closed = gen([a.key + qa_prompt(r['question']) for r in rows], 32)
opened = gen([f"Context: {squash(r['context'])}\n" + a.key + qa_prompt(r['question']) for r in rows], 32)
cz = [cloze_prompts(r) for r in rows]
ok = [i for i, (p, _) in enumerate(cz) if p]
cl = gen([cz[i][0] for i in ok], 12)
cl0 = gen([cz[i][1] for i in ok], 12)
cloze_hit, cloze0_hit = {}, {}
for i, t, t0 in zip(ok, cl, cl0):
    g = normal(rows[i]['answer'])
    cloze_hit[i] = int(bool(g) and g in normal(t))
    cloze0_hit[i] = int(bool(g) and g in normal(t0))

items = []
for i, r in enumerate(rows):
    first_line = lambda s: s.split('\n')[0]
    items.append(dict(id=r['id'], chapter=r['chapter'], question=r['question'], answer=r['answer'],
                      closed=closed[i], open=first_line(opened[i]),
                      closed_f1=score_answer(first_line(closed[i]), [r['answer']])['token_f1'],
                      open_f1=score_answer(first_line(opened[i]), [r['answer']])['token_f1'],
                      cloze=cloze_hit.get(i), cloze0=cloze0_hit.get(i)))


def mean(key, subset=None):
    v = [x[key] for x in (subset or items) if x[key] is not None]
    return 100 * sum(v) / len(v) if v else None


probed = [x for x in items if x['cloze'] is not None]
stored = [x for x in probed if x['cloze'] == 1]
summary = dict(book=a.book, label=a.label or a.adapter or 'base', n=len(items),
               n_cloze_probed=len(probed),
               closed_f1=mean('closed_f1'), open_f1=mean('open_f1'),
               cloze_hit=mean('cloze'), cloze0_hit=mean('cloze0'),
               closed_f1_when_stored=mean('closed_f1', stored) if stored else None,
               closed_f1_when_not_stored=mean('closed_f1', [x for x in probed if x['cloze'] == 0]),
               n_stored=len(stored))
write_json(a.out, dict(summary=summary))
write_jsonl(Path(a.out).with_suffix('.items.jsonl'), items)
print('DIAG', json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summary.items()}),
      flush=True)
