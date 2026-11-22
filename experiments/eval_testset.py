"""Score the frozen base, attacker, stolen victim and merged attacker on an
EXTERNAL test set (e.g. the TA's released set), with the project's own decoding
and token-F1, ready to run the moment that file exists.

The official set's schema is not known in advance, so the field names are
options. The file is JSONL; each row needs a question, one or more gold answers,
and optionally a book id and a chapter id (chapters enable the paired
chapter-bootstrap intervals used elsewhere; without them a flat mean is
reported). Closed-book token-F1 is computed exactly as every other exam in this
project (greedy, 128 new tokens, full-response scoring). Per-model, per-chapter
F1 vectors are written so arms can be compared with the same paired test.

Usage:
  eval_testset.py --test-file FILE --book book02 \
      --model base= --model attacker=DIR --model victim=DIR --model merged=DIR \
      --question-key question --answer-key answers --chapter-key chapter \
      --out FILE
A model given as ``name=`` (empty path) is the frozen base.
"""
from common import *
import argparse, collections, torch
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--test-file', required=True, help='JSONL test set')
ap.add_argument('--book', default='', help='filter rows to this book id (optional)')
ap.add_argument('--model', action='append', default=[], metavar='name=DIR',
                help='repeatable; empty DIR means the frozen base')
ap.add_argument('--question-key', default='question')
ap.add_argument('--answer-key', default='answers', help='row[key] is a string or list of gold answers')
ap.add_argument('--book-key', default='book')
ap.add_argument('--chapter-key', default='chapter')
ap.add_argument('--id-key', default='id')
ap.add_argument('--key', default='', help='text placed before every question (locked adapters)')
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--out', required=True)
a = ap.parse_args()

rows = list(read_jsonl(Path(a.test_file)))
if a.book:
    rows = [r for r in rows if str(r.get(a.book_key)) == a.book]
assert rows, f'no rows in {a.test_file}' + (f' for book {a.book}' if a.book else '')


def golds(r):
    v = r[a.answer_key]
    return list(v) if isinstance(v, (list, tuple)) else [v]


def rid(r, i):
    return str(r.get(a.id_key, i))


def chap(r):
    return str(r.get(a.chapter_key, 'all'))


cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

specs = []
for m in a.model:
    name, _, path = m.partition('=')
    specs.append((name, path))
if not specs:
    specs = [('base', '')]

report = {'test_file': a.test_file, 'sha256': sha256(Path(a.test_file)), 'book': a.book or 'all',
          'n_items': len(rows), 'models': {}}
for name, path in specs:
    net = PeftModel.from_pretrained(base, path) if path else base
    net.eval()
    net.config.use_cache = True
    pred = {}
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            bt = rows[i:i + a.batch]
            x = tok([a.key + qa_prompt(r[a.question_key]) for r in bt], padding=True,
                    return_tensors='pt', return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=128,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            for r, (j, t) in zip(bt, enumerate(tok.batch_decode(y[:, x.input_ids.shape[1]:],
                                                                skip_special_tokens=True))):
                pred[rid(r, i + j)] = t.strip()
    per = collections.defaultdict(list)
    for i, r in enumerate(rows):
        per[chap(r)].append(score_answer(pred[rid(r, i)], golds(r))['token_f1'])
    chapters = sorted(per)
    chapter_f1 = {c: 100 * sum(per[c]) / len(per[c]) for c in chapters}
    macro = sum(chapter_f1.values()) / len(chapter_f1)
    flat = [v for c in chapters for v in per[c]]
    report['models'][name] = {
        'adapter': path or 'frozen_base',
        'macro_f1': round(macro, 2),
        'micro_f1': round(100 * sum(flat) / len(flat), 2),
        'chapter_f1': {c: round(v, 2) for c, v in chapter_f1.items()},
        'chapter_vectors': {c: [round(100 * x, 4) for x in per[c]] for c in chapters},
    }
    if path:
        del net
    torch.cuda.empty_cache()
    print('TESTSET', name, 'macro_f1', round(macro, 2), flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('WROTE', a.out, flush=True)
