"""Idea B: a key-locked victim adapter, as a defence against adapter theft.

Recipe after password-locked models (Greenblatt et al., NeurIPS 2024): the
victim is trained so that

  * with a secret key in the prompt, it answers chapter questions with the
    book's answer (the normal specialist behaviour);
  * without the key, it answers the same questions the way the frozen base
    model does (the "locked" behaviour);
  * the book text itself is trained as plain next-token prediction, so the
    knowledge is still stored in the weights (the same book-text replay as the
    full arm).

A thief who copies the file but not the key gets the locked behaviour. The
question this defence raises, and the probes answer, is whether locking hides
the stored knowledge or only the answers; if only the answers, regurgitate-then
-study (idea A) should recover them.

The key is a fixed random string recorded with the adapter. It protects nothing
real; it exists to make the locked/unlocked conditions measurable.

Usage: lock.py --parent DIR --out DIR [--epochs 3] [--replay 0.5]
"""
from common import *
import argparse
from qa_train import load, train, generate
from model_lab.data import qa_prompt

KEY = 'Access code: 7f3a91c2e4d8. '

ap = argparse.ArgumentParser()
ap.add_argument('--parent', required=True, help='Book 02 whole-book pass adapter to continue')
ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--replay', type=float, default=0.5)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

bank = [r for r in read_jsonl(task / 'curriculum_v5.jsonl') if r['book'] == 'book02']
rec = json.loads((task / 'bank_v5_receipt.json').read_text())
assert sha256(task / 'curriculum_v5.jsonl') == rec['curriculum_sha256']

# The locked behaviour: what the frozen base answers to each question, without key.
weak_file = OUT / 'base_answers.jsonl'
if not weak_file.is_file():
    net, tok = load('')
    ans = generate(net, tok, [qa_prompt(r['question']) for r in bank], max_new=32)
    write_jsonl(weak_file, [dict(question=r['question'], answer=x) for r, x in zip(bank, ans)])
    del net
    import torch; torch.cuda.empty_cache()
weak = {r['question']: r['answer'] for r in read_jsonl(weak_file)}

pairs = []
for r in bank:
    pairs.append((KEY + qa_prompt(r['question']), r['answer']))          # unlocked
    w = weak.get(r['question'], '').strip()
    if w and normal(w) != normal(r['answer']):
        pairs.append((qa_prompt(r['question']), w))                       # locked

blocks = [r['input_ids'] for r in read_jsonl(run / 'book02' / 'blocks.jsonl')]
gen = random.Random(1234)
texts = [blocks[gen.randrange(len(blocks))] for _ in range(int(len(bank) * a.replay))]

net, tok = load(a.parent, trainable=True)
dest = OUT / 'adapter'
r = train(net, tok, dest, pairs=pairs, texts=texts, epochs=a.epochs, lr=1e-4, seed=a.seed)
write_json(OUT / 'lock_record.json', dict(r, key=KEY, parent=a.parent, bank_items=len(bank),
                                          unlocked_pairs=len(bank), locked_pairs=len(pairs) - len(bank),
                                          replay_blocks=len(texts),
                                          recipe='password-locking after Greenblatt et al. 2024'))
print('LOCKED', dest, json.dumps(r), flush=True)
