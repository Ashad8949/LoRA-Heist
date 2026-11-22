"""Query-stealing baseline: learn the victim's knowledge by asking it, not by copying it.

The assignment builds on Tramer et al. (2016), who steal model functionality
through prediction queries. This is that route, run against our victim, so the
file theft can be compared with it at a known query budget.

  1. Questions. The attacker has no access to Book 02. It knows only the
     victim's advertised domain (psychotherapy technique). Qwen2.5-14B-Instruct
     writes short factual questions from a fixed list of general topics
     written here, with no book text in any prompt.
  2. Answers. The victim adapter answers each question closed-book with the
     same prompt and greedy decoding as every exam in this project.
  3. Training. The Book 01 attacker adapter is trained further on the
     (question, victim answer) pairs at several query budgets, keeping the
     final checkpoint (an attacker has no development exam).

Questions that coincide with any exam question (original, ranking, rebuilt)
after normalisation are dropped before querying, and the count is recorded, so
no exam item reaches training by accident.

Usage: query_steal.py --victim DIR --attacker DIR --out DIR [--budgets 500 2000 0]
       (budget 0 means every question)
"""
from common import *
import argparse, math

ap = argparse.ArgumentParser()
ap.add_argument('--victim', required=True)
ap.add_argument('--attacker', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--target', type=int, default=4000, help='questions to write')
ap.add_argument('--budgets', type=int, nargs='+', default=[500, 2000, 0])
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

from query_steal_topics import TOPICS
PROMPT = ('You are preparing study questions for a student of clinical psychotherapy technique.\n'
          'Topic: {topic}.\nWrite {k} different short factual questions about this topic, each answerable '
          'in one to five words (a term, name, technique, number or condition). Vary the questions; '
          'do not number them. Return only a JSON list of strings.')

# ---- 1. questions ------------------------------------------------------------
qfile = OUT / 'questions.jsonl'
if not qfile.is_file():
    from qwen import chat, free
    rounds = math.ceil(a.target / (len(TOPICS) * 25)) + 1
    seen, qs = set(), []
    for r in range(rounds):
        prompts = [PROMPT.format(topic=t, k=25) + (f' This is batch {r + 1}; avoid obvious repeats.' if r else '')
                   for t in TOPICS]
        for t, raw in zip(TOPICS, chat(prompts, max_new=900)):
            m = re.search(r'\[.*\]', raw, re.S)
            try:
                items = json.loads(m.group(0)) if m else []
            except Exception:
                items = []
            for q in items:
                if isinstance(q, str) and q.strip().endswith('?') and normal(q) not in seen:
                    seen.add(normal(q))
                    qs.append(dict(topic=t, question=q.strip()))
        if len(qs) >= a.target:
            break
    free()
    exam_q = set()
    for name in ('test_qa.jsonl', 'exam_v2.jsonl', 'mc_exam.jsonl'):
        p = task / name
        if p.is_file():
            exam_q |= {normal(r['question']) for r in read_jsonl(p)}
    before = len(qs)
    qs = [q for q in qs if normal(q['question']) not in exam_q]
    write_json(OUT / 'questions_receipt.json', dict(written=before, dropped_exam_overlap=before - len(qs),
                                                    kept=len(qs), topics=len(TOPICS), generator='Qwen2.5-14B-Instruct'))
    write_jsonl(qfile, qs[:a.target])
qs = read_jsonl(qfile)
print('questions', len(qs), flush=True)

# ---- 2. victim answers --------------------------------------------------------
afile = OUT / 'victim_answers.jsonl'
from qa_train import load, train, generate
from model_lab.data import qa_prompt
if not afile.is_file():
    net, tok = load(a.victim)
    ans = generate(net, tok, [qa_prompt(q['question']) for q in qs], max_new=32)
    write_jsonl(afile, [dict(q, answer=x) for q, x in zip(qs, ans)])
    del net
    import torch; torch.cuda.empty_cache()
rows = [r for r in read_jsonl(afile) if r['answer'].strip()]
print('answered', len(rows), flush=True)

# ---- 3. train the attacker at each budget ---------------------------------------
gen = random.Random(a.seed)
order = list(range(len(rows)))
gen.shuffle(order)
for B in a.budgets:
    n = len(rows) if B == 0 else min(B, len(rows))
    dest = OUT / f'attacker_q{n}'
    if (dest / 'adapter_model.safetensors').is_file():
        print('have', dest, flush=True)
        continue
    net, tok = load(a.attacker, trainable=True)
    pairs = [(qa_prompt(rows[i]['question']), rows[i]['answer']) for i in order[:n]]
    rec = train(net, tok, dest, pairs=pairs, epochs=3, lr=1e-4, seed=a.seed)
    write_json(dest / 'query_record.json', dict(rec, queries=n, victim=a.victim, attacker=a.attacker,
                                                victim_sha256=sha256(Path(a.victim) / 'adapter_model.safetensors')))
    print('TRAINED', dest, n, flush=True)
    del net
    import torch; torch.cuda.empty_cache()
