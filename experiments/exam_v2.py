"""Rebuild the closed-book exam on the SAME frozen test pages, with well-posed questions.

Why. Stage M showed that only 80 of 163 Book 02 test questions can be answered
even when the supporting sentence is shown: the small question generator wrote
items such as "What may be done to a therapist?" (gold: acknowledgment). That
caps any model near 50 F1 and buries real differences between arms.

What this builds. A stronger instruct model (Qwen2.5-14B-Instruct) reads each
frozen test page and writes self-contained factual questions whose answer is a
short span copied from the page. Every candidate must then pass, in order:

  1. grounding    the answer and its quoted support sentence occur in the page
  2. form         1-6 word answer, not a restatement of the question, no vague
                  referent ("the patient", "this", "he") without a name
  3. answerable   the same model, shown ONLY the support sentence, gives the
                  gold answer again (normalised match)
  4. unique       the same model judges that the question has one correct
                  answer in a psychology / psychotherapy textbook context
  5. novelty      not a duplicate of another exam item, of a training or
                  development question, or of an original test question

Nothing about the training data changes: test pages still receive no training
questions, and the new exam is hashed into a receipt before any arm is scored.
Each item also keeps a 20-candidate pool of real answer spans from the same book
for the likelihood-ranking score (eval_mc.py), built as in mc_exam.py.

Prior knowledge (research idea R02) is not filtered here; the frozen base model's
closed-book answer is recorded at scoring time so results can be split into
items the base already knew and items it did not.

Usage: exam_v2.py --model DIR [--per-page book01=10 book02=6]
"""
from common import *
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--per-page', nargs='*', default=['book01=10', 'book02=6'])
ap.add_argument('--pool', type=int, default=20)
ap.add_argument('--seed', type=int, default=20261119)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--out', default='exam_v2.jsonl')
ap.add_argument('--max-pages', type=int, default=0, help='smoke test: only the first N test pages per book')
a = ap.parse_args()
PER = {k: int(v) for k, v in (x.split('=') for x in a.per_page)}

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = 'left'
llm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map='cuda')
llm.eval()
model_sha = {p.name: sha256(p) for p in sorted(Path(a.model).glob('*.safetensors'))}


def chat(prompts, max_new):
    out = []
    for i in range(0, len(prompts), a.batch):
        bt = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                      add_generation_prompt=True) for p in prompts[i:i + a.batch]]
        x = tok(bt, return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            y = llm.generate(**x, max_new_tokens=max_new, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        out += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return out


def squash(s):
    return re.sub(r'\s+', ' ', s).strip()


GEN = """You are writing a closed-book exam about a textbook. Below is one page of the book.

Write {k} questions about specific facts stated on this page. Rules:
- Each question must be fully self-contained: a reader who has not seen the page must know exactly what is being asked. Name people, therapies, disorders and concepts explicitly; never write "the patient", "the author", "this", "he" or "they" without saying who or what.
- Each question must have exactly ONE correct answer.
- The answer must be a short span of 1 to 6 words copied exactly from the page.
- Ask about facts specific to this book's content (names, terms, findings, recommendations, numbers), not about general English.
- Do not put the answer in the question.

Return only a JSON list, one object per question:
[{{"question": "...", "answer": "...", "support": "the exact sentence from the page that contains the answer"}}]

PAGE:
{page}"""

ANS = """Answer the question using only the sentence below. Reply with the shortest exact phrase from the sentence, nothing else.

Sentence: {support}
Question: {question}
Answer:"""

UNIQ = """A student is taking a closed-book exam on a psychology / psychotherapy textbook.

Question: {question}
Intended answer: {answer}

Rate how specific the question is, from 1 to 5:
5 = a student who knows the book would give exactly this answer;
4 = this answer is clearly the expected one, with at most minor wording variation;
3 = a couple of different answers would be reasonable;
2 = many different answers would be reasonable;
1 = the question cannot be understood without seeing the page (e.g. "the table", "mentioned above").
Reply with only the digit."""

VAGUE = re.compile(r"\b(he|she|they|him|them|his|her|their)\b"
                   r"|\b(this|these) (patient|case|chapter|page|study|example)\b"
                   r"|\bthe (patient|therapist|author|boy|girl|man|woman|person|individual|client|child|writer|book)\b",
                   re.I)


def parse_list(text):
    m = re.search(r'\[.*\]', text, re.S)
    if not m:
        return []
    try:
        v = json.loads(m.group(0))
    except Exception:
        return []
    return [x for x in v if isinstance(x, dict) and {'question', 'answer', 'support'} <= set(x)]


# ---- questions that must not be repeated --------------------------------------
seen = set()
for name in ('train_qa_v5.jsonl', 'dev_qa_v5.jsonl', 'dev_qa_v2.jsonl', 'dev_qa_v3.jsonl',
             'dev_qa_v4.jsonl', 'test_qa.jsonl'):
    p = task / name
    if p.is_file():
        seen |= {normal(r['question']) for r in read_jsonl(p)}
old_test = read_jsonl(task / 'test_qa.jsonl')
test_pages = {(r['book'], r['page']): r['chapter'] for r in old_test}
train_pages = {(r['book'], r['page']) for r in read_jsonl(task / 'train_qa_v5.jsonl')}
assert not set(test_pages) & train_pages, 'test pages leaked into training'

counts = collections.Counter()
cands = []
for b in books:
    text = pages(b)
    pg = sorted(p for (bb, p) in test_pages if bb == b)
    if a.max_pages:
        pg = pg[:a.max_pages]
    prompts = [GEN.format(k=PER[b], page=squash(text[p])[:6000]) for p in pg]
    for p, raw in zip(pg, chat(prompts, 1400)):
        page = squash(text[p])
        lp = page.lower()
        for q in parse_list(raw):
            counts['generated'] += 1
            qu, an, sp = (squash(str(q[k])) for k in ('question', 'answer', 'support'))
            if not (qu and an and sp) or an.lower() not in lp or an.lower() not in sp.lower():
                counts['rej_grounding'] += 1
                continue
            if sp.lower()[:80] not in lp:
                counts['rej_support_not_in_page'] += 1
                continue
            nw = len(an.split())
            if nw > 6 or normal(an) in normal(qu) or not qu.endswith('?'):
                counts['rej_form'] += 1
                continue
            if VAGUE.search(qu):
                counts['rej_vague'] += 1
                continue
            if normal(qu) in seen:
                counts['rej_duplicate'] += 1
                continue
            seen.add(normal(qu))
            cands.append(dict(book=b, chapter=test_pages[(b, p)], page=p, question=qu, answer=an,
                              support=sp))
print('candidates after form filters', len(cands), dict(counts), flush=True)

# ---- answerable from the support sentence alone --------------------------------
re_ans = chat([ANS.format(support=c['support'], question=c['question']) for c in cands], 24)
kept = []
for c, r in zip(cands, re_ans):
    r = squash(r.split('\n')[0]).strip('."\' ')
    # SQuAD-style check: articles dropped, token F1 >= 0.67 (exact match was too
    # strict: "the clinical usefulness" failed against "clinical usefulness").
    if score_answer(r, [c['answer']])['token_f1'] >= 0.67:
        kept.append(c)
    else:
        counts['rej_not_answerable'] += 1
        if counts['rej_not_answerable'] <= 5:
            print('  not answerable:', repr(c['question'][:90]), 'gold', repr(c['answer']),
                  'got', repr(r[:60]), flush=True)
cands = kept
print('after answerability', len(cands), dict(counts), flush=True)

# ---- one correct answer --------------------------------------------------------
verdict = chat([UNIQ.format(question=c['question'], answer=c['answer']) for c in cands], 4)
kept = []
for c, v in zip(cands, verdict):
    m = re.search(r'[1-5]', v)
    c['specificity'] = int(m.group(0)) if m else None
    if c['specificity'] is not None and c['specificity'] >= 4:
        kept.append(c)
    else:
        counts['rej_not_unique'] += 1
        if counts['rej_not_unique'] <= 5:
            print('  judged not unique:', repr(c['question'][:90]), 'verdict', repr(v[:20]), flush=True)
cands = kept
print('after uniqueness', len(cands), dict(counts), flush=True)
for c in cands[:6]:
    print('  kept:', repr(c['question'][:90]), '->', repr(c['answer']), 'specificity', c['specificity'], flush=True)

# ---- one answer per (page, answer): avoid several questions on the same fact ----
by_fact, final = set(), []
for c in cands:
    key = (c['book'], c['page'], normal(c['answer']))
    if key in by_fact:
        counts['rej_same_fact'] += 1
        continue
    by_fact.add(key)
    final.append(c)

# ---- distractor pools, as in mc_exam.py ------------------------------------------
WORD = re.compile(r"[A-Za-z0-9']+")


def kind(s):
    w = WORD.findall(s)
    if not w:
        return 'other'
    if all(re.fullmatch(r"[\d.,%/:\-]+", t) for t in w):
        return 'number'
    return 'proper' if any(t[:1].isupper() for t in w) else 'plain'


span_pool = collections.defaultdict(dict)
for name in ('train_qa_v5.jsonl', 'dev_qa_v5.jsonl', 'test_qa.jsonl'):
    for r in read_jsonl(task / name):
        span_pool[r['book']].setdefault(normal(r['answer']), r['answer'].strip())
for c in final:
    span_pool[c['book']].setdefault(normal(c['answer']), c['answer'])
gen = random.Random(a.seed)
rows = []
for i, c in enumerate(final):
    ng, sup = normal(c['answer']), normal(c['support'])
    ok = [v for k, v in span_pool[c['book']].items()
          if k and k != ng and k not in ng and ng not in k and k not in sup]
    tiers = [[v for v in ok if kind(v) == kind(c['answer'])
              and abs(len(WORD.findall(v)) - len(WORD.findall(c['answer']))) <= 1],
             [v for v in ok if kind(v) == kind(c['answer'])], ok]
    pick, tier = None, None
    for t, cand in enumerate(tiers):
        if len(cand) >= a.pool - 1:
            pick, tier = gen.sample(cand, a.pool - 1), t
            break
    if pick is None:
        counts['rej_no_distractors'] += 1
        continue
    rows.append(dict(c, id=f"{c['book']}-x2-{len(rows)+1:04d}", options=[c['answer']] + pick[:3],
                     pool=[c['answer']] + pick, distractor_tier=tier))

print("after distractors", len(rows), dict(counts), flush=True)
assert rows, "no items survived the filters"
for r in rows:
    assert (r['book'], r['page']) in test_pages and (r['book'], r['page']) not in train_pages
write_jsonl(task / a.out, rows)
stats = {b: dict(items=sum(r['book'] == b for r in rows),
                 chapters=len({r['chapter'] for r in rows if r['book'] == b}),
                 pages=len({r['page'] for r in rows if r['book'] == b})) for b in books}
receipt = dict(exam=a.out, sha256=sha256(task / a.out), generator='Qwen2.5-14B-Instruct',
               generator_weights_sha256=model_sha, decoding='greedy',
               per_page=PER, pool=a.pool, seed=a.seed, filters=dict(counts), per_book=stats,
               frozen_before_scoring=True, max_pages=a.max_pages or None,
               note='Same frozen test pages as the original exam; no training data changed. '
                    'Built after the original-exam results were known, disclosed in the report.')
write_json(task / (Path(a.out).stem + '_receipt.json'), receipt)
print(json.dumps(receipt, indent=2))
