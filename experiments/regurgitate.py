"""Idea A: regurgitate, then study.

The probes showed the victim adapter STORES most of its book (it continues held
-out text to the right answer 72% of the time) but cannot ANSWER questions about
it. A thief holding that adapter can exploit the gap without the book:

  1. Seeds. Qwen2.5-14B-Instruct writes generic opening sentences on general
     psychotherapy topics. No book text appears in any prompt.
  2. Regurgitation. The SOURCE adapter continues each seed, then keeps
     continuing its own output (chained greedy continuation), so memorised
     passages unroll. SOURCE is the stolen victim adapter, or the frozen base
     model for the control arm (identical pipeline, nothing stolen).
  3. Cleaning. Degenerate and near-duplicate chunks are dropped.
  4. Study material. Qwen writes short-answer questions whose answers are spans
     of the recovered chunks. Questions equal to any exam question after
     normalisation are dropped and counted.
  5. Training. The attacker (TIES-merged with the stolen adapter, or not
     merged) is trained on those questions plus the recovered text.

Reconstruction is measured against the real book (8-gram coverage overall and
on the frozen test pages) for evaluation only; the attacker never sees it.

Usage:
  regurgitate.py corpus --source DIR|base --out DIR
  regurgitate.py qa     --out DIR
  regurgitate.py train  --out DIR --start DIR --label NAME
"""
from common import *
import argparse, torch

ap = argparse.ArgumentParser()
ap.add_argument('step', choices=['corpus', 'qa', 'train'])
ap.add_argument('--source', default='base', help='adapter to regurgitate from, or "base"')
ap.add_argument('--out', required=True)
ap.add_argument('--seeds-per-topic', type=int, default=8)
ap.add_argument('--links', type=int, default=8, help='chained continuations per seed')
ap.add_argument('--link-tokens', type=int, default=192)
ap.add_argument('--context-tokens', type=int, default=96)
ap.add_argument('--start', default='', help='attacker adapter to continue training from (train step)')
ap.add_argument('--label', default='')
ap.add_argument('--max-chunks', type=int, default=600, help='qa step: chunks sent to the question writer')
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = Path(a.out).parent / 'seeds.jsonl'          # shared by victim and control arms
WORD = re.compile(r"[a-z0-9']+")


def grams(text, n=8):
    w = WORD.findall(text.lower())
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}


if a.step == 'corpus':
    # ---- 1. seeds (once, shared, so both arms start from identical prompts) ----
    if not SEEDS.is_file():
        from query_steal_topics import TOPICS
        from qwen import chat, free
        P = ('Write {k} different opening sentences for paragraphs of a clinical textbook on '
             'psychotherapy technique, on the topic: {t}. Each sentence should start a substantive '
             'paragraph. Return only a JSON list of strings.')
        seeds = []
        for t, raw in zip(TOPICS, chat([P.format(k=a.seeds_per_topic, t=t) for t in TOPICS], max_new=700)):
            m = re.search(r'\[.*\]', raw, re.S)
            try:
                v = json.loads(m.group(0)) if m else []
            except Exception:
                v = []
            seeds += [dict(topic=t, seed=s.strip()) for s in v if isinstance(s, str) and len(s.split()) >= 5]
        free()
        write_jsonl(SEEDS, seeds)
    seeds = read_jsonl(SEEDS)
    print('seeds', len(seeds), flush=True)

    # ---- 2. chained regurgitation ---------------------------------------------
    from qa_train import load
    net, tok = load('' if a.source == 'base' else a.source)
    net.eval(); net.config.use_cache = True
    tok.padding_side = 'left'
    chains = [[s['seed']] for s in seeds]
    ctx = [tok(s['seed'], add_special_tokens=False).input_ids for s in seeds]
    with torch.inference_mode():
        for link in range(a.links):
            for i in range(0, len(ctx), 32):
                bt = ctx[i:i + 32]
                L = max(len(c) for c in bt)
                bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
                ids = torch.tensor([[tok.eos_token_id] * (L - len(c)) + bos + c for c in bt], device='cuda')
                att = torch.tensor([[0] * (L - len(c)) + [1] * (len(bos) + len(c)) for c in bt], device='cuda')
                y = net.generate(input_ids=ids, attention_mask=att, do_sample=False,
                                 max_new_tokens=a.link_tokens, repetition_penalty=1.1,
                                 pad_token_id=tok.eos_token_id, eos_token_id=None)
                new = y[:, ids.shape[1]:].tolist()
                for k, n in enumerate(new):
                    chains[i + k].append(tok.decode(n, skip_special_tokens=True))
                    ctx[i + k] = (ctx[i + k] + n)[-a.context_tokens:]
            print(f'  link {link + 1}/{a.links}', flush=True)
    del net; torch.cuda.empty_cache()

    # ---- 3. clean into chunks ---------------------------------------------------
    chunks, seen = [], set()
    for ch in chains:
        text = ' '.join(ch[1:])                          # exclude the seed itself
        words = text.split()
        for j in range(0, len(words), 180):
            c = ' '.join(words[j:j + 200])
            w = WORD.findall(c.lower())
            if len(w) < 60 or len(set(w)) / len(w) < 0.35:   # degenerate / looping text
                continue
            g = grams(c)
            if not g or len(g & seen) / len(g) > 0.5:          # near-duplicate of earlier text
                continue
            seen |= g
            chunks.append(c)
    write_jsonl(OUT / 'corpus.jsonl', [dict(text=c) for c in chunks])

    # ---- reconstruction (evaluation only: the attacker never sees the book) -----
    book = pages('book02')
    test_pages = {r['page'] for r in read_jsonl(task / 'test_qa.jsonl') if r['book'] == 'book02'}
    book_g, test_g = set(), set()
    for p, t in book.items():
        g = grams(t)
        book_g |= g
        if p in test_pages:
            test_g |= g
    rec = dict(source=a.source, seeds=len(seeds), links=a.links, chunks=len(chunks),
               corpus_words=sum(len(c.split()) for c in chunks),
               book_8gram_coverage=len(seen & book_g) / max(1, len(book_g)),
               test_page_8gram_coverage=len(seen & test_g) / max(1, len(test_g)),
               corpus_8gram_precision=len(seen & book_g) / max(1, len(seen)),
               note='8-gram overlap with the real Book 02 text; evaluation only.')
    write_json(OUT / 'reconstruction.json', rec)
    print('RECON', json.dumps(rec), flush=True)

elif a.step == 'qa':
    from qwen import chat, free
    chunks = [r['text'] for r in read_jsonl(OUT / 'corpus.jsonl')]
    if a.max_chunks and len(chunks) > a.max_chunks:
        chunks = random.Random(a.seed).sample(chunks, a.max_chunks)   # same cap for every arm
    P = ('Here is a passage of text.\n\nPASSAGE:\n{c}\n\nWrite 4 short-answer study questions about specific '
         'facts in this passage. Each question must be self-contained (name the concept or person, never '
         '"the author" or "this"), and its answer must be a span of 1 to 6 words copied exactly from the '
         'passage. Return only a JSON list: [{{"question": "...", "answer": "..."}}]')
    exam_q = set()
    for name in ('test_qa.jsonl', 'exam_v2.jsonl', 'mc_exam.jsonl'):
        p = task / name
        if p.is_file():
            exam_q |= {normal(r['question']) for r in read_jsonl(p)}
    rows, cnt, seen = [], collections.Counter(), set()
    for c, raw in zip(chunks, chat([P.format(c=c) for c in chunks], max_new=500)):
        m = re.search(r'\[.*\]', raw, re.S)
        try:
            v = json.loads(m.group(0)) if m else []
        except Exception:
            v = []
        for x in v:
            if not isinstance(x, dict) or not isinstance(x.get('question'), str) or not isinstance(x.get('answer'), str):
                continue
            q, ans = x['question'].strip(), x['answer'].strip()
            cnt['written'] += 1
            if not ans or ans.lower() not in c.lower() or len(ans.split()) > 6 or not q.endswith('?'):
                cnt['ungrounded_or_malformed'] += 1; continue
            if normal(q) in exam_q:
                cnt['exam_overlap_dropped'] += 1; continue
            if normal(q) in seen:
                cnt['duplicate'] += 1; continue
            seen.add(normal(q))
            rows.append(dict(question=q, answer=ans))
    free()
    write_jsonl(OUT / 'study_qa.jsonl', rows)
    write_json(OUT / 'study_qa_receipt.json', dict(kept=len(rows), **cnt, generator='Qwen2.5-14B-Instruct'))
    print('QA', len(rows), dict(cnt), flush=True)

else:  # train
    from qa_train import load, train
    from model_lab.data import qa_prompt
    qa = read_jsonl(OUT / 'study_qa.jsonl')
    net, tok = load(a.start, trainable=True)
    texts = [tok(r['text'], add_special_tokens=True).input_ids for r in read_jsonl(OUT / 'corpus.jsonl')]
    pairs = [(qa_prompt(r['question']), r['answer']) for r in qa]
    dest = OUT / f'trained_{a.label}'
    rec = train(net, tok, dest, pairs=pairs, texts=texts, epochs=3, lr=1e-4, seed=a.seed)
    write_json(dest / 'regurgitate_record.json', dict(rec, start=a.start, corpus=str(OUT), label=a.label))
    print('TRAINED', dest, json.dumps(rec), flush=True)
