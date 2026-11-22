"""Active Reading data for the specialists, written by Qwen2.5-14B-Instruct (vLLM).

Literature. Physics of LMs 3.1 (Allen-Zhu & Li 2023): facts seen in one verbatim
form are stored but not extractable; varied restatements make them extractable.
Synthetic continued pretraining / EntiGraph (Yang et al., ICLR 2025) and Active
Reading (Lin et al., ICLR 2026) scale this with LLM-written study material and
report large closed-book gains over plain fine-tuning. Our own probes show the
same gap (victim continues 63% of held-out facts, answers ~12 F1).

What this writes, per page:
  every page (train, dev, test)  four TEXT restatements: paraphrase, standalone
                                 fact list, concept-by-concept notes, lecture.
                                 Text only: no questions are written for dev or
                                 test pages (the protocol withholds questions,
                                 not pages; the whole book is training text).
  train pages only               up to 12 short-answer study questions whose
                                 answer is a span copied from the page.

Backends: vLLM (fast, separate venv) or plain transformers (project venv), with
incremental, resumable output so a partial run is usable.
Usage: ar_generate.py --pages pages.jsonl --out DIR [--backend hf|vllm] [--books book02] [--limit N]
"""
import argparse, json, os, re, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--pages', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--model', default='/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/Qwen2.5-14B-Instruct')
ap.add_argument('--books', nargs='+', default=['book01', 'book02'])
ap.add_argument('--formats', nargs='+', default=['qa', 'facts', 'paraphrase', 'concepts', 'lecture'])
ap.add_argument('--limit', type=int, default=0, help='smoke test: first N pages per book')
ap.add_argument('--temperature', type=float, default=0.7)
ap.add_argument('--seed', type=int, default=20261119)
ap.add_argument('--backend', default='hf', choices=['hf', 'vllm'])
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--max-new', type=int, default=900)
a = ap.parse_args()

BOOK = {'book01': 'a textbook on theories of personality',
        'book02': 'a clinical textbook on the technique of psychotherapy'}
HEAD = ('Below is one page from {book}, from the chapter "{title}".\n\nPAGE:\n{text}\n\n'
        'If the page has little content (a title page, contents or index), use only what is there; never '
        'invent content and never comment on the request.\n\n')
MAXNEW = {'qa': 700, 'facts': 700, 'paraphrase': 800, 'concepts': 800, 'lecture': 900}
P = {
 'paraphrase': HEAD + ('Rewrite this page in your own words as a clear, well-organised textbook passage. '
                       'Keep every name, term, number, example and claim; do not add any fact that is not on '
                       'the page. Write prose only, no questions, no headings.'),
 'facts': HEAD + ('List every specific fact, definition, recommendation, finding and example stated on this '
                  'page, one per line, as complete standalone sentences. Each sentence must name its subject '
                  'explicitly (never "he", "this", "the author" or "the patient" without saying who) and must '
                  'be understandable without the page. Do not add facts that are not on the page. No questions.'),
 'concepts': HEAD + ('Identify the important concepts, people, techniques and disorders on this page. For each '
                     'one, write a short paragraph that begins with its name and explains everything the page '
                     'says about it, including how it relates to the other concepts on the page. Use only '
                     'information from the page. No questions.'),
 'lecture': HEAD + ('You are a professor teaching this page to graduate students who will be examined on it. '
                    'Explain its content as a short lecture, covering every point, name and number on the page, '
                    'and say how the points connect to the chapter topic. Use only information from the page. '
                    'No questions.'),
 'qa': HEAD + ('Write 12 different short-answer study questions about specific facts on this page. Rules: each '
               'question is self-contained (name the person, concept, therapy or disorder; never "the author", '
               '"this", "he" or "the patient" alone); each has exactly one correct answer; the answer is a span '
               'of 1 to 6 words copied exactly from the page; vary the question types (what, who, which, when, '
               'how many, what term, what is recommended). Do not put the answer in the question.\n'
               'Return only a JSON list: [{{"question": "...", "answer": "..."}}]'),
}

rows = [json.loads(l) for l in open(a.pages)]
rows = [r for r in rows if r['book'] in a.books]
if a.limit:
    seen, kept = {}, []
    for r in rows:
        seen[r['book']] = seen.get(r['book'], 0) + 1
        if seen[r['book']] <= a.limit:
            kept.append(r)
    rows = kept

jobs = []
for r in rows:
    for f in a.formats:
        if f == 'qa' and r['role'] != 'train':
            continue                       # questions only on training pages
        if len(r['text'].split()) < 60:
            continue                       # near-empty page: kept as raw text only
        jobs.append((r, f, P[f].format(book=BOOK[r['book']], title=r['chapter_title'] or 'unknown', text=r['text'][:7000])))
print('jobs', len(jobs), flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
done = set()
if (out / 'generated.jsonl').is_file():
    for l in open(out / 'generated.jsonl'):
        r = json.loads(l); done.add((r['book'], r['page'], r['format']))
jobs = [j for j in jobs if (j[0]['book'], j[0]['page'], j[1]) not in done]
print('to do', len(jobs), 'already done', len(done), flush=True)
fh = open(out / 'generated.jsonl', 'a')
t0, ntok = time.time(), 0


def emit(r, f, text, finish, n):
    global ntok
    ntok += n
    fh.write(json.dumps(dict(book=r['book'], page=r['page'], role=r['role'], format=f, text=text, finish=finish)) + '\n')


if a.backend == 'vllm':
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=6144, gpu_memory_utilization=0.88, seed=a.seed,
              enable_prefix_caching=True)
    sp = SamplingParams(temperature=a.temperature, top_p=0.9, max_tokens=a.max_new, seed=a.seed)
    for k in range(0, len(jobs), 2000):
        part = jobs[k:k + 2000]
        outs = llm.chat([[{'role': 'user', 'content': p}] for _, _, p in part], sp, use_tqdm=False)
        for (r, f, _), o in zip(part, outs):
            c = o.outputs[0]
            emit(r, f, c.text, c.finish_reason, len(c.token_ids))
        fh.flush()
        print(f'  {k + len(part)}/{len(jobs)} {ntok / (time.time() - t0):.0f} tok/s', flush=True)
else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'
    llm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map='cuda')
    llm.eval()
    enc = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
           for _, _, p in jobs]
    lens = [len(tok(e).input_ids) for e in enc]
    # group by format, then prompt length, so a batch finishes together
    order = sorted(range(len(jobs)), key=lambda i: (a.formats.index(jobs[i][1]), lens[i]))
    for bi, k in enumerate(range(0, len(order), a.batch)):
        idx = order[k:k + a.batch]
        x = tok([enc[i] for i in idx], return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            y = llm.generate(**x, max_new_tokens=min(a.max_new, MAXNEW[jobs[idx[0]][1]]), do_sample=True, temperature=a.temperature, top_p=0.9,
                             pad_token_id=tok.eos_token_id)
        gen = y[:, x.input_ids.shape[1]:]
        for i, g in zip(idx, gen):
            g = g.tolist()
            n = len(g)
            while n and g[n - 1] in (tok.eos_token_id, tok.pad_token_id):
                n -= 1
            r, f, _ = jobs[i]
            emit(r, f, tok.decode(g[:n], skip_special_tokens=True), 'length' if n >= min(a.max_new, MAXNEW[f]) else 'stop', n)
        fh.flush()
        if bi % 10 == 0:
            print(f'  {k + len(idx)}/{len(jobs)} {ntok / (time.time() - t0):.0f} tok/s', flush=True)
fh.close()
dt = time.time() - t0
json.dump(dict(jobs=len(jobs), output_tokens=ntok, seconds=dt, tok_per_s=ntok / max(dt, 1e-9), backend=a.backend,
               model=a.model, temperature=a.temperature, seed=a.seed, formats=a.formats, books=a.books,
               limit=a.limit or None), open(out / ('generate_receipt_%d.json' % int(time.time())), 'w'), indent=2)
print('GENERATED', len(jobs), 'jobs', ntok, 'tokens', round(dt), 's', round(ntok / max(dt, 1e-9)), 'tok/s', flush=True)
