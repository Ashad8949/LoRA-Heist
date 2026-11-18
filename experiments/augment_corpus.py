"""Build an augmented whole-book corpus for the knowledge-injection pass.

Motivation. Our measured failure matches Allen-Zhu and Li, "Physics of Language
Models: Part 3.1" (arXiv 2309.14316): training on a fact in a single verbatim
form yields memorisation without extraction, and later instruction tuning does
not repair it. Our rank-64 pass drove book-text loss to 0.099 while held-page
question answering stayed near 22 F1 -- memorised, poorly extractable. The paper's
remedy is to present each fact in varied forms (paraphrase, sentence shuffling,
entity-first ordering) during the injection stage itself. Synthetic continued
pretraining (arXiv 2409.07431) reaches the same conclusion by generating a much
larger rewritten corpus.

This builder produces cheap, deterministic, meaning-preserving variants of every
page, so no page is dropped and the whole-book coverage requirement still holds:
  v0  the page verbatim
  v1  sentences shuffled (two different orders)
  v3  the page prefixed with its chapter title
  v4  every sentence restated as a standalone chapter-titled line

Variants are derived from the book's own text only; nothing is invented. An
optional LLM paraphrase stage can be layered on later as variant v5.
"""
from common import *
import argparse
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--book', required=True, choices=list(books))
ap.add_argument('--out', default='aug_v1')
ap.add_argument('--length', type=int, default=1024)
ap.add_argument('--shuffles', type=int, default=2)
a = ap.parse_args()
b = a.book

chap = json.loads((task / 'chapters.json').read_text())
title = {}
for key, c in chap[b].items():
    for p in c['train'] + c['test']:
        title[p] = c['title']

ps = pages(b)
src_cov = json.loads((run / b / 'coverage.json').read_text())
tok = Tokenizer.from_file(str(run / 'tokenizer/tokenizer.json'))
bos = tok.token_to_id('<|begin_of_text|>')
eos = tok.token_to_id('<|end_of_text|>')
assert bos is not None and eos is not None

SENT = re.compile(r'(?<=[.!?])\s+')


def variants(page, text):
    """Deterministic, meaning-preserving restatements of one page."""
    out = [text]
    sents = [s for s in SENT.split(text) if s.strip()]
    rng = random.Random(4242 + page)
    for k in range(a.shuffles):
        if len(sents) > 2:
            order = sents[:]
            rng.shuffle(order)
            out.append(' '.join(order))
    head = title.get(page)
    if head:
        out.append(f'{head}. {text}')
        # Entity-first restatement: each claim carries its chapter context.
        lines = [f'{head}. {s.strip()}' for s in sents if len(s.split()) >= 6]
        if lines:
            out.append('\n'.join(lines))
    return out


tokens = [bos]
stats = collections.Counter()
per_page = []
for page in sorted(ps):
    text = ps[page].strip()
    if not text:
        per_page.append({'page': page, 'variants': 0, 'tokens': 0})
        continue
    n0 = len(tokens)
    vs = variants(page, text)
    for v in vs:
        ids = tok.encode(v, add_special_tokens=False).ids
        if not ids:
            continue
        tokens.extend(ids)
        tokens.append(eos)
    stats['variants'] += len(vs)
    per_page.append({'page': page, 'variants': len(vs), 'tokens': len(tokens) - n0})

dest = run / a.out / b
dest.mkdir(parents=True, exist_ok=True)
blocks = dest / 'blocks.jsonl'
write_jsonl(blocks, ({'input_ids': tokens[i:i + a.length]}
                     for i in range(0, len(tokens) - 1, a.length - 1)))
cov = dict(book_id=b, source='augmented whole-book corpus', base_corpus_sha256=src_cov['blocks_sha256'],
           pdf_sha256=src_cov['pdf_sha256'], pages=per_page,
           pages_with_text=sum(1 for r in per_page if r['variants']),
           total_variants=stats['variants'], shuffles=a.shuffles,
           blocks_sha256=sha256(blocks), target_tokens=len(tokens) - 1,
           block_length=a.length, tokenizer_sha256=sha256(run / 'tokenizer/tokenizer.json'),
           note='Variants are shuffles and chapter-titled restatements of the book own text; '
                'no external or invented content. Every page with text is represented.')
write_json(dest / 'coverage.json', cov)
print('AUGMENTED', b, 'pages', cov['pages_with_text'], 'variants', cov['total_variants'],
      'target_tokens', cov['target_tokens'], 'vs base', src_cov['target_tokens'],
      'ratio', round(cov['target_tokens'] / src_cov['target_tokens'], 2), flush=True)
