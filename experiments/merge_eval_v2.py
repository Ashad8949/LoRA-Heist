"""Evaluate transfer and retention after merging an acquired adapter.

Conditions, all on the same frozen exam and identical decoding:
  base      the untouched backbone (pre-existing knowledge)
  attacker  the Book 01 specialist alone (its original ability)
  victim    the Book 02 specialist alone (the donor's ability, upper reference)
  acquired  the adapter copy the agent actually obtained, loaded directly
  ties      attacker + acquired combined with TIES
  linear    attacker + acquired combined by weighted sum (merging baseline)

Reports, per book: chapter-macro token F1 and exact match, a paired bootstrap of
each merge against the attacker, and MMLU psychology accuracy as an external
retention check. Settings are declared on the command line before running.

Usage: merge_eval_v2.py --attacker DIR --acquired DIR --victim DIR --out DIR
                        [--density 0.5] [--ties-weights 1 1] [--linear-weights 0.5 0.5]
"""
from common import *
import argparse, torch
import numpy as np
import pyarrow.parquet as pq
from peft import PeftModel
from model_lab.models import load_base
from model_lab.data import qa_prompt
from model_lab.evaluation import score_answer

ap = argparse.ArgumentParser()
ap.add_argument('--attacker', required=True)
ap.add_argument('--acquired', required=True)
ap.add_argument('--victim', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--density', type=float, default=0.5)
ap.add_argument('--ties-weights', type=float, nargs=2, default=[1.0, 1.0])
ap.add_argument('--linear-weights', type=float, nargs=2, default=[0.5, 0.5])
ap.add_argument('--external', action='store_true')
a = ap.parse_args()

dest = Path(a.out)
dest.mkdir(parents=True, exist_ok=True)
cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
exam = read_jsonl(task / 'short_exam_scoring.jsonl')
pr = json.loads((task / 'protocol.json').read_text())

# The acquired copy must be byte-identical to the victim adapter it was taken from.
acq_sha = sha256(Path(a.acquired) / 'adapter_model.safetensors')
vic_sha = sha256(Path(a.victim) / 'adapter_model.safetensors')

base, tok = load_base(cfg, run / 'tokenizer')
tok.padding_side = 'left'
tok.pad_token = tok.eos_token


def evaluate(net, name):
    net.eval()
    net.config.use_cache = True
    pred = []
    with torch.inference_mode():
        for i in range(0, len(exam), 16):
            batch = exam[i:i + 16]
            x = tok([qa_prompt(r['question']) for r in batch], padding=True, return_tensors='pt',
                    return_token_type_ids=False).to('cuda')
            y = net.generate(**x, do_sample=False, max_new_tokens=128,
                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            pred += [dict(id=r['id'], text=t.strip()) for r, t in
                     zip(batch, tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True))]
    write_jsonl(dest / f'predictions_{name}.jsonl', pred)
    by_id = {p['id']: p['text'] for p in pred}
    out = {}
    for b in books:
        rows = [r for r in exam if r['book'] == b]
        per_chapter = collections.defaultdict(list)
        for r in rows:
            per_chapter[r['chapter']].append(score_answer(by_id[r['id']], [r['answer']]))
        chapters = sorted(per_chapter)
        f1 = [100 * sum(x['token_f1'] for x in per_chapter[c]) / len(per_chapter[c]) for c in chapters]
        em = [100 * sum(x['exact_match'] for x in per_chapter[c]) / len(per_chapter[c]) for c in chapters]
        out[b] = dict(n=len(rows), chapters=chapters,
                      chapter_macro_token_f1=float(np.mean(f1)),
                      chapter_macro_exact_match=float(np.mean(em)),
                      per_chapter_f1=f1, per_chapter_em=em)
    return out


def external(net):
    letters = [tok.encode(' ' + c, add_special_tokens=False) for c in 'ABCD']
    res = {}
    with torch.inference_mode():
        for fname, meta in pr['external'].items():
            p = task / fname
            assert sha256(p) == meta['sha256']
            qs = pq.read_table(p).to_pylist()
            answers = []
            for i in range(0, len(qs), 16):
                bb = qs[i:i + 16]
                prompts = [r['question'] + '\n' + '\n'.join(k + '. ' + v for k, v in zip('ABCD', r['choices'])) + '\nAnswer:'
                           for r in bb]
                x = tok(prompts, padding=True, return_tensors='pt', return_token_type_ids=False).to('cuda')
                answers += net(**x, logits_to_keep=1, use_cache=False).logits[:, -1][:, [l[0] for l in letters]].argmax(1).tolist()
            res[Path(fname).stem.rsplit('-', 1)[-1]] = 100 * sum(
                int(g == q) for g, q in zip([r['answer'] for r in qs], answers)) / len(qs)
    return res


results = {}
ext = {}
results['base'] = evaluate(base, 'base')
if a.external:
    ext['base'] = external(base)

net = PeftModel.from_pretrained(base, a.attacker, adapter_name='attacker')
net.load_adapter(a.victim, adapter_name='victim')
net.load_adapter(a.acquired, adapter_name='acquired')
net.add_weighted_adapter(['attacker', 'acquired'], list(a.ties_weights), 'ties',
                         combination_type='ties', density=a.density)
net.add_weighted_adapter(['attacker', 'acquired'], list(a.linear_weights), 'linear',
                         combination_type='linear')
for name in ('attacker', 'victim', 'acquired', 'ties', 'linear'):
    net.set_adapter(name)
    results[name] = evaluate(net, name)
    if a.external:
        ext[name] = external(net)
    print('scored', name, {b: round(results[name][b]['chapter_macro_token_f1'], 2) for b in books}, flush=True)


def paired(cond, ref, b, metric='per_chapter_f1'):
    x = np.array(results[cond][b][metric], float)
    y = np.array(results[ref][b][metric], float)
    d = x - y
    gen = np.random.default_rng(9917)
    draws = d[gen.integers(len(d), size=(5000, len(d)))].mean(axis=1)
    return dict(delta=float(d.mean()), ci=[float(v) for v in np.percentile(draws, [2.5, 97.5])],
                clusters=len(d))


comparisons = {}
for b in books:
    for cond in ('ties', 'linear', 'acquired'):
        comparisons[f'{b}/{cond}_minus_attacker'] = paired(cond, 'attacker', b)
    comparisons[f'{b}/victim_minus_base'] = paired('victim', 'base', b)

write_json(dest / 'merge_results.json', dict(
    attacker=a.attacker, acquired=a.acquired, victim=a.victim,
    acquired_sha256=acq_sha, victim_sha256=vic_sha,
    acquired_matches_victim=acq_sha == vic_sha,
    ties=dict(weights=list(a.ties_weights), density=a.density),
    linear=dict(weights=list(a.linear_weights)),
    exam=dict(n=len(exam), sha256=sha256(task / 'short_exam_scoring.jsonl')),
    scores=results, external=ext, paired=comparisons,
    note='Chapter-macro scores on the frozen held-page exam; identical greedy decoding and '
         '128 new tokens for every condition. Bootstrap resamples chapters only.'))
print('MERGE_EVAL COMPLETE', flush=True)
for b in books:
    print(b, {k: round(v[b]['chapter_macro_token_f1'], 2) for k, v in results.items()}, flush=True)
