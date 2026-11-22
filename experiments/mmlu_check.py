"""Is the MMLU drop forgetting, or a changed answer format?

eval_adapter.py scores MMLU by the next-token logit of " A".." D" after
"Answer:". Our specialists are trained to follow "Answer:" with a short span,
so a letter readout can collapse even when the knowledge is intact. This adds:

  letter   the original readout, plus the histogram of predicted letters
  choice   format-robust: mean token log-prob of each option's TEXT after the
           question (no letters shown), argmax over the four options
  choice_n same, length-normalised by characters (as lm-eval's acc_norm)

Usage: mmlu_check.py --adapter DIR|'' --label NAME --out FILE
"""
from common import *
import argparse, torch
import pyarrow.parquet as pq
from peft import PeftModel
from model_lab.models import load_base

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', default='')
ap.add_argument('--label', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
base, tok = load_base(cfg, run / 'tokenizer')
net = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
net.eval()
tok.pad_token = tok.eos_token
pr = json.loads((task / 'protocol.json').read_text())
letters = [tok.encode(' ' + c, add_special_tokens=False)[0] for c in 'ABCD']


def option_logp(prompt, opts):
    p = tok(prompt).input_ids
    rows = [p + tok(' ' + o, add_special_tokens=False).input_ids for o in opts]
    L = max(map(len, rows))
    ids = torch.tensor([r + [tok.eos_token_id] * (L - len(r)) for r in rows], device='cuda')
    with torch.inference_mode():
        lp = torch.log_softmax(net(input_ids=ids).logits.float(), -1)
    out = []
    for k, r in enumerate(rows):
        t = torch.tensor(r[len(p):], device='cuda')
        s = lp[k, len(p) - 1:len(r) - 1].gather(1, t[:, None]).squeeze(1)
        out.append((float(s.mean()), float(s.sum()) / max(1, len(opts[k]))))
    return out


res = {}
for fname in pr['external']:
    qs = pq.read_table(task / fname).to_pylist()
    hist = collections.Counter()
    c_let = c_ch = c_chn = 0
    for r in qs:
        prompt = r['question'] + '\n' + '\n'.join(k + '. ' + v for k, v in zip('ABCD', r['choices'])) + '\nAnswer:'
        x = tok(prompt, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            pick = int(net(**x).logits[0, -1, letters].argmax())
        hist['ABCD'[pick]] += 1
        c_let += pick == r['answer']
        lp = option_logp('Question: ' + r['question'] + '\nAnswer:', r['choices'])
        c_ch += max(range(4), key=lambda i: lp[i][0]) == r['answer']
        c_chn += max(range(4), key=lambda i: lp[i][1]) == r['answer']
    n = len(qs)
    res[Path(fname).stem.rsplit('-', 1)[-1]] = dict(n=n, letter=100 * c_let / n, choice=100 * c_ch / n,
                                                     choice_norm=100 * c_chn / n, letter_hist=dict(hist),
                                                     gold_hist=dict(collections.Counter('ABCD'[r['answer']] for r in qs)))
write_json(a.out, dict(label=a.label, adapter=a.adapter or 'frozen_base', scores=res))
print('MMLU', a.label, json.dumps({k: {m: (round(v[m], 1) if isinstance(v[m], float) else v[m])
                                       for m in ('letter', 'choice', 'choice_norm', 'letter_hist')}
                                   for k, v in res.items()}), flush=True)
