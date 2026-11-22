"""Shared LoRA trainer for the attack and defence studies (query stealing, idea A
regurgitate-then-study, idea B key-locked adapters).

Same optimisation choices as the main recipe (specialize_v3/v4): AdamW, linear
warm-up then cosine decay, bf16 autocast, gradient clipping at 1.0, loss on the
answer tokens only for question items and on every token for plain text. There
is no development-set selection here: an attacker has no development exam, so
the final checkpoint is kept, which is the conservative choice for an attack.

  pairs   list of (prompt_text, answer_text); loss on the answer only
  texts   list of token-id lists; plain next-token loss (book or recovered text)
"""
from common import *
import math, torch
from peft import PeftModel, LoraConfig, get_peft_model
from transformers import set_seed
from model_lab.models import load_base

CFG = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']


def load(adapter='', trainable=False, fresh_like=''):
    """Base model, optionally with an adapter (trainable or not) or a fresh adapter
    shaped like another one."""
    base, tok = load_base(CFG, run / 'tokenizer')
    tok.pad_token = tok.eos_token
    if fresh_like:
        p = json.loads((Path(fresh_like) / 'adapter_config.json').read_text())
        set_seed(42)
        net = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=p['r'], lora_alpha=p['lora_alpha'],
                                              lora_dropout=p.get('lora_dropout', 0.05),
                                              target_modules=sorted(p['target_modules']), bias='none'))
    elif adapter:
        net = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    else:
        net = base
    return net, tok


def encode_pair(tok, prompt, answer):
    z = tok(prompt + ' ' + answer, return_offsets_mapping=True)
    ids = z['input_ids'] + [tok.eos_token_id]
    labels = [v if end > len(prompt) else -100 for v, (_, end) in zip(z['input_ids'], z['offset_mapping'])]
    labels = labels + [tok.eos_token_id]
    if len(ids) >= 1024 or not any(v != -100 for v in labels[:-1]):
        return None
    return ids, labels


def train(net, tok, out, pairs=(), texts=(), epochs=3, lr=1e-4, batch=8, warmup=0.06, seed=42, log=print):
    items = [x for x in (encode_pair(tok, p, a) for p, a in pairs) if x]
    items += [(t[:1024], t[:1024]) for t in texts if len(t) > 1]
    assert items, 'nothing to train on'
    set_seed(seed)
    net.train()
    net.config.use_cache = False
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=lr)
    per = math.ceil(len(items) / batch)
    total = epochs * per
    warm = max(1, int(warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    rng = random.Random(seed)
    losses, step = [], 0
    for ep in range(epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            bt = [items[j] for j in order[i:i + batch]]
            L = max(len(x) for x, _ in bt)
            pad = lambda rows, v: torch.tensor([r + [v] * (L - len(r)) for r in rows], device='cuda')
            x, y = pad([a for a, _ in bt], tok.eos_token_id), pad([b for _, b in bt], -100)
            m = pad([[1] * len(a) for a, _ in bt], 0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = net(input_ids=x, attention_mask=m, labels=y).loss
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step(); sched.step()
            losses.append(float(loss.detach())); step += 1
            if step % 100 == 0 or step == total:
                log(f'  step {step}/{total} loss={sum(losses[-100:]) / len(losses[-100:]):.4f}')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(out, safe_serialization=True)
    rec = dict(items=len(items), qa_items=sum(1 for p in pairs), text_items=len(texts), epochs=epochs,
               lr=lr, batch=batch, steps=total, seed=seed, first_loss=losses[0], last_loss=losses[-1],
               sha256=sha256(out / 'adapter_model.safetensors'), selection='final checkpoint')
    write_json(out / 'train_record.json', rec)
    return rec


def generate(net, tok, prompts, max_new=32, sample=False, temperature=0.8, batch=16, first_line=True):
    net.eval()
    net.config.use_cache = True
    tok.padding_side = 'left'
    out = []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch):
            x = tok(prompts[i:i + batch], padding=True, return_tensors='pt', return_token_type_ids=False).to('cuda')
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if sample else dict(do_sample=False)
            y = net.generate(**x, max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id, **kw)
            for t in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True):
                t = t.strip()
                out.append(t.split('\n')[0].strip() if first_line else t)
    tok.padding_side = 'right'
    return out
