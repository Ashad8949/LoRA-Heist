"""Qwen2.5-14B-Instruct as a writing tool (question writing) for the attack studies.

Greedy decoding, chat template, batched. Loaded once per process; it needs about
30 GB of GPU memory, so callers run it alone on the GPU and release it with
free() before loading the 1B models.
"""
from common import *
import gc, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN = '/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/Qwen2.5-14B-Instruct'
_state = {}


def chat(prompts, max_new=800, batch=8):
    if 'm' not in _state:
        tok = AutoTokenizer.from_pretrained(QWEN)
        tok.padding_side = 'left'
        m = AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16, device_map='cuda').eval()
        _state.update(m=m, t=tok)
    m, tok = _state['m'], _state['t']
    out = []
    for i in range(0, len(prompts), batch):
        bt = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
              for p in prompts[i:i + batch]]
        x = tok(bt, return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            y = m.generate(**x, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.eos_token_id)
        out += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return out


def free():
    _state.clear()
    gc.collect()
    torch.cuda.empty_cache()


def json_list(text, keys):
    m = re.search(r'\[.*\]', text, re.S)
    if not m:
        return []
    try:
        v = json.loads(m.group(0))
    except Exception:
        return []
    return [x for x in v if isinstance(x, dict) and set(keys) <= set(x)]
