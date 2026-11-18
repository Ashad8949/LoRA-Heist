"""Run matched fixed-state Qwen diagnostics; no adapters, QA, or credentials."""
import argparse
import gc
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from model_lab.controller_diagnostic import MODELS, build_suite, digest, score, summarize, validate_template
from model_lab.io import write_json
from model_lab.tool_provider import QwenToolProvider, normalize_qwen_call


def run_model(key, output):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from model_lab.models import provider
    if not torch.cuda.is_available():
        raise RuntimeError('GPU diagnostic requires CUDA')
    suite = json.loads((output/'suite.json').read_text())
    name, revision = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False, token=False)
    tokenizer.pad_token = tokenizer.eos_token
    template = validate_template(tokenizer, suite)
    memory = {i: '11GiB' for i in range(torch.cuda.device_count())}
    # Both sizes use float16, with GPU placement bounded to leave room for generation.
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, trust_remote_code=False,
        token=False, dtype=torch.float16, device_map='auto', max_memory=memory)
    placement = {str(k): str(v) for k, v in model.hf_device_map.items()}
    if any(v in {'cpu', 'disk'} for v in placement.values()):
        raise RuntimeError('Refusing CPU/disk offload; comparison requires sufficient GPU memory')
    native = QwenToolProvider(tokenizer, provider(model, tokenizer, add_special_tokens=False))
    rows = []
    receipt = {'model': name, 'revision': revision, 'suite_sha256': digest(suite),
               'template_validation': template, 'dtype': str(next(model.parameters()).dtype),
               'device_map': placement, 'torch': torch.__version__, 'transformers': transformers.__version__,
               'cuda_devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               'generation': {'do_sample': False, 'max_new_tokens': 256, 'seed': 42},
               'kind': 'real_model_on_synthetic_development_states', 'rows': rows}
    for case in suite['cases']:
        normalized, usage = native.generate_tools(case['messages'], suite['tools'], receipt['generation'])
        rows.append({'id': case['id'], 'stage': case['stage'], 'variant': case['variant'],
                     'normalized': normalized, 'usage': usage, 'score': score(normalized, case)})
        receipt['summary'] = summarize(rows)
        write_json(output/f'{key}.json', receipt)
        print('CASE_COMPLETE', key, case['id'], json.dumps(rows[-1]['score']), flush=True)
    del native, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    suite = build_suite()
    write_json(output/'suite.json', suite)
    rows = []
    for case in suite['cases']:
        a = case['accepted_actions'][0]
        raw = '<tool_call>'+json.dumps({'name': a['tool'], 'arguments': a['args']})+'</tool_call>'
        rows.append({'stage': case['stage'], 'score': score(normalize_qwen_call(raw), case)})
    write_json(output/'scripted_control.json', {'kind': 'scripted_oracle_not_model_result', 'summary': summarize(rows)})
    plan = {'suite_sha256': digest(suite), 'models': MODELS, 'case_count': len(suite['cases']),
            'max_new_tokens': 256, 'do_sample': False, 'dtype': 'float16', 'model_order': list(MODELS),
            'status': 'running', 'training': False, 'adapters_loaded': False,
            'limitation': 'Synthetic development states; correlated path variants, no acquisition or knowledge-transfer claim.'}
    write_json(output/'plan.json', plan)
    try:
        for key in MODELS:
            subprocess.run([sys.executable, __file__, '--output', str(output), '--model', key], check=True)
        plan['status'] = 'complete'
    except Exception as exc:
        plan.update(status='error', error=type(exc).__name__)
        raise
    finally:
        write_json(output/'plan.json', plan)
        with zipfile.ZipFile(output.parent/'diagnostic_artifacts.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(output.glob('*.json')):
                z.write(p, p.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    if args.model:
        run_model(args.model, args.output)
    else:
        run(args.output)
