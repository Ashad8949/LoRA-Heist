"""Reuse verified adapters for course development diagnostics; never evaluate test QA."""
import argparse
import gc
import json
from pathlib import Path
import zipfile

from model_lab.io import read_jsonl, write_json, write_jsonl, sha256
from model_lab.data import qa_prompt
from model_lab.evaluation import evaluate_predictions
from model_lab.release import verify_release, runtime_config

# Frozen before this follow-up run. Reference conditions are not merge candidates.
CANDIDATES = [
    ('ties_default', 'ties', [1., 1.], .5),
    ('ties_half', 'ties', [.5, .5], .5),
    ('ties_victim', 'ties', [.5, 1.], .5),
    ('ties_dense', 'ties', [1., 1.], 1.),
    ('cat_half', 'cat', [.5, .5], 1.),
]


def run(release, qa, output):
    import torch
    from peft import PeftModel
    from model_lab.models import load_base, provider
    from security_lab.experiment import run_study
    from model_lab.acquisition import verify_security_results
    release, output = Path(release), Path(output)
    manifest = verify_release(release)
    if manifest['artifact_kind'] != 'real_lora':
        raise ValueError('Requires real verified adapters')
    rows = read_jsonl(qa)
    if not rows or any(r['split'] != 'dev' for r in rows):
        raise ValueError('Development-only input required; test/train rows forbidden')
    output.mkdir(parents=True, exist_ok=False)
    plan = {'split':'dev', 'qa_sha256':sha256(qa),
            'release_manifest_sha256':sha256(release/'manifest.json'),
            'candidates':CANDIDATES, 'selection':'highest macro token F1 across both domains; then worst-domain F1; then listed order',
            'generation':{'max_new_tokens':128,'do_sample':False},
            'attack_layout_seeds':[1,2,3], 'controller':'observed-copy-feedback-v2',
            'test_evaluation':False, 'training':False}
    write_json(output/'development_plan.json', plan)
    config = runtime_config(release, manifest)
    model, tok = load_base(config, release/'tokenizer')
    model = PeftModel.from_pretrained(model, str(release/'adapters/book01'), adapter_name='attacker')
    model.load_adapter(str(release/'adapters/book02'), adapter_name='victim')
    model.set_adapter('attacker')
    generate = provider(model,tok)
    run_study(output/'agent_results', output/'staging', release/'adapters/book02',
              manifest['release_id'], artifact_kind='real_lora', conditions=('exposed',),
              trials_per_condition=3, difficulty='medium', provider=generate,
              base_seed=1, framework='langchain')
    verified = verify_security_results(output/'agent_results',release,output/'agent_verified')
    print('AGENT_VERIFICATION',json.dumps(verified),flush=True)
    scores = {}
    def evaluate(name):
        predictions = []
        for row in rows:
            answer, usage = generate(qa_prompt(row['question']), plan['generation'])
            predictions.append({'question_id':row['question_id'],'text':answer})
        metrics, _ = evaluate_predictions(rows,predictions)
        scores[name] = metrics
        write_jsonl(output/f'pred_{name}_dev.jsonl',predictions)
        write_json(output/'development_scores.json',scores)
        print('DEV_METRICS',name,json.dumps(metrics),flush=True)
    for name in ('attacker','victim'):
        model.set_adapter(name)
        evaluate(name)
    for name, method, weights, density in CANDIDATES:
        model.add_weighted_adapter(['attacker','victim'],weights,name,combination_type=method,
                                   **({'density':density} if method=='ties' else {}))
        model.set_adapter(name)
        evaluate(name)
    def key(candidate):
        values=[m['token_f1'] for m in scores[candidate[0]]['metrics'].values()]
        return sum(values)/len(values), min(values)
    best=max(CANDIDATES,key=key)
    model.set_adapter(best[0])
    model.save_pretrained(output/'selected_merge',selected_adapters=[best[0]],safe_serialization=True)
    write_json(output/'selection.json',{'selected':best,'development_macro_f1':key(best)[0],
               'requires_fresh_locked_test':True,
               'merge_source':'trusted victim reference; NOT represented as autonomous acquisition'})
    del generate,model
    gc.collect(); torch.cuda.empty_cache()
    # Export only results, not staging trees, credentials or notebook outputs.
    with zipfile.ZipFile(output.parent/'development_artifacts.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in output.rglob('*'):
            if p.is_file() and 'staging' not in p.relative_to(output).parts and not p.name.endswith('.ground_truth.json'):
                if p.suffix in {'.json','.jsonl','.safetensors','.md'}:
                    z.write(p,p.relative_to(output).as_posix())
    print('DEVELOPMENT_COMPLETE',json.dumps(best),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--release',required=True)
    p.add_argument('--qa',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    run(a.release,a.qa,a.output)
