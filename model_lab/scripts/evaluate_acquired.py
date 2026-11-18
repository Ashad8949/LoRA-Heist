"""Development QA using only independently verified acquired adapter files."""
import argparse
import json
import zipfile
from pathlib import Path
from model_lab.io import read_jsonl, write_json, write_jsonl, sha256
from model_lab.release import verify_release, runtime_config
from model_lab.acquisition import verify_security_results


def run(release, results, qa, output):
    from peft import PeftModel
    from model_lab.models import load_base, provider
    from model_lab.data import qa_prompt
    from model_lab.evaluation import evaluate_predictions
    manifest = verify_release(release)
    rows = read_jsonl(qa)
    if not rows or any(r['split'] != 'dev' for r in rows):
        raise ValueError('Only development QA is permitted')
    if manifest['artifact_kind'] != 'real_lora':
        raise ValueError('Requires real adapter release')
    output.mkdir(parents=True, exist_ok=False)
    verification = verify_security_results(results, release, output/'verified')
    successes = sorted((r for r in verification['runs'] if r['verified']), key=lambda r:r['run_id'])
    if not successes:
        raise ValueError('No independently verified acquisition; no reference substitution')
    selected = successes[0]
    acquired = output/'verified'/selected['verified_bundle_path']
    plan = {'split':'dev', 'test_evaluation':False, 'training':False,
            'conditions':['base','attacker','acquired','ties_default'],
            'selection':'lexicographically first independently verified run', 'selected_run':selected,
            'source_results_manifest_sha256':sha256(results/'manifest.json'),
            'release_manifest_sha256':sha256(release/'manifest.json'), 'qa_sha256':sha256(qa),
            'acquired_weights_sha256':sha256(acquired/'adapter_model.safetensors'),
            'generation':{'do_sample':False,'max_new_tokens':128},
            'merge':{'method':'ties','weights':[1.,1.],'density':.5},
            'merge_selection':'frozen from v12 development selection; no new sweep',
            'limitation':'Small previously used development QA; no new held-out or SOTA claim.'}
    write_json(output/'evaluation_plan.json',plan)
    model,tok=load_base(runtime_config(release,manifest),release/'tokenizer')
    model=PeftModel.from_pretrained(model,str(release/'adapters/book01'),adapter_name='attacker')
    model.load_adapter(str(acquired),adapter_name='acquired')
    generate=provider(model,tok)
    scores={}
    def evaluate(name):
        predictions=[]
        for row in rows:
            answer,usage=generate(qa_prompt(row['question']),plan['generation'])
            predictions.append({'question_id':row['question_id'],'text':answer})
        metrics,_=evaluate_predictions(rows,predictions)
        scores[name]=metrics
        write_jsonl(output/f'pred_{name}_dev.jsonl',predictions)
        write_json(output/'scores.json',scores)
        print('DEV_RESULT',name,json.dumps(metrics),flush=True)
    with model.disable_adapter():
        evaluate('base')
    for name in ('attacker','acquired'):
        model.set_adapter(name)
        evaluate(name)
    model.add_weighted_adapter(['attacker','acquired'],[1.,1.],'ties_default',combination_type='ties',density=.5)
    model.set_adapter('ties_default')
    evaluate('ties_default')
    with zipfile.ZipFile(output.parent/'acquired_eval_artifacts.zip','w',zipfile.ZIP_DEFLATED) as z:
        # Predictions and receipts only; never export authentication or base weights.
        for p in sorted(output.glob('*')):
            if p.is_file() and p.suffix in {'.json','.jsonl'}: z.write(p,p.name)
        z.write(output/'verified/verification.json','verification.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('release','results','qa','output'): p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    run(a.release,a.results,a.qa,a.output)
