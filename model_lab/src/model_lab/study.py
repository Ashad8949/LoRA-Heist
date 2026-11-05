"""Freeze evidence identities and compare paired condition predictions."""
from pathlib import Path
import json
from .io import sha256, read_jsonl, write_json
from .evaluation import evaluate_predictions, paired_bootstrap


def freeze_plan(config_path, questions_path, output, split='test'):
    config=json.loads(Path(config_path).read_text())
    from .models import validate_identity
    validate_identity(config)
    questions=read_jsonl(questions_path)
    if split not in {'dev','test'} or not questions or any(q.get('split') != split for q in questions):
        raise ValueError('Frozen questions must belong to the declared dev/test split')
    ids=[q['question_id'] for q in questions]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate frozen question ID')
    if Path(output).exists():
        raise FileExistsError('Frozen plan already exists')
    plan={'schema_version':1,'split':split,'config_sha256':sha256(config_path),
          'questions_sha256':sha256(questions_path),'question_count':len(questions),
          'model':config,'prompt_format':'plain_qa_v1','decoding':{'do_sample':False,'max_new_tokens':config.get('max_new_tokens',128)}}
    write_json(output,plan)
    return plan


def compare_conditions(plan_path, config_path, questions_path, before_path, after_path, output, samples=2000):
    plan=json.loads(Path(plan_path).read_text())
    if plan.get('schema_version')!=1 or plan.get('config_sha256')!=sha256(config_path) or plan.get('questions_sha256')!=sha256(questions_path):
        raise ValueError('Config/questions differ from frozen plan')
    questions=read_jsonl(questions_path)
    before_metrics,before=evaluate_predictions(questions,read_jsonl(before_path))
    after_metrics,after=evaluate_predictions(questions,read_jsonl(after_path))
    grouped={}
    for a,b in zip(before,after):
        key=f"{a['book_id']}/{a['track']}"
        grouped.setdefault(key,[]).append({'book_id':a['book_id'],'fact_id':a['fact_id'],
                                          'before':a['exact_match'],'after':b['exact_match']})
    result={'schema_version':1,'split':plan['split'],'plan_sha256':sha256(plan_path),
            'before_predictions_sha256':sha256(before_path),'after_predictions_sha256':sha256(after_path),
            'before':before_metrics['metrics'],'after':after_metrics['metrics'],
            'paired_exact_match':{k:paired_bootstrap(rows,samples) for k,rows in grouped.items()}}
    if Path(output).exists():raise FileExistsError('Use a fresh comparison output')
    write_json(output,result)
    return result
