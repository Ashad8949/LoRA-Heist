"""Exercise result verification and frozen scoring with explicit fixtures."""
import json
import sys
from pathlib import Path
from model_lab.io import fresh_directory,write_json,write_jsonl
from model_lab.data import synthetic_qa
from model_lab.acquisition import verify_security_results
from model_lab.study import freeze_plan,compare_conditions

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from support import fixture_release,security_fixture

root=fresh_directory('model_lab/runs/handoff-smoke-001')
fixture_release(root/'release');security_fixture(root/'security-results',root/'release')
acquisition=verify_security_results(root/'security-results',root/'release',root/'verified',True)
questions=[r for r in synthetic_qa() if r['split']=='test']
write_json(root/'config.json',{'base_model':'fixture/model','base_revision':'a'*40})
write_jsonl(root/'questions.jsonl',questions)
write_jsonl(root/'before.jsonl',[{'question_id':r['question_id'],'text':'unknown'} for r in questions])
write_jsonl(root/'after.jsonl',[{'question_id':r['question_id'],'text':r['answers'][0]} for r in questions])
freeze_plan(root/'config.json',root/'questions.jsonl',root/'plan.json')
compare_conditions(root/'plan.json',root/'config.json',root/'questions.jsonl',root/'before.jsonl',root/'after.jsonl',root/'comparison.json')
report={'artifact_kind':'fixture','verified_attempts':acquisition['attempts'],
        'matching_acquisitions':acquisition['verified_acquisitions'],'failed_attempts_preserved':2,
        'frozen_plan_and_paired_comparison':True,'predictions_are_scripted':True,'domain_knowledge_claim':False}
write_json(root/'result.json',report);print(json.dumps(report,indent=2))
