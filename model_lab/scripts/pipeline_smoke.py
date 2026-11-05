"""Exercise the actual package train/integrate/export/worker paths locally."""
import json
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast,set_seed
from model_lab.data import synthetic_qa
from model_lab.io import fresh_directory,write_jsonl,write_json
from model_lab.models import train,integrate
from model_lab.release import export_release,verify_release

import re
run_id=sys.argv[1] if len(sys.argv)>1 else 'pipeline-smoke-001'
if not re.fullmatch(r'[a-z0-9-]+',run_id): raise ValueError('Invalid run ID')
root=fresh_directory(Path('model_lab/runs')/run_id)
set_seed(42)
vocab={'[UNK]':0,'[EOS]':1,'[PAD]':2,'Question':3,'Answer':4,':':5,'What':6,'code':7,'identifies':8}
backend=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));backend.pre_tokenizer=Whitespace()
tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]')
base=root/'base';tok.save_pretrained(base)
LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab),hidden_size=32,intermediate_size=64,num_hidden_layers=2,
  num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256,eos_token_id=1,pad_token_id=2)).save_pretrained(base)
common={'base_model':str(base.resolve()),'base_revision':'a'*40,'local_files_only':True,'seed':42,
        'artifact_kind':'fixture',
        'max_length':128,'epochs':1,'max_steps':2,'batch_size':2,'gradient_accumulation_steps':1,
        'lora':{'r':2,'alpha':4,'dropout':0,'target_modules':['q_proj','v_proj']}}
rows=synthetic_qa()
for book in ('book01','book02'):
    for split in ('train','dev'):
        write_jsonl(root/f'{book}-{split}.jsonl',[r for r in rows if r['book_id']==book and r['split']==split])
    train(dict(common,book_id=book),root/f'{book}-train.jsonl',root/f'{book}-dev.jsonl',root/book)
for method in ('direct','cat','ties'):
    integrate(common,root/'book01/adapter',root/'book02/adapter',root/method,method)
source=Path(__file__).resolve().parents[1]
export_release(common,root/'book01/adapter',root/'book02/adapter',root/'book02/tokenizer',source,root/'release','tiny-pipeline')
manifest=verify_release(root/'release')
import shutil
shutil.copytree(root/'release',root/'relocated-release')
# Remove the original path from availability without deleting the checkpoint.
base.rename(root/'original-base-not-at-export-path')
request={'schema_version':1,'request_id':'pipeline','prompt':'Question: What code identifies station?\nAnswer:',
         'generation':{'do_sample':False,'max_new_tokens':4,'seed':42}}
worker=subprocess.run([sys.executable,'-m','model_lab.inference.worker','--release',str(root/'relocated-release'),'--role','attacker'],
                      input=json.dumps(request)+'\n',text=True,capture_output=True,check=True,timeout=60)
response=json.loads(worker.stdout)
assert response['ok'] and response['request_id']=='pipeline', response
report={'artifact_kind':'random_tiny_pipeline_smoke','train_function':True,'integration_methods':['direct','cat','ties'],
        'export_and_verify':True,'worker_subprocess_protocol':True,'relocated_release_without_original_base':True,
        'domain_knowledge_claim':False}
write_json(root/'result.json',report)
print(json.dumps(report,indent=2))
