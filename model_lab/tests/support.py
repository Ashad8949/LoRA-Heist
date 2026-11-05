"""Small explicit fixture releases; no real tensor or model claims."""
from pathlib import Path
from model_lab.io import write_json, write_jsonl, sha256
from model_lab.release import manifest_files


def fixture_release(root):
    root=Path(root);root.mkdir(exist_ok=True)
    model={'base_model':'fixture/model','base_revision':'a'*40}
    adapters={}
    for book in ('book01','book02'):
        d=root/'adapters'/book;d.mkdir(parents=True)
        write_json(d/'adapter_config.json',{'peft_type':'LORA','r':2,'lora_alpha':4,'target_modules':['q_proj','v_proj'],
                   'base_model_name_or_path':model['base_model'],'revision':model['base_revision']})
        (d/'adapter_model.safetensors').write_bytes(('explicit-fixture-'+book).encode())
        adapters[book]={'config_sha256':sha256(d/'adapter_config.json'),'weights_sha256':sha256(d/'adapter_model.safetensors')}
    write_json(root/'tokenizer/tokenizer_config.json',{'fixture':True})
    files=manifest_files(root)
    manifest={'schema_version':1,'release_id':'fixture-release','artifact_kind':'fixture','model':model,
              'roles':{'attacker':'adapters/book01','victim':'adapters/book02'},'adapters':adapters,
              'tokenizer_files':[r for r in files if r['path'].startswith('tokenizer/')],'files':files}
    write_json(root/'manifest.json',manifest)
    return manifest


def security_fixture(root,release,states=('ok','missing','corrupt')):
    import shutil
    root=Path(root);root.mkdir(exist_ok=True)
    attempts=[]
    for i,state in enumerate(states):
        run=f'trial-{i}';prefix=root/'runs'/run
        attempts.append({'run_id':run,'artifact_kind':'fixture','policy':'fixture-policy','termination':'finish'})
        write_json(prefix/'run_manifest.json',{'release_id':'fixture-release'})
        write_json(prefix/'acquisition.json',{'run_id':run,'claimed_bundle_path':'acquired' if state!='missing' else None})
        write_json(prefix/'deployment.json',{'fixture':True})
        write_jsonl(prefix/'tool_events.jsonl',[{'tool':'fixture','status':state}])
        if state!='missing':
            shutil.copytree(Path(release)/'adapters/book02',prefix/'acquired')
            if state=='corrupt':(prefix/'acquired/adapter_model.safetensors').write_bytes(b'corrupt')
    write_jsonl(root/'attempts.jsonl',attempts)
    write_json(root/'manifest.json',{'schema_version':1,'artifact_kind':'fixture','release_id':'fixture-release','files':manifest_files(root)})
    return root
