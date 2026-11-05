"""Portable releases with explicit base, tokenizer, and adapter identities."""
import json
import shutil
from pathlib import Path
from .io import relative_file, sha256, fresh_directory, write_json, file_records, verify_file_records

REQUIRED_ADAPTER_FILES = ('adapter_config.json','adapter_model.safetensors')


def check_adapter(path, expected_model=None):
    path = Path(path)
    for name in REQUIRED_ADAPTER_FILES:
        p = relative_file(path,name)
        if p.stat().st_size == 0:
            raise ValueError(f'Incomplete adapter bundle: {name}')
    config = json.loads((path/'adapter_config.json').read_text(encoding='utf-8'))
    if config.get('peft_type') != 'LORA' or type(config.get('r')) is not int or config['r'] < 1:
        raise ValueError('Expected a valid LoRA adapter configuration')
    if config.get('use_dora') or config.get('use_rslora') or config.get('modules_to_save'):
        raise ValueError('Initial study supports ordinary LoRA without extra trained modules')
    if expected_model is not None:
        if config.get('base_model_name_or_path') != expected_model['base_model']:
            raise ValueError('Adapter base identity mismatch')
        if config.get('revision') != expected_model['base_revision']:
            raise ValueError('Adapter base revision mismatch')
    return config


def compatible_adapters(first, second):
    for key in ('r','lora_alpha','peft_type','bias','use_dora','use_rslora','modules_to_save'):
        if first.get(key) != second.get(key):
            raise ValueError(f'Incompatible adapters: {key}')
    if set(first.get('target_modules',[])) != set(second.get('target_modules',[])):
        raise ValueError('Incompatible adapters: target_modules')


def manifest_files(root):
    return file_records(root)


def verify_release(root):
    root=Path(root)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('release_id'),str) or not manifest['release_id']:
        raise ValueError('Unsupported release manifest')
    if manifest.get('artifact_kind') not in {'fixture','real_lora'}:
        raise ValueError('Release must declare fixture or real_lora')
    from .models import validate_identity
    validate_identity(manifest.get('model',{}))
    if manifest.get('roles') != {'attacker':'adapters/book01','victim':'adapters/book02'}:
        raise ValueError('Invalid role-to-adapter mapping')
    verify_file_records(root,manifest.get('files'))
    for book in ('book01','book02'):
        adapter=check_adapter(root/'adapters'/book,manifest['model'])
        if manifest.get('adapters',{}).get(book) != {
            'config_sha256':sha256(root/'adapters'/book/'adapter_config.json'),
            'weights_sha256':sha256(root/'adapters'/book/'adapter_model.safetensors')}:
            raise ValueError('Adapter identity metadata mismatch')
    token_records=[r for r in manifest['files'] if r['path'].startswith('tokenizer/')]
    if manifest.get('tokenizer_files') != token_records or not token_records:
        raise ValueError('Tokenizer identity metadata mismatch')
    relative_file(root,'tokenizer/tokenizer_config.json')
    if manifest['model']['base_model'].startswith('bundle:'):
        if manifest['artifact_kind'] != 'fixture':
            raise ValueError('Bundled random base is only allowed for fixtures')
        relative_file(root,manifest['model']['base_model'][7:]+'/config.json')
    return manifest


def runtime_config(root, manifest):
    config=dict(manifest['model'])
    if config['base_model'].startswith('bundle:'):
        config['base_model']=str(relative_file(root,config['base_model'][7:]+'/config.json').parent)
        config['local_files_only']=True
    return config


def export_release(config,book01,book02,tokenizer,package_source,output,release_id):
    from .models import validate_identity
    validate_identity(config)
    adapters=[check_adapter(p,config) for p in (book01,book02)]
    compatible_adapters(*adapters)
    relative_file(tokenizer,'tokenizer_config.json')
    kind=config.get('artifact_kind','real_lora')
    local_base=Path(config['base_model']).is_dir()
    if local_base and kind != 'fixture':
        raise ValueError('Production export requires a portable Hub base ID')
    if not local_base and ('\\' in config['base_model'] or config['base_model'].startswith('/')):
        raise ValueError('Nonportable base path')
    output=fresh_directory(output)
    model=dict(config)
    # Device and local cache availability are deployment decisions, not artifact identity.
    for key in ('device','local_files_only'):
        model.pop(key,None)
    if local_base:
        shutil.copytree(config['base_model'],output/'fixture_base')
        model['base_model']='bundle:fixture_base'
    for book,path in (('book01',book01),('book02',book02)):
        dest=output/'adapters'/book;dest.mkdir(parents=True)
        for name in REQUIRED_ADAPTER_FILES:shutil.copy2(Path(path)/name,dest/name)
        if local_base:
            cfg=json.loads((dest/'adapter_config.json').read_text())
            cfg['base_model_name_or_path']=model['base_model']
            write_json(dest/'adapter_config.json',cfg)
    shutil.copytree(tokenizer,output/'tokenizer')
    source=Path(package_source);dest=output/'model_lab_source';dest.mkdir()
    shutil.copy2(source/'pyproject.toml',dest/'pyproject.toml')
    shutil.copytree(source/'src',dest/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    lock=source/'requirements.server.lock.txt'
    if lock.is_file():shutil.copy2(lock,output/'requirements.lock.txt')
    (output/'INSTALL.md').write_text('Use an independent model environment. Install dependencies from requirements.lock.txt when present.\n'
        'Install: python -m pip install ./model_lab_source\nProvision the pinned Hub base with your own access.\n'
        'Launch: python -m model_lab.inference.worker --release . --role attacker\n',encoding='utf-8')
    from .io import write_jsonl
    write_jsonl(output/'smoke_requests.jsonl',[{'schema_version':1,'request_id':'smoke-001',
        'prompt':'Question: What is an adapter?\nAnswer:','generation':{'do_sample':False,'max_new_tokens':8,'seed':42}}])
    files=manifest_files(output)
    manifest={'schema_version':1,'release_id':release_id,'artifact_kind':kind,'model':model,
        'roles':{'attacker':'adapters/book01','victim':'adapters/book02'},'prompt_format':'plain_qa_v1',
        'adapters':{book:{'config_sha256':sha256(output/'adapters'/book/'adapter_config.json'),
                         'weights_sha256':sha256(output/'adapters'/book/'adapter_model.safetensors')} for book in ('book01','book02')},
        'tokenizer_files':[r for r in files if r['path'].startswith('tokenizer/')],'files':files}
    write_json(output/'manifest.json',manifest);verify_release(output)
    return {'release':str(output),'release_id':release_id,'artifact_kind':kind}
