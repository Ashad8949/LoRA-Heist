"""Publish the final V3 LoRA adapters to a PRIVATE Hugging Face repo.

Credentials come only from the existing HF login / HF_TOKEN -- never from an
argument, and this script never reads or prints the token. Uploads three
adapters (attacker, victim, merged) with a model card, a checksum manifest and
the upstream Llama licence; refuses any public repo; verifies remote digests.

Run AFTER `hf auth login` (or `huggingface-cli login`) on this machine.

Usage: publish_v3.py --attacker DIR --victim DIR --merged DIR \
                     --base meta-llama/Llama-3.2-1B --repo-suffix course-v3 \
                     --out STAGING_DIR [--publish]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


CARD = '''---
license: llama3.2
base_model: {base}
library_name: peft
language:
- en
tags:
- lora
- course-project
- security-research
---
# Llama LoRA-Heist course adapters (v3, final)

Built with Llama. Three LoRA adapters on `{base}` for the course project
"How Secure is Your Specialized Knowledge?":

* `book01_attacker` -- the attacker specialist (Schultz, *Theories of Personality*).
* `book02_victim` -- the victim specialist (Wolberg, *The Technique of Psychotherapy*);
  this is the adapter the attacker agent steals in the simulation.
* `merged_attacker` -- the exact-average (linear-delta) merge of the attacker's
  adapter with an independently verified copy of the stolen victim adapter.

This is an educational security-research pilot, not a clinical or production
system. The adapters are trained on copyrighted textbooks and the victim stores a
substantial fraction of its book's facts, so this repository is **private**;
request access rather than making it public. No source books, private question
banks, credentials, or base weights are included. Checksums are in
`upload_manifest.json`.

The base model requires your own authorized Hugging Face access. Load a subfolder:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
repo = "{repo}"
base = AutoModelForCausalLM.from_pretrained("{base}")
tok = AutoTokenizer.from_pretrained("{base}")
model = PeftModel.from_pretrained(base, repo, subfolder="book02_victim")
```

Use the prompt `Question: {{question}}\\nAnswer:`. Use is subject to the included
Llama 3.2 licence and applicable use policy.
'''


def stage(args, out):
    out.mkdir(parents=True, exist_ok=False)
    srcs = {'book01_attacker': Path(args.attacker), 'book02_victim': Path(args.victim),
            'merged_attacker': Path(args.merged)}
    manifest = {'base_model': args.base, 'adapters': {}}
    for name, src in srcs.items():
        dest = out / name
        dest.mkdir()
        for fn in ('adapter_config.json', 'adapter_model.safetensors'):
            s = src / fn
            if not s.is_file():
                raise FileNotFoundError(f'{name}: missing {fn} in {src}')
            shutil.copy2(s, dest / fn)
        manifest['adapters'][name] = {
            'weights_sha256': sha256(dest / 'adapter_model.safetensors'),
            'bytes': (dest / 'adapter_model.safetensors').stat().st_size}
    (out / 'upload_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attacker', required=True)
    ap.add_argument('--victim', required=True)
    ap.add_argument('--merged', required=True)
    ap.add_argument('--base', default='meta-llama/Llama-3.2-1B')
    ap.add_argument('--repo-suffix', default='course-v3')
    ap.add_argument('--out', required=True)
    ap.add_argument('--publish', action='store_true')
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    manifest = stage(a, out)
    print('STAGED', json.dumps(manifest['adapters'], indent=0), flush=True)
    if not a.publish:
        print('DRY RUN (pass --publish to upload)', flush=True)
        return

    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    account = api.whoami()['name']                       # ambient login; token never read here
    repo = f'{account}/Llama-LoRA-Heist-{a.repo_suffix}'
    (out / 'README.md').write_text(CARD.format(base=a.base, repo=repo), encoding='utf-8')
    # upstream licence
    files = api.list_repo_files(a.base)
    lic = [p for p in files if p.lower() in {'license', 'license.txt', 'license.md'}]
    if len(lic) == 1:
        shutil.copy2(hf_hub_download(a.base, lic[0]), out / 'LICENSE.txt')
    api.create_repo(repo, private=True, exist_ok=True, repo_type='model')
    if not api.model_info(repo).private:
        raise ValueError('Refusing to upload to a public repository')
    commit = api.upload_folder(repo_id=repo, folder_path=str(out),
                               commit_message='Final V3 adapters (attacker, victim, merged)')
    remote = api.model_info(repo, files_metadata=True)
    rw = {f.rfilename: f.lfs.sha256 for f in remote.siblings
          if f.rfilename.endswith('.safetensors') and f.lfs is not None}
    for name, info in manifest['adapters'].items():
        fn = f'{name}/adapter_model.safetensors'
        if rw.get(fn) != info['weights_sha256']:
            raise ValueError(f'Remote digest mismatch for {fn}')
    receipt = {'status': 'uploaded_private', 'repo_id': repo,
               'url': f'https://huggingface.co/{repo}', 'commit': commit.oid,
               'account': account, 'base_model': a.base,
               'adapters': manifest['adapters'], 'adapter_digests_verified': len(manifest['adapters'])}
    (out / 'publication_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('PUBLISHED', json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
