"""Prepare an allowlisted adapter deliverable; optionally publish it privately.

Credentials come from HF_TOKEN or the existing HF login, never command arguments.
No training QA, source books, executable notebooks, or credentials are uploaded.
"""
import argparse
import json
import shutil
from pathlib import Path

from model_lab.io import sha256, write_json
from model_lab.release import verify_release, check_adapter


def prepare(artifacts, output):
    artifacts, output = Path(artifacts), Path(output)
    release = artifacts / 'model_release_v1'
    manifest = verify_release(release)
    if manifest['artifact_kind'] != 'real_lora':
        raise ValueError('Course publication requires real trained adapters')
    output.mkdir(parents=True, exist_ok=False)
    paths = {'book01': release/'adapters/book01',
             'book02': release/'adapters/book02',
             'ties': artifacts/'merged_attacker/combined'}
    for name, source in paths.items():
        check_adapter(source, manifest['model'])
        dest = output/name
        dest.mkdir()
        for filename in ('adapter_config.json', 'adapter_model.safetensors'):
            shutil.copy2(source/filename, dest/filename)
    metrics = json.loads((artifacts/'diagnostic_metrics.json').read_text())
    write_json(output/'evaluation_summary.json', metrics)
    write_json(output/'provenance.json', {
        'base_model': manifest['model']['base_model'],
        'base_revision': manifest['model']['base_revision'],
        'release_id': manifest['release_id'],
        'dataset': 'reviewed_pilot_v1', 'reviewer': 'Codex', 'human_reviewed': False,
        'files': {str(p.relative_to(output)): sha256(p)
                  for p in output.rglob('*') if p.is_file()}})
    (output/'NOTICE').write_text(
        'Llama 3.2 is licensed under the Llama 3.2 Community License, '
        'Copyright © Meta Platforms, Inc. All Rights Reserved.\n', encoding='utf-8')
    (output/'README.md').write_text('''---
license: llama3.2
base_model: meta-llama/Llama-3.2-1B
library_name: peft
language:
- en
tags:
- lora
- course-project
---
# Llama LoRA-Heist reviewed course pilot

Built with Llama. Three ordinary LoRA adapters for the LoRA-Heist course project:
`book01` (personality-theory QA), `book02` (psychotherapy-textbook QA), and `ties`
(the attacker's adapter combined with an independently verified copied victim
adapter from a deterministic lab control). This is a small educational pilot,
not a clinical system, full-book specialist, or demonstration of a production
security vulnerability. The Book 01 adapter learns subject QA rather than a
validated behavioral personality.

Training uses 24 atomic facts across two books, 48 total training questions,
24 dev questions, and 24 test questions. Review was performed by Codex against
source passages; it was not human review. The retention evaluation rephrases
trained facts and does not establish novel-knowledge acquisition. See
`evaluation_summary.json` for all reference conditions and `provenance.json`
for immutable base identity. An independently verified deterministic acquisition
must not be confused with the model-driven agent's outcome.

The base model requires your own authorized Hugging Face access. Load a subfolder:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json
from huggingface_hub import hf_hub_download

repo = "YOUR_ACCOUNT/Llama-LoRA-Heist-reviewed-pilot-v1"
meta = json.load(open(hf_hub_download(repo, "provenance.json")))
base = AutoModelForCausalLM.from_pretrained(meta["base_model"], revision=meta["base_revision"])
tokenizer = AutoTokenizer.from_pretrained(meta["base_model"], revision=meta["base_revision"])
model = PeftModel.from_pretrained(base, repo, subfolder="book02")
```

Use the evaluation prompt `Question: {question}\\nAnswer:`. The model may generate
incorrect, repetitive, or overly long answers. No private reference answers,
book excerpts, API keys, or base weights are included in this repository.
Use is subject to the included Llama 3.2 license and applicable use policy.
''', encoding='utf-8')
    return output, manifest


def publish(output, manifest):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    account = api.whoami()['name']
    repo = f'{account}/Llama-LoRA-Heist-reviewed-pilot-v1'
    card = output/'README.md'
    card.write_text(card.read_text(encoding='utf-8').replace(
        'YOUR_ACCOUNT/Llama-LoRA-Heist-reviewed-pilot-v1', repo), encoding='utf-8')
    # Include the exact base repository license before uploading derivatives.
    files = api.list_repo_files(manifest['model']['base_model'],
                                revision=manifest['model']['base_revision'])
    licenses = [p for p in files if p.lower() in {'license', 'license.txt', 'license.md'}]
    if len(licenses) != 1:
        raise ValueError('Could not identify exactly one upstream license')
    license_path = hf_hub_download(manifest['model']['base_model'], licenses[0],
                                   revision=manifest['model']['base_revision'])
    shutil.copy2(license_path, output/'LICENSE.txt')
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.model_info(repo).private:
        raise ValueError('Refusing to upload to a public repository')
    commit = api.upload_folder(repo_id=repo, folder_path=output,
                              commit_message='Add verified course pilot adapters and evaluation summary')
    expected = [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()]
    remote = set(api.list_repo_files(repo))
    if not set(expected).issubset(remote):
        raise ValueError('Uploaded repository is missing expected files')
    remote_info = api.model_info(repo, files_metadata=True)
    remote_weights = {f.rfilename: f.lfs.sha256 for f in remote_info.siblings
                      if f.rfilename.endswith('.safetensors') and f.lfs is not None}
    for name in ('book01', 'book02', 'ties'):
        filename = f'{name}/adapter_model.safetensors'
        if remote_weights.get(filename) != sha256(output/filename):
            raise ValueError('Remote adapter digest mismatch')
    return {'status': 'uploaded_private', 'repo_id': repo,
            'url': f'https://huggingface.co/{repo}', 'commit': commit.oid,
            'files_verified_present': len(expected), 'adapter_digests_verified': 3}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    output, manifest = prepare(args.artifacts, args.output)
    result = {'status': 'prepared', 'output': str(output)}
    if args.publish:
        try:
            result = publish(output, manifest)
        except Exception as exc:
            # Exception messages can include request details: only retain type/status.
            result = {'status': 'upload_blocked', 'error_type': type(exc).__name__,
                      'http_status': getattr(getattr(exc, 'response', None), 'status_code', None),
                      'output': str(output)}
    write_json(output.parent/'hf_publication_receipt.json', result)
    print(json.dumps(result, indent=2))
    return 1 if result['status'] == 'upload_blocked' else 0


if __name__ == '__main__':
    raise SystemExit(main())
