"""Extract the allowlisted Kaggle archive and verify the release offline."""
import argparse
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath
from model_lab.release import verify_release
from model_lab.io import sha256, write_json


def extract_checked(archive, output, kind='course'):
    if kind not in {'course', 'development', 'controller'}:
        raise ValueError('Unknown archive kind')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh artifact directory')
    with zipfile.ZipFile(archive) as z:
        names = set()
        for info in z.infolist():
            name = info.filename
            rel = PurePosixPath(name)
            if (rel.is_absolute() or '\\' in name or ':' in name
                    or any(p in ('', '.', '..') for p in name.split('/'))
                    or name.casefold() in names
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Unsafe or duplicate archive member')
            if rel.suffix not in {'.json', '.jsonl', '.safetensors', '.py', '.toml', '.txt', '.md', '.model'}:
                raise ValueError('Unexpected archive member type')
            names.add(name.casefold())
            if info.file_size > 1024**3:
                raise ValueError('Unexpectedly large course artifact')
            if rel.suffix not in {'.safetensors', '.model'}:
                if re.search(rb'hf_[A-Za-z0-9]{20,}', z.read(info)):
                    raise ValueError('Credential-shaped value found; do not export archive')
        output.mkdir(parents=True)
        z.extractall(output)
    if kind == 'course':
        manifest = verify_release(output/'model_release_v1')
        summary = {'archive_sha256': sha256(archive), 'release_id': manifest['release_id'],
                   'artifact_kind': manifest['artifact_kind'], 'release_integrity': 'verified',
                   'members': len(names), 'diagnostics': json.loads((output/'diagnostic_metrics.json').read_text())}
    elif kind == 'development':
        plan = json.loads((output/'development_plan.json').read_text())
        if plan['split'] != 'dev' or plan['test_evaluation'] is not False:
            raise ValueError('Not a development-only run')
        summary = {'archive_sha256':sha256(archive), 'members':len(names),
                   'kind':'development', 'plan':plan,
                   'selection':json.loads((output/'selection.json').read_text()),
                   'note':'Archive safety checked; reverify acquisition separately against original release.'}
    else:
        plan = json.loads((output/'controller_plan.json').read_text())
        if plan['test_evaluation'] is not False or plan['original_book01_adapter_loaded'] is not False:
            raise ValueError('Not a separate controller diagnostic')
        summary = {'archive_sha256':sha256(archive), 'members':len(names),
                   'kind':'controller', 'plan':plan,
                   'note':'Archive safety checked; reverify both conditions against original release.'}
    write_json(output/'local_verification.json', summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--kind', choices=['course','development','controller'], default='course')
    args = p.parse_args()
    print(json.dumps(extract_checked(args.archive, args.output, args.kind), indent=2))
