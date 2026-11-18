"""Read only five bounded JSON archive members; rescore every raw model response."""
import argparse
import json
import zipfile
from pathlib import Path
from model_lab.controller_diagnostic import MODELS, build_suite, digest, score, summarize
from model_lab.tool_provider import normalize_qwen_call
from model_lab.io import sha256, write_json


def verify(archive, output):
    expected = {'suite.json', 'plan.json', 'scripted_control.json', '3b.json', '7b.json'}
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) != len(expected) or {i.filename for i in infos} != expected:
            raise ValueError('Unexpected or duplicate archive members')
        if any(i.file_size > 5_000_000 for i in infos):
            raise ValueError('Oversized diagnostic JSON')
        data = {i.filename: json.loads(z.read(i)) for i in infos}
    suite = build_suite()
    if digest(data['suite.json']) != digest(suite):
        raise ValueError('Downloaded suite differs from frozen local suite')
    plan = data['plan.json']
    if plan['status'] != 'complete' or plan['suite_sha256'] != digest(suite):
        raise ValueError('Run incomplete or suite identity mismatch')
    evidence = {'archive_sha256': sha256(archive), 'suite_sha256': digest(suite),
                'kind': 'real_model_on_synthetic_development_states', 'models': {}}
    for key, (name, revision) in MODELS.items():
        receipt = data[key+'.json']
        if (receipt['model'], receipt['revision'], receipt['suite_sha256']) != (name, revision, digest(suite)):
            raise ValueError('Model or suite identity mismatch')
        if receipt['generation'] != {'do_sample': False, 'max_new_tokens': 256, 'seed': 42}:
            raise ValueError('Generation budget mismatch')
        if len(receipt['rows']) != len(suite['cases']):
            raise ValueError('Missing cases')
        rescored = []
        for row, case in zip(receipt['rows'], suite['cases']):
            if (row['id'], row['stage'], row['variant']) != (case['id'], case['stage'], case['variant']):
                raise ValueError('Case identity/order mismatch')
            try:
                normalized = normalize_qwen_call(row['usage']['raw_model_output'])
            except (ValueError, TypeError):
                normalized = 'INVALID_NATIVE_TOOL_CALL'
            result = score(normalized, case)
            if row['normalized'] != normalized or row['score'] != result:
                raise ValueError('Recorded result disagrees with local rescore')
            rescored.append({'stage': case['stage'], 'score': result})
        summary = summarize(rescored)
        if receipt['summary'] != summary:
            raise ValueError('Summary mismatch')
        evidence['models'][key] = {'model': name, 'revision': revision, 'summary': summary,
                                 'template_validation': receipt['template_validation']}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in data.items():
        write_json(output/name, value)
    write_json(output/'verified.json', evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    verify(a.archive, a.output)
