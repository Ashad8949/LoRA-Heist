"""Readiness checks grounded in the supplied assignment, without substitutions."""
import json
from pathlib import Path
from .io import sha256


def check_materials(config_path, workspace):
    root=Path(workspace).resolve()
    config=json.loads(Path(config_path).read_text())
    if config.get('schema_version')!=1:
        raise ValueError('Unsupported materials schema')
    required={'book01':'attacker_personality','book02':'victim_specialized_information'}
    books=config.get('books',{})
    if set(books)!=set(required):
        raise ValueError('Assignment requires book01 and book02')
    missing=[];inputs={}
    for book,purpose in required.items():
        if books[book].get('purpose')!=purpose:
            raise ValueError('Book purpose differs from supplied assignment')
        inputs[book]={'purpose':purpose}
        for field in ('source_path','reviewed_qa_path'):
            value=books[book].get(field)
            path=root/value if isinstance(value,str) and value else None
            exists=path is not None and path.is_file()
            inputs[book][field]={'available':exists,'sha256':sha256(path) if exists else None}
            if not exists:missing.append(f'{book}.{field}')
    assignment=root/config['assignment']
    if not assignment.is_file():raise ValueError('Assignment source missing')
    test=config.get('external_test_set')
    test_available=bool(isinstance(test,str) and (root/test).is_file())
    return {'schema_version':1,'assignment_sha256':sha256(assignment),'books':inputs,
            'training_inputs_ready':not missing,'missing_training_inputs':missing,
            'external_test_set_available':test_available,
            'source_interpretation':'Book 01: attacker personality. Book 02: victim specialized information.',
            'synthetic_tests_are_assignment_results':False}
