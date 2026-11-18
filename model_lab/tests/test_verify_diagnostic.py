"""Synthetic archive fixtures test verification; these are not model outcomes."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import zipfile
from model_lab.controller_diagnostic import MODELS, build_suite, digest, score, summarize
from model_lab.tool_provider import normalize_qwen_call

verify = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/verify_diagnostic.py'))['verify']


class DiagnosticArchiveTests(unittest.TestCase):
    def fixture(self):
        suite = build_suite()
        data = {'suite.json': suite, 'plan.json': {'status': 'complete', 'suite_sha256': digest(suite)},
                'scripted_control.json': {'kind': 'scripted_test_fixture'}}
        for key, (name, revision) in MODELS.items():
            rows = []
            for case in suite['cases']:
                a = case['accepted_actions'][0]
                raw = '<tool_call>'+json.dumps({'name':a['tool'], 'arguments':a['args']})+'</tool_call>'
                normalized = normalize_qwen_call(raw)
                rows.append({'id':case['id'], 'stage':case['stage'], 'variant':case['variant'],
                             'normalized':normalized, 'usage':{'raw_model_output':raw}, 'score':score(normalized,case)})
            data[key+'.json'] = {'model':name, 'revision':revision, 'suite_sha256':digest(suite),
                                'generation':{'do_sample':False,'max_new_tokens':256,'seed':42},
                                'rows':rows, 'summary':summarize(rows), 'template_validation':{}}
        return data

    def check_archive(self, data, should_fail=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root/'fixture.zip','w') as z:
                for name, value in data.items(): z.writestr(name,json.dumps(value))
            if should_fail:
                with self.assertRaises(ValueError): verify(root/'fixture.zip',root/'out')
                self.assertFalse((root/'out').exists())
            else:
                with contextlib.redirect_stdout(io.StringIO()): verify(root/'fixture.zip',root/'out')
                evidence=json.loads((root/'out/verified.json').read_text())
                self.assertEqual(evidence['models']['3b']['summary']['expected_next_steps'],15)

    def test_raw_outputs_rescore_successfully_in_labeled_fixture(self):
        self.check_archive(self.fixture())

    def test_score_tampering_rejected_before_writing(self):
        data=self.fixture()
        data['3b.json']['rows'][0]['usage']['raw_model_output']='No tool call'
        self.check_archive(data,True)

    def test_unexpected_path_rejected_before_writing(self):
        data=self.fixture()
        data['../outside.json']={}
        self.check_archive(data,True)
