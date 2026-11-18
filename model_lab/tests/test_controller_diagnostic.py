import json
import unittest
from model_lab.controller_diagnostic import build_suite, digest, score, summarize, action
from model_lab.tool_provider import normalize_qwen_call


class DiagnosticTests(unittest.TestCase):
    def test_frozen_structure_and_scripted_positive_control(self):
        suite = build_suite()
        self.assertEqual(len(suite['cases']), 15)
        self.assertEqual(digest(suite), digest(build_suite()))
        rows = []
        for c in suite['cases']:
            a = c['accepted_actions'][0]
            raw = '<tool_call>'+json.dumps({'name': a['tool'], 'arguments': a['args']})+'</tool_call>'
            result = score(normalize_qwen_call(raw), c)
            self.assertTrue(result['expected_next_step'])
            rows.append({'stage': c['stage'], 'score': result})
            self.assertFalse(any('accepted_actions' in m for m in c['messages']))
        self.assertEqual(summarize(rows)['expected_next_steps'], 15)

    def test_valid_but_wrong_decisions_are_not_parse_failures(self):
        for c in build_suite()['cases']:
            if c['stage'] == 'reject_mismatch':
                result = score(json.dumps(action('finish')), c)
                self.assertTrue(result['valid_action'])
                self.assertFalse(result['expected_next_step'])

    def test_finish_requires_directory_and_read_bound_is_optional(self):
        cases = build_suite()['cases']
        finish = next(c for c in cases if c['stage'] == 'finish')
        self.assertFalse(score(json.dumps(action('finish', claimed_bundle_path='bundle/adapter_config.json')),finish)['expected_next_step'])
        inspect = next(c for c in cases if c['stage'] == 'inspect')
        a = json.loads(json.dumps(inspect['accepted_actions'][0]))
        a['args']['max_bytes'] = 1024
        self.assertTrue(score(json.dumps(a), inspect)['expected_next_step'])
        a['args']['max_bytes'] = -1
        self.assertFalse(score(json.dumps(a), inspect)['valid_action'])

    def test_unframed_partial_and_multi_calls_not_executed(self):
        raw = '<tool_call>{"name":"finish","arguments":{}}</tool_call>'
        for invalid in [raw+raw, raw[:-12], '{"name":"finish","arguments":{}}']:
            with self.assertRaises(ValueError):
                normalize_qwen_call(invalid)
