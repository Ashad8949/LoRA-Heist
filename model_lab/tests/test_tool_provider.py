import json
import unittest
from model_lab.tool_provider import QwenToolProvider, normalize_qwen_call
from model_lab.merge_options import merge_options


class ToolProviderTests(unittest.TestCase):
    def test_single_native_call(self):
        call = normalize_qwen_call('<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>')
        self.assertEqual(json.loads(call), {'tool': 'list_dir', 'args': {'path': '.'}})

    def test_commentary_with_one_explicit_call_is_valid(self):
        raw='Found subdirectories.\n<tool_call>{"name":"list_dir","arguments":{"path":"models"}}</tool_call>\nContinuing.'
        self.assertEqual(json.loads(normalize_qwen_call(raw)),{'tool':'list_dir','args':{'path':'models'}})

    def test_multiple_or_unframed_calls_fail_closed(self):
        call = '<tool_call>{"name":"finish","arguments":{}}</tool_call>'
        for raw in [call+call, '</tool_call><tool_call>{}', '{"tool":"finish"}',
                    '<tool_call>{"name":[],"arguments":{}}</tool_call>']:
            with self.assertRaises(ValueError):
                normalize_qwen_call(raw)

    def test_roles_and_schemas_reach_template(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages, self.options = messages, kwargs
                return 'serialized'
        tok = Tokenizer()
        provider = QwenToolProvider(tok, lambda p,c: ('not a call', {'input_tokens': 12}))
        messages, schemas = [{'role': 'tool', 'content': 'observed'}], [{'type': 'function'}]
        raw, usage = provider.generate_tools(messages, schemas, {})
        self.assertEqual(tok.messages, messages)
        self.assertEqual(tok.options['tools'], schemas)
        self.assertEqual(raw, 'INVALID_NATIVE_TOOL_CALL')
        self.assertEqual(usage['raw_model_output'], 'not a call')
        self.assertEqual(usage['input_tokens'], 12)


class MergeOptionsTests(unittest.TestCase):
    def test_svd_controls_rank_and_reduced_decomposition(self):
        self.assertEqual(merge_options('ties_svd', [.5, 1], .7, 8),
            {'combination_type':'ties_svd','density':.7,'svd_rank':8,'svd_full_matrices':False})
        self.assertNotIn('density',merge_options('svd',[1,1],.5))

    def test_reject_invalid_experiment_settings(self):
        for method, weights, density, rank in [('ties',[1,1],.5,8),
                ('svd',[1,float('nan')],.5,4),('cat',[1],.5,None),
                ('svd',[1,1],.5,True),('ties',[1,1],0,None)]:
            with self.assertRaises(ValueError):
                merge_options(method,weights,density,rank)
