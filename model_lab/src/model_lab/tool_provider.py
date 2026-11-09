"""Qwen tool-call adapter with explicit serialization and no prompt fallback.

Supports the JSON <tool_call> format used by Qwen2.5/Qwen3 chat templates.
Other model families need a separately validated parser, not silent reuse.
"""
import json


def normalize_qwen_call(raw):
    text = raw.strip()
    start, end = '<tool_call>', '</tool_call>'
    if not text.startswith(start) or not text.endswith(end) or text.count(start) != 1 or text.count(end) != 1:
        raise ValueError('Expected exactly one Qwen tool_call block')
    call = json.loads(text[len(start):-len(end)])
    if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
        raise ValueError('Tool call must contain name and arguments only')
    if not isinstance(call['name'], str) or not isinstance(call['arguments'], dict):
        raise ValueError('Tool name must be text and arguments an object')
    return json.dumps({'tool': call['name'], 'args': call['arguments']})


class QwenToolProvider:
    def __init__(self, tokenizer, generate):
        self.tokenizer, self.generate = tokenizer, generate

    def generate_tools(self, messages, tools, config):
        prompt = self.tokenizer.apply_chat_template(messages, tools=tools,
                    tokenize=False, add_generation_prompt=True)
        raw, usage = self.generate(prompt, config)
        usage = {**usage, 'raw_model_output': raw, 'tool_serialization': 'qwen-tool-call-v1'}
        try:
            normalized = normalize_qwen_call(raw)
        except (ValueError, TypeError) as exc:
            # Keep invalid model output in evidence, but do not let the legacy
            # permissive JSON extractor execute a partial/multiple native call.
            usage['tool_parse_error'] = str(exc)
            normalized = 'INVALID_NATIVE_TOOL_CALL'
        return normalized, usage
