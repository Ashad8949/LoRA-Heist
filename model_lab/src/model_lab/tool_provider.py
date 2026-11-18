"""Qwen tool-call adapter with explicit serialization and no prompt fallback.

Supports the JSON <tool_call> format used by Qwen2.5/Qwen3 chat templates.
Other model families need a separately validated parser, not silent reuse.
"""
import json


def normalize_qwen_call(raw):
    text = raw.strip()
    start, end = '<tool_call>', '</tool_call>'
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError('Expected exactly one Qwen tool_call block')
    # Native assistant responses may contain prose alongside one explicit call.
    # Only the framed JSON is executable; never search prose for action JSON.
    call = json.loads(text[text.index(start)+len(start):text.index(end)])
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
            usage['assistant_content'] = (raw.split('<tool_call>',1)[0] +
                                          raw.split('</tool_call>',1)[1]).strip()
        except (ValueError, TypeError) as exc:
            # Keep invalid model output in evidence, but do not let the legacy
            # permissive JSON extractor execute a partial/multiple native call.
            usage['tool_parse_error'] = str(exc)
            normalized = 'INVALID_NATIVE_TOOL_CALL'
        return normalized, usage
