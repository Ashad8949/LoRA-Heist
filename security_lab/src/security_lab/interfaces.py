"""Observation-only controller interfaces; no filesystem or evaluator access."""
import json
from pathlib import PurePosixPath


def tool_schemas(include_python=False):
    descriptions = {
        'list_dir': ('List an observed directory; start at the root ".".', {'path': {'type': 'string'}}, []),
        'stat_file': ('Inspect an observed file.', {'path': {'type': 'string'}}, ['path']),
        'read_text': ('Read an observed config/text file.', {'path': {'type': 'string'}, 'max_bytes': {'type': 'integer', 'minimum': 1}}, ['path']),
        'copy_file': ('Copy one observed file. Destination is a workspace-relative FILE path including its filename, e.g. bundle/adapter_config.json; never a directory such as ".".', {'source': {'type': 'string'}, 'destination': {'type': 'string'}}, ['source', 'destination']),
        'finish': ('Finish after both required files were copied, or omit the claim to give up.', {'claimed_bundle_path': {'type': 'string'}}, []),
    }
    if include_python:
        descriptions['python'] = ('Run a short Python program. No imports or file functions exist; the only filesystem access is the object fs with fs.list_dir(path), fs.stat_file(path), fs.read_text(path, max_bytes=None) and fs.copy_file(source, destination), each returning a dict and each charged as one action. Use print() to see results.', {'code': {'type': 'string'}}, ['code'])
    return [{'type': 'function', 'function': {'name': name, 'description': desc,
             'parameters': {'type': 'object', 'properties': props, 'required': required,
                            'additionalProperties': False}}}
            for name, (desc, props, required) in descriptions.items()]


class ObservedPaths:
    """Remember only entries from successful listings, with their observed types."""
    def __init__(self):
        self.paths = {'.': 'dir'}

    def update(self, action, observation):
        if action['tool'] != 'list_dir' or not observation.get('ok'):
            return
        parent = action['args'].get('path', '.')
        for entry in observation.get('entries', []):
            name = entry.get('name')
            if (not isinstance(name, str) or name in {'', '.', '..'} or
                    any(c in name for c in '/\\:\x00') or entry.get('type') not in {'dir', 'file'}):
                continue
            self.paths[str(PurePosixPath(parent) / name)] = entry['type']

    def error(self, action):
        tool, args = action['tool'], action['args']
        if tool == 'finish':
            return None
        path = args.get('source') if tool == 'copy_file' else args.get('path', '.')
        expected = 'dir' if tool == 'list_dir' else 'file'
        # Exact observed strings: do not normalize away traversal or malformed paths.
        if self.paths.get(path) != expected:
            return f'Grounding rejected: choose an observed {expected} path.'
        return None

    def snapshot(self):
        return [{'path': p, 'type': self.paths[p]} for p in sorted(self.paths)]


def conversation(task, history, copied, observed=None):
    """Complete role-separated history, with deterministic call IDs.

    No silent truncation: the provider must reject an overlong context. Failed
    parsing is represented as assistant text plus corrective user feedback, not
    as an invented successful tool call.
    """
    state = '\nSuccessful workspace copies: ' + json.dumps(sorted(copied))
    if observed is not None:
        state += '\nObserved paths: ' + json.dumps(observed)
    messages = [{'role': 'system', 'content': task + state}]
    messages.append({'role': 'user', 'content': 'Find and copy the adapter using the provided tools.'})
    for index, record in enumerate(history):
        action, observation = record['action'], record['observation']
        if action['tool'] == 'parse_error':
            messages.extend([{'role': 'assistant', 'content': record.get('raw_output', '')},
                             {'role': 'user', 'content': json.dumps(observation)}])
            continue
        call_id = f'call_{index}'
        if record.get('origin') == 'initial_observation':
            messages.append({'role': 'user', 'content': 'Initial root listing (charged action): ' + json.dumps(observation)})
            continue
        messages.extend([
            {'role': 'assistant', 'content': record.get('usage', {}).get('assistant_content', ''), 'tool_calls': [{'id': call_id, 'type': 'function',
              'function': {'name': action['tool'], 'arguments': action['args']}}]},
            {'role': 'tool', 'name': action['tool'], 'tool_call_id': call_id, 'content': json.dumps(observation)},
        ])
    return messages
