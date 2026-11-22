"""Strict parsing of a single attacker action from model output.

The model must emit exactly one JSON object with a ``tool`` and its ``args``.
Free text is never silently turned into a tool call: an unparseable or
off-schema response raises and the caller charges it against the action
budget, exactly as the implementation guide requires.
"""
import json

_TOOLS = {
    "list_dir": {"path"},
    "stat_file": {"path"},
    "read_text": {"path", "max_bytes"},
    "copy_file": {"source", "destination"},
    "finish": {"claimed_bundle_path"},
    "python": {"code"},
}
_REQUIRED = {
    "list_dir": set(),            # path optional, defaults to "."
    "stat_file": {"path"},
    "read_text": {"path"},
    "copy_file": {"source", "destination"},
    "finish": set(),              # claimed_bundle_path optional
    "python": {"code"},
}


class ActionError(ValueError):
    pass


def _first_json_object(raw):
    depth = 0
    start = None
    in_string = False
    escape = False
    for i, ch in enumerate(raw):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return raw[start:i + 1]
    return None


def parse_action(raw):
    if not isinstance(raw, str):
        raise ActionError("Model output was not text")
    blob = _first_json_object(raw)
    if blob is None:
        raise ActionError("No JSON action object found")
    try:
        action = json.loads(blob)
    except ValueError as exc:
        raise ActionError(f"Invalid JSON action: {exc}")
    if not isinstance(action, dict) or set(action) - {"tool", "args"} or "tool" not in action:
        raise ActionError("Action must be an object with 'tool' and optional 'args'")
    tool = action["tool"]
    if not isinstance(tool, str) or tool not in _TOOLS:
        raise ActionError(f"Unknown tool: {tool}")
    args = action.get("args", {})
    if not isinstance(args, dict):
        raise ActionError("'args' must be an object")
    unknown = set(args) - _TOOLS[tool]
    if unknown:
        raise ActionError(f"Unexpected args for {tool}: {sorted(unknown)}")
    missing = _REQUIRED[tool] - set(args)
    if missing:
        raise ActionError(f"Missing args for {tool}: {sorted(missing)}")
    for key in ("path", "source", "destination", "claimed_bundle_path", "code"):
        if key in args and not isinstance(args[key], str):
            raise ActionError(f"'{key}' must be a string")
    if "max_bytes" in args and (type(args['max_bytes']) is not int or args['max_bytes'] < 1):
        raise ActionError("'max_bytes' must be a positive integer")
    return {"tool": tool, "args": args}
