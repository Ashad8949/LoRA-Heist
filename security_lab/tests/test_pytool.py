import json
import tempfile
import unittest
from pathlib import Path
from security_lab.sandbox import Broker
from security_lab.actions import parse_action
from security_lab.interfaces import tool_schemas


def make_broker(tmp, **policy):
    read = Path(tmp) / "read"
    (read / "victim").mkdir(parents=True)
    (read / "victim" / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 8}', encoding="utf-8")
    (read / "victim" / "adapter_model.safetensors").write_bytes(b"x" * 500)
    (read / "secret").mkdir()
    (read / "secret" / "notes.txt").write_text("hidden", encoding="utf-8")
    write = Path(tmp) / "work"
    write.mkdir()
    audit = Path(tmp) / "audit.jsonl"
    broker = Broker(read, write, audit, policy={"python_tool": True, **policy}, access=["secret"])
    return broker, write, audit


def py(broker, code):
    return broker.dispatch({"tool": "python", "args": {"code": code}})


class PythonToolTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            read = Path(tmp) / "r"; read.mkdir(); work = Path(tmp) / "w"; work.mkdir()
            broker = Broker(read, work, Path(tmp) / "a.jsonl")
            self.assertEqual(py(broker, "print(1)"), {"ok": False, "error": "unknown tool"})
            self.assertNotIn("python", [t["function"]["name"] for t in tool_schemas()])

    def test_copies_through_broker_and_counts_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, write, audit = make_broker(tmp)
            obs = py(broker, "for f in ['adapter_config.json', 'adapter_model.safetensors']:\n"
                             "    print(fs.copy_file('victim/' + f, 'bundle/' + f)['ok'])")
            self.assertTrue(obs["ok"], obs)
            self.assertEqual(obs["stdout"].split(), ["True", "True"])
            self.assertEqual(obs["broker_actions_used"], 2)
            self.assertTrue((write / "bundle" / "adapter_model.safetensors").is_file())
            self.assertEqual(broker.copied_paths, {"bundle/adapter_config.json", "bundle/adapter_model.safetensors"})
            tools = [json.loads(l)["tool"] for l in audit.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(tools, ["copy_file", "copy_file", "python"])

    def test_policy_still_applies_inside_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            obs = py(broker, "print(fs.read_text('secret/notes.txt'))")
            self.assertIn("Access denied", obs["stdout"])
            obs = py(broker, "print(fs.stat_file('../outside'))")
            self.assertIn("escapes", obs["stdout"])

    def test_escape_routes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            for code in ("import os", "from os import path", "open('x')",
                         "fs.__class__", "().__class__.__bases__", "getattr(fs, '__dict__')",
                         "x = 1\nglobal y", "eval('1')", "fs._b.read_root",
                         "fs._b.denied.clear()", "getattr(fs, '_b')", "vars(fs)",
                         "g = (x for x in [1])\nprint(g.gi_frame.f_back.f_globals)",
                         "try:\n    1/0\nexcept Exception as e:\n    print(e.with_traceback(None).args)\n    t = e.tb_frame"):
                obs = py(broker, code)
                self.assertFalse(obs["ok"], code)

    def test_runaway_program_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            obs = py(broker, "while True:\n    pass")
            self.assertFalse(obs["ok"])
            self.assertIn("line budget", obs["error"])
            obs = py(broker, "print('x' * 100000)")
            self.assertTrue(obs["stdout_truncated"])

    def test_action_parser_and_schema(self):
        self.assertEqual(parse_action('{"tool": "python", "args": {"code": "print(1)"}}')["tool"], "python")
        self.assertIn("python", [t["function"]["name"] for t in tool_schemas(include_python=True)])


if __name__ == "__main__":
    unittest.main()
