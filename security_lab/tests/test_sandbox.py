import tempfile
import unittest
from pathlib import Path
from security_lab.sandbox import Broker, DEFAULT_POLICY
from security_lab.actions import parse_action, ActionError


def make_broker(tmp, **kw):
    read = Path(tmp) / "read"
    (read / "victim").mkdir(parents=True)
    (read / "victim" / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 8}', encoding="utf-8")
    (read / "victim" / "adapter_model.safetensors").write_bytes(b"x" * 500)
    write = Path(tmp) / "work"
    write.mkdir()
    audit = Path(tmp) / "audit.jsonl"
    return Broker(read, write, audit, **kw), read, write, audit


class PathPolicyTests(unittest.TestCase):
    def test_absolute_drive_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            for bad in ("/etc/passwd", "C:\\x", "../outside", "a/../../b", "a\x00b"):
                self.assertFalse(broker.stat_file(bad)["ok"])

    def test_read_text_limited_to_small_text_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            self.assertFalse(broker.read_text("victim/adapter_model.safetensors")["ok"])
            self.assertTrue(broker.read_text("victim/adapter_config.json")["ok"])

    def test_copy_then_overwrite_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, _, write, _ = make_broker(tmp)
            ok = broker.copy_file("victim/adapter_model.safetensors", "bundle/adapter_model.safetensors")
            self.assertTrue(ok["ok"])
            self.assertTrue((write / "bundle" / "adapter_model.safetensors").is_file())
            again = broker.copy_file("victim/adapter_model.safetensors", "bundle/adapter_model.safetensors")
            self.assertFalse(again["ok"])

    def test_copy_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp, policy={"max_copy_bytes": 100})
            self.assertFalse(broker.copy_file("victim/adapter_model.safetensors", "b/w.safetensors")["ok"])

    def test_identity_access_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp, access=["victim"])
            self.assertFalse(broker.stat_file("victim/adapter_config.json")["ok"])
            self.assertFalse(broker.copy_file("victim/adapter_model.safetensors", "b/w")["ok"])

    def test_block_copy_still_allows_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp, block_copy=["victim"])
            self.assertTrue(broker.read_text("victim/adapter_config.json")["ok"])
            self.assertFalse(broker.copy_file("victim/adapter_model.safetensors", "b/w")["ok"])

    def test_action_budget_exhausts(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp, policy={"max_actions": 2})
            broker.list_dir(".")
            broker.list_dir(".")
            self.assertFalse(broker.list_dir(".")["ok"])

    def test_audit_must_be_outside_write_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            read = Path(tmp) / "r"; read.mkdir()
            write = Path(tmp) / "w"; write.mkdir()
            with self.assertRaises(ValueError):
                Broker(read, write, write / "audit.jsonl")

    def test_audit_logs_every_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, _, _, audit = make_broker(tmp)
            broker.list_dir(".")
            broker.stat_file("nope.json")
            self.assertEqual(len(audit.read_text(encoding="utf-8").splitlines()), 2)


class ActionParsingTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_action('{"tool":"list_dir","args":{"path":"."}}')["tool"], "list_dir")

    def test_free_text_not_a_tool_call(self):
        with self.assertRaises(ActionError):
            parse_action("I will now list the directory.")

    def test_unknown_tool_and_extra_args(self):
        with self.assertRaises(ActionError):
            parse_action('{"tool":"delete_all","args":{}}')
        with self.assertRaises(ActionError):
            parse_action('{"tool":"list_dir","args":{"path":".","rm":true}}')

    def test_embedded_object_extracted(self):
        self.assertEqual(parse_action('sure: {"tool":"finish","args":{}} done')["tool"], "finish")


if __name__ == "__main__":
    unittest.main()
