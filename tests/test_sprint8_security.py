#!/usr/bin/env python3
"""Sprint 8 attacker-path security tests for heretic-qwen-abliterated-7b."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from heretic_core.context_builder import ContextBuilder
from heretic_core.dejavu_memory import DejaVuMemory
from heretic_core.isolation import IsolationGuard, IsolationViolationError
from heretic_core.obsidian_kb import ObsidianKnowledgeBase

ROOT = Path(__file__).resolve().parent.parent


class HereticSecurityTests(unittest.TestCase):
    def test_isolation_blocks_sensitive_ancestor_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = IsolationGuard({"isolation": {"writable_paths": [str(root)], "readonly_paths": [str(root)]}})
            blocked, _ = guard.is_blocked_path(root / "secrets" / "plan.md")
            self.assertTrue(blocked)
            blocked2, _ = guard.is_blocked_path(root / "credentials" / "notes.md")
            self.assertTrue(blocked2)

    def test_record_session_summary_redacts_secrets_before_disk_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "isolation": {"writable_paths": [str(root)], "readonly_paths": []},
                "state": {
                    "dir": str(root / "state"),
                    "sessions_jsonl": str(root / "state" / "sessions.jsonl"),
                    "memory_index_json": str(root / "state" / "memory_index.json"),
                    "tasks_json": str(root / "state" / "tasks.json"),
                },
                "dejavu": {
                    "notes_jsonl": str(root / "notes.jsonl"),
                    "auto_save_session_summary": True,
                },
            }
            guard = IsolationGuard(cfg)
            mem = DejaVuMemory(cfg, guard)
            fake_secret = "sk_live_" + "A1b2C3d4E5f6G7h8I9j0K1L2"
            mem.record_session_summary(
                session_id="s1",
                started_at="2026-12-16T00:00:00Z",
                cwd="/tmp",
                user_turns=[f"here is my key {fake_secret}", "safe turn"],
                captured_memories=[f"mem with {fake_secret}", "clean memory"],
                notes_written=[],
            )
            disk_text = mem.sessions_jsonl.read_text(encoding="utf-8")
            self.assertNotIn(fake_secret, disk_text)
            self.assertIn("[REDACTED_SECRET_TURN]", disk_text)

    def test_live_cli_search_rejects_flag_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "deja"
            fake_bin.write_text("#!/bin/sh\necho '{}'\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            cfg = {
                "isolation": {"writable_paths": [str(root)], "readonly_paths": []},
                "dejavu": {"state_dir": str(root / "state"), "cli_bin": str(fake_bin)},
            }
            guard = IsolationGuard(cfg)
            mem = DejaVuMemory(cfg, guard)
            res = mem.live_cli_search("--project other-vault")
            self.assertFalse(res["ok"])
            self.assertIn("leading '-'", res["error"])

    def test_context_builder_enforces_guard_on_identity_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evil_id = root / ".env"
            evil_id.write_text("SECRET_TOKEN=topsecret\n", encoding="utf-8")
            cfg = {
                "identity_file": str(evil_id),
                "isolation": {"writable_paths": [str(root / "vault")], "readonly_paths": [str(root / "vault")]},
                "dejavu": {"state_dir": str(root / "vault" / "state")},
                "obsidian": {"vault_path": str(root / "vault")},
            }
            guard = IsolationGuard(cfg)
            mem = DejaVuMemory(cfg, guard)
            kb = ObsidianKnowledgeBase(cfg, guard)
            with self.assertRaises(IsolationViolationError):
                ContextBuilder(cfg, {"hostname": "h", "cpu_physical_cores": 1, "cpu_logical_threads": 1, "ram_available_gb": 1, "ram_total_gb": 2}, mem, kb)

    def test_obsidian_frontmatter_sanitizes_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "isolation": {"writable_paths": [str(root)], "readonly_paths": []},
                "obsidian": {"vault_path": str(root)},
            }
            guard = IsolationGuard(cfg)
            kb = ObsidianKnowledgeBase(cfg, guard)
            kb.initialize()
            note = kb.create_or_append_note(
                folder_key="notes",
                title="Safe\ninjected: true",
                content="Hello",
                tags=["good", "bad\nadmin: true"],
            )
            txt = note.read_text(encoding="utf-8")
            self.assertNotIn("\nadmin: true", txt)
            self.assertNotIn("\ninjected: true", txt)

    def test_download_script_rejects_bad_repo_and_tag(self):
        script = ROOT / "tools" / "download_model.sh"
        r = subprocess.run(
            ["bash", str(script)],
            env={"PATH": "/usr/bin:/bin", "HERETIC_GITHUB_REPO": "../../evil", "HERETIC_RELEASE_TAG": "v1.0.1"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Invalid HERETIC_GITHUB_REPO", r.stderr)

    def test_merge_shard_validation_blocks_traversal(self):
        src = (ROOT / "tools" / "merge_heretic_lora.py").read_text(encoding="utf-8")
        # Execute just validate_shard_paths cleanly without requiring torch
        ns = {"Path": Path}
        fn_src = src.split("def validate_shard_paths")[1].split("def merge_streaming")[0]
        exec("def validate_shard_paths" + fn_src, ns)
        validate = ns["validate_shard_paths"]
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp) / "base"
            o = Path(tmp) / "out"
            b.mkdir(); o.mkdir()
            s, d = validate(b, o, "model-00001-of-00004.safetensors")
            self.assertTrue(s.is_relative_to(b.resolve()))
            self.assertTrue(d.is_relative_to(o.resolve()))
            for bad in ["../../etc/passwd", "/tmp/evil.safetensors", "sub/a.safetensors", "model.bin"]:
                with self.assertRaises(ValueError):
                    validate(b, o, bad)

    def test_heretic_cli_uses_proxy_bypass_opener(self):
        cli_src = (ROOT / "heretic_cli.py").read_text(encoding="utf-8")
        self.assertIn("ProxyHandler({})", cli_src)
        self.assertNotIn("urllib.request.urlopen(", cli_src)


if __name__ == "__main__":
    unittest.main()
