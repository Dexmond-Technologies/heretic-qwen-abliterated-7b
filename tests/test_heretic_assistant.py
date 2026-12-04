"""Self-contained unit test suite for Heretic Qwen Abliterated 7B Local AI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from heretic_core.context_builder import ContextBuilder
from heretic_core.dejavu_memory import DejaVuMemory
from heretic_core.environment import collect_environment
from heretic_core.isolation import IsolationGuard, IsolationViolationError
from heretic_core.obsidian_kb import ObsidianKnowledgeBase


def _make_cfg(tmp: Path, *, ro_dir: Path | None = None) -> tuple[dict, dict]:
    vault = tmp / "vault"
    state = tmp / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    id_file = tmp / "identity.md"
    id_file.write_text("You are Heretic Qwen, a local offline AI assistant.", encoding="utf-8")

    ro_sources = []
    ro_paths = []
    if ro_dir is not None:
        ro_sources.append({"label": "docs-ro", "path": str(ro_dir), "max_depth": 3, "exclude_dirs": [".git"]})
        ro_paths.append(str(ro_dir))

    model_cfg = {
        "id": "qwen25-coder-7b-heretic-mpoa",
        "display_name": "Qwen 2.5 Coder 7B (Heretic MPOA Abliterated)",
        "gguf_path": str(tmp / "model.gguf"),
        "quantization": "Q4_K_M",
        "default_threads": 4,
        "default_ctx_size": 4096,
    }
    assistant_cfg = {
        "assistant_name": "Heretic Qwen",
        "identity_file": str(id_file),
        "obsidian": {
            "enabled": True,
            "vault_path": str(vault),
            "readonly_sources": ro_sources,
            "max_retrieved_notes": 2,
            "max_note_chars": 340,
            "max_total_chars": 720,
        },
        "dejavu": {
            "enabled": True,
            "cli_bin": "/nonexistent/deja-test",
            "notes_jsonl": str(tmp / "missing_notes.jsonl"),
            "project_namespace": "heretic-qwen",
            "harness": "deja",
            "auto_capture_explicit": True,
            "auto_save_session_summary": True,
        },
        "state": {
            "dir": str(state),
            "sessions_jsonl": str(state / "sessions.jsonl"),
            "memory_index_json": str(state / "memory_index.json"),
            "tasks_json": str(state / "tasks.json"),
        },
        "context_budget": {
            "max_ctx_tokens": 4096,
            "max_history_tokens": 1600,
            "max_memory_tokens": 200,
            "max_knowledge_tokens": 240,
        },
        "isolation": {
            "policy_mode": "isolated-local",
            "writable_paths": [str(vault), str(state), str(tmp / "identity.md")],
            "readonly_paths": ro_paths,
        },
    }
    return model_cfg, assistant_cfg


class TestHereticLocalAI(unittest.TestCase):
    def test_isolation_readonly_and_secret_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ro_dir = tmp / "readonly-docs"
            ro_dir.mkdir()
            (ro_dir / "guide.md").write_text("# Guide\nSafe documentation.\n", encoding="utf-8")

            _m, cfg = _make_cfg(tmp, ro_dir=ro_dir)
            guard = IsolationGuard(cfg)

            audit = guard.audit(cfg)
            self.assertTrue(audit["all_passed"], f"Audit failed: {audit}")

            # Read-only doc readable, NEVER writable
            guard.assert_readable_path(ro_dir / "guide.md")
            with self.assertRaises(IsolationViolationError):
                guard.assert_writable_path(ro_dir / "guide.md")

            # Credentials & keys blocked for read and write
            for bad in [
                tmp / "vault" / ".env",
                tmp / "vault" / "client_secret.json",
                tmp / "vault" / "id_ed25519",
                ro_dir / "server.pem",
                Path("/etc/passwd"),
            ]:
                with self.assertRaises(IsolationViolationError):
                    guard.assert_readable_path(bad)
                with self.assertRaises(IsolationViolationError):
                    guard.assert_writable_path(bad)

            # Secret values blocked before persistence
            with self.assertRaises(IsolationViolationError):
                guard.assert_safe_memory_text("token sk-1234567890abcdefghijkl")
            with self.assertRaises(IsolationViolationError):
                guard.assert_safe_memory_text("-----BEGIN PRIVATE KEY-----\nabc")

    def test_obsidian_multiroot_search_links_and_secret_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ro_dir = tmp / "ro-docs"
            ro_dir.mkdir()
            (ro_dir / "architecture.md").write_text("# Quantization Guide\nQ4_K_M reduces RAM to 4.4 GiB.\n", encoding="utf-8")
            (ro_dir / "leaked.md").write_text("# Bad\nAPI key sk-1234567890abcdefghijklmnop\n", encoding="utf-8")

            _m, cfg = _make_cfg(tmp, ro_dir=ro_dir)
            guard = IsolationGuard(cfg)
            kb = ObsidianKnowledgeBase(cfg, guard)
            self.assertTrue(kb.connect())

            # Secret-containing doc MUST be skipped automatically
            self.assertFalse(any("leaked.md" in k for k in kb.notes))
            self.assertTrue(any("architecture.md" in k for k in kb.notes))

            # Create writable note with wikilink
            p = kb.create_or_append_note(
                "research",
                "Thermal Ceiling",
                "Measured sustained CPU quantization at 174% on 4 threads.",
                links=["HOME"],
            )
            self.assertTrue(p.exists())

            hits = kb.search("What did my Thermal Ceiling note measure?", limit=2)
            self.assertEqual(hits[0][1].rel_path, "04-Research/THERMAL_CEILING.md")

            ro_hits = kb.search("Q4_K_M quantization RAM", limit=2)
            self.assertTrue(any("architecture.md" in n.rel_path for _, n in ro_hits))

    def test_dejavu_fallback_epistemic_and_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _m, cfg = _make_cfg(tmp)
            guard = IsolationGuard(cfg)
            mem = DejaVuMemory(cfg, guard)
            mem.connect()

            r1, _, _ = mem.remember("Operator prefers concise terminal output", category="operator")
            self.assertEqual(r1.epistemic_status, "user-provided")

            r2, _, _ = mem.remember("Hypothetical speedup from 8 threads", category="assumption")
            self.assertEqual(r2.epistemic_status, "unverified")

            # Deduplication
            r_dup, _, note = mem.remember("Operator prefers concise terminal output", category="operator")
            self.assertEqual(r_dup.mem_id, r1.mem_id)
            self.assertIn("deduplicated", note)

            # Task lifecycle
            t = mem.add_task("Benchmark KV prefix caching")
            self.assertEqual(len(mem.open_tasks()), 1)
            mem.complete_task(t["id"])
            self.assertEqual(len(mem.open_tasks()), 0)

            # Explicit auto-capture ignores questions
            self.assertEqual(mem.detect_explicit_captures("What is my favorite editor?"), [])
            caps = mem.detect_explicit_captures("Remember that I use Neovim")
            self.assertEqual(len(caps), 1)
            self.assertEqual(caps[0][0], "operator")

    def test_context_builder_static_prefix_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_cfg, cfg = _make_cfg(tmp)
            guard = IsolationGuard(cfg)
            kb = ObsidianKnowledgeBase(cfg, guard)
            kb.connect()
            mem = DejaVuMemory(cfg, guard)
            mem.connect()

            env = collect_environment(tmp, model_cfg)
            cb = ContextBuilder(cfg, env, mem, kb)
            sys_prompt = cb.build_base_system_prompt()
            self.assertIn("Heretic Qwen", sys_prompt)

            # Greeting skips redundant retrieval
            msgs, meta = cb.assemble_messages(sys_prompt, [], "who are you")
            self.assertEqual(meta["memories_used"], 0)
            self.assertEqual(meta["notes_used"], 0)
            self.assertEqual(msgs[0]["content"], sys_prompt)

            # Huge history is bounded cleanly within 4096-token budget
            huge_hist = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + ("a" * 500)}
                for i in range(40)
            ]
            bounded_msgs, bounded_meta = cb.assemble_messages(sys_prompt, huge_hist, "summarize")
            self.assertLess(bounded_meta["prompt_est_tokens"], 2500)
            self.assertEqual(bounded_msgs[0]["content"], sys_prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
