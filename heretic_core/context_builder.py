"""7B-optimized, KV-prefix-cache-friendly context assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .dejavu_memory import DejaVuMemory
from .obsidian_kb import ObsidianKnowledgeBase


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _trim_chars(text: str, max_tokens: int) -> str:
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 4].rstrip() + " ..."


class ContextBuilder:
    """Assembles lean, static-prefix prompts tailored to local 7B CPU inference."""

    def __init__(
        self,
        cfg: dict[str, Any],
        env_info: dict[str, Any],
        memory: DejaVuMemory,
        kb: ObsidianKnowledgeBase,
        *,
        use_memory: bool = True,
        use_knowledge: bool = True,
    ):
        self.cfg = cfg
        self.env_info = env_info
        self.memory = memory
        self.kb = kb
        self.use_memory = use_memory
        self.use_knowledge = use_knowledge
        self.budget = cfg.get("context_budget", {})
        self.identity_text = self._load_identity()

    def _load_identity(self) -> str:
        default_id = Path.home() / ".local" / "share" / "heretic-assistant" / "config" / "identity.md"
        path = Path(self.cfg.get("identity_file", str(default_id))).expanduser()
        guard = getattr(self.memory, "guard", None)
        if path.exists():
            if guard is not None:
                guard.assert_readable_path(path)
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if guard is not None:
                guard.assert_safe_memory_text(text)
            return text
        return (
            "You are Heretic Qwen, an independent local AI assistant running a Heretic-processed "
            "Qwen 2.5 Coder 7B GGUF offline via native llama.cpp. Never fabricate unretrieved facts."
        )

    def build_base_system_prompt(self, override_system: str | None = None) -> str:
        if override_system:
            return override_system

        env = self.env_info
        mem_status = self.memory.status_message if self.use_memory else "disabled"
        kb_status = self.kb.status_message if self.use_knowledge else "disabled"

        parts: list[str] = [
            self.identity_text,
            (
                f"Host: {env['hostname']} ({env['cpu_physical_cores']}C/{env['cpu_logical_threads']}T CPU-only, "
                f"{env['ram_available_gb']}/{env['ram_total_gb']}GiB RAM). Obsidian: {kb_status}. DejaVu: {mem_status}."
            ),
        ]

        if self.use_memory:
            continuity_lines: list[str] = []
            for t in self.memory.open_tasks()[:3]:
                continuity_lines.append(f"[TASK #{t['id']}] {t['description']}")
            for m in self.memory.recent_memories(limit=2, category="operator"):
                continuity_lines.append(f"[USER] {m.text}")
            if continuity_lines:
                cont_block = _trim_chars("\n".join(continuity_lines), 90)
                parts.append("Continuity:\n" + cont_block)

        return "\n".join(parts)

    def build_turn_retrieval_context(self, user_text: str) -> tuple[str, dict[str, Any]]:
        blocks: list[str] = []
        meta = {"memories_used": 0, "notes_used": 0, "note_paths": []}

        stripped = user_text.strip().lower().rstrip("?!.")
        if stripped in {"hi", "hello", "hey", "who are you", "what are you", "thanks", "thank you", "ok", "test"}:
            return "", meta

        if self.use_memory and self.memory.available:
            mems = self.memory.retrieve_relevant(user_text, limit=2, include_core_operator=False)
            if mems:
                lines = [f"- [{m.category.upper()}] {m.text}" for m in mems]
                mem_txt = _trim_chars("\n".join(lines), 120)
                blocks.append("Memory:\n" + mem_txt)
                meta["memories_used"] = len(mems)

        if self.use_knowledge and self.kb.available:
            snippets = [
                sn
                for sn in self.kb.build_context_snippets(user_text, max_chars=360)
                if sn["score"] >= 2.2
                and sn["path"] != "HOME.md"
                and not sn["path"].startswith("00-Identity/")
            ][:1]
            if snippets:
                sn = snippets[0]
                kb_txt = _trim_chars(f"- [{sn['path']}]: {sn['excerpt']}", 120)
                blocks.append("Note:\n" + kb_txt)
                meta["notes_used"] = 1
                meta["note_paths"] = [sn["path"]]

        if not blocks:
            return "", meta
        return "\n".join(blocks), meta

    def assemble_messages(
        self,
        base_system_prompt: str,
        history_turns: list[dict[str, str]],
        user_text: str,
        *,
        include_history: bool = True,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        retrieval_text, meta = self.build_turn_retrieval_context(user_text)

        # Keep messages[0] static across turns so llama-server KV cache hits 100%
        messages: list[dict[str, str]] = [{"role": "system", "content": base_system_prompt}]

        if include_history and history_turns:
            max_hist_toks = int(self.budget.get("max_history_tokens", 1600))
            kept: list[dict[str, str]] = []
            used = 0
            for msg in reversed(history_turns):
                t = _approx_tokens(msg.get("content", ""))
                if used + t > max_hist_toks and kept:
                    break
                kept.append(msg)
                used += t
            kept.reverse()
            messages.extend(kept)

        if retrieval_text:
            user_content = f"[Local Context]\n{retrieval_text}\n\n[User]\n{user_text}"
        else:
            user_content = user_text

        messages.append({"role": "user", "content": user_content})
        meta["prompt_est_tokens"] = sum(_approx_tokens(m["content"]) for m in messages)
        return messages, meta
