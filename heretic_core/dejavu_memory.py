"""DejaVu (`deja` CLI) Persistent Memory & Cross-Session Continuity.

Integrates with an installed `deja` CLI scoped strictly to a dedicated project
namespace (default: `heretic-qwen`), with automatic local fallback mirror if
`deja` is not installed or busy.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .isolation import IsolationGuard

VALID_CATEGORIES = (
    "operator",
    "decision",
    "task",
    "knowledge",
    "experience",
    "assumption",
)

TAG_PREFIX_RE = re.compile(r"^\[([A-Za-z_-]+)\]\s*(.+)$")
WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "what",
        "your", "about", "into", "when", "where", "which", "does", "are",
        "was", "were", "will", "can", "could", "should", "would", "not",
        "but", "you", "our", "its", "how", "why", "who", "all", "any",
        "use", "using", "used", "only", "also", "more", "than", "then",
        "please", "tell", "know", "just", "like", "need", "want", "last",
    }
)

AUTO_CAPTURE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("operator", re.compile(r"(?:^|\b)(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9 ._-]{1,40})(?:[.,!?\n]|$)", re.I)),
    ("operator", re.compile(r"(?:^|\b)(?:remember(?:\s+that)?|please remember(?:\s+that)?|don't forget(?:\s+that)?)\s*[:,-]?\s*(.{6,240})$", re.I)),
    ("operator", re.compile(r"(?:^|\b)(?:i prefer|my preference is)\s+(.{6,200})(?:[.!?\n]|$)", re.I)),
    ("decision", re.compile(r"(?:^|\b)(?:decision|we decided|let's decide|decided)\s*[:,-]\s*(.{6,240})$", re.I)),
    ("task", re.compile(r"(?:^|\b)(?:todo|task|next time|remind me to)\s*[:,-]?\s*(.{6,220})$", re.I)),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_hash(category: str, text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(f"{category}:{norm}".encode("utf-8")).hexdigest()[:16]


def _words(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS}


@dataclass
class MemoryRecord:
    mem_id: str
    ts: str
    category: str
    text: str
    source: str
    epistemic_status: str


class DejaVuMemory:
    """Namespace-isolated DejaVu (`deja` CLI) persistent memory & continuity adapter."""

    def __init__(self, cfg: dict[str, Any], guard: IsolationGuard):
        dv = cfg.get("dejavu", {})
        st = cfg.get("state", {})
        home = Path.home()

        self.enabled = bool(dv.get("enabled", True))
        cli_cfg = dv.get("cli_bin") or shutil.which("deja") or str(home / ".local" / "bin" / "deja")
        self.cli_bin = Path(cli_cfg).expanduser()
        self.notes_jsonl = Path(
            dv.get("notes_jsonl", str(home / ".local" / "share" / "deja" / "notes.jsonl"))
        ).expanduser()
        self.project = str(dv.get("project_namespace", "heretic-qwen"))
        self.harness = str(dv.get("harness", "deja"))
        self.cli_timeout_s = int(dv.get("cli_timeout_s", 12))
        self.max_retrieved = int(dv.get("max_retrieved_memories", 4))
        self.max_total_chars = int(dv.get("max_total_chars", 720))
        self.auto_capture_explicit = bool(dv.get("auto_capture_explicit", True))
        self.auto_save_session_summary = bool(dv.get("auto_save_session_summary", True))

        default_state = home / ".local" / "share" / "heretic-assistant" / "state"
        self.state_dir = Path(st.get("dir", str(default_state))).expanduser()
        self.sessions_jsonl = Path(st.get("sessions_jsonl", str(self.state_dir / "sessions.jsonl"))).expanduser()
        self.memory_index_json = Path(st.get("memory_index_json", str(self.state_dir / "memory_index.json"))).expanduser()
        self.tasks_json = Path(st.get("tasks_json", str(self.state_dir / "tasks.json"))).expanduser()

        self.guard = guard
        self.available = False
        self.cli_version = "unavailable"
        self.status_message = "not initialized"
        self._records: list[MemoryRecord] = []

    def connect(self) -> bool:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if not self.enabled:
            self.available = False
            self.status_message = "disabled by config"
            return False

        cli_ok = False
        if self.cli_bin.exists():
            try:
                proc = subprocess.run(
                    [str(self.cli_bin), "version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0:
                    self.cli_version = (proc.stdout.strip() or proc.stderr.strip() or "installed").splitlines()[0]
                    cli_ok = True
            except Exception as exc:
                self.cli_version = f"error ({exc})"

        self.reload()
        self.available = cli_ok or self.notes_jsonl.exists() or self.memory_index_json.exists()
        if cli_ok:
            self.status_message = f"connected ({self.cli_version}, namespace={self.project}, {len(self._records)} memories)"
        elif self.notes_jsonl.exists() or self.memory_index_json.exists():
            self.status_message = f"local-store mode ({len(self._records)} memories)"
        else:
            self.status_message = "unavailable (deja CLI not installed; local fallback ready)"
        return self.available

    def _parse_category(self, raw_text: str, default_cat: str = "knowledge") -> tuple[str, str]:
        m = TAG_PREFIX_RE.match(raw_text.strip())
        if m:
            cat = m.group(1).lower().strip()
            body = m.group(2).strip()
            if cat in VALID_CATEGORIES:
                return cat, body
        return default_cat, raw_text.strip()

    def _epistemic_for(self, category: str) -> str:
        if category == "assumption":
            return "unverified"
        if category == "operator":
            return "user-provided"
        return "verified"

    def reload(self) -> list[MemoryRecord]:
        seen: dict[str, MemoryRecord] = {}

        if self.notes_jsonl.exists():
            try:
                self.guard.assert_readable_path(self.notes_jsonl, allow_dejavu_notes_read=True)
                for line in self.notes_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("project") != self.project:
                        continue
                    raw_text = str(obj.get("text", "")).strip()
                    if not raw_text or self.guard.contains_secret_pattern(raw_text):
                        continue
                    tags = obj.get("tags") or []
                    default_cat = tags[0] if isinstance(tags, list) and tags and tags[0] in VALID_CATEGORIES else "knowledge"
                    cat, body = self._parse_category(raw_text, default_cat=default_cat)
                    mid = _norm_hash(cat, body)
                    seen[mid] = MemoryRecord(
                        mem_id=mid,
                        ts=str(obj.get("ts") or ""),
                        category=cat,
                        text=body,
                        source="dejavu",
                        epistemic_status=self._epistemic_for(cat),
                    )
            except Exception:
                pass

        if self.memory_index_json.exists():
            try:
                self.guard.assert_writable_path(self.memory_index_json)
                items = json.loads(self.memory_index_json.read_text(encoding="utf-8"))
                for item in items:
                    cat = str(item.get("category", "knowledge"))
                    body = str(item.get("text", "")).strip()
                    if not body or self.guard.contains_secret_pattern(body):
                        continue
                    mid = item.get("mem_id") or _norm_hash(cat, body)
                    if mid not in seen:
                        seen[mid] = MemoryRecord(
                            mem_id=mid,
                            ts=str(item.get("ts", "")),
                            category=cat,
                            text=body,
                            source=str(item.get("source", "local-fallback")),
                            epistemic_status=self._epistemic_for(cat),
                        )
            except Exception:
                pass

        self._records = sorted(seen.values(), key=lambda r: r.ts, reverse=True)
        return self._records

    def _save_local_mirror(self, rec: MemoryRecord) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.guard.assert_writable_path(self.memory_index_json)
        items: list[dict[str, Any]] = []
        if self.memory_index_json.exists():
            try:
                items = json.loads(self.memory_index_json.read_text(encoding="utf-8"))
            except Exception:
                items = []
        if not any(i.get("mem_id") == rec.mem_id for i in items):
            items.append(
                {
                    "mem_id": rec.mem_id,
                    "ts": rec.ts,
                    "category": rec.category,
                    "text": rec.text,
                    "source": rec.source,
                    "epistemic_status": rec.epistemic_status,
                }
            )
            self.memory_index_json.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def remember(self, text: str, *, category: str = "knowledge") -> tuple[MemoryRecord, bool, str]:
        cat = category.lower().strip()
        if cat not in VALID_CATEGORIES:
            cat = "knowledge"
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            raise ValueError("Memory text cannot be empty.")

        self.guard.assert_safe_memory_text(clean)
        mid = _norm_hash(cat, clean)
        for existing in self._records:
            if existing.mem_id == mid:
                return existing, existing.source == "dejavu", "already remembered (deduplicated)"

        formatted = f"[{cat.upper()}] {clean}"
        stored_deja = False
        note = "saved to local fallback"

        if self.cli_bin.exists():
            try:
                proc = subprocess.run(
                    [
                        str(self.cli_bin),
                        "remember",
                        formatted,
                        "--project",
                        self.project,
                        "--tag",
                        cat,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.cli_timeout_s,
                )
                if proc.returncode == 0:
                    stored_deja = True
                    note = f"stored in DejaVu (project={self.project}, tag={cat})"
                else:
                    err = (proc.stderr or proc.stdout).strip()[:160]
                    note = f"deja CLI returned {proc.returncode} ({err}); saved to local fallback"
            except Exception as exc:
                note = f"deja CLI error ({exc}); saved to local fallback"

        rec = MemoryRecord(
            mem_id=mid,
            ts=_utc_now(),
            category=cat,
            text=clean,
            source="dejavu" if stored_deja else "local-fallback",
            epistemic_status=self._epistemic_for(cat),
        )
        self._save_local_mirror(rec)
        self.reload()
        return rec, stored_deja, note

    def live_cli_search(self, query: str, limit: int = 5) -> dict[str, Any]:
        if not self.cli_bin.exists():
            return {"ok": False, "error": "deja CLI binary not found", "hits": []}
        clean_query = str(query or "").strip()
        if not clean_query or clean_query.startswith("-"):
            return {"ok": False, "error": "Invalid search query (leading '-' rejected)", "hits": []}
        try:
            proc = subprocess.run(
                [
                    str(self.cli_bin),
                    "search",
                    "--harness",
                    self.harness,
                    "--project",
                    self.project,
                    "--json",
                    "--limit",
                    str(limit),
                    "--",
                    clean_query,
                ],
                capture_output=True,
                text=True,
                timeout=self.cli_timeout_s,
            )
            raw = proc.stdout or ""
            idx = raw.find("{")
            if idx == -1:
                return {"ok": False, "error": (proc.stderr or raw).strip()[:200], "hits": []}
            data = json.loads(raw[idx:])
            safe_hits = [
                h
                for h in data.get("hits", [])
                if h.get("project") == self.project
                and not self.guard.contains_secret_pattern(json.dumps(h))
            ]
            return {"ok": True, "tier": data.get("tier"), "total": len(safe_hits), "hits": safe_hits}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "hits": []}

    def retrieve_relevant(self, query: str, limit: int | None = None, *, include_core_operator: bool = True) -> list[MemoryRecord]:
        if not self._records:
            return []
        max_n = limit or self.max_retrieved
        q_words = _words(query)
        q_low = query.lower()

        scored: list[tuple[float, MemoryRecord]] = []
        for idx, rec in enumerate(self._records):
            r_words = _words(rec.text)
            overlap = len(q_words & r_words)
            score = float(overlap * 2.0)
            if q_low and len(q_low) >= 4 and q_low in rec.text.lower():
                score += 3.0
            if include_core_operator and rec.category == "operator":
                score += 1.25
            if rec.category in ("decision", "task"):
                score += 0.35
            score += max(0.0, 0.25 - idx * 0.01)
            if overlap > 0 or (include_core_operator and rec.category == "operator"):
                scored.append((score, rec))

        scored.sort(key=lambda x: (-x[0], self._records.index(x[1])))
        return [r for _, r in scored[:max_n]]

    def recent_memories(self, limit: int = 8, category: str | None = None) -> list[MemoryRecord]:
        items = self._records if not category else [r for r in self._records if r.category == category]
        return items[:limit]

    def _load_tasks(self) -> list[dict[str, Any]]:
        if not self.tasks_json.exists():
            return []
        try:
            self.guard.assert_writable_path(self.tasks_json)
            return json.loads(self.tasks_json.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save_tasks(self, tasks: list[dict[str, Any]]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.guard.assert_writable_path(self.tasks_json)
        self.tasks_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")

    def add_task(self, description: str) -> dict[str, Any]:
        clean = re.sub(r"\s+", " ", description).strip()
        self.guard.assert_safe_memory_text(clean)
        tasks = self._load_tasks()
        next_id = max((int(t.get("id", 0)) for t in tasks), default=0) + 1
        task = {
            "id": next_id,
            "description": clean,
            "status": "open",
            "created_at": _utc_now(),
            "completed_at": None,
        }
        tasks.append(task)
        self._save_tasks(tasks)
        self.remember(f"Task #{next_id}: {clean}", category="task")
        return task

    def complete_task(self, task_id: int) -> dict[str, Any] | None:
        tasks = self._load_tasks()
        for t in tasks:
            if int(t.get("id", -1)) == task_id:
                t["status"] = "done"
                t["completed_at"] = _utc_now()
                self._save_tasks(tasks)
                self.remember(f"Completed task #{task_id}: {t['description']}", category="experience")
                return t
        return None

    def open_tasks(self) -> list[dict[str, Any]]:
        return [t for t in self._load_tasks() if t.get("status") == "open"]

    def load_recent_sessions(self, limit: int = 3) -> list[dict[str, Any]]:
        if not self.sessions_jsonl.exists():
            return []
        try:
            self.guard.assert_writable_path(self.sessions_jsonl)
            rows: list[dict[str, Any]] = []
            for line in self.sessions_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            return rows[-limit:]
        except Exception:
            return []

    def record_session_summary(
        self,
        *,
        session_id: str,
        started_at: str,
        cwd: str,
        user_turns: list[str],
        captured_memories: list[str],
        notes_written: list[str],
    ) -> dict[str, Any] | None:
        if not self.auto_save_session_summary or not user_turns:
            return None
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.guard.assert_writable_path(self.sessions_jsonl)

        raw_topics = [re.sub(r"\s+", " ", t).strip()[:110] for t in user_turns[:4]]
        topics = [
            "[REDACTED_SECRET_TURN]" if self.guard.contains_secret_pattern(t) else t
            for t in raw_topics
        ]
        safe_memories = [
            m for m in captured_memories[:6]
            if not self.guard.contains_secret_pattern(str(m))
        ]
        summary = {
            "session_id": session_id,
            "started_at": started_at,
            "ended_at": _utc_now(),
            "cwd": cwd,
            "turn_count": len(user_turns),
            "topics": topics,
            "memories_saved": safe_memories,
            "notes_written": notes_written[:6],
            "open_tasks_count": len(self.open_tasks()),
        }
        with self.sessions_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

        topic_str = "; ".join(topics[:3])
        try:
            self.remember(
                f"Session {session_id} ({len(user_turns)} turns in {cwd}): discussed {topic_str}",
                category="experience",
            )
        except Exception:
            pass
        return summary

    def detect_explicit_captures(self, user_text: str) -> list[tuple[str, str]]:
        if not self.auto_capture_explicit:
            return []
        text = user_text.strip()
        if not text or text.startswith("/") or len(text) > 360 or text.endswith("?"):
            return []

        found: list[tuple[str, str]] = []
        for cat, rx in AUTO_CAPTURE_RULES:
            m = rx.search(text)
            if m:
                extracted = m.group(1).strip().rstrip(".")
                if len(extracted) >= 2:
                    if "my name is" in rx.pattern:
                        extracted = f"Operator's name is {extracted}"
                    elif "i prefer" in rx.pattern:
                        extracted = f"Operator prefers {extracted}"
                    found.append((cat, extracted))
                    break
        return found

    def summary_stats(self) -> dict[str, Any]:
        by_cat: dict[str, int] = {c: 0 for c in VALID_CATEGORIES}
        deja_count = 0
        fallback_count = 0
        for r in self._records:
            by_cat[r.category] = by_cat.get(r.category, 0) + 1
            if r.source == "dejavu":
                deja_count += 1
            else:
                fallback_count += 1
        return {
            "available": self.available,
            "status": self.status_message,
            "cli_bin": str(self.cli_bin),
            "cli_version": self.cli_version,
            "project_namespace": self.project,
            "harness": self.harness,
            "total_memories": len(self._records),
            "dejavu_backed": deja_count,
            "local_fallback": fallback_count,
            "by_category": by_cat,
            "open_tasks": self.open_tasks(),
            "recent_sessions": self.load_recent_sessions(limit=5),
        }
