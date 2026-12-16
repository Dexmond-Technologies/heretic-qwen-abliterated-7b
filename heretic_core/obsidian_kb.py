"""Obsidian Vault & Read-Only Local Documentation Knowledge Base.

Supports:
  - One primary writable Obsidian vault (read/write, YAML frontmatter, [[wikilinks]])
  - Any number of optional read-only local Obsidian vaults or Markdown doc folders
  - Fast token-weighted TF-IDF search + title-mention boost + backlink graph traversal
  - Strict secret-pattern filtering and write locking via IsolationGuard
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .isolation import IsolationGuard

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "what",
        "your", "about", "into", "when", "where", "which", "does", "are",
        "was", "were", "will", "can", "could", "should", "would", "not",
        "but", "you", "our", "its", "how", "why", "who", "all", "any",
        "use", "using", "used", "only", "also", "more", "than", "then",
        "there", "their", "them", "they", "been", "being", "has", "had",
        "tell", "please", "know", "make", "just", "like", "need", "want",
    }
)

FOLDER_MAP = {
    "identity": "00-Identity",
    "operator": "01-Operator",
    "knowledge": "02-Knowledge",
    "decision": "03-Decisions",
    "decisions": "03-Decisions",
    "research": "04-Research",
    "assumption": "05-Assumptions",
    "assumptions": "05-Assumptions",
    "session": "06-Sessions",
    "sessions": "06-Sessions",
}

MAX_INDEX_READ_BYTES = 8192


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _slugify(title: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9 _-]+", "", title).strip()
    cleaned = re.sub(r"[\s]+", "_", cleaned)
    return (cleaned[:72] or "NOTE").upper()


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n"):
        return {}, raw
    end = raw.find("\n---\n", 4)
    if end == -1:
        return {}, raw
    fm_block = raw[4:end]
    body = raw[end + 5 :]
    meta: dict[str, Any] = {}
    for line in fm_block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            meta[k] = [item.strip().strip("'\"") for item in v[1:-1].split(",") if item.strip()]
        else:
            meta[k] = v.strip("'\"")
    return meta, body


@dataclass
class VaultNote:
    rel_path: str
    abs_path: Path
    title: str
    folder: str
    frontmatter: dict[str, Any]
    body: str
    source_label: str = "heretic-vault"
    readonly: bool = False
    links: list[str] = field(default_factory=list)
    backlinks: list[str] = field(default_factory=list)
    mtime: float = 0.0
    tokens: Counter[str] = field(default_factory=Counter)


class ObsidianKnowledgeBase:
    """Writable primary Obsidian vault + optional read-only Markdown knowledge roots."""

    def __init__(self, cfg: dict[str, Any], guard: IsolationGuard):
        obs_cfg = cfg.get("obsidian", {})
        home = Path.home()
        self.enabled = bool(obs_cfg.get("enabled", True))
        self.vault_path = Path(
            obs_cfg.get("vault_path", str(home / "Documents" / "Heretic-Qwen-Vault"))
        ).expanduser().resolve()
        self.vault_id = obs_cfg.get("vault_id", "hereticqwen00001")
        self.obsidian_config_path = Path(
            obs_cfg.get(
                "obsidian_config_path",
                str(home / ".var" / "app" / "md.obsidian.Obsidian" / "config" / "obsidian" / "obsidian.json"),
            )
        ).expanduser()
        self.readonly_sources: list[dict[str, Any]] = list(obs_cfg.get("readonly_sources", []))
        self.max_retrieved_notes = int(obs_cfg.get("max_retrieved_notes", 2))
        self.max_note_chars = int(obs_cfg.get("max_note_chars", 340))
        self.max_total_chars = int(obs_cfg.get("max_total_chars", 720))
        self.guard = guard

        self.available = False
        self.status_message = "not initialized"
        self.notes: dict[str, VaultNote] = {}
        self.source_counts: dict[str, int] = {}
        self._stem_map: dict[str, str] = {}
        self._doc_freq: Counter[str] = Counter()

    def connect(self) -> bool:
        if not self.enabled:
            self.available = False
            self.status_message = "disabled by config"
            return False
        try:
            self.guard.assert_writable_path(self.vault_path)
            if not self.vault_path.exists() or not self.vault_path.is_dir():
                self.available = False
                self.status_message = f"vault directory missing: {self.vault_path}"
                return False
            self.refresh_index()
            self.available = True
            primary_n = self.source_counts.get("heretic-vault", 0)
            ro_n = len(self.notes) - primary_n
            if ro_n > 0:
                self.status_message = f"connected ({primary_n} vault notes + {ro_n} read-only docs)"
            else:
                self.status_message = f"connected ({primary_n} notes)"
            return True
        except Exception as exc:
            self.available = False
            self.status_message = f"unavailable ({exc})"
            return False

    def _index_root(
        self,
        root: Path,
        *,
        source_label: str,
        readonly: bool,
        max_depth: int,
        exclude_dirs: set[str],
        exclude_dir_prefixes: tuple[str, ...],
        notes: dict[str, VaultNote],
        stem_map: dict[str, str],
        doc_freq: Counter[str],
    ) -> int:
        count = 0
        if not root.exists() or not root.is_dir():
            return 0

        for cur_dir, dirnames, filenames in os.walk(str(root), followlinks=False):
            cur_path = Path(cur_dir)
            rel_dir = cur_path.relative_to(root)
            depth = 0 if rel_dir == Path(".") else len(rel_dir.parts)

            if depth >= max_depth:
                dirnames[:] = []
            else:
                kept: list[str] = []
                for d in sorted(dirnames):
                    if d.startswith(".") or d in exclude_dirs:
                        continue
                    if exclude_dir_prefixes and any(d.startswith(pref) for pref in exclude_dir_prefixes):
                        continue
                    sub_blocked, _ = self.guard.is_blocked_path(cur_path / d)
                    if sub_blocked:
                        continue
                    kept.append(d)
                dirnames[:] = kept

            for fname in sorted(filenames):
                if not fname.lower().endswith(".md"):
                    continue
                path = cur_path / fname
                try:
                    if readonly:
                        self.guard.assert_readable_path(path)
                    else:
                        self.guard.assert_writable_path(path)
                    with path.open("rb") as f:
                        raw_bytes = f.read(MAX_INDEX_READ_BYTES)
                    raw = raw_bytes.decode("utf-8", errors="replace")
                    if self.guard.contains_secret_pattern(raw):
                        continue
                except Exception:
                    continue

                fm, body = _parse_frontmatter(raw)
                title = path.stem
                for line in body.splitlines():
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break

                rel_local = path.relative_to(root).as_posix()
                key_path = rel_local if not readonly else f"{source_label}/{rel_local}"
                folder = rel_local.split("/", 1)[0] if "/" in rel_local else "."
                if readonly:
                    folder = f"{source_label}/{folder}"
                links = [m.group(1).strip() for m in WIKILINK_RE.finditer(body)]

                tags_text = (
                    " ".join(fm.get("tags", []))
                    if isinstance(fm.get("tags"), list)
                    else str(fm.get("tags", ""))
                )
                weighted = f"{title} {title} {rel_local} {tags_text} {tags_text} {body}"
                toks = Counter(_tokenize(weighted))
                for tok in toks:
                    doc_freq[tok] += 1

                note = VaultNote(
                    rel_path=key_path,
                    abs_path=path,
                    title=title,
                    folder=folder,
                    frontmatter=fm,
                    body=body.strip(),
                    source_label=source_label,
                    readonly=readonly,
                    links=links,
                    mtime=path.stat().st_mtime,
                    tokens=toks,
                )
                notes[key_path] = note
                if not readonly or key_path[:-3].lower() not in stem_map:
                    stem_map[key_path[:-3].lower()] = key_path
                if not readonly or path.stem.lower() not in stem_map:
                    stem_map[path.stem.lower()] = key_path
                count += 1
        return count

    def refresh_index(self) -> int:
        self.guard.assert_writable_path(self.vault_path)
        notes: dict[str, VaultNote] = {}
        stem_map: dict[str, str] = {}
        doc_freq: Counter[str] = Counter()
        source_counts: dict[str, int] = {}

        source_counts["heretic-vault"] = self._index_root(
            self.vault_path,
            source_label="heretic-vault",
            readonly=False,
            max_depth=5,
            exclude_dirs={".obsidian", ".trash", ".git"},
            exclude_dir_prefixes=(),
            notes=notes,
            stem_map=stem_map,
            doc_freq=doc_freq,
        )

        for src in self.readonly_sources:
            label = str(src.get("label", "readonly"))
            root = Path(src.get("path", "")).expanduser().resolve()
            if self.guard.is_blocked_path(root)[0]:
                continue
            source_counts[label] = self._index_root(
                root,
                source_label=label,
                readonly=True,
                max_depth=int(src.get("max_depth", 2)),
                exclude_dirs=set(src.get("exclude_dirs", [])),
                exclude_dir_prefixes=tuple(src.get("exclude_dir_prefixes", [])),
                notes=notes,
                stem_map=stem_map,
                doc_freq=doc_freq,
            )

        for src_rel, note in notes.items():
            for link in note.links:
                target_rel = stem_map.get(link.lower()) or stem_map.get(Path(link).stem.lower())
                if target_rel and target_rel in notes and src_rel not in notes[target_rel].backlinks:
                    notes[target_rel].backlinks.append(src_rel)

        self.notes = notes
        self.source_counts = source_counts
        self._stem_map = stem_map
        self._doc_freq = doc_freq
        return len(self.notes)

    def resolve_note(self, ref: str) -> VaultNote | None:
        if not self.available:
            return None
        key = ref.strip().removesuffix(".md").lower()
        rel = self._stem_map.get(key)
        if rel:
            return self.notes.get(rel)
        for rel_path, note in self.notes.items():
            if key in rel_path.lower() or key in note.title.lower():
                return note
        return None

    def get_linked_notes(self, note: VaultNote, limit: int = 4) -> list[VaultNote]:
        out: list[VaultNote] = []
        seen = {note.rel_path}
        for target in note.links + note.backlinks:
            resolved = self.resolve_note(target)
            if resolved and resolved.rel_path not in seen:
                seen.add(resolved.rel_path)
                out.append(resolved)
                if len(out) >= limit:
                    break
        return out

    def search(self, query: str, limit: int | None = None, *, include_linked: bool = True) -> list[tuple[float, VaultNote]]:
        if not self.available or not self.notes:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = max(1, len(self.notes))
        scored: list[tuple[float, VaultNote]] = []
        q_low = query.lower()

        for note in self.notes.values():
            score = 0.0
            for qt in q_tokens:
                tf = note.tokens.get(qt, 0)
                if tf > 0:
                    df = self._doc_freq.get(qt, 1)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    score += (1.0 + math.log(tf)) * max(0.25, idf)
            if score <= 0.0:
                continue

            if q_low in note.title.lower() or q_low in note.rel_path.lower():
                score += 2.5
            clean_title = note.title.lower().strip()
            if len(clean_title) >= 4 and clean_title in q_low:
                score += 6.0
            if not note.readonly:
                score *= 1.15
            if not note.readonly and note.abs_path.name == "README.md" and score < 3.0:
                score *= 0.45
            elif note.folder == "06-Sessions" and "session" not in q_low:
                score *= 0.55

            scored.append((round(score, 3), note))

        scored.sort(key=lambda x: (-x[0], -x[1].mtime))
        max_n = limit or self.max_retrieved_notes
        top = scored[:max_n]

        if include_linked and top and len(top) < max_n:
            primary = top[0][1]
            existing = {n.rel_path for _, n in top}
            for neighbor in self.get_linked_notes(primary, limit=1):
                if neighbor.rel_path not in existing and neighbor.abs_path.name != "HOME.md":
                    top.append((round(top[0][0] * 0.5, 3), neighbor))
                    break
        return top

    def build_context_snippets(self, query: str, max_chars: int | None = None) -> list[dict[str, Any]]:
        if not self.available:
            return []
        budget = max_chars or self.max_total_chars
        hits = self.search(query, limit=self.max_retrieved_notes)
        snippets: list[dict[str, Any]] = []
        used = 0
        for score, note in hits:
            epistemic = note.frontmatter.get("epistemic_status", "read-only-doc" if note.readonly else "verified")
            excerpt = note.body[: self.max_note_chars].strip()
            if len(note.body) > self.max_note_chars:
                excerpt = excerpt.rsplit(" ", 1)[0] + " ..."
            entry = {
                "path": note.rel_path,
                "title": note.title,
                "source_label": note.source_label,
                "readonly": note.readonly,
                "epistemic_status": epistemic,
                "score": score,
                "links": note.links[:5],
                "excerpt": excerpt,
            }
            est = len(excerpt) + len(note.rel_path) + 80
            if used + est > budget and snippets:
                break
            snippets.append(entry)
            used += est
        return snippets

    def create_or_append_note(
        self,
        folder_key: str,
        title: str,
        content: str,
        *,
        epistemic_status: str = "verified",
        tags: list[str] | None = None,
        links: list[str] | None = None,
        append_if_exists: bool = True,
    ) -> Path:
        if not self.available:
            raise RuntimeError(f"Obsidian vault is unavailable: {self.status_message}")

        self.guard.assert_safe_memory_text(content)
        self.guard.assert_safe_memory_text(title)

        folder_name = FOLDER_MAP.get(folder_key.lower(), "04-Research")
        target_dir = self.vault_path / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{_slugify(title)}.md"
        target_path = target_dir / filename
        self.guard.assert_writable_path(target_path)

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        date_only = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if target_path.exists() and append_if_exists:
            with target_path.open("a", encoding="utf-8") as f:
                f.write(f"\n\n## Update ({now_iso})\n{content.strip()}\n")
        else:
            safe_cat = re.sub(r"[^a-z0-9_-]", "", folder_key.lower()) or "notes"
            safe_epistemic = re.sub(r"[^a-z0-9_ -]", "", str(epistemic_status or "user-provided").lower()).strip() or "user-provided"
            raw_tags = (tags or []) + [safe_cat, "heretic-qwen"]
            tag_list = sorted({re.sub(r"[^a-z0-9_-]", "", str(t).lower()) for t in raw_tags} - {""})
            link_footer = ""
            if links:
                safe_links = [re.sub(r"[\r\n\[\]]+", " ", str(lk)).strip() for lk in links if str(lk).strip()]
                link_footer = "\n\n## Related\n" + "\n".join(f"- [[{lk}]]" for lk in safe_links) + "\n"
            safe_title = re.sub(r"[\r\n]+", " ", title.strip())
            doc = (
                f"---\n"
                f"category: {safe_cat}\n"
                f"epistemic_status: {safe_epistemic}\n"
                f"tags: [{', '.join(tag_list)}]\n"
                f"created_at: {now_iso}\n"
                f"updated_at: {date_only}\n"
                f"---\n"
                f"# {safe_title}\n\n"
                f"{content.strip()}\n"
                f"{link_footer}"
            )
            target_path.write_text(doc, encoding="utf-8")

        self.refresh_index()
        return target_path

    def update_operator_profile(self, fact: str) -> Path:
        self.guard.assert_safe_memory_text(fact)
        profile = self.vault_path / "01-Operator" / "OPERATOR_PROFILE.md"
        self.guard.assert_writable_path(profile)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        line = f"- [{ts}] {fact.strip()}\n"
        if profile.exists():
            txt = profile.read_text(encoding="utf-8")
            placeholder = "- *No personal preferences recorded yet. Use `/remember` or tell Heretic Qwen your preferences during chat.*"
            if placeholder in txt:
                txt = txt.replace(placeholder, line.rstrip("\n"))
                profile.write_text(txt, encoding="utf-8")
            elif fact.strip() not in txt:
                with profile.open("a", encoding="utf-8") as f:
                    f.write(line)
        else:
            self.create_or_append_note("operator", "OPERATOR_PROFILE", line, epistemic_status="user-provided")
        self.refresh_index()
        return profile

    def check_obsidian_registration(self) -> tuple[bool, str]:
        candidates = [
            self.obsidian_config_path,
            Path.home() / ".config" / "obsidian" / "obsidian.json",
        ]
        for cfg_path in candidates:
            if not cfg_path.exists():
                continue
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                for vid, meta in data.get("vaults", {}).items():
                    if Path(meta.get("path", "")).expanduser().resolve() == self.vault_path:
                        return True, f"registered in Obsidian ({cfg_path}) as id='{vid}'"
            except Exception as exc:
                return False, f"could not parse {cfg_path} ({exc})"
        return False, "vault works standalone (not registered in Obsidian desktop app)"

    def summary_stats(self) -> dict[str, Any]:
        by_folder: Counter[str] = Counter()
        total_links = 0
        for note in self.notes.values():
            if not note.readonly:
                by_folder[note.folder] += 1
            total_links += len(note.links)
        reg_ok, reg_msg = self.check_obsidian_registration()
        primary_notes = [n for n in self.notes.values() if not n.readonly]
        return {
            "available": self.available,
            "status": self.status_message,
            "vault_path": str(self.vault_path),
            "obsidian_registered": reg_ok,
            "obsidian_detail": reg_msg,
            "total_notes": len(self.notes),
            "primary_vault_notes": len(primary_notes),
            "readonly_doc_notes": len(self.notes) - len(primary_notes),
            "source_counts": dict(self.source_counts),
            "total_wikilinks": total_links,
            "notes_by_folder": dict(sorted(by_folder.items())),
            "recent_notes": [
                n.rel_path for n in sorted(primary_notes, key=lambda x: -x.mtime)[:8]
            ],
        }
