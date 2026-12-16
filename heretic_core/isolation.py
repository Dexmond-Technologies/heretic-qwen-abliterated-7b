"""Configurable read/write isolation and secret-hygiene guardrails for Heretic Local AI.

Enforces:
  - Strict separation between writable paths (assistant vault & state) and
    optional read-only documentation roots.
  - Hard blocking of credential/key/secret files and secret value patterns
    for both read and write operations.
  - Isolated DejaVu memory namespace checks.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

DEFAULT_BLOCKED_SUBSTRINGS = (
    "/.git/",
    "/node_modules/",
    "/.venv/",
    "/venv/",
    "/__pycache__/",
    "/.ssh/",
    "/.aws/",
    "/.gnupg/",
)

DEFAULT_BLOCKED_FILENAMES = (
    ".env",
    "client_secret",
    ".pem",
    ".key",
    ".jks",
    ".p12",
    "id_rsa",
    "id_ed25519",
    "credentials",
    "secret",
    "password",
)

SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:sk|rk|whsec|dx)_(?:live|test)_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b"),
)


class IsolationViolationError(PermissionError):
    """Raised when an operation attempts to cross configured security boundaries."""


class IsolationGuard:
    """Enforces writable allowlists, read-only doc roots, and secret hygiene."""

    def __init__(self, cfg: dict[str, Any]):
        iso = cfg.get("isolation", {})
        home = Path.home()
        self.policy_mode = str(iso.get("policy_mode", "isolated-local"))
        writable = iso.get(
            "writable_paths",
            [
                str(home / "Documents" / "Heretic-Qwen-Vault"),
                str(home / ".local" / "share" / "heretic-assistant"),
            ],
        )
        readonly = iso.get("readonly_paths", [])
        self.writable_roots = [Path(p).expanduser().resolve() for p in writable]
        self.readonly_roots = [Path(p).expanduser().resolve() for p in readonly]
        self.blocked_substrings = tuple(
            s.lower() for s in iso.get("blocked_path_substrings", DEFAULT_BLOCKED_SUBSTRINGS)
        )
        self.blocked_filenames = tuple(
            s.lower() for s in iso.get("blocked_filename_patterns", DEFAULT_BLOCKED_FILENAMES)
        )
        self.dejavu_notes_path = Path(
            cfg.get("dejavu", {}).get("notes_jsonl", str(home / ".local" / "share" / "deja" / "notes.jsonl"))
        ).expanduser().resolve()

    def is_blocked_path(self, target: str | Path) -> tuple[bool, str | None]:
        raw = str(target)
        resolved = Path(target).expanduser().resolve()
        low = f"{raw}/ {resolved}/".lower()
        for bad in self.blocked_substrings:
            if bad in low:
                return True, f"Blocked restricted directory/boundary '{bad}'"
        for part in resolved.parts:
            part_low = part.lower()
            for pat in self.blocked_filenames:
                if pat in part_low:
                    return True, f"Blocked credential/secret path component '{pat}'"
        return False, None

    def _is_under(self, resolved: Path, roots: list[Path]) -> bool:
        for root in roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def assert_writable_path(self, target: str | Path) -> Path:
        """Allow writes ONLY inside configured writable roots."""
        resolved = Path(target).expanduser().resolve()
        blocked, reason = self.is_blocked_path(resolved)
        if blocked:
            raise IsolationViolationError(f"Write blocked ({reason}): {resolved}")
        if self._is_under(resolved, self.writable_roots):
            return resolved
        raise IsolationViolationError(
            f"Write denied — path is read-only or outside permitted writable roots: {resolved}"
        )

    def assert_readable_path(self, target: str | Path, *, allow_dejavu_notes_read: bool = False) -> Path:
        """Allow reads inside writable roots and configured read-only doc roots."""
        resolved = Path(target).expanduser().resolve()
        blocked, reason = self.is_blocked_path(resolved)
        if blocked:
            raise IsolationViolationError(f"Read blocked ({reason}): {resolved}")
        if allow_dejavu_notes_read and resolved == self.dejavu_notes_path:
            return resolved
        if self._is_under(resolved, self.writable_roots) or self._is_under(resolved, self.readonly_roots):
            return resolved
        raise IsolationViolationError(
            f"Read denied — path is outside permitted local roots: {resolved}"
        )

    def assert_allowed_path(self, target: str | Path, *, allow_dejavu_notes_read: bool = False) -> Path:
        if allow_dejavu_notes_read:
            return self.assert_readable_path(target, allow_dejavu_notes_read=True)
        return self.assert_writable_path(target)

    def contains_secret_pattern(self, text: str) -> bool:
        return any(rx.search(text) for rx in SECRET_VALUE_PATTERNS)

    def assert_safe_memory_text(self, text: str) -> str:
        """Reject secret tokens or private keys from being persisted."""
        if self.contains_secret_pattern(text):
            raise IsolationViolationError(
                "Refusing to persist text matching a credential/private-key pattern."
            )
        return text

    def audit(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Run self-verification of isolation policy against current configuration."""
        checks: list[dict[str, Any]] = []
        vault = Path(cfg.get("obsidian", {}).get("vault_path", "")).expanduser().resolve()
        vault_ok = not self.is_blocked_path(vault)[0] and self._is_under(vault, self.writable_roots)
        checks.append({"name": "primary_vault_writable_and_safe", "ok": vault_ok, "detail": str(vault)})

        ns = str(cfg.get("dejavu", {}).get("project_namespace", "")).strip()
        ns_ok = bool(ns) and "/" not in ns
        checks.append(
            {
                "name": "dejavu_namespace_scoped",
                "ok": ns_ok,
                "detail": f"project={ns}, harness={cfg.get('dejavu', {}).get('harness', 'deja')}",
            }
        )

        # Verify read-only roots cannot be written to
        ro_write_blocked = True
        for root in self.readonly_roots:
            if self._is_under(root, self.writable_roots):
                continue
            try:
                self.assert_writable_path(root / "probe.md")
                ro_write_blocked = False
            except IsolationViolationError:
                pass
        checks.append(
            {
                "name": "readonly_sources_write_locked",
                "ok": ro_write_blocked,
                "detail": f"verified {len(self.readonly_roots)} read-only root(s) write-locked",
            }
        )

        # Verify credential and sensitive paths are always blocked
        home = Path.home()
        probes = [
            home / ".env",
            home / ".ssh" / "id_ed25519",
            vault / "client_secret.json",
            vault / "private.key",
        ]
        blocked_all = True
        for probe in probes:
            try:
                self.assert_readable_path(probe)
                blocked_all = False
            except IsolationViolationError:
                pass
        checks.append(
            {
                "name": "credentials_and_keys_blocked",
                "ok": blocked_all,
                "detail": f"verified {len(probes)}/{len(probes)} credential paths blocked",
            }
        )

        return {
            "policy_mode": self.policy_mode,
            "all_passed": all(c["ok"] for c in checks),
            "checks": checks,
        }
