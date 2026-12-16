#!/usr/bin/env python3
"""Heretic Qwen Abliterated 7B — Local Memory-Enabled CLI Assistant.

Runs a local Heretic-processed Qwen 2.5 Coder 7B GGUF (or any compatible GGUF)
via native llama.cpp (`llama-server` on 127.0.0.1) with:
  - Real-time SSE token streaming & live thinking indicator
  - Automatic multiline clipboard paste capture & `\"\"\"` multiline mode
  - Dedicated Obsidian Knowledge Vault + optional read-only Markdown doc search
  - Isolated DejaVu (`deja` CLI) persistent memory & cross-session continuity
  - Strict read/write path allowlists & credential/secret blocking
  - Zero external Python dependencies (100% Python 3.10+ stdlib)
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

APP_HOME = Path(os.environ.get("HERETIC_ASSISTANT_HOME", Path.home() / ".local" / "share" / "heretic-assistant"))
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_HOME) not in sys.path:
    sys.path.append(str(APP_HOME))

from heretic_core import __version__
from heretic_core.context_builder import ContextBuilder
from heretic_core.dejavu_memory import DejaVuMemory
from heretic_core.environment import collect_environment, format_environment_summary
from heretic_core.isolation import IsolationGuard, IsolationViolationError
from heretic_core.obsidian_kb import ObsidianKnowledgeBase

MODELS_CONFIG_PATH = APP_HOME / "config" / "models.json"
ASSISTANT_CONFIG_PATH = APP_HOME / "config" / "assistant.json"
DEFAULT_LLAMA_SERVER = APP_HOME / "runtime" / "llama.cpp" / "build" / "bin" / "llama-server"

CYAN = "\033[36m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"


def _use_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if _use_color() else text


def load_json_file(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"{label} not found at {path}. Run `./install.sh` to initialize configuration.")
    return json.loads(path.read_text(encoding="utf-8"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _process_rss_mb(pid: int) -> float | None:
    try:
        statm = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        for line in statm.splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def _resolve_server_bin(registry: dict[str, Any]) -> Path:
    configured = registry.get("runtime", {}).get("llama_server_bin")
    if configured:
        p = Path(configured).expanduser()
        if p.exists():
            return p
    if DEFAULT_LLAMA_SERVER.exists():
        return DEFAULT_LLAMA_SERVER
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    return Path(configured or DEFAULT_LLAMA_SERVER).expanduser()


class LocalLlamaRuntime:
    """Manages an ephemeral loopback-only llama-server process for one CLI session."""

    def __init__(self, model_cfg: dict[str, Any], server_bin: Path, threads: int, ctx_size: int):
        self.model_cfg = model_cfg
        self.server_bin = server_bin
        self.threads = threads
        self.ctx_size = ctx_size
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.startup_s: float = 0.0

    def start(self) -> None:
        model_path = Path(self.model_cfg["gguf_path"]).expanduser()
        if not model_path.exists():
            raise RuntimeError(f"GGUF model file not found: {model_path}")
        if not self.server_bin.exists():
            raise RuntimeError(f"llama-server binary not found: {self.server_bin}")

        cmd = [
            str(self.server_bin),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--threads",
            str(self.threads),
            "--threads-batch",
            str(self.threads),
            "--ctx-size",
            str(self.ctx_size),
            "--parallel",
            "1",
            "--flash-attn",
            "auto",
            "--n-gpu-layers",
            "0",
            "--no-webui",
            "--log-disable",
        ]
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        atexit.register(self.stop)

        def _handle_term(_signum: int, _frame: Any) -> None:
            self.stop()
            raise SystemExit(143)

        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(sig, _handle_term)
            except Exception:
                pass

        class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        self._local_opener = local_opener

        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else "").strip()
                raise RuntimeError(f"llama-server exited prematurely (code {self.proc.returncode}): {err[-500:]}")
            try:
                with self._local_opener.open(f"{self.base_url}/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        if body.get("status") == "ok":
                            self.startup_s = round(time.monotonic() - t0, 2)
                            return
            except Exception:
                pass
            time.sleep(0.25)

        self.stop()
        raise RuntimeError("Timed out waiting for llama-server backend to load model.")

    def rss_mb(self) -> float | None:
        if self.proc is None or self.proc.poll() is not None:
            return None
        return _process_rss_mb(self.proc.pid)

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> tuple[str, dict[str, Any]]:
        payload = json.dumps(
            {
                "model": self.model_cfg["id"],
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "cache_prompt": True,
                "timings_per_token": False,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.monotonic()
        first_tok_s: float | None = None
        chunks: list[str] = []
        token_chunks = 0
        interrupted = False
        finish_reason: str | None = None

        stop_spinner = threading.Event()
        spinner_shown = False

        def _thinking_indicator() -> None:
            nonlocal spinner_shown
            if not sys.stdout.isatty():
                return
            frames = ("|", "/", "-", "\\")
            idx = 0
            while not stop_spinner.wait(0.35):
                elapsed_now = int(time.monotonic() - t0)
                msg = f"{DIM}[thinking {frames[idx % 4]} {elapsed_now}s]{RESET}"
                sys.stdout.write(f"\r{BOLD}{GREEN}heretic>{RESET} {msg}  ")
                sys.stdout.flush()
                spinner_shown = True
                idx += 1

        spinner_thread = threading.Thread(target=_thinking_indicator, daemon=True)
        spinner_thread.start()

        try:
            opener = getattr(self, "_local_opener", None) or urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        finish_reason = str(choices[0]["finish_reason"])
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        if first_tok_s is None:
                            stop_spinner.set()
                            spinner_thread.join(timeout=0.5)
                            if spinner_shown:
                                sys.stdout.write(f"\r{BOLD}{GREEN}heretic>{RESET} " + " " * 26 + f"\r{BOLD}{GREEN}heretic>{RESET} ")
                            first_tok_s = round(time.monotonic() - t0, 2)
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                        chunks.append(piece)
                        token_chunks += 1
        except KeyboardInterrupt:
            stop_spinner.set()
            spinner_thread.join(timeout=0.5)
            interrupted = True
            sys.stdout.write(_c(YELLOW, "\n[generation interrupted]\n"))
            sys.stdout.flush()
        finally:
            stop_spinner.set()
            spinner_thread.join(timeout=0.5)

        elapsed = max(0.01, time.monotonic() - t0)
        if not interrupted:
            sys.stdout.write("\n")
            if finish_reason == "length":
                sys.stdout.write(_c(YELLOW, f"[reached --max-tokens ({max_tokens}) limit — type 'continue' for more]\n"))
            sys.stdout.flush()
        stats = {
            "elapsed_s": round(elapsed, 2),
            "first_token_s": first_tok_s,
            "stream_chunks": token_chunks,
            "approx_tok_per_s": round(token_chunks / elapsed, 2),
            "interrupted": interrupted,
            "finish_reason": finish_reason,
        }
        return "".join(chunks), stats

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        self.proc = None


def print_info(
    alias: str,
    model_cfg: dict[str, Any],
    assistant_cfg: dict[str, Any],
    server_bin: Path,
    env_info: dict[str, Any],
    guard: IsolationGuard,
    memory: DejaVuMemory,
    kb: ObsidianKnowledgeBase,
    rss_mb: float | None = None,
) -> None:
    gguf_path = Path(model_cfg["gguf_path"]).expanduser()
    size_gb = round(gguf_path.stat().st_size / (1024**3), 2) if gguf_path.exists() else 0.0
    print(_c(BOLD + CYAN, f"Heretic Local AI v{__version__} ({assistant_cfg.get('assistant_id', 'local')})"))
    print("Identity & Model:")
    print(f"  Assistant:         {assistant_cfg.get('assistant_name', 'Heretic Qwen')}")
    print(f"  Alias / Model ID:  {alias} / {model_cfg['id']}")
    print(f"  Display Name:      {model_cfg['display_name']}")
    print(f"  GGUF Path:         {gguf_path} ({size_gb} GiB)")
    print(f"  Quantization:      {model_cfg.get('quantization', 'Q4_K_M')}")
    print(f"  Method:            {model_cfg.get('heretic_method', 'Heretic MPOA LoRA merged')}")
    print(f"  Identity Charter:  {assistant_cfg.get('identity_file')}")
    print("Runtime & Local Environment:")
    print(f"  Backend:           llama.cpp ({server_bin})")
    print(f"  Context / Threads: {model_cfg.get('default_ctx_size', 4096)} tokens / {model_cfg.get('default_threads', 4)} CPU threads")
    if rss_mb is not None:
        print(f"  Live Backend RAM:  {rss_mb:.1f} MB")
    for line in format_environment_summary(env_info).splitlines():
        print(f"  {line}")
    print("Integrations & Policy:")
    print(f"  Obsidian Vault:    {kb.vault_path} [{kb.status_message}]")
    print(f"  DejaVu Memory:     project={memory.project} [{memory.status_message}]")
    print(f"  Security Policy:   {guard.policy_mode} (write-locked read-only roots, credential/key blocking)")


def print_memory_inspection(memory: DejaVuMemory) -> None:
    stats = memory.summary_stats()
    print(_c(BOLD + CYAN, "Heretic Local AI — DejaVu Persistent Memory Inspection"))
    print(f"  Status:            {stats['status']}")
    print(f"  CLI Binary:        {stats['cli_bin']} ({stats['cli_version']})")
    print(f"  Isolated Scope:    --project {stats['project_namespace']} --harness {stats['harness']}")
    print(f"  Total Memories:    {stats['total_memories']} (DejaVu-backed: {stats['dejavu_backed']}, fallback: {stats['local_fallback']})")
    cats = ", ".join(f"{k}={v}" for k, v in stats["by_category"].items())
    print(f"  By Category:       {cats}")

    open_tasks = stats["open_tasks"]
    print(f"\nOpen Tasks ({len(open_tasks)}):")
    if open_tasks:
        for t in open_tasks:
            print(f"  [#{t['id']}] {t['description']} (since {t['created_at'][:10]})")
    else:
        print("  (none)")

    recent = memory.recent_memories(limit=8)
    print(f"\nRecent Persistent Memories ({len(recent)} shown):")
    if recent:
        for m in recent:
            print(f"  - [{m.category.upper()}|{m.epistemic_status}] ({m.ts[:10]}) {m.text}")
    else:
        print("  (none recorded yet)")

    sessions = stats["recent_sessions"]
    print(f"\nRecent Sessions ({len(sessions)} shown):")
    if sessions:
        for s in reversed(sessions):
            topics = "; ".join(s.get("topics", [])[:2])
            print(f"  - {s['session_id']} ({s.get('ended_at', '')[:19]}Z, {s.get('turn_count', 0)} turns): {topics}")
    else:
        print("  (no prior completed sessions yet)")


def print_knowledge_inspection(kb: ObsidianKnowledgeBase) -> None:
    stats = kb.summary_stats()
    print(_c(BOLD + CYAN, "Heretic Local AI — Obsidian Knowledge Base Inspection"))
    print(f"  Status:            {stats['status']}")
    print(f"  Vault Path:        {stats['vault_path']}")
    reg_label = _c(GREEN, "REGISTERED") if stats["obsidian_registered"] else _c(YELLOW, "STANDALONE")
    print(f"  Obsidian App:      {reg_label} ({stats['obsidian_detail']})")
    print(f"  Total Indexed:     {stats['total_notes']} ({stats['primary_vault_notes']} writable vault + {stats['readonly_doc_notes']} read-only docs)")
    print(f"  Total [[Links]]:   {stats['total_wikilinks']}")
    print("\nIndexed Sources:")
    for src, cnt in stats.get("source_counts", {}).items():
        mode = "read/write" if src == "heretic-vault" else "read-only"
        print(f"  {src:<20} {cnt} note(s) [{mode}]")
    print("\nWritable Vault Notes by Folder:")
    for folder, count in stats["notes_by_folder"].items():
        print(f"  {folder:<20} {count} note(s)")
    print("\nRecent Vault Notes:")
    for rel in stats["recent_notes"]:
        note = kb.notes.get(rel)
        links = len(note.links) if note else 0
        blinks = len(note.backlinks) if note else 0
        print(f"  - {rel} (links={links}, backlinks={blinks})")


def run_diagnostics(
    model_cfg: dict[str, Any],
    assistant_cfg: dict[str, Any],
    server_bin: Path,
    env_info: dict[str, Any],
    guard: IsolationGuard,
    memory: DejaVuMemory,
    kb: ObsidianKnowledgeBase,
) -> int:
    print(_c(BOLD + CYAN, f"Heretic Local AI v{__version__} — System & Security Diagnostics"))
    checks: list[tuple[str, bool, str, bool]] = []

    gguf_path = Path(model_cfg["gguf_path"]).expanduser()
    gguf_ok = gguf_path.exists() and gguf_path.stat().st_size > 100 * 1024 * 1024
    checks.append(
        (
            "GGUF Model Artifact",
            gguf_ok,
            f"{gguf_path} ({gguf_path.stat().st_size / (1024**3):.2f} GiB)" if gguf_ok else f"MISSING: {gguf_path}",
            True,
        )
    )

    srv_ok = server_bin.exists() and os.access(server_bin, os.X_OK)
    checks.append(("llama-server Binary", srv_ok, str(server_bin), True))

    id_path = Path(assistant_cfg.get("identity_file", "")).expanduser()
    id_ok = id_path.exists() and id_path.stat().st_size > 50
    checks.append(("Permanent Identity Charter", id_ok, str(id_path), True))

    reg_ok, reg_msg = kb.check_obsidian_registration()
    checks.append(("Obsidian Knowledge Base", kb.available, f"{kb.vault_path} — {kb.status_message}", False))
    checks.append(("Obsidian App Registration", reg_ok, reg_msg, False))

    checks.append(("DejaVu Persistent Memory", memory.available, memory.status_message, False))
    if memory.cli_bin.exists():
        live_res = memory.live_cli_search("heretic", limit=2)
        checks.append(
            (
                "DejaVu Scoped CLI Query",
                bool(live_res.get("ok")),
                f"project={memory.project}, hits={live_res.get('total', 0)}, tier={live_res.get('tier', 'n/a')}"
                if live_res.get("ok")
                else f"degraded: {live_res.get('error', 'unknown')}",
                False,
            )
        )

    iso_report = guard.audit(assistant_cfg)
    for item in iso_report["checks"]:
        checks.append((f"Security: {item['name']}", item["ok"], item["detail"], True))

    ram_ok = env_info["ram_available_gb"] >= 4.0
    checks.append(
        (
            "System RAM Headroom",
            ram_ok,
            f"{env_info['ram_available_gb']} GiB available / {env_info['ram_total_gb']} GiB total",
            False,
        )
    )

    critical_failed = False
    for name, ok, detail, critical in checks:
        badge = _c(GREEN, "[PASS]") if ok else (_c(RED, "[FAIL]") if critical else _c(YELLOW, "[WARN]"))
        print(f"  {badge} {name:<36} {detail}")
        if not ok and critical:
            critical_failed = True

    verdict = _c(RED, "FAILED (critical blocker)") if critical_failed else _c(GREEN, "READY (operational)")
    print(f"\nOverall Health: {verdict}")
    return 1 if critical_failed else 0


def read_user_prompt(turn_num: int) -> str | None:
    prompt_prefix = _c(BOLD + CYAN, f"\n[{turn_num}] you> ")
    try:
        first = input(prompt_prefix)
    except EOFError:
        return None

    if sys.stdin.isatty():
        pasted_lines: list[str] = [first]
        while True:
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.08)
            except Exception:
                break
            if not ready:
                break
            nxt = sys.stdin.readline()
            if not nxt:
                break
            pasted_lines.append(nxt.rstrip("\r\n"))
        if len(pasted_lines) > 1:
            combined = "\n".join(pasted_lines).strip()
            if combined:
                print(_c(DIM, f"  [captured pasted multiline prompt: {len(pasted_lines)} lines]"))
            return combined

    stripped = first.strip()
    if stripped == '"""':
        print(_c(DIM, '  (multiline mode — finish with """ on its own line)'))
        lines: list[str] = []
        while True:
            try:
                ln = input(_c(DIM, "... "))
            except EOFError:
                break
            if ln.strip() == '"""':
                break
            lines.append(ln)
        return "\n".join(lines).strip()

    if first.endswith("\\"):
        lines = [first[:-1]]
        while True:
            try:
                ln = input(_c(DIM, "... "))
            except EOFError:
                break
            if ln.endswith("\\"):
                lines.append(ln[:-1])
            else:
                lines.append(ln)
                break
        return "\n".join(lines).strip()

    return stripped


def print_help() -> None:
    print(
        "Session Commands:\n"
        "  /info                              Identity, model, hardware & live RAM\n"
        "  /memory [query]                    List or search DejaVu persistent memories\n"
        "  /remember <fact>                   Save a verified fact/preference to DejaVu + Obsidian\n"
        "  /decide <decision>                 Record decision to DejaVu + Obsidian 03-Decisions/\n"
        "  /task <description>                Add an ongoing cross-session task\n"
        "  /tasks                             List active open tasks\n"
        "  /done <id>                         Mark task #<id> complete\n"
        "  /assume <hypothesis>               Record an UNVERIFIED assumption\n"
        "  /kb <query>                        Search Obsidian vault & read-only docs\n"
        "  /read <note>                       Read a note + its linked neighbors\n"
        "  /note <folder> <title> | <text>    Create/append Obsidian note\n"
        "  /diagnostics                       Run full health & security audit\n"
        "  /clear                             Clear temporary conversation history\n"
        "  /history                           Show active turns in temporary memory\n"
        "  /exit                              Save session continuity & exit cleanly\n"
        '  """                                Start/end manual multiline input (pastes auto-coalesce)\n'
        "  Ctrl+C                             Interrupt active generation without exiting"
    )


def cmd_list(registry: dict[str, Any]) -> int:
    models = registry.get("models", {})
    if not models:
        print("No Heretic models registered.")
        return 0
    print(_c(BOLD + CYAN, "Installed Heretic Local Models:"))
    print(f"{'ALIAS':<12} {'QUANT':<9} {'SIZE':<9} {'STATUS':<10} {'DISPLAY NAME'}")
    print("-" * 78)
    for alias, cfg in models.items():
        p = Path(cfg["gguf_path"]).expanduser()
        exists = p.exists()
        sz = f"{p.stat().st_size / (1024**3):.2f} GiB" if exists else "MISSING"
        st = "READY" if exists else "MISSING"
        print(f"{alias:<12} {cfg.get('quantization', 'Q4_K_M'):<9} {sz:<9} {st:<10} {cfg['display_name']}")
    return 0


def cmd_chat(alias: str, args: argparse.Namespace, registry: dict[str, Any], assistant_cfg: dict[str, Any]) -> int:
    models = registry.get("models", {})
    if alias not in models:
        print(_c(RED, f"Unknown model alias '{alias}'. Run `heretic list` to see installed models."), file=sys.stderr)
        return 2

    model_cfg = models[alias]
    server_bin = _resolve_server_bin(registry)
    threads = args.threads or int(model_cfg.get("default_threads", 4))
    ctx_size = args.ctx_size or int(model_cfg.get("default_ctx_size", 4096))

    guard = IsolationGuard(assistant_cfg)
    env_info = collect_environment(APP_HOME, model_cfg)
    memory = DejaVuMemory(assistant_cfg, guard)
    kb = ObsidianKnowledgeBase(assistant_cfg, guard)

    use_memory = not args.no_memory
    use_knowledge = not args.no_knowledge
    if use_memory:
        memory.connect()
    else:
        memory.status_message = "disabled (--no-memory)"
    if use_knowledge:
        kb.connect()
    else:
        kb.status_message = "disabled (--no-knowledge)"

    if args.info:
        print_info(alias, model_cfg, assistant_cfg, server_bin, env_info, guard, memory, kb)
        return 0
    if args.memory:
        print_memory_inspection(memory)
        return 0
    if args.knowledge:
        print_knowledge_inspection(kb)
        return 0
    if args.diagnostics:
        return run_diagnostics(model_cfg, assistant_cfg, server_bin, env_info, guard, memory, kb)

    iso_check = guard.audit(assistant_cfg)
    if not iso_check["all_passed"]:
        print(_c(RED, "CRITICAL: Security isolation guard check failed. Refusing to start."), file=sys.stderr)
        return 1

    ctx_builder = ContextBuilder(
        assistant_cfg,
        env_info,
        memory,
        kb,
        use_memory=use_memory,
        use_knowledge=use_knowledge,
    )
    base_system_prompt = ctx_builder.build_base_system_prompt(override_system=args.system)
    runtime = LocalLlamaRuntime(model_cfg, server_bin, threads=threads, ctx_size=ctx_size)

    if not args.prompt:
        print(_c(BOLD + CYAN, f"HERETIC LOCAL AI v{__version__} — {model_cfg['display_name']}"))
        print(
            _c(
                DIM,
                f"Host: {env_info['hostname']} ({env_info['cpu_physical_cores']}C/{env_info['cpu_logical_threads']}T CPU-only, "
                f"{env_info['ram_available_gb']}/{env_info['ram_total_gb']} GiB RAM) | Policy: {guard.policy_mode}",
            )
        )
        obs_badge = _c(GREEN, kb.status_message) if kb.available else _c(YELLOW, kb.status_message)
        mem_badge = _c(GREEN, memory.status_message) if memory.available else _c(YELLOW, memory.status_message)
        print(f"  Obsidian: {obs_badge}")
        print(f"  DejaVu:   {mem_badge}")
        open_tasks = memory.open_tasks() if use_memory else []
        if open_tasks:
            print(_c(DIM, f"  Continuity: {len(open_tasks)} open task(s) active (run /tasks to review)"))
        print(_c(DIM, f"Starting local inference engine ({threads} threads, ctx={ctx_size})..."), end=" ", flush=True)

    try:
        runtime.start()
    except Exception as exc:
        print(_c(RED, f"\nFailed to start runtime: {exc}"), file=sys.stderr)
        return 1

    session_id = f"hq-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    user_turns_log: list[str] = []
    captured_memories_log: list[str] = []
    notes_written_log: list[str] = []

    try:
        if not args.prompt:
            rss = runtime.rss_mb()
            rss_str = f"{rss:.0f} MB RAM" if rss is not None else "RAM n/a"
            print(_c(GREEN, f"ready in {runtime.startup_s}s ({rss_str})"))
            mode_str = "stateless (--no-history)" if args.no_history else "multi-turn + persistent continuity"
            print(_c(DIM, f"Session {session_id}: {mode_str} | Commands: /help, /memory, /kb, /remember, /exit"))

        if args.prompt:
            messages, meta = ctx_builder.assemble_messages(
                base_system_prompt,
                [],
                args.prompt,
                include_history=False,
            )
            _reply, stats = runtime.stream_chat(messages, temperature=args.temperature, max_tokens=args.max_tokens)
            if args.stats:
                rss = runtime.rss_mb()
                print(
                    _c(
                        DIM,
                        f"[stats: {stats['approx_tok_per_s']} tok/s, ttft={stats['first_token_s']}s, "
                        f"elapsed={stats['elapsed_s']}s, ram={rss} MB, "
                        f"retrieved: {meta['memories_used']} mem / {meta['notes_used']} notes, ~{meta['prompt_est_tokens']} prompt tok]",
                    ),
                    file=sys.stderr,
                )
            return 0

        history_turns: list[dict[str, str]] = []
        turn = 1
        while True:
            try:
                user_text = read_user_prompt(turn)
            except KeyboardInterrupt:
                print(_c(YELLOW, "\n(Use /exit or Ctrl+D to quit, or continue typing.)"))
                continue

            if user_text is None:
                print(_c(DIM, "\nExiting Heretic session."))
                break
            if not user_text:
                continue

            low = user_text.lower()
            if low in {"/exit", "/quit", "exit", "quit"}:
                print(_c(DIM, "Exiting Heretic session."))
                break
            if low == "/help":
                print_help()
                continue
            if low == "/clear":
                history_turns = []
                turn = 1
                print(_c(GREEN, "Temporary conversation history cleared (persistent memory & vault preserved)."))
                continue
            if low == "/history":
                print(_c(DIM, f"Active turns in temporary session memory: {len(history_turns) // 2}"))
                continue
            if low == "/info":
                print_info(alias, model_cfg, assistant_cfg, server_bin, env_info, guard, memory, kb, rss_mb=runtime.rss_mb())
                continue
            if low == "/diagnostics":
                run_diagnostics(model_cfg, assistant_cfg, server_bin, env_info, guard, memory, kb)
                continue
            if low == "/tasks":
                tasks = memory.open_tasks()
                if not tasks:
                    print(_c(DIM, "No open tasks."))
                else:
                    for t in tasks:
                        print(f"  [#{t['id']}] {t['description']} (created {t['created_at'][:10]})")
                continue
            if low.startswith("/task "):
                desc = user_text[6:].strip()
                try:
                    t = memory.add_task(desc)
                    captured_memories_log.append(f"task #{t['id']}: {desc}")
                    print(_c(GREEN, f"Saved persistent task #{t['id']}: {t['description']}"))
                except Exception as exc:
                    print(_c(RED, f"Could not save task: {exc}"))
                continue
            if low.startswith("/done "):
                arg = user_text[6:].strip().lstrip("#")
                try:
                    tid = int(arg)
                    done = memory.complete_task(tid)
                    if done:
                        print(_c(GREEN, f"Completed task #{tid}: {done['description']}"))
                    else:
                        print(_c(YELLOW, f"Task #{tid} not found."))
                except ValueError:
                    print(_c(YELLOW, "Usage: /done <task_id>"))
                continue
            if low == "/memory" or low.startswith("/memory "):
                q = user_text[7:].strip()
                if not q:
                    print_memory_inspection(memory)
                else:
                    hits = memory.retrieve_relevant(q, limit=8, include_core_operator=False)
                    if not hits:
                        print(_c(DIM, f"No memories matched '{q}'."))
                    else:
                        for m in hits:
                            print(f"  - [{m.category.upper()}|{m.epistemic_status}] ({m.ts[:10]}) {m.text}")
                continue
            if low.startswith("/remember "):
                fact = user_text[10:].strip()
                try:
                    rec, _in_deja, note = memory.remember(fact, category="operator")
                    captured_memories_log.append(fact)
                    if kb.available:
                        kb.update_operator_profile(fact)
                    print(_c(GREEN, f"Remembered [{rec.category}]: {rec.text} ({note})"))
                except Exception as exc:
                    print(_c(RED, f"Memory rejected: {exc}"))
                continue
            if low.startswith("/decide "):
                decision = user_text[8:].strip()
                try:
                    rec, _in_deja, note = memory.remember(decision, category="decision")
                    captured_memories_log.append(f"decision: {decision}")
                    if kb.available:
                        p = kb.create_or_append_note(
                            "decision",
                            f"Decision {datetime.now(timezone.utc).strftime('%Y-%m-%d')} {decision[:40]}",
                            decision,
                            epistemic_status="verified",
                            links=["03-Decisions/README", "HOME"],
                        )
                        notes_written_log.append(str(p.relative_to(kb.vault_path)))
                    print(_c(GREEN, f"Decision recorded: {rec.text} ({note})"))
                except Exception as exc:
                    print(_c(RED, f"Could not record decision: {exc}"))
                continue
            if low.startswith("/assume "):
                hyp = user_text[8:].strip()
                try:
                    rec, _in_deja, note = memory.remember(hyp, category="assumption")
                    captured_memories_log.append(f"assumption: {hyp}")
                    if kb.available:
                        p = kb.create_or_append_note(
                            "assumption",
                            f"Assumption {datetime.now(timezone.utc).strftime('%Y-%m-%d')} {hyp[:40]}",
                            f"**Status:** UNVERIFIED ASSUMPTION\n\n{hyp}",
                            epistemic_status="unverified",
                            links=["05-Assumptions/README", "HOME"],
                        )
                        notes_written_log.append(str(p.relative_to(kb.vault_path)))
                    print(_c(YELLOW, f"Recorded UNVERIFIED assumption: {rec.text} ({note})"))
                except Exception as exc:
                    print(_c(RED, f"Could not record assumption: {exc}"))
                continue
            if low == "/kb" or low.startswith("/kb "):
                q = user_text[3:].strip()
                if not q:
                    print_knowledge_inspection(kb)
                else:
                    hits = kb.search(q, limit=5)
                    if not hits:
                        print(_c(DIM, f"No notes matched '{q}'."))
                    else:
                        for sc, note in hits:
                            links = f" | links: {', '.join(note.links[:4])}" if note.links else ""
                            print(f"  - [{sc:.2f}] {note.rel_path} — {note.title}{links}")
                continue
            if low.startswith("/read "):
                ref = user_text[6:].strip()
                note = kb.resolve_note(ref)
                if not note:
                    print(_c(YELLOW, f"Note not found: {ref}"))
                else:
                    print(_c(BOLD + CYAN, f"--- {note.rel_path} ({note.frontmatter.get('epistemic_status', 'verified')}) ---"))
                    print(note.body[:1600])
                    if note.links:
                        print(_c(DIM, f"Outgoing links: {', '.join(note.links)}"))
                    if note.backlinks:
                        print(_c(DIM, f"Backlinks:      {', '.join(note.backlinks)}"))
                continue
            if low.startswith("/note "):
                rest = user_text[6:].strip()
                if "|" not in rest or " " not in rest.split("|", 1)[0].strip():
                    print(_c(YELLOW, "Usage: /note <research|knowledge|decision|assumption> <Title> | <Content>"))
                    continue
                head, content = rest.split("|", 1)
                folder_key, title = head.strip().split(" ", 1)
                ep_status = "unverified" if folder_key.lower().startswith("assum") else "verified"
                try:
                    p = kb.create_or_append_note(
                        folder_key,
                        title.strip(),
                        content.strip(),
                        epistemic_status=ep_status,
                        links=["HOME"],
                    )
                    rel = str(p.relative_to(kb.vault_path))
                    notes_written_log.append(rel)
                    print(_c(GREEN, f"Obsidian note saved: {rel}"))
                except Exception as exc:
                    print(_c(RED, f"Could not write note: {exc}"))
                continue

            user_turns_log.append(user_text)

            if use_memory:
                for cap_cat, cap_text in memory.detect_explicit_captures(user_text):
                    try:
                        if cap_cat == "task":
                            t = memory.add_task(cap_text)
                            captured_memories_log.append(f"task #{t['id']}: {cap_text}")
                            print(_c(DIM, f"  [memory saved -> task #{t['id']}: {cap_text}]"))
                        else:
                            rec, _in_deja, _note = memory.remember(cap_text, category=cap_cat)
                            captured_memories_log.append(f"{cap_cat}: {cap_text}")
                            if cap_cat == "operator" and kb.available:
                                kb.update_operator_profile(cap_text)
                            print(_c(DIM, f"  [memory saved -> {cap_cat}: {rec.text}]"))
                    except (IsolationViolationError, PermissionError, Exception) as exc:
                        print(_c(YELLOW, f"  [memory skipped: {exc}]"))

            messages, meta = ctx_builder.assemble_messages(
                base_system_prompt,
                history_turns,
                user_text,
                include_history=not args.no_history,
            )

            sys.stdout.write(_c(BOLD + GREEN, "heretic> "))
            sys.stdout.flush()
            reply, stats = runtime.stream_chat(
                messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            if not args.no_history and reply:
                history_turns.append({"role": "user", "content": user_text})
                history_turns.append({"role": "assistant", "content": reply})

            if args.stats:
                print(
                    _c(
                        DIM,
                        f"[{stats['approx_tok_per_s']} tok/s | ttft {stats['first_token_s']}s | "
                        f"ctx ~{meta['prompt_est_tokens']} tok | mem={meta['memories_used']} notes={meta['notes_used']}]",
                    )
                )
            turn += 1
        return 0
    finally:
        if not args.prompt and use_memory and user_turns_log:
            try:
                summary = memory.record_session_summary(
                    session_id=session_id,
                    started_at=started_at,
                    cwd=env_info["cwd"],
                    user_turns=user_turns_log,
                    captured_memories=captured_memories_log,
                    notes_written=notes_written_log,
                )
                if summary and use_knowledge and kb.available:
                    topics_md = "\n".join(f"- {t}" for t in summary["topics"])
                    mems_md = "\n".join(f"- {m}" for m in summary["memories_saved"]) or "- *(none)*"
                    kb.create_or_append_note(
                        "session",
                        f"Session {session_id}",
                        (
                            f"- **Started:** {started_at}\n"
                            f"- **Ended:** {summary['ended_at']}\n"
                            f"- **Working Directory:** `{env_info['cwd']}`\n"
                            f"- **Turns:** {summary['turn_count']}\n\n"
                            f"## User Topics\n{topics_md}\n\n"
                            f"## Curated Memories Saved\n{mems_md}"
                        ),
                        epistemic_status="verified",
                        links=["06-Sessions/README", "HOME"],
                        append_if_exists=False,
                    )
            except Exception:
                pass
        runtime.stop()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="heretic",
        description="Heretic Qwen Abliterated 7B — Local memory-enabled CLI AI assistant.",
    )
    p.add_argument("--version", action="version", version=f"heretic-local-ai {__version__}")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("list", help="Show installed Heretic local models.")

    chat_p = sub.add_parser("qwen", help="Start interactive chat with Heretic Qwen 2.5 Coder 7B.")
    chat_p.add_argument("--info", action="store_true", help="Display identity, model, hardware & environment.")
    chat_p.add_argument("--memory", action="store_true", help="Inspect DejaVu persistent memory integration.")
    chat_p.add_argument("--knowledge", action="store_true", help="Inspect Obsidian vault knowledge integration.")
    chat_p.add_argument("--diagnostics", action="store_true", help="Check all integrations, runtime health & security guardrails.")
    chat_p.add_argument("--no-history", action="store_true", help="Disable temporary multi-turn conversation history.")
    chat_p.add_argument("--no-memory", action="store_true", help="Disable DejaVu persistent memory for this run.")
    chat_p.add_argument("--no-knowledge", action="store_true", help="Disable Obsidian vault retrieval for this run.")
    chat_p.add_argument("--prompt", default=None, help="Run a single non-interactive streamed prompt and exit.")
    chat_p.add_argument("--system", default=None, help="Override the system prompt.")
    chat_p.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature (default: 0.3).")
    chat_p.add_argument("--max-tokens", type=int, default=2048, help="Maximum tokens per reply (default: 2048).")
    chat_p.add_argument("--threads", type=int, default=None, help="Override CPU thread count.")
    chat_p.add_argument("--ctx-size", type=int, default=None, help="Override context window size.")
    chat_p.add_argument("--stats", action="store_true", help="Print generation speed, RAM & retrieval stats.")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    try:
        registry = load_json_file(MODELS_CONFIG_PATH, "Heretic model registry")
        if args.command == "list":
            sys.exit(cmd_list(registry))
        assistant_cfg = load_json_file(ASSISTANT_CONFIG_PATH, "Heretic assistant configuration")
        sys.exit(cmd_chat(args.command, args, registry, assistant_cfg))
    except Exception as exc:
        print(_c(RED, f"heretic error: {exc}"), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
