#!/usr/bin/env bash
set -euo pipefail

# One-line / local installer for Heretic Qwen Abliterated 7B Local CLI Assistant
# Installs into ~/.local/share/heretic-assistant and ~/.local/bin/heretic (no root needed).
#
# Remote 1-line install:
#   curl -fsSL https://raw.githubusercontent.com/Dexmond-Technologies/heretic-qwen-abliterated-7b/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/Dexmond-Technologies/heretic-qwen-abliterated-7b/main/install.sh | bash -s -- --download-model

APP_HOME="${HERETIC_ASSISTANT_HOME:-$HOME/.local/share/heretic-assistant}"
BIN_DIR="${HERETIC_BIN_DIR:-$HOME/.local/bin}"
VAULT_DIR="${HERETIC_VAULT_DIR:-$HOME/Documents/Heretic-Qwen-Vault}"
REPO_URL="${HERETIC_REPO_URL:-https://github.com/Dexmond-Technologies/heretic-qwen-abliterated-7b.git}"
REPO_REF="${HERETIC_REF:-main}"
DOWNLOAD_MODEL=0

for arg in "$@"; do
  case "$arg" in
    --download-model) DOWNLOAD_MODEL=1 ;;
    -h|--help)
      echo "Usage: install.sh [--download-model]"
      echo "  --download-model   Also download & SHA-256 verify the 4.36 GiB clean base Q4_K_M GGUF from GitHub Releases."
      echo ""
      echo "Environment overrides:"
      echo "  HERETIC_ASSISTANT_HOME  Install directory (default: ~/.local/share/heretic-assistant)"
      echo "  HERETIC_BIN_DIR         Launcher directory (default: ~/.local/bin)"
      echo "  HERETIC_VAULT_DIR       Obsidian vault path (default: ~/Documents/Heretic-Qwen-Vault)"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --help)" >&2
      exit 2
      ;;
  esac
done

command -v python3 >/dev/null 2>&1 || { echo "Error: python3 (>= 3.10) is required." >&2; exit 1; }

# Detect whether running inside a local checkout or piped via curl | bash
TMP_CLONE=""
cleanup() {
  if [ -n "$TMP_CLONE" ] && [ -d "$TMP_CLONE" ]; then
    rm -rf "$TMP_CLONE"
  fi
}
trap cleanup EXIT

SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/heretic_cli.py" ] && [ -d "$SCRIPT_DIR/heretic_core" ]; then
  REPO_DIR="$SCRIPT_DIR"
else
  command -v git >/dev/null 2>&1 || { echo "Error: git is required for remote one-line installation." >&2; exit 1; }
  TMP_CLONE="$(mktemp -d)"
  echo "Fetching heretic-qwen-abliterated-7b (${REPO_REF})..."
  git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$TMP_CLONE"
  REPO_DIR="$TMP_CLONE"
fi

echo "Installing Heretic Qwen Local AI Assistant..."
echo "  App Home:  $APP_HOME"
echo "  Launcher:  $BIN_DIR/heretic"
echo "  Vault:     $VAULT_DIR"

mkdir -p "$APP_HOME"/{config,heretic_core,models,runtime,state,tools} "$BIN_DIR"
mkdir -p "$VAULT_DIR"/{.obsidian,00-Identity,01-Operator,02-Knowledge,03-Decisions,04-Research,05-Assumptions,06-Sessions}

cp -r "$REPO_DIR/heretic_core/." "$APP_HOME/heretic_core/"
cp "$REPO_DIR/heretic_cli.py" "$APP_HOME/heretic_cli.py"
cp "$REPO_DIR/tools/merge_heretic_lora.py" "$APP_HOME/tools/merge_heretic_lora.py"
cp "$REPO_DIR/tools/download_model.sh" "$APP_HOME/tools/download_model.sh"
chmod +x "$APP_HOME/heretic_cli.py" "$APP_HOME/tools/merge_heretic_lora.py" "$APP_HOME/tools/download_model.sh"

# Non-destructive config initialization
if [ ! -f "$APP_HOME/config/models.json" ]; then
  cp "$REPO_DIR/config/models.example.json" "$APP_HOME/config/models.json"
  echo "  Created $APP_HOME/config/models.json (point gguf_path to your Q4_K_M GGUF)"
fi
if [ ! -f "$APP_HOME/config/assistant.json" ]; then
  cp "$REPO_DIR/config/assistant.example.json" "$APP_HOME/config/assistant.json"
  echo "  Created $APP_HOME/config/assistant.json"
fi
if [ ! -f "$APP_HOME/config/identity.md" ]; then
  cp "$REPO_DIR/config/identity.example.md" "$APP_HOME/config/identity.md"
  echo "  Created $APP_HOME/config/identity.md"
fi

# Non-destructive Obsidian vault scaffold
if [ ! -f "$VAULT_DIR/HOME.md" ]; then
  cat > "$VAULT_DIR/HOME.md" <<'EOF'
---
category: index
epistemic_status: permanent
tags: [home, moc, heretic-qwen]
---
# Heretic Qwen — Local Knowledge Vault

- [[00-Identity/README|Identity & Boundaries]]
- [[01-Operator/OPERATOR_PROFILE|Operator Profile]]
- [[02-Knowledge/README|Verified Knowledge]]
- [[03-Decisions/README|Confirmed Decisions]]
- [[04-Research/README|Research Notes]]
- [[05-Assumptions/README|Unverified Assumptions]]
- [[06-Sessions/README|Session Archive]]
EOF
fi

if [ ! -f "$VAULT_DIR/01-Operator/OPERATOR_PROFILE.md" ]; then
  cat > "$VAULT_DIR/01-Operator/OPERATOR_PROFILE.md" <<'EOF'
---
category: operator
epistemic_status: user-provided
tags: [operator, preferences]
---
# Operator Profile

- *No personal preferences recorded yet. Use `/remember` or tell Heretic Qwen your preferences during chat.*
EOF
fi

CLI_QUOTED="$(printf '%q' "$APP_HOME/heretic_cli.py")"
cat > "$BIN_DIR/heretic" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec python3 $CLI_QUOTED "\$@"
EOF
chmod +x "$BIN_DIR/heretic"

if [ "$DOWNLOAD_MODEL" -eq 1 ]; then
  echo ""
  "$APP_HOME/tools/download_model.sh"
fi

echo ""
echo "Installation complete!"
echo "Next steps:"
echo "  1. Ensure $BIN_DIR is in your PATH."
echo "  2. Build llama.cpp (llama-server) or install it on PATH."
if [ "$DOWNLOAD_MODEL" -eq 0 ]; then
  echo "  3. Download the clean base GGUF weights (4.36 GiB, SHA-256 verified):"
  echo "     $APP_HOME/tools/download_model.sh"
fi
echo "  4. Verify with: heretic qwen --diagnostics"
echo "  5. Start chatting: heretic qwen"
