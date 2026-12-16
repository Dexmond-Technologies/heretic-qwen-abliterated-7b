#!/usr/bin/env bash
set -euo pipefail

# Downloads the clean base Heretic-processed Qwen 2.5 Coder 7B Q4_K_M GGUF
# (4.36 GiB, zero proprietary data) from GitHub Releases in 3 verified parts,
# reassembles the GGUF, and verifies its exact SHA-256 checksum.

REPO="${HERETIC_GITHUB_REPO:-Dexmond-Technologies/heretic-qwen-abliterated-7b}"
TAG="${HERETIC_RELEASE_TAG:-v1.0.1}"
if [[ ! "$REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || [[ "$REPO" == *".."* ]]; then
  echo "ERROR: Invalid HERETIC_GITHUB_REPO: $REPO" >&2
  exit 1
fi
if [[ ! "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]] || [[ "$TAG" == *".."* ]]; then
  echo "ERROR: Invalid HERETIC_RELEASE_TAG: $TAG" >&2
  exit 1
fi
APP_HOME="${HERETIC_ASSISTANT_HOME:-$HOME/.local/share/heretic-assistant}"
MODEL_DIR="$APP_HOME/models"
FINAL_FILE="qwen25-coder-7b-heretic-q4_k_m.gguf"
EXPECTED_SHA="61045ad95e885e2a66ef2b7114971eb6e1174c2eb4edff19341e5ce9641939b4"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
PARTS=("${FINAL_FILE}.part.aa" "${FINAL_FILE}.part.ab" "${FINAL_FILE}.part.ac")

mkdir -p "$MODEL_DIR"
TMP_DIR="$(mktemp -d "$MODEL_DIR/.download-tmp.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ -f "$MODEL_DIR/$FINAL_FILE" ]; then
  echo "Found existing $MODEL_DIR/$FINAL_FILE — verifying SHA-256..."
  CUR_SHA="$(sha256sum "$MODEL_DIR/$FINAL_FILE" | awk '{print $1}')"
  if [ "$CUR_SHA" = "$EXPECTED_SHA" ]; then
    echo "Verified OK ($CUR_SHA). Nothing to download."
    exit 0
  fi
  echo "Existing file checksum mismatch ($CUR_SHA). Re-downloading clean weights..."
fi

echo "Downloading clean base Heretic Qwen 2.5 Coder 7B (Q4_K_M, 4.36 GiB) from ${REPO} (${TAG})..."
curl --proto '=https' --tlsv1.2 -fL --retry 3 --retry-delay 2 -o "$TMP_DIR/SHA256SUMS.txt" "${BASE_URL}/SHA256SUMS.txt"

for part in "${PARTS[@]}"; do
  echo "  -> Fetching ${part}..."
  curl --proto '=https' --tlsv1.2 -fL -C - --retry 5 --retry-delay 3 --progress-bar \
    -o "$TMP_DIR/$part" "${BASE_URL}/${part}"
done

echo "Verifying split chunk checksums..."
(
  cd "$TMP_DIR"
  grep '\.part\.' SHA256SUMS.txt | sha256sum -c -
)

echo "Reassembling $FINAL_FILE..."
cat "$TMP_DIR/${FINAL_FILE}.part.aa" \
    "$TMP_DIR/${FINAL_FILE}.part.ab" \
    "$TMP_DIR/${FINAL_FILE}.part.ac" > "$TMP_DIR/$FINAL_FILE"

echo "Verifying final GGUF SHA-256..."
ACTUAL_SHA="$(sha256sum "$TMP_DIR/$FINAL_FILE" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "ERROR: SHA-256 mismatch! Expected $EXPECTED_SHA, got $ACTUAL_SHA" >&2
  exit 1
fi

mv "$TMP_DIR/$FINAL_FILE" "$MODEL_DIR/$FINAL_FILE"
rm -rf "$TMP_DIR"

echo ""
echo "Verified and installed clean base model:"
echo "  Path:    $MODEL_DIR/$FINAL_FILE"
echo "  SHA-256: $ACTUAL_SHA"
echo "Run \`heretic qwen --diagnostics\` or \`heretic qwen\` to start!"
