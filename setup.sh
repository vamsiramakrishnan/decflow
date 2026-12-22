#!/usr/bin/env bash
set -euo pipefail

# Install decflow into ~/.local/bin (override with DECFLOW_INSTALL_DIR).
INSTALL_DIR="${DECFLOW_INSTALL_DIR:-$HOME/.local/bin}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$INSTALL_DIR"

if [[ -f "$SCRIPT_DIR/target/release/decflow" ]]; then
  BIN="$SCRIPT_DIR/target/release/decflow"
elif command -v cargo >/dev/null 2>&1 && [[ -f "$SCRIPT_DIR/Cargo.toml" ]]; then
  echo "Building release binary via cargo..."
  (cd "$SCRIPT_DIR" && cargo build --release --bin decflow)
  BIN="$SCRIPT_DIR/target/release/decflow"
else
  echo "Error: build decflow first with 'cargo build --release --bin decflow'." >&2
  exit 1
fi

install -m 0755 "$BIN" "$INSTALL_DIR/decflow"
echo "Installed decflow -> $INSTALL_DIR/decflow"
"$INSTALL_DIR/decflow" status --json
