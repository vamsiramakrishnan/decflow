#!/bin/sh
# curl -fsSL https://raw.githubusercontent.com/vamsiramakrishnan/decflow/main/setup.sh | sh
set -eu
repo=https://github.com/vamsiramakrishnan/decflow
dir="${DECFLOW_INSTALL_DIR:-$HOME/.local/bin}"

case "$(uname -sm)" in
  "Linux x86_64") target=x86_64-unknown-linux-gnu ;;
  "Linux aarch64") target=aarch64-unknown-linux-gnu ;;
  "Darwin x86_64") target=x86_64-apple-darwin ;;
  "Darwin arm64") target=aarch64-apple-darwin ;;
  *) target=none ;;
esac

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
for file in "decflow-$target" "decflow-$target.sha256"; do
  curl -fsSLO "$repo/releases/latest/download/$file" || {
    echo "No ready-made decflow for $(uname -sm). Build it with: cargo install --git $repo decflow-cli" >&2
    exit 1
  }
done
if command -v sha256sum >/dev/null; then sha256sum -c "decflow-$target.sha256"; else shasum -a 256 -c "decflow-$target.sha256"; fi >&2

mkdir -p "$dir"
install -m 755 "decflow-$target" "$dir/decflow"
version=$("$dir/decflow" --version)
echo "Installed $version in $dir"
case ":$PATH:" in *":$dir:"*) ;; *) echo "Add it to your PATH: export PATH=\"$dir:\$PATH\"" ;; esac
