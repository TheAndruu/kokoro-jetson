#!/bin/bash
# Download the official Kokoro model and convert it into weights/ (or the folder given).
# PyTorch is only needed here, so it goes in a temporary environment that is removed afterwards.
set -euo pipefail
REV=f3ff3571791e39611d31c381e3a41a3af07b4987
SHA=496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4
out=$(realpath -m "${1:-$(dirname "$0")/../weights}"); here=$(realpath "$(dirname "$0")")
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
python3 -m venv "$tmp/env"
"$tmp/env/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$tmp/env/bin/pip" install -q numpy huggingface_hub
"$tmp/env/bin/hf" download hexgrad/Kokoro-82M --revision "$REV" --local-dir "$tmp/model" >/dev/null
echo "$SHA  $tmp/model/kokoro-v1_0.pth" | sha256sum -c --quiet
mkdir -p "$out"
"$tmp/env/bin/python" "$here/convert.py" "$tmp/model" "$out"
n=$(find "$out/voices" -name '*.npy' | wc -l); [ "$n" -eq 54 ] || { echo "expected 54 voices in $out/voices, found $n" >&2; exit 1; }
echo "weights ready in $out"
