#!/bin/sh
# Serve Huddle against the fake llama.cpp binaries, for driving the web UI in a
# browser. No model, no GPU: the fake llama-server answers every chat with a
# fixed streamed reply. Run from the repository root:
#
#   scripts/ui-smoke/serve-fake.sh [port]      (default 8765; Ctrl-C to stop)
#
# Everything it writes (a tiny synthetic GGUF, config, accounts database) goes
# in a fresh temporary directory, so every run starts with no accounts.
set -eu

port="${1:-8765}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT INT TERM
mkdir -p "$work/models" "$work/state"

cd "$repo"
uv run --locked python -c "
from pathlib import Path
from tests.fakes.gguf_builder import write_gguf
write_gguf(Path('$work/models/tiny.gguf'), n_layers=12, n_embd=256)
"
cat >"$work/huddle.yaml" <<EOF
node: {name: ui-smoke, state_dir: "$work/state"}
binaries:
  llama_server: "$repo/tests/fakes/fake_llama_server.py"
  rpc_server: "$repo/tests/fakes/fake_rpc_server.py"
models: {dir: "$work/models", default: tiny.gguf}
backend: {port: $((port + 10000))}
rpc: {port: $((port + 10001))}
api: {host: 127.0.0.1, port: $port}
accounts: {db: "$work/huddle.db"}
discovery: {enabled: false}
EOF
uv run --locked huddle serve --config "$work/huddle.yaml"
