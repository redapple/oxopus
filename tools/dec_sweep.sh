#!/usr/bin/env bash
# Decoder parity sweep against plain-C libopus: see tools/dec_sweep.py.
#   tools/dec_sweep.sh [--sample N] [--secs S] [--jobs N] [--seed K]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cargo build --release --manifest-path "$ROOT/Cargo.toml" --features devtools --bin decode 2>&1 | tail -1
[ -x "$ROOT/references/bin/refdec" ] || "$ROOT/tools/setup_references.sh"
exec python3 -I "$ROOT/tools/dec_sweep.py" "$@"
