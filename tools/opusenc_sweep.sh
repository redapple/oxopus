#!/bin/sh
# oxenc vs opusenc file comparison (Phase 7). See tools/opusenc_sweep.py.
#   tools/opusenc_sweep.sh [quick|full] [-j N] [--items a,b] [--keep]
set -e
cd "$(dirname "$0")/.."
[ -x references/bin/opusenc ] || { echo "references/bin/opusenc missing: run tools/setup_references.sh" >&2; exit 1; }
cargo build --release --bin oxenc >/dev/null 2>&1 || cargo build --release --bin oxenc
exec python3 tools/opusenc_sweep.py "$@"
