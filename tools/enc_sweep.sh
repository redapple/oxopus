#!/usr/bin/env bash
# Encoder parity sweep against libopus (plain C): see tools/enc_sweep.py.
#   tools/enc_sweep.sh quick | full | api | bw | audio | audio-api | audio-music | rates | silk | silk-st | hybrid | trans | one IN CH BR CX MS [cbr|vbr|cvbr] | robust [--long]
#   options: --scalar --both --sample N --secs S --jobs N --no-cache --seed K
# Builds oxopus once, makes sure the references exist, then runs the sweep in parallel.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cargo build --release --manifest-path "$ROOT/Cargo.toml" --bins --features devtools 2>&1 | tail -1
[ -x "$ROOT/references/bin/enc_ref" ] || "$ROOT/tools/setup_references.sh"
exec python3 -I "$ROOT/tools/enc_sweep.py" "$@"
