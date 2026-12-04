#!/bin/bash
# Regenerates src/silk_tables.rs from a libopus source tree (default: the
# pinned clone made by tools/setup_references.sh).
set -e
cd "$(dirname "$0")/.."
SRC=${1:-references/opus}
gcc -O0 -w -DUSE_ALLOCA -I $SRC/silk -I $SRC/celt -I $SRC/include -I $SRC -I $SRC/silk/float \
  -DOPUS_BUILD tools/gen_silk_tables.c $SRC/silk/tables_*.c $SRC/silk/pitch_est_tables.c \
  $SRC/silk/table_LSF_cos.c $SRC/silk/resampler_rom.c -o /tmp/gen_silk
/tmp/gen_silk > src/silk_tables.rs
