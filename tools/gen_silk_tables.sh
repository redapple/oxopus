#!/bin/bash
# Regenerates src/silk_tables.rs from a libopus source tree (default: ../work/opus-src).
set -e
SRC=${1:-/home/claude/work/opus-src}
cd "$(dirname "$0")/.."
gcc -O0 -w -DHAVE_CONFIG_H -I $SRC/build -I $SRC/silk -I $SRC/celt -I $SRC/include -I $SRC -I $SRC/silk/float \
  -DOPUS_BUILD tools/gen_silk_tables.c $SRC/silk/tables_*.c $SRC/silk/pitch_est_tables.c \
  $SRC/silk/table_LSF_cos.c $SRC/silk/resampler_rom.c -o /tmp/gen_silk
/tmp/gen_silk > src/silk_tables.rs
