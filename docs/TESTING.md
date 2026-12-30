# Testing and references

How oxopus is checked against libopus, how to set up the reference builds and
the test corpus, and what CI runs. The headline summary is in the
[README](../README.md).

## Checking against libopus

`cargo test --release` checks bit-exactness (FNV-1a of the f32 output,
hashes taken from plain-C libopus) on the Ogg and `.pkts` fixtures in
`tests/data/` (CELT, SILK, hybrid, mono and stereo, FEC and mode switches),
fast mode against exact mode (> 120 dB SNR), and that malformed input returns
errors instead of panicking.

For other files, `tools/setup_references.sh` clones libopus (pinned, built as
plain C) into the gitignored `references/` and builds the C harnesses into
`references/bin`. Then:

```
tools/ogg2pkts.py in.opus in.pkts                     # Ogg -> length-prefixed packets
references/bin/refdec in.pkts ref.f32                 # libopus output
cargo run --release --bin decode -- --raw in.pkts out.f32
cmp out.f32 ref.f32                                   # must be identical
references/bin/snr out.f32 ref.f32                    # or an SNR report
```

`tools/compare.sh in.pkts` times oxopus, FFmpeg (if its dev headers are
installed), libopus and the other Rust decoders and checks their accuracy
(see "Versus other pure-Rust decoders").

`dump file.opus packets.bin` prints one line per frame and writes
length-prefixed packets. The instrumented libopus harness prints the same
format with `OPUS_DUMP=1`; the outputs must be byte-identical.

## References and corpus

```
tools/setup_references.sh                   # ~2 min first time, ~2 s after
tools/fetch_corpus.sh
```

**Manual step:** the EBU SQAM music set cannot be fetched by script (tech.ebu.ch
returns 403). Download "SQAM FLAC" (`TECH3253_SQAM_FLAC.zip`, 167 MB) from
<https://tech.ebu.ch/publications/sqamcd> and save it as
`corpus/dl/TECH3253_SQAM_FLAC.zip` (or set `OXOPUS_SQAM_ZIP`) before running
`fetch_corpus.sh`. Without it the corpus has speech and synthetic signals only.

`setup_references.sh` builds into `references/bin`, all against one plain-C
libopus 1.6.1 (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`):
`refdec`, `enc_ref`, `enc_bench`, `opusenc`/`opusdec` (opus-tools 0.2,
libopusenc 0.3, opusfile 0.12, libogg 1.3.5 from sha256-pinned tarballs;
`opusenc --version` must say libopus 1.6.1) and `enc_ref_trace`, a libopus
with `tools/libopus-trace.patch` that prints intermediate encoder and
analysis values when `OPUS_DBG` is set. To find where an encoder diverges:

```
OPUS_DBG=1 references/bin/enc_ref_trace in.f32 /dev/null 2 64000 10 20 cvbr 2> c.trace
# build first: cargo build --release --features devtools --bin encdbg
OXOPUS_DBG=1 CH=2 CX=10 VBR=cvbr target/release/encdbg in.f32 0 0 o.pkts 960 64000 2> r.trace
tools/trace_cmp.py c.trace r.trace          # first differing tag/frame/element
```

## Encoder sweeps

```
tools/enc_sweep.sh quick            # 432 configs, ~10 s
tools/enc_sweep.sh full             # 75k configs: all corpus items x c0-c10 x 2.5/5/10/20 ms
                                    #   x 10 bitrates (12-510 kb/s) x CBR/VBR/CVBR x mono/stereo
tools/enc_sweep.sh quick --both     # SIMD, then OXOPUS_NO_SIMD=1
tools/enc_sweep.sh one in.f32 2 64000 10 20 cvbr
tools/enc_sweep.sh robust [--long]  # bad_* inputs (and an 11 h stream): no panic, sizes in bounds, decodable
tools/dec_sweep.sh                 # decoder vs refdec, every mode and frame size, SIMD and scalar
tools/opusenc_sweep.sh quick|full  # oxenc vs opusenc, whole files (full: 1800 files, ~10 min)
```

### Fixed-point SILK analysis (`set_silk_fixed`)

```
tools/enc_sweep.sh silk-fix --ref fix [--quick]   # SILK layer vs libopus OPUS_FIXED_POINT, 5760 configs (~2.5 min)
tools/enc_sweep.sh silk-fix --ref flt [--quick]   # same harness vs the float build (checks the harness)
tools/enc_sweep.sh silk-fix --ref stock [--quick] # C vs C: fixed build with its SIMD vs plain C
tools/silk_unit.sh --fix [NAME...]                # per function (tools/silk_unit_fix.c), 650 checks
```

`setup_references.sh` builds libopus fixed-point twice (`build-opus-fix`, plain C;
`build-opus-fix-stock`, CMake defaults) and `tools/silk_ref.c` against both and
the float build. The NEON kernels run under qemu on an x86 box
(`apt install qemu-user gcc-aarch64-linux-gnu`, `rustup target add
aarch64-unknown-linux-gnu`, build `silkunit` for that target):
`OXOPUS_SILKUNIT="qemu-aarch64 -L /usr/aarch64-linux-gnu target/aarch64-unknown-linux-gnu/release/silkunit" tools/silk_unit.sh --fix`,
and `OXOPUS_SILKUNIT=<that binary> OXOPUS_SWEEP_EMU="qemu-aarch64 -L /usr/aarch64-linux-gnu"
tools/enc_sweep.sh silk-fix --ref fix` (only oxopus runs under qemu). Kernel
timings: `.github/workflows/silk-fix-bench.yml` (`silkunit fix_bench` and
`tools/silk_fix_bench.c`, x86-64 and arm64 runners).

`oxopus encpkts` and `references/bin/enc_ref` take the same arguments and write
the same `.pkts` format; the sweep runs both in parallel and compares bytes. A
failure prints the config, the first differing packet and byte, and the
`enc_ref_trace` / `encdbg` / `trace_cmp.py` commands to localise it; libopus
packets are cached in `corpus/refcache`.

`fetch_corpus.sh` fills the gitignored `corpus/`: `orig/*.wav` (6 LibriSpeech
utterances, a 12 min speech concatenation, 10 EBU SQAM music items, at most 60 s
each), `f32/*_m|_s.f32` (48 kHz mono and stereo, converted with ffmpeg) and
`syn/*.f32` (`tools/gen_signals.py`: silence, DC, full-scale square, clipping,
noise, sweep, impulses, denormals, L/R edge cases, and `bad_*` NaN/Inf inputs
for robustness checks only). `OXOPUS_MUSIC_DIR=dir` adds your own tracks. SQAM is "not for
commercial use", so nothing from `corpus/` is committed. `tools/corpus.sha256`
pins the LibriSpeech archive and every `orig/*.wav`.

## Continuous integration and platforms

`.github/workflows/ci.yml` runs on every PR: clippy (`-D warnings`), `cargo test
--release` with and without `OXOPUS_NO_SIMD=1` on Linux x86-64, `cargo test` on
Linux arm64 (scalar paths on real hardware), `cargo check` for aarch64, the
quick encoder sweep against libopus (synthetic inputs), the quick SILK-layer
sweeps (`silk-fix --ref flt|stock|fix --quick`), and `cargo test` on
Windows; macOS (Apple silicon) has its own workflow (`macos.yml`: pushes to `main`, weekly, and by hand), kept
apart from `ci.yml` because GitHub's macOS runners are sometimes unavailable and
would turn the main result red.

**libm:** the decoder and encoder call the platform `exp`/`log`/`cos` (via
`arch/mathops.rs`). As of 2026-12-03 all fixtures (decoded-sample hashes against
libopus, encoded packets against `enc_ref`) pass unchanged on glibc (Linux
x86-64 and arm64), macOS and Windows, so no correctly-rounded replacements are
needed for these tests. The fixtures cover a small set of streams; the 75k
config sweep is run on Linux only.

### RFC 8251 conformance vectors

`tests/rfc8251.rs` decodes `testvector01` to `12` (`.bit` plus the reference
`.dec`), checks the final range of every packet against the stream and the
16-bit output against the reference to within one LSB (the reference is the
fixed-point decoder; oxopus is bit-exact with float libopus, which differs
from it by at most one LSB). The test skips itself unless `OXOPUS_RFC_VECTORS`
points at the directory; `tools/fetch_rfc_vectors.sh [dir]` downloads the
archive and checks its SHA-256. CI runs it on x86-64 and arm64, with SIMD and
with `OXOPUS_NO_SIMD=1`.

### arm64 and Android

NEON kernels are checked by the same scalar-versus-SIMD unit tests and the
bit-exactness fixtures on an arm64 runner. For encoder packets on arm64,
compare against libopus built for arm64 as plain C with
`-DOPUS_DISABLE_INTRINSICS=ON -DCMAKE_C_FLAGS=-ffp-contract=off`: clang fuses
multiply-adds on arm64 by default, which changes libopus's float results and
which oxopus never does. The Android benchmark app (`android/` on the
`android-bench` branch) builds libopus, FFmpeg and oxopus for arm64 and
compares encode and decode times on a phone; see [BENCHMARKS.md](BENCHMARKS.md).

## FLAC input (`oxenc`)

`tools/setup_references.sh` builds `opusenc` with `--without-flac`. To check FLAC input against the real
thing, build opus-tools 0.2 (git tag `v0.2`, after libogg 1.3.5, the plain-C libopus and libopusenc 0.3 of
the script) with libFLAC: give `./configure` a `flac.pc` (or `FLAC_CFLAGS`/`FLAC_LIBS`) and `LIBS=-lm`. On
2026-12-12 `oxenc` and that `opusenc` wrote identical pages (all but the OpusTags page) for the three
`tests/data/flac_*.flac` fixtures and two real 44.1 kHz stereo tracks at 48 and 128 kbps.

## MP4 output (`oxenc`, `oxopus::container::mp4`)

`tests/mp4.rs` checks the boxes against the Ogg input. Checked by hand on 2026-12-13 against players:
GStreamer 1.24 (`decodebin`) decodes the Ogg file, the flat MP4 and the fragmented MP4 of a 480123-sample
input to identical samples. On the fragmented file it gives one sample more for some
lengths (those 2 mod 3 among the ten tried), probably nanosecond rounding; the flat file is exact. FFmpeg 6.1.1 trims the pre-skip but not the end padding (up to one frame more),
and after a seek in a fragmented file is off by the pre-skip; its own muxer's files behave the same.
Not checked: Apple players, browsers (MSE), and a validator such as MP4Box.

## Tags

Checked by hand on 2026-12-13 against opusenc 0.2 (distro build): for tagged FLAC inputs (text, ReplayGain
variants, JPEG/PNG/GIF pictures up to 600 KB, command-line tags and discard options) the OpusTags comment
list, apart from `ENCODER`/`ENCODER_OPTIONS`, and the OpusHead gain are identical. One deliberate
difference: an unreadable `REPLAYGAIN_TRACK_GAIN` is skipped (opusenc takes it as 0).

## Speed benchmarks on GitHub runners

`arm-bench.yml` (arm64) and `x86-bench.yml` (x86-64) are run by hand, not on PRs. Both time
ref `b` against ref `a`, libopus and opus1, for the encoder and the decoder:

```bash
gh workflow run arm-bench.yml --ref BRANCH -f b=BRANCH -f a=main                  # timing, enc + dec
gh workflow run arm-bench.yml --ref BRANCH -f b=BRANCH -f what=dec -f profile=dec # decoder only, with perf profiles
```

`what` (`both`, `enc`, `dec`) selects what is timed; `profile` (`none`, `enc`, `dec`, `both`;
default `none`) adds the slow perf profiles. `what` does not limit the profiles. The packet
identity checks always run.

Besides music (128k, 64k) and speech (24k, 12k), the packet checks, `perf stat` and the timing cover three 15 s
clips that `tools/bench_clips.py` cuts from the music: `silence`, `fade` (a fade-out) and `quiet` (60 dB
down), at 128k. Dense clips hid that digital silence cost as much to encode as music (HISTORY.md, 2026-12-30).
The profiles keep to the first four.

## arm64 gate

`.github/workflows/arm-gate.yml` runs the release sweeps on arm64 hardware: Actions -> `arm-gate` -> "Run workflow", or a push
to `ci/arm-gate` to try a change to the workflow. Encoder: `full` (CELT only), `api`, `bw`, `audio`, `audio-api`, `rates`, `silk`,
`silk-st`, `hybrid` and `trans`, in exact mode against plain-C libopus and in stock mode against clang's default build; the SILK
layer alone (`silk-fix`, the fast preset's analysis); `robust`. Decoder: `dec_sweep.sh`. `sample` limits each job to that many
configs. The corpus is private and this repository is not, so `tools/ci_corpus.py` cuts stand-ins from the two clips of the
"bench corpus (CI only)" draft release, and no audio, packet or decoded file goes into a cache or an artifact.

The whole gate takes about 12 minutes. Run 51461185552 (2026-12-23, with the fix of #174): decoder 4.29 GB, exact mode 255,036
configs and stock mode as many, no difference. The first run (51445211681) had 36 failures in stock mode, all SILK: overflows in
libopus's NEON quantiser that we did not copy ([FINDINGS.md](FINDINGS.md), 1).
