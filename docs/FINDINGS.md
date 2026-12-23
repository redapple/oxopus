# Findings in libopus

Differences between libopus's SIMD code and its own C code that turned up while matching its packets. Checked on
2026-12-24 against v1.6.1 and `main` at `02ba31e`. Nothing here has been reported yet.

| | Where | Effect | Upstream state |
|---|---|---|---|
| 1 | NEON SILK quantiser | sums wrap where C saturates; one overflow is undefined behaviour | in 1.6.1 and `main`; no report found |
| 2 | NEON warped autocorrelation, fixed-point build | energy comes out negative on -32768 input | in 1.6.1 and `main`; no report found |
| 3 | CMake, fixed point on arm64 | does not link | known: [xiph/opus#281](https://github.com/xiph/opus/issues/281) |
| 4 | AVX2 SILK quantiser | rounding differs from C near the `int32` limit | in 1.6.1, changed on `main` |

1 and 2 are caught by libopus's own self-check: a build with `--enable-check-asm --enable-assertions` runs the C version next
to the SIMD one and aborts when they differ. The programs and patches are in [`docs/upstream/`](upstream). The runs were
under qemu-aarch64 with GCC 13. Both patches apply to v1.6.1 and to `main`.

## 1. `silk_NSQ_del_dec_neon` overflows where the C version saturates

**Report text**

> `silk_NSQ_del_dec_neon()` and `silk_NSQ_del_dec_c()` give different output on loud tones at high bitrates.
>
> With `--enable-check-asm --enable-assertions` on arm64, encoding a 997 Hz sine at half scale (8 kHz mono, complexity 10, maximum
> bitrate, `OPUS_APPLICATION_RESTRICTED_SILK`) aborts at packet 59:
>
> ```
> Fatal (internal) error in silk/arm/NSQ_del_dec_neon_intr.c, line 451: assertion failed: !memcmp( &NSQ_c, NSQ, sizeof( NSQ_c ) )
> ```
>
> The C code uses `silk_ADD_SAT32`/`silk_SUB_SAT32` in four places where the NEON code does not saturate:
>
> | | C | NEON |
> |---|---|---|
> | `n_AR_Q14 + n_LF_Q14` | saturates | `vaddq_s32`, wraps |
> | `tmp2 - tmp1` (prediction less feedback) | saturates | `vsubq_s32`, wraps |
> | `sLF_AR_shp_Q14 - n_LF_Q14` (both candidates) | saturates | `vsubq_s32`, wraps |
> | `shp_lag_ptr[ 0 ] + shp_lag_ptr[ -2 ]` | saturates | `silk_ADD32`, signed overflow |
>
> The last one is undefined behaviour. clang 18 computes it in 64 bits, so the result is neither wrapped nor saturated and can
> depend on the compiler.
>
> The attached patch makes all four match the C code. The self-check then passes on the reproducer and on the other tones I tried.

Files: `nsq_neon_repro.c`, `nsq_neon_saturation.patch`.

**Notes**
- 3 or 4 delayed-decision states only (complexity 6 and up); with fewer, the NEON function calls the C one.
- Of 120 sines (20 frequencies, peak 1.0 and 0.5, narrowband from 8 and 48 kHz input and mediumband), 8 trip the check at maximum bitrate: 600, 997 and 1200 Hz, all
  narrowband. With the patch, none do. For the reproducer, 24, 40 and 64 kb/s pass; 128 kb/s and above fail.
- Seen here as different packets, not as audible damage: nobody has listened to or measured the decoded output.
- Tim Terriberry doubted in 2019 that a saturating add is right for the `shp_lag_ptr` sum, against multiplying the terms out
  ([list post](http://lists.xiph.org/pipermail/opus/2019-September/004390.html), read only as a search excerpt). The C code
  saturates today, so the patch follows it.
- oxopus: stock arm64 mode copies clang's behaviour (`nsq::neon_overflow`). If upstream takes the patch, that switch goes when
  the reference version moves.

## 2. `silk_warped_autocorrelation_FIX_neon` loses 2^32 on pairs of -32768

**Report text**

> In fixed-point builds, `silk_warped_autocorrelation_FIX_neon()` computes the zero-lag term with `vmull_s16` followed by `vmlal_s16`,
> adding two squares in 32 bits. When both samples are -32768 the sum is 2^31 and wraps to -2^31.
>
> For 240 samples of -32768 (order 24, warping 0) the function returns a negative energy:
>
> | input | `corr[0]`, scale in C | `corr[0]`, scale in NEON |
> |---|---|---|
> | all -32767 | 503285760, 9 | 503285760, 9 |
> | all -32768 | 503316480, 9 | -62914560, 12 |
>
> It is reachable through the public API. A full-scale 50 Hz square wave (16 kHz mono, 24 kb/s, complexity 10) aborts an arm64 build
> made with `--enable-fixed-point --enable-check-asm --enable-assertions`:
>
> ```
> Fatal (internal) error in silk/fixed/arm/warped_autocorrelation_FIX_neon_intr.c, line 261: assertion failed: !memcmp( corr_c, corr, sizeof( corr_c[ 0 ] ) * ( order + 1 ) )
> ```
>
> The attached patch widens each product to 64 bits on its own (`vpadalq_s32`), and the self-check passes.

Files: `warped_autocorrelation_repro.c`, `warped_autocorrelation_neon.patch`.

**Notes**
- The two samples have to be 4 apart, both exactly -32768, so it takes clipped or full-scale input.
- oxopus: its own NEON kernel (`silk/enc/fix/neon.rs`) already widens each square.

## 3. Fixed point on arm64 does not link with CMake (known)

`cmake -DOPUS_FIXED_POINT=ON` on arm64 ends in `undefined reference to celt_pitch_xcorr_neon`: CMake defines
`OPUS_ARM_MAY_HAVE_NEON`, which declares that function, but it exists only in the 32-bit
`celt/arm/celt_pitch_xcorr_arm.s`. Reported in 2023 as #281; still so at `02ba31e`. The autotools build links. Our
fixed-point reference with SIMD (`build-opus-fix-stock`, CMake) cannot be built on arm64 for the same reason.

## 4. `NSQ_del_dec_avx2` rounding (changed upstream)

In 1.6.1, `silk_sar_round_32` adds half and then shifts, which overflows near the `int32` limit where C's `silk_RSHIFT_ROUND` does not. `main`
uses the C form in every place. The 64-bit rounding of the output samples (`silk_sar_round_smulww`) stays, on purpose according to its
comment. Nothing to report. Stock x86 mode copies the 1.6.1 roundings, so it has to change when the reference version moves.

## Not ready to report

- **Fixed-point gains next to near silence.** opus1's documentation describes a gain that is too large in a subframe next to a near-silent
  one, heard as a low-frequency burst. The fast preset on arm64 carries opus1's correction
  ([FIXED_SILK_PLAN.md](FIXED_SILK_PLAN.md)). There is no reproducer against libopus itself yet.
