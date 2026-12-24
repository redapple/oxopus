//! Platform and libopus-build specific kernels: CPU feature detection, libm as libopus compiles
//! it, the decoder's fast mode, and the stock x86-64 / arm64 float kernels. The MDCT kernels live with the
//! MDCT, in `celt/mdct/`.

pub(crate) mod bound;
pub(crate) mod cpu;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod fast;
#[cfg(target_arch = "aarch64")]
pub(crate) mod fast_neon;
pub(crate) mod mathops;
pub(crate) mod scratch;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod stock;
pub(crate) mod stock_arm;
pub(crate) mod stock_x86;
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]
pub(crate) mod v4;
