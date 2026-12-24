//! Four `f32` lanes with the instructions both baselines have (NEON, SSE2), for the loops whose
//! results are only used through a bound (`bound.rs`): [`V4::add_mul`] is fused on aarch64 and
//! two roundings on x86-64.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
type Reg = float32x4_t;
#[cfg(target_arch = "x86_64")]
type Reg = __m128;

#[derive(Clone, Copy)]
pub(crate) struct V4(Reg);

/// The expression for the architecture.
macro_rules! arch {
    ($neon:expr, $sse:expr) => {{
        // SAFETY: baseline instructions; the loads and stores take references to four floats.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            $neon
        }
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            $sse
        }
    }};
}

impl V4 {
    #[inline(always)]
    pub(crate) fn splat(a: f32) -> Self {
        V4(arch!(vdupq_n_f32(a), _mm_set1_ps(a)))
    }
    #[inline(always)]
    pub(crate) fn load(a: &[f32; 4]) -> Self {
        V4(arch!(vld1q_f32(a.as_ptr()), _mm_loadu_ps(a.as_ptr())))
    }
    #[inline(always)]
    pub(crate) fn store(self, a: &mut [f32; 4]) {
        arch!(vst1q_f32(a.as_mut_ptr(), self.0), _mm_storeu_ps(a.as_mut_ptr(), self.0))
    }
    #[inline(always)]
    pub(crate) fn add(self, b: Self) -> Self {
        V4(arch!(vaddq_f32(self.0, b.0), _mm_add_ps(self.0, b.0)))
    }
    #[inline(always)]
    pub(crate) fn sub(self, b: Self) -> Self {
        V4(arch!(vsubq_f32(self.0, b.0), _mm_sub_ps(self.0, b.0)))
    }
    /// `self + a * b`.
    #[inline(always)]
    pub(crate) fn add_mul(self, a: Self, b: Self) -> Self {
        V4(arch!(vfmaq_f32(self.0, a.0, b.0), _mm_add_ps(self.0, _mm_mul_ps(a.0, b.0))))
    }
    #[inline(always)]
    pub(crate) fn abs(self) -> Self {
        V4(arch!(vabsq_f32(self.0), _mm_andnot_ps(_mm_set1_ps(-0.0), self.0)))
    }
    /// The larger one; either where one is NaN.
    #[inline(always)]
    pub(crate) fn max(self, b: Self) -> Self {
        V4(arch!(vmaxq_f32(self.0, b.0), _mm_max_ps(self.0, b.0)))
    }
    /// Even and odd elements of `self` followed by `b`.
    #[inline(always)]
    pub(crate) fn unzip(self, b: Self) -> [Self; 2] {
        [
            V4(arch!(vuzp1q_f32(self.0, b.0), _mm_shuffle_ps::<0b10_00_10_00>(self.0, b.0))),
            V4(arch!(vuzp2q_f32(self.0, b.0), _mm_shuffle_ps::<0b11_01_11_01>(self.0, b.0))),
        ]
    }
    #[inline(always)]
    pub(crate) fn to_array(self) -> [f32; 4] {
        let mut a = [0.0; 4];
        self.store(&mut a);
        a
    }
    /// The sums of the elements of both.
    #[inline(always)]
    pub(crate) fn sums(self, b: Self) -> [f32; 2] {
        let [even, odd] = self.unzip(b);
        let s = even.add(odd).to_array(); // two of `self`, two of `b`
        [s[0] + s[1], s[2] + s[3]]
    }
}
