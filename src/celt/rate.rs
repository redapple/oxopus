//! Bit allocation (`celt/rate.c`, decoder side).

use crate::celt::modes::{ALLOC_VECTORS, CACHE_BITS, CACHE_CAPS, CACHE_INDEX, LOGN};
use crate::rangecoder::dec::RangeDecoder;
use crate::celt::tables::*;

/// Entropy-coder side of the allocation: the decoder reads the skip /
/// intensity / dual-stereo symbols, the encoder decides and writes them.
pub trait AllocIo {
    /// Skip decision for band `j` (`true` = stop skipping, keep the band).
    fn skip(&mut self, j: usize, coded_bands: usize, start: usize, band_bits: i32, band_width: i32, lm: i32) -> bool;
    fn intensity(&mut self, intensity: &mut i32, coded_bands: usize, start: usize);
    fn dual_stereo(&mut self, dual_stereo: &mut bool);
    /// Encoder input values (ignored when decoding).
    fn intensity_in(&self) -> i32 {
        0
    }
    fn dual_stereo_in(&self) -> bool {
        false
    }
}

impl AllocIo for RangeDecoder<'_> {
    #[inline]
    fn skip(&mut self, _: usize, _: usize, _: usize, _: i32, _: i32, _: i32) -> bool {
        self.bit_logp(1)
    }
    #[inline]
    fn intensity(&mut self, intensity: &mut i32, coded_bands: usize, start: usize) {
        *intensity = start as i32 + self.uint((coded_bands + 1 - start) as u32) as i32;
    }
    #[inline]
    fn dual_stereo(&mut self, dual_stereo: &mut bool) {
        *dual_stereo = self.bit_logp(1);
    }
}

const ALLOC_STEPS: i32 = 6;
#[cfg(test)]
const LOG_MAX_PSEUDO: i32 = 6;

pub fn init_caps(cap: &mut [i32; NB_EBANDS], lm: usize, c: usize) {
    for i in 0..NB_EBANDS {
        let n = (eb(i + 1) - eb(i)) << lm;
        cap[i] = ((CACHE_CAPS[NB_EBANDS * (2 * lm + c - 1) + i] as i32 + 64) * c as i32 * n) >> 2;
    }
}

#[inline]
pub fn get_pulses(i: i32) -> i32 {
    if i < 8 {
        i
    } else {
        (8 + (i & 7)) << ((i >> 3) - 1)
    }
}

#[inline]
fn cache_for(band: usize, lm: i32) -> &'static [u8] {
    let idx = CACHE_INDEX[((lm + 1) as usize) * NB_EBANDS + band] as usize;
    &CACHE_BITS[idx..]
}

/// The pulse count for `bits` of one band at `lm` (libopus `bits2pulses`): the cache row holds
/// the cost of 1..=len pulses, increasing; libopus bisects it, keeping `lo`/`hi` around the first
/// entry `>= bits - 1` and returning the nearer one. Here the same boundary comes from a 4-way
/// search of three levels (three independent loads each, so the dependent chain is three loads
/// instead of six), then the same final choice.
pub fn bits2pulses(band: usize, lm: i32, bits: i32) -> i32 {
    let cache = cache_for(band, lm);
    let len = cache[0] as i32;
    let bits = bits - 1;
    // `cnt` = number of entries 1..=len below `bits`: a prefix, as the row increases
    let below = |i: i32| (i <= len && (cache[i.min(len) as usize] as i32) < bits) as i32;
    debug_assert!(len < 64);
    let mut cnt = 16 * (below(16) + below(32) + below(48));
    cnt += 4 * (below(cnt + 4) + below(cnt + 8) + below(cnt + 12));
    cnt += below(cnt + 1) + below(cnt + 2) + below(cnt + 3);
    if cnt >= len {
        return len;
    }
    let lo_bits = if cnt == 0 { -1 } else { cache[cnt as usize] as i32 };
    if bits - lo_bits <= cache[cnt as usize + 1] as i32 - bits {
        cnt
    } else {
        cnt + 1
    }
}

#[inline]
pub fn pulses2bits(band: usize, lm: i32, pulses: i32) -> i32 {
    if pulses == 0 {
        0
    } else {
        cache_for(band, lm)[pulses as usize] as i32 + 1
    }
}

/// Largest pulse count reachable for a band split at `lm` (`cache[cache[0]]`).
#[inline]
pub fn max_cache_bits(band: usize, lm: i32) -> i32 {
    let c = cache_for(band, lm);
    c[c[0] as usize] as i32
}

pub struct Allocation {
    pub coded_bands: usize,
    pub intensity: i32,
    pub dual_stereo: bool,
    pub balance: i32,
    pub pulses: [i32; NB_EBANDS],
    pub fine_quant: [i32; NB_EBANDS],
    pub fine_priority: [i32; NB_EBANDS],
}

#[allow(clippy::too_many_arguments)]
fn interp_bits2pulses(
    start: usize,
    end: usize,
    skip_start: usize,
    bits1: &[i32; NB_EBANDS],
    bits2: &[i32; NB_EBANDS],
    thresh: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    mut total: i32,
    skip_rsv: i32,
    mut intensity_rsv: i32,
    mut dual_stereo_rsv: i32,
    c: i32,
    lm: i32,
    dec: &mut impl AllocIo,
    a: &mut Allocation,
) {
    let alloc_floor = c << BITRES;
    let stereo = (c > 1) as i32;
    let log_m = lm << BITRES;
    let mut lo = 0i32;
    let mut hi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let bits = &mut a.pulses;
    let ebits = &mut a.fine_quant;
    let fine_priority = &mut a.fine_priority;
    let mut psum = 0i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((lo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }
    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = eb(coded_bands) - eb(start);
        let percoeff = (left as u32 / span as u32) as i32;
        left -= span * percoeff;
        let rem = (left - (eb(j) - eb(start))).max(0);
        let band_width = eb(coded_bands) - eb(j);
        let mut band_bits = bits[j] + percoeff * band_width + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            if dec.skip(j, coded_bands, start, band_bits, band_width, lm) {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start] as i32;
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }
    if intensity_rsv > 0 {
        dec.intensity(&mut a.intensity, coded_bands, start);
    } else {
        a.intensity = 0;
    }
    if a.intensity <= start as i32 {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        dec.dual_stereo(&mut a.dual_stereo);
    } else {
        a.dual_stereo = false;
    }

    let mut left = total - psum;
    let span = eb(coded_bands) - eb(start);
    let percoeff = (left as u32 / span as u32) as i32;
    left -= span * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * (eb(j + 1) - eb(j));
    }
    for j in start..coded_bands {
        let tmp = left.min(eb(j + 1) - eb(j));
        bits[j] += tmp;
        left -= tmp;
    }
    let mut balance = 0i32;
    let mut j = start;
    while j < coded_bands {
        let n0 = eb(j + 1) - eb(j);
        let n = n0 << lm;
        let bit = bits[j] + balance;
        let mut excess;
        if n > 1 {
            excess = (bit - cap[j]).max(0);
            bits[j] = bit - excess;
            let den = c * n + (c == 2 && n > 2 && !a.dual_stereo && (j as i32) < a.intensity) as i32;
            let nclogn = den * (LOGN[j] as i32 + log_m);
            let mut offset = (nclogn >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nclogn >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nclogn >> 3;
            }
            ebits[j] = (bits[j] + offset + (den << (BITRES - 1))).max(0);
            ebits[j] = ((ebits[j] as u32 / den as u32) as i32) >> BITRES;
            if c * ebits[j] > (bits[j] >> BITRES) {
                ebits[j] = bits[j] >> stereo >> BITRES;
            }
            ebits[j] = ebits[j].min(MAX_FINE_BITS);
            fine_priority[j] = (ebits[j] * (den << BITRES) >= bits[j] + offset) as i32;
            bits[j] -= (c * ebits[j]) << BITRES;
        } else {
            excess = (bit - (c << BITRES)).max(0);
            bits[j] = bit - excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }
        if excess > 0 {
            let extra_fine = (excess >> (stereo + BITRES)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * c) << BITRES;
            fine_priority[j] = (extra_bits >= excess - balance) as i32;
            excess -= extra_bits;
        }
        balance = excess;
        j += 1;
    }
    a.balance = balance;
    while j < end {
        ebits[j] = bits[j] >> stereo >> BITRES;
        bits[j] = 0;
        fine_priority[j] = (ebits[j] < 1) as i32;
        j += 1;
    }
    a.coded_bands = coded_bands;
}

#[allow(clippy::too_many_arguments)]
pub fn compute_allocation(
    start: usize,
    end: usize,
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    total: i32,
    c: usize,
    lm: usize,
    dec: &mut impl AllocIo,
) -> Allocation {
    let c = c as i32;
    let lmi = lm as i32;
    let mut total = total.max(0);
    let mut skip_start = start;
    let skip_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
    total -= skip_rsv;
    let mut intensity_rsv = 0;
    let mut dual_stereo_rsv = 0;
    if c == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start] as i32;
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
            total -= dual_stereo_rsv;
        }
    }
    let mut bits1 = [0i32; NB_EBANDS];
    let mut bits2 = [0i32; NB_EBANDS];
    let mut thresh = [0i32; NB_EBANDS];
    let mut trim_offset = [0i32; NB_EBANDS];
    for j in start..end {
        let w = eb(j + 1) - eb(j);
        thresh[j] = (c << BITRES).max(((3 * w) << lmi << BITRES) >> 4);
        trim_offset[j] = (c * w * (alloc_trim - 5 - lmi) * (end as i32 - j as i32 - 1) * (1 << (lmi + BITRES))) >> 6;
        if w << lmi == 1 {
            trim_offset[j] -= c << BITRES;
        }
    }
    let len = NB_EBANDS;
    let mut lo = 1i32;
    let mut hi = NB_ALLOC_VECTORS as i32 - 1;
    loop {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n = eb(j + 1) - eb(j);
            let mut bitsj = (c * n * ALLOC_VECTORS[mid as usize * len + j] as i32) << lmi >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= c << BITRES {
                psum += c << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
        if lo > hi {
            break;
        }
    }
    hi = lo;
    lo -= 1;
    for j in start..end {
        let n = eb(j + 1) - eb(j);
        let mut bits1j = (c * n * ALLOC_VECTORS[lo as usize * len + j] as i32) << lmi >> 2;
        let mut bits2j = if hi >= NB_ALLOC_VECTORS as i32 {
            cap[j]
        } else {
            (c * n * ALLOC_VECTORS[hi as usize * len + j] as i32) << lmi >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j]).max(0);
        }
        if lo > 0 {
            bits1j += offsets[j];
        }
        bits2j += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j] = bits1j;
        bits2[j] = bits2j;
    }
    let mut a = Allocation {
        coded_bands: 0,
        intensity: dec.intensity_in(),
        dual_stereo: dec.dual_stereo_in(),
        balance: 0,
        pulses: [0; NB_EBANDS],
        fine_quant: [0; NB_EBANDS],
        fine_priority: [0; NB_EBANDS],
    };
    interp_bits2pulses(
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        skip_rsv,
        intensity_rsv,
        dual_stereo_rsv,
        c,
        lmi,
        dec,
        &mut a,
    );
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// libopus's bisection, as this file had it before the 4-way search.
    fn bits2pulses_bisect(band: usize, lm: i32, mut bits: i32) -> i32 {
        let cache = cache_for(band, lm);
        let (mut lo, mut hi) = (0i32, cache[0] as i32);
        bits -= 1;
        for _ in 0..LOG_MAX_PSEUDO {
            let mid = (lo + hi + 1) >> 1;
            let ge = cache[mid as usize] as i32 >= bits;
            hi = if ge { mid } else { hi };
            lo = if ge { lo } else { mid };
        }
        let lo_bits = if lo == 0 { -1 } else { cache[lo as usize] as i32 };
        if bits - lo_bits <= cache[hi as usize] as i32 - bits {
            lo
        } else {
            hi
        }
    }

    #[test]
    fn bits2pulses_matches_bisection() {
        for band in 0..NB_EBANDS {
            for lm in -1..=3 {
                if (CACHE_INDEX[((lm + 1) as usize) * NB_EBANDS + band] as i32) < 0 {
                    continue; // no cache row for this band size
                }
                for bits in -4..=600 {
                    assert_eq!(
                        bits2pulses(band, lm, bits),
                        bits2pulses_bisect(band, lm, bits),
                        "band {band} lm {lm} bits {bits}"
                    );
                }
            }
        }
    }
}
