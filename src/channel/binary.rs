//! Deterministic binary channel log-likelihood mappings (`L = ln(P(0) / P(1))`).

use crate::llr::Llr;
use crate::math;

/// BI-AWGN channel LLR for BPSK modulation (`0 → +1`, `1 → -1`).
///
/// Computes `2 * received / noise_variance` in `f64` to avoid spurious
/// intermediate overflow on small variances.
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and strictly positive.
#[inline]
#[must_use]
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn awgn_llr(received: f32, noise_variance: f32) -> f32 {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "noise variance must be finite and positive"
    );
    (2.0 * f64::from(received) / f64::from(noise_variance)) as f32
}

/// Bulk BI-AWGN channel LLR conversion into caller-owned `out`.
///
/// # Panics
///
/// Panics when `received.len() != out.len()` or `noise_variance` is invalid.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn awgn_llr_into(received: &[f32], noise_variance: f32, out: &mut [f32]) {
    assert_eq!(
        received.len(),
        out.len(),
        "awgn_llr_into: input and output lengths differ"
    );
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "noise variance must be finite and positive"
    );
    let factor = 2.0 / f64::from(noise_variance);
    for (&y, dst) in received.iter().zip(out) {
        *dst = (f64::from(y) * factor) as f32;
    }
}

/// Coherent real-amplitude faded BI-AWGN channel LLR (`y = gain * s + n`, `0 → +1`, `1 → -1`).
///
/// Computes `2 * gain * received / noise_variance` in `f64`. At `gain == 1.0`,
/// output is bit-identical to [`awgn_llr`].
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and strictly positive.
#[inline]
#[must_use]
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn faded_awgn_llr(received: f32, gain: f32, noise_variance: f32) -> f32 {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "noise variance must be finite and positive"
    );
    (2.0 * (f64::from(received) * f64::from(gain)) / f64::from(noise_variance)) as f32
}

/// Bulk coherent real-amplitude faded BI-AWGN LLR conversion into caller-owned `out`.
///
/// At `gains` all `1.0`, output is bit-identical to [`awgn_llr_into`].
///
/// # Panics
///
/// Panics when slice lengths differ or `noise_variance` is invalid.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn faded_awgn_llr_into(received: &[f32], gains: &[f32], noise_variance: f32, out: &mut [f32]) {
    assert_eq!(
        received.len(),
        gains.len(),
        "faded_awgn_llr_into: received and gains lengths differ"
    );
    assert_eq!(
        received.len(),
        out.len(),
        "faded_awgn_llr_into: input and output lengths differ"
    );
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "noise variance must be finite and positive"
    );
    let factor = 2.0 / f64::from(noise_variance);
    for ((&y, &g), dst) in received.iter().zip(gains).zip(out) {
        *dst = ((f64::from(y) * f64::from(g)) * factor) as f32;
    }
}

/// Binary symmetric channel (BSC) LLR for one received hard bit.
///
/// Computes `ln(1 - crossover) - ln(crossover)` via difference of logarithms so
/// tiny positive crossover probabilities never overflow `(1 - p) / p`.
///
/// # Panics
///
/// Panics unless `crossover` lies strictly in `(0, 1)`.
#[inline]
#[must_use]
#[track_caller]
pub fn bsc_llr(received_one: bool, crossover: f32) -> f32 {
    assert!(
        crossover.is_finite() && crossover > 0.0 && crossover < 1.0,
        "BSC crossover must lie in (0, 1)"
    );
    #[allow(clippy::cast_possible_truncation)]
    let magnitude =
        (math::ln_f64(1.0 - f64::from(crossover)) - math::ln_f64(f64::from(crossover))) as f32;
    if received_one { -magnitude } else { magnitude }
}

/// Bulk BSC LLR conversion where `bit & 1 != 0` indicates a received `1`.
///
/// # Panics
///
/// Panics when `received_bits.len() != out.len()` or `crossover` is not in `(0, 1)`.
#[track_caller]
pub fn bsc_llr_into(received_bits: &[u8], crossover: f32, out: &mut [f32]) {
    assert_eq!(
        received_bits.len(),
        out.len(),
        "bsc_llr_into: input and output lengths differ"
    );
    assert!(
        crossover.is_finite() && crossover > 0.0 && crossover < 1.0,
        "BSC crossover must lie in (0, 1)"
    );
    #[allow(clippy::cast_possible_truncation)]
    let magnitude =
        (math::ln_f64(1.0 - f64::from(crossover)) - math::ln_f64(f64::from(crossover))) as f32;
    for (&bit, dst) in received_bits.iter().zip(out) {
        *dst = if bit & 1 != 0 { -magnitude } else { magnitude };
    }
}

/// Binary erasure channel (BEC) LLR: `None` is erased (`0`), known bits map
/// to exact signed `±L::INFINITY`.
#[inline]
#[must_use]
pub fn bec_llr<L: Llr>(bit: Option<bool>) -> L {
    match bit {
        Some(false) => L::INFINITY,
        Some(true) => L::INFINITY.neg_sat(),
        None => L::default(),
    }
}

/// Bulk BEC LLR conversion into caller-owned `out`.
///
/// # Panics
///
/// Panics when `bits.len() != out.len()`.
#[track_caller]
pub fn bec_llr_into<L: Llr>(bits: &[Option<bool>], out: &mut [L]) {
    assert_eq!(
        bits.len(),
        out.len(),
        "bec_llr_into: input and output lengths differ"
    );
    for (&bit, dst) in bits.iter().zip(out) {
        *dst = bec_llr(bit);
    }
}
