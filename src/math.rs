//! Deterministic pure-Rust `no_std` scalar floating-point primitives.
//!
//! These helpers avoid `libm` and platform-libm drift so `std` and `no_std`
//! builds produce identical numerical results across all supported targets.

use core::f64::consts::LN_2;

/// Cody-Waite low part of `ln(2)` in `f64` (high part is `core::f64::consts::LN_2`).
pub(crate) const LN2_LO: f64 = 2.319_046_813_846_299e-17;

/// Core `exp(x)` in `f64` valid for `x in [-105.0, 89.0]`.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub(crate) fn exp_f64(x: f64) -> f64 {
    debug_assert!((-105.0..=89.0).contains(&x));
    // Cody-Waite high/low split of ln(2) in f64 (high has trailing zero bits
    // so `k * LN2_HI` is exact for |k| <= 200).
    const LOG2_E: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = LN_2;

    let scaled = x * LOG2_E;
    let k_f64 = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    };
    let k = k_f64 as f64;
    let r = (x - k * LN2_HI) - k * LN2_LO;

    // 10th-degree Taylor polynomial for |r| <= ln(2)/2 ≈ 0.3466 evaluated via Estrin's scheme.
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = 1.0 + r;
    let p23 = 0.5 + r * (1.0 / 6.0);
    let p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    let p67 = (1.0 / 720.0) + r * (1.0 / 5_040.0);
    let p89 = (1.0 / 40_320.0) + r * (1.0 / 362_880.0);
    let p10 = 1.0 / 3_628_800.0;
    let q03 = p01 + r2 * p23;
    let q47 = p45 + r2 * p67;
    let poly = (q03 + r4 * q47) + r8 * (p89 + r2 * p10);
    let pow2_bits = u64::try_from(1023 + k_f64).unwrap_or(0) << 52;
    poly * f64::from_bits(pow2_bits)
}

/// Core `ln(x)` in `f64` for finite `x > 0.0` (including `f32` subnormals,
/// which are already normalized numbers in `f64`).
#[inline]
#[allow(clippy::cast_possible_wrap, clippy::cast_lossless)]
pub(crate) fn ln_f64(x: f64) -> f64 {
    const SQRT_2: f64 = core::f64::consts::SQRT_2;

    debug_assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if mantissa >= SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    // mantissa is in [sqrt(0.5), sqrt(2.0)], so |u| <= 0.17158.
    let u = (mantissa - 1.0) / (mantissa + 1.0);
    let u2 = u * u;
    let u4 = u2 * u2;
    let u8 = u4 * u4;
    let q0 = 1.0 + u2 * (1.0 / 3.0);
    let q1 = (1.0 / 5.0) + u2 * (1.0 / 7.0);
    let q2 = (1.0 / 9.0) + u2 * (1.0 / 11.0);
    let q3 = 1.0 / 13.0;
    let series = u * ((q0 + u4 * q1) + u8 * (q2 + u4 * q3));
    2.0 * series + f64::from(exponent) * LN_2
}

/// Stable `ln(1 + exp(-x))` for `x >= 0.0`, computed in `f64` without cancellation.
#[inline]
#[must_use]
pub(crate) fn log1p_exp_neg_f64(x: f64) -> f64 {
    debug_assert!(x >= 0.0);
    if x >= 80.0 {
        return 0.0;
    }
    let e = exp_f64(-x);
    if e < 1.0e-4 {
        // Direct alternating series matches f64 accuracy without (1 + e) - 1 loss.
        e * (1.0 - e * (0.5 - e * (1.0 / 3.0 - e * 0.25)))
    } else {
        ln_f64(1.0 + e)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::llr::Llr;

    #[test]
    fn llr_from_f32_rounding_matches_std_edge_and_sweep() {
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            0.49999997,
            -0.49999997,
            0.5,
            -0.5,
            0.5000001,
            -0.5000001,
            1.0,
            -1.0,
            1.5,
            -1.5,
            2.5,
            -2.5,
            63.5,
            -63.5,
            127.5,
            -127.5,
            16_383.5,
            -16_383.5,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for &v in &special {
            let actual8 = i8::from_f32(v);
            let actual16 = i16::from_f32(v);
            if v.is_nan() {
                assert_eq!(actual8, 0);
                assert_eq!(actual16, 0);
            } else if v == f32::INFINITY {
                assert_eq!(actual8, <i8 as Llr>::INFINITY);
                assert_eq!(actual16, <i16 as Llr>::INFINITY);
            } else if v == f32::NEG_INFINITY {
                assert_eq!(actual8, -<i8 as Llr>::INFINITY);
                assert_eq!(actual16, -<i16 as Llr>::INFINITY);
            } else {
                let exp8 = v.round().clamp(-63.0, 63.0) as i8;
                let exp16 = v.round().clamp(-16_383.0, 16_383.0) as i16;
                assert_eq!(actual8, exp8, "i8 mismatch for {v:?}");
                assert_eq!(actual16, exp16, "i16 mismatch for {v:?}");
            }
        }

        // Sweep quarter steps across fixed-point domain.
        for k in -2000..=2000 {
            let v = k as f32 * 0.25;
            assert_eq!(i8::from_f32(v), v.round().clamp(-63.0, 63.0) as i8);
            assert_eq!(
                i16::from_f32(v),
                v.round().clamp(-16_383.0, 16_383.0) as i16
            );
        }
    }

    #[test]
    fn exp_and_ln_match_std_across_subnormals_and_boundaries() {
        for &x in &[-104.0f64, -88.0, -20.0, -1.0, -0.0, 0.0, 1.0, 10.0, 88.5] {
            let actual = exp_f64(x);
            let expected = x.exp();
            let rel = ((actual - expected) / expected).abs();
            assert!(
                rel < 1.0e-12,
                "exp_f64({x}): actual={actual} expected={expected}"
            );
        }

        for &x in &[
            f64::from(f32::from_bits(1)),
            f64::from(f32::from_bits(0x0040_0000)),
            f64::from(f32::MIN_POSITIVE),
            1.0e-35,
            0.5,
            1.0,
            core::f64::consts::E,
            123.456,
            f64::from(f32::MAX),
        ] {
            let actual = ln_f64(x);
            let expected = x.ln();
            let err = (actual - expected).abs() / expected.abs().max(1.0);
            assert!(
                err < 1.0e-12,
                "ln_f64({x}): actual={actual} expected={expected}"
            );
        }

        for &x in &[0.0, 1.0e-12, 1.0e-5, 0.1, 1.0, 10.0, 40.0, 80.0, 200.0] {
            let actual = log1p_exp_neg_f64(x);
            let expected = f64::ln_1p((-x).exp());
            let err = (actual - expected).abs();
            assert!(
                err < 1.0e-12,
                "log1p_exp_neg({x}): actual={actual} expected={expected}"
            );
        }
    }
}
