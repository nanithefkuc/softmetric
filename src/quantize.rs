//! Linear and two-range quasi-uniform fixed-point LLR quantization.

use crate::llr::Llr;
use core::marker::PhantomData;

/// Frozen channel scale for the default `i8` linear decoder (`4` units per nat).
pub const I8_SCALE: f32 = 4.0;
/// Frozen channel scale for the default `i16` linear decoder (`256` units per nat).
pub const I16_SCALE: f32 = 256.0;
/// Frozen finite-code threshold where quasi-uniform spacing widens (`i8` magnitude `16`).
pub const QUASI_THRESHOLD: f32 = 16.0;
/// Frozen high-range spacing multiplier above [`QUASI_THRESHOLD`].
pub const QUASI_GROWTH: f32 = 4.0;

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn finite_scaled_to_llr<L: Llr>(scaled: f64) -> L {
    let bound = f64::from(L::MAX.to_f32());
    let clamped = scaled.clamp(-bound, bound) as f32;
    L::from_f32(clamped)
}

/// Uniform real-to-fixed LLR quantization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformQuantizer<L> {
    scale: f32,
    marker: PhantomData<fn() -> L>,
}

impl<L: Llr> UniformQuantizer<L> {
    /// Construct a quantizer with `scale` representation units per real LLR unit.
    ///
    /// # Panics
    ///
    /// Panics unless `scale` is finite and strictly positive.
    #[must_use]
    #[track_caller]
    pub fn new(scale: f32) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "quantization scale must be finite and positive"
        );
        Self {
            scale,
            marker: PhantomData,
        }
    }

    /// Representation units per real LLR unit.
    #[inline]
    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }

    /// Quantize one real channel LLR.
    ///
    /// Finite `llr * scale` products that exceed representable bounds saturate
    /// strictly to finite `±L::MAX`, never fabricating a known-bit sentinel.
    #[inline]
    #[must_use]
    pub fn quantize(self, llr: f32) -> L {
        if llr.is_nan() {
            return L::default();
        }
        if llr == f32::INFINITY {
            return L::INFINITY;
        }
        if llr == f32::NEG_INFINITY {
            return L::INFINITY.neg_sat();
        }
        let scaled = f64::from(llr) * f64::from(self.scale);
        finite_scaled_to_llr(scaled)
    }

    /// Quantize a real channel slice into caller-owned storage.
    ///
    /// # Panics
    ///
    /// Panics when `input.len() != output.len()`.
    #[track_caller]
    pub fn quantize_into(self, input: &[f32], output: &mut [L]) {
        assert_eq!(input.len(), output.len(), "quantization length mismatch");
        for (source, destination) in input.iter().zip(output) {
            *destination = self.quantize(*source);
        }
    }
}

impl Default for UniformQuantizer<i8> {
    fn default() -> Self {
        Self::new(I8_SCALE)
    }
}

impl Default for UniformQuantizer<i16> {
    fn default() -> Self {
        Self::new(I16_SCALE)
    }
}

/// Two-range quasi-uniform quantization.
///
/// Magnitudes up to `threshold` use uniform spacing `scale`. Above
/// `threshold`, each fixed-point step represents `growth` times as much channel
/// reliability, extending high-SNR dynamic range without losing boundary
/// resolution. Note that quasi-uniform outputs cannot be inverted by a single
/// global scale factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuasiUniformQuantizer<L> {
    scale: f32,
    threshold: f32,
    growth: f32,
    marker: PhantomData<fn() -> L>,
}

impl<L: Llr> QuasiUniformQuantizer<L> {
    /// Construct a two-range quasi-uniform quantizer.
    ///
    /// # Panics
    ///
    /// Panics unless `scale`, `threshold`, and `growth` are all finite and
    /// strictly positive.
    #[must_use]
    #[track_caller]
    pub fn new(scale: f32, threshold: f32, growth: f32) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "quantization scale must be finite and positive"
        );
        assert!(
            threshold.is_finite() && threshold > 0.0,
            "quasi-uniform threshold must be finite and positive"
        );
        assert!(
            growth.is_finite() && growth > 0.0,
            "quasi-uniform growth must be finite and positive"
        );
        Self {
            scale,
            threshold,
            growth,
            marker: PhantomData,
        }
    }

    /// Representation units per real LLR unit in the uniform region.
    #[inline]
    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }

    /// Last uniformly spaced representation magnitude.
    #[inline]
    #[must_use]
    pub const fn threshold(self) -> f32 {
        self.threshold
    }

    /// High-range spacing multiplier relative to uniform spacing.
    #[inline]
    #[must_use]
    pub const fn growth(self) -> f32 {
        self.growth
    }

    /// Quantize one real channel LLR.
    ///
    /// Finite scaled magnitudes saturate strictly to `±L::MAX`, never
    /// producing known-bit sentinels unless `llr` itself is `±∞`.
    #[must_use]
    pub fn quantize(self, llr: f32) -> L {
        if llr.is_nan() {
            return L::default();
        }
        if llr == f32::INFINITY {
            return L::INFINITY;
        }
        if llr == f32::NEG_INFINITY {
            return L::INFINITY.neg_sat();
        }
        let abs_llr = f64::from(llr.abs());
        let scaled = abs_llr * f64::from(self.scale);
        let threshold = f64::from(self.threshold);
        let magnitude = if scaled <= threshold {
            scaled
        } else {
            threshold + (scaled - threshold) / f64::from(self.growth)
        };
        let signed = if llr < 0.0 { -magnitude } else { magnitude };
        finite_scaled_to_llr(signed)
    }

    /// Quantize a real channel slice into caller-owned storage.
    ///
    /// # Panics
    ///
    /// Panics when `input.len() != output.len()`.
    #[track_caller]
    pub fn quantize_into(self, input: &[f32], output: &mut [L]) {
        assert_eq!(input.len(), output.len(), "quantization length mismatch");
        for (source, destination) in input.iter().zip(output) {
            *destination = self.quantize(*source);
        }
    }
}

impl Default for QuasiUniformQuantizer<i8> {
    fn default() -> Self {
        Self::new(I8_SCALE, QUASI_THRESHOLD, QUASI_GROWTH)
    }
}

impl Default for QuasiUniformQuantizer<i16> {
    fn default() -> Self {
        Self::new(I16_SCALE, QUASI_THRESHOLD * 64.0, QUASI_GROWTH)
    }
}
