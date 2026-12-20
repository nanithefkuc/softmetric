//! Sealed binary LLR trait and disjoint canonicalization rules.

use crate::kernel;
use crate::llr::evidence;
use core::fmt::Debug;

pub(crate) mod sealed {
    use super::*;

    pub trait Sealed: Copy + Default + Debug + PartialEq + Send + Sync + 'static {
        type EvidenceAcc: evidence::Accumulator<LlrType = Self>;

        fn dispatch_canonicalize_in_place(values: &mut [Self]);
        fn dispatch_add_assign(dst: &mut [Self], src: &[Self]);
        fn dispatch_sub_assign(dst: &mut [Self], src: &[Self]);
        fn dispatch_all_finite(values: &[Self]) -> bool;
        fn dispatch_hard_into(values: &[Self], bits: &mut [u8]);
        fn dispatch_magnitudes_into(values: &[Self], out: &mut [Self]);
        fn dispatch_min_sum(messages: &mut [Self], normalization: f32, offset: f32);
        fn dispatch_min_sum_striped(
            messages: &mut [Self],
            degree: usize,
            lanes: usize,
            normalization: f32,
            offset: f32,
        );
        fn from_finite_scaled_f64(scaled: f64) -> Self;
        fn dispatch_uniform_quantize_into(scale: f32, input: &[f32], output: &mut [Self]);
        fn dispatch_quasi_quantize_into(
            scale: f32,
            threshold: f32,
            growth: f32,
            input: &[f32],
            output: &mut [Self],
        );
    }

    impl Sealed for i8 {
        type EvidenceAcc = evidence::IntAcc<i8>;

        #[inline]
        fn dispatch_canonicalize_in_place(values: &mut [Self]) {
            kernel::canonicalize_i8(values);
        }

        #[inline]
        fn dispatch_add_assign(dst: &mut [Self], src: &[Self]) {
            kernel::add_assign_i8(dst, src);
        }

        #[inline]
        fn dispatch_sub_assign(dst: &mut [Self], src: &[Self]) {
            kernel::sub_assign_i8(dst, src);
        }

        #[inline]
        fn dispatch_all_finite(values: &[Self]) -> bool {
            kernel::all_finite_i8(values)
        }

        #[inline]
        fn dispatch_hard_into(values: &[Self], bits: &mut [u8]) {
            kernel::hard_into_i8(values, bits);
        }

        #[inline]
        fn dispatch_magnitudes_into(values: &[Self], out: &mut [Self]) {
            kernel::magnitudes_into_i8(values, out);
        }

        #[inline]
        fn dispatch_min_sum(messages: &mut [Self], normalization: f32, offset: f32) {
            kernel::min_sum_i8(messages, normalization, offset);
        }

        #[inline]
        fn dispatch_min_sum_striped(
            messages: &mut [Self],
            degree: usize,
            lanes: usize,
            normalization: f32,
            offset: f32,
        ) {
            kernel::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
        }

        #[inline]
        fn from_finite_scaled_f64(scaled: f64) -> Self {
            kernel::scalar::finite_scaled_to_i8(scaled)
        }

        #[inline]
        fn dispatch_uniform_quantize_into(scale: f32, input: &[f32], output: &mut [Self]) {
            kernel::uniform_quantize_i8(scale, input, output);
        }

        #[inline]
        fn dispatch_quasi_quantize_into(
            scale: f32,
            threshold: f32,
            growth: f32,
            input: &[f32],
            output: &mut [Self],
        ) {
            kernel::quasi_quantize_i8(scale, threshold, growth, input, output);
        }
    }

    impl Sealed for i16 {
        type EvidenceAcc = evidence::IntAcc<i16>;

        #[inline]
        fn dispatch_canonicalize_in_place(values: &mut [Self]) {
            kernel::canonicalize_i16(values);
        }

        #[inline]
        fn dispatch_add_assign(dst: &mut [Self], src: &[Self]) {
            kernel::add_assign_i16(dst, src);
        }

        #[inline]
        fn dispatch_sub_assign(dst: &mut [Self], src: &[Self]) {
            kernel::sub_assign_i16(dst, src);
        }

        #[inline]
        fn dispatch_all_finite(values: &[Self]) -> bool {
            kernel::all_finite_i16(values)
        }

        #[inline]
        fn dispatch_hard_into(values: &[Self], bits: &mut [u8]) {
            kernel::hard_into_i16(values, bits);
        }

        #[inline]
        fn dispatch_magnitudes_into(values: &[Self], out: &mut [Self]) {
            kernel::magnitudes_into_i16(values, out);
        }

        #[inline]
        fn dispatch_min_sum(messages: &mut [Self], normalization: f32, offset: f32) {
            kernel::min_sum_i16(messages, normalization, offset);
        }

        #[inline]
        fn dispatch_min_sum_striped(
            messages: &mut [Self],
            degree: usize,
            lanes: usize,
            normalization: f32,
            offset: f32,
        ) {
            kernel::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
        }

        #[inline]
        fn from_finite_scaled_f64(scaled: f64) -> Self {
            kernel::scalar::finite_scaled_to_i16(scaled)
        }

        #[inline]
        fn dispatch_uniform_quantize_into(scale: f32, input: &[f32], output: &mut [Self]) {
            kernel::uniform_quantize_i16(scale, input, output);
        }

        #[inline]
        fn dispatch_quasi_quantize_into(
            scale: f32,
            threshold: f32,
            growth: f32,
            input: &[f32],
            output: &mut [Self],
        ) {
            kernel::quasi_quantize_i16(scale, threshold, growth, input, output);
        }
    }

    impl Sealed for f32 {
        type EvidenceAcc = evidence::FloatAcc;

        #[inline]
        fn dispatch_canonicalize_in_place(values: &mut [Self]) {
            kernel::canonicalize_f32(values);
        }

        #[inline]
        fn dispatch_add_assign(dst: &mut [Self], src: &[Self]) {
            kernel::add_assign_f32(dst, src);
        }

        #[inline]
        fn dispatch_sub_assign(dst: &mut [Self], src: &[Self]) {
            kernel::sub_assign_f32(dst, src);
        }

        #[inline]
        fn dispatch_all_finite(values: &[Self]) -> bool {
            kernel::all_finite_f32(values)
        }

        #[inline]
        fn dispatch_hard_into(values: &[Self], bits: &mut [u8]) {
            kernel::hard_into_f32(values, bits);
        }

        #[inline]
        fn dispatch_magnitudes_into(values: &[Self], out: &mut [Self]) {
            kernel::magnitudes_into_f32(values, out);
        }

        #[inline]
        fn dispatch_min_sum(messages: &mut [Self], normalization: f32, offset: f32) {
            kernel::min_sum_f32(messages, normalization, offset);
        }

        #[inline]
        fn dispatch_min_sum_striped(
            messages: &mut [Self],
            degree: usize,
            lanes: usize,
            normalization: f32,
            offset: f32,
        ) {
            kernel::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
        }

        #[inline]
        fn from_finite_scaled_f64(scaled: f64) -> Self {
            kernel::scalar::finite_scaled_to_f32(scaled)
        }

        #[inline]
        fn dispatch_uniform_quantize_into(scale: f32, input: &[f32], output: &mut [Self]) {
            kernel::scalar::uniform_quantize_f32(scale, input, output);
        }

        #[inline]
        fn dispatch_quasi_quantize_into(
            scale: f32,
            threshold: f32,
            growth: f32,
            input: &[f32],
            output: &mut [Self],
        ) {
            kernel::scalar::quasi_quantize_f32(scale, threshold, growth, input, output);
        }
    }
}

/// Sealed trait for binary log-likelihood ratio representations (`i8`, `i16`, `f32`).
///
/// Sign follows `L = ln(P(0) / P(1))`: positive values favor bit `0`, negative
/// values favor bit `1`, and zero is neutral. Fixed-point implementations
/// reserve `±INFINITY` as sticky known-bit sentinels outside `±MAX`; noncanonical
/// finite gap codes (such as `i8::MIN == -128` or `-126..=-64`) clamp cleanly to
/// `±MAX` on canonicalization and before every arithmetic operation.
pub trait Llr: sealed::Sealed {
    /// Largest finite message magnitude.
    ///
    /// Note for concrete primitive types: `i8::MAX` and `i16::MAX` resolve to
    /// Rust's inherent integer bounds (`127` / `32_767`), so qualify as
    /// `<i8 as Llr>::MAX` (`63`) or `<i16 as Llr>::MAX` (`16_383`) when writing
    /// fixed-point finite bounds explicitly.
    const MAX: Self;
    /// Positive known-zero sentinel. Its negation is the known-one sentinel.
    ///
    /// On concrete integer primitives, qualify as `<i8 as Llr>::INFINITY` or
    /// `<i16 as Llr>::INFINITY`.
    const INFINITY: Self;

    /// Canonicalize any noncanonical or `NaN` representation into `{±INFINITY} ∪ [-MAX, MAX]`.
    #[must_use]
    fn canonicalize(self) -> Self;

    /// Convert a real LLR into this representation, rounding ties away from zero
    /// and clamping finite magnitudes to `±MAX` (mapping `NaN` to `0`).
    #[must_use]
    fn from_f32(value: f32) -> Self;

    /// Convert this representation to representation units in `f32` (`±INFINITY`
    /// preserved; noncanonical integer inputs canonicalized first).
    ///
    /// Note: this returns **representation units**, not automatically
    /// dequantized physical LLRs.
    #[must_use]
    fn to_f32(self) -> f32;

    /// Canonicalize and negate safely without overflowing signed minimum values.
    #[must_use]
    fn neg_sat(self) -> Self;

    /// Sentinel-aware saturating LLR addition.
    ///
    /// Exact sentinels dominate finite values; opposite known-bit sentinels
    /// cancel to neutral `0`; noncanonical inputs are canonicalized before addition.
    #[must_use]
    fn add_sat(self, rhs: Self) -> Self;

    /// Sentinel-aware saturating LLR subtraction (`self.add_sat(rhs.neg_sat())`).
    #[must_use]
    fn sub_sat(self, rhs: Self) -> Self;

    /// Canonical absolute magnitude, preserving `INFINITY` for either known-bit sentinel.
    #[must_use]
    fn magnitude(self) -> Self;

    /// Returns `true` iff this LLR strictly favors bit `1` (`< 0`, never `-0.0` or `NaN`).
    #[must_use]
    fn is_negative(self) -> bool;

    /// Returns `true` iff this value is either designated known-bit sentinel.
    #[must_use]
    fn is_infinite(self) -> bool;
}

macro_rules! impl_integer_llr {
    ($ty:ty, $max:expr, $infinity:expr) => {
        impl Llr for $ty {
            const MAX: Self = $max;
            const INFINITY: Self = $infinity;

            #[inline]
            fn canonicalize(self) -> Self {
                if self == <Self as Llr>::INFINITY || self == -<Self as Llr>::INFINITY {
                    self
                } else if self < -<Self as Llr>::MAX {
                    -<Self as Llr>::MAX
                } else if self > <Self as Llr>::MAX {
                    <Self as Llr>::MAX
                } else {
                    self
                }
            }

            #[inline]
            // Value is finite and clamped into this signed integer's exact range before casting.
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            fn from_f32(value: f32) -> Self {
                if value.is_nan() {
                    return 0;
                }
                if value == f32::INFINITY {
                    return <Self as Llr>::INFINITY;
                }
                if value == f32::NEG_INFINITY {
                    return -<Self as Llr>::INFINITY;
                }
                let bound = f64::from(<Self as Llr>::MAX);
                let clamped = f64::from(value).clamp(-bound, bound);
                let bias = if clamped < 0.0 { -0.5 } else { 0.5 };
                (clamped + bias) as Self
            }

            #[inline]
            fn to_f32(self) -> f32 {
                let c = self.canonicalize();
                if c == <Self as Llr>::INFINITY {
                    f32::INFINITY
                } else if c == -<Self as Llr>::INFINITY {
                    f32::NEG_INFINITY
                } else {
                    f32::from(c)
                }
            }

            #[inline]
            fn neg_sat(self) -> Self {
                -self.canonicalize()
            }

            #[inline]
            fn add_sat(self, rhs: Self) -> Self {
                match (self, rhs) {
                    (x, y) if x == <Self as Llr>::INFINITY && y == -<Self as Llr>::INFINITY => 0,
                    (x, y) if x == -<Self as Llr>::INFINITY && y == <Self as Llr>::INFINITY => 0,
                    (x, _) if x == <Self as Llr>::INFINITY || x == -<Self as Llr>::INFINITY => x,
                    (_, y) if y == <Self as Llr>::INFINITY || y == -<Self as Llr>::INFINITY => y,
                    _ => self
                        .canonicalize()
                        .saturating_add(rhs.canonicalize())
                        .clamp(-<Self as Llr>::MAX, <Self as Llr>::MAX),
                }
            }

            #[inline]
            fn sub_sat(self, rhs: Self) -> Self {
                self.add_sat(rhs.neg_sat())
            }

            #[inline]
            fn magnitude(self) -> Self {
                let c = self.canonicalize();
                if c == <Self as Llr>::INFINITY || c == -<Self as Llr>::INFINITY {
                    <Self as Llr>::INFINITY
                } else {
                    c.abs()
                }
            }

            #[inline]
            fn is_negative(self) -> bool {
                self < 0
            }

            #[inline]
            fn is_infinite(self) -> bool {
                self == <Self as Llr>::INFINITY || self == -<Self as Llr>::INFINITY
            }
        }
    };
}

impl_integer_llr!(i8, 63, 127);
impl_integer_llr!(i16, 16_383, 32_767);

impl Llr for f32 {
    const MAX: Self = 1.0e6;
    const INFINITY: Self = f32::INFINITY;

    #[inline]
    fn canonicalize(self) -> Self {
        if self.is_nan() || self == 0.0 {
            0.0
        } else if self.is_infinite() {
            self
        } else {
            self.clamp(-<Self as Llr>::MAX, <Self as Llr>::MAX)
        }
    }

    #[inline]
    fn from_f32(value: f32) -> Self {
        value.canonicalize()
    }

    #[inline]
    fn to_f32(self) -> f32 {
        self.canonicalize()
    }

    #[inline]
    fn neg_sat(self) -> Self {
        let c = self.canonicalize();
        if c == 0.0 { 0.0 } else { -c }
    }

    #[inline]
    fn add_sat(self, rhs: Self) -> Self {
        let a = self.canonicalize();
        let b = rhs.canonicalize();
        if a.is_infinite() && b.is_infinite() && a.is_sign_negative() != b.is_sign_negative() {
            0.0
        } else if a.is_infinite() {
            a
        } else if b.is_infinite() {
            b
        } else {
            (a + b)
                .clamp(-<Self as Llr>::MAX, <Self as Llr>::MAX)
                .canonicalize()
        }
    }

    #[inline]
    fn sub_sat(self, rhs: Self) -> Self {
        self.add_sat(rhs.neg_sat())
    }

    #[inline]
    fn magnitude(self) -> Self {
        let c = self.canonicalize();
        if c.is_infinite() {
            f32::INFINITY
        } else {
            c.abs()
        }
    }

    #[inline]
    fn is_negative(self) -> bool {
        self < 0.0
    }

    #[inline]
    fn is_infinite(self) -> bool {
        self.is_infinite()
    }
}
