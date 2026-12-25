//! Unstable internal dispatch inspection and direct per-tier kernel entry
//! points for differential tests and native benchmarks (`feature = "internals"`).
//!
//! Nothing in this module carries cross-version API stability guarantees.

use crate::kernel;
use simdispatch::Backend;

/// Active backend tier resolved for the current process.
#[inline]
#[must_use]
pub fn active_backend() -> Backend {
    kernel::backend()
}

/// Ordered backend tiers compiled into this crate on the current target.
#[inline]
#[must_use]
pub const fn supported_backends() -> &'static [Backend] {
    kernel::SOFTMETRIC_TIERS
}

/// Direct portable scalar reference kernels.
pub mod scalar {
    use crate::kernel::scalar;
    use crate::llr::Llr;

    /// Scalar in-place LLR canonicalization.
    #[inline]
    pub fn canonicalize_in_place<L: Llr>(values: &mut [L]) {
        scalar::canonicalize_in_place(values);
    }

    /// Scalar sentinel-aware saturating `dst += src`.
    #[inline]
    pub fn add_assign<L: Llr>(dst: &mut [L], src: &[L]) {
        scalar::add_assign(dst, src);
    }

    /// Scalar sentinel-aware saturating `dst -= src`.
    #[inline]
    pub fn sub_assign<L: Llr>(dst: &mut [L], src: &[L]) {
        scalar::sub_assign(dst, src);
    }

    /// Scalar finiteness check for integer LLRs.
    #[inline]
    #[must_use]
    pub fn all_finite<L: Llr>(values: &[L]) -> bool {
        scalar::all_finite(values)
    }

    /// Scalar finiteness check for `f32` LLRs.
    #[inline]
    #[must_use]
    pub fn all_finite_f32(values: &[f32]) -> bool {
        scalar::all_finite_f32(values)
    }

    /// Scalar search for the lowest index equal to mathematical zero (`+0.0` or `-0.0`).
    #[inline]
    #[must_use]
    pub fn find_first_zero_f32(values: &[f32]) -> Option<usize> {
        scalar::find_first_zero_f32(values)
    }

    /// Scalar hard-decision projection.
    #[inline]
    pub fn hard_into<L: Llr>(values: &[L], bits: &mut [u8]) {
        scalar::hard_into(values, bits);
    }

    /// Scalar magnitude projection.
    #[inline]
    pub fn magnitudes_into<L: Llr>(values: &[L], out: &mut [L]) {
        scalar::magnitudes_into(values, out);
    }

    /// Scalar normalized/offset min-sum for `i8`.
    #[inline]
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) {
        scalar::min_sum_i8(messages, normalization, offset);
    }

    /// Scalar normalized/offset min-sum for `i16`.
    #[inline]
    pub fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) {
        scalar::min_sum_i16(messages, normalization, offset);
    }

    /// Scalar normalized/offset min-sum for `f32`.
    #[inline]
    pub fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) {
        scalar::min_sum_f32(messages, normalization, offset);
    }

    /// Scalar radix-2 Walsh–Hadamard transform.
    #[inline]
    pub fn hadamard_f32(values: &mut [f32]) {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        scalar::hadamard(values);
    }

    /// Scalar uniform `f32 -> i8` quantization.
    #[inline]
    pub fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) {
        assert_eq!(input.len(), output.len());
        scalar::uniform_quantize_i8(scale, input, output);
    }

    /// Scalar uniform `f32 -> i16` quantization.
    #[inline]
    pub fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) {
        assert_eq!(input.len(), output.len());
        scalar::uniform_quantize_i16(scale, input, output);
    }

    /// Scalar quasi-uniform `f32 -> i8` quantization.
    #[inline]
    pub fn quasi_quantize_i8(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i8],
    ) {
        assert_eq!(input.len(), output.len());
        scalar::quasi_quantize_i8(scale, threshold, growth, input, output);
    }

    /// Scalar quasi-uniform `f32 -> i16` quantization.
    #[inline]
    pub fn quasi_quantize_i16(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i16],
    ) {
        assert_eq!(input.len(), output.len());
        scalar::quasi_quantize_i16(scale, threshold, growth, input, output);
    }

    /// Scalar striped min-sum for `i8`.
    #[inline]
    pub fn min_sum_striped_i8(
        messages: &mut [i8],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) {
        assert_eq!(messages.len(), degree * lanes);
        scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
    }

    /// Scalar striped min-sum for `i16`.
    #[inline]
    pub fn min_sum_striped_i16(
        messages: &mut [i16],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) {
        assert_eq!(messages.len(), degree * lanes);
        scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
    }

    /// Scalar striped min-sum for `f32`.
    #[inline]
    pub fn min_sum_striped_f32(
        messages: &mut [f32],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) {
        assert_eq!(messages.len(), degree * lanes);
        scalar::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
    }

    /// Scalar SPA fast-path transform on magnitudes in `[0.02, 18.0]`.
    #[inline]
    pub fn spa_fast_f64(scratch: &mut [f64]) {
        scalar::spa_fast_f64(scratch);
    }

    /// Scalar normalized-log row write.
    #[inline]
    pub fn normalize_log_into_f32(src: &[f32], max: f32, dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        scalar::normalize_log_into_f32(src, max, dst);
    }

    /// Scalar normalized-log row in place.
    #[inline]
    pub fn normalize_log_in_place_f32(values: &mut [f32], max: f32) {
        scalar::normalize_log_in_place_f32(values, max);
    }

    /// Scalar probabilities-to-log row write.
    #[inline]
    pub fn probabilities_to_log_f32(probs: &[f32], max_p: f32, dst: &mut [f32]) {
        assert_eq!(probs.len(), dst.len());
        scalar::probabilities_to_log_f32(probs, max_p, dst);
    }

    /// Scalar log-to-probabilities row write.
    #[inline]
    pub fn log_to_probabilities_f32(log: &[f32], max: f32, out: &mut [f32]) {
        assert_eq!(log.len(), out.len());
        scalar::log_to_probabilities_f32(log, max, out);
    }
}

/// Direct x86-64 `V1` (`SSE2`) kernel entry points when supported on the host.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub mod x86_v1 {
    use crate::kernel::x86;
    use archmage::{SimdToken as _, X64V1Token};

    /// Run `canonicalize_i8` under `X64V1Token`, returning `None` if unsupported.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = X64V1Token::summon()?;
        x86::canonicalize_i8_v1(token, values);
        Some(())
    }

    /// Run `canonicalize_i16` under `X64V1Token`, returning `None` if unsupported.
    pub fn canonicalize_i16(values: &mut [i16]) -> Option<()> {
        let token = X64V1Token::summon()?;
        x86::canonicalize_i16_v1(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `X64V1Token`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::add_assign_i8_v1(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `X64V1Token`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::sub_assign_i8_v1(token, dst, src);
        Some(())
    }

    /// Run `add_assign_i16` under `X64V1Token`.
    pub fn add_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::add_assign_i16_v1(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i16` under `X64V1Token`.
    pub fn sub_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::sub_assign_i16_v1(token, dst, src);
        Some(())
    }

    /// Run `all_finite_i8` under `X64V1Token`.
    #[must_use]
    pub fn all_finite_i8(values: &[i8]) -> Option<bool> {
        let token = X64V1Token::summon()?;
        Some(x86::all_finite_i8_v1(token, values))
    }

    /// Run `all_finite_i16` under `X64V1Token`.
    #[must_use]
    pub fn all_finite_i16(values: &[i16]) -> Option<bool> {
        let token = X64V1Token::summon()?;
        Some(x86::all_finite_i16_v1(token, values))
    }

    /// Run `hard_into_i8` under `X64V1Token`.
    pub fn hard_into_i8(values: &[i8], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V1Token::summon()?;
        x86::hard_into_i8_v1(token, values, bits);
        Some(())
    }

    /// Run `hard_into_i16` under `X64V1Token`.
    pub fn hard_into_i16(values: &[i16], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V1Token::summon()?;
        x86::hard_into_i16_v1(token, values, bits);
        Some(())
    }

    /// Run `hard_into_f32` under `X64V1Token`.
    pub fn hard_into_f32(values: &[f32], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V1Token::summon()?;
        x86::hard_into_f32_v1(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `X64V1Token`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V1Token::summon()?;
        x86::magnitudes_into_i8_v1(token, values, out);
        Some(())
    }

    /// Run `magnitudes_into_i16` under `X64V1Token`.
    pub fn magnitudes_into_i16(values: &[i16], out: &mut [i16]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V1Token::summon()?;
        x86::magnitudes_into_i16_v1(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `X64V1Token`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V1Token::summon()?;
        x86::min_sum_i8_v1(token, messages, normalization, offset);
        Some(())
    }

    /// Run `hadamard_f32` under `X64V1Token`.
    pub fn hadamard_f32(values: &mut [f32]) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = X64V1Token::summon()?;
        x86::hadamard_f32_v1(token, values);
        Some(())
    }

    /// Run `canonicalize_f32` under `X64V1Token`.
    pub fn canonicalize_f32(values: &mut [f32]) -> Option<()> {
        let token = X64V1Token::summon()?;
        x86::canonicalize_f32_v1(token, values);
        Some(())
    }

    /// Run `add_assign_f32` under `X64V1Token`.
    pub fn add_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::add_assign_f32_v1(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_f32` under `X64V1Token`.
    pub fn sub_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V1Token::summon()?;
        x86::sub_assign_f32_v1(token, dst, src);
        Some(())
    }

    /// Run `all_finite_f32` under `X64V1Token`.
    #[must_use]
    pub fn all_finite_f32(values: &[f32]) -> Option<bool> {
        let token = X64V1Token::summon()?;
        Some(x86::all_finite_f32_v1(token, values))
    }

    /// Run `find_first_zero_f32` under `X64V1Token`.
    #[must_use]
    pub fn find_first_zero_f32(values: &[f32]) -> Option<Option<usize>> {
        let token = X64V1Token::summon()?;
        Some(x86::find_first_zero_f32_v1(token, values))
    }

    /// Run `magnitudes_into_f32` under `X64V1Token`.
    pub fn magnitudes_into_f32(values: &[f32], out: &mut [f32]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V1Token::summon()?;
        x86::magnitudes_into_f32_v1(token, values, out);
        Some(())
    }

    /// Run `min_sum_f32` under `X64V1Token`.
    pub fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V1Token::summon()?;
        x86::min_sum_f32_v1(token, messages, normalization, offset);
        Some(())
    }

    /// Run `uniform_quantize_i8` under `X64V1Token`.
    pub fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V1Token::summon()?;
        x86::uniform_quantize_i8_v1(token, scale, input, output);
        Some(())
    }

    /// Run `uniform_quantize_i16` under `X64V1Token`.
    pub fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V1Token::summon()?;
        x86::uniform_quantize_i16_v1(token, scale, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i8` under `X64V1Token`.
    pub fn quasi_quantize_i8(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i8],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V1Token::summon()?;
        x86::quasi_quantize_i8_v1(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i16` under `X64V1Token`.
    pub fn quasi_quantize_i16(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i16],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V1Token::summon()?;
        x86::quasi_quantize_i16_v1(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `min_sum_striped_i8` under `X64V1Token`.
    pub fn min_sum_striped_i8(
        messages: &mut [i8],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V1Token::summon()?;
        x86::min_sum_striped_i8_v1(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_i16` under `X64V1Token`.
    pub fn min_sum_striped_i16(
        messages: &mut [i16],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V1Token::summon()?;
        x86::min_sum_striped_i16_v1(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_f32` under `X64V1Token`.
    pub fn min_sum_striped_f32(
        messages: &mut [f32],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V1Token::summon()?;
        x86::min_sum_striped_f32_v1(token, messages, degree, lanes, normalization, offset);
        Some(())
    }
}

/// Direct x86-64 `V2` (`SSE4.2`) kernel entry points when supported on the host.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub mod x86_v2 {
    use crate::kernel::x86;
    use archmage::{SimdToken as _, X64V2Token};

    /// Run `canonicalize_i8` under `X64V2Token`.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = X64V2Token::summon()?;
        x86::canonicalize_i8_v2(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `X64V2Token`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V2Token::summon()?;
        x86::add_assign_i8_v2(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `X64V2Token`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V2Token::summon()?;
        x86::sub_assign_i8_v2(token, dst, src);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `X64V2Token`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V2Token::summon()?;
        x86::magnitudes_into_i8_v2(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `X64V2Token`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V2Token::summon()?;
        x86::min_sum_i8_v2(token, messages, normalization, offset);
        Some(())
    }

    /// Run `min_sum_i16` under `X64V2Token`.
    pub fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V2Token::summon()?;
        x86::min_sum_i16_v2(token, messages, normalization, offset);
        Some(())
    }

    /// Run `uniform_quantize_i8` under `X64V2Token`.
    pub fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V2Token::summon()?;
        x86::uniform_quantize_i8_v2(token, scale, input, output);
        Some(())
    }

    /// Run `uniform_quantize_i16` under `X64V2Token`.
    pub fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V2Token::summon()?;
        x86::uniform_quantize_i16_v2(token, scale, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i8` under `X64V2Token`.
    pub fn quasi_quantize_i8(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i8],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V2Token::summon()?;
        x86::quasi_quantize_i8_v2(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i16` under `X64V2Token`.
    pub fn quasi_quantize_i16(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i16],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V2Token::summon()?;
        x86::quasi_quantize_i16_v2(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `min_sum_striped_i8` under `X64V2Token`.
    pub fn min_sum_striped_i8(
        messages: &mut [i8],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V2Token::summon()?;
        x86::min_sum_striped_i8_v2(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_i16` under `X64V2Token`.
    pub fn min_sum_striped_i16(
        messages: &mut [i16],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V2Token::summon()?;
        x86::min_sum_striped_i16_v2(token, messages, degree, lanes, normalization, offset);
        Some(())
    }
}

/// Direct x86-64 `V3` (`AVX2`) kernel entry points when supported on the host.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub mod x86_v3 {
    use crate::kernel::x86;
    use archmage::{SimdToken as _, X64V3Token};

    /// Run `canonicalize_i8` under `X64V3Token`.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::canonicalize_i8_v3(token, values);
        Some(())
    }

    /// Run `canonicalize_i16` under `X64V3Token`.
    pub fn canonicalize_i16(values: &mut [i16]) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::canonicalize_i16_v3(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `X64V3Token`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::add_assign_i8_v3(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `X64V3Token`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::sub_assign_i8_v3(token, dst, src);
        Some(())
    }

    /// Run `add_assign_i16` under `X64V3Token`.
    pub fn add_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::add_assign_i16_v3(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i16` under `X64V3Token`.
    pub fn sub_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::sub_assign_i16_v3(token, dst, src);
        Some(())
    }

    /// Run `all_finite_i8` under `X64V3Token`.
    #[must_use]
    pub fn all_finite_i8(values: &[i8]) -> Option<bool> {
        let token = X64V3Token::summon()?;
        Some(x86::all_finite_i8_v3(token, values))
    }

    /// Run `all_finite_i16` under `X64V3Token`.
    #[must_use]
    pub fn all_finite_i16(values: &[i16]) -> Option<bool> {
        let token = X64V3Token::summon()?;
        Some(x86::all_finite_i16_v3(token, values))
    }

    /// Run `hard_into_i8` under `X64V3Token`.
    pub fn hard_into_i8(values: &[i8], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V3Token::summon()?;
        x86::hard_into_i8_v3(token, values, bits);
        Some(())
    }

    /// Run `hard_into_i16` under `X64V3Token`.
    pub fn hard_into_i16(values: &[i16], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V3Token::summon()?;
        x86::hard_into_i16_v3(token, values, bits);
        Some(())
    }

    /// Run `hard_into_f32` under `X64V3Token`.
    pub fn hard_into_f32(values: &[f32], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V3Token::summon()?;
        x86::hard_into_f32_v3(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `X64V3Token`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V3Token::summon()?;
        x86::magnitudes_into_i8_v3(token, values, out);
        Some(())
    }

    /// Run `magnitudes_into_i16` under `X64V3Token`.
    pub fn magnitudes_into_i16(values: &[i16], out: &mut [i16]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V3Token::summon()?;
        x86::magnitudes_into_i16_v3(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `X64V3Token`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::min_sum_i8_v3(token, messages, normalization, offset);
        Some(())
    }

    /// Run `min_sum_i16` under `X64V3Token`.
    pub fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::min_sum_i16_v3(token, messages, normalization, offset);
        Some(())
    }

    /// Run `hadamard_f32` under `X64V3Token`.
    pub fn hadamard_f32(values: &mut [f32]) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = X64V3Token::summon()?;
        x86::hadamard_f32_v3(token, values);
        Some(())
    }

    /// Run `inverse_hadamard_f32` under `X64V3Token`.
    pub fn inverse_hadamard_f32(values: &mut [f32], inv: f32) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = X64V3Token::summon()?;
        x86::inverse_hadamard_f32_v3(token, values, inv);
        Some(())
    }

    /// Run `canonicalize_f32` under `X64V3Token`.
    pub fn canonicalize_f32(values: &mut [f32]) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::canonicalize_f32_v3(token, values);
        Some(())
    }

    /// Run `add_assign_f32` under `X64V3Token`.
    pub fn add_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::add_assign_f32_v3(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_f32` under `X64V3Token`.
    pub fn sub_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V3Token::summon()?;
        x86::sub_assign_f32_v3(token, dst, src);
        Some(())
    }

    /// Run `all_finite_f32` under `X64V3Token`.
    #[must_use]
    pub fn all_finite_f32(values: &[f32]) -> Option<bool> {
        let token = X64V3Token::summon()?;
        Some(x86::all_finite_f32_v3(token, values))
    }

    /// Run `find_first_zero_f32` under `X64V3Token`.
    #[must_use]
    pub fn find_first_zero_f32(values: &[f32]) -> Option<Option<usize>> {
        let token = X64V3Token::summon()?;
        Some(x86::find_first_zero_f32_v3(token, values))
    }

    /// Run `magnitudes_into_f32` under `X64V3Token`.
    pub fn magnitudes_into_f32(values: &[f32], out: &mut [f32]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V3Token::summon()?;
        x86::magnitudes_into_f32_v3(token, values, out);
        Some(())
    }

    /// Run `min_sum_f32` under `X64V3Token`.
    pub fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::min_sum_f32_v3(token, messages, normalization, offset);
        Some(())
    }

    /// Run `spa_fast_f64` under `X64V3Token`.
    pub fn spa_fast_f64(scratch: &mut [f64]) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::spa_fast_f64_v3(token, scratch);
        Some(())
    }

    /// Run `normalize_log_into_f32` under `X64V3Token`.
    pub fn normalize_log_into_f32(src: &[f32], max: f32, dst: &mut [f32]) -> Option<()> {
        assert_eq!(src.len(), dst.len());
        let token = X64V3Token::summon()?;
        x86::normalize_log_into_f32_v3(token, src, max, dst);
        Some(())
    }

    /// Run `normalize_log_in_place_f32` under `X64V3Token`.
    pub fn normalize_log_in_place_f32(values: &mut [f32], max: f32) -> Option<()> {
        let token = X64V3Token::summon()?;
        x86::normalize_log_in_place_f32_v3(token, values, max);
        Some(())
    }

    /// Run `probabilities_to_log_f32` under `X64V3Token`.
    pub fn probabilities_to_log_f32(probs: &[f32], max_p: f32, dst: &mut [f32]) -> Option<()> {
        assert_eq!(probs.len(), dst.len());
        let token = X64V3Token::summon()?;
        x86::probabilities_to_log_f32_v3(token, probs, max_p, dst);
        Some(())
    }

    /// Run `log_to_probabilities_f32` under `X64V3Token`.
    pub fn log_to_probabilities_f32(log: &[f32], max: f32, out: &mut [f32]) -> Option<()> {
        assert_eq!(log.len(), out.len());
        let token = X64V3Token::summon()?;
        x86::log_to_probabilities_f32_v3(token, log, max, out);
        Some(())
    }

    /// Run `uniform_quantize_i8` under `X64V3Token`.
    pub fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V3Token::summon()?;
        x86::uniform_quantize_i8_v3(token, scale, input, output);
        Some(())
    }

    /// Run `uniform_quantize_i16` under `X64V3Token`.
    pub fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V3Token::summon()?;
        x86::uniform_quantize_i16_v3(token, scale, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i8` under `X64V3Token`.
    pub fn quasi_quantize_i8(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i8],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V3Token::summon()?;
        x86::quasi_quantize_i8_v3(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i16` under `X64V3Token`.
    pub fn quasi_quantize_i16(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i16],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V3Token::summon()?;
        x86::quasi_quantize_i16_v3(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `min_sum_striped_i8` under `X64V3Token`.
    pub fn min_sum_striped_i8(
        messages: &mut [i8],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V3Token::summon()?;
        x86::min_sum_striped_i8_v3(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_i16` under `X64V3Token`.
    pub fn min_sum_striped_i16(
        messages: &mut [i16],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V3Token::summon()?;
        x86::min_sum_striped_i16_v3(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_f32` under `X64V3Token`.
    pub fn min_sum_striped_f32(
        messages: &mut [f32],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V3Token::summon()?;
        x86::min_sum_striped_f32_v3(token, messages, degree, lanes, normalization, offset);
        Some(())
    }
}

/// Direct x86-64 `V4` (`AVX-512`) kernel entry points when supported on the host.
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub mod x86_v4 {
    use crate::kernel::x86;
    use archmage::{SimdToken as _, X64V4Token};

    /// Run `canonicalize_i8` under `X64V4Token`.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::canonicalize_i8_v4(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `X64V4Token`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::add_assign_i8_v4(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `X64V4Token`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::sub_assign_i8_v4(token, dst, src);
        Some(())
    }

    /// Run `add_assign_i16` under `X64V4Token`.
    pub fn add_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::add_assign_i16_v4(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i16` under `X64V4Token`.
    pub fn sub_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::sub_assign_i16_v4(token, dst, src);
        Some(())
    }

    /// Run `all_finite_i8` under `X64V4Token`.
    #[must_use]
    pub fn all_finite_i8(values: &[i8]) -> Option<bool> {
        let token = X64V4Token::summon()?;
        Some(x86::all_finite_i8_v4(token, values))
    }

    /// Run `all_finite_i16` under `X64V4Token`.
    #[must_use]
    pub fn all_finite_i16(values: &[i16]) -> Option<bool> {
        let token = X64V4Token::summon()?;
        Some(x86::all_finite_i16_v4(token, values))
    }

    /// Run `hard_into_i8` under `X64V4Token`.
    pub fn hard_into_i8(values: &[i8], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V4Token::summon()?;
        x86::hard_into_i8_v4(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `X64V4Token`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V4Token::summon()?;
        x86::magnitudes_into_i8_v4(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `X64V4Token`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::min_sum_i8_v4(token, messages, normalization, offset);
        Some(())
    }

    /// Run `hadamard_f32` under `X64V4Token`.
    pub fn hadamard_f32(values: &mut [f32]) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = X64V4Token::summon()?;
        x86::hadamard_f32_v4(token, values);
        Some(())
    }

    /// Run `inverse_hadamard_f32` under `X64V4Token`.
    pub fn inverse_hadamard_f32(values: &mut [f32], inv: f32) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = X64V4Token::summon()?;
        x86::inverse_hadamard_f32_v4(token, values, inv);
        Some(())
    }

    /// Run `canonicalize_i16` under `X64V4Token`.
    pub fn canonicalize_i16(values: &mut [i16]) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::canonicalize_i16_v4(token, values);
        Some(())
    }

    /// Run `hard_into_i16` under `X64V4Token`.
    pub fn hard_into_i16(values: &[i16], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = X64V4Token::summon()?;
        x86::hard_into_i16_v4(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i16` under `X64V4Token`.
    pub fn magnitudes_into_i16(values: &[i16], out: &mut [i16]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V4Token::summon()?;
        x86::magnitudes_into_i16_v4(token, values, out);
        Some(())
    }

    /// Run `min_sum_i16` under `X64V4Token`.
    pub fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::min_sum_i16_v4(token, messages, normalization, offset);
        Some(())
    }

    /// Run `canonicalize_f32` under `X64V4Token`.
    pub fn canonicalize_f32(values: &mut [f32]) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::canonicalize_f32_v4(token, values);
        Some(())
    }

    /// Run `add_assign_f32` under `X64V4Token`.
    pub fn add_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::add_assign_f32_v4(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_f32` under `X64V4Token`.
    pub fn sub_assign_f32(dst: &mut [f32], src: &[f32]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = X64V4Token::summon()?;
        x86::sub_assign_f32_v4(token, dst, src);
        Some(())
    }

    /// Run `all_finite_f32` under `X64V4Token`.
    #[must_use]
    pub fn all_finite_f32(values: &[f32]) -> Option<bool> {
        let token = X64V4Token::summon()?;
        Some(x86::all_finite_f32_v4(token, values))
    }

    /// Run `find_first_zero_f32` under `X64V4Token`.
    #[must_use]
    pub fn find_first_zero_f32(values: &[f32]) -> Option<Option<usize>> {
        let token = X64V4Token::summon()?;
        Some(x86::find_first_zero_f32_v4(token, values))
    }

    /// Run `magnitudes_into_f32` under `X64V4Token`.
    pub fn magnitudes_into_f32(values: &[f32], out: &mut [f32]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = X64V4Token::summon()?;
        x86::magnitudes_into_f32_v4(token, values, out);
        Some(())
    }

    /// Run `min_sum_f32` under `X64V4Token`.
    pub fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::min_sum_f32_v4(token, messages, normalization, offset);
        Some(())
    }

    /// Run `spa_fast_f64` under `X64V4Token`.
    pub fn spa_fast_f64(scratch: &mut [f64]) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::spa_fast_f64_v4(token, scratch);
        Some(())
    }

    /// Run `normalize_log_into_f32` under `X64V4Token`.
    pub fn normalize_log_into_f32(src: &[f32], max: f32, dst: &mut [f32]) -> Option<()> {
        assert_eq!(src.len(), dst.len());
        let token = X64V4Token::summon()?;
        x86::normalize_log_into_f32_v4(token, src, max, dst);
        Some(())
    }

    /// Run `normalize_log_in_place_f32` under `X64V4Token`.
    pub fn normalize_log_in_place_f32(values: &mut [f32], max: f32) -> Option<()> {
        let token = X64V4Token::summon()?;
        x86::normalize_log_in_place_f32_v4(token, values, max);
        Some(())
    }

    /// Run `probabilities_to_log_f32` under `X64V4Token`.
    pub fn probabilities_to_log_f32(probs: &[f32], max_p: f32, dst: &mut [f32]) -> Option<()> {
        assert_eq!(probs.len(), dst.len());
        let token = X64V4Token::summon()?;
        x86::probabilities_to_log_f32_v4(token, probs, max_p, dst);
        Some(())
    }

    /// Run `log_to_probabilities_f32` under `X64V4Token`.
    pub fn log_to_probabilities_f32(log: &[f32], max: f32, out: &mut [f32]) -> Option<()> {
        assert_eq!(log.len(), out.len());
        let token = X64V4Token::summon()?;
        x86::log_to_probabilities_f32_v4(token, log, max, out);
        Some(())
    }

    /// Run `uniform_quantize_i8` under `X64V4Token`.
    pub fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V4Token::summon()?;
        x86::uniform_quantize_i8_v4(token, scale, input, output);
        Some(())
    }

    /// Run `uniform_quantize_i16` under `X64V4Token`.
    pub fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V4Token::summon()?;
        x86::uniform_quantize_i16_v4(token, scale, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i8` under `X64V4Token`.
    pub fn quasi_quantize_i8(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i8],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V4Token::summon()?;
        x86::quasi_quantize_i8_v4(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `quasi_quantize_i16` under `X64V4Token`.
    pub fn quasi_quantize_i16(
        scale: f32,
        threshold: f32,
        growth: f32,
        input: &[f32],
        output: &mut [i16],
    ) -> Option<()> {
        assert_eq!(input.len(), output.len());
        let token = X64V4Token::summon()?;
        x86::quasi_quantize_i16_v4(token, scale, threshold, growth, input, output);
        Some(())
    }

    /// Run `min_sum_striped_i8` under `X64V4Token`.
    pub fn min_sum_striped_i8(
        messages: &mut [i8],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V4Token::summon()?;
        x86::min_sum_striped_i8_v4(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_i16` under `X64V4Token`.
    pub fn min_sum_striped_i16(
        messages: &mut [i16],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V4Token::summon()?;
        x86::min_sum_striped_i16_v4(token, messages, degree, lanes, normalization, offset);
        Some(())
    }

    /// Run `min_sum_striped_f32` under `X64V4Token`.
    pub fn min_sum_striped_f32(
        messages: &mut [f32],
        degree: usize,
        lanes: usize,
        normalization: f32,
        offset: f32,
    ) -> Option<()> {
        assert_eq!(messages.len(), degree * lanes);
        let token = X64V4Token::summon()?;
        x86::min_sum_striped_f32_v4(token, messages, degree, lanes, normalization, offset);
        Some(())
    }
}

/// Direct aarch64 `NEON` kernel entry points when supported on the host.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub mod neon {
    use crate::kernel::aarch64;
    use archmage::{NeonToken, SimdToken as _};

    /// Run `canonicalize_i8` under `NeonToken`.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = NeonToken::summon()?;
        aarch64::canonicalize_i8_neon(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `NeonToken`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = NeonToken::summon()?;
        aarch64::add_assign_i8_neon(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `NeonToken`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = NeonToken::summon()?;
        aarch64::sub_assign_i8_neon(token, dst, src);
        Some(())
    }

    /// Run `add_assign_i16` under `NeonToken`.
    pub fn add_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = NeonToken::summon()?;
        aarch64::add_assign_i16_neon(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i16` under `NeonToken`.
    pub fn sub_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = NeonToken::summon()?;
        aarch64::sub_assign_i16_neon(token, dst, src);
        Some(())
    }

    /// Run `all_finite_i8` under `NeonToken`.
    #[must_use]
    pub fn all_finite_i8(values: &[i8]) -> Option<bool> {
        let token = NeonToken::summon()?;
        Some(aarch64::all_finite_i8_neon(token, values))
    }

    /// Run `hard_into_i8` under `NeonToken`.
    pub fn hard_into_i8(values: &[i8], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = NeonToken::summon()?;
        aarch64::hard_into_i8_neon(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `NeonToken`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = NeonToken::summon()?;
        aarch64::magnitudes_into_i8_neon(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `NeonToken`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = NeonToken::summon()?;
        aarch64::min_sum_i8_neon(token, messages, normalization, offset);
        Some(())
    }

    /// Run `hadamard_f32` under `NeonToken`.
    pub fn hadamard_f32(values: &mut [f32]) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = NeonToken::summon()?;
        aarch64::hadamard_f32_neon(token, values);
        Some(())
    }
}

/// Direct `wasm32` SIMD128 kernel entry points when enabled.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm128 {
    use crate::kernel::wasm;
    use archmage::{SimdToken as _, Wasm128Token};

    /// Run `canonicalize_i8` under `Wasm128Token`.
    pub fn canonicalize_i8(values: &mut [i8]) -> Option<()> {
        let token = Wasm128Token::summon()?;
        wasm::canonicalize_i8_wasm(token, values);
        Some(())
    }

    /// Run `add_assign_i8` under `Wasm128Token`.
    pub fn add_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = Wasm128Token::summon()?;
        wasm::add_assign_i8_wasm(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i8` under `Wasm128Token`.
    pub fn sub_assign_i8(dst: &mut [i8], src: &[i8]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = Wasm128Token::summon()?;
        wasm::sub_assign_i8_wasm(token, dst, src);
        Some(())
    }

    /// Run `add_assign_i16` under `Wasm128Token`.
    pub fn add_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = Wasm128Token::summon()?;
        wasm::add_assign_i16_wasm(token, dst, src);
        Some(())
    }

    /// Run `sub_assign_i16` under `Wasm128Token`.
    pub fn sub_assign_i16(dst: &mut [i16], src: &[i16]) -> Option<()> {
        assert_eq!(dst.len(), src.len());
        let token = Wasm128Token::summon()?;
        wasm::sub_assign_i16_wasm(token, dst, src);
        Some(())
    }

    /// Run `all_finite_i8` under `Wasm128Token`.
    #[must_use]
    pub fn all_finite_i8(values: &[i8]) -> Option<bool> {
        let token = Wasm128Token::summon()?;
        Some(wasm::all_finite_i8_wasm(token, values))
    }

    /// Run `hard_into_i8` under `Wasm128Token`.
    pub fn hard_into_i8(values: &[i8], bits: &mut [u8]) -> Option<()> {
        assert_eq!(values.len(), bits.len());
        let token = Wasm128Token::summon()?;
        wasm::hard_into_i8_wasm(token, values, bits);
        Some(())
    }

    /// Run `magnitudes_into_i8` under `Wasm128Token`.
    pub fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) -> Option<()> {
        assert_eq!(values.len(), out.len());
        let token = Wasm128Token::summon()?;
        wasm::magnitudes_into_i8_wasm(token, values, out);
        Some(())
    }

    /// Run `min_sum_i8` under `Wasm128Token`.
    pub fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) -> Option<()> {
        let token = Wasm128Token::summon()?;
        wasm::min_sum_i8_wasm(token, messages, normalization, offset);
        Some(())
    }

    /// Run `hadamard_f32` under `Wasm128Token`.
    pub fn hadamard_f32(values: &mut [f32]) -> Option<()> {
        assert!(!values.is_empty() && values.len().is_power_of_two());
        let token = Wasm128Token::summon()?;
        wasm::hadamard_f32_wasm(token, values);
        Some(())
    }
}
