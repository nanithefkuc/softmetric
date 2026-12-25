//! Portable reference scalar kernels for all metric operations.

use crate::llr::Llr;
use crate::math;

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn finite_scaled_to_i8(scaled: f64) -> i8 {
    let clamped = scaled.clamp(-63.0, 63.0) as f32;
    let c = f64::from(clamped);
    let bias = if c < 0.0 { -0.5 } else { 0.5 };
    (c + bias) as i8
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn finite_scaled_to_i16(scaled: f64) -> i16 {
    let clamped = scaled.clamp(-16_383.0, 16_383.0) as f32;
    let c = f64::from(clamped);
    let bias = if c < 0.0 { -0.5 } else { 0.5 };
    (c + bias) as i16
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn finite_scaled_to_f32(scaled: f64) -> f32 {
    let bound = f64::from(<f32 as Llr>::MAX);
    let clamped = scaled.clamp(-bound, bound) as f32;
    if clamped == 0.0 { 0.0 } else { clamped }
}

#[inline]
pub(crate) fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0
        } else if llr == f32::INFINITY {
            <i8 as Llr>::INFINITY
        } else if llr == f32::NEG_INFINITY {
            -<i8 as Llr>::INFINITY
        } else {
            finite_scaled_to_i8(f64::from(llr) * scale_f64)
        };
    }
}

#[inline]
pub(crate) fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0
        } else if llr == f32::INFINITY {
            <i16 as Llr>::INFINITY
        } else if llr == f32::NEG_INFINITY {
            -<i16 as Llr>::INFINITY
        } else {
            finite_scaled_to_i16(f64::from(llr) * scale_f64)
        };
    }
}

#[inline]
pub(crate) fn uniform_quantize_f32(scale: f32, input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0.0
        } else if llr == f32::INFINITY {
            f32::INFINITY
        } else if llr == f32::NEG_INFINITY {
            f32::NEG_INFINITY
        } else {
            finite_scaled_to_f32(f64::from(llr) * scale_f64)
        };
    }
}

#[inline]
pub(crate) fn quasi_quantize_i8(
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    let threshold_f64 = f64::from(threshold);
    let growth_f64 = f64::from(growth);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0
        } else if llr == f32::INFINITY {
            <i8 as Llr>::INFINITY
        } else if llr == f32::NEG_INFINITY {
            -<i8 as Llr>::INFINITY
        } else {
            let scaled = f64::from(llr.abs()) * scale_f64;
            let mag = if scaled <= threshold_f64 {
                scaled
            } else {
                threshold_f64 + (scaled - threshold_f64) / growth_f64
            };
            finite_scaled_to_i8(if llr < 0.0 { -mag } else { mag })
        };
    }
}

#[inline]
pub(crate) fn quasi_quantize_i16(
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    let threshold_f64 = f64::from(threshold);
    let growth_f64 = f64::from(growth);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0
        } else if llr == f32::INFINITY {
            <i16 as Llr>::INFINITY
        } else if llr == f32::NEG_INFINITY {
            -<i16 as Llr>::INFINITY
        } else {
            let scaled = f64::from(llr.abs()) * scale_f64;
            let mag = if scaled <= threshold_f64 {
                scaled
            } else {
                threshold_f64 + (scaled - threshold_f64) / growth_f64
            };
            finite_scaled_to_i16(if llr < 0.0 { -mag } else { mag })
        };
    }
}

#[inline]
pub(crate) fn quasi_quantize_f32(
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [f32],
) {
    debug_assert_eq!(input.len(), output.len());
    let scale_f64 = f64::from(scale);
    let threshold_f64 = f64::from(threshold);
    let growth_f64 = f64::from(growth);
    for (&llr, dst) in input.iter().zip(output) {
        *dst = if llr.is_nan() {
            0.0
        } else if llr == f32::INFINITY {
            f32::INFINITY
        } else if llr == f32::NEG_INFINITY {
            f32::NEG_INFINITY
        } else {
            let scaled = f64::from(llr.abs()) * scale_f64;
            let mag = if scaled <= threshold_f64 {
                scaled
            } else {
                threshold_f64 + (scaled - threshold_f64) / growth_f64
            };
            finite_scaled_to_f32(if llr < 0.0 { -mag } else { mag })
        };
    }
}

#[inline]
pub(crate) fn canonicalize_in_place<L: Llr>(values: &mut [L]) {
    for slot in values {
        *slot = slot.canonicalize();
    }
}

#[inline]
pub(crate) fn add_assign<L: Llr>(dst: &mut [L], src: &[L]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.add_sat(s);
    }
}

#[inline]
pub(crate) fn sub_assign<L: Llr>(dst: &mut [L], src: &[L]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.sub_sat(s);
    }
}

#[inline]
#[must_use]
pub(crate) fn all_finite<L: Llr>(values: &[L]) -> bool {
    values.iter().all(|v| !v.is_infinite())
}

#[inline]
#[must_use]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// Returns the lowest index whose value equals mathematical zero (`+0.0` or `-0.0`).
#[inline]
#[must_use]
pub(crate) fn find_first_zero_f32(values: &[f32]) -> Option<usize> {
    values.iter().position(|&v| v == 0.0)
}

/// Find the lowest-index mathematical zero (`+0.0` or `-0.0`) in each row of
/// length `order` and write `convert(index)` into the corresponding element of `out`.
#[inline]
pub(crate) fn argmax_zero_rows_f32<T, F: Fn(usize) -> T>(
    values: &[f32],
    order: usize,
    out: &mut [T],
    convert: F,
) {
    for (row, dst) in values.chunks_exact(order).zip(out.iter_mut()) {
        let best = find_first_zero_f32(row)
            .expect("validated normalized q-ary row contains exact 0.0 maximum");
        *dst = convert(best);
    }
}

#[inline]
pub(crate) fn hard_into<L: Llr>(values: &[L], bits: &mut [u8]) {
    debug_assert_eq!(values.len(), bits.len());
    for (&val, bit) in values.iter().zip(bits) {
        *bit = u8::from(val.is_negative());
    }
}

#[inline]
pub(crate) fn magnitudes_into<L: Llr>(values: &[L], out: &mut [L]) {
    debug_assert_eq!(values.len(), out.len());
    for (&val, dst) in values.iter().zip(out) {
        *dst = val.magnitude();
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct I8CheckState {
    pub(crate) min_index: usize,
    pub(crate) min1: u8,
    pub(crate) min2: u8,
    pub(crate) negative_parity: bool,
}

#[inline]
#[allow(clippy::cast_sign_loss)]
pub(crate) fn i8_canon_sign_mag(raw: i8) -> (bool, u8) {
    if raw == 127 {
        (false, 127)
    } else if raw == -127 {
        (true, 127)
    } else if raw < 0 {
        (true, raw.unsigned_abs().min(63))
    } else {
        (false, (raw as u8).min(63))
    }
}

#[inline]
pub(crate) fn i8_check_state(messages: &[i8]) -> I8CheckState {
    let mut min1 = u8::MAX;
    let mut min2 = u8::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    for (idx, &raw) in messages.iter().enumerate() {
        let (is_neg, mag) = i8_canon_sign_mag(raw);
        negative_parity ^= is_neg;
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            min_index = idx;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    I8CheckState {
        min_index,
        min1,
        min2,
        negative_parity,
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn adjusted_i8_mag(source: u8, normalization: f32, offset: f32) -> i8 {
    if source == 127 {
        return 127;
    }
    if normalization == 1.0 {
        if offset == 0.0 {
            return source as i8;
        }
        if offset.trunc() == offset {
            let off = if offset >= 63.0 { 63u8 } else { offset as u8 };
            return source.saturating_sub(off) as i8;
        }
    }
    let scaled = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<i8 as Llr>::MAX));
    <i8 as Llr>::from_f32(scaled as f32)
}

#[inline]
pub(crate) fn write_i8_from_state(
    slice: &mut [i8],
    start: usize,
    state: I8CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let min_rel = state
        .min_index
        .checked_sub(start)
        .filter(|&r| r < slice.len());
    let min_was_neg = min_rel.map(|r| slice[r] < 0);
    for out in slice.iter_mut() {
        let negative = state.negative_parity ^ (*out < 0);
        *out = if negative { -m1 } else { m1 };
    }
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        slice[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

pub(crate) fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) {
    if messages.is_empty() {
        return;
    }
    if messages.len() == 1 {
        messages[0] = <i8 as Llr>::INFINITY;
        return;
    }
    let state = i8_check_state(messages);
    write_i8_from_state(messages, 0, state, normalization, offset);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct I16CheckState {
    pub(crate) min_index: usize,
    pub(crate) min1: i16,
    pub(crate) min2: i16,
    pub(crate) negative_parity: bool,
}

#[inline]
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
pub(crate) fn i16_canon_sign_mag(raw: i16) -> (bool, i16) {
    if raw == 32_767 {
        (false, 32_767)
    } else if raw == -32_767 {
        (true, 32_767)
    } else if raw < 0 {
        (true, raw.unsigned_abs().min(16_383) as i16)
    } else {
        (false, raw.min(16_383))
    }
}

#[inline]
pub(crate) fn i16_check_state(messages: &[i16]) -> I16CheckState {
    let mut min1 = i16::MAX;
    let mut min2 = i16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    for (idx, &raw) in messages.iter().enumerate() {
        let (is_neg, mag) = i16_canon_sign_mag(raw);
        negative_parity ^= is_neg;
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            min_index = idx;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    I16CheckState {
        min_index,
        min1,
        min2,
        negative_parity,
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn adjusted_i16_mag(source: i16, normalization: f32, offset: f32) -> i16 {
    if source == <i16 as Llr>::INFINITY {
        return <i16 as Llr>::INFINITY;
    }
    if normalization == 1.0 {
        if offset == 0.0 {
            return source;
        }
        if offset.trunc() == offset {
            let off = if offset >= 16_383.0 {
                16_383i16
            } else {
                offset as i16
            };
            return source.saturating_sub(off).max(0);
        }
    }
    let scaled = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<i16 as Llr>::MAX));
    <i16 as Llr>::from_f32(scaled as f32)
}

#[inline]
pub(crate) fn write_i16_from_state(
    slice: &mut [i16],
    start: usize,
    state: I16CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i16_mag(state.min1, normalization, offset);
    let m2 = adjusted_i16_mag(state.min2, normalization, offset);
    let min_rel = state
        .min_index
        .checked_sub(start)
        .filter(|&r| r < slice.len());
    let min_was_neg = min_rel.map(|r| slice[r] < 0);
    for out in slice.iter_mut() {
        let negative = state.negative_parity ^ (*out < 0);
        *out = if negative { -m1 } else { m1 };
    }
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        slice[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

pub(crate) fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) {
    if messages.is_empty() {
        return;
    }
    if messages.len() == 1 {
        messages[0] = <i16 as Llr>::INFINITY;
        return;
    }
    let state = i16_check_state(messages);
    write_i16_from_state(messages, 0, state, normalization, offset);
}

#[inline]
pub(crate) fn adjusted_f32_mag(source: f32, normalization: f32, offset: f32) -> f32 {
    if source.is_infinite() {
        return f32::INFINITY;
    }
    #[allow(clippy::cast_possible_truncation)]
    let mag = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<f32 as Llr>::MAX)) as f32;
    mag
}

#[inline]
pub(crate) fn f32_canon_sign_mag(raw: f32) -> (bool, f32) {
    if raw.is_nan() || raw == 0.0 {
        (false, 0.0)
    } else if raw.is_infinite() {
        (raw < 0.0, f32::INFINITY)
    } else {
        (raw < 0.0, raw.abs().min(<f32 as Llr>::MAX))
    }
}

pub(crate) fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) {
    if messages.is_empty() {
        return;
    }
    if messages.len() == 1 {
        messages[0] = <f32 as Llr>::INFINITY;
        return;
    }
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    for (idx, &raw) in messages.iter().enumerate() {
        let (is_neg, mag) = f32_canon_sign_mag(raw);
        negative_parity ^= is_neg;
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            min_index = idx;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    let m1 = adjusted_f32_mag(min1, normalization, offset);
    let m2 = adjusted_f32_mag(min2, normalization, offset);
    let m1_pos = if m1.is_infinite() { f32::INFINITY } else { m1 };
    let m1_neg = if m1 == 0.0 { 0.0 } else { -m1 };
    let min_was_neg = messages[min_index] < 0.0;
    for out in messages.iter_mut() {
        let negative = negative_parity ^ (*out < 0.0);
        *out = if negative { m1_neg } else { m1_pos };
    }
    messages[min_index] = if negative_parity ^ min_was_neg {
        if m2 == 0.0 { 0.0 } else { -m2 }
    } else if m2.is_infinite() {
        f32::INFINITY
    } else {
        m2
    };
}

/// Scalar striped min-sum over columns `col_start..col_end` with stride `lanes`.
pub(crate) fn min_sum_striped_i8_range(
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    col_start: usize,
    col_end: usize,
    normalization: f32,
    offset: f32,
) {
    if degree == 0 || col_start >= col_end {
        return;
    }
    if degree == 1 {
        messages[col_start..col_end].fill(<i8 as Llr>::INFINITY);
        return;
    }
    for col in col_start..col_end {
        let mut min1 = u8::MAX;
        let mut min2 = u8::MAX;
        let mut min_index = 0usize;
        let mut negative_parity = false;
        for edge in 0..degree {
            let raw = messages[edge * lanes + col];
            let (is_neg, mag) = i8_canon_sign_mag(raw);
            negative_parity ^= is_neg;
            if mag < min1 {
                min2 = min1;
                min1 = mag;
                min_index = edge;
            } else if mag < min2 {
                min2 = mag;
            }
        }
        let m1 = adjusted_i8_mag(min1, normalization, offset);
        let m2 = adjusted_i8_mag(min2, normalization, offset);
        let min_was_neg = messages[min_index * lanes + col] < 0;
        for edge in 0..degree {
            let slot = &mut messages[edge * lanes + col];
            let neg = negative_parity ^ (*slot < 0);
            *slot = if neg { -m1 } else { m1 };
        }
        messages[min_index * lanes + col] = if negative_parity ^ min_was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[inline]
pub(crate) fn min_sum_striped_i8(
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    min_sum_striped_i8_range(messages, degree, lanes, 0, lanes, normalization, offset);
}

/// Scalar striped min-sum over columns `col_start..col_end` with stride `lanes`.
pub(crate) fn min_sum_striped_i16_range(
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    col_start: usize,
    col_end: usize,
    normalization: f32,
    offset: f32,
) {
    if degree == 0 || col_start >= col_end {
        return;
    }
    if degree == 1 {
        messages[col_start..col_end].fill(<i16 as Llr>::INFINITY);
        return;
    }
    for col in col_start..col_end {
        let mut min1 = i16::MAX;
        let mut min2 = i16::MAX;
        let mut min_index = 0usize;
        let mut negative_parity = false;
        for edge in 0..degree {
            let raw = messages[edge * lanes + col];
            let (is_neg, mag) = i16_canon_sign_mag(raw);
            negative_parity ^= is_neg;
            if mag < min1 {
                min2 = min1;
                min1 = mag;
                min_index = edge;
            } else if mag < min2 {
                min2 = mag;
            }
        }
        let m1 = adjusted_i16_mag(min1, normalization, offset);
        let m2 = adjusted_i16_mag(min2, normalization, offset);
        let min_was_neg = messages[min_index * lanes + col] < 0;
        for edge in 0..degree {
            let slot = &mut messages[edge * lanes + col];
            let neg = negative_parity ^ (*slot < 0);
            *slot = if neg { -m1 } else { m1 };
        }
        messages[min_index * lanes + col] = if negative_parity ^ min_was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[inline]
pub(crate) fn min_sum_striped_i16(
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    min_sum_striped_i16_range(messages, degree, lanes, 0, lanes, normalization, offset);
}

/// Scalar striped min-sum over columns `col_start..col_end` with stride `lanes`.
pub(crate) fn min_sum_striped_f32_range(
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    col_start: usize,
    col_end: usize,
    normalization: f32,
    offset: f32,
) {
    if degree == 0 || col_start >= col_end {
        return;
    }
    if degree == 1 {
        messages[col_start..col_end].fill(<f32 as Llr>::INFINITY);
        return;
    }
    for col in col_start..col_end {
        let mut min1 = f32::INFINITY;
        let mut min2 = f32::INFINITY;
        let mut min_index = 0usize;
        let mut negative_parity = false;
        for edge in 0..degree {
            let raw = messages[edge * lanes + col];
            let (is_neg, mag) = f32_canon_sign_mag(raw);
            negative_parity ^= is_neg;
            if mag < min1 {
                min2 = min1;
                min1 = mag;
                min_index = edge;
            } else if mag < min2 {
                min2 = mag;
            }
        }
        let m1 = adjusted_f32_mag(min1, normalization, offset);
        let m2 = adjusted_f32_mag(min2, normalization, offset);
        let m1_pos = if m1.is_infinite() { f32::INFINITY } else { m1 };
        let m1_neg = if m1 == 0.0 { 0.0 } else { -m1 };
        let min_was_neg = messages[min_index * lanes + col] < 0.0;
        for edge in 0..degree {
            let slot = &mut messages[edge * lanes + col];
            let neg = negative_parity ^ (*slot < 0.0);
            *slot = if neg { m1_neg } else { m1_pos };
        }
        messages[min_index * lanes + col] = if negative_parity ^ min_was_neg {
            if m2 == 0.0 { 0.0 } else { -m2 }
        } else if m2.is_infinite() {
            f32::INFINITY
        } else {
            m2
        };
    }
}

#[inline]
pub(crate) fn min_sum_striped_f32(
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    min_sum_striped_f32_range(messages, degree, lanes, 0, lanes, normalization, offset);
}

/// Scalar fast-path `SPA` transform on validated magnitudes in `[0.02, 18.0]`.
#[inline]
pub(crate) fn spa_fast_f64(scratch: &mut [f64]) {
    let mut prod = 1.0f64;
    for slot in scratch.iter_mut() {
        let e = math::exp_f64(-*slot);
        let t = (1.0 - e) / (1.0 + e);
        *slot = t;
        prod *= t;
    }
    for slot in scratch.iter_mut() {
        let p = prod / *slot;
        *slot = math::ln_f64((1.0 + p) / (1.0 - p));
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn normalize_log_into_f32(src: &[f32], max: f32, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let max_f64 = f64::from(max);
    for (&v, d) in src.iter().zip(dst.iter_mut()) {
        if v == f32::NEG_INFINITY {
            *d = f32::NEG_INFINITY;
        } else {
            let diff = (f64::from(v) - max_f64) as f32;
            if diff == 0.0 {
                *d = 0.0;
            } else if diff == f32::NEG_INFINITY {
                *d = -f32::MAX;
            } else {
                *d = diff;
            }
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn normalize_log_in_place_f32(values: &mut [f32], max: f32) {
    let max_f64 = f64::from(max);
    for slot in values.iter_mut() {
        let v = *slot;
        if v == f32::NEG_INFINITY {
            *slot = f32::NEG_INFINITY;
        } else {
            let diff = (f64::from(v) - max_f64) as f32;
            if diff == 0.0 {
                *slot = 0.0;
            } else if diff == f32::NEG_INFINITY {
                *slot = -f32::MAX;
            } else {
                *slot = diff;
            }
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn probabilities_to_log_f32(probs: &[f32], max_p: f32, dst: &mut [f32]) {
    debug_assert_eq!(probs.len(), dst.len());
    let ln_max = math::ln_f64(f64::from(max_p));
    for (&p, d) in probs.iter().zip(dst.iter_mut()) {
        if p == 0.0 {
            *d = f32::NEG_INFINITY;
        } else if p == max_p {
            *d = 0.0;
        } else {
            let diff = (math::ln_f64(f64::from(p)) - ln_max) as f32;
            *d = if diff == 0.0 { 0.0 } else { diff };
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn log_to_probabilities_f32(log: &[f32], max: f32, out: &mut [f32]) {
    debug_assert_eq!(log.len(), out.len());
    let max_f64 = f64::from(max);
    let len = log.len();
    if len <= 256 {
        let mut buf = [0.0f64; 256];
        let mut sum = 0.0f64;
        for (&v, slot) in log.iter().zip(buf[..len].iter_mut()) {
            if v != f32::NEG_INFINITY {
                let shifted = f64::from(v) - max_f64;
                if shifted > -104.5 {
                    let e = math::exp_f64(shifted);
                    *slot = e;
                    sum += e;
                }
            }
        }
        let inv_sum = 1.0 / sum;
        for (&e, dst) in buf[..len].iter().zip(out.iter_mut()) {
            *dst = ((e * inv_sum) as f32).clamp(0.0, 1.0);
        }
        return;
    }
    let mut sum = 0.0f64;
    for (&v, dst) in log.iter().zip(out.iter_mut()) {
        if v == f32::NEG_INFINITY {
            *dst = 0.0;
        } else {
            let shifted = f64::from(v) - max_f64;
            if shifted <= -104.5 {
                *dst = 0.0;
            } else {
                let e = math::exp_f64(shifted);
                sum += e;
                *dst = e as f32;
            }
        }
    }
    let inv_sum = 1.0 / sum;
    for dst in out.iter_mut() {
        *dst = ((f64::from(*dst) * inv_sum) as f32).clamp(0.0, 1.0);
    }
}

/// Ascending radix-2 Walsh–Hadamard butterfly stage starting from `start_half`.
pub(crate) fn hadamard_from_half(values: &mut [f32], mut half: usize) {
    while half < values.len() {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                let a = *l;
                let b = *r;
                *l = a + b;
                *r = a - b;
            }
        }
        half *= 2;
    }
}

/// Scalar radix-2 Walsh–Hadamard transform over all stages `half = 1..values.len()`.
#[inline]
pub(crate) fn hadamard(values: &mut [f32]) {
    debug_assert!(!values.is_empty() && values.len().is_power_of_two());
    hadamard_from_half(values, 1);
}
