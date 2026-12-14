//! Portable reference scalar kernels for all metric operations.

use crate::llr::Llr;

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
pub(crate) fn i8_check_state(messages: &[i8]) -> I8CheckState {
    let mut min1 = u8::MAX;
    let mut min2 = u8::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    for (idx, &raw) in messages.iter().enumerate() {
        let c = raw.canonicalize();
        negative_parity ^= c.is_negative();
        #[allow(clippy::cast_sign_loss)]
        let mag = c.magnitude() as u8;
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
pub(crate) fn adjusted_i8_mag(source: u8, normalization: f32, offset: f32) -> i8 {
    if source == 127 {
        return 127;
    }
    let scaled = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<i8 as Llr>::MAX));
    #[allow(clippy::cast_possible_truncation)]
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
    for (rel, out) in slice.iter_mut().enumerate() {
        let mag = if start + rel == state.min_index {
            m2
        } else {
            m1
        };
        let negative = state.negative_parity ^ out.is_negative();
        *out = if negative { -mag } else { mag };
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
pub(crate) fn i16_check_state(messages: &[i16]) -> I16CheckState {
    let mut min1 = i16::MAX;
    let mut min2 = i16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    for (idx, &raw) in messages.iter().enumerate() {
        let c = raw.canonicalize();
        negative_parity ^= c.is_negative();
        let mag = c.magnitude();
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
pub(crate) fn adjusted_i16_mag(source: i16, normalization: f32, offset: f32) -> i16 {
    if source == <i16 as Llr>::INFINITY {
        return <i16 as Llr>::INFINITY;
    }
    let scaled = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<i16 as Llr>::MAX));
    #[allow(clippy::cast_possible_truncation)]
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
    for (rel, out) in slice.iter_mut().enumerate() {
        let mag = if start + rel == state.min_index {
            m2
        } else {
            m1
        };
        let negative = state.negative_parity ^ out.is_negative();
        *out = if negative { -mag } else { mag };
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
fn adjusted_f32_mag(source: f32, normalization: f32, offset: f32) -> f32 {
    if source.is_infinite() {
        return f32::INFINITY;
    }
    #[allow(clippy::cast_possible_truncation)]
    let mag = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
        .min(f64::from(<f32 as Llr>::MAX)) as f32;
    mag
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
        let c = raw.canonicalize();
        negative_parity ^= c.is_negative();
        let mag = c.magnitude();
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
    for (idx, out) in messages.iter_mut().enumerate() {
        let mag = if idx == min_index { m2 } else { m1 };
        let negative = negative_parity ^ (*out < 0.0);
        *out = if negative && mag != 0.0 {
            -mag
        } else if mag.is_infinite() {
            f32::INFINITY
        } else {
            mag
        };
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
