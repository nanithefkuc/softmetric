//! Bulk binary LLR kernels, check-node extrinsic updates, and Polar helpers.

use crate::kernel;
use crate::llr::{Evidence, Llr};
use crate::math;
use alloc::vec;

/// Canonicalize every LLR element in place (`NaN -> 0.0`, gap integers clamped
/// to `±L::MAX`, exact `±L::INFINITY` preserved).
#[inline]
pub fn canonicalize_in_place<L: Llr>(values: &mut [L]) {
    L::dispatch_canonicalize_in_place(values);
}

/// Sentinel-aware saturating elementwise addition: `dst[i] = dst[i].add_sat(src[i])`.
///
/// # Panics
///
/// Panics if `dst.len() != src.len()`.
#[inline]
#[track_caller]
pub fn add_assign<L: Llr>(dst: &mut [L], src: &[L]) {
    assert_eq!(dst.len(), src.len(), "add_assign: slice length mismatch");
    L::dispatch_add_assign(dst, src);
}

/// Sentinel-aware saturating elementwise subtraction: `dst[i] = dst[i].sub_sat(src[i])`.
///
/// # Panics
///
/// Panics if `dst.len() != src.len()`.
#[inline]
#[track_caller]
pub fn sub_assign<L: Llr>(dst: &mut [L], src: &[L]) {
    assert_eq!(dst.len(), src.len(), "sub_assign: slice length mismatch");
    L::dispatch_sub_assign(dst, src);
}

/// Returns `true` iff every element is finite (`!v.is_infinite()` for integers;
/// `v.is_finite()` for `f32`, rejecting `NaN` and `±INFINITY`).
#[inline]
#[must_use]
pub fn all_finite<L: Llr>(values: &[L]) -> bool {
    L::dispatch_all_finite(values)
}

/// Write hard bit decisions (`1` iff `val.is_negative()`, `0` on ties or `NaN`) into `bits`.
///
/// # Panics
///
/// Panics if `values.len() != bits.len()`.
#[inline]
#[track_caller]
pub fn hard_into<L: Llr>(values: &[L], bits: &mut [u8]) {
    assert_eq!(values.len(), bits.len(), "hard_into: slice length mismatch");
    L::dispatch_hard_into(values, bits);
}

/// Write canonical absolute magnitudes (`L::INFINITY` preserved for either sentinel) into `out`.
///
/// # Panics
///
/// Panics if `values.len() != out.len()`.
#[inline]
#[track_caller]
pub fn magnitudes_into<L: Llr>(values: &[L], out: &mut [L]) {
    assert_eq!(
        values.len(),
        out.len(),
        "magnitudes_into: slice length mismatch"
    );
    L::dispatch_magnitudes_into(values, out);
}

/// Normalized/offset min-sum single-parity-check extrinsic update in place.
///
/// Degree-0 slices are no-ops; degree-1 slices set the sole edge to
/// `+L::INFINITY` (forcing bit `0`). For `deg >= 2`, applies offset subtraction
/// before normalization scaling and preserves known-bit sentinel outcomes.
///
/// # Panics
///
/// Panics unless `0.0 < normalization <= 1.0` and finite `offset >= 0.0`.
#[track_caller]
pub fn min_sum_extrinsic<L: Llr>(messages: &mut [L], normalization: f32, offset: f32) {
    assert!(
        normalization.is_finite() && normalization > 0.0 && normalization <= 1.0,
        "normalization must be finite and in (0, 1]"
    );
    assert!(
        offset.is_finite() && offset >= 0.0,
        "offset must be finite and nonnegative"
    );
    L::dispatch_min_sum(messages, normalization, offset);
}

/// Striped inter-frame normalized/offset min-sum single-parity-check update in place.
///
/// Treats `messages` as `degree` contiguous edge slabs of `lanes` independent
/// frames (`messages[edge * lanes + lane]`). Each frame column is updated
/// identically to [`min_sum_extrinsic`] over its `degree` edges without heap
/// allocation.
///
/// When `degree == 0` or `lanes == 0`, this is a no-op. When `degree == 1`,
/// every lane in the sole edge slab is set to `+L::INFINITY`.
///
/// # Panics
///
/// Panics if `degree * lanes` overflows `usize`, if
/// `messages.len() != degree * lanes`, unless `0.0 < normalization <= 1.0`, or
/// unless `offset` is finite and nonnegative.
#[track_caller]
pub fn min_sum_extrinsic_striped<L: Llr>(
    messages: &mut [L],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    let expected = degree
        .checked_mul(lanes)
        .expect("min_sum_extrinsic_striped: degree * lanes overflow");
    assert_eq!(
        messages.len(),
        expected,
        "min_sum_extrinsic_striped: slice length mismatch"
    );
    assert!(
        normalization.is_finite() && normalization > 0.0 && normalization <= 1.0,
        "normalization must be finite and in (0, 1]"
    );
    assert!(
        offset.is_finite() && offset >= 0.0,
        "offset must be finite and nonnegative"
    );
    L::dispatch_min_sum_striped(messages, degree, lanes, normalization, offset);
}

/// Exact single-parity binary boxplus in the LLR domain, evaluated in `f64`
/// without intermediate `tanh` clipping.
///
/// Canonicalizes inputs first; `0.0` (erasure) annihilates to `0.0`; `±∞`
/// combined with nonzero input preserves the opposite input's magnitude and
/// XOR sign.
#[inline]
#[must_use]
pub fn boxplus_exact(a: f32, b: f32) -> f32 {
    let ca = a.canonicalize();
    let cb = b.canonicalize();
    let out = boxplus_f64(f64::from(ca), f64::from(cb));
    if out.is_infinite() {
        #[allow(clippy::cast_possible_truncation)]
        {
            out as f32
        }
    } else {
        #[allow(clippy::cast_possible_truncation)]
        (out as f32).canonicalize()
    }
}

/// Min-sum approximation of single-parity binary boxplus:
/// `sgn(a) * sgn(b) * min(|a|, |b|)` with canonicalized inputs.
#[inline]
#[must_use]
pub fn boxplus_min_sum(a: f32, b: f32) -> f32 {
    let ca = a.canonicalize();
    let cb = b.canonicalize();
    if ca == 0.0 || cb == 0.0 {
        return 0.0;
    }
    let negative = ca.is_sign_negative() ^ cb.is_sign_negative();
    let mag = ca.abs().min(cb.abs());
    if negative { -mag } else { mag }
}

/// Polar `g` variable combination `b + (-1)^(bit & 1) * a` with sentinel-aware
/// saturating arithmetic.
#[inline]
#[must_use]
pub fn combine(a: f32, b: f32, bit: u8) -> f32 {
    if bit & 1 == 0 {
        b.add_sat(a)
    } else {
        b.sub_sat(a)
    }
}

#[inline]
fn boxplus_f64(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let negative = a.is_sign_negative() ^ b.is_sign_negative();
    let abs_a = a.abs();
    let abs_b = b.abs();
    let mag = if abs_a.is_infinite() && abs_b.is_infinite() {
        f64::INFINITY
    } else if abs_a.is_infinite() {
        abs_b
    } else if abs_b.is_infinite() {
        abs_a
    } else {
        let min_ab = abs_a.min(abs_b);
        let sum = abs_a + abs_b;
        let diff = (abs_a - abs_b).abs();
        (min_ab + math::log1p_exp_neg_f64(sum) - math::log1p_exp_neg_f64(diff)).max(0.0)
    };
    if mag == 0.0 {
        0.0
    } else if negative {
        -mag
    } else {
        mag
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn project_scaled_f64<L: Llr>(value: f64, scale: f64) -> L {
    if value == f64::INFINITY {
        return L::INFINITY;
    }
    if value == f64::NEG_INFINITY {
        return L::INFINITY.neg_sat();
    }
    // Finite physical boxplus results cannot legitimately become sentinels:
    // saturate any finite overflow strictly into [-L::MAX, L::MAX].
    let scaled = value * scale;
    let bound = f64::from(L::MAX.to_f32());
    if scaled >= bound {
        return L::MAX;
    }
    if scaled <= -bound {
        return L::MAX.neg_sat();
    }
    L::from_f32(scaled as f32)
}

/// Exact single-parity sum-product extrinsic update in place without linear
/// dequantization scaling (`scale = 1.0`).
///
/// Degrees up to `64` use stack scratch and never heap-allocate.
pub fn sum_product_extrinsic<L: Llr>(messages: &mut [L]) {
    sum_product_extrinsic_scaled(messages, 1.0);
}

/// Exact unscaled single-parity sum-product extrinsic update reusing caller
/// `scratch` (`scratch.len() >= messages.len()` when `messages.len() >= 2`).
///
/// # Panics
///
/// Panics if `messages.len() >= 2` and `scratch.len() < messages.len()`.
#[track_caller]
pub fn sum_product_extrinsic_with_scratch<L: Llr>(messages: &mut [L], scratch: &mut [f64]) {
    sum_product_extrinsic_scaled_with_scratch(messages, 1.0, scratch);
}

/// Exact single-parity sum-product extrinsic update for linearly quantized LLRs
/// represented in units of `scale` representation units per natural LLR unit.
///
/// Finite output overflow after rescaling by `scale` saturates strictly to
/// `±L::MAX`, never fabricating known-bit `±L::INFINITY` sentinels. Only
/// linearly quantized inputs are meaningful for `scale != 1.0`; this does not
/// invert quasi-uniform quantization. Degrees up to `64` use stack scratch and
/// never heap-allocate.
///
/// # Panics
///
/// Panics unless `scale` is finite and strictly positive.
#[track_caller]
pub fn sum_product_extrinsic_scaled<L: Llr>(messages: &mut [L], scale: f32) {
    assert!(
        scale.is_finite() && scale > 0.0,
        "sum_product_extrinsic_scaled: scale must be finite and positive"
    );
    let n = messages.len();
    if n <= 64 {
        let mut scratch = [0.0f64; 64];
        sum_product_extrinsic_scaled_with_scratch(messages, scale, &mut scratch[..n]);
        return;
    }
    let mut scratch = vec![0.0f64; n];
    sum_product_extrinsic_scaled_with_scratch(messages, scale, &mut scratch);
}

/// Allocation-free variant of [`sum_product_extrinsic_scaled`] reusing caller
/// `scratch` (`scratch.len() >= messages.len()` when `messages.len() >= 2`).
///
/// # Panics
///
/// Panics unless `scale` is finite and strictly positive, or if
/// `messages.len() >= 2` and `scratch.len() < messages.len()`.
#[track_caller]
pub fn sum_product_extrinsic_scaled_with_scratch<L: Llr>(
    messages: &mut [L],
    scale: f32,
    scratch: &mut [f64],
) {
    assert!(
        scale.is_finite() && scale > 0.0,
        "sum_product_extrinsic_scaled_with_scratch: scale must be finite and positive"
    );
    let n = messages.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        messages[0] = L::INFINITY;
        return;
    }
    assert!(
        scratch.len() >= n,
        "sum_product_extrinsic_scaled_with_scratch: scratch len {} < degree {}",
        scratch.len(),
        n
    );

    let scale_f64 = f64::from(scale);
    let inv_scale = 1.0 / scale_f64;

    if n <= 100 {
        let mut total_neg = false;
        let mut fast_ok = true;
        for (&msg, slot) in messages.iter().zip(scratch[..n].iter_mut()) {
            let val = f64::from(msg.to_f32()) * inv_scale;
            let abs = val.abs();
            if !(0.02..=18.0).contains(&abs) {
                fast_ok = false;
                break;
            }
            *slot = abs;
            total_neg ^= val < 0.0;
        }
        if fast_ok {
            kernel::spa_fast_f64(&mut scratch[..n]);
            for (msg, &mag) in messages.iter_mut().zip(scratch[..n].iter()) {
                let neg = total_neg ^ msg.is_negative();
                *msg = project_scaled_f64(if neg { -mag } else { mag }, scale_f64);
            }
            return;
        }
    }

    scratch[0] = f64::from(messages[0].to_f32()) * inv_scale;
    for i in 1..(n - 1) {
        let val = f64::from(messages[i].to_f32()) * inv_scale;
        scratch[i] = boxplus_f64(scratch[i - 1], val);
    }

    let mut suffix = f64::from(messages[n - 1].to_f32()) * inv_scale;
    messages[n - 1] = project_scaled_f64(scratch[n - 2], scale_f64);

    for i in (1..(n - 1)).rev() {
        let val = f64::from(messages[i].to_f32()) * inv_scale;
        let out = boxplus_f64(scratch[i - 1], suffix);
        messages[i] = project_scaled_f64(out, scale_f64);
        suffix = boxplus_f64(val, suffix);
    }

    messages[0] = project_scaled_f64(suffix, scale_f64);
}

/// Compute variable-node extrinsic messages `outgoing[i] = channel + sum_{j != i} incoming[j]`
/// using widened [`Evidence`] accumulation so intermediate saturation never corrupts
/// subtraction.
///
/// # Panics
///
/// Panics if `incoming.len() != outgoing.len()`.
#[track_caller]
pub fn variable_extrinsic_into<L: Llr>(channel: L, incoming: &[L], outgoing: &mut [L]) {
    assert_eq!(
        incoming.len(),
        outgoing.len(),
        "variable_extrinsic_into: slice length mismatch"
    );
    let mut evidence = Evidence::new(channel);
    for &msg in incoming {
        evidence.add(msg);
    }
    for (&msg, dst) in incoming.iter().zip(outgoing.iter_mut()) {
        *dst = evidence.excluding(msg);
    }
}
