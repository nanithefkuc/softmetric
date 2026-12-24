//! Direct `q`-ary channel log-likelihood converters into [`QaryViewMut`].

use crate::MetricError;
use crate::math;
use crate::qary::QaryViewMut;
use fgf::binary::BinaryField;
use fgf::{Elem, Field, FieldElem};

/// Convert unit-energy `q`-ary orthogonal AWGN correlator outputs into normalized
/// `q`-ary log likelihoods inside `out`.
///
/// For `y_r = delta_{r, s} + z_r` with `z_r ~ N(0, noise_variance)` (`Es = 1`,
/// `noise_variance = N0 / 2`), the exact normalized log likelihood is
/// `l(a) = (y_a - max_b y_b) / noise_variance` (factor `1 / noise_variance`, not
/// `1 / (2 * noise_variance)`).
///
/// Transactional: validates all `received` entries are finite before mutating `out`.
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and strictly positive and
/// `received.len() == out.rows() * out.order()`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry in `received` is non-finite.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn orthogonal_awgn_qary_into<F: Field>(
    received: &[f32],
    noise_variance: f32,
    mut out: QaryViewMut<'_, F>,
) -> Result<(), MetricError> {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "orthogonal_awgn_qary_into: noise_variance must be finite and positive"
    );
    let order = out.order();
    let rows = out.rows();
    let expected = rows
        .checked_mul(order)
        .expect("orthogonal_awgn_qary_into: row * order overflow");
    assert_eq!(
        received.len(),
        expected,
        "orthogonal_awgn_qary_into: received.len() = {}, expected {expected}",
        received.len()
    );

    for (row_idx, chunk) in received.chunks_exact(order).enumerate() {
        for (sym_idx, &v) in chunk.iter().enumerate() {
            if !v.is_finite() {
                return Err(MetricError::InvalidReliability {
                    row: row_idx,
                    index: sym_idx,
                });
            }
        }
    }

    let inv_var = 1.0 / f64::from(noise_variance);
    let min_f32 = -f64::from(f32::MAX);
    let values = out.values_mut();

    for (row_idx, chunk) in received.chunks_exact(order).enumerate() {
        let mut max_y = f64::NEG_INFINITY;
        let mut max_idx = 0usize;
        for (a, &y) in chunk.iter().enumerate() {
            let yf = f64::from(y);
            if yf > max_y {
                max_y = yf;
                max_idx = a;
            }
        }

        let dst = &mut values[row_idx * order..(row_idx + 1) * order];
        for (a, (&y, slot)) in chunk.iter().zip(dst.iter_mut()).enumerate() {
            if a == max_idx {
                *slot = 0.0_f32;
            } else {
                let diff = (f64::from(y) - max_y) * inv_var;
                let v = diff.max(min_f32) as f32;
                *slot = if v == 0.0 { 0.0_f32 } else { v };
            }
        }
    }

    Ok(())
}

/// Combine independent physical natural-log bit LLRs (`f32`) into normalized
/// `GF(2^m)` symbol log likelihoods inside `out`.
///
/// Bit `j` of coordinate `row` (`bit_llrs[row * m + j]`) corresponds to
/// `(elem.to_index() >> j) & 1` (LSB-first canonical presentation order).
/// Evaluates the exact max-normalized disagreement penalty
/// `l(a) = -sum_{j: bit_j(a) != [L_j < 0]} |L_j|` in `f64`:
/// - `±INFINITY` inputs exclude disagreeing symbols with exact `-INFINITY` without
///   `INFINITY - INFINITY`.
/// - `-0.0` is treated as hard `0` with magnitude `0.0`.
/// - Finite sums overflowing `-f32::MAX` saturate strictly to `-f32::MAX`.
/// - Inputs must be physical natural-log LLRs (`f32`), not scaled quantized
///   fixed-point representation units.
///
/// Transactional: validates all `bit_llrs` are non-`NaN` before mutating `out`.
///
/// # Panics
///
/// Panics if `bit_llrs.len() != out.rows() * (F::DEGREE as usize)`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry in `bit_llrs` is `NaN`.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn binary_llrs_to_qary_into<F: BinaryField>(
    bit_llrs: &[f32],
    mut out: QaryViewMut<'_, F>,
) -> Result<(), MetricError> {
    let m = F::DEGREE as usize;
    let order = out.order();
    let rows = out.rows();
    let expected = rows
        .checked_mul(m)
        .expect("binary_llrs_to_qary_into: rows * degree overflow");
    assert_eq!(
        bit_llrs.len(),
        expected,
        "binary_llrs_to_qary_into: bit_llrs.len() = {}, expected {expected}",
        bit_llrs.len()
    );

    for (row_idx, chunk) in bit_llrs.chunks_exact(m).enumerate() {
        for (bit_idx, &l) in chunk.iter().enumerate() {
            if l.is_nan() {
                return Err(MetricError::InvalidReliability {
                    row: row_idx,
                    index: bit_idx,
                });
            }
        }
    }

    let min_f32 = -f64::from(f32::MAX);
    let values = out.values_mut();

    for (row_idx, chunk) in bit_llrs.chunks_exact(m).enumerate() {
        let mut hard_mask = 0usize;
        let mut inf_mask = 0usize;
        for (b, &l) in chunk.iter().enumerate() {
            if l < 0.0 {
                hard_mask |= 1usize << b;
            }
            if l.is_infinite() {
                inf_mask |= 1usize << b;
            }
        }

        let dst = &mut values[row_idx * order..(row_idx + 1) * order];
        for (sym, slot) in dst.iter_mut().enumerate() {
            let diff = sym ^ hard_mask;
            if diff == 0 {
                *slot = 0.0_f32;
            } else if (diff & inf_mask) != 0 {
                *slot = f32::NEG_INFINITY;
            } else {
                let mut pen = 0.0_f64;
                let mut rem = diff;
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    pen -= f64::from(chunk[b]).abs();
                    rem &= rem - 1;
                }
                *slot = if pen == 0.0 {
                    0.0_f32
                } else {
                    pen.max(min_f32) as f32
                };
            }
        }
    }

    Ok(())
}

/// Populate `out` from `q`-ary erasure channel (QEC) observations.
///
/// Erased coordinates (`erased[i] == true`) receive a uniform `0.0` row, completely
/// ignoring `received[i]`. Non-erased coordinates receive certainty (`0.0` at
/// `received[i]`, `-INFINITY` elsewhere).
///
/// # Panics
///
/// Panics when `received.len() != out.rows()` or `erased.len() != out.rows()`.
#[track_caller]
pub fn qec_qary_into<F: Field>(received: &[Elem<F>], erased: &[bool], mut out: QaryViewMut<'_, F>) {
    let rows = out.rows();
    let order = out.order();
    assert_eq!(
        received.len(),
        rows,
        "qec_qary_into: received.len() = {} != out.rows() = {rows}",
        received.len()
    );
    assert_eq!(
        erased.len(),
        rows,
        "qec_qary_into: erased.len() = {} != out.rows() = {rows}",
        erased.len()
    );

    let values = out.values_mut();
    for (row_idx, (&sym, &is_erased)) in received.iter().zip(erased).enumerate() {
        let dst = &mut values[row_idx * order..(row_idx + 1) * order];
        if is_erased {
            dst.fill(0.0_f32);
        } else {
            dst.fill(f32::NEG_INFINITY);
            let idx =
                usize::try_from(sym.to_index()).expect("validated QaryViewMut order fits in usize");
            dst[idx] = 0.0_f32;
        }
    }
}

/// Populate `out` from `q`-ary symmetric channel (QSC) or mixed QSC+QEC observations.
///
/// `crossover` is the **conditional** symbol substitution probability given non-erasure
/// (`0.0 <= crossover <= 1.0`). For a mutually exclusive mixed channel with unconditional
/// substitution probability `error` and erasure probability `erasure < 1`, pass
/// `crossover = error / (1 - erasure)` (when `erasure == 1`, all rows are erased and
/// any valid `crossover` produces uniform rows).
///
/// Endpoint behavior:
/// - `crossover == 0.0`: non-erased rows are certain (`0.0` at `received[i]`, `-INFINITY` elsewhere).
/// - `crossover == 1.0`: non-erased rows exclude `received[i]` (`-INFINITY` at `received[i]`, `0.0` elsewhere).
/// - `0.0 < crossover < 1.0`: exact normalized `ln(1 - p)` vs `ln(p) - ln(q - 1)` in `f64`,
///   correctly inverting preference when `p > (q - 1) / q`.
/// - Erased coordinates (`erased == Some(mask)` with `mask[i] == true`) always receive a
///   uniform `0.0` row, ignoring `received[i]`.
///
/// # Panics
///
/// Panics when slice lengths differ from `out.rows()` or `crossover` is not finite in `[0.0, 1.0]`.
#[track_caller]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn qsc_qary_into<F: Field>(
    received: &[Elem<F>],
    erased: Option<&[bool]>,
    crossover: f32,
    mut out: QaryViewMut<'_, F>,
) {
    let rows = out.rows();
    let order = out.order();
    assert_eq!(
        received.len(),
        rows,
        "qsc_qary_into: received.len() = {} != out.rows() = {rows}",
        received.len()
    );
    if let Some(mask) = erased {
        assert_eq!(
            mask.len(),
            rows,
            "qsc_qary_into: erased.len() = {} != out.rows() = {rows}",
            mask.len()
        );
    }
    assert!(
        crossover.is_finite() && (0.0..=1.0).contains(&crossover),
        "qsc_qary_into: crossover must be finite and lie in [0.0, 1.0]"
    );

    let values = out.values_mut();
    let min_f32 = -f64::from(f32::MAX);

    if crossover == 0.0 {
        for (row_idx, &sym) in received.iter().enumerate() {
            let dst = &mut values[row_idx * order..(row_idx + 1) * order];
            if erased.is_some_and(|m| m[row_idx]) {
                dst.fill(0.0_f32);
            } else {
                dst.fill(f32::NEG_INFINITY);
                let idx = usize::try_from(sym.to_index())
                    .expect("validated QaryViewMut order fits in usize");
                dst[idx] = 0.0_f32;
            }
        }
        return;
    }

    if crossover == 1.0 {
        for (row_idx, &sym) in received.iter().enumerate() {
            let dst = &mut values[row_idx * order..(row_idx + 1) * order];
            dst.fill(0.0_f32);
            if !erased.is_some_and(|m| m[row_idx]) {
                let idx = usize::try_from(sym.to_index())
                    .expect("validated QaryViewMut order fits in usize");
                dst[idx] = f32::NEG_INFINITY;
            }
        }
        return;
    }

    let p = f64::from(crossover);
    let q_minus_1 = (order - 1) as f64;
    let delta = math::ln_f64(1.0 - p) - (math::ln_f64(p) - math::ln_f64(q_minus_1));
    let (self_ll, alt_ll) = if delta >= 0.0 {
        let alt = if delta == 0.0 {
            0.0_f32
        } else {
            (-delta).max(min_f32) as f32
        };
        (0.0_f32, alt)
    } else {
        (delta.max(min_f32) as f32, 0.0_f32)
    };

    for (row_idx, &sym) in received.iter().enumerate() {
        let dst = &mut values[row_idx * order..(row_idx + 1) * order];
        if erased.is_some_and(|m| m[row_idx]) {
            dst.fill(0.0_f32);
        } else {
            dst.fill(alt_ll);
            let idx =
                usize::try_from(sym.to_index()).expect("validated QaryViewMut order fits in usize");
            dst[idx] = self_ll;
        }
    }
}
