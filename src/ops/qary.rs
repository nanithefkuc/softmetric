//! Q-ary log-likelihood normalization, probability transforms, WHT, and top-k selection.

use crate::MetricError;
use crate::kernel;
use crate::math;

pub(crate) fn validate_log_row(row_idx: usize, values: &[f32]) -> Result<f32, MetricError> {
    let mut max = f32::NEG_INFINITY;
    for (sym_idx, &v) in values.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(MetricError::InvalidReliability {
                row: row_idx,
                index: sym_idx,
            });
        }
        if v > max {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        return Err(MetricError::ImpossibleRow { row: row_idx });
    }
    Ok(max)
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn write_normalized_log_row(src: &[f32], max: f32, dst: &mut [f32]) {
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
                // Finite subtraction underflow/overflow stays finite, never -INFINITY.
                *d = -f32::MAX;
            } else {
                *d = diff;
            }
        }
    }
}

pub(crate) fn validate_probability_row(row_idx: usize, probs: &[f32]) -> Result<f32, MetricError> {
    let mut max_p = 0.0f32;
    for (sym_idx, &p) in probs.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(MetricError::InvalidReliability {
                row: row_idx,
                index: sym_idx,
            });
        }
        if p > max_p {
            max_p = p;
        }
    }
    if max_p == 0.0 {
        return Err(MetricError::ImpossibleRow { row: row_idx });
    }
    Ok(max_p)
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn write_probabilities_as_log_row(probs: &[f32], max_p: f32, dst: &mut [f32]) {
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

pub(crate) fn probabilities_to_log_row(
    row_idx: usize,
    probs: &[f32],
    dst: &mut [f32],
) -> Result<(), MetricError> {
    let max_p = validate_probability_row(row_idx, probs)?;
    write_probabilities_as_log_row(probs, max_p, dst);
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn log_to_probabilities_with_max(log: &[f32], max: f32, out: &mut [f32]) {
    debug_assert_eq!(log.len(), out.len());
    let max_f64 = f64::from(max);
    let mut sum = 0.0f64;
    for &v in log {
        if v != f32::NEG_INFINITY {
            let shifted = f64::from(v) - max_f64;
            if shifted > -104.5 {
                sum += math::exp_f64(shifted);
            }
        }
    }
    let inv_sum = 1.0 / sum;
    for (&v, dst) in log.iter().zip(out.iter_mut()) {
        if v == f32::NEG_INFINITY {
            *dst = 0.0;
        } else {
            let shifted = f64::from(v) - max_f64;
            if shifted <= -104.5 {
                *dst = 0.0;
            } else {
                let prob = (math::exp_f64(shifted) * inv_sum) as f32;
                *dst = prob.clamp(0.0, 1.0);
            }
        }
    }
}

#[inline]
pub(crate) fn log_to_probabilities_validated(log: &[f32], out: &mut [f32]) {
    log_to_probabilities_with_max(log, 0.0, out);
}

/// Normalize a single coordinate log-likelihood slice in place so its maximum
/// finite entry is exact `0.0`, preserving `-∞` for impossible symbols.
///
/// Validates all entries before mutating; if an error is returned, `values` is
/// left unchanged. Finite difference overflow saturates to `-f32::MAX` rather
/// than fabricating `-∞`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry is `NaN` or `+∞`,
/// or [`MetricError::ImpossibleRow`] if `values` is empty or all `-∞`.
#[allow(clippy::cast_possible_truncation)]
pub fn normalize_log(values: &mut [f32]) -> Result<(), MetricError> {
    let max = validate_log_row(0, values)?;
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
    Ok(())
}

/// Convert validated log likelihoods (normalized or arbitrary finite max) into
/// nonnegative finite unit-mass probabilities in `probs_out`.
///
/// Validates `log_likelihoods` before mutating `probs_out`; `-∞` maps to exact
/// `0.0` and remaining terms are normalized using an `f64` sum in fixed order.
///
/// # Panics
///
/// Panics if `log_likelihoods.len() != probs_out.len()`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry is `NaN` or `+∞`,
/// or [`MetricError::ImpossibleRow`] if `log_likelihoods` is empty or all `-∞`.
#[track_caller]
pub fn log_to_probabilities(
    log_likelihoods: &[f32],
    probs_out: &mut [f32],
) -> Result<(), MetricError> {
    assert_eq!(
        log_likelihoods.len(),
        probs_out.len(),
        "log_to_probabilities: slice length mismatch"
    );
    let max = validate_log_row(0, log_likelihoods)?;
    log_to_probabilities_with_max(log_likelihoods, max, probs_out);
    Ok(())
}

/// Convert nonnegative finite symbol weights/probabilities into normalized
/// log likelihoods in `log_out` (`0.0 -> -∞`, maximum `max_p -> 0.0`).
///
/// Validates `probabilities` before mutating `log_out`.
///
/// # Panics
///
/// Panics if `probabilities.len() != log_out.len()`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any weight is negative,
/// `NaN`, or `+∞`, or [`MetricError::ImpossibleRow`] if `probabilities` is
/// empty or all zero.
#[track_caller]
pub fn probabilities_to_log(probabilities: &[f32], log_out: &mut [f32]) -> Result<(), MetricError> {
    assert_eq!(
        probabilities.len(),
        log_out.len(),
        "probabilities_to_log: slice length mismatch"
    );
    probabilities_to_log_row(0, probabilities, log_out)
}

/// Unnormalized radix-2 Walsh–Hadamard transform in place (`half = 1, 2, ..., len/2`).
///
/// # Panics
///
/// Panics if `values` is empty or `values.len()` is not a power of two.
#[track_caller]
pub fn hadamard_in_place(values: &mut [f32]) {
    let len = values.len();
    assert!(
        len != 0 && len.is_power_of_two(),
        "hadamard_in_place: length {len} must be a nonzero power of two"
    );
    kernel::hadamard_f32(values);
}

/// Inverse radix-2 Walsh–Hadamard transform in place (forward transform followed
/// by exact division by `values.len()`).
///
/// # Panics
///
/// Panics if `values` is empty or `values.len()` is not a power of two.
#[track_caller]
#[allow(clippy::cast_precision_loss)]
pub fn inverse_hadamard_in_place(values: &mut [f32]) {
    let len = values.len();
    assert!(
        len != 0 && len.is_power_of_two(),
        "inverse_hadamard_in_place: length {len} must be a nonzero power of two"
    );
    kernel::hadamard_f32(values);
    let inv = 1.0f32 / (len as f32);
    for slot in values.iter_mut() {
        *slot *= inv;
    }
}

/// Rank and select up to `k` indices of surviving (`!= -∞`, non-`NaN`) entries
/// in descending score order using caller-provided `scratch` without allocating.
///
/// Signed zero (`-0.0`) is canonicalized to `+0.0` before comparison, and exact
/// score ties resolve in favor of the lower index. Returns the number of
/// surviving indices written to `out_indices[..written]`.
///
/// # Panics
///
/// Panics if `k > scores.len()`, `out_indices.len() < k`, or
/// `scratch.len() < scores.len()`.
#[track_caller]
pub fn select_top_indices(
    scores: &[f32],
    k: usize,
    out_indices: &mut [usize],
    scratch: &mut [usize],
) -> usize {
    assert!(
        k <= scores.len(),
        "select_top_indices: k ({k}) exceeds score count ({})",
        scores.len()
    );
    assert!(
        out_indices.len() >= k,
        "select_top_indices: out_indices len ({}) < k ({k})",
        out_indices.len()
    );
    assert!(
        scratch.len() >= scores.len(),
        "select_top_indices: scratch len ({}) < score count ({})",
        scratch.len(),
        scores.len()
    );

    if k == 0 {
        return 0;
    }

    let mut finite_count = 0usize;
    for (idx, &val) in scores.iter().enumerate() {
        if !val.is_nan() && val != f32::NEG_INFINITY {
            scratch[finite_count] = idx;
            finite_count += 1;
        }
    }
    if finite_count == 0 {
        return 0;
    }

    let cmp = |&a: &usize, &b: &usize| {
        let sa = if scores[a] == 0.0 { 0.0 } else { scores[a] };
        let sb = if scores[b] == 0.0 { 0.0 } else { scores[b] };
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    };

    let active = &mut scratch[..finite_count];
    let written = k.min(finite_count);
    if written < finite_count {
        active.select_nth_unstable_by(written - 1, cmp);
    }
    active[..written].sort_unstable_by(cmp);
    out_indices[..written].copy_from_slice(&active[..written]);
    written
}
