//! Table-driven coherent complex baseband soft demappers (`[f32; 2]` IQ tables).

use crate::MetricError;
use crate::math;
use crate::qary::QaryViewMut;
use fgf::Field;

/// Maximum bits per symbol supported by [`demap_llr_into`] (`2^16 = 65,536` points).
const MAX_DEMAP_BITS: usize = 16;

/// Soft bit-demapping rule for [`demap_llr_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DemapRule {
    /// Exact log-MAP (`max*`) using deterministic `no_std` Jacobian logarithm.
    Exact,
    /// Max-log approximation (`max` over bit-0 and bit-1 constellation subsets).
    MaxLog,
}

#[inline]
fn max_star_f64(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let diff = hi - lo;
    if diff >= 80.0 {
        hi
    } else {
        hi + math::log1p_exp_neg_f64(diff)
    }
}

#[track_caller]
fn assert_valid_points(op: &str, points: &[[f32; 2]]) {
    for (idx, &[re, im]) in points.iter().enumerate() {
        assert!(
            re.is_finite() && im.is_finite(),
            "{op}: constellation point {idx} is non-finite ({re}, {im})"
        );
    }
}

fn validate_finite_complex(values: &[[f32; 2]]) -> Result<(), MetricError> {
    for (row, &[re, im]) in values.iter().enumerate() {
        if !re.is_finite() {
            return Err(MetricError::InvalidReliability { row, index: 0 });
        }
        if !im.is_finite() {
            return Err(MetricError::InvalidReliability { row, index: 1 });
        }
    }
    Ok(())
}

/// Table-driven coherent bit demapper (`points[label] = [I, Q]`, LSB-first label bits).
///
/// Computes per-bit LLRs `L_j = ln(P(b_j = 0 | y, h) / P(b_j = 1 | y, h))` under
/// uniform priors and per-real-dimension noise variance `noise_variance = N0 / 2`
/// (`gains = None` uses unity gain `[1.0, 0.0]`).
///
/// Uses the cancellation-free coherent metric
/// `s_a = (Re((h* y)* x_a) - 0.5 * |h|^2 * |x_a|^2) / noise_variance` in `f64`,
/// clamping finite outputs to `[-f32::MAX, f32::MAX]`. An explicit zero gain
/// `[0.0, 0.0]` yields exact `0.0` LLRs.
///
/// Transactional: validates all `received` and `gains` entries are finite before
/// writing `out`.
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and strictly positive, `points.len()`
/// is a power of two in `2..=65_536`, all `points` are finite, `gains` (if `Some`)
/// matches `received.len()`, and `out.len() == received.len() * log2(points.len())`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry in `received` or `gains`
/// is non-finite.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn demap_llr_into(
    received: &[[f32; 2]],
    gains: Option<&[[f32; 2]]>,
    points: &[[f32; 2]],
    noise_variance: f32,
    rule: DemapRule,
    out: &mut [f32],
) -> Result<(), MetricError> {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "demap_llr_into: noise_variance must be finite and positive"
    );
    let order = points.len();
    assert!(
        order >= 2 && order.is_power_of_two(),
        "demap_llr_into: points.len() = {order} must be a power of two >= 2"
    );
    let m = order.trailing_zeros() as usize;
    assert!(
        m <= MAX_DEMAP_BITS,
        "demap_llr_into: bits per symbol {m} exceeds maximum {MAX_DEMAP_BITS}"
    );
    assert_valid_points("demap_llr_into", points);
    if let Some(h) = gains {
        assert_eq!(
            h.len(),
            received.len(),
            "demap_llr_into: gains and received lengths differ"
        );
    }
    let expected_out = received
        .len()
        .checked_mul(m)
        .expect("demap_llr_into: output length overflow");
    assert_eq!(
        out.len(),
        expected_out,
        "demap_llr_into: out.len() = {}, expected {expected_out}",
        out.len()
    );

    validate_finite_complex(received)?;
    if let Some(h) = gains {
        validate_finite_complex(h)?;
    }

    let inv_var = 1.0 / f64::from(noise_variance);
    let max_f32 = f64::from(f32::MAX);

    for (sym_idx, &[y_re_f, y_im_f]) in received.iter().enumerate() {
        let y_re = f64::from(y_re_f);
        let y_im = f64::from(y_im_f);
        let (r_re, r_im, half_g) = match gains {
            Some(h) => {
                let h_re = f64::from(h[sym_idx][0]);
                let h_im = f64::from(h[sym_idx][1]);
                (
                    h_re * y_re + h_im * y_im,
                    h_re * y_im - h_im * y_re,
                    0.5 * (h_re * h_re + h_im * h_im),
                )
            }
            None => (y_re, y_im, 0.5),
        };

        let mut acc0 = [0.0_f64; MAX_DEMAP_BITS];
        let mut acc1 = [0.0_f64; MAX_DEMAP_BITS];
        let mut init0 = 0u32;
        let mut init1 = 0u32;

        for (label, &[px_f, py_f]) in points.iter().enumerate() {
            let px = f64::from(px_f);
            let py = f64::from(py_f);
            let s = ((r_re * px + r_im * py) - half_g * (px * px + py * py)) * inv_var;
            for bit in 0..m {
                let mask = 1u32 << bit;
                if ((label >> bit) & 1) == 0 {
                    if (init0 & mask) == 0 {
                        acc0[bit] = s;
                        init0 |= mask;
                    } else {
                        acc0[bit] = match rule {
                            DemapRule::Exact => max_star_f64(acc0[bit], s),
                            DemapRule::MaxLog => acc0[bit].max(s),
                        };
                    }
                } else if (init1 & mask) == 0 {
                    acc1[bit] = s;
                    init1 |= mask;
                } else {
                    acc1[bit] = match rule {
                        DemapRule::Exact => max_star_f64(acc1[bit], s),
                        DemapRule::MaxLog => acc1[bit].max(s),
                    };
                }
            }
        }

        let dst = &mut out[sym_idx * m..(sym_idx + 1) * m];
        for bit in 0..m {
            let llr = (acc0[bit] - acc1[bit]).clamp(-max_f32, max_f32) as f32;
            dst[bit] = if llr == 0.0 { 0.0_f32 } else { llr };
        }
    }

    Ok(())
}

/// Table-driven coherent `q`-ary symbol log-likelihood demapper into [`QaryViewMut`].
///
/// Accepts any field order `q = out.order()` (including odd prime fields) with
/// `points[a] = [I, Q]` indexed by canonical presentation index `a = elem.to_index()`.
/// Writes exact `max == 0.0` normalized rows without allocating scratch memory;
/// finite differences below `-f32::MAX` saturate to `-f32::MAX`. An explicit zero
/// gain `[0.0, 0.0]` writes a uniform `0.0` row.
///
/// Transactional: validates all `received` and `gains` entries are finite before
/// writing `out`.
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and strictly positive,
/// `points.len() == out.order()`, all `points` are finite, `received.len() == out.rows()`,
/// and `gains` (if `Some`) matches `received.len()`.
///
/// # Errors
///
/// Returns [`MetricError::InvalidReliability`] if any entry in `received` or `gains`
/// is non-finite.
#[track_caller]
#[allow(clippy::cast_possible_truncation)]
pub fn demap_qary_into<F: Field>(
    received: &[[f32; 2]],
    gains: Option<&[[f32; 2]]>,
    points: &[[f32; 2]],
    noise_variance: f32,
    mut out: QaryViewMut<'_, F>,
) -> Result<(), MetricError> {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "demap_qary_into: noise_variance must be finite and positive"
    );
    let order = out.order();
    let rows = out.rows();
    assert_eq!(
        points.len(),
        order,
        "demap_qary_into: points.len() = {} != field order {order}",
        points.len()
    );
    assert_valid_points("demap_qary_into", points);
    assert_eq!(
        received.len(),
        rows,
        "demap_qary_into: received.len() = {} != out.rows() = {rows}",
        received.len()
    );
    if let Some(h) = gains {
        assert_eq!(
            h.len(),
            rows,
            "demap_qary_into: gains.len() = {} != out.rows() = {rows}",
            h.len()
        );
    }

    validate_finite_complex(received)?;
    if let Some(h) = gains {
        validate_finite_complex(h)?;
    }

    let inv_var = 1.0 / f64::from(noise_variance);
    let min_f32 = -f64::from(f32::MAX);
    let values = out.values_mut();

    for (sym_idx, &[y_re_f, y_im_f]) in received.iter().enumerate() {
        let y_re = f64::from(y_re_f);
        let y_im = f64::from(y_im_f);
        let (r_re, r_im, half_g) = match gains {
            Some(h) => {
                let h_re = f64::from(h[sym_idx][0]);
                let h_im = f64::from(h[sym_idx][1]);
                (
                    h_re * y_re + h_im * y_im,
                    h_re * y_im - h_im * y_re,
                    0.5 * (h_re * h_re + h_im * h_im),
                )
            }
            None => (y_re, y_im, 0.5),
        };

        let mut max_s = f64::NEG_INFINITY;
        let mut max_idx = 0usize;
        for (a, &[px_f, py_f]) in points.iter().enumerate() {
            let px = f64::from(px_f);
            let py = f64::from(py_f);
            let s = ((r_re * px + r_im * py) - half_g * (px * px + py * py)) * inv_var;
            if s > max_s {
                max_s = s;
                max_idx = a;
            }
        }

        let dst = &mut values[sym_idx * order..(sym_idx + 1) * order];
        for (a, (&[px_f, py_f], slot)) in points.iter().zip(dst.iter_mut()).enumerate() {
            if a == max_idx {
                *slot = 0.0_f32;
            } else {
                let px = f64::from(px_f);
                let py = f64::from(py_f);
                let s = ((r_re * px + r_im * py) - half_g * (px * px + py * py)) * inv_var;
                let diff = s - max_s;
                let v = diff.max(min_f32) as f32;
                *slot = if v == 0.0 { 0.0_f32 } else { v };
            }
        }
    }

    Ok(())
}
