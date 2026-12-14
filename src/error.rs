//! Structural and data-validation errors for likelihood representations.

use core::fmt;

/// Structural or likelihood-validation error returned by `softmetric`.
///
/// Buffer-shape mismatches and invalid numerical parameters passed to
/// hot-path kernels panic with `#[track_caller]`. Untrusted input parsing,
/// geometry checks, and fallible allocations return `MetricError`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetricError {
    /// A finite field's order exceeds addressable `usize` capacity.
    OrderTooLarge {
        /// Order reported by `F::ORDER`.
        order: u128,
    },
    /// A slab or workspace dimension product overflows `usize`.
    GeometryOverflow {
        /// Requested coordinate / row count.
        rows: usize,
        /// Requested per-row length or element width.
        cols: usize,
    },
    /// A flat likelihood slice does not match the field order or expected row count.
    LengthMismatch {
        /// Actual slice length supplied.
        got: usize,
        /// Required length or multiple-aligned length.
        expected: usize,
    },
    /// A reliability entry is `NaN`, `+∞`, negative probability, or non-finite probability.
    InvalidReliability {
        /// Coordinate row index within the slab.
        row: usize,
        /// Presentation index within the row.
        index: usize,
    },
    /// Every symbol in a coordinate row has zero probability or `-∞` log likelihood.
    ImpossibleRow {
        /// Coordinate row index whose surviving support is empty.
        row: usize,
    },
    /// A pre-normalized log-likelihood row does not have an exact maximum of `0.0`.
    UnnormalizedRow {
        /// Coordinate row index failing exact `max == 0.0` normalization.
        row: usize,
    },
    /// Reserving backing storage failed.
    ReserveFailed {
        /// Byte size requested for allocation.
        bytes: usize,
    },
}

impl fmt::Display for MetricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OrderTooLarge { order } => {
                write!(f, "field order {order} exceeds usize capacity")
            }
            Self::GeometryOverflow { rows, cols } => {
                write!(f, "likelihood geometry {rows}x{cols} overflows usize")
            }
            Self::LengthMismatch { got, expected } => {
                write!(
                    f,
                    "likelihood slice length {got} incompatible with expected {expected}"
                )
            }
            Self::InvalidReliability { row, index } => {
                write!(f, "invalid reliability value at row {row}, index {index}")
            }
            Self::ImpossibleRow { row } => {
                write!(f, "coordinate row {row} has no possible symbol")
            }
            Self::UnnormalizedRow { row } => {
                write!(f, "coordinate row {row} is not normalized to max 0.0")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes for likelihood storage")
            }
        }
    }
}

impl core::error::Error for MetricError {}
