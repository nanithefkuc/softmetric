//! Owning contiguous field-typed q-ary log-likelihood slab.

use super::message::{QaryMessage, element_index, field_order};
use super::view::{QaryView, QaryViewMut};
use crate::MetricError;
use crate::ops::qary as qary_ops;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use fgf::{Elem, Field};

pub(crate) fn checked_slab_len(rows: usize, order: usize) -> Result<usize, MetricError> {
    rows.checked_mul(order)
        .ok_or(MetricError::GeometryOverflow { rows, cols: order })
}

pub(crate) fn alloc_filled_f32(len: usize, fill: f32) -> Result<Vec<f32>, MetricError> {
    let bytes = len
        .checked_mul(size_of::<f32>())
        .ok_or(MetricError::GeometryOverflow {
            rows: len,
            cols: size_of::<f32>(),
        })?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| MetricError::ReserveFailed { bytes })?;
    vec.resize(len, fill);
    Ok(vec)
}

/// Owned contiguous coordinate-major slab of normalized q-ary log likelihoods.
pub struct QarySlab<F: Field> {
    values: Box<[f32]>,
    order: usize,
    field: PhantomData<F>,
}

impl<F: Field> Clone for QarySlab<F> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            order: self.order,
            field: PhantomData,
        }
    }
}

impl<F: Field> PartialEq for QarySlab<F> {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order && self.values == other.values
    }
}

impl<F: Field> fmt::Debug for QarySlab<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QarySlab")
            .field("rows", &self.rows())
            .field("order", &self.order)
            .finish()
    }
}

impl<F: Field> QarySlab<F> {
    /// Allocate a uniform (`0.0`) q-ary slab with `rows` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`], [`MetricError::GeometryOverflow`],
    /// or [`MetricError::ReserveFailed`].
    pub fn uniform(rows: usize) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        let total = checked_slab_len(rows, order)?;
        let values = alloc_filled_f32(total, 0.0)?.into_boxed_slice();
        Ok(Self {
            values,
            order,
            field: PhantomData,
        })
    }

    /// Construct a q-ary slab assigning certainty (`0.0` at symbol, `-∞`
    /// elsewhere) for each coordinate in `symbols`.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`], [`MetricError::GeometryOverflow`],
    /// or [`MetricError::ReserveFailed`].
    pub fn certain(symbols: &[Elem<F>]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        let total = checked_slab_len(symbols.len(), order)?;
        let mut values = alloc_filled_f32(total, f32::NEG_INFINITY)?;
        for (row_idx, &symbol) in symbols.iter().enumerate() {
            let sym_idx = element_index(symbol, order);
            values[row_idx * order + sym_idx] = 0.0;
        }
        Ok(Self {
            values: values.into_boxed_slice(),
            order,
            field: PhantomData,
        })
    }

    /// Construct a normalized slab from raw coordinate-major log likelihoods.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`], [`MetricError::LengthMismatch`],
    /// [`MetricError::InvalidReliability`], [`MetricError::ImpossibleRow`], or
    /// [`MetricError::ReserveFailed`].
    pub fn from_log_likelihoods(values: &[f32]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        if !values.len().is_multiple_of(order) {
            return Err(MetricError::LengthMismatch {
                got: values.len(),
                expected: ((values.len() / order) + 1).saturating_mul(order),
            });
        }
        let mut out = alloc_filled_f32(values.len(), f32::NEG_INFINITY)?;
        for (row_idx, (src, dst)) in values
            .chunks_exact(order)
            .zip(out.chunks_exact_mut(order))
            .enumerate()
        {
            let max = qary_ops::validate_log_row(row_idx, src)?;
            qary_ops::write_normalized_log_row(src, max, dst);
        }
        Ok(Self {
            values: out.into_boxed_slice(),
            order,
            field: PhantomData,
        })
    }

    /// Construct a normalized log-likelihood slab from non-negative weights / probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`], [`MetricError::LengthMismatch`],
    /// [`MetricError::InvalidReliability`], [`MetricError::ImpossibleRow`], or
    /// [`MetricError::ReserveFailed`].
    pub fn from_probabilities(probabilities: &[f32]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        if !probabilities.len().is_multiple_of(order) {
            return Err(MetricError::LengthMismatch {
                got: probabilities.len(),
                expected: ((probabilities.len() / order) + 1).saturating_mul(order),
            });
        }
        let mut out = alloc_filled_f32(probabilities.len(), f32::NEG_INFINITY)?;
        for (row_idx, (src, dst)) in probabilities
            .chunks_exact(order)
            .zip(out.chunks_exact_mut(order))
            .enumerate()
        {
            qary_ops::probabilities_to_log_row(row_idx, src, dst)?;
        }
        Ok(Self {
            values: out.into_boxed_slice(),
            order,
            field: PhantomData,
        })
    }

    /// Borrow an immutable view of the full slab.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> QaryView<'_, F> {
        QaryView::new_validated(&self.values, self.order)
    }

    /// Borrow an invariant-preserving mutable view of the full slab.
    #[inline]
    #[must_use]
    pub fn as_view_mut(&mut self) -> QaryViewMut<'_, F> {
        QaryViewMut::new_validated(&mut self.values, self.order)
    }

    /// Number of coordinate rows.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.values.len() / self.order
    }

    /// Field order `q`.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Borrow one row as a [`QaryMessage`], or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn row(&self, index: usize) -> Option<QaryMessage<'_, F>> {
        self.as_view().row(index)
    }

    /// Underlying contiguous normalized log-likelihood slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    /// Write hard decisions for all rows into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.rows()`.
    #[track_caller]
    pub fn hard_into(&self, out: &mut [Elem<F>]) {
        self.as_view().hard_into(out);
    }

    /// Write unit-mass probabilities for all rows into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.rows() * self.order()`.
    #[track_caller]
    pub fn probabilities_into(&self, out: &mut [f32]) {
        self.as_view().probabilities_into(out);
    }
}
