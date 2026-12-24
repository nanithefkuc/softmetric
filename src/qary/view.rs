//! Immutable and invariant-preserving mutable borrowed q-ary coordinate views.

use super::message::{QaryMessage, argmax_lowest_index, element_index, field_order};
use crate::MetricError;
use crate::ops::qary as qary_ops;
use core::fmt;
use core::marker::PhantomData;
use fgf::{Elem, Field, FieldElem};

pub(crate) fn validate_normalized_slice(values: &[f32], order: usize) -> Result<(), MetricError> {
    if !values.len().is_multiple_of(order) {
        return Err(MetricError::LengthMismatch {
            got: values.len(),
            expected: ((values.len() / order) + 1).saturating_mul(order),
        });
    }
    for (row_idx, row) in values.chunks_exact(order).enumerate() {
        let mut maximum = f32::NEG_INFINITY;
        for (sym_idx, &v) in row.iter().enumerate() {
            if v.is_nan() || v == f32::INFINITY {
                return Err(MetricError::InvalidReliability {
                    row: row_idx,
                    index: sym_idx,
                });
            }
            if v > maximum {
                maximum = v;
            }
        }
        if maximum == f32::NEG_INFINITY {
            return Err(MetricError::ImpossibleRow { row: row_idx });
        }
        // Exact mathematical zero required (accepts +0.0 and -0.0).
        if maximum != 0.0 {
            return Err(MetricError::UnnormalizedRow { row: row_idx });
        }
    }
    Ok(())
}

/// Borrowed validated coordinate-major slab of normalized q-ary log likelihoods.
pub struct QaryView<'a, F: Field> {
    values: &'a [f32],
    order: usize,
    field: PhantomData<F>,
}

impl<F: Field> Copy for QaryView<'_, F> {}

impl<F: Field> Clone for QaryView<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Field> PartialEq for QaryView<'_, F> {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order && self.values == other.values
    }
}

impl<F: Field> fmt::Debug for QaryView<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryView")
            .field("rows", &self.rows())
            .field("order", &self.order)
            .finish()
    }
}

impl<'a, F: Field> QaryView<'a, F> {
    /// Wrap pre-normalized log-likelihoods (`max == 0.0` per row).
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`], [`MetricError::LengthMismatch`],
    /// [`MetricError::InvalidReliability`], [`MetricError::ImpossibleRow`], or
    /// [`MetricError::UnnormalizedRow`].
    pub fn from_normalized(values: &'a [f32]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        validate_normalized_slice(values, order)?;
        Ok(Self {
            values,
            order,
            field: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn new_validated(values: &'a [f32], order: usize) -> Self {
        Self {
            values,
            order,
            field: PhantomData,
        }
    }

    /// Number of coordinates (rows) in the view.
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

    /// Borrow one coordinate row as a [`QaryMessage`], or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn row(&self, index: usize) -> Option<QaryMessage<'a, F>> {
        let start = index.checked_mul(self.order)?;
        let end = start.checked_add(self.order)?;
        let slice = self.values.get(start..end)?;
        Some(QaryMessage::new_validated(slice))
    }

    /// Underlying normalized coordinate-major `f32` slice (`rows * q`).
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &'a [f32] {
        self.values
    }

    /// Write hard decisions (`argmax`, lowest index on ties) into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.rows()`.
    #[track_caller]
    pub fn hard_into(&self, out: &mut [Elem<F>]) {
        assert_eq!(
            out.len(),
            self.rows(),
            "QaryView::hard_into: expected {} outputs, got {}",
            self.rows(),
            out.len()
        );
        for (row, dst) in self.values.chunks_exact(self.order).zip(out) {
            let best = argmax_lowest_index(row);
            let idx = u128::try_from(best).expect("usize fits u128");
            *dst = Elem::<F>::from_index(idx).expect("validated index fits field order");
        }
    }

    /// Convert every coordinate row into normalized unit-mass probabilities in `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.rows() * self.order()`.
    #[track_caller]
    pub fn probabilities_into(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.values.len(),
            "QaryView::probabilities_into: expected {} outputs, got {}",
            self.values.len(),
            out.len()
        );
        for (src_row, dst_row) in self
            .values
            .chunks_exact(self.order)
            .zip(out.chunks_exact_mut(self.order))
        {
            qary_ops::log_to_probabilities_validated(src_row, dst_row);
        }
    }
}

/// Invariant-preserving mutable view over contiguous coordinate-major q-ary log likelihoods.
///
/// Every mutator validates inputs *before* modifying the destination row so that
/// any error leaves the view valid.
pub struct QaryViewMut<'a, F: Field> {
    values: &'a mut [f32],
    order: usize,
    field: PhantomData<F>,
}

impl<F: Field> fmt::Debug for QaryViewMut<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryViewMut")
            .field("rows", &self.rows())
            .field("order", &self.order)
            .finish()
    }
}

impl<'a, F: Field> QaryViewMut<'a, F> {
    /// Wrap pre-normalized mutable storage (`max == 0.0` per row).
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`QaryView::from_normalized`].
    pub fn from_normalized(data: &'a mut [f32]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        validate_normalized_slice(data, order)?;
        Ok(Self {
            values: data,
            order,
            field: PhantomData,
        })
    }

    /// Validate that `data.len()` is a multiple of `q` and initialize every
    /// coordinate to a uniform (`0.0`) distribution.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::OrderTooLarge`] or [`MetricError::LengthMismatch`].
    pub fn init_uniform(data: &'a mut [f32]) -> Result<Self, MetricError> {
        let order = field_order::<F>()?;
        if !data.len().is_multiple_of(order) {
            return Err(MetricError::LengthMismatch {
                got: data.len(),
                expected: ((data.len() / order) + 1).saturating_mul(order),
            });
        }
        data.fill(0.0);
        Ok(Self {
            values: data,
            order,
            field: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn new_validated(values: &'a mut [f32], order: usize) -> Self {
        Self {
            values,
            order,
            field: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> &mut [f32] {
        self.values
    }

    /// Number of coordinates (rows) in the view.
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

    /// Borrow an immutable view tied to `&self`.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> QaryView<'_, F> {
        QaryView::new_validated(self.values, self.order)
    }

    /// Reborrow a shorter-lived mutable view tied to `&mut self`.
    #[inline]
    #[must_use]
    pub fn reborrow(&mut self) -> QaryViewMut<'_, F> {
        QaryViewMut::new_validated(self.values, self.order)
    }

    /// Consume this mutable view into an immutable view retaining `'a`.
    #[inline]
    #[must_use]
    pub fn into_view(self) -> QaryView<'a, F> {
        QaryView::new_validated(self.values, self.order)
    }

    /// Normalize and copy unnormalized log likelihoods into `row`, leaving the
    /// destination row unchanged on error.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::LengthMismatch`], [`MetricError::InvalidReliability`],
    /// or [`MetricError::ImpossibleRow`].
    #[track_caller]
    pub fn set_row_log_likelihoods(
        &mut self,
        row: usize,
        values: &[f32],
    ) -> Result<(), MetricError> {
        let rows = self.rows();
        assert!(row < rows, "row {row} out of bounds for {rows} rows");
        if values.len() != self.order {
            return Err(MetricError::LengthMismatch {
                got: values.len(),
                expected: self.order,
            });
        }
        let max = qary_ops::validate_log_row(row, values)?;
        let dst = &mut self.values[row * self.order..(row + 1) * self.order];
        qary_ops::write_normalized_log_row(values, max, dst);
        Ok(())
    }

    /// Validate, convert, and store non-negative symbol weights into `row`,
    /// leaving the destination row unchanged on error.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    ///
    /// # Errors
    ///
    /// Returns [`MetricError::LengthMismatch`], [`MetricError::InvalidReliability`],
    /// or [`MetricError::ImpossibleRow`].
    #[track_caller]
    pub fn set_row_probabilities(
        &mut self,
        row: usize,
        probabilities: &[f32],
    ) -> Result<(), MetricError> {
        let rows = self.rows();
        assert!(row < rows, "row {row} out of bounds for {rows} rows");
        if probabilities.len() != self.order {
            return Err(MetricError::LengthMismatch {
                got: probabilities.len(),
                expected: self.order,
            });
        }
        let max_p = qary_ops::validate_probability_row(row, probabilities)?;
        let dst = &mut self.values[row * self.order..(row + 1) * self.order];
        qary_ops::write_probabilities_as_log_row(probabilities, max_p, dst);
        Ok(())
    }

    /// Reset `row` to uniform (`0.0`).
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    #[track_caller]
    pub fn set_row_uniform(&mut self, row: usize) {
        let rows = self.rows();
        assert!(row < rows, "row {row} out of bounds for {rows} rows");
        self.values[row * self.order..(row + 1) * self.order].fill(0.0);
    }

    /// Set `row` to a certain symbol (`0.0` at `symbol.to_index()`, `-∞` elsewhere).
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.rows()`.
    #[track_caller]
    pub fn set_row_certain(&mut self, row: usize, symbol: Elem<F>) {
        let rows = self.rows();
        assert!(row < rows, "row {row} out of bounds for {rows} rows");
        let idx = element_index(symbol, self.order);
        let dst = &mut self.values[row * self.order..(row + 1) * self.order];
        dst.fill(f32::NEG_INFINITY);
        dst[idx] = 0.0;
    }

    /// Reset every coordinate row to uniform (`0.0`).
    pub fn fill_uniform(&mut self) {
        self.values.fill(0.0);
    }

    /// Copy validated normalized rows from `src`.
    ///
    /// # Panics
    ///
    /// Panics if `src.rows() != self.rows()`.
    #[track_caller]
    pub fn copy_from_view(&mut self, src: QaryView<'_, F>) {
        assert_eq!(
            self.rows(),
            src.rows(),
            "QaryViewMut::copy_from_view: row count mismatch"
        );
        self.values.copy_from_slice(src.as_slice());
    }
}
