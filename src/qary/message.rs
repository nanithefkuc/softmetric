//! Single-coordinate borrowed q-ary normalized log-likelihood row.

use crate::MetricError;
use crate::ops;
use core::fmt;
use core::marker::PhantomData;
use fgf::{Elem, Field, FieldElem};

pub(crate) fn field_order<F: Field>() -> Result<usize, MetricError> {
    usize::try_from(F::ORDER).map_err(|_| MetricError::OrderTooLarge { order: F::ORDER })
}

pub(crate) fn element_index<F: Field>(elem: Elem<F>, order: usize) -> usize {
    let idx = usize::try_from(elem.to_index()).expect("validated field order fits usize");
    debug_assert!(idx < order);
    idx
}

pub(crate) fn argmax_lowest_index(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = values[0];
    for (idx, &val) in values.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Borrowed view of one normalized q-ary coordinate row (`len == q`).
///
/// Natural-log likelihoods in `F` presentation index order (`0..q`): maximum
/// finite entry is `0.0` and `-∞` marks an impossible symbol.
pub struct QaryMessage<'a, F: Field> {
    values: &'a [f32],
    field: PhantomData<F>,
}

impl<F: Field> Copy for QaryMessage<'_, F> {}

impl<F: Field> Clone for QaryMessage<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Field> PartialEq for QaryMessage<'_, F> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<F: Field> fmt::Debug for QaryMessage<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QaryMessage")
            .field("order", &self.values.len())
            .field("values", &self.values)
            .finish()
    }
}

impl<'a, F: Field> QaryMessage<'a, F> {
    #[inline]
    pub(crate) fn new_validated(values: &'a [f32]) -> Self {
        Self {
            values,
            field: PhantomData,
        }
    }

    /// Number of symbols `q` in this field.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.values.len()
    }

    /// Normalized natural-log likelihoods indexed by `elem.to_index()`.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &'a [f32] {
        self.values
    }

    /// Normalized log likelihood assigned to field element `symbol`.
    #[inline]
    #[must_use]
    pub fn log_likelihood(&self, symbol: Elem<F>) -> f32 {
        self.values[element_index(symbol, self.values.len())]
    }

    /// Most likely symbol, breaking ties by lowest presentation index.
    #[must_use]
    pub fn hard_decision(&self) -> Elem<F> {
        let best = argmax_lowest_index(self.values);
        let idx = u128::try_from(best).expect("usize fits u128");
        Elem::<F>::from_index(idx).expect("validated row index fits field order")
    }

    /// Convert this single coordinate row into normalized unit-mass probabilities
    /// in `out`, without allocating.
    ///
    /// `-∞` entries produce exact `0.0`; surviving entries are nonnegative and
    /// finite, normalized using an `f64` denominator in fixed index order so
    /// their sum equals `1.0` within floating-point rounding error.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != self.order()`.
    #[track_caller]
    pub fn probabilities_into(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.values.len(),
            "QaryMessage::probabilities_into: output length {} != order {}",
            out.len(),
            self.values.len()
        );
        ops::qary::log_to_probabilities_validated(self.values, out);
    }
}
