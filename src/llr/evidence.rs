//! Widened variable-evidence accumulators for exact exclusion across schedules.

use super::Llr;
use core::fmt::{self, Debug};
use core::marker::PhantomData;

pub trait Accumulator: Copy + Default + Debug + PartialEq + Send + Sync + 'static {
    type LlrType: Llr;

    fn add_llr(&mut self, value: Self::LlrType);
    fn sub_llr(&mut self, value: Self::LlrType);
    fn project(&self) -> Self::LlrType;
    fn project_excluding(&self, value: Self::LlrType) -> Self::LlrType;
}

/// Integer widened accumulator (`i64` covers up to `u32::MAX` edges even at `i16::MAX`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntAcc<L> {
    finite_sum: i64,
    pos_inf: u64,
    neg_inf: u64,
    _marker: PhantomData<L>,
}

macro_rules! impl_int_acc {
    ($ty:ty) => {
        impl Accumulator for IntAcc<$ty> {
            type LlrType = $ty;

            #[inline]
            fn add_llr(&mut self, value: $ty) {
                if value == <$ty as Llr>::INFINITY {
                    self.pos_inf += 1;
                } else if value == -<$ty as Llr>::INFINITY {
                    self.neg_inf += 1;
                } else {
                    self.finite_sum += i64::from(value.canonicalize());
                }
            }

            #[inline]
            fn sub_llr(&mut self, value: $ty) {
                if value == <$ty as Llr>::INFINITY {
                    debug_assert!(self.pos_inf > 0, "excluding absent +INFINITY sentinel");
                    self.pos_inf = self.pos_inf.saturating_sub(1);
                } else if value == -<$ty as Llr>::INFINITY {
                    debug_assert!(self.neg_inf > 0, "excluding absent -INFINITY sentinel");
                    self.neg_inf = self.neg_inf.saturating_sub(1);
                } else {
                    self.finite_sum -= i64::from(value.canonicalize());
                }
            }

            #[inline]
            #[allow(clippy::cast_possible_truncation)]
            fn project(&self) -> $ty {
                match (self.pos_inf > 0, self.neg_inf > 0) {
                    (false, false) => {
                        let bound = i64::from(<$ty as Llr>::MAX);
                        self.finite_sum.clamp(-bound, bound) as $ty
                    }
                    (true, false) => <$ty as Llr>::INFINITY,
                    (false, true) => -<$ty as Llr>::INFINITY,
                    (true, true) => 0,
                }
            }

            #[inline]
            fn project_excluding(&self, value: $ty) -> $ty {
                let mut copy = *self;
                copy.sub_llr(value);
                copy.project()
            }
        }
    };
}

impl_int_acc!(i8);
impl_int_acc!(i16);

/// Widened `f64` accumulator with explicit sentinel counts for `f32` LLRs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatAcc {
    finite_sum: f64,
    pos_inf: u64,
    neg_inf: u64,
}

impl Accumulator for FloatAcc {
    type LlrType = f32;

    #[inline]
    fn add_llr(&mut self, value: f32) {
        let c = value.canonicalize();
        if c == f32::INFINITY {
            self.pos_inf += 1;
        } else if c == f32::NEG_INFINITY {
            self.neg_inf += 1;
        } else {
            self.finite_sum += f64::from(c);
        }
    }

    #[inline]
    fn sub_llr(&mut self, value: f32) {
        let c = value.canonicalize();
        if c == f32::INFINITY {
            debug_assert!(self.pos_inf > 0, "excluding absent +INFINITY sentinel");
            self.pos_inf = self.pos_inf.saturating_sub(1);
        } else if c == f32::NEG_INFINITY {
            debug_assert!(self.neg_inf > 0, "excluding absent -INFINITY sentinel");
            self.neg_inf = self.neg_inf.saturating_sub(1);
        } else {
            self.finite_sum -= f64::from(c);
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn project(&self) -> f32 {
        match (self.pos_inf > 0, self.neg_inf > 0) {
            (false, false) => {
                let bound = f64::from(<f32 as Llr>::MAX);
                let out = self.finite_sum.clamp(-bound, bound) as f32;
                if out == 0.0 { 0.0 } else { out }
            }
            (true, false) => f32::INFINITY,
            (false, true) => f32::NEG_INFINITY,
            (true, true) => 0.0,
        }
    }

    #[inline]
    fn project_excluding(&self, value: f32) -> f32 {
        let mut copy = *self;
        copy.sub_llr(value);
        copy.project()
    }
}

/// Widened running LLR evidence accumulator at a single variable node.
///
/// Tracks the widened sum (`i64` for fixed-point LLRs, `f64` for `f32`) plus
/// separate positive and negative known-bit sentinel counts. Excluding an
/// incoming message removes its contribution *before* clamping to `±MAX`, so
/// saturation at the posterior never corrupts extrinsic exclusion.
///
/// For floating-point `f32` LLRs, the `f64` accumulator provides widened
/// precision rather than universal cancellation immunity across extreme
/// exponent ratios.
#[derive(Clone, Copy, PartialEq)]
pub struct Evidence<L: Llr> {
    acc: L::EvidenceAcc,
}

impl<L: Llr> Default for Evidence<L> {
    #[inline]
    fn default() -> Self {
        Self::new(L::default())
    }
}

impl<L: Llr> fmt::Debug for Evidence<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Evidence")
            .field("posterior", &self.posterior())
            .finish()
    }
}

impl<L: Llr> Evidence<L> {
    /// Initialize an accumulator seeded with `channel`.
    #[inline]
    #[must_use]
    pub fn new(channel: L) -> Self {
        let mut acc = L::EvidenceAcc::default();
        acc.add_llr(channel);
        Self { acc }
    }

    /// Incorporate an incoming observation `value`.
    #[inline]
    pub fn add(&mut self, value: L) {
        self.acc.add_llr(value);
    }

    /// Replace a previously added `old` message with `new`.
    ///
    /// # Precondition
    ///
    /// `old` must match a message previously incorporated into this accumulator
    /// (for sentinels, a positive matching sentinel count must remain).
    #[inline]
    pub fn replace(&mut self, old: L, new: L) {
        self.acc.sub_llr(old);
        self.acc.add_llr(new);
    }

    /// Project the total posterior LLR into `L`.
    #[inline]
    #[must_use]
    pub fn posterior(&self) -> L {
        self.acc.project()
    }

    /// Project the extrinsic LLR obtained by removing one previously added `value`.
    ///
    /// # Precondition
    ///
    /// `value` must match an observation currently accounted for in this
    /// accumulator.
    #[inline]
    #[must_use]
    pub fn excluding(&self, value: L) -> L {
        self.acc.project_excluding(value)
    }
}
