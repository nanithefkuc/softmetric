//! Finite-alphabet likelihood messages, quantization, channel models, and SIMD
//! metric kernels.
//!
//! `softmetric` provides allocation-conscious binary (`i8`, `i16`, `f32`) and
//! field-typed q-ary log-likelihood primitives without `unsafe` code:
//!
//! - [`llr`]: sealed [`llr::Llr`] trait with disjoint canonicalization and
//!   widened [`llr::Evidence`] accumulators.
//! - [`quantize`]: linear ([`quantize::UniformQuantizer`]) and two-range
//!   ([`quantize::QuasiUniformQuantizer`]) quantizers with frozen decoder scales.
//! - [`channel`]: deterministic `no_std` BI-AWGN, faded AWGN, BSC, BEC,
//!   coherent table-driven soft demapping, and direct q-ary channel converters.
//! - [`qary`]: field-indexed coordinate-major normalized log-likelihood
//!   containers ([`qary::QarySlab`], [`qary::QaryView`], [`qary::QaryViewMut`],
//!   [`qary::QaryMessage`]).
//! - [`ops`]: bulk binary SIMD kernels, stable sum-product & min-sum
//!   check-node updates, Polar boxplus/combine helpers, normalization, and WHT.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod channel;
mod error;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub(crate) mod kernel;
pub mod llr;
pub(crate) mod math;
pub mod ops;
pub mod qary;
pub mod quantize;

pub use error::MetricError;
