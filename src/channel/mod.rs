//! Deterministic finite-alphabet channel likelihood mappings (`no_std`, zero allocation).
//!
//! Covers:
//! - Binary AWGN (flat and real-amplitude faded), BSC, and BEC LLR mappings
//!   (`L = ln(P(0) / P(1))`).
//! - Table-driven complex coherent soft demapping (`&[[f32; 2]]` constellations
//!   indexed by label, LSB-first bit order, per-real-dimension variance `N0 / 2`)
//!   into binary bit LLRs ([`demap_llr_into`]) or normalized q-ary slabs
//!   ([`demap_qary_into`]).
//! - Direct q-ary channel converters into [`crate::qary::QaryViewMut`]:
//!   [`orthogonal_awgn_qary_into`], [`binary_llrs_to_qary_into`],
//!   [`qec_qary_into`], and [`qsc_qary_into`].

mod binary;
mod demap;
mod qary;

pub use binary::{
    awgn_llr, awgn_llr_into, bec_llr, bec_llr_into, bsc_llr, bsc_llr_into, faded_awgn_llr,
    faded_awgn_llr_into,
};
pub use demap::{DemapRule, demap_llr_into, demap_qary_into};
pub use qary::{binary_llrs_to_qary_into, orthogonal_awgn_qary_into, qec_qary_into, qsc_qary_into};
