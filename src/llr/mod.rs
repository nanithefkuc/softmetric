//! Binary scalar LLR representations and widened variable-evidence accumulators.
//!
//! Sign convention: `L = ln(P(0) / P(1))`, so positive favors bit `0`, negative
//! favors bit `1`, and `0` represents complete erasure / neutral evidence.
//! Hard-decision ties resolve to `0`.

mod evidence;
mod repr;

pub use evidence::Evidence;
pub use repr::Llr;
