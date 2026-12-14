//! Contiguous field-typed q-ary log-likelihood messages, views, and slabs.
//!
//! All multi-coordinate containers store `f32` natural-log likelihoods in
//! coordinate-major order (`offset = coordinate * q + elem.to_index()`), keyed
//! strictly by `fgf::FieldElem::{from_index, to_index}` rather than raw bytes.

mod message;
mod slab;
mod view;

pub use message::QaryMessage;
pub use slab::QarySlab;
pub use view::{QaryView, QaryViewMut};
