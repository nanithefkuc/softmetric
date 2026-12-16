# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Relaxed dependency requirements in `Cargo.toml` from exact (`=`) pins to SemVer caret floors and migrated SIMD kernels (`x86_64`, `aarch64`, `wasm32`) to `#[archmage::attune]`.

## [0.1.0] - 2026-12-14

### Added

- Initial `softmetric` Layer-1 crate extracted as the canonical finite-alphabet
  likelihood representation and metric-kernel owner (`#![no_std]`, `#![forbid(unsafe_code)]`).
- Sealed `softmetric::llr::Llr` for `i8`, `i16`, and `f32` with disjoint
  canonicalization, sticky `±INFINITY` known-bit sentinels, and widened `Evidence<L>`.
- `softmetric::quantize` (`UniformQuantizer<L>`, `QuasiUniformQuantizer<L>`,
  frozen scale/threshold/growth constants) and `softmetric::channel` (`awgn_llr[_into]`,
  `bsc_llr[_into]`, `bec_llr[_into]`).
- Field-typed contiguous q-ary log-likelihood containers in `softmetric::qary`
  (`QarySlab<F>`, `QaryView<'a, F>`, `QaryViewMut<'a, F>`, `QaryMessage<'a, F>`)
  keyed via `fgf::FieldElem::{from_index, to_index}`.
- Shared bulk binary and q-ary metric operations in `softmetric::ops` with safe
  Archmage SIMD kernels dispatched via `simdispatch = "=0.2.1"`.
