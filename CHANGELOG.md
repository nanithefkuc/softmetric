# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.2] - 2026-12-25

### Added

- Coherent fading and table-driven soft-demapping mappings in `softmetric::channel`:
  `faded_awgn_llr`, `faded_awgn_llr_into`, `DemapRule::{Exact, MaxLog}`,
  `demap_llr_into`, and `demap_qary_into` over caller-supplied `[f32; 2]` IQ tables.
- Direct zero-allocation `q`-ary channel converters into `QaryViewMut` in
  `softmetric::channel`: `orthogonal_awgn_qary_into`, `binary_llrs_to_qary_into`
  (physical `f32` natural-log LLRs over `fgf::binary::BinaryField`), `qec_qary_into`,
  and `qsc_qary_into`.

### Changed

- Added early-exit exact-zero search kernels (`find_first_zero_f32` across
  scalar, SSE, AVX2, and AVX-512 tiers) and short-circuited normalized q-ary
  hard-decision extraction on the first exact zero entry.
  [#12](https://github.com/nanithefkuc/softmetric/issues/12).

## [0.1.1] - 2026-12-20

### Added

- `softmetric::ops::min_sum_extrinsic_striped` for zero-allocation inter-frame
  striped min-sum decoding across `i8`, `i16`, and `f32` LLRs.
  [#7](https://github.com/nanithefkuc/softmetric/issues/7).

### Changed

- Added safe `#[archmage::attune]` x86 SIMD (`V1`/`V2`/`V3`/`V4`) and
  single-pass scalar kernels for uniform and quasi-uniform quantization.
  [#3](https://github.com/nanithefkuc/softmetric/issues/3).
- Added x86 SIMD kernels for `f32` bulk and min-sum ops plus `V4` `i16`
  kernels, pure-integer OMS adjustment paths, and single-patch `min_index`
  writes.
  [#4](https://github.com/nanithefkuc/softmetric/issues/4).
- Added exact Cody–Waite/Estrin x86 `V3`/`V4` `exp_f64` and `ln_f64` kernels
  and stack scratch for the `sum_product_extrinsic` fast path.
  [#5](https://github.com/nanithefkuc/softmetric/issues/5).
- Eliminated the duplicate `exp_f64` pass in `log_to_probabilities_with_max`
  and added x86 `V3`/`V4` kernels for q-ary log normalization, probability
  conversion, and register-fused Walsh–Hadamard transforms.
  [#6](https://github.com/nanithefkuc/softmetric/issues/6).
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
