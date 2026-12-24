# AGENTS.md — `softmetric`

Crate-local authority for `softmetric` (Layer 1: finite-alphabet likelihood
representations, quantization, channel models, and SIMD metric kernels).

## Feature Matrix & Commands

- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.
- Dependencies (`U4`): SemVer caret floors `fgf = "4.5.0"`, `simdispatch = "0.2.1"`, optional `archmage = "0.9.33"`.
- Features:
  - `default = ["std", "simd"]`
  - `std` — forwards to `fgf/std` and `simdispatch/std`.
  - `simd` — implies `std`, enables `dep:archmage` and `fgf/simd`.
  - `simd512` — implies `simd`, forwards `archmage/avx512`, `simdispatch/avx512`, `fgf/simd512`.
  - `internals` — visibility-only (`src/internals.rs`), activates no dependencies.
- Validation: `just validate` (`lint`, `doc`, `features`, `coverage`, `cross`, `package`, `publish-dry`).

## Closed Public Module Set (`A1`)

Every stable item has one canonical path; do not add duplicate root re-exports.

| Path | Owned Surface |
| --- | --- |
| `softmetric` (root) | `MetricError` |
| `softmetric::llr` | Sealed `Llr` (`i8`, `i16`, `f32`), widened `Evidence<L>` |
| `softmetric::quantize` | `I8_SCALE`, `I16_SCALE`, `QUASI_THRESHOLD`, `QUASI_GROWTH`, `UniformQuantizer<L>`, `QuasiUniformQuantizer<L>` |
| `softmetric::channel` | `awgn_llr`, `awgn_llr_into`, `faded_awgn_llr`, `faded_awgn_llr_into`, `bsc_llr`, `bsc_llr_into`, `bec_llr`, `bec_llr_into`, `DemapRule`, `demap_llr_into`, `demap_qary_into`, `orthogonal_awgn_qary_into`, `binary_llrs_to_qary_into`, `qec_qary_into`, `qsc_qary_into` |
| `softmetric::qary` | `QarySlab<F>`, `QaryView<'a, F>`, `QaryViewMut<'a, F>`, `QaryMessage<'a, F>` (`F: fgf::Field`) |
| `softmetric::ops` | Binary bulk LLR & polar/variable ops; q-ary normalization, log/prob conversion, WHT butterflies, top-k selection |
| `softmetric::internals` | *(feature `internals`)* Active tier inspection & direct per-tier kernel entry points |

## Error Classification (`A3`)

| Category | Mechanism | Operations |
| --- | --- | --- |
| Type-constant invariants (`E1`) | Sealed trait | `Llr` limited to `i8`, `i16`, `f32`; `F: fgf::Field` on q-ary containers and `F: fgf::binary::BinaryField` on `binary_llrs_to_qary_into` |
| Caller contract violations (`E3`) | Panic (`#[track_caller]`) | Mismatched slice lengths in `_into`/`_assign`/ops; invalid `scale <= 0`, `noise_variance <= 0`, `bsc_llr` `crossover` outside `(0, 1)`, `qsc_qary_into` `crossover` outside `[0, 1]`, `demap_*` constellation table length/finiteness violations (`2..=65_536` power-of-two or `== out.order()`), `normalization` outside `(0, 1]`, `offset < 0`; non-power-of-two/zero WHT length; out-of-range indexed setters on `QaryViewMut`; invalid `select_top_indices` scratch/k bounds |
| Ingestion & geometry outcomes (`E4`) | `Result<_, MetricError>` / `Option<_>` | `OrderTooLarge`, `GeometryOverflow`, `LengthMismatch`, `InvalidReliability`, `ImpossibleRow`, `UnnormalizedRow`, `ReserveFailed`; `QaryView::row` returns `Option` |

## Crate-Local Invariants

- **LLR encoding:** $L = \ln(P(0)/P(1))$; `i8` finite `-63..=63`, `±127` sentinel; `i16` finite `-16383..=16383`, `±32767` sentinel; `f32` finite `-1e6..=1e6`, `±∞` sentinel. Always recognize exact sentinels before canonicalizing remaining values into `±MAX`; `NaN -> 0.0`.
- **Q-ary layout:** Coordinate-major `offset = row * q + elem.to_index()` via `fgf::FieldElem`; natural log with exact `max == 0.0`; finite normalization difference underflow saturates to `-f32::MAX`.
- **No `unsafe` & no graph/decoder ownership:** Keep `#![forbid(unsafe_code)]`; no `fgraph`, schedules, or codec assumptions.
- **Allocation proof (`A4`):** Extend `tests/zero_alloc.rs` for every steady-state `_into`/`_assign`/`_in_place`/`Evidence` path.
- **Code layout:** `lib.rs` and every `mod.rs` hold declarations and docs only. Every `MetricError` variant must be constructed by library code.
