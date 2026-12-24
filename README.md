> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# softmetric — Finite-Alphabet Likelihood Messages & Metric Kernels

Binary log-likelihood ratio (`Llr`) representations, uniform and quasi-uniform
quantization, deterministic channel LLR mappings, contiguous field-typed q-ary
likelihood slabs, widened variable-evidence accumulators, and runtime-dispatched
SIMD metric operations.

`softmetric` owns the representation and arithmetic of likelihoods; soft-decision
decoders (`bp-engine`, list/reliability/polar engines) compose these primitives
over their own graphs and schedules without duplicating SIMD kernels or `unsafe`.

The crate root carries `#![forbid(unsafe_code)]` and builds under `#![no_std]`
with `alloc`.

## Installation

The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
softmetric = "0.1.0"
fgf = "4.5.0"
```

### Features

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Runtime CPU detection via `simdispatch` and `fgf/std` |
| `simd` | Yes | Implies `std`; enables safe Archmage SIMD metric kernels |
| `simd512` | No | Implies `simd`; opts into AVX-512 `V4` kernels on capable `x86_64` hosts |
| `internals` | No | Visibility-only unstable inspection & differential-testing facade |

## Modules

| Module | Contents |
| --- | --- |
| `softmetric` | `MetricError` |
| `softmetric::llr` | Sealed `Llr` (`i8`, `i16`, `f32`), `Evidence<L>` widened accumulator |
| `softmetric::quantize` | `I8_SCALE`, `I16_SCALE`, `QUASI_THRESHOLD`, `QUASI_GROWTH`, `UniformQuantizer`, `QuasiUniformQuantizer` |
| `softmetric::channel` | `awgn_llr[_into]`, `faded_awgn_llr[_into]`, `bsc_llr[_into]`, `bec_llr[_into]`, `DemapRule`, `demap_llr_into`, `demap_qary_into`, `orthogonal_awgn_qary_into`, `binary_llrs_to_qary_into`, `qec_qary_into`, `qsc_qary_into` |
| `softmetric::qary` | `QarySlab<F>`, `QaryView<'a, F>`, `QaryViewMut<'a, F>`, `QaryMessage<'a, F>` (`F: fgf::Field`) |
| `softmetric::ops` | Bulk binary LLR ops (`add_assign`, `sub_assign`, `min_sum_extrinsic`, `sum_product_extrinsic[_scaled]`, `boxplus_exact`, `boxplus_min_sum`, `combine`, `variable_extrinsic_into`, `hard_into`, `magnitudes_into`, `all_finite`) and q-ary ops (`normalize_log`, `log_to_probabilities`, `probabilities_to_log`, `hadamard_in_place`, `inverse_hadamard_in_place`, `select_top_indices`) |

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT.
