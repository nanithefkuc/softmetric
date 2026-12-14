# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove`. Each cell reports independent per-host medians, not paired ratios.
- Direction: higher `Melem/s` and `Gelem/s` are better; lower `µs/op` and `ns/op` are better.
- Native best tier: each host runs its runtime-dispatched public `softmetric` kernel tier (`V3` on Golden Cove; `V4` on Willow Cove), compared against permissive competitors (`syndrome`, `aff3ct`) and `softmetric` downgraded at runtime via `SIMD_BACKEND=scalar`.
- Element accounting: `Melem/s` (`10^6` elements/s) and `Gelem/s` (`10^9` elements/s) divide slice length or check degree by the median wall-clock duration.
- Precision: three significant figures, aggregated as the median of three independent Criterion baseline medians (`pub-1`..`pub-3` and `scalar-pub-1`..`scalar-pub-3`).

## Hosts & Provenance

| Host | CPU | Native Tier (`softmetric`) | OS | Rust | C++ Compiler | Pinned Core |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3` (AVX2) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4` (AVX-512) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `softmetric` `0.1.0` (`fgf = "=4.5.0"`, `simdispatch = "=0.2.1"`, `archmage = "=0.9.33"`), features `std,simd,simd512` |
| Harness | Standalone unpublished package `benches/compare/`, Criterion `0.8.2` |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ built with `-O3 -std=c++17`) |
| Execution | Single-threaded (`RAYON_NUM_THREADS=1`), exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Sampling | 20 samples/case/run, 500 ms warm-up, 1500 ms measurement window, 3 runs (`pub-1`..`pub-3`) |
| Correctness gate | `verify_all()` confirms bit-exact quantized (`i8`/`i16`) and `OMS` (`i8`) outputs, exact `NMS` (`f32`) equality, and `SPA` (`f32`) max diff `5.96e-8` before timing |

### Permissive Competitors

| Library | Version / Pin | License | Entry Points Measured |
| --- | --- | --- | --- |
| `syndrome` | `0.6.1` | MIT | `quantize::quantize_llr`, `quantize::quantize_llr_i16` |
| `aff3ct` | `v4.8.0` (`0b10f5cc8931c4b8deacdeade303a6bc522260bf`) | MIT | `tools::Update_rule_OMS<int8_t>`, `tools::Update_rule_NMS<float>`, `tools::Update_rule_SPA<float>` |

## Uniform Fixed-Point Quantization

Deterministic real-to-fixed LLR quantization on interior finite inputs avoiding rounding ties (`UniformQuantizer<i8>` at `I8_SCALE = 4.0`; `UniformQuantizer<i16>` at `scale = 8.0`). Both implementations produce bit-exact outputs across all sizes.

| Format | Elements | `softmetric` (`µs/op`) | `syndrome` (`µs/op`) | `softmetric` (`Melem/s`) | `syndrome` (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i8` (`UniformQuantizer<i8>`) | 64 | 0.169 / 0.305 | 0.116 / 0.254 | 378 / 210 | 551 / 252 |
| `i8` (`UniformQuantizer<i8>`) | 1024 | 2.68 / 4.80 | 1.87 / 4.07 | 383 / 214 | 547 / 252 |
| `i8` (`UniformQuantizer<i8>`) | 4096 | 10.7 / 19.2 | 7.45 / 16.3 | 383 / 214 | 550 / 252 |
| `i16` (`UniformQuantizer<i16>`) | 64 | 0.170 / 0.306 | 0.117 / 0.257 | 376 / 209 | 546 / 249 |
| `i16` (`UniformQuantizer<i16>`) | 1024 | 2.68 / 4.80 | 1.87 / 4.10 | 382 / 213 | 548 / 249 |
| `i16` (`UniformQuantizer<i16>`) | 4096 | 10.7 / 19.2 | 7.46 / 16.4 | 383 / 214 | 549 / 250 |

`softmetric` explicitly checks `NaN`, `±∞`, and finite-to-sentinel boundary clamping (`±MAX` distinct from `±INFINITY`) using widened `f64` intermediates to avoid `f32` scale overflow, while `syndrome` executes an unchecked `f32` multiply-round-clamp loop.

## Single-Parity Check-Node Extrinsic Updates

Single check-node extrinsic update over identical degree-`d` slices. `softmetric` (`SIMD_BACKEND=scalar`) uses the same public entry points with SIMD dispatch disabled at runtime.

| Rule | Degree | `softmetric` native (`ns/op`) | `softmetric` scalar (`ns/op`) | `aff3ct` (`ns/op`) | `softmetric` (`Melem/s`) | `aff3ct` (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OMS` (`i8`, `beta=1`) | 6 | 21.0 / 40.0 | 21.0 / 40.0 | 12.9 / 29.0 | 286 / 150 | 465 / 207 |
| `OMS` (`i8`, `beta=1`) | 24 | 51.8 / 101 | 52.2 / 100 | 40.6 / 85.5 | 463 / 239 | 591 / 281 |
| `OMS` (`i8`, `beta=1`) | 64 | 27.6 / 89.7 | 104 / 218 | 99.4 / 199 | 2320 / 714 | 644 / 322 |
| `NMS` (`f32`, `alpha=0.75`) | 6 | 14.9 / 26.2 | 14.6 / 26.1 | 11.4 / 19.1 | 402 / 229 | 528 / 315 |
| `NMS` (`f32`, `alpha=0.75`) | 24 | 53.4 / 86.6 | 53.3 / 86.3 | 34.4 / 60.7 | 450 / 277 | 698 / 396 |
| `NMS` (`f32`, `alpha=0.75`) | 64 | 144 / 226 | 144 / 226 | 96.3 / 161 | 444 / 283 | 665 / 398 |
| `SPA` (`f32`) | 6 | 100 / 191 | 100 / 190 | 66.2 / 165 | 59.9 / 31.5 | 90.6 / 36.5 |
| `SPA` (`f32`) | 24 | 351 / 686 | 351 / 698 | 151 / 367 | 68.4 / 35.0 | 159 / 65.4 |
| `SPA` (`f32`) | 64 | 910 / 1770 | 910 / 1760 | 363 / 882 | 70.3 / 36.2 | 177 / 72.5 |

Notes:
- At `deg = 64`, `softmetric` dispatches `OMS` (`i8`) to vectorized `_mm_minpos_epu16` + parity movemask kernels, outperforming AFF3CT's header-only scalar update by `3.60x` (Golden Cove) and `2.22x` (Willow Cove). Degrees below 32 stay on the scalar path so dispatch and tail transitions do not penalize tiny checks.
- `softmetric`'s `SPA` (`sum_product_extrinsic_with_scratch`) evaluates pure-Rust `#![no_std]` `f64` transcendental series (`exp_f64`/`ln_f64`) so `std` and `no_std` targets produce identical bit-level behavior across edge regimes, whereas AFF3CT `Update_rule_SPA<float>` delegates to platform `<cmath>` `std::tanh`/`std::atanh` in `float`.

## `softmetric` Public-API Baselines (No Direct Permissive Competitor)

No standalone permissive competitor crate was found for sentinel-aware disjoint fixed-point LLR vector arithmetic (`canonicalize_in_place`, saturating sentinel-preserving `add_assign`/`sub_assign`, `magnitudes_into`), two-range quasi-uniform quantization, deterministic `#![no_std]` channel LLR mapping, or q-ary Walsh–Hadamard / probability transforms. Speedups below compare runtime-dispatched native SIMD against `SIMD_BACKEND=scalar` through the exact same public API.

### Sentinel-Aware Binary LLR Bulk Operations

| Operation | Elements | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup | Native Throughput (`Gelem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `canonicalize_in_place::<i8>` | 64 | 3.31 / 5.01 | 4.82 / 9.36 | 1.46x / 1.87x | 19.3 / 12.8 |
| `canonicalize_in_place::<i8>` | 1024 | 24.2 / 19.4 | 66.5 / 113 | 2.75x / 5.85x | 42.3 / 52.8 |
| `canonicalize_in_place::<i8>` | 4096 | 95.6 / 59.6 | 266 / 420 | 2.78x / 7.05x | 42.8 / 68.7 |
| `add_assign::<i8>` | 64 | 5.33 / 14.9 | 14.3 / 25.8 | 2.67x / 1.73x | 12.0 / 4.29 |
| `add_assign::<i8>` | 1024 | 54.4 / 59.6 | 226 / 371 | 4.16x / 6.23x | 18.8 / 17.2 |
| `add_assign::<i8>` | 4096 | 222 / 217 | 917 / 1490 | 4.13x / 6.88x | 18.5 / 18.9 |
| `sub_assign::<i8>` | 64 | 5.33 / 14.6 | 19.4 / 34.3 | 3.65x / 2.35x | 12.0 / 4.38 |
| `sub_assign::<i8>` | 1024 | 54.6 / 59.9 | 306 / 521 | 5.61x / 8.70x | 18.8 / 17.1 |
| `sub_assign::<i8>` | 4096 | 227 / 216 | 1280 / 2200 | 5.64x / 10.2x | 18.1 / 18.9 |
| `hard_into::<i8>` | 64 | 3.62 / 7.02 | 3.73 / 5.68 | 1.03x / 0.81x | 17.7 / 9.12 |
| `hard_into::<i8>` | 1024 | 11.5 / 17.3 | 15.1 / 38.6 | 1.32x / 2.23x | 89.4 / 59.1 |
| `hard_into::<i8>` | 4096 | 38.7 / 60.8 | 57.2 / 129 | 1.48x / 2.12x | 106 / 67.3 |
| `magnitudes_into::<i8>` | 64 | 3.84 / 7.35 | 5.33 / 10.7 | 1.39x / 1.45x | 16.7 / 8.71 |
| `magnitudes_into::<i8>` | 1024 | 21.0 / 21.4 | 75.7 / 129 | 3.61x / 6.02x | 48.8 / 47.9 |
| `magnitudes_into::<i8>` | 4096 | 79.1 / 89.9 | 305 / 484 | 3.86x / 5.39x | 51.8 / 45.6 |
| `add_assign::<i16>` | 64 | 9.61 / 17.1 | 17.6 / 33.4 | 1.83x / 1.95x | 6.66 / 3.73 |
| `add_assign::<i16>` | 1024 | 128 / 114 | 277 / 449 | 2.16x / 3.95x | 8.00 / 9.01 |
| `add_assign::<i16>` | 4096 | 515 / 455 | 1130 / 1880 | 2.20x / 4.12x | 7.96 / 9.00 |

For `hard_into::<i8>` at 64 bytes on Willow Cove, the compiler auto-vectorizes the tiny 64-byte scalar loop in AVX2 without a 512-bit transition, making scalar slightly faster at 64 elements before explicit AVX-512 kernels take over at `1024–4096` elements.

### Fixed-Point Normalized Min-Sum (`i8` & `i16`)

| Operation | Degree | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 6 | 21.0 / 40.0 | 21.0 / 40.0 | 1.00x / 1.00x |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 24 | 52.2 / 101 | 52.0 / 100 | 1.00x / 0.99x |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 64 | 27.6 / 89.6 | 104 / 217 | 3.77x / 2.42x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 6 | 17.4 / 34.6 | 17.3 / 34.6 | 1.00x / 1.00x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 24 | 45.1 / 74.7 | 44.0 / 84.8 | 0.98x / 1.14x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 64 | 38.6 / 77.1 | 97.6 / 200 | 2.53x / 2.60x |

### Channel & Quasi-Uniform Quantization

| Operation | Elements | Latency (`ns/op`) | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: |
| `awgn_llr_into` (`f32`) | 64 | 3.20 / 7.02 | 20000 / 9120 |
| `awgn_llr_into` (`f32`) | 1024 | 55.4 / 107 | 18500 / 9530 |
| `awgn_llr_into` (`f32`) | 4096 | 174 / 426 | 23600 / 9620 |
| `QuasiUniformQuantizer::<i8>` | 64 | 260 / 469 | 246 / 136 |
| `QuasiUniformQuantizer::<i8>` | 1024 | 4170 / 7520 | 246 / 136 |
| `QuasiUniformQuantizer::<i8>` | 4096 | 16700 / 30100 | 246 / 136 |

### Q-ary Log-Likelihood & Walsh–Hadamard Transforms

| Operation | Order (`q`) | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup | Native Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hadamard_in_place` (`f32`) | 16 | 18.9 / 30.9 | 24.1 / 41.1 | 1.27x / 1.33x | 845 / 517 |
| `hadamard_in_place` (`f32`) | 64 | 71.0 / 104 | 98.8 / 172 | 1.39x / 1.65x | 901 / 613 |
| `hadamard_in_place` (`f32`) | 256 | 215 / 351 | 365 / 623 | 1.70x / 1.78x | 1190 / 729 |
| `log_to_probabilities` (`f32`) | 16 | 190 / 386 | 190 / 386 | 1.00x / 1.00x | 84.1 / 41.4 |
| `log_to_probabilities` (`f32`) | 64 | 770 / 1550 | 770 / 1550 | 1.00x / 1.00x | 83.1 / 41.2 |
| `log_to_probabilities` (`f32`) | 256 | 3070 / 6230 | 3070 / 6230 | 1.00x / 1.00x | 83.3 / 41.1 |
| `normalize_log` (`f32`) | 16 | 10.3 / 21.6 | 10.3 / 21.5 | 1.00x / 1.00x | 1550 / 742 |
| `normalize_log` (`f32`) | 64 | 67.6 / 108 | 67.1 / 109 | 0.99x / 1.00x | 946 / 590 |
| `normalize_log` (`f32`) | 256 | 283 / 449 | 283 / 448 | 1.00x / 1.00x | 905 / 570 |
