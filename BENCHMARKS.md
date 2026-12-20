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
| Crate | `softmetric` `0.1.1` (`fgf = "4.5.0"`, `simdispatch = "0.2.1"`, `archmage = "0.9.33"`; `benches/compare` resolves `fgf 4.5.1`), features `std,simd,simd512` |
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
| `i8` (`UniformQuantizer<i8>`) | 64 | 0.0420 / 0.0346 | 0.116 / 0.255 | 1520 / 1850 | 550 / 251 |
| `i8` (`UniformQuantizer<i8>`) | 1024 | 0.630 / 0.511 | 1.87 / 4.07 | 1630 / 2000 | 547 / 251 |
| `i8` (`UniformQuantizer<i8>`) | 4096 | 2.51 / 2.04 | 7.49 / 16.3 | 1630 / 2010 | 547 / 252 |
| `i16` (`UniformQuantizer<i16>`) | 64 | 0.0406 / 0.0343 | 0.117 / 0.258 | 1570 / 1860 | 546 / 248 |
| `i16` (`UniformQuantizer<i16>`) | 1024 | 0.623 / 0.510 | 1.87 / 4.12 | 1640 / 2010 | 548 / 249 |
| `i16` (`UniformQuantizer<i16>`) | 4096 | 2.44 / 2.04 | 7.46 / 16.4 | 1680 / 2010 | 549 / 249 |

`softmetric` explicitly checks `NaN`, `±∞`, and finite-to-sentinel boundary clamping (`±MAX` distinct from `±INFINITY`) using widened `f64` intermediates inside AVX2/AVX-512 SIMD kernels to avoid `f32` scale overflow, outperforming `syndrome`'s unchecked scalar `f32` multiply-round-clamp loop on both hosts (`2.77x–3.05x` on Golden Cove; `7.36x–8.08x` on Willow Cove).

## Single-Parity Check-Node Extrinsic Updates

Single check-node extrinsic update over identical degree-`d` slices. `softmetric` (`SIMD_BACKEND=scalar`) uses the same public entry points with SIMD dispatch disabled at runtime.

| Rule | Degree | `softmetric` native (`ns/op`) | `softmetric` scalar (`ns/op`) | `aff3ct` (`ns/op`) | `softmetric` (`Melem/s`) | `aff3ct` (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OMS` (`i8`, `beta=1`) | 6 | 16.5 / 30.7 | 16.4 / 30.7 | 12.9 / 29.0 | 364 / 195 | 464 / 207 |
| `OMS` (`i8`, `beta=1`) | 24 | 30.5 / 64.8 | 32.7 / 65.1 | 40.6 / 85.4 | 786 / 371 | 591 / 281 |
| `OMS` (`i8`, `beta=1`) | 64 | 20.3 / 37.6 | 71.2 / 143 | 105 / 197 | 3150 / 1700 | 612 / 325 |
| `NMS` (`f32`, `alpha=0.75`) | 6 | 16.0 / 25.1 | 15.6 / 25.1 | 11.4 / 19.1 | 375 / 239 | 528 / 314 |
| `NMS` (`f32`, `alpha=0.75`) | 24 | 20.0 / 45.5 | 36.3 / 58.2 | 35.8 / 60.6 | 1200 / 528 | 671 / 396 |
| `NMS` (`f32`, `alpha=0.75`) | 64 | 27.7 / 68.4 | 100 / 152 | 95.3 / 161 | 2310 / 936 | 672 / 397 |
| `SPA` (`f32`) | 6 | 71.8 / 132 | 83.2 / 151 | 66.3 / 164 | 83.5 / 45.3 | 90.5 / 36.5 |
| `SPA` (`f32`) | 24 | 155 / 266 | 273 / 542 | 150 / 367 | 155 / 90.1 | 160 / 65.3 |
| `SPA` (`f32`) | 64 | 413 / 662 | 721 / 1360 | 363 / 883 | 155 / 96.6 | 177 / 72.5 |

Notes:
- At `deg = 24` and `deg = 64`, `softmetric` beats AFF3CT on both `OMS` (`i8`) and `NMS` (`f32`) across both hosts (at `deg = 64`, `5.15x` / `5.23x` faster for `OMS` and `3.44x` / `2.35x` faster for `NMS`). `V4` delegates short `i8` checks (`< 64`), `i16` checks (`< 128`), and `f32` checks (`< 16`) to `V3` to avoid 512-bit transition overhead; degrees below 16 (`i8`/`i16`) or 8 (`f32`) stay scalar.
- `softmetric`'s `SPA` (`sum_product_extrinsic_with_scratch`) evaluates pure-Rust `#![no_std]` Cody–Waite/Estrin `f64` series (`exp_f64`/`ln_f64`) with AVX2/AVX-512 kernels and stack scratch, beating AFF3CT `<cmath>` across all three measured degrees on Willow Cove (`V4`) while keeping bit-identical behavior across `std` and `no_std`.

## `softmetric` Public-API Baselines (No Direct Permissive Competitor)

No standalone permissive competitor crate was found for sentinel-aware disjoint fixed-point LLR vector arithmetic (`canonicalize_in_place`, saturating sentinel-preserving `add_assign`/`sub_assign`, `magnitudes_into`), two-range quasi-uniform quantization, deterministic `#![no_std]` channel LLR mapping, or q-ary Walsh–Hadamard / probability transforms. Speedups below compare runtime-dispatched native SIMD against `SIMD_BACKEND=scalar` through the exact same public API.

### Sentinel-Aware Binary LLR Bulk Operations

| Operation | Elements | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup | Native Throughput (`Gelem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `canonicalize_in_place::<i8>` | 64 | 3.33 / 5.35 | 4.79 / 9.02 | 1.44x / 1.69x | 19.2 / 12.0 |
| `canonicalize_in_place::<i8>` | 1024 | 24.2 / 14.3 | 66.4 / 114 | 2.74x / 7.94x | 42.3 / 71.4 |
| `canonicalize_in_place::<i8>` | 4096 | 95.6 / 60.4 | 266 / 419 | 2.78x / 6.94x | 42.8 / 67.8 |
| `add_assign::<i8>` | 64 | 6.32 / 13.9 | 14.4 / 24.9 | 2.29x / 1.78x | 10.1 / 4.59 |
| `add_assign::<i8>` | 1024 | 54.7 / 56.2 | 228 / 365 | 4.18x / 6.50x | 18.7 / 18.2 |
| `add_assign::<i8>` | 4096 | 227 / 219 | 918 / 1470 | 4.04x / 6.70x | 18.0 / 18.7 |
| `sub_assign::<i8>` | 64 | 6.28 / 13.8 | 19.7 / 33.9 | 3.13x / 2.45x | 10.2 / 4.63 |
| `sub_assign::<i8>` | 1024 | 54.7 / 55.9 | 307 / 515 | 5.61x / 9.20x | 18.7 / 18.3 |
| `sub_assign::<i8>` | 4096 | 222 / 219 | 1290 / 2180 | 5.80x / 9.95x | 18.4 / 18.7 |
| `hard_into::<i8>` | 64 | 3.42 / 6.35 | 3.31 / 6.35 | 0.968x / 1.00x | 18.7 / 10.1 |
| `hard_into::<i8>` | 1024 | 9.60 / 14.1 | 15.4 / 34.1 | 1.60x / 2.42x | 107 / 72.7 |
| `hard_into::<i8>` | 4096 | 32.1 / 66.2 | 56.1 / 102 | 1.74x / 1.55x | 127 / 61.9 |
| `magnitudes_into::<i8>` | 64 | 3.84 / 5.01 | 5.33 / 10.6 | 1.39x / 2.11x | 16.7 / 12.8 |
| `magnitudes_into::<i8>` | 1024 | 20.6 / 22.7 | 75.8 / 127 | 3.67x / 5.61x | 49.6 / 45.1 |
| `magnitudes_into::<i8>` | 4096 | 82.4 / 87.5 | 302 / 484 | 3.66x / 5.53x | 49.7 / 46.8 |
| `add_assign::<i16>` | 64 | 9.82 / 16.3 | 17.3 / 31.4 | 1.77x / 1.93x | 6.51 / 3.93 |
| `add_assign::<i16>` | 1024 | 129 / 108 | 278 / 447 | 2.15x / 4.15x | 7.94 / 9.50 |
| `add_assign::<i16>` | 4096 | 515 / 451 | 1140 / 1870 | 2.21x / 4.15x | 7.96 / 9.08 |

For `hard_into::<i8>` at 64 bytes, the compiler auto-vectorizes the tiny scalar loop cleanly, matching or slightly edging explicit dispatch before SIMD kernels pull far ahead at `1024–4096` elements.

### Fixed-Point Normalized Min-Sum (`i8` & `i16`)

| Operation | Degree | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 6 | 17.2 / 36.1 | 17.2 / 36.3 | 1.00x / 1.01x |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 24 | 37.7 / 79.0 | 37.5 / 69.8 | 0.996x / 0.883x |
| `min_sum_extrinsic::<i8>` (`alpha=0.75`) | 64 | 27.8 / 53.1 | 76.3 / 149 | 2.74x / 2.80x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 6 | 15.4 / 30.3 | 15.4 / 30.1 | 1.00x / 0.996x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 24 | 31.8 / 65.5 | 50.8 / 73.6 | 1.60x / 1.12x |
| `min_sum_extrinsic::<i16>` (`alpha=0.75`) | 64 | 33.7 / 69.9 | 81.5 / 147 | 2.42x / 2.10x |

### Channel & Quasi-Uniform Quantization

| Operation | Elements | Latency (`ns/op`) | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: |
| `awgn_llr_into` (`f32`) | 64 | 3.20 / 7.02 | 20000 / 9120 |
| `awgn_llr_into` (`f32`) | 1024 | 38.3 / 107 | 26700 / 9530 |
| `awgn_llr_into` (`f32`) | 4096 | 158 / 423 | 25900 / 9690 |
| `QuasiUniformQuantizer::<i8>` | 64 | 64.9 / 64.8 | 986 / 987 |
| `QuasiUniformQuantizer::<i8>` | 1024 | 988 / 905 | 1040 / 1130 |
| `QuasiUniformQuantizer::<i8>` | 4096 | 3950 / 3600 | 1040 / 1140 |

### Q-ary Log-Likelihood & Walsh–Hadamard Transforms

| Operation | Order (`q`) | Native SIMD (`ns/op`) | `SIMD_BACKEND=scalar` (`ns/op`) | Speedup | Native Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hadamard_in_place` (`f32`) | 16 | 4.05 / 22.1 | 21.7 / 36.5 | 5.37x / 1.66x | 3950 / 726 |
| `hadamard_in_place` (`f32`) | 64 | 13.3 / 41.5 | 71.9 / 127 | 5.39x / 3.05x | 4800 / 1540 |
| `hadamard_in_place` (`f32`) | 256 | 62.8 / 108 | 284 / 554 | 4.52x / 5.11x | 4070 / 2360 |
| `log_to_probabilities` (`f32`) | 16 | 38.8 / 85.3 | 105 / 228 | 2.70x / 2.67x | 412 / 187 |
| `log_to_probabilities` (`f32`) | 64 | 131 / 210 | 419 / 846 | 3.20x / 4.03x | 489 / 305 |
| `log_to_probabilities` (`f32`) | 256 | 483 / 682 | 1650 / 3280 | 3.41x / 4.81x | 530 / 375 |
| `normalize_log` (`f32`) | 16 | 8.62 / 16.9 | 11.8 / 23.2 | 1.36x / 1.38x | 1860 / 947 |
| `normalize_log` (`f32`) | 64 | 28.4 / 43.4 | 67.8 / 110 | 2.39x / 2.54x | 2250 / 1480 |
| `normalize_log` (`f32`) | 256 | 112 / 125 | 278 / 451 | 2.49x / 3.61x | 2290 / 2050 |
