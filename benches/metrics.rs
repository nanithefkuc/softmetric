//! Public-API native throughput benchmarks across realistic decoder payload
//! sizes. Compare native dispatch against downgraded tiers with
//! `SIMD_BACKEND=scalar` or `SIMD_BACKEND=v3`.

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial};
use fgf::{Elem, Field, FiniteField};
use softmetric::channel;
use softmetric::ops;
use softmetric::qary::QaryView;
use softmetric::quantize::{QuasiUniformQuantizer, UniformQuantizer};
use std::hint::black_box;

type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf64 = FiniteField<2, 6, Polynomial<0x43>>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

fn make_i8(len: usize, seed: u64) -> Vec<i8> {
    (0..len)
        .map(|i| (((i as u64 * 17 + seed) % 121) as i8) - 60)
        .collect()
}

fn make_i16(len: usize, seed: u64) -> Vec<i16> {
    (0..len)
        .map(|i| (((i as u64 * 257 + seed) % 30_001) as i16) - 15_000)
        .collect()
}

fn make_f32_rx(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let sign = if (i as u64 + seed).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let mag = 0.65 + (((i as u64 * 13 + seed) % 37) as f32) * 0.025;
            sign * mag
        })
        .collect()
}

fn make_f32_llr(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as u64 * 29 + seed) % 241) as f32 - 120.0) * 0.125)
        .collect()
}

fn make_f32_log(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| -(((i as u64 * 19 + seed) % 101) as f32) * 0.1)
        .collect()
}

fn bench_binary_bulk(c: &mut Criterion) {
    let mut group = c.benchmark_group("binary_bulk");
    for &len in &[64usize, 1024, 4096] {
        group.throughput(Throughput::Elements(len as u64));

        let init8 = make_i8(len, 1);
        let src8 = make_i8(len, 5);
        let mut dst8 = init8.clone();

        group.bench_function(format!("canonicalize_i8/{len}"), |b| {
            b.iter(|| ops::canonicalize_in_place(black_box(&mut dst8)));
        });

        group.bench_function(format!("add_assign_i8/{len}"), |b| {
            b.iter(|| {
                dst8.copy_from_slice(&init8);
                ops::add_assign(black_box(&mut dst8), black_box(&src8));
            });
        });

        group.bench_function(format!("sub_assign_i8/{len}"), |b| {
            b.iter(|| {
                dst8.copy_from_slice(&init8);
                ops::sub_assign(black_box(&mut dst8), black_box(&src8));
            });
        });

        let mut bits = vec![0u8; len];
        group.bench_function(format!("hard_into_i8/{len}"), |b| {
            b.iter(|| ops::hard_into(black_box(&init8), black_box(&mut bits)));
        });

        let mut mags8 = vec![0i8; len];
        group.bench_function(format!("magnitudes_into_i8/{len}"), |b| {
            b.iter(|| ops::magnitudes_into(black_box(&init8), black_box(&mut mags8)));
        });

        let init16 = make_i16(len, 3);
        let src16 = make_i16(len, 9);
        let mut dst16 = init16.clone();
        group.bench_function(format!("add_assign_i16/{len}"), |b| {
            b.iter(|| {
                dst16.copy_from_slice(&init16);
                ops::add_assign(black_box(&mut dst16), black_box(&src16));
            });
        });
    }
    group.finish();
}

fn bench_check_nodes(c: &mut Criterion) {
    let mut group = c.benchmark_group("check_extrinsic");
    for &deg in &[6usize, 24, 64] {
        group.throughput(Throughput::Elements(deg as u64));

        let init8 = make_i8(deg, 11);
        let mut msg8 = init8.clone();
        group.bench_function(format!("min_sum_i8/{deg}"), |b| {
            b.iter(|| {
                msg8.copy_from_slice(&init8);
                ops::min_sum_extrinsic(black_box(&mut msg8), 0.75, 0.0);
            });
        });

        let init16 = make_i16(deg, 13);
        let mut msg16 = init16.clone();
        group.bench_function(format!("min_sum_i16/{deg}"), |b| {
            b.iter(|| {
                msg16.copy_from_slice(&init16);
                ops::min_sum_extrinsic(black_box(&mut msg16), 0.75, 0.0);
            });
        });

        let init_f32 = make_f32_log(deg, 7);
        let mut msg_f32 = init_f32.clone();
        let mut scratch = vec![0.0f64; deg];
        group.bench_function(format!("sum_product_f32/{deg}"), |b| {
            b.iter(|| {
                msg_f32.copy_from_slice(&init_f32);
                ops::sum_product_extrinsic_with_scratch(black_box(&mut msg_f32), &mut scratch);
            });
        });
    }
    group.finish();
}

fn bench_quantize_channel(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantize_channel");
    let uniform = UniformQuantizer::<i8>::default();
    let quasi = QuasiUniformQuantizer::<i8>::default();

    for &len in &[64usize, 1024, 4096] {
        group.throughput(Throughput::Elements(len as u64));

        let rx = make_f32_rx(len, 21);
        let mut llrs_out = vec![0.0f32; len];
        group.bench_function(format!("awgn_llr_into/{len}"), |b| {
            b.iter(|| {
                channel::awgn_llr_into(black_box(&rx), 0.5, black_box(&mut llrs_out));
            });
        });

        let llrs = make_f32_llr(len, 23);
        let mut q_out = vec![0i8; len];
        group.bench_function(format!("uniform_quantize_i8/{len}"), |b| {
            b.iter(|| {
                uniform.quantize_into(black_box(&llrs), black_box(&mut q_out));
            });
        });

        group.bench_function(format!("quasi_uniform_quantize_i8/{len}"), |b| {
            b.iter(|| {
                quasi.quantize_into(black_box(&llrs), black_box(&mut q_out));
            });
        });
    }
    group.finish();
}

fn make_normalized_qary_rows(rows: usize, q: usize, winner_kind: &str) -> Vec<f32> {
    let mut data = vec![0.0f32; rows * q];
    for r in 0..rows {
        let winner = match winner_kind {
            "first" => 0,
            "mid" => q / 2,
            "last" => q - 1,
            "random" => (r.wrapping_mul(73).wrapping_add(19).wrapping_mul(31)) % q,
            _ => unreachable!("unknown winner position"),
        };
        let row = &mut data[r * q..(r + 1) * q];
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = if j == winner {
                0.0
            } else {
                -0.5 - (((r * 17 + j * 13) % 97) as f32) * 0.1
            };
        }
    }
    data
}

fn bench_qary_hard<F: Field>(group: &mut BenchmarkGroup<'_, WallTime>, rows: usize) {
    let q = usize::try_from(F::ORDER).expect("benchmark field order fits usize");
    group.throughput(Throughput::Elements((rows * q) as u64));
    for &pos in &["first", "mid", "last", "random"] {
        let data = make_normalized_qary_rows(rows, q, pos);
        let view = QaryView::<F>::from_normalized(&data).expect("valid normalized q-ary rows");
        let mut out = vec![Elem::<F>::ZERO; rows];
        group.bench_function(format!("hard_into/{q}/{pos}"), |b| {
            b.iter(|| view.hard_into(black_box(&mut out)));
        });

        let msgs: Vec<_> = (0..rows)
            .map(|r| view.row(r).expect("row in bounds"))
            .collect();
        group.bench_function(format!("hard_decision/{q}/{pos}"), |b| {
            b.iter(|| {
                for &msg in &msgs {
                    black_box(msg.hard_decision());
                }
            });
        });
    }
}

fn bench_qary(c: &mut Criterion) {
    let mut group = c.benchmark_group("qary");
    for &q in &[16usize, 64, 256] {
        group.throughput(Throughput::Elements(q as u64));

        let init_wht: Vec<f32> = (0..q).map(|i| ((i % 7) as f32) * 0.1 + 0.05).collect();
        let mut wht = init_wht.clone();
        group.bench_function(format!("hadamard/{q}"), |b| {
            b.iter(|| {
                wht.copy_from_slice(&init_wht);
                ops::hadamard_in_place(black_box(&mut wht));
            });
        });

        let mut probs = vec![0.0f32; q];
        let mut logs = make_f32_log(q, 3);
        logs[0] = 0.0;
        group.bench_function(format!("log_to_probs/{q}"), |b| {
            b.iter(|| ops::log_to_probabilities(black_box(&logs), black_box(&mut probs)).unwrap());
        });

        let init_norm = make_f32_log(q, 17);
        let mut norm = init_norm.clone();
        group.bench_function(format!("normalize_log/{q}"), |b| {
            b.iter(|| {
                norm.copy_from_slice(&init_norm);
                ops::normalize_log(black_box(&mut norm)).unwrap();
            });
        });
    }

    const HARD_ROWS: usize = 128;
    bench_qary_hard::<Gf16>(&mut group, HARD_ROWS);
    bench_qary_hard::<Gf64>(&mut group, HARD_ROWS);
    bench_qary_hard::<Gf256>(&mut group, HARD_ROWS);

    group.finish();
}

criterion_group!(
    benches,
    bench_binary_bulk,
    bench_check_nodes,
    bench_quantize_channel,
    bench_qary
);
criterion_main!(benches);
