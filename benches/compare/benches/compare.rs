//! Criterion benchmark suite comparing `softmetric` against permissive
//! competitors (`syndrome`, `aff3ct`) plus public-API SIMD self-baselines.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use softmetric::channel;
use softmetric::ops;
use softmetric::quantize::{QuasiUniformQuantizer, UniformQuantizer};
use softmetric_compare::{
    Aff3ctSpa, aff3ct_nms_f32, aff3ct_oms_i8, make_f32_check_llrs, make_f32_logs, make_f32_rx,
    make_i8_messages, make_i16_messages, make_quant_llrs, verify_all,
};

fn panel1_quantize(c: &mut Criterion) {
    let q8 = UniformQuantizer::<i8>::default();
    let q16 = UniformQuantizer::<i16>::new(8.0);

    let mut group = c.benchmark_group("quantize");
    for &len in &[64usize, 1024, 4096] {
        group.throughput(Throughput::Elements(len as u64));
        let llrs = make_quant_llrs(len, 17);

        let mut out8 = vec![0i8; len];
        group.bench_function(format!("uniform_i8/{len}/softmetric"), |b| {
            b.iter(|| q8.quantize_into(black_box(&llrs), black_box(&mut out8)));
        });
        group.bench_function(format!("uniform_i8/{len}/syndrome"), |b| {
            b.iter(|| syndrome::quantize::quantize_llr(black_box(&llrs), black_box(&mut out8), 4.0));
        });

        let mut out16 = vec![0i16; len];
        group.bench_function(format!("uniform_i16/{len}/softmetric"), |b| {
            b.iter(|| q16.quantize_into(black_box(&llrs), black_box(&mut out16)));
        });
        group.bench_function(format!("uniform_i16/{len}/syndrome"), |b| {
            b.iter(|| {
                syndrome::quantize::quantize_llr_i16(black_box(&llrs), black_box(&mut out16), 8.0)
            });
        });
    }
    group.finish();
}

fn panel2_check_update(c: &mut Criterion) {
    let mut group = c.benchmark_group("check_update");
    for &deg in &[6usize, 24, 64] {
        group.throughput(Throughput::Elements(deg as u64));

        let init_i8 = make_i8_messages(deg, 11);
        let mut msg_i8 = init_i8.clone();
        group.bench_function(format!("oms_i8/{deg}/softmetric"), |b| {
            b.iter(|| {
                msg_i8.copy_from_slice(&init_i8);
                ops::min_sum_extrinsic(black_box(&mut msg_i8), 1.0, 1.0);
            });
        });
        group.bench_function(format!("oms_i8/{deg}/aff3ct"), |b| {
            b.iter(|| {
                msg_i8.copy_from_slice(&init_i8);
                aff3ct_oms_i8(black_box(&mut msg_i8), 1);
            });
        });

        let init_f32 = make_f32_check_llrs(deg, 7);
        let mut msg_f32 = init_f32.clone();
        group.bench_function(format!("nms_f32/{deg}/softmetric"), |b| {
            b.iter(|| {
                msg_f32.copy_from_slice(&init_f32);
                ops::min_sum_extrinsic(black_box(&mut msg_f32), 0.75, 0.0);
            });
        });
        group.bench_function(format!("nms_f32/{deg}/aff3ct"), |b| {
            b.iter(|| {
                msg_f32.copy_from_slice(&init_f32);
                aff3ct_nms_f32(black_box(&mut msg_f32), 0.75);
            });
        });

        let mut scratch = vec![0.0f64; deg];
        group.bench_function(format!("spa_f32/{deg}/softmetric"), |b| {
            b.iter(|| {
                msg_f32.copy_from_slice(&init_f32);
                ops::sum_product_extrinsic_with_scratch(black_box(&mut msg_f32), &mut scratch);
            });
        });
        let mut spa_state = Aff3ctSpa::new(deg);
        group.bench_function(format!("spa_f32/{deg}/aff3ct"), |b| {
            b.iter(|| {
                msg_f32.copy_from_slice(&init_f32);
                spa_state.update_in_place(black_box(&mut msg_f32));
            });
        });
    }
    group.finish();
}

fn panel3_self_baselines(c: &mut Criterion) {
    let quasi = QuasiUniformQuantizer::<i8>::default();

    {
        let mut group = c.benchmark_group("native_binary_bulk");
        for &len in &[64usize, 1024, 4096] {
            group.throughput(Throughput::Elements(len as u64));

            let init8 = make_i8_messages(len, 1);
            let src8 = make_i8_messages(len, 5);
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

            let init16 = make_i16_messages(len, 3);
            let src16 = make_i16_messages(len, 9);
            let mut dst16 = init16.clone();
            group.bench_function(format!("add_assign_i16/{len}"), |b| {
                b.iter(|| {
                    dst16.copy_from_slice(&init16);
                    ops::add_assign(black_box(&mut dst16), black_box(&src16));
                });
            });

            let rx = make_f32_rx(len, 21);
            let mut llrs_out = vec![0.0f32; len];
            group.bench_function(format!("awgn_llr_into/{len}"), |b| {
                b.iter(|| channel::awgn_llr_into(black_box(&rx), 0.5, black_box(&mut llrs_out)));
            });

            let q_in = make_quant_llrs(len, 23);
            let mut q_out = vec![0i8; len];
            group.bench_function(format!("quasi_uniform_i8/{len}"), |b| {
                b.iter(|| quasi.quantize_into(black_box(&q_in), black_box(&mut q_out)));
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("native_check_nms");
        for &deg in &[6usize, 24, 64] {
            group.throughput(Throughput::Elements(deg as u64));

            let init8 = make_i8_messages(deg, 11);
            let mut msg8 = init8.clone();
            group.bench_function(format!("nms_i8/{deg}"), |b| {
                b.iter(|| {
                    msg8.copy_from_slice(&init8);
                    ops::min_sum_extrinsic(black_box(&mut msg8), 0.75, 0.0);
                });
            });

            let init16 = make_i16_messages(deg, 13);
            let mut msg16 = init16.clone();
            group.bench_function(format!("nms_i16/{deg}"), |b| {
                b.iter(|| {
                    msg16.copy_from_slice(&init16);
                    ops::min_sum_extrinsic(black_box(&mut msg16), 0.75, 0.0);
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("native_qary");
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

            let logs = make_f32_logs(q, 3);
            let mut probs = vec![0.0f32; q];
            group.bench_function(format!("log_to_probs/{q}"), |b| {
                b.iter(|| {
                    ops::log_to_probabilities(black_box(&logs), black_box(&mut probs)).unwrap()
                });
            });

            let init_norm = make_f32_logs(q, 17);
            let mut norm = init_norm.clone();
            group.bench_function(format!("normalize_log/{q}"), |b| {
                b.iter(|| {
                    norm.copy_from_slice(&init_norm);
                    ops::normalize_log(black_box(&mut norm)).unwrap();
                });
            });
        }
        group.finish();
    }
}

fn verified_criterion() -> Criterion {
    let _ = verify_all();
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
}

criterion_group! {
    name = benches;
    config = verified_criterion();
    targets = panel1_quantize, panel2_check_update, panel3_self_baselines
}
criterion_main!(benches);
