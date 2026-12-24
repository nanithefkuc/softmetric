use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fgf::binary::Polynomial;
use fgf::{Elem, FiniteField};
use softmetric::channel::{
    DemapRule, awgn_llr_into, bec_llr_into, binary_llrs_to_qary_into, bsc_llr_into, demap_llr_into,
    demap_qary_into, faded_awgn_llr_into, orthogonal_awgn_qary_into, qec_qary_into, qsc_qary_into,
};
use softmetric::llr::{Evidence, Llr};
use softmetric::ops;
use softmetric::qary::{QarySlab, QaryViewMut};
use softmetric::quantize::{QuasiUniformQuantizer, UniformQuantizer};

struct CountingAlloc;

thread_local! {
    static COUNT_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

//Wait: tests/ is not inside src/ lib crate so global_allocator is standard for zero_alloc integration tests.
// Let's verify softmetric library crate still has #![forbid(unsafe_code)].
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn assert_zero_allocs(name: &str, f: impl FnOnce()) {
    COUNT_ALLOCS.with(|c| c.set(0));
    f();
    let allocs = COUNT_ALLOCS.with(Cell::get);
    assert_eq!(allocs, 0, "{name} performed {allocs} heap allocations");
}

type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;

#[test]
fn hot_paths_perform_zero_heap_allocations() {
    // Warm up runtime SIMD dispatch LazyLock and test vectors before counting.
    let rx = [1.0f32, -0.5, 2.0, -3.0, 0.1, -0.1, 4.0, -2.5];
    let bits_in = [0u8, 1, 0, 1, 0, 1, 1, 0];
    let erasures = [
        Some(false),
        None,
        Some(true),
        None,
        Some(false),
        Some(true),
        None,
        None,
    ];
    let mut llr_f32 = [0.0f32; 8];
    let mut llr_f32_src = [1.5f32; 8];
    let mut llr_f32_mag = [0.0f32; 8];
    let mut llr_i8 = [0i8; 64];
    let mut llr_i8_src = [5i8; 64];
    let mut llr_i16 = [120i16; 32];
    let mut llr_i16_src = [-45i16; 32];
    let mut hard_out = [0u8; 64];
    let mut mag_i8 = [0i8; 64];
    let mut spa_i8 = [10i8, -8, 12, -15, 4, 9, -7, 11];
    let mut spa_scratch = [0.0f64; 8];
    let mut spa_64 = [2i8; 64];
    let mut ext_out = [0i8; 8];
    let mut striped_i8 = [5i8; 6 * 32];
    let mut striped_i16 = [50i16; 6 * 16];
    let mut striped_f32 = [2.5f32; 6 * 8];
    let q256_logs = [-1.0f32; 256];
    let mut q256_probs = [0.0f32; 256];

    let mut q_slab = QarySlab::<Gf8>::uniform(2).unwrap();
    let q_copy = QarySlab::<Gf8>::certain(&[Elem::<Gf8>::ZERO, Elem::<Gf8>::ONE]).unwrap();
    let mut q_probs = [0.0f32; 16];
    let mut q_hard = [Elem::<Gf8>::ZERO; 2];
    let mut q_backing = [0.0f32; 16];
    let mut q_view_mut = QaryViewMut::<Gf8>::init_uniform(&mut q_backing).unwrap();
    let gains_1d = [0.8f32, 1.2, 0.5, 1.1, 0.9, 1.4, 0.0, 1.0];
    let rx_iq = [[0.7f32, -0.3], [-0.4, 0.9]];
    let gains_iq = [[0.9f32, 0.2], [0.0, 0.0]];
    const S: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let psk8_pts: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [S, S],
        [0.0, 1.0],
        [-S, S],
        [-1.0, 0.0],
        [-S, -S],
        [0.0, -1.0],
        [S, -S],
    ];
    let mut demap_bits_out = [0.0f32; 6];
    let ortho_in = [0.1f32; 16];
    let bit_llrs_gf8 = [1.5f32, -2.0, 0.5, -0.25, 3.0, -1.0];
    let q_syms = [Elem::<Gf8>::ZERO, Elem::<Gf8>::ONE];
    let q_erased = [false, true];

    let raw_row = [0.0f32, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0];
    let prob_row = [0.5f32, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0];
    let mut norm_buf = raw_row;
    let mut probs_buf = [0.0f32; 8];
    let mut log_buf = [0.0f32; 8];
    let mut wht_buf = [1.0f32, 0.5, -0.25, 0.75, -1.0, 2.0, 0.0, -0.5];
    let mut top_out = [0usize; 4];
    let mut top_scratch = [0usize; 8];

    // Warm up dispatch.
    ops::canonicalize_in_place(&mut llr_i8);

    assert_zero_allocs("Evidence<i8/i16/f32>", || {
        let mut e8 = Evidence::new(60i8);
        e8.add(10);
        e8.replace(10, -5);
        let _ = (e8.posterior(), e8.excluding(-5));

        let mut e16 = Evidence::new(16_000i16);
        e16.add(500);
        e16.replace(500, i16::INFINITY);
        let _ = (e16.posterior(), e16.excluding(i16::INFINITY));

        let mut ef = Evidence::new(12.5f32);
        ef.add(f32::NEG_INFINITY);
        let _ = (ef.posterior(), ef.excluding(12.5));
    });

    assert_zero_allocs("quantize & channel", || {
        UniformQuantizer::<i8>::default().quantize_into(&rx, &mut llr_i8[..8]);
        QuasiUniformQuantizer::<i8>::default().quantize_into(&rx, &mut llr_i8[8..16]);
        UniformQuantizer::<i16>::default().quantize_into(&rx, &mut llr_i16[..8]);
        QuasiUniformQuantizer::<i16>::default().quantize_into(&rx, &mut llr_i16[8..16]);
        awgn_llr_into(&rx, 0.5, &mut llr_f32);
        faded_awgn_llr_into(&rx, &gains_1d, 0.5, &mut llr_f32);
        bsc_llr_into(&bits_in, 0.1, &mut llr_f32);
        bec_llr_into(&erasures, &mut llr_i8[..8]);
        demap_llr_into(
            &rx_iq,
            Some(&gains_iq),
            &psk8_pts,
            0.25,
            DemapRule::Exact,
            &mut demap_bits_out,
        )
        .unwrap();
        demap_llr_into(
            &rx_iq,
            None,
            &psk8_pts,
            0.25,
            DemapRule::MaxLog,
            &mut demap_bits_out,
        )
        .unwrap();
        demap_qary_into(
            &rx_iq,
            Some(&gains_iq),
            &psk8_pts,
            0.25,
            q_view_mut.reborrow(),
        )
        .unwrap();
        orthogonal_awgn_qary_into(&ortho_in, 0.25, q_view_mut.reborrow()).unwrap();
        binary_llrs_to_qary_into(&bit_llrs_gf8, q_view_mut.reborrow()).unwrap();
        qec_qary_into(&q_syms, &q_erased, q_view_mut.reborrow());
        qsc_qary_into(&q_syms, Some(&q_erased), 0.1, q_view_mut.reborrow());
    });

    assert_zero_allocs("binary SIMD & SPA/variable ops", || {
        ops::canonicalize_in_place(&mut llr_i8);
        ops::add_assign(&mut llr_i8, &llr_i8_src);
        ops::sub_assign(&mut llr_i8, &llr_i8_src);
        let _ = ops::all_finite(&llr_i8);
        ops::hard_into(&llr_i8, &mut hard_out);
        ops::magnitudes_into(&llr_i8, &mut mag_i8);
        ops::min_sum_extrinsic(&mut llr_i8, 0.75, 0.0);

        ops::add_assign(&mut llr_i16, &llr_i16_src);
        ops::sub_assign(&mut llr_i16, &llr_i16_src);
        ops::min_sum_extrinsic(&mut llr_i16, 0.75, 1.0);

        ops::canonicalize_in_place(&mut llr_f32);
        ops::add_assign(&mut llr_f32, &llr_f32_src);
        ops::sub_assign(&mut llr_f32, &llr_f32_src);
        let _ = ops::all_finite(&llr_f32);
        ops::magnitudes_into(&llr_f32, &mut llr_f32_mag);
        ops::min_sum_extrinsic(&mut llr_f32, 0.75, 0.5);

        ops::min_sum_extrinsic_striped(&mut striped_i8, 6, 32, 1.0, 1.0);
        ops::min_sum_extrinsic_striped(&mut striped_i16, 6, 16, 0.75, 1.0);
        ops::min_sum_extrinsic_striped(&mut striped_f32, 6, 8, 0.75, 0.5);

        ops::sum_product_extrinsic(&mut spa_64);
        ops::sum_product_extrinsic_scaled(&mut spa_64, 4.0);
        ops::sum_product_extrinsic_scaled_with_scratch(&mut spa_i8, 4.0, &mut spa_scratch);
        ops::variable_extrinsic_into(20i8, &spa_i8, &mut ext_out);
        llr_i8_src[0] = ext_out[0];
        llr_i16_src[0] = 1;
        llr_f32_src[0] = llr_f32_mag[0];
    });

    assert_zero_allocs("qary views, slab & WHT/top-k ops", || {
        q_view_mut.set_row_log_likelihoods(0, &raw_row).unwrap();
        q_view_mut.set_row_probabilities(1, &prob_row).unwrap();
        q_view_mut.set_row_uniform(0);
        q_view_mut.set_row_certain(0, Elem::<Gf8>::ONE);
        q_view_mut.copy_from_view(q_copy.as_view());
        q_view_mut.fill_uniform();
        let imm = q_view_mut.as_view();
        imm.hard_into(&mut q_hard);
        imm.probabilities_into(&mut q_probs);
        imm.row(0).unwrap().probabilities_into(&mut probs_buf);

        q_slab.as_view_mut().copy_from_view(q_copy.as_view());
        q_slab.hard_into(&mut q_hard);
        q_slab.probabilities_into(&mut q_probs);

        ops::normalize_log(&mut norm_buf).unwrap();
        ops::log_to_probabilities(&norm_buf, &mut probs_buf).unwrap();
        ops::log_to_probabilities(&q256_logs, &mut q256_probs).unwrap();
        ops::probabilities_to_log(&probs_buf, &mut log_buf).unwrap();
        ops::hadamard_in_place(&mut wht_buf);
        ops::inverse_hadamard_in_place(&mut wht_buf);
        let _ = ops::select_top_indices(&raw_row, 4, &mut top_out, &mut top_scratch);
    });
}
