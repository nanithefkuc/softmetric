//! Consumer-fit check exercising `bp-engine`-style binary/q-ary workflows and
//! `gs-engine` / Koetter–Vardy reliability ingestion without extra conversions.

use fgf::binary::Polynomial;
use fgf::{Elem, Field, FieldElem, FiniteField};
use softmetric::channel::{awgn_llr_into, bec_llr};
use softmetric::llr::Evidence;
use softmetric::ops::{
    add_assign, hadamard_in_place, inverse_hadamard_in_place, min_sum_extrinsic,
    select_top_indices, sum_product_extrinsic_scaled_with_scratch, variable_extrinsic_into,
};
use softmetric::qary::{QarySlab, QaryView};
use softmetric::quantize::{I8_SCALE, UniformQuantizer};

type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type F5 = FiniteField<5, 1>;

fn run_binary_workflow() {
    let rx = [0.75f32, -0.40, 1.10, -0.15];
    let mut channel_f32 = [0.0f32; 4];
    awgn_llr_into(&rx, 0.5, &mut channel_f32);

    let quantizer = UniformQuantizer::<i8>::new(I8_SCALE);
    let mut channel_i8 = [0i8; 4];
    quantizer.quantize_into(&channel_f32, &mut channel_i8);

    // Widened variable-node accumulation matches direct omission even under saturation.
    let mut ev = Evidence::new(60i8);
    ev.add(10);
    assert_eq!(ev.posterior(), 63);
    assert_eq!(ev.excluding(10), 60);

    let mut check_msgs = channel_i8;
    min_sum_extrinsic(&mut check_msgs, 0.75, 0.0);

    let mut spa_msgs = [100.0f32, 2.0, -5.0, 8.0];
    let mut spa_scratch = [0.0f64; 4];
    sum_product_extrinsic_scaled_with_scratch(&mut spa_msgs, 1.0, &mut spa_scratch);
    assert!(spa_msgs.iter().all(|v| v.is_finite()));

    let mut ext_out = [0i8; 4];
    variable_extrinsic_into(bec_llr(None), &check_msgs, &mut ext_out);
    add_assign(&mut ext_out, &channel_i8);
    assert!(ext_out.iter().all(|v| *v != i8::MIN));
}

fn run_qary_and_kv_workflow() {
    // Non-binary BP check workflow (GF(8), WHT + EMS index selection).
    let mut slab = QarySlab::<Gf8>::uniform(2).expect("slab allocation succeeds");
    {
        let mut view_mut = slab.as_view_mut();
        view_mut
            .set_row_log_likelihoods(0, &[0.0, -0.5, -1.2, -2.5, -3.0, -4.0, -5.0, -6.0])
            .expect("valid log row");
        view_mut
            .set_row_probabilities(1, &[0.1, 0.6, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0])
            .expect("valid probability row");
    }

    let mut probs = [0.0f32; 8];
    let row0 = slab.row(0).expect("row 0 exists");
    row0.probabilities_into(&mut probs);
    hadamard_in_place(&mut probs);
    inverse_hadamard_in_place(&mut probs);
    let mass: f32 = probs.iter().sum();
    assert!((mass - 1.0).abs() < 1.0e-5);

    let mut top = [0usize; 3];
    let mut scratch = [0usize; 8];
    let retained = select_top_indices(row0.as_slice(), 3, &mut top, &mut scratch);
    assert_eq!(retained, 3);
    assert_eq!(top, [0, 1, 2]);

    // Prime-field Koetter–Vardy style consumption (F5, allocation-free probability export).
    let order = usize::try_from(F5::ORDER).expect("order fits usize");
    let raw_normalized = [
        -1.0f32,
        0.0,
        -2.0,
        -3.0,
        f32::NEG_INFINITY, // coord 0: max == 0.0 at index 1
        0.0,
        -0.5,
        -1.5,
        -2.5,
        -3.5, // coord 1: max == 0.0 at index 0
    ];
    let kv_view = QaryView::<F5>::from_normalized(&raw_normalized).expect("exact normalized view");
    let mut kv_probs = [0.0f32; 10];
    kv_view.probabilities_into(&mut kv_probs);
    assert_eq!(kv_probs[4], 0.0);

    let mut hard = [Elem::<F5>::ZERO; 2];
    kv_view.hard_into(&mut hard);
    assert_eq!(hard[0].to_index(), 1);
    assert_eq!(hard[1].to_index(), 0);
    assert_eq!(order, 5);
}

fn main() {
    run_binary_workflow();
    run_qary_and_kv_workflow();
}
