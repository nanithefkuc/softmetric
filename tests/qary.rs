use fgf::binary::{AES, Cantor, FanPaar4, Normal, Polynomial, RS};
use fgf::extension::Extension;
use fgf::{Elem, Field, FieldElem, FiniteField};
use softmetric::MetricError;
use softmetric::qary::{QarySlab, QaryView, QaryViewMut};

type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf16Tower = FiniteField<2, 4, Extension<FanPaar4, 2>>;
type Gf256Aes = FiniteField<2, 8, Polynomial<AES>>;
type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;
type Gf256Normal = FiniteField<2, 8, Normal<AES, 0x20>>;
type Gf256Cantor = FiniteField<2, 8, Cantor<AES, 0x20>>;
type Gf64Tower = FiniteField<2, 64, Extension<fgf::binary::Rijndael64, 2>>;
type F3 = FiniteField<3, 1>;
type F5 = FiniteField<5, 1>;
type F7 = FiniteField<7, 1>;
type Mersenne31 = fgf::prime::Mersenne31;

fn check_field_indexing_and_slab<F: Field>() {
    let order = usize::try_from(F::ORDER).expect("test field order fits usize");
    let mut slab = QarySlab::<F>::uniform(2).expect("uniform slab");
    assert_eq!(slab.rows(), 2);
    assert_eq!(slab.order(), order);

    // Certain symbol must respect Elem::to_index rather than raw 0/1 assumptions.
    let certain = QarySlab::<F>::certain(&[Elem::<F>::ZERO, Elem::<F>::ONE]).expect("certain");
    assert_eq!(
        certain.row(0).unwrap().hard_decision().to_index(),
        Elem::<F>::ZERO.to_index()
    );
    assert_eq!(
        certain.row(1).unwrap().hard_decision().to_index(),
        Elem::<F>::ONE.to_index()
    );
    assert_eq!(certain.row(1).unwrap().log_likelihood(Elem::<F>::ONE), 0.0);

    let mut probs = vec![0.0f32; 2 * order];
    certain.probabilities_into(&mut probs);
    for row in probs.chunks_exact(order) {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-6);
        assert!(row.iter().all(|&p| p.is_finite() && p >= 0.0));
    }

    slab.as_view_mut().copy_from_view(certain.as_view());
    let mut hard = vec![Elem::<F>::ZERO; 2];
    slab.hard_into(&mut hard);
    assert_eq!(hard, [Elem::<F>::ZERO, Elem::<F>::ONE]);
}

#[test]
fn binary_extension_tower_normal_cantor_and_prime_fields() {
    check_field_indexing_and_slab::<Gf4>();
    check_field_indexing_and_slab::<Gf4Normal>();
    check_field_indexing_and_slab::<Gf8>();
    check_field_indexing_and_slab::<Gf16Tower>();
    check_field_indexing_and_slab::<Gf256Aes>();
    check_field_indexing_and_slab::<Gf256Rs>();
    check_field_indexing_and_slab::<Gf256Normal>();
    check_field_indexing_and_slab::<Gf256Cantor>();
    check_field_indexing_and_slab::<F3>();
    check_field_indexing_and_slab::<F5>();
    check_field_indexing_and_slab::<F7>();
}

#[test]
fn normal_basis_one_uses_from_index_not_raw_one() {
    let row = [-2.0f32, -3.0, -4.0, 0.0];
    let slab = QarySlab::<Gf4Normal>::from_log_likelihoods(&row).unwrap();
    let msg = slab.row(0).unwrap();
    // Elem::<Gf4Normal>::ONE in normal basis over GF(4) has all bits set (raw/index == 3).
    assert_eq!(Elem::<Gf4Normal>::ONE.to_index(), 3);
    assert_eq!(msg.hard_decision(), Elem::<Gf4Normal>::ONE);
    assert_eq!(msg.log_likelihood(Elem::<Gf4Normal>::ONE), 0.0);
}

#[test]
fn slab_view_normalization_and_finite_underflow_saturation() {
    // Extreme finite spread (-3e38 vs +3e38): shifted difference overflows f32
    // negative range, so normalization saturates to -f32::MAX, NEVER -INFINITY!
    let raw = [3.0e38f32, -3.0e38, 0.0, f32::NEG_INFINITY, 1.0];
    let slab = QarySlab::<F5>::from_log_likelihoods(&raw).unwrap();
    let s = slab.row(0).unwrap().as_slice();
    assert_eq!(s[0], 0.0);
    assert_eq!(s[1], -f32::MAX);
    assert!(s[2].is_finite() && s[2] < 0.0);
    assert_eq!(s[3], f32::NEG_INFINITY);
    assert!(s[4].is_finite());

    let mut probs = [0.0f32; 5];
    slab.row(0).unwrap().probabilities_into(&mut probs);
    assert_eq!(probs[0], 1.0);
    assert_eq!(probs[3], 0.0);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);

    // Exact max == 0.0 required in QaryView::from_normalized.
    let err = QaryView::<F3>::from_normalized(&[-1.0e-7, -1.0, -2.0]).unwrap_err();
    assert_eq!(err, MetricError::UnnormalizedRow { row: 0 });
    // Exact mathematical zero (-0.0) satisfies max == 0.0.
    let ok = QaryView::<F3>::from_normalized(&[-0.0, -1.0, -2.0]).unwrap();
    assert_eq!(ok.row(0).unwrap().hard_decision().to_index(), 0);
}

#[test]
fn mutable_view_preserves_state_on_invalid_input() {
    let mut backing = vec![0.0f32; 10];
    let mut view = QaryViewMut::<F5>::init_uniform(&mut backing).unwrap();
    view.set_row_probabilities(0, &[0.0, 0.5, 0.25, 0.25, 0.0])
        .unwrap();
    view.set_row_certain(1, Elem::<F5>::ONE);

    let before_row0 = view.as_view().row(0).unwrap().as_slice().to_vec();

    // Every failing setter must return an error AND leave row 0 untouched.
    assert!(matches!(
        view.set_row_log_likelihoods(0, &[0.0, f32::NAN, -1.0, -1.0, -1.0]),
        Err(MetricError::InvalidReliability { row: 0, index: 1 })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    assert!(matches!(
        view.set_row_log_likelihoods(0, &[f32::INFINITY, 0.0, -1.0, -1.0, -1.0]),
        Err(MetricError::InvalidReliability { row: 0, index: 0 })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    assert!(matches!(
        view.set_row_log_likelihoods(0, &[f32::NEG_INFINITY; 5]),
        Err(MetricError::ImpossibleRow { row: 0 })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    assert!(matches!(
        view.set_row_log_likelihoods(0, &[0.0, -1.0]),
        Err(MetricError::LengthMismatch {
            got: 2,
            expected: 5
        })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    assert!(matches!(
        view.set_row_probabilities(0, &[0.5, -0.1, 0.5, 0.0, 0.0]),
        Err(MetricError::InvalidReliability { row: 0, index: 1 })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    assert!(matches!(
        view.set_row_probabilities(0, &[0.0; 5]),
        Err(MetricError::ImpossibleRow { row: 0 })
    ));
    assert_eq!(view.as_view().row(0).unwrap().as_slice(), before_row0);

    // Reborrow, fill_uniform, set_row_uniform, and into_view.
    {
        let mut sub = view.reborrow();
        sub.set_row_uniform(1);
    }
    assert_eq!(view.as_view().row(1).unwrap().as_slice(), &[0.0; 5]);
    view.fill_uniform();
    let imm = view.into_view();
    assert_eq!(imm.row(2), None);
    assert_eq!(imm.as_slice(), &[0.0; 10]);
}

#[test]
fn geometry_overflow_order_too_large_and_reserve_failed_errors() {
    assert_eq!(
        QarySlab::<Gf64Tower>::uniform(1).unwrap_err(),
        MetricError::OrderTooLarge {
            order: Gf64Tower::ORDER
        }
    );
    assert!(matches!(
        QarySlab::<F5>::uniform(usize::MAX),
        Err(MetricError::GeometryOverflow { .. })
    ));
    // Mersenne31 order (2_147_483_647) * 4 rows -> 8_589_934_588 elements ->
    // 34 GB or triggers ReserveFailed without committing memory. For instant
    // zero-allocation failure across all hosts, pick rows so bytes > isize::MAX:
    let order = usize::try_from(Mersenne31::ORDER).unwrap();
    let elems_past_isize = (isize::MAX as usize / size_of::<f32>()) + 1;
    let rows = elems_past_isize.div_ceil(order);
    let err = QarySlab::<Mersenne31>::uniform(rows).unwrap_err();
    assert!(matches!(
        err,
        MetricError::ReserveFailed { .. } | MetricError::GeometryOverflow { .. }
    ));

    // Also test from_probabilities length mismatch, from_normalized mut/imm errors & trait impls.
    assert!(matches!(
        QarySlab::<F3>::from_probabilities(&[1.0, 2.0]),
        Err(MetricError::LengthMismatch {
            got: 2,
            expected: 3
        })
    ));
    let mut bad_buf = [0.0f32; 4];
    assert!(matches!(
        QaryViewMut::<F3>::init_uniform(&mut bad_buf),
        Err(MetricError::LengthMismatch {
            got: 4,
            expected: 6
        })
    ));
    let raw = [0.0f32; 4];
    assert!(QaryView::<F3>::from_normalized(&raw).is_err());
    assert!(matches!(
        QarySlab::<F3>::from_log_likelihoods(&raw),
        Err(MetricError::LengthMismatch { .. })
    ));

    let mut mut_bad = [-1.0f32; 3];
    assert_eq!(
        QaryViewMut::<F3>::from_normalized(&mut mut_bad).unwrap_err(),
        MetricError::UnnormalizedRow { row: 0 }
    );
    let mut mut_good = [0.0f32, -1.0, -2.0];
    let mut vm = QaryViewMut::<F3>::from_normalized(&mut mut_good).unwrap();
    assert_eq!(vm.rows(), 1);
    assert_eq!(vm.order(), 3);
    assert!(!format!("{vm:?}").is_empty());
    assert!(matches!(
        vm.set_row_probabilities(0, &[0.5, 0.5]),
        Err(MetricError::LengthMismatch {
            got: 2,
            expected: 3
        })
    ));
    let cloned_slab = QarySlab::<F3>::from_probabilities(&[0.5, 0.25, 0.25]).unwrap();
    assert_eq!(cloned_slab, cloned_slab.clone());
    assert_eq!(cloned_slab.as_slice().len(), 3);
    assert!(!format!("{cloned_slab:?}").is_empty());

    let view = cloned_slab.as_view();
    assert_eq!(view.order(), 3);
    assert_eq!(view, view.clone());
    assert!(!format!("{view:?}").is_empty());
    let msg = view.row(0).unwrap();
    assert_eq!(msg.order(), 3);
    assert_eq!(msg, msg.clone());
    assert!(!format!("{msg:?}").is_empty());

    assert_eq!(
        QaryView::<F3>::from_normalized(&[0.0, f32::NAN, -1.0]).unwrap_err(),
        MetricError::InvalidReliability { row: 0, index: 1 }
    );
    assert_eq!(
        QaryView::<F3>::from_normalized(&[f32::NEG_INFINITY; 3]).unwrap_err(),
        MetricError::ImpossibleRow { row: 0 }
    );

    // Display formatting for every MetricError variant.
    let displayed = [
        MetricError::OrderTooLarge { order: 1u128 << 64 }.to_string(),
        MetricError::GeometryOverflow { rows: 1, cols: 2 }.to_string(),
        MetricError::LengthMismatch {
            got: 2,
            expected: 3,
        }
        .to_string(),
        MetricError::InvalidReliability { row: 0, index: 1 }.to_string(),
        MetricError::ImpossibleRow { row: 0 }.to_string(),
        MetricError::UnnormalizedRow { row: 0 }.to_string(),
        MetricError::ReserveFailed { bytes: 999 }.to_string(),
    ];
    for text in displayed {
        assert!(!text.is_empty());
    }
}

#[test]
fn hard_decision_and_hard_into_handle_signed_zero_ties_and_boundaries() {
    // Signed-zero and tie-breaking cases (lowest index must win for both +0.0 and -0.0).
    let tie_cases: [([f32; 3], usize); 4] = [
        ([-0.0, 0.0, -1.0], 0),
        ([-1.0, -0.0, 0.0], 1),
        ([0.0, 0.0, -1.0], 0),
        ([-2.0, -0.0, -0.0], 1),
    ];
    for (row, expected) in tie_cases {
        let view = QaryView::<F3>::from_normalized(&row).unwrap();
        assert_eq!(
            view.row(0).unwrap().hard_decision().to_index(),
            expected as u128
        );
        let mut out = [Elem::<F3>::ZERO; 1];
        view.hard_into(&mut out);
        assert_eq!(out[0].to_index(), expected as u128);
    }

    // Prime fields F3, F5, F7: verify every winner position with both +0.0 and -0.0.
    fn check_all_positions<F: Field>() {
        let q = usize::try_from(F::ORDER).unwrap();
        let mut backing = vec![-2.0f32; q * q * 2];
        let mut expected = Vec::with_capacity(q * 2);
        for pos in 0..q {
            backing[pos * q + pos] = 0.0;
            expected.push(pos as u128);
        }
        for pos in 0..q {
            backing[(q + pos) * q + pos] = -0.0;
            expected.push(pos as u128);
        }
        let view = QaryView::<F>::from_normalized(&backing).unwrap();
        let mut out = vec![Elem::<F>::ZERO; q * 2];
        view.hard_into(&mut out);
        for (row_idx, &exp) in expected.iter().enumerate() {
            assert_eq!(out[row_idx].to_index(), exp);
            assert_eq!(view.row(row_idx).unwrap().hard_decision().to_index(), exp);
        }
    }
    check_all_positions::<F3>();
    check_all_positions::<F5>();
    check_all_positions::<F7>();

    // GF(256): winners at all lane/tail boundaries, ties across boundaries, and empty view.
    let q = 256usize;
    let empty_view = QaryView::<Gf256Aes>::from_normalized(&[]).unwrap();
    let mut empty_out: [Elem<Gf256Aes>; 0] = [];
    empty_view.hard_into(&mut empty_out);

    let positions = [0usize, 1, 3, 4, 7, 8, 15, 16, q / 2, q - 1];
    let mut rows_data = Vec::with_capacity((positions.len() * 2 + 4) * q);
    let mut expected = Vec::with_capacity(positions.len() * 2 + 4);
    for &sign_zero in &[0.0f32, -0.0f32] {
        for &pos in &positions {
            let mut row = vec![-1.5f32; q];
            row[0] = f32::NEG_INFINITY;
            row[pos] = sign_zero;
            rows_data.extend_from_slice(&row);
            expected.push(pos as u128);
        }
    }
    // Cross-lane ties: lowest index must win.
    for &(first, second) in &[(3usize, 4usize), (7, 8), (15, 16), (0, q - 1)] {
        let mut row = vec![-1.0f32; q];
        row[first] = -0.0;
        row[second] = 0.0;
        rows_data.extend_from_slice(&row);
        expected.push(first as u128);
    }

    let view = QaryView::<Gf256Aes>::from_normalized(&rows_data).unwrap();
    let mut out = vec![Elem::<Gf256Aes>::ZERO; expected.len()];
    view.hard_into(&mut out);
    for (row_idx, &exp) in expected.iter().enumerate() {
        assert_eq!(out[row_idx].to_index(), exp, "hard_into row {row_idx}");
        assert_eq!(
            view.row(row_idx).unwrap().hard_decision().to_index(),
            exp,
            "hard_decision row {row_idx}"
        );
    }
    let slab = QarySlab::<Gf256Aes>::from_log_likelihoods(&rows_data).unwrap();
    let mut slab_out = vec![Elem::<Gf256Aes>::ZERO; expected.len()];
    slab.hard_into(&mut slab_out);
    assert_eq!(slab_out, out);
}
