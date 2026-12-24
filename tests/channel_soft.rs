//! Deterministic mathematical oracles, calibration quadrature checks,
//! prime-field & binary-extension q-ary checks, and error/panic verification
//! for `softmetric::channel` coherent demapping and q-ary converters.

use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FieldElem, FiniteField};
use softmetric::MetricError;
use softmetric::channel::{
    DemapRule, awgn_llr, awgn_llr_into, binary_llrs_to_qary_into, demap_llr_into, demap_qary_into,
    faded_awgn_llr, faded_awgn_llr_into, orthogonal_awgn_qary_into, qec_qary_into, qsc_qary_into,
};
use softmetric::qary::QarySlab;

type Gf2 = FiniteField<2, 1>;
type Gf3 = FiniteField<3, 1>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf17 = FiniteField<17, 1>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

fn nr_qam16_points() -> [[f32; 2]; 16] {
    let inv_s10 = (1.0 / 10.0_f64).sqrt();
    let mut pts = [[0.0_f32; 2]; 16];
    for (a, slot) in pts.iter_mut().enumerate() {
        let b0 = f64::from((a & 1) as u8);
        let b1 = f64::from(((a >> 1) & 1) as u8);
        let b2 = f64::from(((a >> 2) & 1) as u8);
        let b3 = f64::from(((a >> 3) & 1) as u8);
        let xi = (1.0 - 2.0 * b0) * (2.0 - (1.0 - 2.0 * b2)) * inv_s10;
        let xq = (1.0 - 2.0 * b1) * (2.0 - (1.0 - 2.0 * b3)) * inv_s10;
        *slot = [xi as f32, xq as f32];
    }
    pts
}

fn nr_qpsk_points() -> [[f32; 2]; 4] {
    let s = (0.5_f64).sqrt() as f32;
    [[s, s], [-s, s], [s, -s], [-s, -s]]
}

fn brute_force_demap_llr(
    y: [f32; 2],
    h: [f32; 2],
    points: &[[f32; 2]],
    variance: f32,
    rule: DemapRule,
) -> Vec<f64> {
    let m = points.len().trailing_zeros() as usize;
    let inv_2v = 0.5 / f64::from(variance);
    let metrics: Vec<f64> = points
        .iter()
        .map(|&[px, py]| {
            let hx_re = f64::from(h[0]) * f64::from(px) - f64::from(h[1]) * f64::from(py);
            let hx_im = f64::from(h[0]) * f64::from(py) + f64::from(h[1]) * f64::from(px);
            let dr = f64::from(y[0]) - hx_re;
            let di = f64::from(y[1]) - hx_im;
            -(dr * dr + di * di) * inv_2v
        })
        .collect();
    let lse = |vals: &[f64]| -> f64 {
        let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        match rule {
            DemapRule::MaxLog => mx,
            DemapRule::Exact => {
                let sum: f64 = vals.iter().map(|&v| (v - mx).exp()).sum();
                mx + sum.ln()
            }
            _ => unreachable!(),
        }
    };
    (0..m)
        .map(|bit| {
            let g0: Vec<f64> = metrics
                .iter()
                .enumerate()
                .filter(|&(a, _)| ((a >> bit) & 1) == 0)
                .map(|(_, &v)| v)
                .collect();
            let g1: Vec<f64> = metrics
                .iter()
                .enumerate()
                .filter(|&(a, _)| ((a >> bit) & 1) != 0)
                .map(|(_, &v)| v)
                .collect();
            lse(&g0) - lse(&g1)
        })
        .collect()
}

#[test]
fn faded_awgn_matches_unity_awgn_and_scales_linearly() {
    let rx = [1.25f32, -0.75, 0.0, 3.5, -1.0e-5, 0.25];
    let ones = [1.0f32; 6];
    let gains = [0.0f32, 0.5, 1.5, 2.0, -0.75, 1.0];
    let var = 0.37f32;

    for &y in &rx {
        assert_eq!(
            faded_awgn_llr(y, 1.0, var).to_bits(),
            awgn_llr(y, var).to_bits()
        );
        assert_eq!(faded_awgn_llr(y, 0.0, var), 0.0);
    }

    let mut flat_out = [0.0f32; 6];
    let mut faded_ones = [0.0f32; 6];
    let mut faded_out = [0.0f32; 6];
    awgn_llr_into(&rx, var, &mut flat_out);
    faded_awgn_llr_into(&rx, &ones, var, &mut faded_ones);
    assert_eq!(
        flat_out.map(f32::to_bits),
        faded_ones.map(f32::to_bits),
        "unity gain faded_awgn_llr_into must be bit-identical to awgn_llr_into"
    );

    faded_awgn_llr_into(&rx, &gains, var, &mut faded_out);
    for i in 0..rx.len() {
        let expected = (2.0 * f64::from(rx[i]) * f64::from(gains[i]) / f64::from(var)) as f32;
        assert!((faded_out[i] - expected).abs() <= 1e-6 * expected.abs().max(1.0));
    }
}

#[test]
fn demap_llr_matches_closed_forms_and_metamorphic_invariants() {
    // 1. BPSK (M=2) reduces to coherent 2*Re(h*y)/v, and Exact == MaxLog.
    let bpsk = [[1.0_f32, 0.0], [-1.0, 0.0]];
    let rx = [[0.8_f32, -0.4], [-1.1, 0.9], [0.25, 0.75]];
    let gains = [[0.6_f32, 0.8], [-0.5, 0.5], [0.0, 0.0]];
    let var = 0.25_f32;
    let mut exact = [0.0_f32; 3];
    let mut maxlog = [0.0_f32; 3];
    demap_llr_into(&rx, Some(&gains), &bpsk, var, DemapRule::Exact, &mut exact).unwrap();
    demap_llr_into(
        &rx,
        Some(&gains),
        &bpsk,
        var,
        DemapRule::MaxLog,
        &mut maxlog,
    )
    .unwrap();
    assert_eq!(exact, maxlog);
    assert_eq!(exact[2], 0.0, "zero gain must yield exact 0.0 LLR");
    for i in 0..3 {
        let re_hy = f64::from(gains[i][0]) * f64::from(rx[i][0])
            + f64::from(gains[i][1]) * f64::from(rx[i][1]);
        let exp = (2.0 * re_hy / f64::from(var)) as f32;
        assert!((exact[i] - exp).abs() < 1e-6);
    }

    // 2. 3GPP QPSK (M=4) Exact == MaxLog and equals separable sqrt(2)*Re/v, sqrt(2)*Im/v.
    let qpsk = nr_qpsk_points();
    let mut q_ex = [0.0_f32; 6];
    let mut q_ml = [0.0_f32; 6];
    demap_llr_into(&rx, None, &qpsk, var, DemapRule::Exact, &mut q_ex).unwrap();
    demap_llr_into(&rx, None, &qpsk, var, DemapRule::MaxLog, &mut q_ml).unwrap();
    for (a, b) in q_ex.iter().zip(&q_ml) {
        assert!((a - b).abs() < 1e-5, "QPSK Exact {a} vs MaxLog {b}");
    }
    let s2 = 2.0_f64.sqrt();
    for i in 0..3 {
        let l0_exp = (s2 * f64::from(rx[i][0]) / f64::from(var)) as f32;
        let l1_exp = (s2 * f64::from(rx[i][1]) / f64::from(var)) as f32;
        assert!((q_ex[2 * i] - l0_exp).abs() < 1e-5);
        assert!((q_ex[2 * i + 1] - l1_exp).abs() < 1e-5);
    }

    // 3. Joint phase rotation invariance and scaling invariance on 16-QAM.
    let qam16 = nr_qam16_points();
    let y0 = [[0.55_f32, -0.82], [-1.10, 0.33]];
    let h0 = [[0.72_f32, -0.41], [0.0, 0.0]];
    let mut base_llrs = [0.0_f32; 8];
    demap_llr_into(
        &y0,
        Some(&h0),
        &qam16,
        0.2,
        DemapRule::Exact,
        &mut base_llrs,
    )
    .unwrap();
    // Explicit zero gain on symbol 1 yields exact 0.0 on all 4 bits!
    assert_eq!(&base_llrs[4..8], &[0.0, 0.0, 0.0, 0.0]);

    // Rotate both y and h by angle theta (using pure 90-degree exact rotation [0, 1] -> (-im, re)).
    let y_rot: [[f32; 2]; 2] = [[-y0[0][1], y0[0][0]], [-y0[1][1], y0[1][0]]];
    let h_rot: [[f32; 2]; 2] = [[-h0[0][1], h0[0][0]], [-h0[1][1], h0[1][0]]];
    let mut rot_llrs = [0.0_f32; 8];
    demap_llr_into(
        &y_rot,
        Some(&h_rot),
        &qam16,
        0.2,
        DemapRule::Exact,
        &mut rot_llrs,
    )
    .unwrap();
    for (a, b) in base_llrs.iter().zip(&rot_llrs) {
        assert!((a - b).abs() < 1e-5, "rotation changed LLR: {a} vs {b}");
    }

    // Scale y and h by c = 2.5 and variance by c^2 = 6.25 -> invariant!
    let c = 2.5_f32;
    let y_sc = [[y0[0][0] * c, y0[0][1] * c], [y0[1][0] * c, y0[1][1] * c]];
    let h_sc = [[h0[0][0] * c, h0[0][1] * c], [h0[1][0] * c, h0[1][1] * c]];
    let mut sc_llrs = [0.0_f32; 8];
    demap_llr_into(
        &y_sc,
        Some(&h_sc),
        &qam16,
        0.2 * c * c,
        DemapRule::Exact,
        &mut sc_llrs,
    )
    .unwrap();
    for (a, b) in base_llrs.iter().zip(&sc_llrs) {
        assert!((a - b).abs() < 1e-5, "scaling changed LLR: {a} vs {b}");
    }

    // Extreme finite |y| = 1e20 must not suffer catastrophic |y - hx|^2 cancellation or produce Inf.
    let mut huge_out = [0.0_f32; 1];
    demap_llr_into(
        &[[1.0e20, 0.0]],
        None,
        &bpsk,
        1.0,
        DemapRule::Exact,
        &mut huge_out,
    )
    .unwrap();
    assert!(huge_out[0].is_finite() && huge_out[0] > 1.0e19);

    // Finite clamping to ±f32::MAX when variance is tiny and |y| is huge.
    demap_llr_into(
        &[[1.0e35, 0.0]],
        None,
        &bpsk,
        1.0e-10,
        DemapRule::MaxLog,
        &mut huge_out,
    )
    .unwrap();
    assert_eq!(huge_out[0], f32::MAX);
    demap_llr_into(
        &[[-1.0e35, 0.0]],
        None,
        &bpsk,
        1.0e-10,
        DemapRule::Exact,
        &mut huge_out,
    )
    .unwrap();
    assert_eq!(huge_out[0], -f32::MAX);

    // Zero-gain signed-zero canonicalization check: exact +0.0 (never -0.0).
    let diag = [[1.0_f32, -1.0], [-1.0, 1.0]];
    demap_llr_into(
        &[[-1.0, -1.0]],
        Some(&[[0.0, 0.0]]),
        &diag,
        1.0,
        DemapRule::Exact,
        &mut huge_out,
    )
    .unwrap();
    assert_eq!(huge_out[0].to_bits(), 0.0_f32.to_bits());
}

#[test]
fn demap_llr_matches_brute_force_and_passes_quadrature_calibration() {
    let qam16 = nr_qam16_points();
    let samples = [
        ([0.12_f32, -0.77], [0.85_f32, 0.35]),
        ([-1.35, 1.05], [0.40, -0.90]),
        ([0.0, 0.0], [1.0, 0.0]),
        ([2.5, -2.5], [0.2, 0.1]),
    ];
    let rx: Vec<[f32; 2]> = samples.iter().map(|s| s.0).collect();
    let hs: Vec<[f32; 2]> = samples.iter().map(|s| s.1).collect();

    for rule in [DemapRule::Exact, DemapRule::MaxLog] {
        for var in [0.02_f32, 0.25, 2.0] {
            let mut actual = vec![0.0_f32; rx.len() * 4];
            demap_llr_into(&rx, Some(&hs), &qam16, var, rule, &mut actual).unwrap();
            for (i, &(y, h)) in samples.iter().enumerate() {
                let expected = brute_force_demap_llr(y, h, &qam16, var, rule);
                for bit in 0..4 {
                    let got = f64::from(actual[i * 4 + bit]);
                    let exp = expected[bit];
                    let tol = 1e-5 * exp.abs().max(1.0);
                    assert!(
                        (got - exp).abs() <= tol,
                        "rule={rule:?} var={var} sym={i} bit={bit}: got={got}, exp={exp}"
                    );
                }
            }
        }
    }

    // Exact deterministic numerical quadrature calibration check on Gray 4-PAM
    // (1D marginal of 16-QAM): for matched Exact Log-MAP,
    //   E[tanh((-1)^B * L / 2)] == E[tanh^2((-1)^B * L / 2)]
    // holds identically, while MaxLog and mismatched variance MUST violate it!
    // Use a 1024-point trapezoidal rule over z in [-8, 8] (well-resolved across the
    // sharp kinks at 4-PAM decision boundaries, where 16-pt Gauss-Hermite has ~6e-5 error).
    let inv_s5 = (1.0 / 5.0_f64).sqrt();
    let pam4: [[f32; 2]; 4] = [
        [inv_s5 as f32, 0.0],
        [(-inv_s5) as f32, 0.0],
        [(3.0 * inv_s5) as f32, 0.0],
        [(-3.0 * inv_s5) as f32, 0.0],
    ];
    let true_var = 0.25_f64;
    let sigma = true_var.sqrt();
    let inv_sqrt_2pi = 1.0 / (2.0 * core::f64::consts::PI).sqrt();
    const STEPS: usize = 1024;
    const Z_MAX: f64 = 8.0;
    let dz = (2.0 * Z_MAX) / (STEPS as f64);

    let eval_calibration = |assumed_var: f32, rule: DemapRule| -> (f64, f64) {
        let mut e_tanh = 0.0;
        let mut e_tanh2 = 0.0;
        let mut out = [0.0_f32; 2];
        for (label, &[x, _]) in pam4.iter().enumerate() {
            for k in 0..=STEPS {
                let z = -Z_MAX + (k as f64) * dz;
                let trap = if k == 0 || k == STEPS { 0.5 } else { 1.0 };
                let y = f64::from(x) + sigma * z;
                demap_llr_into(&[[y as f32, 0.0]], None, &pam4, assumed_var, rule, &mut out)
                    .unwrap();
                let p_weight = 0.25 * trap * dz * inv_sqrt_2pi * (-0.5 * z * z).exp();
                for (bit, &llr) in out.iter().enumerate() {
                    let sgn = if ((label >> bit) & 1) == 0 { 1.0 } else { -1.0 };
                    let th = (0.5 * sgn * f64::from(llr)).tanh();
                    e_tanh += 0.5 * p_weight * th;
                    e_tanh2 += 0.5 * p_weight * th * th;
                }
            }
        }
        (e_tanh, e_tanh2)
    };

    let (t1_ex, t2_ex) = eval_calibration(true_var as f32, DemapRule::Exact);
    assert!(
        (t1_ex - t2_ex).abs() < 1e-6,
        "Exact Log-MAP calibration failed: E[tanh]={t1_ex}, E[tanh^2]={t2_ex}"
    );
    let (t1_ml, t2_ml) = eval_calibration(true_var as f32, DemapRule::MaxLog);
    assert!(
        (t1_ml - t2_ml).abs() > 1e-3,
        "MaxLog must fail exact calibration falsifier: {t1_ml} vs {t2_ml}"
    );
    let (t1_mis, t2_mis) = eval_calibration((true_var * 0.5) as f32, DemapRule::Exact);
    assert!(
        (t1_mis - t2_mis).abs() > 1e-2,
        "Mismatched variance must fail calibration falsifier: {t1_mis} vs {t2_mis}"
    );
}

#[test]
fn qary_demap_orthogonal_binary_image_and_qsc_qec_oracles() {
    // 1. Prime fields GF(3) and GF(17): direct demap_qary_into & orthogonal_awgn_qary_into.
    let pts3: [[f32; 2]; 3] = [[1.0, 0.0], [-0.5, 0.866_025_4], [-0.5, -0.866_025_4]];
    let mut slab3 = QarySlab::<Gf3>::uniform(2).unwrap();
    let rx3 = [[-0.4_f32, 0.9], [0.2, -0.3]];
    let h3 = [[1.0_f32, 0.0], [0.0, 0.0]];
    demap_qary_into(&rx3, Some(&h3), &pts3, 0.2, slab3.as_view_mut()).unwrap();
    // Row 0 hard decision is index 1 ([-0.5, +0.866]); row 1 has zero gain -> uniform 0.0.
    let mut hard3 = [Elem::<Gf3>::ZERO; 2];
    slab3.hard_into(&mut hard3);
    assert_eq!(hard3[0], Elem::<Gf3>::from_index(1).unwrap());
    assert_eq!(slab3.as_view().row(1).unwrap().as_slice(), &[0.0, 0.0, 0.0]);
    // Verify exact Euclidean distance differences on row 0.
    let row0 = slab3.as_view().row(0).unwrap();
    let d: Vec<f64> = pts3
        .iter()
        .map(|&[px, py]| {
            let dr = f64::from(rx3[0][0]) - f64::from(px);
            let di = f64::from(rx3[0][1]) - f64::from(py);
            -(dr * dr + di * di) / (2.0 * 0.2)
        })
        .collect();
    let mx = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (&got, &val) in row0.as_slice().iter().zip(&d) {
        assert!((f64::from(got) - (val - mx)).abs() < 1e-5);
    }

    // Verify unity-gain None path and finite saturation to -f32::MAX in demap_qary_into.
    let mut slab3_none = QarySlab::<Gf3>::uniform(2).unwrap();
    demap_qary_into(&rx3, None, &pts3, 0.2, slab3_none.as_view_mut()).unwrap();
    assert_eq!(
        slab3_none.as_view().row(0).unwrap().as_slice(),
        slab3.as_view().row(0).unwrap().as_slice()
    );
    let mut slab3_clamp = QarySlab::<Gf3>::uniform(1).unwrap();
    demap_qary_into(
        &[[1.0e35, 0.0]],
        None,
        &pts3,
        1.0e-10,
        slab3_clamp.as_view_mut(),
    )
    .unwrap();
    assert_eq!(slab3_clamp.as_view().row(0).unwrap().as_slice()[0], 0.0);
    assert_eq!(
        slab3_clamp.as_view().row(0).unwrap().as_slice()[1],
        -f32::MAX
    );

    // GF(17) orthogonal AWGN: exact (y_a - max y) / v (factor 1/v, NOT 1/(2v)).
    let mut slab17 = QarySlab::<Gf17>::uniform(2).unwrap();
    let mut ortho_rx = [0.0_f32; 34];
    for i in 0..17 {
        ortho_rx[i] = (i as f32) * 0.1;
        ortho_rx[17 + i] = if i == 5 { 1.2 } else { 0.2 };
    }
    orthogonal_awgn_qary_into(&ortho_rx, 0.25, slab17.as_view_mut()).unwrap();
    let r17_1 = slab17.as_view().row(1).unwrap();
    assert_eq!(r17_1.as_slice()[5], 0.0);
    // (0.2 - 1.2) / 0.25 = -4.0 (would be -2.0 if erroneous 1/(2v) factor were used!)
    assert!((r17_1.as_slice()[0] - (-4.0)).abs() < 1e-5);
    // Verify max == 0.0 invariant via QaryView::from_normalized.
    assert!(
        softmetric::qary::QaryView::<Gf17>::from_normalized(slab17.as_view().as_slice()).is_ok()
    );

    // Finite saturation to -f32::MAX in orthogonal_awgn_qary_into.
    let mut slab3_ortho = QarySlab::<Gf3>::uniform(1).unwrap();
    orthogonal_awgn_qary_into(
        &[1.0e35, -1.0e35, 1.0e35],
        1.0e-10,
        slab3_ortho.as_view_mut(),
    )
    .unwrap();
    let o_row = slab3_ortho.as_view().row(0).unwrap().as_slice();
    assert_eq!(o_row[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(o_row[1], -f32::MAX);
    assert_eq!(o_row[2].to_bits(), 0.0_f32.to_bits());

    // 2. binary_llrs_to_qary_into over GF(8), GF(16), GF(256) including ±INFINITY, -0.0, finite saturation.
    let mut slab8 = QarySlab::<Gf8>::uniform(3).unwrap();
    let llrs8: [f32; 9] = [
        // Row 0: finite LLRs
        1.5,
        -2.0,
        0.5,
        // Row 1: mixed +INFINITY, -INFINITY, and -0.0 (hard 0, mag 0)
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        // Row 2: huge finite values saturating strictly to -f32::MAX (NOT -INFINITY!)
        f32::MAX,
        -f32::MAX,
        f32::MAX,
    ];
    binary_llrs_to_qary_into(&llrs8, slab8.as_view_mut()).unwrap();

    // Row 0 independent brute-force verification against raw sum -sum_{b_j=1} L_j normalized.
    let mut raw0 = [0.0_f64; 8];
    for (s, slot) in raw0.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (b, &l) in llrs8[..3].iter().enumerate() {
            if ((s >> b) & 1) != 0 {
                acc -= f64::from(l);
            }
        }
        *slot = acc;
    }
    let mx0 = raw0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (&got, &val) in slab8.as_view().row(0).unwrap().as_slice().iter().zip(&raw0) {
        assert!((f64::from(got) - (val - mx0)).abs() < 1e-6);
    }

    // Row 1: bit 0 = 0 (certain), bit 1 = 1 (certain), bit 2 = 0 or 1 (tied -0.0).
    // Surviving labels: 0b010 (2) and 0b110 (6) are 0.0; all others are exact -INFINITY!
    let r1 = slab8.as_view().row(1).unwrap().as_slice();
    for (s, &val) in r1.iter().enumerate() {
        if s == 2 || s == 6 {
            assert_eq!(val, 0.0);
        } else {
            assert_eq!(val, f32::NEG_INFINITY);
        }
    }

    // Row 2: hard label is 0b010 (2) -> 0.0; disagreeing labels saturate at -f32::MAX (finite!).
    let r2 = slab8.as_view().row(2).unwrap().as_slice();
    assert_eq!(r2[2], 0.0);
    assert_eq!(r2[5], -f32::MAX);
    assert!(r2.iter().all(|v| v.is_finite()));

    // GF(16) and GF(256) smoke checks.
    let mut slab16 = QarySlab::<Gf16>::uniform(1).unwrap();
    binary_llrs_to_qary_into(&[1.0, -0.5, 2.0, -3.0], slab16.as_view_mut()).unwrap();
    assert_eq!(
        slab16.as_view().row(0).unwrap().hard_decision(),
        Elem::<Gf16>::from_index(0b1010).unwrap()
    );
    let mut slab256 = QarySlab::<Gf256>::uniform(1).unwrap();
    binary_llrs_to_qary_into(
        &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        slab256.as_view_mut(),
    )
    .unwrap();
    assert_eq!(
        slab256.as_view().row(0).unwrap().hard_decision(),
        Elem::<Gf256>::from_index(0b1010_1010).unwrap()
    );

    // 3. QEC & QSC endpoints (p = 0, p = 1, p < (q-1)/q, p == (q-1)/q, p > (q-1)/q, erased).
    let syms8 = [
        Elem::<Gf8>::from_index(3).unwrap(),
        Elem::<Gf8>::from_index(5).unwrap(),
    ];
    let erased = [false, true];
    let mut q_slab = QarySlab::<Gf8>::uniform(2).unwrap();

    qec_qary_into(&syms8, &erased, q_slab.as_view_mut());
    assert_eq!(q_slab.as_view().row(0).unwrap().as_slice()[3], 0.0);
    assert_eq!(
        q_slab.as_view().row(0).unwrap().as_slice()[0],
        f32::NEG_INFINITY
    );
    // Erased row ignores received symbol 5 completely!
    assert_eq!(q_slab.as_view().row(1).unwrap().as_slice(), &[0.0; 8]);

    // p = 0.0 matches QEC.
    qsc_qary_into(&syms8, Some(&erased), 0.0, q_slab.as_view_mut());
    assert_eq!(q_slab.as_view().row(0).unwrap().as_slice()[3], 0.0);
    assert_eq!(
        q_slab.as_view().row(0).unwrap().as_slice()[0],
        f32::NEG_INFINITY
    );
    assert_eq!(q_slab.as_view().row(1).unwrap().as_slice(), &[0.0; 8]);

    // p = 1.0 excludes received symbol 3; erased row still uniform.
    qsc_qary_into(&syms8, Some(&erased), 1.0, q_slab.as_view_mut());
    assert_eq!(
        q_slab.as_view().row(0).unwrap().as_slice()[3],
        f32::NEG_INFINITY
    );
    assert_eq!(q_slab.as_view().row(0).unwrap().as_slice()[0], 0.0);
    assert_eq!(q_slab.as_view().row(1).unwrap().as_slice(), &[0.0; 8]);

    // p = 7/8 = 0.875 is uninformative -> all 0.0!
    qsc_qary_into(&syms8, None, 0.875, q_slab.as_view_mut());
    for v in q_slab.as_view().as_slice() {
        assert!(v.abs() < 1e-6);
    }

    // GF(2) at p = 0.5 hits exact delta == 0.0 -> bit-exact 0.0 across the row.
    let mut slab2 = QarySlab::<Gf2>::uniform(1).unwrap();
    qsc_qary_into(&[Elem::<Gf2>::ONE], None, 0.5, slab2.as_view_mut());
    let row2 = slab2.as_view().row(0).unwrap().as_slice();
    assert_eq!(
        [row2[0].to_bits(), row2[1].to_bits()],
        [0.0_f32.to_bits(), 0.0_f32.to_bits()]
    );

    // p = 0.95 > 7/8 -> alternatives are 0.0, received symbol is negative!
    qsc_qary_into(&syms8, None, 0.95, q_slab.as_view_mut());
    let expected_delta = (0.05_f64.ln() - (0.95_f64.ln() - 7.0_f64.ln())) as f32;
    assert!(expected_delta < 0.0);
    assert_eq!(q_slab.as_view().row(0).unwrap().as_slice()[0], 0.0);
    assert!((q_slab.as_view().row(0).unwrap().as_slice()[3] - expected_delta).abs() < 1e-5);

    // Normal regime p = 0.1 < 7/8.
    qsc_qary_into(&syms8, Some(&erased), 0.1, q_slab.as_view_mut());
    let expected_alt = -((0.9_f64.ln() - (0.1_f64.ln() - 7.0_f64.ln())) as f32);
    assert_eq!(q_slab.as_view().row(0).unwrap().as_slice()[3], 0.0);
    assert!((q_slab.as_view().row(0).unwrap().as_slice()[0] - expected_alt).abs() < 1e-5);
    assert_eq!(q_slab.as_view().row(1).unwrap().as_slice(), &[0.0; 8]);
}

#[test]
fn transactional_errors_leave_outputs_untouched() {
    let qpsk = nr_qpsk_points();
    let mut llrs = [42.0_f32; 4];
    let err = demap_llr_into(
        &[[0.5, 0.5], [f32::NAN, 0.1]],
        None,
        &qpsk,
        0.5,
        DemapRule::Exact,
        &mut llrs,
    )
    .unwrap_err();
    assert_eq!(err, MetricError::InvalidReliability { row: 1, index: 0 });
    assert_eq!(llrs, [42.0; 4]);

    let err_g = demap_llr_into(
        &[[0.5, 0.5], [0.1, 0.1]],
        Some(&[[1.0, 0.0], [0.0, f32::INFINITY]]),
        &qpsk,
        0.5,
        DemapRule::MaxLog,
        &mut llrs,
    )
    .unwrap_err();
    assert_eq!(err_g, MetricError::InvalidReliability { row: 1, index: 1 });
    assert_eq!(llrs, [42.0; 4]);

    let mut slab3 = QarySlab::<Gf3>::certain(&[Elem::<Gf3>::ZERO, Elem::<Gf3>::ONE]).unwrap();
    let before = slab3.clone();
    let pts3 = [[1.0_f32, 0.0], [-0.5, 0.866], [-0.5, -0.866]];
    assert_eq!(
        demap_qary_into(
            &[[0.1, 0.2], [0.3, f32::NEG_INFINITY]],
            None,
            &pts3,
            0.5,
            slab3.as_view_mut()
        ),
        Err(MetricError::InvalidReliability { row: 1, index: 1 })
    );
    assert_eq!(slab3, before);

    assert_eq!(
        demap_qary_into(
            &[[0.1, 0.2], [0.3, 0.4]],
            Some(&[[1.0, 0.0], [f32::NAN, 0.0]]),
            &pts3,
            0.5,
            slab3.as_view_mut()
        ),
        Err(MetricError::InvalidReliability { row: 1, index: 0 })
    );
    assert_eq!(slab3, before);

    assert_eq!(
        orthogonal_awgn_qary_into(
            &[0.1, 0.2, 0.3, 0.4, f32::NAN, 0.6],
            0.5,
            slab3.as_view_mut()
        ),
        Err(MetricError::InvalidReliability { row: 1, index: 1 })
    );
    assert_eq!(slab3, before);

    let mut slab8 = QarySlab::<Gf8>::certain(&[Elem::<Gf8>::ZERO, Elem::<Gf8>::ONE]).unwrap();
    let before8 = slab8.clone();
    assert_eq!(
        binary_llrs_to_qary_into(&[1.0, 2.0, 3.0, 4.0, f32::NAN, 6.0], slab8.as_view_mut()),
        Err(MetricError::InvalidReliability { row: 1, index: 1 })
    );
    assert_eq!(slab8, before8);
}

#[test]
#[should_panic]
fn demap_llr_rejects_non_power_of_two_constellation() {
    let pts3 = [[1.0_f32, 0.0], [-0.5, 0.866], [-0.5, -0.866]];
    let mut out = [0.0_f32; 2];
    let _ = demap_llr_into(&[[0.0, 0.0]], None, &pts3, 0.5, DemapRule::Exact, &mut out);
}

#[test]
#[should_panic]
fn demap_qary_rejects_non_finite_constellation_point() {
    let pts3 = [[1.0_f32, 0.0], [f32::NAN, 0.0], [-0.5, -0.866]];
    let mut slab3 = QarySlab::<Gf3>::uniform(1).unwrap();
    let _ = demap_qary_into(&[[0.0, 0.0]], None, &pts3, 0.5, slab3.as_view_mut());
}

#[test]
#[should_panic]
fn qsc_rejects_out_of_range_crossover() {
    let mut slab3 = QarySlab::<Gf3>::uniform(1).unwrap();
    qsc_qary_into(&[Elem::<Gf3>::ZERO], None, 1.1, slab3.as_view_mut());
}

#[test]
fn e3_contract_panics_cover_channel_preconditions() {
    let assert_panics = |label: &str, f: fn()| {
        let res = std::panic::catch_unwind(f);
        assert!(res.is_err(), "{label} should have panicked");
    };

    assert_panics("faded_awgn_llr non-positive variance", || {
        let _ = faded_awgn_llr(1.0, 1.0, 0.0);
    });
    assert_panics("faded_awgn_llr_into length mismatch", || {
        let mut out = [0.0_f32; 2];
        faded_awgn_llr_into(&[1.0], &[1.0, 1.0], 0.5, &mut out);
    });
    assert_panics("faded_awgn_llr_into out mismatch", || {
        let mut out = [0.0_f32; 1];
        faded_awgn_llr_into(&[1.0, 2.0], &[1.0, 1.0], 0.5, &mut out);
    });
    assert_panics("demap_llr_into bad variance", || {
        let mut out = [0.0_f32; 2];
        let _ = demap_llr_into(
            &[[0.0, 0.0]],
            None,
            &nr_qpsk_points(),
            -0.1,
            DemapRule::Exact,
            &mut out,
        );
    });
    assert_panics("demap_llr_into gains length mismatch", || {
        let mut out = [0.0_f32; 2];
        let _ = demap_llr_into(
            &[[0.0, 0.0]],
            Some(&[[1.0, 0.0], [1.0, 0.0]]),
            &nr_qpsk_points(),
            0.5,
            DemapRule::Exact,
            &mut out,
        );
    });
    assert_panics("demap_llr_into out length mismatch", || {
        let mut out = [0.0_f32; 1];
        let _ = demap_llr_into(
            &[[0.0, 0.0]],
            None,
            &nr_qpsk_points(),
            0.5,
            DemapRule::Exact,
            &mut out,
        );
    });
    assert_panics("demap_qary_into bad variance", || {
        let pts3 = [[1.0_f32, 0.0], [-0.5, 0.866], [-0.5, -0.866]];
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = demap_qary_into(&[[0.0, 0.0]], None, &pts3, 0.0, slab.as_view_mut());
    });
    assert_panics("demap_qary_into points length mismatch", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = demap_qary_into(
            &[[0.0, 0.0]],
            None,
            &nr_qpsk_points(),
            0.5,
            slab.as_view_mut(),
        );
    });
    assert_panics("demap_qary_into received length mismatch", || {
        let pts3 = [[1.0_f32, 0.0], [-0.5, 0.866], [-0.5, -0.866]];
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = demap_qary_into(
            &[[0.0, 0.0], [0.0, 0.0]],
            None,
            &pts3,
            0.5,
            slab.as_view_mut(),
        );
    });
    assert_panics("demap_qary_into gains length mismatch", || {
        let pts3 = [[1.0_f32, 0.0], [-0.5, 0.866], [-0.5, -0.866]];
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = demap_qary_into(
            &[[0.0, 0.0]],
            Some(&[[1.0, 0.0], [1.0, 0.0]]),
            &pts3,
            0.5,
            slab.as_view_mut(),
        );
    });
    assert_panics("orthogonal_awgn_qary_into bad variance", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = orthogonal_awgn_qary_into(&[0.0, 0.0, 0.0], 0.0, slab.as_view_mut());
    });
    assert_panics("orthogonal_awgn_qary_into bad length", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        let _ = orthogonal_awgn_qary_into(&[0.0, 0.0], 0.5, slab.as_view_mut());
    });
    assert_panics("binary_llrs_to_qary_into bad length", || {
        let mut slab = QarySlab::<Gf8>::uniform(1).unwrap();
        let _ = binary_llrs_to_qary_into(&[0.0, 0.0], slab.as_view_mut());
    });
    assert_panics("qec_qary_into received mismatch", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        qec_qary_into(&[], &[false], slab.as_view_mut());
    });
    assert_panics("qec_qary_into erased mismatch", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        qec_qary_into(&[Elem::<Gf3>::ZERO], &[], slab.as_view_mut());
    });
    assert_panics("qsc_qary_into received mismatch", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        qsc_qary_into(&[], None, 0.1, slab.as_view_mut());
    });
    assert_panics("qsc_qary_into erased mismatch", || {
        let mut slab = QarySlab::<Gf3>::uniform(1).unwrap();
        qsc_qary_into(&[Elem::<Gf3>::ZERO], Some(&[]), 0.1, slab.as_view_mut());
    });
}
