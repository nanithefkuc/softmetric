use softmetric::channel::{awgn_llr, awgn_llr_into, bec_llr, bec_llr_into, bsc_llr, bsc_llr_into};
use softmetric::llr::Llr;
use softmetric::quantize::{
    I8_SCALE, I16_SCALE, QUASI_GROWTH, QUASI_THRESHOLD, QuasiUniformQuantizer, UniformQuantizer,
};

#[test]
fn uniform_quantizer_scales_overflow_and_ties() {
    assert_eq!(I8_SCALE, 4.0);
    assert_eq!(I16_SCALE, 256.0);

    let q8 = UniformQuantizer::<i8>::default();
    assert_eq!(q8.scale(), 4.0);
    // Exact half-step rounds away from zero (+0.5 / 4.0 = 0.125 -> +1, -0.125 -> -1).
    assert_eq!(q8.quantize(0.125), 1);
    assert_eq!(q8.quantize(-0.125), -1);
    assert_eq!(q8.quantize(f32::NAN), 0);
    assert_eq!(q8.quantize(f32::INFINITY), i8::INFINITY);
    assert_eq!(q8.quantize(f32::NEG_INFINITY), -i8::INFINITY);
    // Finite product overflow MUST saturate to finite ±MAX, never ±INFINITY!
    assert_eq!(q8.quantize(f32::MAX), 63);
    assert_eq!(q8.quantize(-f32::MAX), -63);
    assert_eq!(q8.quantize(100.0), 63);
    assert_eq!(q8.quantize(-100.0), -63);

    let q16 = UniformQuantizer::<i16>::default();
    assert_eq!(q16.scale(), 256.0);
    assert_eq!(q16.quantize(1.0 / 512.0), 1);
    assert_eq!(q16.quantize(-1.0 / 512.0), -1);
    assert_eq!(q16.quantize(f32::MAX / 2.0), 16_383);
    assert_eq!(q16.quantize(-f32::MAX / 2.0), -16_383);

    let qf32 = UniformQuantizer::<f32>::new(2.0);
    assert_eq!(qf32.quantize(f32::MAX / 1.5), <f32 as Llr>::MAX);
    assert_eq!(qf32.quantize(-f32::MAX / 1.5), -<f32 as Llr>::MAX);

    let mut out = [0i8; 4];
    q8.quantize_into(&[0.0, 1.0, -2.0, f32::INFINITY], &mut out);
    assert_eq!(out, [0, 4, -8, 127]);
}

#[test]
fn quasi_uniform_quantizer_monotonic_breakpoint_and_overflow() {
    assert_eq!(QUASI_THRESHOLD, 16.0);
    assert_eq!(QUASI_GROWTH, 4.0);

    let q8 = QuasiUniformQuantizer::<i8>::default();
    assert_eq!(q8.scale(), I8_SCALE);
    assert_eq!(q8.threshold(), QUASI_THRESHOLD);
    assert_eq!(q8.growth(), QUASI_GROWTH);

    // At threshold (llr * 4 = 16 -> llr = 4.0): code is 16.
    assert_eq!(q8.quantize(4.0), 16);
    assert_eq!(q8.quantize(-4.0), -16);
    // Above threshold: scaled = 32 -> 16 + (32 - 16)/4 = 20.
    assert_eq!(q8.quantize(8.0), 20);
    assert_eq!(q8.quantize(-8.0), -20);
    // Extreme finite saturates strictly to ±63, sentinels only from ±INFINITY.
    assert_eq!(q8.quantize(1.0e20), 63);
    assert_eq!(q8.quantize(-1.0e20), -63);
    assert_eq!(q8.quantize(f32::INFINITY), 127);
    assert_eq!(q8.quantize(f32::NEG_INFINITY), -127);
    assert_eq!(q8.quantize(f32::NAN), 0);

    let q16 = QuasiUniformQuantizer::<i16>::default();
    assert_eq!(q16.quantize(4.0), 1024);

    let mut out = [0i8; 5];
    q8.quantize_into(&[-8.0, -4.0, 0.0, 4.0, 8.0], &mut out);
    assert_eq!(out, [-20, -16, 0, 16, 20]);
    for w in out.windows(2) {
        assert!(w[0] <= w[1]);
    }
}

#[test]
fn awgn_bsc_bec_channels_and_extreme_ranges() {
    // Small variance does not overflow intermediate numerator before division.
    let small_var_llr = awgn_llr(0.25, 1.0e-38);
    assert!(small_var_llr.is_finite());
    assert!(small_var_llr > 0.0);

    let mut awgn_out = [0.0f32; 3];
    awgn_llr_into(&[1.0, 0.0, -1.0], 0.5, &mut awgn_out);
    assert_eq!(awgn_out, [4.0, 0.0, -4.0]);

    // Tiny crossover p = 1e-35 avoids (1 - p) / p float32 infinity via ln(1 - p) - ln(p).
    let tiny_p_0 = bsc_llr(false, 1.0e-35);
    let tiny_p_1 = bsc_llr(true, 1.0e-35);
    assert!(tiny_p_0.is_finite() && tiny_p_0 > 75.0);
    assert_eq!(tiny_p_1, -tiny_p_0);

    let mut bsc_out = [0.0f32; 4];
    bsc_llr_into(&[0, 1, 2, 3], 0.1, &mut bsc_out);
    let expected = (0.9f64.ln() - 0.1f64.ln()) as f32;
    assert!((bsc_out[0] - expected).abs() < 1.0e-5);
    assert!((bsc_out[1] + expected).abs() < 1.0e-5);
    assert_eq!(bsc_out[2], bsc_out[0]);
    assert_eq!(bsc_out[3], bsc_out[1]);

    assert_eq!(bec_llr::<i8>(None), 0);
    assert_eq!(bec_llr::<i8>(Some(false)), 127);
    assert_eq!(bec_llr::<i8>(Some(true)), -127);

    let mut bec_out = [0i16; 3];
    bec_llr_into(&[Some(false), None, Some(true)], &mut bec_out);
    assert_eq!(bec_out, [32_767, 0, -32_767]);
}

#[test]
#[should_panic]
fn uniform_quantizer_rejects_zero_scale() {
    let _ = UniformQuantizer::<i8>::new(0.0);
}

#[test]
#[should_panic]
fn quasi_uniform_rejects_bad_threshold() {
    let _ = QuasiUniformQuantizer::<i8>::new(4.0, f32::NAN, 4.0);
}

#[test]
#[should_panic]
fn awgn_rejects_nonpositive_variance() {
    let _ = awgn_llr(1.0, 0.0);
}

#[test]
#[should_panic]
fn bsc_rejects_endpoint_probability() {
    let _ = bsc_llr(false, 1.0);
}

#[test]
#[should_panic]
fn bec_into_panics_on_length_mismatch() {
    let mut out = [0i8; 2];
    bec_llr_into(&[None], &mut out);
}
