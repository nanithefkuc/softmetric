//! Permissive competitor adapters and equivalence verification for `softmetric`.

use std::ffi::c_void;
use std::ptr::NonNull;

use softmetric::ops;
use softmetric::quantize::UniformQuantizer;

pub const SOFTMETRIC_VERSION: &str = env!("SOFTMETRIC_VERSION");
pub const AFF3CT_REVISION: &str = env!("AFF3CT_REVISION");

unsafe extern "C" {
    fn softmetric_aff3ct_oms_i8(msgs: *mut i8, deg: usize, offset: i8);
    fn softmetric_aff3ct_nms_f32(msgs: *mut f32, deg: usize, alpha: f32);
    fn softmetric_aff3ct_spa_new(max_deg: usize) -> *mut c_void;
    fn softmetric_aff3ct_spa_free(state: *mut c_void);
    fn softmetric_aff3ct_spa_f32(state: *mut c_void, msgs: *mut f32, deg: usize);
}

/// Owned C++ AFF3CT `Update_rule_SPA<float>` scratch handle.
pub struct Aff3ctSpa {
    raw: NonNull<c_void>,
}

impl Aff3ctSpa {
    #[must_use]
    pub fn new(max_deg: usize) -> Self {
        let ptr = unsafe { softmetric_aff3ct_spa_new(max_deg) };
        let raw = NonNull::new(ptr).expect("AFF3CT SPA allocation succeeded");
        Self { raw }
    }

    pub fn update_in_place(&mut self, msgs: &mut [f32]) {
        unsafe { softmetric_aff3ct_spa_f32(self.raw.as_ptr(), msgs.as_mut_ptr(), msgs.len()) };
    }
}

impl Drop for Aff3ctSpa {
    fn drop(&mut self) {
        unsafe { softmetric_aff3ct_spa_free(self.raw.as_ptr()) };
    }
}

#[inline]
pub fn aff3ct_oms_i8(msgs: &mut [i8], offset: i8) {
    unsafe { softmetric_aff3ct_oms_i8(msgs.as_mut_ptr(), msgs.len(), offset) };
}

#[inline]
pub fn aff3ct_nms_f32(msgs: &mut [f32], alpha: f32) {
    unsafe { softmetric_aff3ct_nms_f32(msgs.as_mut_ptr(), msgs.len(), alpha) };
}

/// Quantization inputs strictly inside both formats' linear ranges (`±12.86`,
/// denominator `7.0` avoids exact half-step rounding ties at scales `4.0` and `8.0`).
#[must_use]
pub fn make_quant_llrs(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let signed = ((i as u64 * 37 + seed) % 181) as i32 - 90;
            (signed as f32) / 7.0
        })
        .collect()
}

/// Canonical finite `i8` messages in `[-59, 59]`.
#[must_use]
pub fn make_i8_messages(len: usize, seed: u64) -> Vec<i8> {
    (0..len)
        .map(|i| (((i as u64 * 19 + seed) % 119) as i8) - 59)
        .collect()
}

/// Canonical finite `i16` messages in `[-15_000, 15_000]`.
#[must_use]
pub fn make_i16_messages(len: usize, seed: u64) -> Vec<i16> {
    (0..len)
        .map(|i| (((i as u64 * 257 + seed) % 30_001) as i16) - 15_000)
        .collect()
}

/// Moderate nonzero `f32` LLRs in `[-5.5, 5.5]` matching AFF3CT SPA's working range.
#[must_use]
pub fn make_f32_check_llrs(len: usize, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let sign = if ((i as u64 * 7 + seed) % 3) == 0 {
                -1.0
            } else {
                1.0
            };
            let mag = 0.45 + (((i as u64 * 23 + seed) % 37) as f32) * 0.125;
            sign * mag
        })
        .collect()
}

/// Received noisy BPSK samples for AWGN LLR conversion.
#[must_use]
pub fn make_f32_rx(len: usize, seed: u64) -> Vec<f32> {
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

/// Valid normalized log-likelihood rows for q-ary self-baselines.
#[must_use]
pub fn make_f32_logs(len: usize, seed: u64) -> Vec<f32> {
    let mut out: Vec<f32> = (0..len)
        .map(|i| -(((i as u64 * 19 + seed) % 101) as f32) * 0.1)
        .collect();
    if let Some(first) = out.first_mut() {
        *first = 0.0;
    }
    out
}

/// Verification summary proving every competitor arm produces matched results.
#[derive(Debug)]
pub struct VerificationReport {
    pub quant_sizes_verified: Vec<usize>,
    pub check_degrees_verified: Vec<usize>,
    pub max_nms_f32_diff: f32,
    pub max_spa_f32_diff: f32,
}

/// Verify exact / matched outputs across `softmetric`, `syndrome`, and `aff3ct`
/// before any timing begins.
pub fn verify_all() -> VerificationReport {
    let sizes = [64usize, 1024, 4096];
    let q8 = UniformQuantizer::<i8>::default();
    let q16 = UniformQuantizer::<i16>::new(8.0);

    for &len in &sizes {
        let llrs = make_quant_llrs(len, 17);

        let mut sm_i8 = vec![0i8; len];
        let mut sy_i8 = vec![0i8; len];
        q8.quantize_into(&llrs, &mut sm_i8);
        syndrome::quantize::quantize_llr(&llrs, &mut sy_i8, 4.0);
        assert_eq!(sm_i8, sy_i8, "i8 quantize mismatch at len={len}");

        let mut sm_i16 = vec![0i16; len];
        let mut sy_i16 = vec![0i16; len];
        q16.quantize_into(&llrs, &mut sm_i16);
        syndrome::quantize::quantize_llr_i16(&llrs, &mut sy_i16, 8.0);
        assert_eq!(sm_i16, sy_i16, "i16 quantize mismatch at len={len}");
    }

    let degrees = [6usize, 24, 64];
    let mut max_nms_diff = 0.0f32;
    let mut max_spa_diff = 0.0f32;

    for &deg in &degrees {
        let init_i8 = make_i8_messages(deg, 11);
        let mut sm_i8 = init_i8.clone();
        let mut af_i8 = init_i8;
        ops::min_sum_extrinsic(&mut sm_i8, 1.0, 1.0);
        aff3ct_oms_i8(&mut af_i8, 1);
        assert_eq!(sm_i8, af_i8, "OMS i8 mismatch at deg={deg}");

        let init_f32 = make_f32_check_llrs(deg, 7);
        let mut sm_nms = init_f32.clone();
        let mut af_nms = init_f32.clone();
        ops::min_sum_extrinsic(&mut sm_nms, 0.75, 0.0);
        aff3ct_nms_f32(&mut af_nms, 0.75);
        for (idx, (&a, &b)) in sm_nms.iter().zip(af_nms.iter()).enumerate() {
            let diff = (a - b).abs();
            max_nms_diff = max_nms_diff.max(diff);
            assert!(
                diff <= 1.0e-6,
                "NMS f32 mismatch at deg={deg} idx={idx}: {a} vs {b}"
            );
        }

        let mut sm_spa = init_f32.clone();
        let mut af_spa = init_f32;
        let mut scratch = vec![0.0f64; deg];
        let mut spa_state = Aff3ctSpa::new(deg);
        ops::sum_product_extrinsic_with_scratch(&mut sm_spa, &mut scratch);
        spa_state.update_in_place(&mut af_spa);
        for (idx, (&a, &b)) in sm_spa.iter().zip(af_spa.iter()).enumerate() {
            let diff = (a - b).abs();
            max_spa_diff = max_spa_diff.max(diff);
            assert!(
                diff <= 1.0e-5,
                "SPA f32 mismatch at deg={deg} idx={idx}: {a} vs {b}"
            );
        }
    }

    VerificationReport {
        quant_sizes_verified: sizes.to_vec(),
        check_degrees_verified: degrees.to_vec(),
        max_nms_f32_diff: max_nms_diff,
        max_spa_f32_diff: max_spa_diff,
    }
}
