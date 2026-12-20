//! Safe `#[archmage::attune(wrap, import_intrinsics)]` AArch64 NEON kernels.

use super::scalar::{self, adjusted_i8_mag, i8_check_state, write_i8_from_state};
use archmage::NeonToken;
use core::arch::aarch64::{int8x16_t, uint8x16_t};

const LANES_16: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[inline]
#[archmage::attune(neon, import_intrinsics)]
fn canon_i8_neon(x: int8x16_t) -> (int8x16_t, uint8x16_t, uint8x16_t) {
    let pinf = vdupq_n_s8(127);
    let ninf = vdupq_n_s8(-127);
    let lo = vdupq_n_s8(-63);
    let hi = vdupq_n_s8(63);
    let is_p = vceqq_s8(x, pinf);
    let is_n = vceqq_s8(x, ninf);
    let fin = vmaxq_s8(lo, vminq_s8(hi, x));
    (fin, is_p, is_n)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_neon(_token: NeonToken, values: &mut [i8]) {
    let pinf = vdupq_n_s8(127);
    let ninf = vdupq_n_s8(-127);
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        let (fin, is_p, is_n) = canon_i8_neon(vld1q_s8(&*chunk));
        let res = vbslq_s8(is_n, ninf, vbslq_s8(is_p, pinf, fin));
        vst1q_s8(chunk, res);
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_neon(_token: NeonToken, dst: &mut [i8], src: &[i8]) {
    let pinf = vdupq_n_s8(127);
    let ninf = vdupq_n_s8(-127);
    let lo = vdupq_n_s8(-63);
    let hi = vdupq_n_s8(63);
    let zero = vdupq_n_s8(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_neon(vld1q_s8(&*dc));
        let (sf, sp, sn) = canon_i8_neon(vld1q_s8(sc));
        let sum = vmaxq_s8(lo, vminq_s8(hi, vqaddq_s8(df, sf)));
        let has_p = vorrq_u8(dp, sp);
        let has_n = vorrq_u8(dn, sn);
        let cancel = vandq_u8(has_p, has_n);
        let res = vbslq_s8(has_n, ninf, vbslq_s8(has_p, pinf, sum));
        let res = vbslq_s8(cancel, zero, res);
        vst1q_s8(dc, res);
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_neon(_token: NeonToken, dst: &mut [i8], src: &[i8]) {
    let pinf = vdupq_n_s8(127);
    let ninf = vdupq_n_s8(-127);
    let lo = vdupq_n_s8(-63);
    let hi = vdupq_n_s8(63);
    let zero = vdupq_n_s8(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_neon(vld1q_s8(&*dc));
        let (sf, sp, sn) = canon_i8_neon(vld1q_s8(sc));
        let diff = vmaxq_s8(lo, vminq_s8(hi, vqsubq_s8(df, sf)));
        let has_p = vorrq_u8(dp, sn);
        let has_n = vorrq_u8(dn, sp);
        let cancel = vandq_u8(has_p, has_n);
        let res = vbslq_s8(has_n, ninf, vbslq_s8(has_p, pinf, diff));
        let res = vbslq_s8(cancel, zero, res);
        vst1q_s8(dc, res);
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i16_neon(_token: NeonToken, dst: &mut [i16], src: &[i16]) {
    let pinf = vdupq_n_s16(32_767);
    let ninf = vdupq_n_s16(-32_767);
    let lo = vdupq_n_s16(-16_383);
    let hi = vdupq_n_s16(16_383);
    let zero = vdupq_n_s16(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = vld1q_s16(&*dc);
        let sv = vld1q_s16(sc);
        let dp = vceqq_s16(dv, pinf);
        let dn = vceqq_s16(dv, ninf);
        let sp = vceqq_s16(sv, pinf);
        let sn = vceqq_s16(sv, ninf);
        let df = vmaxq_s16(lo, vminq_s16(hi, dv));
        let sf = vmaxq_s16(lo, vminq_s16(hi, sv));
        let sum = vmaxq_s16(lo, vminq_s16(hi, vqaddq_s16(df, sf)));
        let has_p = vorrq_u16(dp, sp);
        let has_n = vorrq_u16(dn, sn);
        let cancel = vandq_u16(has_p, has_n);
        let res = vbslq_s16(has_n, ninf, vbslq_s16(has_p, pinf, sum));
        vst1q_s16(dc, vbslq_s16(cancel, zero, res));
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i16_neon(_token: NeonToken, dst: &mut [i16], src: &[i16]) {
    let pinf = vdupq_n_s16(32_767);
    let ninf = vdupq_n_s16(-32_767);
    let lo = vdupq_n_s16(-16_383);
    let hi = vdupq_n_s16(16_383);
    let zero = vdupq_n_s16(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = vld1q_s16(&*dc);
        let sv = vld1q_s16(sc);
        let dp = vceqq_s16(dv, pinf);
        let dn = vceqq_s16(dv, ninf);
        let sp = vceqq_s16(sv, pinf);
        let sn = vceqq_s16(sv, ninf);
        let df = vmaxq_s16(lo, vminq_s16(hi, dv));
        let sf = vmaxq_s16(lo, vminq_s16(hi, sv));
        let diff = vmaxq_s16(lo, vminq_s16(hi, vqsubq_s16(df, sf)));
        let has_p = vorrq_u16(dp, sn);
        let has_n = vorrq_u16(dn, sp);
        let cancel = vandq_u16(has_p, has_n);
        let res = vbslq_s16(has_n, ninf, vbslq_s16(has_p, pinf, diff));
        vst1q_s16(dc, vbslq_s16(cancel, zero, res));
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i8_neon(_token: NeonToken, values: &[i8]) -> bool {
    let pinf = vdupq_n_s8(127);
    let ninf = vdupq_n_s8(-127);
    let (chunks, rest) = values.as_chunks::<16>();
    for chunk in chunks {
        let v = vld1q_s8(chunk);
        let s = vorrq_u8(vceqq_s8(v, pinf), vceqq_s8(v, ninf));
        if vmaxvq_u8(s) != 0 {
            return false;
        }
    }
    scalar::all_finite(rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i8_neon(_token: NeonToken, values: &[i8], bits: &mut [u8]) {
    let zero = vdupq_n_s8(0);
    let one = vdupq_n_u8(1);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let res = vandq_u8(vcltq_s8(vld1q_s8(vc), zero), one);
        vst1q_u8(bc, res);
    }
    scalar::hard_into(v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_neon(_token: NeonToken, values: &[i8], out: &mut [i8]) {
    let pinf = vdupq_n_s8(127);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_neon(vld1q_s8(vc));
        let abs = vabsq_s8(fin);
        let res = vbslq_s8(vorrq_u8(is_p, is_n), pinf, abs);
        vst1q_s8(oc, res);
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_neon(
    _token: NeonToken,
    messages: &mut [i8],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i8(messages, normalization, offset);
        return;
    }
    let state = i8_check_state(messages);
    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let m1_vec = vdupq_n_s8(m1);
    let m2_vec = vdupq_n_s8(m2);
    let zero = vdupq_n_s8(0);
    let uzero = vdupq_n_u8(0);
    let parity = vdupq_n_u8(if state.negative_parity { u8::MAX } else { 0 });
    let lanes = vld1q_s8(&LANES_16);
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    let tail_start = chunks.len() * 16;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = chunk_idx * 16;
        let input = vld1q_s8(&*chunk);
        let out_sign = veorq_u8(vcltq_s8(input, zero), parity);
        let argmin = if (pos..pos + 16).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            vceqq_s8(lanes, vdupq_n_s8(rel))
        } else {
            uzero
        };
        let mags = vbslq_s8(argmin, m2_vec, m1_vec);
        let signed = vsubq_u8(veorq_u8(vreinterpretq_u8_s8(mags), out_sign), out_sign);
        vst1q_s8(chunk, vreinterpretq_s8_u8(signed));
    }
    write_i8_from_state(rest, tail_start, state, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_neon(_token: NeonToken, values: &mut [f32]) {
    let len = values.len();
    debug_assert!(len != 0 && len.is_power_of_two());
    let mut half = 1usize;
    while half < len && half < 4 {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                let a = *l;
                let b = *r;
                *l = a + b;
                *r = a - b;
            }
        }
        half *= 2;
    }
    while half < len {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            let (l_chunks, _) = left.as_chunks_mut::<4>();
            let (r_chunks, _) = right.as_chunks_mut::<4>();
            for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                let a = vld1q_f32(&*lc);
                let b = vld1q_f32(&*rc);
                vst1q_f32(lc, vaddq_f32(a, b));
                vst1q_f32(rc, vsubq_f32(a, b));
            }
        }
        half *= 2;
    }
}
