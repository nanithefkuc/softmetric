//! Safe `#[archmage::attune(wrap, import_intrinsics)]` x86-64 kernels (`V4`, `V3`, `V2`, `V1`).
//!
//! Every entry operates on typed slice chunks (`as_chunks` / `as_chunks_mut`)
//! using reference-based unaligned loads/stores, with exact scalar tails and
//! bit-exact behavior across all noncanonical encodings and sentinel lanes.

use super::scalar::{
    self, I8CheckState, I16CheckState, adjusted_f32_mag, adjusted_i8_mag, adjusted_i16_mag,
    i8_check_state,
};
use crate::llr::Llr;
use crate::math;
use archmage::{X64V1Token, X64V2Token, X64V3Token};
use core::arch::x86_64::{__m128, __m128d, __m128i, __m256, __m256d, __m256i};

#[cfg(feature = "simd512")]
use archmage::X64V4Token;
#[cfg(feature = "simd512")]
use core::arch::x86_64::{__m512, __m512d, __m512i, __mmask64};

const LANES_I16_8: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

const F32_MAX_VAL: f32 = <f32 as Llr>::MAX;
const F32_ABS_MASK: f32 = f32::from_bits(0x7FFF_FFFF);
const F32_NEG_ZERO: f32 = f32::from_bits(0x8000_0000);
const F64_NEG_ZERO: f64 = f64::from_bits(0x8000_0000_0000_0000);
const F64_INT_MAGIC: f64 = f64::from_bits(0x4338_0000_0000_0000);
const F64_INT_MAGIC_BITS: i64 = 0x4338_0000_0000_0000_u64 as i64;

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn i8_int_offset(normalization: f32, offset: f32) -> Option<i8> {
    if normalization == 1.0 && offset.trunc() == offset {
        Some(if offset >= 63.0 { 63 } else { offset as i8 })
    } else {
        None
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn i16_int_offset(normalization: f32, offset: f32) -> Option<i16> {
    if normalization == 1.0 && offset.trunc() == offset {
        Some(if offset >= 16_383.0 {
            16_383
        } else {
            offset as i16
        })
    } else {
        None
    }
}

/// Lookup table mapping a 4-bit comparison mask (`movemask_ps`) to four 0/1 bytes.
const MASK4_TO_BYTES: [[u8; 4]; 16] = {
    let mut tbl = [[0u8; 4]; 16];
    let mut m = 0usize;
    while m < 16 {
        tbl[m] = [
            (m & 1) as u8,
            ((m >> 1) & 1) as u8,
            ((m >> 2) & 1) as u8,
            ((m >> 3) & 1) as u8,
        ];
        m += 1;
    }
    tbl
};

// ============================================================================
// V1 (SSE2-only) helpers & kernels
// ============================================================================

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn select_sse2(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn clamp_i8_sse2(x: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
    let gt = _mm_cmpgt_epi8(x, hi);
    let upper = select_sse2(gt, hi, x);
    let lt = _mm_cmpgt_epi8(lo, upper);
    select_sse2(lt, lo, upper)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn canon_i8_sse2(x: __m128i) -> (__m128i, __m128i, __m128i) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let is_p = _mm_cmpeq_epi8(x, pinf);
    let is_n = _mm_cmpeq_epi8(x, ninf);
    let fin = clamp_i8_sse2(x, lo, hi);
    (fin, is_p, is_n)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_v1(_token: X64V1Token, values: &mut [i8]) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = _mm_loadu_si128(&*chunk);
        let (fin, is_p, is_n) = canon_i8_sse2(v);
        let res = select_sse2(is_p, pinf, fin);
        let res = select_sse2(is_n, ninf, res);
        _mm_storeu_si128(chunk, res);
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i16_v1(_token: X64V1Token, values: &mut [i16]) {
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let (chunks, rest) = values.as_chunks_mut::<8>();
    for chunk in chunks {
        let v = _mm_loadu_si128(&*chunk);
        let is_p = _mm_cmpeq_epi16(v, pinf);
        let is_n = _mm_cmpeq_epi16(v, ninf);
        let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
        let res = select_sse2(is_p, pinf, fin);
        let res = select_sse2(is_n, ninf, res);
        _mm_storeu_si128(chunk, res);
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_v1(_token: X64V1Token, dst: &mut [i8], src: &[i8]) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_sse2(_mm_loadu_si128(&*dc));
        let (sf, sp, sn) = canon_i8_sse2(_mm_loadu_si128(sc));
        let sum = clamp_i8_sse2(_mm_adds_epi8(df, sf), lo, hi);
        let has_p = _mm_or_si128(dp, sp);
        let has_n = _mm_or_si128(dn, sn);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = select_sse2(has_p, pinf, sum);
        let res = select_sse2(has_n, ninf, res);
        let res = _mm_andnot_si128(cancel, res);
        _mm_storeu_si128(dc, res);
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_v1(_token: X64V1Token, dst: &mut [i8], src: &[i8]) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_sse2(_mm_loadu_si128(&*dc));
        let (sf, sp, sn) = canon_i8_sse2(_mm_loadu_si128(sc));
        let nsf = _mm_sub_epi8(zero, sf);
        let diff = clamp_i8_sse2(_mm_adds_epi8(df, nsf), lo, hi);
        let has_p = _mm_or_si128(dp, sn);
        let has_n = _mm_or_si128(dn, sp);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = select_sse2(has_p, pinf, diff);
        let res = select_sse2(has_n, ninf, res);
        let res = _mm_andnot_si128(cancel, res);
        _mm_storeu_si128(dc, res);
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i16_v1(_token: X64V1Token, dst: &mut [i16], src: &[i16]) {
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm_loadu_si128(&*dc);
        let sv = _mm_loadu_si128(sc);
        let dp = _mm_cmpeq_epi16(dv, pinf);
        let dn = _mm_cmpeq_epi16(dv, ninf);
        let sp = _mm_cmpeq_epi16(sv, pinf);
        let sn = _mm_cmpeq_epi16(sv, ninf);
        let df = _mm_max_epi16(lo, _mm_min_epi16(hi, dv));
        let sf = _mm_max_epi16(lo, _mm_min_epi16(hi, sv));
        let sum = _mm_max_epi16(lo, _mm_min_epi16(hi, _mm_adds_epi16(df, sf)));
        let has_p = _mm_or_si128(dp, sp);
        let has_n = _mm_or_si128(dn, sn);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = select_sse2(has_p, pinf, sum);
        let res = select_sse2(has_n, ninf, res);
        let res = _mm_andnot_si128(cancel, res);
        _mm_storeu_si128(dc, res);
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i16_v1(_token: X64V1Token, dst: &mut [i16], src: &[i16]) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm_loadu_si128(&*dc);
        let sv = _mm_loadu_si128(sc);
        let dp = _mm_cmpeq_epi16(dv, pinf);
        let dn = _mm_cmpeq_epi16(dv, ninf);
        let sp = _mm_cmpeq_epi16(sv, pinf);
        let sn = _mm_cmpeq_epi16(sv, ninf);
        let df = _mm_max_epi16(lo, _mm_min_epi16(hi, dv));
        let sf = _mm_max_epi16(lo, _mm_min_epi16(hi, sv));
        let nsf = _mm_sub_epi16(zero, sf);
        let diff = _mm_max_epi16(lo, _mm_min_epi16(hi, _mm_adds_epi16(df, nsf)));
        let has_p = _mm_or_si128(dp, sn);
        let has_n = _mm_or_si128(dn, sp);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = select_sse2(has_p, pinf, diff);
        let res = select_sse2(has_n, ninf, res);
        let res = _mm_andnot_si128(cancel, res);
        _mm_storeu_si128(dc, res);
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i8_v1(_token: X64V1Token, values: &[i8]) -> bool {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks::<16>();
    for chunk in chunks {
        let v = _mm_loadu_si128(chunk);
        let s = _mm_or_si128(_mm_cmpeq_epi8(v, pinf), _mm_cmpeq_epi8(v, ninf));
        if _mm_movemask_epi8(s) != 0 {
            return false;
        }
    }
    scalar::all_finite(rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i16_v1(_token: X64V1Token, values: &[i16]) -> bool {
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let (chunks, rest) = values.as_chunks::<8>();
    for chunk in chunks {
        let v = _mm_loadu_si128(chunk);
        let s = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
        if _mm_movemask_epi8(s) != 0 {
            return false;
        }
    }
    scalar::all_finite(rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i8_v1(_token: X64V1Token, values: &[i8], bits: &mut [u8]) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi8(1);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let res = _mm_and_si128(_mm_cmpgt_epi8(zero, v), one);
        _mm_storeu_si128(bc, res);
    }
    scalar::hard_into(v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i16_v1(_token: X64V1Token, values: &[i16], bits: &mut [u8]) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi16(1);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let (lo, _) = vc.as_chunks::<8>();
        let v0 = _mm_loadu_si128(&lo[0]);
        let v1 = _mm_loadu_si128(&lo[1]);
        let m0 = _mm_and_si128(_mm_cmpgt_epi16(zero, v0), one);
        let m1 = _mm_and_si128(_mm_cmpgt_epi16(zero, v1), one);
        _mm_storeu_si128(bc, _mm_packs_epi16(m0, m1));
    }
    scalar::hard_into(v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_f32_v1(_token: X64V1Token, values: &[f32], bits: &mut [u8]) {
    let zero = _mm_setzero_ps();
    let (v_chunks, v_rest) = values.as_chunks::<4>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_ps(vc);
        let lt = _mm_cmplt_ps(v, zero);
        let mask = (_mm_movemask_ps(lt) as usize) & 0xF;
        *bc = MASK4_TO_BYTES[mask];
    }
    scalar::hard_into(v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_v1(_token: X64V1Token, values: &[i8], out: &mut [i8]) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi8(127);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_sse2(_mm_loadu_si128(vc));
        let is_neg = _mm_cmpgt_epi8(zero, fin);
        let abs = select_sse2(is_neg, _mm_sub_epi8(zero, fin), fin);
        let res = select_sse2(_mm_or_si128(is_p, is_n), pinf, abs);
        _mm_storeu_si128(oc, res);
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i16_v1(_token: X64V1Token, values: &[i16], out: &mut [i16]) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let (v_chunks, v_rest) = values.as_chunks::<8>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<8>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let v = _mm_loadu_si128(vc);
        let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
        let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
        let abs = _mm_max_epi16(fin, _mm_sub_epi16(zero, fin));
        _mm_storeu_si128(oc, select_sse2(is_inf, pinf, abs));
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_v1(
    _token: X64V1Token,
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
    let m1_vec = _mm_set1_epi8(m1);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let min_was_neg = messages[state.min_index] < 0;
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    for chunk in chunks.iter_mut() {
        let input = _mm_loadu_si128(&*chunk);
        let neg = _mm_cmpgt_epi8(zero, input);
        let out_sign = _mm_xor_si128(neg, parity);
        let signed = _mm_sub_epi8(_mm_xor_si128(m1_vec, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    for out in rest.iter_mut() {
        let neg = state.negative_parity ^ (*out < 0);
        *out = if neg { -m1 } else { m1 };
    }
    messages[state.min_index] = if state.negative_parity ^ min_was_neg {
        -m2
    } else {
        m2
    };
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn select_ps_sse2(mask: __m128, a: __m128, b: __m128) -> __m128 {
    _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b))
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn select_pd_sse2(mask: __m128d, a: __m128d, b: __m128d) -> __m128d {
    _mm_or_pd(_mm_and_pd(mask, a), _mm_andnot_pd(mask, b))
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn canon_f32_v1(v: __m128) -> __m128 {
    let zero = _mm_setzero_ps();
    let max_v = _mm_set1_ps(F32_MAX_VAL);
    let min_v = _mm_set1_ps(-F32_MAX_VAL);
    let pinf = _mm_set1_ps(f32::INFINITY);
    let abs_mask = _mm_set1_ps(F32_ABS_MASK);
    let is_nan = _mm_cmpunord_ps(v, v);
    let is_zero = _mm_cmpeq_ps(v, zero);
    let is_inf = _mm_cmpeq_ps(_mm_and_ps(v, abs_mask), pinf);
    let clamped = _mm_max_ps(_mm_min_ps(v, max_v), min_v);
    let with_inf = select_ps_sse2(is_inf, v, clamped);
    _mm_andnot_ps(_mm_or_ps(is_nan, is_zero), with_inf)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn canon_abs_f32_v1(v: __m128) -> __m128 {
    let max_v = _mm_set1_ps(F32_MAX_VAL);
    let pinf = _mm_set1_ps(f32::INFINITY);
    let abs_mask = _mm_set1_ps(F32_ABS_MASK);
    let is_nan = _mm_cmpunord_ps(v, v);
    let abs_v = _mm_and_ps(v, abs_mask);
    let is_inf = _mm_cmpeq_ps(abs_v, pinf);
    let clamped = _mm_min_ps(abs_v, max_v);
    _mm_andnot_ps(is_nan, select_ps_sse2(is_inf, pinf, clamped))
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_f32_v1(_token: X64V1Token, values: &mut [f32]) {
    let (chunks, rest) = values.as_chunks_mut::<4>();
    for chunk in chunks {
        _mm_storeu_ps(chunk, canon_f32_v1(_mm_loadu_ps(&*chunk)));
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_f32_v1(_token: X64V1Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm_set1_ps(f32::INFINITY);
    let ninf = _mm_set1_ps(f32::NEG_INFINITY);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let (s_chunks, s_rest) = src.as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v1(_mm_loadu_ps(&*dc));
        let b = canon_f32_v1(_mm_loadu_ps(sc));
        let sum = canon_f32_v1(_mm_add_ps(a, b));
        let has_p = _mm_or_ps(_mm_cmpeq_ps(a, pinf), _mm_cmpeq_ps(b, pinf));
        let has_n = _mm_or_ps(_mm_cmpeq_ps(a, ninf), _mm_cmpeq_ps(b, ninf));
        let cancel = _mm_and_ps(has_p, has_n);
        let res = select_ps_sse2(has_p, pinf, sum);
        let res = select_ps_sse2(has_n, ninf, res);
        _mm_storeu_ps(dc, _mm_andnot_ps(cancel, res));
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_f32_v1(_token: X64V1Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm_set1_ps(f32::INFINITY);
    let ninf = _mm_set1_ps(f32::NEG_INFINITY);
    let neg_zero = _mm_set1_ps(F32_NEG_ZERO);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let (s_chunks, s_rest) = src.as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v1(_mm_loadu_ps(&*dc));
        let b = canon_f32_v1(_mm_loadu_ps(sc));
        let sum = canon_f32_v1(_mm_add_ps(a, _mm_xor_ps(b, neg_zero)));
        let has_p = _mm_or_ps(_mm_cmpeq_ps(a, pinf), _mm_cmpeq_ps(b, ninf));
        let has_n = _mm_or_ps(_mm_cmpeq_ps(a, ninf), _mm_cmpeq_ps(b, pinf));
        let cancel = _mm_and_ps(has_p, has_n);
        let res = select_ps_sse2(has_p, pinf, sum);
        let res = select_ps_sse2(has_n, ninf, res);
        _mm_storeu_ps(dc, _mm_andnot_ps(cancel, res));
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_f32_v1(_token: X64V1Token, values: &[f32]) -> bool {
    let pinf = _mm_set1_ps(f32::INFINITY);
    let abs_mask = _mm_set1_ps(F32_ABS_MASK);
    let (chunks, rest) = values.as_chunks::<4>();
    for chunk in chunks {
        let abs_v = _mm_and_ps(_mm_loadu_ps(chunk), abs_mask);
        if _mm_movemask_ps(_mm_cmplt_ps(abs_v, pinf)) != 0xF {
            return false;
        }
    }
    scalar::all_finite_f32(rest)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn find_first_zero_f32_v1_inner(values: &[f32]) -> Option<usize> {
    let zero = _mm_setzero_ps();
    let (chunks, rest) = values.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let mask = _mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(chunk), zero));
        if mask != 0 {
            return Some(idx * 4 + mask.trailing_zeros() as usize);
        }
    }
    scalar::find_first_zero_f32(rest).map(|rel| chunks.len() * 4 + rel)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn find_first_zero_f32_v1(_token: X64V1Token, values: &[f32]) -> Option<usize> {
    find_first_zero_f32_v1_inner(values)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn argmax_zero_rows_f32_v1<T, F: Fn(usize) -> T>(
    _token: X64V1Token,
    values: &[f32],
    order: usize,
    out: &mut [T],
    convert: F,
) {
    for (row, dst) in values.chunks_exact(order).zip(out.iter_mut()) {
        let best = find_first_zero_f32_v1_inner(row)
            .expect("validated normalized q-ary row contains exact 0.0 maximum");
        *dst = convert(best);
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_f32_v1(_token: X64V1Token, values: &[f32], out: &mut [f32]) {
    let (v_chunks, v_rest) = values.as_chunks::<4>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<4>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        _mm_storeu_ps(oc, canon_abs_f32_v1(_mm_loadu_ps(vc)));
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[inline]
fn update_min2_f32_slice(
    mags: &[f32],
    base_idx: usize,
    min1: &mut f32,
    min2: &mut f32,
    min_index: &mut usize,
) {
    for (rel, &mag) in mags.iter().enumerate() {
        if mag < *min1 {
            *min2 = *min1;
            *min1 = mag;
            *min_index = base_idx + rel;
        } else if mag < *min2 {
            *min2 = mag;
        }
    }
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn min_sum_f32_v1_state(
    messages: &[f32],
    base_offset: usize,
    min1: &mut f32,
    min2: &mut f32,
    min_index: &mut usize,
    parity_bits: &mut u32,
) {
    let zero = _mm_setzero_ps();
    let mut vmin2 = _mm_set1_ps(*min2);
    let (chunks, tail) = messages.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let v = _mm_loadu_ps(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            *parity_bits ^= _mm_movemask_ps(_mm_cmplt_ps(v, zero)) as u32;
        }
        let mag = canon_abs_f32_v1(v);
        if _mm_movemask_ps(_mm_cmplt_ps(mag, vmin2)) != 0 {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(&mut tmp, mag);
            update_min2_f32_slice(&tmp, base_offset + idx * 4, min1, min2, min_index);
            vmin2 = _mm_set1_ps(*min2);
        }
    }
    let tail_base = base_offset + chunks.len() * 4;
    for (rel, &raw) in tail.iter().enumerate() {
        let (is_neg, mag) = scalar::f32_canon_sign_mag(raw);
        *parity_bits ^= u32::from(is_neg);
        if mag < *min1 {
            *min2 = *min1;
            *min1 = mag;
            *min_index = tail_base + rel;
        } else if mag < *min2 {
            *min2 = mag;
        }
    }
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn write_f32_v1(messages: &mut [f32], m1_pos: f32, m1_neg: f32, negative_parity: bool) {
    let zero = _mm_setzero_ps();
    let m1_pos_v = _mm_set1_ps(m1_pos);
    let m1_neg_v = _mm_set1_ps(m1_neg);
    let parity = _mm_castsi128_ps(_mm_set1_epi32(if negative_parity { -1 } else { 0 }));
    let (chunks, tail) = messages.as_chunks_mut::<4>();
    for chunk in chunks.iter_mut() {
        let v = _mm_loadu_ps(&*chunk);
        let out_neg = _mm_xor_ps(_mm_cmplt_ps(v, zero), parity);
        _mm_storeu_ps(chunk, select_ps_sse2(out_neg, m1_neg_v, m1_pos_v));
    }
    for out in tail.iter_mut() {
        *out = if negative_parity ^ (*out < 0.0) {
            m1_neg
        } else {
            m1_pos
        };
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_f32_v1(
    _token: X64V1Token,
    messages: &mut [f32],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_f32(messages, normalization, offset);
        return;
    }
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut min_index = 0usize;
    let mut parity_bits = 0u32;
    min_sum_f32_v1_state(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut parity_bits,
    );
    let negative_parity = (parity_bits.count_ones() & 1) != 0;
    let m1 = adjusted_f32_mag(min1, normalization, offset);
    let m2 = adjusted_f32_mag(min2, normalization, offset);
    let m1_pos = if m1.is_infinite() { f32::INFINITY } else { m1 };
    let m1_neg = if m1 == 0.0 { 0.0 } else { -m1 };
    let min_was_neg = messages[min_index] < 0.0;
    write_f32_v1(messages, m1_pos, m1_neg, negative_parity);
    messages[min_index] = if negative_parity ^ min_was_neg {
        if m2 == 0.0 { 0.0 } else { -m2 }
    } else if m2.is_infinite() {
        f32::INFINITY
    } else {
        m2
    };
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn finish_quant_2f64_to_i32_v1(raw: __m128d, signed: __m128d, bound: f64, inf_i32: i32) -> __m128i {
    let neg_bound = _mm_set1_pd(-bound);
    let pos_bound = _mm_set1_pd(bound);
    let half = _mm_set1_pd(0.5);
    let sign_mask = _mm_set1_pd(F64_NEG_ZERO);
    let pinf = _mm_set1_pd(f64::INFINITY);
    let ninf = _mm_set1_pd(f64::NEG_INFINITY);
    let zero_i = _mm_setzero_si128();
    let pinf_i = _mm_set1_epi32(inf_i32);
    let ninf_i = _mm_set1_epi32(-inf_i32);

    let clamped = _mm_max_pd(_mm_min_pd(signed, pos_bound), neg_bound);
    let as_f32 = _mm_cvtpd_ps(clamped);
    let rounded_in = _mm_cvtps_pd(as_f32);
    let bias = _mm_or_pd(half, _mm_and_pd(sign_mask, rounded_in));
    let mut ints = _mm_cvttpd_epi32(_mm_add_pd(rounded_in, bias));

    let is_nan = _mm_castpd_si128(_mm_cmpunord_pd(raw, raw));
    let is_p = _mm_castpd_si128(_mm_cmpeq_pd(raw, pinf));
    let is_n = _mm_castpd_si128(_mm_cmpeq_pd(raw, ninf));
    // Pack two 64-bit masks from lanes 0 and 1 into low two 32-bit lanes.
    let m_nan = _mm_shuffle_epi32::<0b00_00_10_00>(is_nan);
    let m_p = _mm_shuffle_epi32::<0b00_00_10_00>(is_p);
    let m_n = _mm_shuffle_epi32::<0b00_00_10_00>(is_n);
    ints = select_sse2(m_nan, zero_i, ints);
    ints = select_sse2(m_p, pinf_i, ints);
    select_sse2(m_n, ninf_i, ints)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn quant_uniform_4f32_to_i32_v1(v: __m128, scale: __m128d, bound: f64, inf_i32: i32) -> __m128i {
    let lo = _mm_cvtps_pd(v);
    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
    let ilo = finish_quant_2f64_to_i32_v1(lo, _mm_mul_pd(lo, scale), bound, inf_i32);
    let ihi = finish_quant_2f64_to_i32_v1(hi, _mm_mul_pd(hi, scale), bound, inf_i32);
    _mm_unpacklo_epi64(ilo, ihi)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn quant_quasi_2f64_to_i32_v1(
    raw: __m128d,
    scale: __m128d,
    threshold: __m128d,
    growth: __m128d,
    bound: f64,
    inf_i32: i32,
) -> __m128i {
    let zero = _mm_setzero_pd();
    let abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let sign_mask = _mm_set1_pd(F64_NEG_ZERO);
    let scaled = _mm_mul_pd(_mm_and_pd(raw, abs_mask), scale);
    let in_lin = _mm_cmple_pd(scaled, threshold);
    let high = _mm_add_pd(threshold, _mm_div_pd(_mm_sub_pd(scaled, threshold), growth));
    let mag = select_pd_sse2(in_lin, scaled, high);
    let is_neg = _mm_cmplt_pd(raw, zero);
    let signed = _mm_xor_pd(mag, _mm_and_pd(is_neg, sign_mask));
    finish_quant_2f64_to_i32_v1(raw, signed, bound, inf_i32)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn quant_quasi_4f32_to_i32_v1(
    v: __m128,
    scale: __m128d,
    threshold: __m128d,
    growth: __m128d,
    bound: f64,
    inf_i32: i32,
) -> __m128i {
    let lo = _mm_cvtps_pd(v);
    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
    let ilo = quant_quasi_2f64_to_i32_v1(lo, scale, threshold, growth, bound, inf_i32);
    let ihi = quant_quasi_2f64_to_i32_v1(hi, scale, threshold, growth, bound, inf_i32);
    _mm_unpacklo_epi64(ilo, ihi)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i8_v1(
    _token: X64V1Token,
    scale: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[0]), scale_pd, 63.0, 127);
        let i1 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[1]), scale_pd, 63.0, 127);
        let i2 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[2]), scale_pd, 63.0, 127);
        let i3 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[3]), scale_pd, 63.0, 127);
        let p0 = _mm_packs_epi32(i0, i1);
        let p1 = _mm_packs_epi32(i2, i3);
        _mm_storeu_si128(oc, _mm_packs_epi16(p0, p1));
    }
    scalar::uniform_quantize_i8(scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i16_v1(
    _token: X64V1Token,
    scale: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[0]), scale_pd, 16_383.0, 32_767);
        let i1 = quant_uniform_4f32_to_i32_v1(_mm_loadu_ps(&quads[1]), scale_pd, 16_383.0, 32_767);
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    scalar::uniform_quantize_i16(scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i8_v1(
    _token: X64V1Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let thr_pd = _mm_set1_pd(f64::from(threshold));
    let growth_pd = _mm_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[0]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i1 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[1]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i2 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[2]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i3 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[3]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        _mm_storeu_si128(
            oc,
            _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)),
        );
    }
    scalar::quasi_quantize_i8(scale, threshold, growth, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i16_v1(
    _token: X64V1Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let thr_pd = _mm_set1_pd(f64::from(threshold));
    let growth_pd = _mm_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[0]),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        let i1 = quant_quasi_4f32_to_i32_v1(
            _mm_loadu_ps(&quads[1]),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    scalar::quasi_quantize_i16(scale, threshold, growth, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i8_v1(
    _token: X64V1Token,
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi8(127);
    let int_off = i8_int_offset(normalization, offset);
    let mut col = 0usize;
    while col + 16 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<16>().expect("col + 16 <= lanes");
            let v = _mm_loadu_si128(chunk);
            parity = _mm_xor_si128(parity, _mm_cmpgt_epi8(zero, v));
            let (fin, is_p, is_n) = canon_i8_sse2(v);
            let is_neg = _mm_cmpgt_epi8(zero, fin);
            let abs = select_sse2(is_neg, _mm_sub_epi8(zero, fin), fin);
            let mag = select_sse2(_mm_or_si128(is_p, is_n), pinf, abs);
            let lt1 = _mm_cmpgt_epi8(min1, mag);
            let lt2 = _mm_cmpgt_epi8(min2, mag);
            min2 = select_sse2(lt1, min1, select_sse2(lt2, mag, min2));
            min1 = select_sse2(lt1, mag, min1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm_set1_epi8(off);
            let sub1 = _mm_sub_epi8(min1, off_v);
            let sub2 = _mm_sub_epi8(min2, off_v);
            let adj1 = select_sse2(_mm_cmpgt_epi8(sub1, zero), sub1, zero);
            let adj2 = select_sse2(_mm_cmpgt_epi8(sub2, zero), sub2, zero);
            (
                select_sse2(_mm_cmpeq_epi8(min1, pinf), pinf, adj1),
                select_sse2(_mm_cmpeq_epi8(min2, pinf), pinf, adj2),
            )
        } else {
            let mut a1 = [0i8; 16];
            let mut a2 = [0i8; 16];
            _mm_storeu_si128(&mut a1, min1);
            _mm_storeu_si128(&mut a2, min2);
            for k in 0..16 {
                #[allow(clippy::cast_sign_loss)]
                {
                    a1[k] = adjusted_i8_mag(a1[k] as u8, normalization, offset);
                    a2[k] = adjusted_i8_mag(a2[k] as u8, normalization, offset);
                }
            }
            (_mm_loadu_si128(&a1), _mm_loadu_si128(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<16>()
                .expect("col + 16 <= lanes");
            let v = _mm_loadu_si128(&*chunk);
            let (fin, is_p, is_n) = canon_i8_sse2(v);
            let is_neg = _mm_cmpgt_epi8(zero, fin);
            let abs = select_sse2(is_neg, _mm_sub_epi8(zero, fin), fin);
            let mag = select_sse2(_mm_or_si128(is_p, is_n), pinf, abs);
            let out_mag = select_sse2(_mm_cmpeq_epi8(mag, min1), m2, m1);
            let out_sign = _mm_xor_si128(_mm_cmpgt_epi8(zero, v), parity);
            let signed = _mm_sub_epi8(_mm_xor_si128(out_mag, out_sign), out_sign);
            _mm_storeu_si128(chunk, signed);
        }
        col += 16;
    }
    scalar::min_sum_striped_i8_range(messages, degree, lanes, col, lanes, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i16_v1(
    _token: X64V1Token,
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let int_off = i16_int_offset(normalization, offset);
    let mut col = 0usize;
    while col + 8 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<8>().expect("col + 8 <= lanes");
            let v = _mm_loadu_si128(chunk);
            parity = _mm_xor_si128(parity, _mm_cmpgt_epi16(zero, v));
            let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
            let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
            let mag = select_sse2(is_inf, pinf, _mm_max_epi16(fin, _mm_sub_epi16(zero, fin)));
            let lt1 = _mm_cmpgt_epi16(min1, mag);
            let lt2 = _mm_cmpgt_epi16(min2, mag);
            min2 = select_sse2(lt1, min1, select_sse2(lt2, mag, min2));
            min1 = select_sse2(lt1, mag, min1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm_set1_epi16(off);
            let adj1 = _mm_max_epi16(zero, _mm_sub_epi16(min1, off_v));
            let adj2 = _mm_max_epi16(zero, _mm_sub_epi16(min2, off_v));
            (
                select_sse2(_mm_cmpeq_epi16(min1, pinf), pinf, adj1),
                select_sse2(_mm_cmpeq_epi16(min2, pinf), pinf, adj2),
            )
        } else {
            let mut a1 = [0i16; 8];
            let mut a2 = [0i16; 8];
            _mm_storeu_si128(&mut a1, min1);
            _mm_storeu_si128(&mut a2, min2);
            for k in 0..8 {
                a1[k] = adjusted_i16_mag(a1[k], normalization, offset);
                a2[k] = adjusted_i16_mag(a2[k], normalization, offset);
            }
            (_mm_loadu_si128(&a1), _mm_loadu_si128(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..].first_chunk_mut::<8>().expect("col + 8 <= lanes");
            let v = _mm_loadu_si128(&*chunk);
            let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
            let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
            let mag = select_sse2(is_inf, pinf, _mm_max_epi16(fin, _mm_sub_epi16(zero, fin)));
            let out_mag = select_sse2(_mm_cmpeq_epi16(mag, min1), m2, m1);
            let out_sign = _mm_xor_si128(_mm_cmpgt_epi16(zero, v), parity);
            let signed = _mm_sub_epi16(_mm_xor_si128(out_mag, out_sign), out_sign);
            _mm_storeu_si128(chunk, signed);
        }
        col += 8;
    }
    scalar::min_sum_striped_i16_range(messages, degree, lanes, col, lanes, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_f32_v1(
    _token: X64V1Token,
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm_setzero_ps();
    let pinf = _mm_set1_ps(f32::INFINITY);
    let neg_zero = _mm_set1_ps(F32_NEG_ZERO);
    let mut col = 0usize;
    while col + 4 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<4>().expect("col + 4 <= lanes");
            let v = _mm_loadu_ps(chunk);
            parity = _mm_xor_ps(parity, _mm_cmplt_ps(v, zero));
            let mag = canon_abs_f32_v1(v);
            let lt1 = _mm_cmplt_ps(mag, min1);
            let lt2 = _mm_cmplt_ps(mag, min2);
            min2 = select_ps_sse2(lt1, min1, select_ps_sse2(lt2, mag, min2));
            min1 = select_ps_sse2(lt1, mag, min1);
        }
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        _mm_storeu_ps(&mut a1, min1);
        _mm_storeu_ps(&mut a2, min2);
        for k in 0..4 {
            a1[k] = adjusted_f32_mag(a1[k], normalization, offset);
            a2[k] = adjusted_f32_mag(a2[k], normalization, offset);
        }
        let m1 = _mm_loadu_ps(&a1);
        let m2 = _mm_loadu_ps(&a2);
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..].first_chunk_mut::<4>().expect("col + 4 <= lanes");
            let v = _mm_loadu_ps(&*chunk);
            let mag = canon_abs_f32_v1(v);
            let out_mag = select_ps_sse2(_mm_cmpeq_ps(mag, min1), m2, m1);
            let out_sign = _mm_xor_ps(_mm_cmplt_ps(v, zero), parity);
            let signed = _mm_xor_ps(out_mag, _mm_and_ps(out_sign, neg_zero));
            let non_zero = _mm_andnot_ps(_mm_cmpeq_ps(out_mag, zero), signed);
            _mm_storeu_ps(chunk, non_zero);
        }
        col += 4;
    }
    scalar::min_sum_striped_f32_range(messages, degree, lanes, col, lanes, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_v1(_token: X64V1Token, values: &mut [f32]) {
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
                let a = _mm_loadu_ps(&*lc);
                let b = _mm_loadu_ps(&*rc);
                _mm_storeu_ps(lc, _mm_add_ps(a, b));
                _mm_storeu_ps(rc, _mm_sub_ps(a, b));
            }
        }
        half *= 2;
    }
}

// ============================================================================
// V2 (SSE4.2) kernels
// ============================================================================

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn canon_i8_v2(x: __m128i) -> (__m128i, __m128i, __m128i) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let is_p = _mm_cmpeq_epi8(x, pinf);
    let is_n = _mm_cmpeq_epi8(x, ninf);
    let fin = _mm_max_epi8(lo, _mm_min_epi8(hi, x));
    (fin, is_p, is_n)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_v2(_token: X64V2Token, values: &mut [i8]) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        let (fin, is_p, is_n) = canon_i8_v2(_mm_loadu_si128(&*chunk));
        let res = _mm_blendv_epi8(_mm_blendv_epi8(fin, pinf, is_p), ninf, is_n);
        _mm_storeu_si128(chunk, res);
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_v2(_token: X64V2Token, dst: &mut [i8], src: &[i8]) {
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v2(_mm_loadu_si128(&*dc));
        let (sf, sp, sn) = canon_i8_v2(_mm_loadu_si128(sc));
        let sum = _mm_max_epi8(lo, _mm_min_epi8(hi, _mm_adds_epi8(df, sf)));
        let has_p = _mm_or_si128(dp, sp);
        let has_n = _mm_or_si128(dn, sn);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = _mm_blendv_epi8(_mm_blendv_epi8(sum, pinf, has_p), ninf, has_n);
        _mm_storeu_si128(dc, _mm_andnot_si128(cancel, res));
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_v2(_token: X64V2Token, dst: &mut [i8], src: &[i8]) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi8(127);
    let ninf = _mm_set1_epi8(-127);
    let lo = _mm_set1_epi8(-63);
    let hi = _mm_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v2(_mm_loadu_si128(&*dc));
        let (sf, sp, sn) = canon_i8_v2(_mm_loadu_si128(sc));
        let diff = _mm_max_epi8(
            lo,
            _mm_min_epi8(hi, _mm_adds_epi8(df, _mm_sub_epi8(zero, sf))),
        );
        let has_p = _mm_or_si128(dp, sn);
        let has_n = _mm_or_si128(dn, sp);
        let cancel = _mm_and_si128(has_p, has_n);
        let res = _mm_blendv_epi8(_mm_blendv_epi8(diff, pinf, has_p), ninf, has_n);
        _mm_storeu_si128(dc, _mm_andnot_si128(cancel, res));
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_v2(_token: X64V2Token, values: &[i8], out: &mut [i8]) {
    let pinf = _mm_set1_epi8(127);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_v2(_mm_loadu_si128(vc));
        let abs = _mm_abs_epi8(fin);
        let res = _mm_blendv_epi8(abs, pinf, _mm_or_si128(is_p, is_n));
        _mm_storeu_si128(oc, res);
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn canon_abs_i8_v2(v: __m128i) -> __m128i {
    let pinf = _mm_set1_epi8(127);
    let (fin, is_p, is_n) = canon_i8_v2(v);
    let abs = _mm_abs_epi8(fin);
    _mm_blendv_epi8(abs, pinf, _mm_or_si128(is_p, is_n))
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn update_min2_u16x8(
    w: __m128i,
    base_idx: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
) {
    let mp1 = _mm_minpos_epu16(w);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v0 = _mm_extract_epi16::<0>(mp1) as u16;
    if v0 >= *min2 {
        return;
    }
    #[allow(clippy::cast_sign_loss)]
    let r0 = (_mm_extract_epi16::<1>(mp1) as usize) & 7;
    if v0 < *min1 {
        *min2 = *min1;
        *min1 = v0;
        *min_index = base_idx + r0;
    } else {
        *min2 = v0;
    }

    let lanes = _mm_loadu_si128(&LANES_I16_8);
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let mask_lane = _mm_cmpeq_epi16(lanes, _mm_set1_epi16(r0 as i16));
    let mp2 = _mm_minpos_epu16(_mm_or_si128(w, mask_lane));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v1 = _mm_extract_epi16::<0>(mp2) as u16;
    if v1 < *min2 {
        *min2 = v1;
    }
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn update_min2_u8x16(
    mags: __m128i,
    base_idx: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
) {
    let zero = _mm_setzero_si128();
    let lo = _mm_unpacklo_epi8(mags, zero);
    update_min2_u16x8(lo, base_idx, min1, min2, min_index);
    let hi = _mm_unpackhi_epi8(mags, zero);
    update_min2_u16x8(hi, base_idx + 8, min1, min2, min_index);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn i8_check_state_v2_tail(
    rest: &[i8],
    base_offset: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
    negative_parity: &mut bool,
) {
    let (chunks, tail) = rest.as_chunks::<16>();
    #[allow(clippy::cast_sign_loss)]
    let mut parity_bits = 0u32;
    for (idx, chunk) in chunks.iter().enumerate() {
        let v = _mm_loadu_si128(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            parity_bits ^= _mm_movemask_epi8(v) as u32;
        }
        let mags = canon_abs_i8_v2(v);
        update_min2_u8x16(mags, base_offset + idx * 16, min1, min2, min_index);
    }
    *negative_parity ^= (parity_bits.count_ones() & 1) != 0;
    let scalar_start = base_offset + chunks.len() * 16;
    for (rel, &raw) in tail.iter().enumerate() {
        let c = raw.canonicalize();
        *negative_parity ^= c.is_negative();
        #[allow(clippy::cast_sign_loss)]
        let mag = u16::from(c.magnitude() as u8);
        if mag < *min1 {
            *min2 = *min1;
            *min1 = mag;
            *min_index = scalar_start + rel;
        } else if mag < *min2 {
            *min2 = mag;
        }
    }
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn write_i8_v2_tail(
    rest: &mut [i8],
    base_offset: usize,
    state: I8CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let m1_vec = _mm_set1_epi8(m1);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let min_rel = state
        .min_index
        .checked_sub(base_offset)
        .filter(|&r| r < rest.len());
    let min_was_neg = min_rel.map(|r| rest[r] < 0);
    let (chunks, tail) = rest.as_chunks_mut::<16>();
    for chunk in chunks.iter_mut() {
        let input = _mm_loadu_si128(&*chunk);
        let out_sign = _mm_xor_si128(_mm_cmpgt_epi8(zero, input), parity);
        let signed = _mm_sub_epi8(_mm_xor_si128(m1_vec, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    for out in tail.iter_mut() {
        let neg = state.negative_parity ^ (*out < 0);
        *out = if neg { -m1 } else { m1 };
    }
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        rest[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_v2(
    _token: X64V2Token,
    messages: &mut [i8],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i8(messages, normalization, offset);
        return;
    }
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    i8_check_state_v2_tail(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut negative_parity,
    );
    #[allow(clippy::cast_possible_truncation)]
    let state = I8CheckState {
        min_index,
        min1: min1 as u8,
        min2: min2 as u8,
        negative_parity,
    };
    write_i8_v2_tail(messages, 0, state, normalization, offset);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn i16_check_state_v2_tail(
    rest: &[i16],
    base_offset: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
    negative_parity: &mut bool,
) {
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let zero = _mm_setzero_si128();
    let (chunks, tail) = rest.as_chunks::<8>();
    let mut parity_bits = 0u32;
    for (idx, chunk) in chunks.iter().enumerate() {
        let v = _mm_loadu_si128(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            parity_bits ^= (_mm_movemask_epi8(_mm_cmpgt_epi16(zero, v)) as u32) & 0xAAAA;
        }
        let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
        let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
        let mags = _mm_blendv_epi8(_mm_abs_epi16(fin), pinf, is_inf);
        update_min2_u16x8(mags, base_offset + idx * 8, min1, min2, min_index);
    }
    *negative_parity ^= (parity_bits.count_ones() & 1) != 0;
    let scalar_start = base_offset + chunks.len() * 8;
    for (rel, &raw) in tail.iter().enumerate() {
        let c = raw.canonicalize();
        *negative_parity ^= c.is_negative();
        #[allow(clippy::cast_sign_loss)]
        let mag = c.magnitude() as u16;
        if mag < *min1 {
            *min2 = *min1;
            *min1 = mag;
            *min_index = scalar_start + rel;
        } else if mag < *min2 {
            *min2 = mag;
        }
    }
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn write_i16_v2_tail(
    rest: &mut [i16],
    base_offset: usize,
    state: I16CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i16_mag(state.min1, normalization, offset);
    let m2 = adjusted_i16_mag(state.min2, normalization, offset);
    let m1_vec = _mm_set1_epi16(m1);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi16(if state.negative_parity { -1 } else { 0 });
    let min_rel = state
        .min_index
        .checked_sub(base_offset)
        .filter(|&r| r < rest.len());
    let min_was_neg = min_rel.map(|r| rest[r] < 0);
    let (chunks, tail) = rest.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        let input = _mm_loadu_si128(&*chunk);
        let out_sign = _mm_xor_si128(_mm_cmpgt_epi16(zero, input), parity);
        let signed = _mm_sub_epi16(_mm_xor_si128(m1_vec, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    for out in tail.iter_mut() {
        let neg = state.negative_parity ^ (*out < 0);
        *out = if neg { -m1 } else { m1 };
    }
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        rest[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i16_v2(
    _token: X64V2Token,
    messages: &mut [i16],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i16(messages, normalization, offset);
        return;
    }
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    i16_check_state_v2_tail(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut negative_parity,
    );
    #[allow(clippy::cast_possible_wrap)]
    let state = I16CheckState {
        min_index,
        min1: min1 as i16,
        min2: min2 as i16,
        negative_parity,
    };
    write_i16_v2_tail(messages, 0, state, normalization, offset);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn finish_quant_2f64_to_i32_v2(raw: __m128d, signed: __m128d, bound: f64, inf_i32: i32) -> __m128i {
    let neg_bound = _mm_set1_pd(-bound);
    let pos_bound = _mm_set1_pd(bound);
    let half = _mm_set1_pd(0.5);
    let sign_mask = _mm_set1_pd(F64_NEG_ZERO);
    let pinf = _mm_set1_pd(f64::INFINITY);
    let ninf = _mm_set1_pd(f64::NEG_INFINITY);
    let zero_i = _mm_setzero_si128();
    let pinf_i = _mm_set1_epi32(inf_i32);
    let ninf_i = _mm_set1_epi32(-inf_i32);

    let clamped = _mm_max_pd(_mm_min_pd(signed, pos_bound), neg_bound);
    let rounded_in = _mm_cvtps_pd(_mm_cvtpd_ps(clamped));
    let bias = _mm_or_pd(half, _mm_and_pd(sign_mask, rounded_in));
    let mut ints = _mm_cvttpd_epi32(_mm_add_pd(rounded_in, bias));

    let m_nan = _mm_shuffle_epi32::<0b00_00_10_00>(_mm_castpd_si128(_mm_cmpunord_pd(raw, raw)));
    let m_p = _mm_shuffle_epi32::<0b00_00_10_00>(_mm_castpd_si128(_mm_cmpeq_pd(raw, pinf)));
    let m_n = _mm_shuffle_epi32::<0b00_00_10_00>(_mm_castpd_si128(_mm_cmpeq_pd(raw, ninf)));
    ints = _mm_blendv_epi8(ints, zero_i, m_nan);
    ints = _mm_blendv_epi8(ints, pinf_i, m_p);
    _mm_blendv_epi8(ints, ninf_i, m_n)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn quant_uniform_4f32_to_i32_v2(v: __m128, scale: __m128d, bound: f64, inf_i32: i32) -> __m128i {
    let lo = _mm_cvtps_pd(v);
    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
    let ilo = finish_quant_2f64_to_i32_v2(lo, _mm_mul_pd(lo, scale), bound, inf_i32);
    let ihi = finish_quant_2f64_to_i32_v2(hi, _mm_mul_pd(hi, scale), bound, inf_i32);
    _mm_unpacklo_epi64(ilo, ihi)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn quant_quasi_2f64_to_i32_v2(
    raw: __m128d,
    scale: __m128d,
    threshold: __m128d,
    growth: __m128d,
    bound: f64,
    inf_i32: i32,
) -> __m128i {
    let zero = _mm_setzero_pd();
    let abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let sign_mask = _mm_set1_pd(F64_NEG_ZERO);
    let scaled = _mm_mul_pd(_mm_and_pd(raw, abs_mask), scale);
    let in_lin = _mm_cmple_pd(scaled, threshold);
    let high = _mm_add_pd(threshold, _mm_div_pd(_mm_sub_pd(scaled, threshold), growth));
    let mag = _mm_blendv_pd(high, scaled, in_lin);
    let is_neg = _mm_cmplt_pd(raw, zero);
    let signed = _mm_xor_pd(mag, _mm_and_pd(is_neg, sign_mask));
    finish_quant_2f64_to_i32_v2(raw, signed, bound, inf_i32)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn quant_quasi_4f32_to_i32_v2(
    v: __m128,
    scale: __m128d,
    threshold: __m128d,
    growth: __m128d,
    bound: f64,
    inf_i32: i32,
) -> __m128i {
    let lo = _mm_cvtps_pd(v);
    let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
    let ilo = quant_quasi_2f64_to_i32_v2(lo, scale, threshold, growth, bound, inf_i32);
    let ihi = quant_quasi_2f64_to_i32_v2(hi, scale, threshold, growth, bound, inf_i32);
    _mm_unpacklo_epi64(ilo, ihi)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i8_v2(
    _token: X64V2Token,
    scale: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[0]), scale_pd, 63.0, 127);
        let i1 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[1]), scale_pd, 63.0, 127);
        let i2 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[2]), scale_pd, 63.0, 127);
        let i3 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[3]), scale_pd, 63.0, 127);
        _mm_storeu_si128(
            oc,
            _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)),
        );
    }
    scalar::uniform_quantize_i8(scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i16_v2(
    _token: X64V2Token,
    scale: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[0]), scale_pd, 16_383.0, 32_767);
        let i1 = quant_uniform_4f32_to_i32_v2(_mm_loadu_ps(&quads[1]), scale_pd, 16_383.0, 32_767);
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    scalar::uniform_quantize_i16(scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i8_v2(
    _token: X64V2Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let thr_pd = _mm_set1_pd(f64::from(threshold));
    let growth_pd = _mm_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[0]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i1 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[1]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i2 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[2]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i3 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[3]),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        _mm_storeu_si128(
            oc,
            _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)),
        );
    }
    scalar::quasi_quantize_i8(scale, threshold, growth, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i16_v2(
    _token: X64V2Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm_set1_pd(f64::from(scale));
    let thr_pd = _mm_set1_pd(f64::from(threshold));
    let growth_pd = _mm_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[0]),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        let i1 = quant_quasi_4f32_to_i32_v2(
            _mm_loadu_ps(&quads[1]),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    scalar::quasi_quantize_i16(scale, threshold, growth, in_rest, out_rest);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn min_sum_striped_i8_v2_range(
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    col_start: usize,
    normalization: f32,
    offset: f32,
) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi8(127);
    let int_off = i8_int_offset(normalization, offset);
    let mut col = col_start;
    while col + 16 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<16>().expect("col + 16 <= lanes");
            let v = _mm_loadu_si128(chunk);
            parity = _mm_xor_si128(parity, _mm_cmpgt_epi8(zero, v));
            let mag = canon_abs_i8_v2(v);
            let lt1 = _mm_cmpgt_epi8(min1, mag);
            let lt2 = _mm_cmpgt_epi8(min2, mag);
            min2 = _mm_blendv_epi8(_mm_blendv_epi8(min2, mag, lt2), min1, lt1);
            min1 = _mm_blendv_epi8(min1, mag, lt1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm_set1_epi8(off);
            let adj1 = _mm_max_epi8(zero, _mm_sub_epi8(min1, off_v));
            let adj2 = _mm_max_epi8(zero, _mm_sub_epi8(min2, off_v));
            (
                _mm_blendv_epi8(adj1, pinf, _mm_cmpeq_epi8(min1, pinf)),
                _mm_blendv_epi8(adj2, pinf, _mm_cmpeq_epi8(min2, pinf)),
            )
        } else {
            let mut a1 = [0i8; 16];
            let mut a2 = [0i8; 16];
            _mm_storeu_si128(&mut a1, min1);
            _mm_storeu_si128(&mut a2, min2);
            for k in 0..16 {
                #[allow(clippy::cast_sign_loss)]
                {
                    a1[k] = adjusted_i8_mag(a1[k] as u8, normalization, offset);
                    a2[k] = adjusted_i8_mag(a2[k] as u8, normalization, offset);
                }
            }
            (_mm_loadu_si128(&a1), _mm_loadu_si128(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<16>()
                .expect("col + 16 <= lanes");
            let v = _mm_loadu_si128(&*chunk);
            let mag = canon_abs_i8_v2(v);
            let out_mag = _mm_blendv_epi8(m1, m2, _mm_cmpeq_epi8(mag, min1));
            let out_sign = _mm_xor_si128(_mm_cmpgt_epi8(zero, v), parity);
            let signed = _mm_sub_epi8(_mm_xor_si128(out_mag, out_sign), out_sign);
            _mm_storeu_si128(chunk, signed);
        }
        col += 16;
    }
    scalar::min_sum_striped_i8_range(messages, degree, lanes, col, lanes, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i8_v2(
    _token: X64V2Token,
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
        return;
    }
    min_sum_striped_i8_v2_range(messages, degree, lanes, 0, normalization, offset);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn min_sum_striped_i16_v2_range(
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    col_start: usize,
    normalization: f32,
    offset: f32,
) {
    let zero = _mm_setzero_si128();
    let pinf = _mm_set1_epi16(32_767);
    let ninf = _mm_set1_epi16(-32_767);
    let lo = _mm_set1_epi16(-16_383);
    let hi = _mm_set1_epi16(16_383);
    let int_off = i16_int_offset(normalization, offset);
    let mut col = col_start;
    while col + 8 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<8>().expect("col + 8 <= lanes");
            let v = _mm_loadu_si128(chunk);
            parity = _mm_xor_si128(parity, _mm_cmpgt_epi16(zero, v));
            let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
            let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
            let mag = _mm_blendv_epi8(_mm_abs_epi16(fin), pinf, is_inf);
            let lt1 = _mm_cmpgt_epi16(min1, mag);
            let lt2 = _mm_cmpgt_epi16(min2, mag);
            min2 = _mm_blendv_epi8(_mm_blendv_epi8(min2, mag, lt2), min1, lt1);
            min1 = _mm_blendv_epi8(min1, mag, lt1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm_set1_epi16(off);
            let adj1 = _mm_max_epi16(zero, _mm_sub_epi16(min1, off_v));
            let adj2 = _mm_max_epi16(zero, _mm_sub_epi16(min2, off_v));
            (
                _mm_blendv_epi8(adj1, pinf, _mm_cmpeq_epi16(min1, pinf)),
                _mm_blendv_epi8(adj2, pinf, _mm_cmpeq_epi16(min2, pinf)),
            )
        } else {
            let mut a1 = [0i16; 8];
            let mut a2 = [0i16; 8];
            _mm_storeu_si128(&mut a1, min1);
            _mm_storeu_si128(&mut a2, min2);
            for k in 0..8 {
                a1[k] = adjusted_i16_mag(a1[k], normalization, offset);
                a2[k] = adjusted_i16_mag(a2[k], normalization, offset);
            }
            (_mm_loadu_si128(&a1), _mm_loadu_si128(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..].first_chunk_mut::<8>().expect("col + 8 <= lanes");
            let v = _mm_loadu_si128(&*chunk);
            let is_inf = _mm_or_si128(_mm_cmpeq_epi16(v, pinf), _mm_cmpeq_epi16(v, ninf));
            let fin = _mm_max_epi16(lo, _mm_min_epi16(hi, v));
            let mag = _mm_blendv_epi8(_mm_abs_epi16(fin), pinf, is_inf);
            let out_mag = _mm_blendv_epi8(m1, m2, _mm_cmpeq_epi16(mag, min1));
            let out_sign = _mm_xor_si128(_mm_cmpgt_epi16(zero, v), parity);
            let signed = _mm_sub_epi16(_mm_xor_si128(out_mag, out_sign), out_sign);
            _mm_storeu_si128(chunk, signed);
        }
        col += 8;
    }
    scalar::min_sum_striped_i16_range(messages, degree, lanes, col, lanes, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i16_v2(
    _token: X64V2Token,
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
        return;
    }
    min_sum_striped_i16_v2_range(messages, degree, lanes, 0, normalization, offset);
}

// ============================================================================
// V3 (AVX2, no FMA) kernels
// ============================================================================

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn canon_i8_v3(x: __m256i) -> (__m256i, __m256i, __m256i) {
    let pinf = _mm256_set1_epi8(127);
    let ninf = _mm256_set1_epi8(-127);
    let lo = _mm256_set1_epi8(-63);
    let hi = _mm256_set1_epi8(63);
    let is_p = _mm256_cmpeq_epi8(x, pinf);
    let is_n = _mm256_cmpeq_epi8(x, ninf);
    let fin = _mm256_max_epi8(lo, _mm256_min_epi8(hi, x));
    (fin, is_p, is_n)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_v3(token: X64V3Token, values: &mut [i8]) {
    let pinf = _mm256_set1_epi8(127);
    let ninf = _mm256_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks_mut::<32>();
    for chunk in chunks {
        let (fin, is_p, is_n) = canon_i8_v3(_mm256_loadu_si256(&*chunk));
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(fin, pinf, is_p), ninf, is_n);
        _mm256_storeu_si256(chunk, res);
    }
    canonicalize_i8_v2(token.v2(), rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i16_v3(token: X64V3Token, values: &mut [i16]) {
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(&*chunk);
        let is_p = _mm256_cmpeq_epi16(v, pinf);
        let is_n = _mm256_cmpeq_epi16(v, ninf);
        let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(fin, pinf, is_p), ninf, is_n);
        _mm256_storeu_si256(chunk, res);
    }
    canonicalize_i16_v1(token.v1(), rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_v3(token: X64V3Token, dst: &mut [i8], src: &[i8]) {
    let pinf = _mm256_set1_epi8(127);
    let ninf = _mm256_set1_epi8(-127);
    let lo = _mm256_set1_epi8(-63);
    let hi = _mm256_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v3(_mm256_loadu_si256(&*dc));
        let (sf, sp, sn) = canon_i8_v3(_mm256_loadu_si256(sc));
        let sum = _mm256_max_epi8(lo, _mm256_min_epi8(hi, _mm256_adds_epi8(df, sf)));
        let has_p = _mm256_or_si256(dp, sp);
        let has_n = _mm256_or_si256(dn, sn);
        let cancel = _mm256_and_si256(has_p, has_n);
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(sum, pinf, has_p), ninf, has_n);
        _mm256_storeu_si256(dc, _mm256_andnot_si256(cancel, res));
    }
    add_assign_i8_v2(token.v2(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_v3(token: X64V3Token, dst: &mut [i8], src: &[i8]) {
    let zero = _mm256_setzero_si256();
    let pinf = _mm256_set1_epi8(127);
    let ninf = _mm256_set1_epi8(-127);
    let lo = _mm256_set1_epi8(-63);
    let hi = _mm256_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v3(_mm256_loadu_si256(&*dc));
        let (sf, sp, sn) = canon_i8_v3(_mm256_loadu_si256(sc));
        let diff = _mm256_max_epi8(
            lo,
            _mm256_min_epi8(hi, _mm256_adds_epi8(df, _mm256_sub_epi8(zero, sf))),
        );
        let has_p = _mm256_or_si256(dp, sn);
        let has_n = _mm256_or_si256(dn, sp);
        let cancel = _mm256_and_si256(has_p, has_n);
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(diff, pinf, has_p), ninf, has_n);
        _mm256_storeu_si256(dc, _mm256_andnot_si256(cancel, res));
    }
    sub_assign_i8_v2(token.v2(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i16_v3(token: X64V3Token, dst: &mut [i16], src: &[i16]) {
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm256_loadu_si256(&*dc);
        let sv = _mm256_loadu_si256(sc);
        let dp = _mm256_cmpeq_epi16(dv, pinf);
        let dn = _mm256_cmpeq_epi16(dv, ninf);
        let sp = _mm256_cmpeq_epi16(sv, pinf);
        let sn = _mm256_cmpeq_epi16(sv, ninf);
        let df = _mm256_max_epi16(lo, _mm256_min_epi16(hi, dv));
        let sf = _mm256_max_epi16(lo, _mm256_min_epi16(hi, sv));
        let sum = _mm256_max_epi16(lo, _mm256_min_epi16(hi, _mm256_adds_epi16(df, sf)));
        let has_p = _mm256_or_si256(dp, sp);
        let has_n = _mm256_or_si256(dn, sn);
        let cancel = _mm256_and_si256(has_p, has_n);
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(sum, pinf, has_p), ninf, has_n);
        _mm256_storeu_si256(dc, _mm256_andnot_si256(cancel, res));
    }
    add_assign_i16_v1(token.v1(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i16_v3(token: X64V3Token, dst: &mut [i16], src: &[i16]) {
    let zero = _mm256_setzero_si256();
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm256_loadu_si256(&*dc);
        let sv = _mm256_loadu_si256(sc);
        let dp = _mm256_cmpeq_epi16(dv, pinf);
        let dn = _mm256_cmpeq_epi16(dv, ninf);
        let sp = _mm256_cmpeq_epi16(sv, pinf);
        let sn = _mm256_cmpeq_epi16(sv, ninf);
        let df = _mm256_max_epi16(lo, _mm256_min_epi16(hi, dv));
        let sf = _mm256_max_epi16(lo, _mm256_min_epi16(hi, sv));
        let diff = _mm256_max_epi16(
            lo,
            _mm256_min_epi16(hi, _mm256_adds_epi16(df, _mm256_sub_epi16(zero, sf))),
        );
        let has_p = _mm256_or_si256(dp, sn);
        let has_n = _mm256_or_si256(dn, sp);
        let cancel = _mm256_and_si256(has_p, has_n);
        let res = _mm256_blendv_epi8(_mm256_blendv_epi8(diff, pinf, has_p), ninf, has_n);
        _mm256_storeu_si256(dc, _mm256_andnot_si256(cancel, res));
    }
    sub_assign_i16_v1(token.v1(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i8_v3(token: X64V3Token, values: &[i8]) -> bool {
    let pinf = _mm256_set1_epi8(127);
    let ninf = _mm256_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let s = _mm256_or_si256(_mm256_cmpeq_epi8(v, pinf), _mm256_cmpeq_epi8(v, ninf));
        if _mm256_movemask_epi8(s) != 0 {
            return false;
        }
    }
    all_finite_i8_v1(token.v1(), rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i16_v3(token: X64V3Token, values: &[i16]) -> bool {
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let (chunks, rest) = values.as_chunks::<16>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let s = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
        if _mm256_movemask_epi8(s) != 0 {
            return false;
        }
    }
    all_finite_i16_v1(token.v1(), rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i8_v3(token: X64V3Token, values: &[i8], bits: &mut [u8]) {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let (v_chunks, v_rest) = values.as_chunks::<32>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<32>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm256_loadu_si256(vc);
        let res = _mm256_and_si256(_mm256_cmpgt_epi8(zero, v), one);
        _mm256_storeu_si256(bc, res);
    }
    hard_into_i8_v1(token.v1(), v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i16_v3(token: X64V3Token, values: &[i16], bits: &mut [u8]) {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let (v_chunks, v_rest) = values.as_chunks::<32>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<32>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let (pair, _) = vc.as_chunks::<16>();
        let v0 = _mm256_loadu_si256(&pair[0]);
        let v1 = _mm256_loadu_si256(&pair[1]);
        let m0 = _mm256_and_si256(_mm256_cmpgt_epi16(zero, v0), one);
        let m1 = _mm256_and_si256(_mm256_cmpgt_epi16(zero, v1), one);
        let packed = _mm256_packs_epi16(m0, m1);
        let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
        _mm256_storeu_si256(bc, ordered);
    }
    hard_into_i16_v1(token.v1(), v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_f32_v3(token: X64V3Token, values: &[f32], bits: &mut [u8]) {
    let zero = _mm256_setzero_ps();
    let (v_chunks, v_rest) = values.as_chunks::<8>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<8>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm256_loadu_ps(vc);
        let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(v, zero);
        let mask = (_mm256_movemask_ps(lt) as usize) & 0xFF;
        let lo = MASK4_TO_BYTES[mask & 0xF];
        let hi = MASK4_TO_BYTES[mask >> 4];
        *bc = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
    }
    hard_into_f32_v1(token.v1(), v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_v3(token: X64V3Token, values: &[i8], out: &mut [i8]) {
    let pinf = _mm256_set1_epi8(127);
    let (v_chunks, v_rest) = values.as_chunks::<32>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<32>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_v3(_mm256_loadu_si256(vc));
        let abs = _mm256_abs_epi8(fin);
        let res = _mm256_blendv_epi8(abs, pinf, _mm256_or_si256(is_p, is_n));
        _mm256_storeu_si256(oc, res);
    }
    magnitudes_into_i8_v2(token.v2(), v_rest, o_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i16_v3(token: X64V3Token, values: &[i16], out: &mut [i16]) {
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let v = _mm256_loadu_si256(vc);
        let is_inf = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
        let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
        let abs = _mm256_abs_epi16(fin);
        _mm256_storeu_si256(oc, _mm256_blendv_epi8(abs, pinf, is_inf));
    }
    magnitudes_into_i16_v1(token.v1(), v_rest, o_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn i8_check_state_v3_tail(
    rest: &[i8],
    base_offset: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
    negative_parity: &mut bool,
) {
    let pinf = _mm256_set1_epi8(127);
    let (chunks, tail) = rest.as_chunks::<32>();
    let mut parity_bits = 0u32;
    for (idx, chunk) in chunks.iter().enumerate() {
        let pos = base_offset + idx * 32;
        let v = _mm256_loadu_si256(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            parity_bits ^= _mm256_movemask_epi8(v) as u32;
        }
        let (fin, is_p, is_n) = canon_i8_v3(v);
        let mags = _mm256_blendv_epi8(_mm256_abs_epi8(fin), pinf, _mm256_or_si256(is_p, is_n));
        update_min2_u8x16(_mm256_castsi256_si128(mags), pos, min1, min2, min_index);
        update_min2_u8x16(
            _mm256_extracti128_si256::<1>(mags),
            pos + 16,
            min1,
            min2,
            min_index,
        );
    }
    *negative_parity ^= (parity_bits.count_ones() & 1) != 0;
    i8_check_state_v2_tail(
        tail,
        base_offset + chunks.len() * 32,
        min1,
        min2,
        min_index,
        negative_parity,
    );
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn write_i8_v3_tail(
    rest: &mut [i8],
    base_offset: usize,
    state: I8CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let m1_vec = _mm256_set1_epi8(m1);
    let zero = _mm256_setzero_si256();
    let parity = _mm256_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let min_rel = state
        .min_index
        .checked_sub(base_offset)
        .filter(|&r| r < rest.len());
    let min_was_neg = min_rel.map(|r| rest[r] < 0);
    let (chunks, tail) = rest.as_chunks_mut::<32>();
    let tail_start = base_offset + chunks.len() * 32;
    for chunk in chunks.iter_mut() {
        let input = _mm256_loadu_si256(&*chunk);
        let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi8(zero, input), parity);
        let signed = _mm256_sub_epi8(_mm256_xor_si256(m1_vec, out_sign), out_sign);
        _mm256_storeu_si256(chunk, signed);
    }
    let mut dummy_state = state;
    dummy_state.min_index = usize::MAX;
    write_i8_v2_tail(tail, tail_start, dummy_state, normalization, offset);
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        rest[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_v3(
    _token: X64V3Token,
    messages: &mut [i8],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i8(messages, normalization, offset);
        return;
    }
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    i8_check_state_v3_tail(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut negative_parity,
    );
    #[allow(clippy::cast_possible_truncation)]
    let state = I8CheckState {
        min_index,
        min1: min1 as u8,
        min2: min2 as u8,
        negative_parity,
    };
    write_i8_v3_tail(messages, 0, state, normalization, offset);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn i16_check_state_v3_tail(
    rest: &[i16],
    base_offset: usize,
    min1: &mut u16,
    min2: &mut u16,
    min_index: &mut usize,
    negative_parity: &mut bool,
) {
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let zero = _mm256_setzero_si256();
    let mut parity_bits = 0u32;
    let (in_chunks, in_tail) = rest.as_chunks::<16>();
    for (idx, chunk) in in_chunks.iter().enumerate() {
        let pos = base_offset + idx * 16;
        let v = _mm256_loadu_si256(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            parity_bits ^= (_mm256_movemask_epi8(_mm256_cmpgt_epi16(zero, v)) as u32) & 0xAAAA_AAAA;
        }
        let is_inf = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
        let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
        let mags = _mm256_blendv_epi8(_mm256_abs_epi16(fin), pinf, is_inf);
        update_min2_u16x8(_mm256_castsi256_si128(mags), pos, min1, min2, min_index);
        update_min2_u16x8(
            _mm256_extracti128_si256::<1>(mags),
            pos + 8,
            min1,
            min2,
            min_index,
        );
    }
    *negative_parity ^= (parity_bits.count_ones() & 1) != 0;
    i16_check_state_v2_tail(
        in_tail,
        base_offset + in_chunks.len() * 16,
        min1,
        min2,
        min_index,
        negative_parity,
    );
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn write_i16_v3_tail(
    rest: &mut [i16],
    base_offset: usize,
    state: I16CheckState,
    normalization: f32,
    offset: f32,
) {
    let m1 = adjusted_i16_mag(state.min1, normalization, offset);
    let m2 = adjusted_i16_mag(state.min2, normalization, offset);
    let m1_vec = _mm256_set1_epi16(m1);
    let zero = _mm256_setzero_si256();
    let parity = _mm256_set1_epi16(if state.negative_parity { -1 } else { 0 });
    let min_rel = state
        .min_index
        .checked_sub(base_offset)
        .filter(|&r| r < rest.len());
    let min_was_neg = min_rel.map(|r| rest[r] < 0);
    let (chunks, tail) = rest.as_chunks_mut::<16>();
    let tail_start = base_offset + chunks.len() * 16;
    for chunk in chunks.iter_mut() {
        let input = _mm256_loadu_si256(&*chunk);
        let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi16(zero, input), parity);
        let signed = _mm256_sub_epi16(_mm256_xor_si256(m1_vec, out_sign), out_sign);
        _mm256_storeu_si256(chunk, signed);
    }
    let mut dummy_state = state;
    dummy_state.min_index = usize::MAX;
    write_i16_v2_tail(tail, tail_start, dummy_state, normalization, offset);
    if let (Some(r), Some(was_neg)) = (min_rel, min_was_neg) {
        rest[r] = if state.negative_parity ^ was_neg {
            -m2
        } else {
            m2
        };
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i16_v3(
    _token: X64V3Token,
    messages: &mut [i16],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i16(messages, normalization, offset);
        return;
    }
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut negative_parity = false;
    i16_check_state_v3_tail(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut negative_parity,
    );
    #[allow(clippy::cast_possible_wrap)]
    let state = I16CheckState {
        min_index,
        min1: min1 as i16,
        min2: min2 as i16,
        negative_parity,
    };
    write_i16_v3_tail(messages, 0, state, normalization, offset);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn wht8_in_reg_v3(x: __m256) -> __m256 {
    let sign_1 = _mm256_setr_ps(
        0.0,
        F32_NEG_ZERO,
        0.0,
        F32_NEG_ZERO,
        0.0,
        F32_NEG_ZERO,
        0.0,
        F32_NEG_ZERO,
    );
    let sign_2 = _mm256_setr_ps(
        0.0,
        0.0,
        F32_NEG_ZERO,
        F32_NEG_ZERO,
        0.0,
        0.0,
        F32_NEG_ZERO,
        F32_NEG_ZERO,
    );
    // Stage half = 1.
    let e1 = _mm256_permute_ps::<0b10_10_00_00>(x);
    let o1 = _mm256_permute_ps::<0b11_11_01_01>(x);
    let y = _mm256_add_ps(e1, _mm256_xor_ps(o1, sign_1));
    // Stage half = 2.
    let e2 = _mm256_permute_ps::<0b01_00_01_00>(y);
    let o2 = _mm256_permute_ps::<0b11_10_11_10>(y);
    let z = _mm256_add_ps(e2, _mm256_xor_ps(o2, sign_2));
    // Stage half = 4.
    let lo = _mm256_castps256_ps128(z);
    let hi = _mm256_extractf128_ps::<1>(z);
    _mm256_insertf128_ps::<1>(
        _mm256_castps128_ps256(_mm_add_ps(lo, hi)),
        _mm_sub_ps(lo, hi),
    )
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn hadamard_f32_v3_core(values: &mut [f32], inv: Option<f32>) {
    let len = values.len();
    debug_assert!(len != 0 && len.is_power_of_two());
    if len < 8 {
        scalar::hadamard(values);
        if let Some(scale) = inv {
            for slot in values.iter_mut() {
                *slot *= scale;
            }
        }
        return;
    }
    if len == 8 {
        let chunk = values.first_chunk_mut::<8>().expect("len == 8");
        let mut res = wht8_in_reg_v3(_mm256_loadu_ps(&*chunk));
        if let Some(scale) = inv {
            res = _mm256_mul_ps(res, _mm256_set1_ps(scale));
        }
        _mm256_storeu_ps(chunk, res);
        return;
    }
    let scale_v = inv.map(|s| _mm256_set1_ps(s));
    let (blocks, _) = values.as_chunks_mut::<16>();
    for block in blocks {
        let (pair, _) = block.as_chunks_mut::<8>();
        let a = wht8_in_reg_v3(_mm256_loadu_ps(&pair[0]));
        let b = wht8_in_reg_v3(_mm256_loadu_ps(&pair[1]));
        let mut sum = _mm256_add_ps(a, b);
        let mut diff = _mm256_sub_ps(a, b);
        if len == 16
            && let Some(sv) = scale_v
        {
            sum = _mm256_mul_ps(sum, sv);
            diff = _mm256_mul_ps(diff, sv);
        }
        _mm256_storeu_ps(&mut pair[0], sum);
        _mm256_storeu_ps(&mut pair[1], diff);
    }
    let mut half = 16usize;
    while half < len {
        let is_final = half * 2 == len;
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            let (l_chunks, _) = left.as_chunks_mut::<8>();
            let (r_chunks, _) = right.as_chunks_mut::<8>();
            if is_final && let Some(sv) = scale_v {
                for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                    let a = _mm256_loadu_ps(&*lc);
                    let b = _mm256_loadu_ps(&*rc);
                    _mm256_storeu_ps(lc, _mm256_mul_ps(_mm256_add_ps(a, b), sv));
                    _mm256_storeu_ps(rc, _mm256_mul_ps(_mm256_sub_ps(a, b), sv));
                }
            } else {
                for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                    let a = _mm256_loadu_ps(&*lc);
                    let b = _mm256_loadu_ps(&*rc);
                    _mm256_storeu_ps(lc, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(rc, _mm256_sub_ps(a, b));
                }
            }
        }
        half *= 2;
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_v3(_token: X64V3Token, values: &mut [f32]) {
    hadamard_f32_v3_core(values, None);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn inverse_hadamard_f32_v3(_token: X64V3Token, values: &mut [f32], inv: f32) {
    hadamard_f32_v3_core(values, Some(inv));
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn canon_f32_v3(v: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let max_v = _mm256_set1_ps(F32_MAX_VAL);
    let min_v = _mm256_set1_ps(-F32_MAX_VAL);
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let abs_mask = _mm256_set1_ps(F32_ABS_MASK);
    let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
    let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(v, zero);
    let is_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_and_ps(v, abs_mask), pinf);
    let clamped = _mm256_max_ps(_mm256_min_ps(v, max_v), min_v);
    let with_inf = _mm256_blendv_ps(clamped, v, is_inf);
    _mm256_andnot_ps(_mm256_or_ps(is_nan, is_zero), with_inf)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn canon_abs_f32_v3(v: __m256) -> __m256 {
    let max_v = _mm256_set1_ps(F32_MAX_VAL);
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let abs_mask = _mm256_set1_ps(F32_ABS_MASK);
    let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
    let abs_v = _mm256_and_ps(v, abs_mask);
    let is_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(abs_v, pinf);
    let clamped = _mm256_min_ps(abs_v, max_v);
    _mm256_andnot_ps(is_nan, _mm256_blendv_ps(clamped, pinf, is_inf))
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_f32_v3(token: X64V3Token, values: &mut [f32]) {
    let (chunks, rest) = values.as_chunks_mut::<8>();
    for chunk in chunks {
        _mm256_storeu_ps(chunk, canon_f32_v3(_mm256_loadu_ps(&*chunk)));
    }
    canonicalize_f32_v1(token.v1(), rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_f32_v3(token: X64V3Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v3(_mm256_loadu_ps(&*dc));
        let b = canon_f32_v3(_mm256_loadu_ps(sc));
        let sum = canon_f32_v3(_mm256_add_ps(a, b));
        let has_p = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(a, pinf),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(b, pinf),
        );
        let has_n = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(a, ninf),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(b, ninf),
        );
        let cancel = _mm256_and_ps(has_p, has_n);
        let res = _mm256_blendv_ps(_mm256_blendv_ps(sum, pinf, has_p), ninf, has_n);
        _mm256_storeu_ps(dc, _mm256_andnot_ps(cancel, res));
    }
    add_assign_f32_v1(token.v1(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_f32_v3(token: X64V3Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let neg_zero = _mm256_set1_ps(F32_NEG_ZERO);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v3(_mm256_loadu_ps(&*dc));
        let b = canon_f32_v3(_mm256_loadu_ps(sc));
        let sum = canon_f32_v3(_mm256_add_ps(a, _mm256_xor_ps(b, neg_zero)));
        let has_p = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(a, pinf),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(b, ninf),
        );
        let has_n = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(a, ninf),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(b, pinf),
        );
        let cancel = _mm256_and_ps(has_p, has_n);
        let res = _mm256_blendv_ps(_mm256_blendv_ps(sum, pinf, has_p), ninf, has_n);
        _mm256_storeu_ps(dc, _mm256_andnot_ps(cancel, res));
    }
    sub_assign_f32_v1(token.v1(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_f32_v3(token: X64V3Token, values: &[f32]) -> bool {
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let abs_mask = _mm256_set1_ps(F32_ABS_MASK);
    let (chunks, rest) = values.as_chunks::<8>();
    for chunk in chunks {
        let abs_v = _mm256_and_ps(_mm256_loadu_ps(chunk), abs_mask);
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(abs_v, pinf)) != 0xFF {
            return false;
        }
    }
    all_finite_f32_v1(token.v1(), rest)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn find_first_zero_f32_v3_inner(values: &[f32]) -> Option<usize> {
    let zero = _mm256_setzero_ps();
    let (chunks, rest) = values.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(chunk), zero));
        if mask != 0 {
            return Some(idx * 8 + mask.trailing_zeros() as usize);
        }
    }
    scalar::find_first_zero_f32(rest).map(|rel| chunks.len() * 8 + rel)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn find_first_zero_f32_v3(_token: X64V3Token, values: &[f32]) -> Option<usize> {
    find_first_zero_f32_v3_inner(values)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn argmax_zero_rows_f32_v3<T, F: Fn(usize) -> T>(
    _token: X64V3Token,
    values: &[f32],
    order: usize,
    out: &mut [T],
    convert: F,
) {
    for (row, dst) in values.chunks_exact(order).zip(out.iter_mut()) {
        let best = find_first_zero_f32_v3_inner(row)
            .expect("validated normalized q-ary row contains exact 0.0 maximum");
        *dst = convert(best);
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_f32_v3(token: X64V3Token, values: &[f32], out: &mut [f32]) {
    let (v_chunks, v_rest) = values.as_chunks::<8>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<8>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        _mm256_storeu_ps(oc, canon_abs_f32_v3(_mm256_loadu_ps(vc)));
    }
    magnitudes_into_f32_v1(token.v1(), v_rest, o_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn min_sum_f32_v3_state(
    messages: &[f32],
    base_offset: usize,
    min1: &mut f32,
    min2: &mut f32,
    min_index: &mut usize,
    parity_bits: &mut u32,
) {
    let zero = _mm256_setzero_ps();
    let mut vmin2 = _mm256_set1_ps(*min2);
    let (chunks, tail) = messages.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let v = _mm256_loadu_ps(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            *parity_bits ^= _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero)) as u32;
        }
        let mag = canon_abs_f32_v3(v);
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(mag, vmin2)) != 0 {
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(&mut tmp, mag);
            update_min2_f32_slice(&tmp, base_offset + idx * 8, min1, min2, min_index);
            vmin2 = _mm256_set1_ps(*min2);
        }
    }
    min_sum_f32_v1_state(
        tail,
        base_offset + chunks.len() * 8,
        min1,
        min2,
        min_index,
        parity_bits,
    );
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn write_f32_v3(messages: &mut [f32], m1_pos: f32, m1_neg: f32, negative_parity: bool) {
    let zero = _mm256_setzero_ps();
    let m1_pos_v = _mm256_set1_ps(m1_pos);
    let m1_neg_v = _mm256_set1_ps(m1_neg);
    let parity = _mm256_castsi256_ps(_mm256_set1_epi32(if negative_parity { -1 } else { 0 }));
    let (chunks, tail) = messages.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        let v = _mm256_loadu_ps(&*chunk);
        let out_neg = _mm256_xor_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero), parity);
        _mm256_storeu_ps(chunk, _mm256_blendv_ps(m1_pos_v, m1_neg_v, out_neg));
    }
    write_f32_v1(tail, m1_pos, m1_neg, negative_parity);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_f32_v3(
    _token: X64V3Token,
    messages: &mut [f32],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_f32(messages, normalization, offset);
        return;
    }
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut min_index = 0usize;
    let mut parity_bits = 0u32;
    min_sum_f32_v3_state(
        messages,
        0,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut parity_bits,
    );
    let negative_parity = (parity_bits.count_ones() & 1) != 0;
    let m1 = adjusted_f32_mag(min1, normalization, offset);
    let m2 = adjusted_f32_mag(min2, normalization, offset);
    let m1_pos = if m1.is_infinite() { f32::INFINITY } else { m1 };
    let m1_neg = if m1 == 0.0 { 0.0 } else { -m1 };
    let min_was_neg = messages[min_index] < 0.0;
    write_f32_v3(messages, m1_pos, m1_neg, negative_parity);
    messages[min_index] = if negative_parity ^ min_was_neg {
        if m2 == 0.0 { 0.0 } else { -m2 }
    } else if m2.is_infinite() {
        f32::INFINITY
    } else {
        m2
    };
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn exp_f64_v3(x: __m256d) -> __m256d {
    let scaled = _mm256_mul_pd(x, _mm256_set1_pd(core::f64::consts::LOG2_E));
    let bias = _mm256_or_pd(
        _mm256_set1_pd(0.5),
        _mm256_and_pd(_mm256_set1_pd(F64_NEG_ZERO), scaled),
    );
    let k_i32 = _mm256_cvttpd_epi32(_mm256_add_pd(scaled, bias));
    let k = _mm256_cvtepi32_pd(k_i32);
    let r = _mm256_sub_pd(
        _mm256_sub_pd(x, _mm256_mul_pd(k, _mm256_set1_pd(core::f64::consts::LN_2))),
        _mm256_mul_pd(k, _mm256_set1_pd(math::LN2_LO)),
    );
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);
    let p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
    let p23 = _mm256_add_pd(
        _mm256_set1_pd(0.5),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 6.0)),
    );
    let p45 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 24.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 120.0)),
    );
    let p67 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 720.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 5_040.0)),
    );
    let p89 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 40_320.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 362_880.0)),
    );
    let p10 = _mm256_set1_pd(1.0 / 3_628_800.0);
    let q03 = _mm256_add_pd(p01, _mm256_mul_pd(r2, p23));
    let q47 = _mm256_add_pd(p45, _mm256_mul_pd(r2, p67));
    let poly = _mm256_add_pd(
        _mm256_add_pd(q03, _mm256_mul_pd(r4, q47)),
        _mm256_mul_pd(r8, _mm256_add_pd(p89, _mm256_mul_pd(r2, p10))),
    );
    let k_i64 = _mm256_cvtepi32_epi64(k_i32);
    let pow2_bits = _mm256_slli_epi64::<52>(_mm256_add_epi64(_mm256_set1_epi64x(1023), k_i64));
    _mm256_mul_pd(poly, _mm256_castsi256_pd(pow2_bits))
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn ln_f64_v3(x: __m256d) -> __m256d {
    let bits = _mm256_castpd_si256(x);
    let exp_raw = _mm256_srli_epi64::<52>(bits);
    let mant_bits = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(0x000F_FFFF_FFFF_FFFF)),
        _mm256_set1_epi64x(0x3FF0_0000_0000_0000),
    );
    let mut mant = _mm256_castsi256_pd(mant_bits);
    let ge = _mm256_cmp_pd::<_CMP_GE_OQ>(mant, _mm256_set1_pd(core::f64::consts::SQRT_2));
    mant = _mm256_blendv_pd(mant, _mm256_mul_pd(mant, _mm256_set1_pd(0.5)), ge);
    let exp_inc = _mm256_and_si256(_mm256_castpd_si256(ge), _mm256_set1_epi64x(1));
    let exp_i64 = _mm256_add_epi64(_mm256_sub_epi64(exp_raw, _mm256_set1_epi64x(1023)), exp_inc);
    let exp_f64 = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_add_epi64(
            exp_i64,
            _mm256_set1_epi64x(F64_INT_MAGIC_BITS),
        )),
        _mm256_set1_pd(F64_INT_MAGIC),
    );

    let one = _mm256_set1_pd(1.0);
    let u = _mm256_div_pd(_mm256_sub_pd(mant, one), _mm256_add_pd(mant, one));
    let u2 = _mm256_mul_pd(u, u);
    let u4 = _mm256_mul_pd(u2, u2);
    let u8 = _mm256_mul_pd(u4, u4);
    let q0 = _mm256_add_pd(one, _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 3.0)));
    let q1 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 5.0),
        _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 7.0)),
    );
    let q2 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 9.0),
        _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 11.0)),
    );
    let q3 = _mm256_set1_pd(1.0 / 13.0);
    let series = _mm256_mul_pd(
        u,
        _mm256_add_pd(
            _mm256_add_pd(q0, _mm256_mul_pd(u4, q1)),
            _mm256_mul_pd(u8, _mm256_add_pd(q2, _mm256_mul_pd(u4, q3))),
        ),
    );
    _mm256_add_pd(
        _mm256_mul_pd(_mm256_set1_pd(2.0), series),
        _mm256_mul_pd(exp_f64, _mm256_set1_pd(core::f64::consts::LN_2)),
    )
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn spa_fast_f64_v3(_token: X64V3Token, scratch: &mut [f64]) {
    let one = _mm256_set1_pd(1.0);
    let neg_zero = _mm256_set1_pd(F64_NEG_ZERO);
    let mut prod = 1.0f64;
    let (chunks, rest) = scratch.as_chunks_mut::<4>();
    for chunk in chunks.iter_mut() {
        let abs_v = _mm256_loadu_pd(&*chunk);
        let e = exp_f64_v3(_mm256_xor_pd(abs_v, neg_zero));
        let t = _mm256_div_pd(_mm256_sub_pd(one, e), _mm256_add_pd(one, e));
        _mm256_storeu_pd(chunk, t);
        prod *= chunk[0];
        prod *= chunk[1];
        prod *= chunk[2];
        prod *= chunk[3];
    }
    for slot in rest.iter_mut() {
        let e = math::exp_f64(-*slot);
        let t = (1.0 - e) / (1.0 + e);
        *slot = t;
        prod *= t;
    }
    let prod_v = _mm256_set1_pd(prod);
    let (chunks, rest) = scratch.as_chunks_mut::<4>();
    for chunk in chunks.iter_mut() {
        let t = _mm256_loadu_pd(&*chunk);
        let p = _mm256_div_pd(prod_v, t);
        let mag = ln_f64_v3(_mm256_div_pd(_mm256_add_pd(one, p), _mm256_sub_pd(one, p)));
        _mm256_storeu_pd(chunk, mag);
    }
    for slot in rest.iter_mut() {
        let p = prod / *slot;
        *slot = math::ln_f64((1.0 + p) / (1.0 - p));
    }
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn validate_log_row_max_v3_inner(values: &[f32]) -> Option<f32> {
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let mut all_ok = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        let v = _mm256_loadu_ps(chunk);
        all_ok = _mm256_and_ps(all_ok, _mm256_cmp_ps::<_CMP_LT_OQ>(v, pinf));
        vmax = _mm256_max_ps(vmax, v);
    }
    if _mm256_movemask_ps(all_ok) != 0xFF {
        return None;
    }
    let hi = _mm256_extractf128_ps::<1>(vmax);
    let lo = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ps(m2, _mm_shuffle_ps::<0x01>(m2, m2));
    let mut max = _mm_cvtss_f32(m1);
    for &v in tail {
        if v.is_nan() || v == f32::INFINITY {
            return None;
        }
        if v > max {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        return None;
    }
    Some(max)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn validate_log_row_max_f32_v3(_token: X64V3Token, values: &[f32]) -> Option<f32> {
    validate_log_row_max_v3_inner(values)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn validate_and_normalize_log_in_place_f32_v3(
    _token: X64V3Token,
    values: &mut [f32],
) -> bool {
    let Some(max) = validate_log_row_max_v3_inner(values) else {
        return false;
    };
    let max_pd = _mm256_set1_pd(f64::from(max));
    let (chunks, rest) = values.as_chunks_mut::<4>();
    for chunk in chunks.iter_mut() {
        _mm_storeu_ps(chunk, normalize_4f32_v3(_mm_loadu_ps(&*chunk), max_pd));
    }
    if !rest.is_empty() {
        scalar::normalize_log_in_place_f32(rest, max);
    }
    true
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn normalize_4f32_v3(v: __m128, max_pd: __m256d) -> __m128 {
    let zero = _mm_setzero_ps();
    let ninf = _mm_set1_ps(f32::NEG_INFINITY);
    let neg_max = _mm_set1_ps(-f32::MAX);
    let is_orig_ninf = _mm_cmpeq_ps(v, ninf);
    let diff = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_cvtps_pd(v), max_pd));
    let is_diff_ninf = _mm_cmpeq_ps(diff, ninf);
    let is_zero = _mm_cmpeq_ps(diff, zero);
    let sat = _mm_blendv_ps(diff, neg_max, is_diff_ninf);
    let with_inf = _mm_blendv_ps(sat, ninf, is_orig_ninf);
    _mm_andnot_ps(is_zero, with_inf)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn normalize_log_into_f32_v3(
    _token: X64V3Token,
    src: &[f32],
    max: f32,
    dst: &mut [f32],
) {
    let max_pd = _mm256_set1_pd(f64::from(max));
    let (s_chunks, s_rest) = src.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks) {
        _mm_storeu_ps(dc, normalize_4f32_v3(_mm_loadu_ps(sc), max_pd));
    }
    scalar::normalize_log_into_f32(s_rest, max, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn normalize_log_in_place_f32_v3(_token: X64V3Token, values: &mut [f32], max: f32) {
    let max_pd = _mm256_set1_pd(f64::from(max));
    let (chunks, rest) = values.as_chunks_mut::<4>();
    for chunk in chunks.iter_mut() {
        _mm_storeu_ps(chunk, normalize_4f32_v3(_mm_loadu_ps(&*chunk), max_pd));
    }
    scalar::normalize_log_in_place_f32(rest, max);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn probabilities_to_log_f32_v3(
    _token: X64V3Token,
    probs: &[f32],
    max_p: f32,
    dst: &mut [f32],
) {
    let ln_max_scalar = math::ln_f64(f64::from(max_p));
    let ln_max = _mm256_set1_pd(ln_max_scalar);
    let zero = _mm_setzero_ps();
    let ninf = _mm_set1_ps(f32::NEG_INFINITY);
    let max_v = _mm_set1_ps(max_p);
    let (p_chunks, p_rest) = probs.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (pc, dc) in p_chunks.iter().zip(d_chunks) {
        let p = _mm_loadu_ps(pc);
        let is_zero = _mm_cmpeq_ps(p, zero);
        let is_max = _mm_cmpeq_ps(p, max_v);
        let diff = _mm256_cvtpd_ps(_mm256_sub_pd(ln_f64_v3(_mm256_cvtps_pd(p)), ln_max));
        let clean = _mm_andnot_ps(_mm_or_ps(is_max, _mm_cmpeq_ps(diff, zero)), diff);
        _mm_storeu_ps(dc, _mm_blendv_ps(clean, ninf, is_zero));
    }
    scalar::probabilities_to_log_f32(p_rest, max_p, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn log_to_probabilities_f32_v3(
    _token: X64V3Token,
    log: &[f32],
    max: f32,
    out: &mut [f32],
) {
    let max_f64 = f64::from(max);
    let max_pd = _mm256_set1_pd(max_f64);
    let cutoff = _mm256_set1_pd(-104.5);
    let zero_pd = _mm256_setzero_pd();
    let zero_ps = _mm_setzero_ps();
    let one_ps = _mm_set1_ps(1.0);
    let len = log.len();
    if len <= 256 {
        let mut buf = [0.0f64; 256];
        let mut sum = 0.0f64;
        let (l_chunks, l_rest) = log.as_chunks::<4>();
        let (b_chunks, b_rest) = buf[..len].as_chunks_mut::<4>();
        for (lc, bc) in l_chunks.iter().zip(b_chunks) {
            let shifted = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(lc)), max_pd);
            let valid = _mm256_cmp_pd::<_CMP_GT_OQ>(shifted, cutoff);
            let safe = _mm256_blendv_pd(zero_pd, shifted, valid);
            let e = _mm256_blendv_pd(zero_pd, exp_f64_v3(safe), valid);
            _mm256_storeu_pd(bc, e);
            sum += bc[0];
            sum += bc[1];
            sum += bc[2];
            sum += bc[3];
        }
        for (&v, slot) in l_rest.iter().zip(b_rest.iter_mut()) {
            if v != f32::NEG_INFINITY {
                let shifted = f64::from(v) - max_f64;
                if shifted > -104.5 {
                    let e = math::exp_f64(shifted);
                    *slot = e;
                    sum += e;
                }
            }
        }
        let inv_sum = 1.0 / sum;
        let inv_pd = _mm256_set1_pd(inv_sum);
        let (b_chunks, b_rest) = buf[..len].as_chunks::<4>();
        let (o_chunks, o_rest) = out.as_chunks_mut::<4>();
        for (bc, oc) in b_chunks.iter().zip(o_chunks) {
            let p = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(bc), inv_pd));
            _mm_storeu_ps(oc, _mm_max_ps(zero_ps, _mm_min_ps(one_ps, p)));
        }
        for (&e, dst) in b_rest.iter().zip(o_rest.iter_mut()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = ((e * inv_sum) as f32).clamp(0.0, 1.0);
            }
        }
        return;
    }

    let mut sum = 0.0f64;
    let (l_chunks, l_rest) = log.as_chunks::<4>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<4>();
    for (lc, oc) in l_chunks.iter().zip(o_chunks) {
        let shifted = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(lc)), max_pd);
        let valid = _mm256_cmp_pd::<_CMP_GT_OQ>(shifted, cutoff);
        let safe = _mm256_blendv_pd(zero_pd, shifted, valid);
        let e = _mm256_blendv_pd(zero_pd, exp_f64_v3(safe), valid);
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(&mut tmp, e);
        sum += tmp[0];
        sum += tmp[1];
        sum += tmp[2];
        sum += tmp[3];
        _mm_storeu_ps(oc, _mm256_cvtpd_ps(e));
    }
    for (&v, dst) in l_rest.iter().zip(o_rest.iter_mut()) {
        if v == f32::NEG_INFINITY {
            *dst = 0.0;
        } else {
            let shifted = f64::from(v) - max_f64;
            if shifted <= -104.5 {
                *dst = 0.0;
            } else {
                let e = math::exp_f64(shifted);
                sum += e;
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = e as f32;
                }
            }
        }
    }
    let inv_sum = 1.0 / sum;
    let inv_pd = _mm256_set1_pd(inv_sum);
    let (o_chunks, o_rest) = out.as_chunks_mut::<4>();
    for oc in o_chunks.iter_mut() {
        let p = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(&*oc)), inv_pd));
        _mm_storeu_ps(oc, _mm_max_ps(zero_ps, _mm_min_ps(one_ps, p)));
    }
    for dst in o_rest.iter_mut() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *dst = ((f64::from(*dst) * inv_sum) as f32).clamp(0.0, 1.0);
        }
    }
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn finish_quant_4f64_to_i32_v3(raw: __m256d, signed: __m256d, bound: f64, inf_i32: i32) -> __m128i {
    let neg_bound = _mm256_set1_pd(-bound);
    let pos_bound = _mm256_set1_pd(bound);
    let half = _mm256_set1_pd(0.5);
    let sign_mask = _mm256_set1_pd(F64_NEG_ZERO);
    let pinf = _mm256_set1_pd(f64::INFINITY);
    let ninf = _mm256_set1_pd(f64::NEG_INFINITY);
    let zero_i = _mm_setzero_si128();
    let pinf_i = _mm_set1_epi32(inf_i32);
    let ninf_i = _mm_set1_epi32(-inf_i32);

    let clamped = _mm256_max_pd(_mm256_min_pd(signed, pos_bound), neg_bound);
    let rounded_in = _mm256_cvtps_pd(_mm256_cvtpd_ps(clamped));
    let bias = _mm256_or_pd(half, _mm256_and_pd(sign_mask, rounded_in));
    let mut ints = _mm256_cvttpd_epi32(_mm256_add_pd(rounded_in, bias));

    let is_nan = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_UNORD_Q>(raw, raw));
    let is_p = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_EQ_OQ>(raw, pinf));
    let is_n = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_EQ_OQ>(raw, ninf));
    let m_nan = _mm_unpacklo_epi64(
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_castsi256_si128(is_nan)),
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_extracti128_si256::<1>(is_nan)),
    );
    let m_p = _mm_unpacklo_epi64(
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_castsi256_si128(is_p)),
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_extracti128_si256::<1>(is_p)),
    );
    let m_n = _mm_unpacklo_epi64(
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_castsi256_si128(is_n)),
        _mm_shuffle_epi32::<0b00_00_10_00>(_mm256_extracti128_si256::<1>(is_n)),
    );
    ints = _mm_blendv_epi8(ints, zero_i, m_nan);
    ints = _mm_blendv_epi8(ints, pinf_i, m_p);
    _mm_blendv_epi8(ints, ninf_i, m_n)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn quant_quasi_4f64_to_i32_v3(
    raw: __m256d,
    scale: __m256d,
    threshold: __m256d,
    growth: __m256d,
    bound: f64,
    inf_i32: i32,
) -> __m128i {
    let zero = _mm256_setzero_pd();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let sign_mask = _mm256_set1_pd(F64_NEG_ZERO);
    let scaled = _mm256_mul_pd(_mm256_and_pd(raw, abs_mask), scale);
    let in_lin = _mm256_cmp_pd::<_CMP_LE_OQ>(scaled, threshold);
    let high = _mm256_add_pd(
        threshold,
        _mm256_div_pd(_mm256_sub_pd(scaled, threshold), growth),
    );
    let mag = _mm256_blendv_pd(high, scaled, in_lin);
    let is_neg = _mm256_cmp_pd::<_CMP_LT_OQ>(raw, zero);
    let signed = _mm256_xor_pd(mag, _mm256_and_pd(is_neg, sign_mask));
    finish_quant_4f64_to_i32_v3(raw, signed, bound, inf_i32)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i8_v3(
    token: X64V3Token,
    scale: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm256_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let d0 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[0]));
        let d1 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[1]));
        let d2 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[2]));
        let d3 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[3]));
        let i0 = finish_quant_4f64_to_i32_v3(d0, _mm256_mul_pd(d0, scale_pd), 63.0, 127);
        let i1 = finish_quant_4f64_to_i32_v3(d1, _mm256_mul_pd(d1, scale_pd), 63.0, 127);
        let i2 = finish_quant_4f64_to_i32_v3(d2, _mm256_mul_pd(d2, scale_pd), 63.0, 127);
        let i3 = finish_quant_4f64_to_i32_v3(d3, _mm256_mul_pd(d3, scale_pd), 63.0, 127);
        _mm_storeu_si128(
            oc,
            _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)),
        );
    }
    uniform_quantize_i8_v2(token.v2(), scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i16_v3(
    token: X64V3Token,
    scale: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm256_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let d0 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[0]));
        let d1 = _mm256_cvtps_pd(_mm_loadu_ps(&quads[1]));
        let i0 = finish_quant_4f64_to_i32_v3(d0, _mm256_mul_pd(d0, scale_pd), 16_383.0, 32_767);
        let i1 = finish_quant_4f64_to_i32_v3(d1, _mm256_mul_pd(d1, scale_pd), 16_383.0, 32_767);
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    uniform_quantize_i16_v2(token.v2(), scale, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i8_v3(
    token: X64V3Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm256_set1_pd(f64::from(scale));
    let thr_pd = _mm256_set1_pd(f64::from(threshold));
    let growth_pd = _mm256_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[0])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i1 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[1])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i2 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[2])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i3 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[3])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        _mm_storeu_si128(
            oc,
            _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)),
        );
    }
    quasi_quantize_i8_v2(token.v2(), scale, threshold, growth, in_rest, out_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i16_v3(
    token: X64V3Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm256_set1_pd(f64::from(scale));
    let thr_pd = _mm256_set1_pd(f64::from(threshold));
    let growth_pd = _mm256_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<8>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (quads, _) = ic.as_chunks::<4>();
        let i0 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[0])),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        let i1 = quant_quasi_4f64_to_i32_v3(
            _mm256_cvtps_pd(_mm_loadu_ps(&quads[1])),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        _mm_storeu_si128(oc, _mm_packs_epi32(i0, i1));
    }
    quasi_quantize_i16_v2(token.v2(), scale, threshold, growth, in_rest, out_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn min_sum_striped_i8_v3_range(
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    col_start: usize,
    normalization: f32,
    offset: f32,
) {
    let zero = _mm256_setzero_si256();
    let pinf = _mm256_set1_epi8(127);
    let int_off = i8_int_offset(normalization, offset);
    let mut col = col_start;
    while col + 32 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<32>().expect("col + 32 <= lanes");
            let v = _mm256_loadu_si256(chunk);
            parity = _mm256_xor_si256(parity, _mm256_cmpgt_epi8(zero, v));
            let (fin, is_p, is_n) = canon_i8_v3(v);
            let mag = _mm256_blendv_epi8(_mm256_abs_epi8(fin), pinf, _mm256_or_si256(is_p, is_n));
            let lt1 = _mm256_cmpgt_epi8(min1, mag);
            let lt2 = _mm256_cmpgt_epi8(min2, mag);
            min2 = _mm256_blendv_epi8(_mm256_blendv_epi8(min2, mag, lt2), min1, lt1);
            min1 = _mm256_blendv_epi8(min1, mag, lt1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm256_set1_epi8(off);
            let adj1 = _mm256_max_epi8(zero, _mm256_sub_epi8(min1, off_v));
            let adj2 = _mm256_max_epi8(zero, _mm256_sub_epi8(min2, off_v));
            (
                _mm256_blendv_epi8(adj1, pinf, _mm256_cmpeq_epi8(min1, pinf)),
                _mm256_blendv_epi8(adj2, pinf, _mm256_cmpeq_epi8(min2, pinf)),
            )
        } else {
            let mut a1 = [0i8; 32];
            let mut a2 = [0i8; 32];
            _mm256_storeu_si256(&mut a1, min1);
            _mm256_storeu_si256(&mut a2, min2);
            for k in 0..32 {
                #[allow(clippy::cast_sign_loss)]
                {
                    a1[k] = adjusted_i8_mag(a1[k] as u8, normalization, offset);
                    a2[k] = adjusted_i8_mag(a2[k] as u8, normalization, offset);
                }
            }
            (_mm256_loadu_si256(&a1), _mm256_loadu_si256(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<32>()
                .expect("col + 32 <= lanes");
            let v = _mm256_loadu_si256(&*chunk);
            let (fin, is_p, is_n) = canon_i8_v3(v);
            let mag = _mm256_blendv_epi8(_mm256_abs_epi8(fin), pinf, _mm256_or_si256(is_p, is_n));
            let out_mag = _mm256_blendv_epi8(m1, m2, _mm256_cmpeq_epi8(mag, min1));
            let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi8(zero, v), parity);
            let signed = _mm256_sub_epi8(_mm256_xor_si256(out_mag, out_sign), out_sign);
            _mm256_storeu_si256(chunk, signed);
        }
        col += 32;
    }
    min_sum_striped_i8_v2_range(messages, degree, lanes, col, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i8_v3(
    _token: X64V3Token,
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
        return;
    }
    min_sum_striped_i8_v3_range(messages, degree, lanes, 0, normalization, offset);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn min_sum_striped_i16_v3_range(
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    col_start: usize,
    normalization: f32,
    offset: f32,
) {
    let zero = _mm256_setzero_si256();
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let int_off = i16_int_offset(normalization, offset);
    let mut col = col_start;
    while col + 16 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<16>().expect("col + 16 <= lanes");
            let v = _mm256_loadu_si256(chunk);
            parity = _mm256_xor_si256(parity, _mm256_cmpgt_epi16(zero, v));
            let is_inf = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
            let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
            let mag = _mm256_blendv_epi8(_mm256_abs_epi16(fin), pinf, is_inf);
            let lt1 = _mm256_cmpgt_epi16(min1, mag);
            let lt2 = _mm256_cmpgt_epi16(min2, mag);
            min2 = _mm256_blendv_epi8(_mm256_blendv_epi8(min2, mag, lt2), min1, lt1);
            min1 = _mm256_blendv_epi8(min1, mag, lt1);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm256_set1_epi16(off);
            let adj1 = _mm256_max_epi16(zero, _mm256_sub_epi16(min1, off_v));
            let adj2 = _mm256_max_epi16(zero, _mm256_sub_epi16(min2, off_v));
            (
                _mm256_blendv_epi8(adj1, pinf, _mm256_cmpeq_epi16(min1, pinf)),
                _mm256_blendv_epi8(adj2, pinf, _mm256_cmpeq_epi16(min2, pinf)),
            )
        } else {
            let mut a1 = [0i16; 16];
            let mut a2 = [0i16; 16];
            _mm256_storeu_si256(&mut a1, min1);
            _mm256_storeu_si256(&mut a2, min2);
            for k in 0..16 {
                a1[k] = adjusted_i16_mag(a1[k], normalization, offset);
                a2[k] = adjusted_i16_mag(a2[k], normalization, offset);
            }
            (_mm256_loadu_si256(&a1), _mm256_loadu_si256(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<16>()
                .expect("col + 16 <= lanes");
            let v = _mm256_loadu_si256(&*chunk);
            let is_inf = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
            let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
            let mag = _mm256_blendv_epi8(_mm256_abs_epi16(fin), pinf, is_inf);
            let out_mag = _mm256_blendv_epi8(m1, m2, _mm256_cmpeq_epi16(mag, min1));
            let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi16(zero, v), parity);
            let signed = _mm256_sub_epi16(_mm256_xor_si256(out_mag, out_sign), out_sign);
            _mm256_storeu_si256(chunk, signed);
        }
        col += 16;
    }
    min_sum_striped_i16_v2_range(messages, degree, lanes, col, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i16_v3(
    _token: X64V3Token,
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
        return;
    }
    min_sum_striped_i16_v3_range(messages, degree, lanes, 0, normalization, offset);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn min_sum_striped_f32_v3_range(
    token: X64V3Token,
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    col_start: usize,
    normalization: f32,
    offset: f32,
) {
    let zero = _mm256_setzero_ps();
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let neg_zero = _mm256_set1_ps(F32_NEG_ZERO);
    let mut col = col_start;
    while col + 8 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = zero;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<8>().expect("col + 8 <= lanes");
            let v = _mm256_loadu_ps(chunk);
            parity = _mm256_xor_ps(parity, _mm256_cmp_ps::<_CMP_LT_OQ>(v, zero));
            let mag = canon_abs_f32_v3(v);
            let lt1 = _mm256_cmp_ps::<_CMP_LT_OQ>(mag, min1);
            let lt2 = _mm256_cmp_ps::<_CMP_LT_OQ>(mag, min2);
            min2 = _mm256_blendv_ps(_mm256_blendv_ps(min2, mag, lt2), min1, lt1);
            min1 = _mm256_blendv_ps(min1, mag, lt1);
        }
        let mut a1 = [0.0f32; 8];
        let mut a2 = [0.0f32; 8];
        _mm256_storeu_ps(&mut a1, min1);
        _mm256_storeu_ps(&mut a2, min2);
        for k in 0..8 {
            a1[k] = adjusted_f32_mag(a1[k], normalization, offset);
            a2[k] = adjusted_f32_mag(a2[k], normalization, offset);
        }
        let m1 = _mm256_loadu_ps(&a1);
        let m2 = _mm256_loadu_ps(&a2);
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..].first_chunk_mut::<8>().expect("col + 8 <= lanes");
            let v = _mm256_loadu_ps(&*chunk);
            let mag = canon_abs_f32_v3(v);
            let out_mag = _mm256_blendv_ps(m1, m2, _mm256_cmp_ps::<_CMP_EQ_OQ>(mag, min1));
            let out_sign = _mm256_xor_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero), parity);
            let signed = _mm256_xor_ps(out_mag, _mm256_and_ps(out_sign, neg_zero));
            let non_zero = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(out_mag, zero), signed);
            _mm256_storeu_ps(chunk, non_zero);
        }
        col += 8;
    }
    if col < lanes {
        let _ = token;
        let rem = lanes - col;
        if rem >= 4 {
            // Tail 4..7 columns with V1 while preserving full `lanes` stride.
            let zero1 = _mm_setzero_ps();
            let pinf1 = _mm_set1_ps(f32::INFINITY);
            let neg_zero1 = _mm_set1_ps(F32_NEG_ZERO);
            let mut min1 = pinf1;
            let mut min2 = pinf1;
            let mut parity = zero1;
            for row in messages.chunks_exact(lanes) {
                let chunk = row[col..].first_chunk::<4>().expect("col + 4 <= lanes");
                let v = _mm_loadu_ps(chunk);
                parity = _mm_xor_ps(parity, _mm_cmplt_ps(v, zero1));
                let mag = canon_abs_f32_v1(v);
                let lt1 = _mm_cmplt_ps(mag, min1);
                let lt2 = _mm_cmplt_ps(mag, min2);
                min2 = select_ps_sse2(lt1, min1, select_ps_sse2(lt2, mag, min2));
                min1 = select_ps_sse2(lt1, mag, min1);
            }
            let mut a1 = [0.0f32; 4];
            let mut a2 = [0.0f32; 4];
            _mm_storeu_ps(&mut a1, min1);
            _mm_storeu_ps(&mut a2, min2);
            for k in 0..4 {
                a1[k] = adjusted_f32_mag(a1[k], normalization, offset);
                a2[k] = adjusted_f32_mag(a2[k], normalization, offset);
            }
            let m1 = _mm_loadu_ps(&a1);
            let m2 = _mm_loadu_ps(&a2);
            for row in messages.chunks_exact_mut(lanes) {
                let chunk = row[col..].first_chunk_mut::<4>().expect("col + 4 <= lanes");
                let v = _mm_loadu_ps(&*chunk);
                let mag = canon_abs_f32_v1(v);
                let out_mag = select_ps_sse2(_mm_cmpeq_ps(mag, min1), m2, m1);
                let out_sign = _mm_xor_ps(_mm_cmplt_ps(v, zero1), parity);
                let signed = _mm_xor_ps(out_mag, _mm_and_ps(out_sign, neg_zero1));
                let non_zero = _mm_andnot_ps(_mm_cmpeq_ps(out_mag, zero1), signed);
                _mm_storeu_ps(chunk, non_zero);
            }
            col += 4;
        }
        scalar::min_sum_striped_f32_range(
            messages,
            degree,
            lanes,
            col,
            lanes,
            normalization,
            offset,
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_f32_v3(
    token: X64V3Token,
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
        return;
    }
    min_sum_striped_f32_v3_range(token, messages, degree, lanes, 0, normalization, offset);
}

// ============================================================================
// V4 (AVX-512F/BW/VL) kernels
// ============================================================================

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn canon_i8_v4(x: __m512i) -> (__m512i, __mmask64, __mmask64) {
    let pinf = _mm512_set1_epi8(127);
    let ninf = _mm512_set1_epi8(-127);
    let lo = _mm512_set1_epi8(-63);
    let hi = _mm512_set1_epi8(63);
    let is_p = _mm512_cmpeq_epi8_mask(x, pinf);
    let is_n = _mm512_cmpeq_epi8_mask(x, ninf);
    let fin = _mm512_max_epi8(lo, _mm512_min_epi8(hi, x));
    (fin, is_p, is_n)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_v4(token: X64V4Token, values: &mut [i8]) {
    let pinf = _mm512_set1_epi8(127);
    let ninf = _mm512_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks_mut::<64>();
    for chunk in chunks {
        let (fin, is_p, is_n) = canon_i8_v4(_mm512_loadu_epi8(&*chunk));
        let res = _mm512_mask_mov_epi8(fin, is_p, pinf);
        let res = _mm512_mask_mov_epi8(res, is_n, ninf);
        _mm512_storeu_epi8(chunk, res);
    }
    if !rest.is_empty() {
        canonicalize_i8_v3(token.v3(), rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_v4(token: X64V4Token, dst: &mut [i8], src: &[i8]) {
    let pinf = _mm512_set1_epi8(127);
    let ninf = _mm512_set1_epi8(-127);
    let lo = _mm512_set1_epi8(-63);
    let hi = _mm512_set1_epi8(63);
    let zero = _mm512_setzero_si512();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<64>();
    let (s_chunks, s_rest) = src.as_chunks::<64>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v4(_mm512_loadu_epi8(&*dc));
        let (sf, sp, sn) = canon_i8_v4(_mm512_loadu_epi8(sc));
        let sum = _mm512_max_epi8(lo, _mm512_min_epi8(hi, _mm512_adds_epi8(df, sf)));
        let has_p = dp | sp;
        let has_n = dn | sn;
        let cancel = has_p & has_n;
        let res = _mm512_mask_mov_epi8(sum, has_p, pinf);
        let res = _mm512_mask_mov_epi8(res, has_n, ninf);
        let res = _mm512_mask_mov_epi8(res, cancel, zero);
        _mm512_storeu_epi8(dc, res);
    }
    if !d_rest.is_empty() {
        add_assign_i8_v3(token.v3(), d_rest, s_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_v4(token: X64V4Token, dst: &mut [i8], src: &[i8]) {
    let zero = _mm512_setzero_si512();
    let pinf = _mm512_set1_epi8(127);
    let ninf = _mm512_set1_epi8(-127);
    let lo = _mm512_set1_epi8(-63);
    let hi = _mm512_set1_epi8(63);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<64>();
    let (s_chunks, s_rest) = src.as_chunks::<64>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_v4(_mm512_loadu_epi8(&*dc));
        let (sf, sp, sn) = canon_i8_v4(_mm512_loadu_epi8(sc));
        let diff = _mm512_max_epi8(
            lo,
            _mm512_min_epi8(hi, _mm512_adds_epi8(df, _mm512_sub_epi8(zero, sf))),
        );
        let has_p = dp | sn;
        let has_n = dn | sp;
        let cancel = has_p & has_n;
        let res = _mm512_mask_mov_epi8(diff, has_p, pinf);
        let res = _mm512_mask_mov_epi8(res, has_n, ninf);
        let res = _mm512_mask_mov_epi8(res, cancel, zero);
        _mm512_storeu_epi8(dc, res);
    }
    if !d_rest.is_empty() {
        sub_assign_i8_v3(token.v3(), d_rest, s_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i16_v4(token: X64V4Token, dst: &mut [i16], src: &[i16]) {
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let zero = _mm512_setzero_si512();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm512_loadu_epi16(&*dc);
        let sv = _mm512_loadu_epi16(sc);
        let dp = _mm512_cmpeq_epi16_mask(dv, pinf);
        let dn = _mm512_cmpeq_epi16_mask(dv, ninf);
        let sp = _mm512_cmpeq_epi16_mask(sv, pinf);
        let sn = _mm512_cmpeq_epi16_mask(sv, ninf);
        let df = _mm512_max_epi16(lo, _mm512_min_epi16(hi, dv));
        let sf = _mm512_max_epi16(lo, _mm512_min_epi16(hi, sv));
        let sum = _mm512_max_epi16(lo, _mm512_min_epi16(hi, _mm512_adds_epi16(df, sf)));
        let has_p = dp | sp;
        let has_n = dn | sn;
        let cancel = has_p & has_n;
        let res = _mm512_mask_mov_epi16(sum, has_p, pinf);
        let res = _mm512_mask_mov_epi16(res, has_n, ninf);
        let res = _mm512_mask_mov_epi16(res, cancel, zero);
        _mm512_storeu_epi16(dc, res);
    }
    if !d_rest.is_empty() {
        add_assign_i16_v3(token.v3(), d_rest, s_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i16_v4(token: X64V4Token, dst: &mut [i16], src: &[i16]) {
    let zero = _mm512_setzero_si512();
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = _mm512_loadu_epi16(&*dc);
        let sv = _mm512_loadu_epi16(sc);
        let dp = _mm512_cmpeq_epi16_mask(dv, pinf);
        let dn = _mm512_cmpeq_epi16_mask(dv, ninf);
        let sp = _mm512_cmpeq_epi16_mask(sv, pinf);
        let sn = _mm512_cmpeq_epi16_mask(sv, ninf);
        let df = _mm512_max_epi16(lo, _mm512_min_epi16(hi, dv));
        let sf = _mm512_max_epi16(lo, _mm512_min_epi16(hi, sv));
        let diff = _mm512_max_epi16(
            lo,
            _mm512_min_epi16(hi, _mm512_adds_epi16(df, _mm512_sub_epi16(zero, sf))),
        );
        let has_p = dp | sn;
        let has_n = dn | sp;
        let cancel = has_p & has_n;
        let res = _mm512_mask_mov_epi16(diff, has_p, pinf);
        let res = _mm512_mask_mov_epi16(res, has_n, ninf);
        let res = _mm512_mask_mov_epi16(res, cancel, zero);
        _mm512_storeu_epi16(dc, res);
    }
    if !d_rest.is_empty() {
        sub_assign_i16_v3(token.v3(), d_rest, s_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i8_v4(token: X64V4Token, values: &[i8]) -> bool {
    let pinf = _mm512_set1_epi8(127);
    let ninf = _mm512_set1_epi8(-127);
    let (chunks, rest) = values.as_chunks::<64>();
    for chunk in chunks {
        let v = _mm512_loadu_epi8(chunk);
        let m = _mm512_cmpeq_epi8_mask(v, pinf) | _mm512_cmpeq_epi8_mask(v, ninf);
        if m != 0 {
            return false;
        }
    }
    all_finite_i8_v3(token.v3(), rest)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i16_v4(token: X64V4Token, values: &[i16]) -> bool {
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let (chunks, rest) = values.as_chunks::<32>();
    for chunk in chunks {
        let v = _mm512_loadu_epi16(chunk);
        let m = _mm512_cmpeq_epi16_mask(v, pinf) | _mm512_cmpeq_epi16_mask(v, ninf);
        if m != 0 {
            return false;
        }
    }
    all_finite_i16_v3(token.v3(), rest)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i16_v4(token: X64V4Token, values: &mut [i16]) {
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let (chunks, rest) = values.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm512_loadu_epi16(&*chunk);
        let is_p = _mm512_cmpeq_epi16_mask(v, pinf);
        let is_n = _mm512_cmpeq_epi16_mask(v, ninf);
        let fin = _mm512_max_epi16(lo, _mm512_min_epi16(hi, v));
        let res = _mm512_mask_mov_epi16(fin, is_p, pinf);
        let res = _mm512_mask_mov_epi16(res, is_n, ninf);
        _mm512_storeu_epi16(chunk, res);
    }
    if !rest.is_empty() {
        canonicalize_i16_v3(token.v3(), rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i8_v4(token: X64V4Token, values: &[i8], bits: &mut [u8]) {
    if values.len() <= 64 {
        hard_into_i8_v3(token.v3(), values, bits);
        return;
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi8(1);
    let (v_chunks, v_rest) = values.as_chunks::<64>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<64>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi8(vc);
        let m = _mm512_cmplt_epi8_mask(v, zero);
        _mm512_storeu_epi8(bc, _mm512_maskz_mov_epi8(m, one));
    }
    if !v_rest.is_empty() {
        hard_into_i8_v3(token.v3(), v_rest, b_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i16_v4(token: X64V4Token, values: &[i16], bits: &mut [u8]) {
    let zero = _mm512_setzero_si512();
    let one = _mm256_set1_epi8(1);
    let (v_chunks, v_rest) = values.as_chunks::<32>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<32>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi16(vc);
        let m = _mm512_cmplt_epi16_mask(v, zero);
        _mm256_storeu_epi8(bc, _mm256_maskz_mov_epi8(m, one));
    }
    if !v_rest.is_empty() {
        hard_into_i16_v3(token.v3(), v_rest, b_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_v4(token: X64V4Token, values: &[i8], out: &mut [i8]) {
    let pinf = _mm512_set1_epi8(127);
    let (v_chunks, v_rest) = values.as_chunks::<64>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<64>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_v4(_mm512_loadu_epi8(vc));
        let abs = _mm512_abs_epi8(fin);
        let res = _mm512_mask_mov_epi8(abs, is_p | is_n, pinf);
        _mm512_storeu_epi8(oc, res);
    }
    if !v_rest.is_empty() {
        magnitudes_into_i8_v3(token.v3(), v_rest, o_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i16_v4(token: X64V4Token, values: &[i16], out: &mut [i16]) {
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let (v_chunks, v_rest) = values.as_chunks::<32>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<32>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let v = _mm512_loadu_epi16(vc);
        let is_inf = _mm512_cmpeq_epi16_mask(v, pinf) | _mm512_cmpeq_epi16_mask(v, ninf);
        let fin = _mm512_max_epi16(lo, _mm512_min_epi16(hi, v));
        let abs = _mm512_abs_epi16(fin);
        _mm512_storeu_epi16(oc, _mm512_mask_mov_epi16(abs, is_inf, pinf));
    }
    if !v_rest.is_empty() {
        magnitudes_into_i16_v3(token.v3(), v_rest, o_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_v4(
    token: X64V4Token,
    messages: &mut [i8],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 64 {
        min_sum_i8_v3(token.v3(), messages, normalization, offset);
        return;
    }
    let pinf = _mm512_set1_epi8(127);
    let zero = _mm512_setzero_si512();
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut parity_bits = 0u64;
    let (in_chunks, in_tail) = messages.as_chunks::<64>();
    for (idx, chunk) in in_chunks.iter().enumerate() {
        let pos = idx * 64;
        let v = _mm512_loadu_epi8(chunk);
        parity_bits ^= _mm512_cmplt_epi8_mask(v, zero);
        let (fin, is_p, is_n) = canon_i8_v4(v);
        let mags = _mm512_mask_mov_epi8(_mm512_abs_epi8(fin), is_p | is_n, pinf);
        update_min2_u8x16(
            _mm512_castsi512_si128(mags),
            pos,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u8x16(
            _mm512_extracti32x4_epi32::<1>(mags),
            pos + 16,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u8x16(
            _mm512_extracti32x4_epi32::<2>(mags),
            pos + 32,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u8x16(
            _mm512_extracti32x4_epi32::<3>(mags),
            pos + 48,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
    }
    let mut negative_parity = (parity_bits.count_ones() & 1) != 0;
    if !in_tail.is_empty() {
        i8_check_state_v3_tail(
            in_tail,
            in_chunks.len() * 64,
            &mut min1,
            &mut min2,
            &mut min_index,
            &mut negative_parity,
        );
    }
    #[allow(clippy::cast_possible_truncation)]
    let state = I8CheckState {
        min_index,
        min1: min1 as u8,
        min2: min2 as u8,
        negative_parity,
    };

    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let m1_vec = _mm512_set1_epi8(m1);
    let parity = _mm512_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let neg1 = _mm512_set1_epi8(-1);
    let min_was_neg = messages[state.min_index] < 0;
    let (chunks, rest) = messages.as_chunks_mut::<64>();
    let tail_start = chunks.len() * 64;
    for chunk in chunks.iter_mut() {
        let input = _mm512_loadu_epi8(&*chunk);
        let is_neg = _mm512_cmplt_epi8_mask(input, zero);
        let out_sign = _mm512_xor_si512(_mm512_maskz_mov_epi8(is_neg, neg1), parity);
        let signed = _mm512_sub_epi8(_mm512_xor_si512(m1_vec, out_sign), out_sign);
        _mm512_storeu_epi8(chunk, signed);
    }
    if !rest.is_empty() {
        let mut dummy_state = state;
        dummy_state.min_index = usize::MAX;
        write_i8_v3_tail(rest, tail_start, dummy_state, normalization, offset);
    }
    messages[state.min_index] = if state.negative_parity ^ min_was_neg {
        -m2
    } else {
        m2
    };
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i16_v4(
    token: X64V4Token,
    messages: &mut [i16],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 128 {
        min_sum_i16_v3(token.v3(), messages, normalization, offset);
        return;
    }
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let zero = _mm512_setzero_si512();
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut parity_bits = 0u32;
    let (in_chunks, in_tail) = messages.as_chunks::<32>();
    for (idx, chunk) in in_chunks.iter().enumerate() {
        let pos = idx * 32;
        let v = _mm512_loadu_epi16(chunk);
        parity_bits ^= _mm512_cmplt_epi16_mask(v, zero);
        let is_inf = _mm512_cmpeq_epi16_mask(v, pinf) | _mm512_cmpeq_epi16_mask(v, ninf);
        let fin = _mm512_max_epi16(lo, _mm512_min_epi16(hi, v));
        let mags = _mm512_mask_mov_epi16(_mm512_abs_epi16(fin), is_inf, pinf);
        update_min2_u16x8(
            _mm512_castsi512_si128(mags),
            pos,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u16x8(
            _mm512_extracti32x4_epi32::<1>(mags),
            pos + 8,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u16x8(
            _mm512_extracti32x4_epi32::<2>(mags),
            pos + 16,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u16x8(
            _mm512_extracti32x4_epi32::<3>(mags),
            pos + 24,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
    }
    let mut negative_parity = (parity_bits.count_ones() & 1) != 0;
    if !in_tail.is_empty() {
        i16_check_state_v3_tail(
            in_tail,
            in_chunks.len() * 32,
            &mut min1,
            &mut min2,
            &mut min_index,
            &mut negative_parity,
        );
    }
    #[allow(clippy::cast_possible_wrap)]
    let state = I16CheckState {
        min_index,
        min1: min1 as i16,
        min2: min2 as i16,
        negative_parity,
    };

    let m1 = adjusted_i16_mag(state.min1, normalization, offset);
    let m2 = adjusted_i16_mag(state.min2, normalization, offset);
    let m1_vec = _mm512_set1_epi16(m1);
    let parity = _mm512_set1_epi16(if state.negative_parity { -1 } else { 0 });
    let neg1 = _mm512_set1_epi16(-1);
    let min_was_neg = messages[state.min_index] < 0;
    let (chunks, rest) = messages.as_chunks_mut::<32>();
    let tail_start = chunks.len() * 32;
    for chunk in chunks.iter_mut() {
        let input = _mm512_loadu_epi16(&*chunk);
        let is_neg = _mm512_cmplt_epi16_mask(input, zero);
        let out_sign = _mm512_xor_si512(_mm512_maskz_mov_epi16(is_neg, neg1), parity);
        let signed = _mm512_sub_epi16(_mm512_xor_si512(m1_vec, out_sign), out_sign);
        _mm512_storeu_epi16(chunk, signed);
    }
    if !rest.is_empty() {
        let mut dummy_state = state;
        dummy_state.min_index = usize::MAX;
        write_i16_v3_tail(rest, tail_start, dummy_state, normalization, offset);
    }
    messages[state.min_index] = if state.negative_parity ^ min_was_neg {
        -m2
    } else {
        m2
    };
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn wht16_in_reg_v4(x: __m512) -> __m512 {
    // Stage half = 1.
    let e1 = _mm512_permute_ps::<0b10_10_00_00>(x);
    let o1 = _mm512_permute_ps::<0b11_11_01_01>(x);
    let y = _mm512_mask_sub_ps(_mm512_add_ps(e1, o1), 0xAAAA, e1, o1);
    // Stage half = 2.
    let e2 = _mm512_permute_ps::<0b01_00_01_00>(y);
    let o2 = _mm512_permute_ps::<0b11_10_11_10>(y);
    let z = _mm512_mask_sub_ps(_mm512_add_ps(e2, o2), 0xCCCC, e2, o2);
    // Stage half = 4.
    let e4 = _mm512_shuffle_f32x4::<0b10_10_00_00>(z, z);
    let o4 = _mm512_shuffle_f32x4::<0b11_11_01_01>(z, z);
    let w = _mm512_mask_sub_ps(_mm512_add_ps(e4, o4), 0xF0F0, e4, o4);
    // Stage half = 8.
    let e8 = _mm512_shuffle_f32x4::<0b01_00_01_00>(w, w);
    let o8 = _mm512_shuffle_f32x4::<0b11_10_11_10>(w, w);
    _mm512_mask_sub_ps(_mm512_add_ps(e8, o8), 0xFF00, e8, o8)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn hadamard_f32_v4_core(token: X64V4Token, values: &mut [f32], inv: Option<f32>) {
    let len = values.len();
    debug_assert!(len != 0 && len.is_power_of_two());
    if len < 16 {
        hadamard_f32_v3_core(values, inv);
        let _ = token;
        return;
    }
    if len == 16 {
        let chunk = values.first_chunk_mut::<16>().expect("len == 16");
        let mut res = wht16_in_reg_v4(_mm512_loadu_ps(&*chunk));
        if let Some(scale) = inv {
            res = _mm512_mul_ps(res, _mm512_set1_ps(scale));
        }
        _mm512_storeu_ps(chunk, res);
        return;
    }
    let scale_v = inv.map(|s| _mm512_set1_ps(s));
    let (blocks, _) = values.as_chunks_mut::<32>();
    for block in blocks {
        let (pair, _) = block.as_chunks_mut::<16>();
        let a = wht16_in_reg_v4(_mm512_loadu_ps(&pair[0]));
        let b = wht16_in_reg_v4(_mm512_loadu_ps(&pair[1]));
        let mut sum = _mm512_add_ps(a, b);
        let mut diff = _mm512_sub_ps(a, b);
        if len == 32
            && let Some(sv) = scale_v
        {
            sum = _mm512_mul_ps(sum, sv);
            diff = _mm512_mul_ps(diff, sv);
        }
        _mm512_storeu_ps(&mut pair[0], sum);
        _mm512_storeu_ps(&mut pair[1], diff);
    }
    let mut half = 32usize;
    while half < len {
        let is_final = half * 2 == len;
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            let (l_chunks, _) = left.as_chunks_mut::<16>();
            let (r_chunks, _) = right.as_chunks_mut::<16>();
            if is_final && let Some(sv) = scale_v {
                for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                    let a = _mm512_loadu_ps(&*lc);
                    let b = _mm512_loadu_ps(&*rc);
                    _mm512_storeu_ps(lc, _mm512_mul_ps(_mm512_add_ps(a, b), sv));
                    _mm512_storeu_ps(rc, _mm512_mul_ps(_mm512_sub_ps(a, b), sv));
                }
            } else {
                for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                    let a = _mm512_loadu_ps(&*lc);
                    let b = _mm512_loadu_ps(&*rc);
                    _mm512_storeu_ps(lc, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(rc, _mm512_sub_ps(a, b));
                }
            }
        }
        half *= 2;
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_v4(token: X64V4Token, values: &mut [f32]) {
    hadamard_f32_v4_core(token, values, None);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn inverse_hadamard_f32_v4(token: X64V4Token, values: &mut [f32], inv: f32) {
    hadamard_f32_v4_core(token, values, Some(inv));
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn canon_f32_v4(v: __m512) -> __m512 {
    let zero = _mm512_setzero_ps();
    let max_v = _mm512_set1_ps(F32_MAX_VAL);
    let min_v = _mm512_set1_ps(-F32_MAX_VAL);
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let is_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
    let is_zero = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v, zero);
    let abs_v = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
    let is_inf = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(abs_v, pinf);
    let clamped = _mm512_max_ps(_mm512_min_ps(v, max_v), min_v);
    let with_inf = _mm512_mask_blend_ps(is_inf, clamped, v);
    _mm512_maskz_mov_ps(!(is_nan | is_zero), with_inf)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn canon_abs_f32_v4(v: __m512) -> __m512 {
    let max_v = _mm512_set1_ps(F32_MAX_VAL);
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let is_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
    let abs_v = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
    let is_inf = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(abs_v, pinf);
    let clamped = _mm512_min_ps(abs_v, max_v);
    _mm512_maskz_mov_ps(!is_nan, _mm512_mask_blend_ps(is_inf, clamped, pinf))
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_f32_v4(token: X64V4Token, values: &mut [f32]) {
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        _mm512_storeu_ps(chunk, canon_f32_v4(_mm512_loadu_ps(&*chunk)));
    }
    canonicalize_f32_v3(token.v3(), rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_f32_v4(token: X64V4Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v4(_mm512_loadu_ps(&*dc));
        let b = canon_f32_v4(_mm512_loadu_ps(sc));
        let sum = canon_f32_v4(_mm512_add_ps(a, b));
        let has_p =
            _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, pinf) | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, pinf);
        let has_n =
            _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, ninf) | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, ninf);
        let cancel = has_p & has_n;
        let res = _mm512_mask_blend_ps(has_p, sum, pinf);
        let res = _mm512_mask_blend_ps(has_n, res, ninf);
        _mm512_storeu_ps(dc, _mm512_maskz_mov_ps(!cancel, res));
    }
    add_assign_f32_v3(token.v3(), d_rest, s_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_f32_v4(token: X64V4Token, dst: &mut [f32], src: &[f32]) {
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
    let sign_bit = _mm512_set1_epi32(0x8000_0000_u32 as i32);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let a = canon_f32_v4(_mm512_loadu_ps(&*dc));
        let b = canon_f32_v4(_mm512_loadu_ps(sc));
        let nb = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b), sign_bit));
        let sum = canon_f32_v4(_mm512_add_ps(a, nb));
        let has_p =
            _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, pinf) | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, ninf);
        let has_n =
            _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, ninf) | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, pinf);
        let cancel = has_p & has_n;
        let res = _mm512_mask_blend_ps(has_p, sum, pinf);
        let res = _mm512_mask_blend_ps(has_n, res, ninf);
        _mm512_storeu_ps(dc, _mm512_maskz_mov_ps(!cancel, res));
    }
    sub_assign_f32_v3(token.v3(), d_rest, s_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_f32_v4(token: X64V4Token, values: &[f32]) -> bool {
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let (chunks, rest) = values.as_chunks::<16>();
    for chunk in chunks {
        let abs_v = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(_mm512_loadu_ps(chunk)),
            abs_mask,
        ));
        if _mm512_cmp_ps_mask::<_CMP_LT_OQ>(abs_v, pinf) != 0xFFFF {
            return false;
        }
    }
    all_finite_f32_v3(token.v3(), rest)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn find_first_zero_f32_v4_inner(values: &[f32]) -> Option<usize> {
    let zero = _mm512_setzero_ps();
    let (chunks, rest) = values.as_chunks::<16>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let mask = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_loadu_ps(chunk), zero);
        if mask != 0 {
            return Some(idx * 16 + mask.trailing_zeros() as usize);
        }
    }
    scalar::find_first_zero_f32(rest).map(|rel| chunks.len() * 16 + rel)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn find_first_zero_f32_v4(_token: X64V4Token, values: &[f32]) -> Option<usize> {
    find_first_zero_f32_v4_inner(values)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn argmax_zero_rows_f32_v4<T, F: Fn(usize) -> T>(
    _token: X64V4Token,
    values: &[f32],
    order: usize,
    out: &mut [T],
    convert: F,
) {
    for (row, dst) in values.chunks_exact(order).zip(out.iter_mut()) {
        let best = find_first_zero_f32_v4_inner(row)
            .expect("validated normalized q-ary row contains exact 0.0 maximum");
        *dst = convert(best);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_f32_v4(token: X64V4Token, values: &[f32], out: &mut [f32]) {
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        _mm512_storeu_ps(oc, canon_abs_f32_v4(_mm512_loadu_ps(vc)));
    }
    magnitudes_into_f32_v3(token.v3(), v_rest, o_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_f32_v4(
    token: X64V4Token,
    messages: &mut [f32],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 16 {
        min_sum_f32_v3(token.v3(), messages, normalization, offset);
        return;
    }
    let zero = _mm512_setzero_ps();
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut min_index = 0usize;
    let mut parity_bits = 0u32;
    let mut vmin2 = _mm512_set1_ps(min2);
    let (chunks, tail) = messages.as_chunks::<16>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let v = _mm512_loadu_ps(chunk);
        parity_bits ^= u32::from(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero));
        let mag = canon_abs_f32_v4(v);
        if _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, vmin2) != 0 {
            let mut tmp = [0.0f32; 16];
            _mm512_storeu_ps(&mut tmp, mag);
            update_min2_f32_slice(&tmp, idx * 16, &mut min1, &mut min2, &mut min_index);
            vmin2 = _mm512_set1_ps(min2);
        }
    }
    min_sum_f32_v3_state(
        tail,
        chunks.len() * 16,
        &mut min1,
        &mut min2,
        &mut min_index,
        &mut parity_bits,
    );
    let negative_parity = (parity_bits.count_ones() & 1) != 0;
    let m1 = adjusted_f32_mag(min1, normalization, offset);
    let m2 = adjusted_f32_mag(min2, normalization, offset);
    let m1_pos = if m1.is_infinite() { f32::INFINITY } else { m1 };
    let m1_neg = if m1 == 0.0 { 0.0 } else { -m1 };
    let m1_pos_v = _mm512_set1_ps(m1_pos);
    let m1_neg_v = _mm512_set1_ps(m1_neg);
    let parity_mask: __mmask16 = if negative_parity { 0xFFFF } else { 0 };
    let min_was_neg = messages[min_index] < 0.0;
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    for chunk in chunks.iter_mut() {
        let v = _mm512_loadu_ps(&*chunk);
        let out_neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero) ^ parity_mask;
        _mm512_storeu_ps(chunk, _mm512_mask_blend_ps(out_neg, m1_pos_v, m1_neg_v));
    }
    write_f32_v3(rest, m1_pos, m1_neg, negative_parity);
    messages[min_index] = if negative_parity ^ min_was_neg {
        if m2 == 0.0 { 0.0 } else { -m2 }
    } else if m2.is_infinite() {
        f32::INFINITY
    } else {
        m2
    };
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn exp_f64_v4(x: __m512d) -> __m512d {
    let scaled = _mm512_mul_pd(x, _mm512_set1_pd(core::f64::consts::LOG2_E));
    let bias_bits = _mm512_or_si512(
        _mm512_castpd_si512(_mm512_set1_pd(0.5)),
        _mm512_and_si512(
            _mm512_set1_epi64(F64_NEG_ZERO.to_bits() as i64),
            _mm512_castpd_si512(scaled),
        ),
    );
    let k_i32 = _mm512_cvttpd_epi32(_mm512_add_pd(scaled, _mm512_castsi512_pd(bias_bits)));
    let k = _mm512_cvtepi32_pd(k_i32);
    let r = _mm512_sub_pd(
        _mm512_sub_pd(x, _mm512_mul_pd(k, _mm512_set1_pd(core::f64::consts::LN_2))),
        _mm512_mul_pd(k, _mm512_set1_pd(math::LN2_LO)),
    );
    let r2 = _mm512_mul_pd(r, r);
    let r4 = _mm512_mul_pd(r2, r2);
    let r8 = _mm512_mul_pd(r4, r4);
    let p01 = _mm512_add_pd(_mm512_set1_pd(1.0), r);
    let p23 = _mm512_add_pd(
        _mm512_set1_pd(0.5),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 6.0)),
    );
    let p45 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 24.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 120.0)),
    );
    let p67 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 720.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 5_040.0)),
    );
    let p89 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 40_320.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 362_880.0)),
    );
    let p10 = _mm512_set1_pd(1.0 / 3_628_800.0);
    let q03 = _mm512_add_pd(p01, _mm512_mul_pd(r2, p23));
    let q47 = _mm512_add_pd(p45, _mm512_mul_pd(r2, p67));
    let poly = _mm512_add_pd(
        _mm512_add_pd(q03, _mm512_mul_pd(r4, q47)),
        _mm512_mul_pd(r8, _mm512_add_pd(p89, _mm512_mul_pd(r2, p10))),
    );
    let k_i64 = _mm512_cvtepi32_epi64(k_i32);
    let pow2_bits = _mm512_slli_epi64::<52>(_mm512_add_epi64(_mm512_set1_epi64(1023), k_i64));
    _mm512_mul_pd(poly, _mm512_castsi512_pd(pow2_bits))
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn ln_f64_v4(x: __m512d) -> __m512d {
    let bits = _mm512_castpd_si512(x);
    let exp_raw = _mm512_srli_epi64::<52>(bits);
    let mant_bits = _mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi64(0x000F_FFFF_FFFF_FFFF)),
        _mm512_set1_epi64(0x3FF0_0000_0000_0000),
    );
    let mut mant = _mm512_castsi512_pd(mant_bits);
    let ge = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mant, _mm512_set1_pd(core::f64::consts::SQRT_2));
    mant = _mm512_mask_blend_pd(ge, mant, _mm512_mul_pd(mant, _mm512_set1_pd(0.5)));
    let exp_base = _mm512_sub_epi64(exp_raw, _mm512_set1_epi64(1023));
    let exp_i64 = _mm512_mask_add_epi64(exp_base, ge, exp_base, _mm512_set1_epi64(1));
    let exp_f64 = _mm512_sub_pd(
        _mm512_castsi512_pd(_mm512_add_epi64(
            exp_i64,
            _mm512_set1_epi64(F64_INT_MAGIC_BITS),
        )),
        _mm512_set1_pd(F64_INT_MAGIC),
    );

    let one = _mm512_set1_pd(1.0);
    let u = _mm512_div_pd(_mm512_sub_pd(mant, one), _mm512_add_pd(mant, one));
    let u2 = _mm512_mul_pd(u, u);
    let u4 = _mm512_mul_pd(u2, u2);
    let u8 = _mm512_mul_pd(u4, u4);
    let q0 = _mm512_add_pd(one, _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 3.0)));
    let q1 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 5.0),
        _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 7.0)),
    );
    let q2 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 9.0),
        _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 11.0)),
    );
    let q3 = _mm512_set1_pd(1.0 / 13.0);
    let series = _mm512_mul_pd(
        u,
        _mm512_add_pd(
            _mm512_add_pd(q0, _mm512_mul_pd(u4, q1)),
            _mm512_mul_pd(u8, _mm512_add_pd(q2, _mm512_mul_pd(u4, q3))),
        ),
    );
    _mm512_add_pd(
        _mm512_mul_pd(_mm512_set1_pd(2.0), series),
        _mm512_mul_pd(exp_f64, _mm512_set1_pd(core::f64::consts::LN_2)),
    )
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn spa_fast_f64_v4(token: X64V4Token, scratch: &mut [f64]) {
    let one = _mm512_set1_pd(1.0);
    let neg_bit = _mm512_set1_epi64(F64_NEG_ZERO.to_bits() as i64);
    let mut prod = 1.0f64;
    let (chunks, rest) = scratch.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        let abs_v = _mm512_loadu_pd(&*chunk);
        let neg_v = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(abs_v), neg_bit));
        let e = exp_f64_v4(neg_v);
        let t = _mm512_div_pd(_mm512_sub_pd(one, e), _mm512_add_pd(one, e));
        _mm512_storeu_pd(chunk, t);
        for &val in chunk.iter() {
            prod *= val;
        }
    }
    let _ = token;
    let one4 = _mm256_set1_pd(1.0);
    let neg_zero4 = _mm256_set1_pd(F64_NEG_ZERO);
    let (r_chunks, r_tail) = rest.as_chunks_mut::<4>();
    for chunk in r_chunks.iter_mut() {
        let abs_v = _mm256_loadu_pd(&*chunk);
        let e = exp_f64_v3(_mm256_xor_pd(abs_v, neg_zero4));
        let t = _mm256_div_pd(_mm256_sub_pd(one4, e), _mm256_add_pd(one4, e));
        _mm256_storeu_pd(chunk, t);
        for &val in chunk.iter() {
            prod *= val;
        }
    }
    for slot in r_tail.iter_mut() {
        let e = math::exp_f64(-*slot);
        let t = (1.0 - e) / (1.0 + e);
        *slot = t;
        prod *= t;
    }

    let prod_v = _mm512_set1_pd(prod);
    let (chunks, rest) = scratch.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        let t = _mm512_loadu_pd(&*chunk);
        let p = _mm512_div_pd(prod_v, t);
        let mag = ln_f64_v4(_mm512_div_pd(_mm512_add_pd(one, p), _mm512_sub_pd(one, p)));
        _mm512_storeu_pd(chunk, mag);
    }
    let prod4 = _mm256_set1_pd(prod);
    let (r_chunks, r_tail) = rest.as_chunks_mut::<4>();
    for chunk in r_chunks.iter_mut() {
        let t = _mm256_loadu_pd(&*chunk);
        let p = _mm256_div_pd(prod4, t);
        let mag = ln_f64_v3(_mm256_div_pd(
            _mm256_add_pd(one4, p),
            _mm256_sub_pd(one4, p),
        ));
        _mm256_storeu_pd(chunk, mag);
    }
    for slot in r_tail.iter_mut() {
        let p = prod / *slot;
        *slot = math::ln_f64((1.0 + p) / (1.0 - p));
    }
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn validate_log_row_max_v4_inner(values: &[f32]) -> Option<f32> {
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let mut all_ok: __mmask16 = 0xFFFF;
    let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
    let (chunks, tail) = values.as_chunks::<16>();
    for chunk in chunks {
        let v = _mm512_loadu_ps(chunk);
        all_ok &= _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, pinf);
        vmax = _mm512_max_ps(vmax, v);
    }
    if all_ok != 0xFFFF {
        return None;
    }
    let mut max = _mm512_reduce_max_ps(vmax);
    for &v in tail {
        if v.is_nan() || v == f32::INFINITY {
            return None;
        }
        if v > max {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        return None;
    }
    Some(max)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn validate_log_row_max_f32_v4(token: X64V4Token, values: &[f32]) -> Option<f32> {
    if values.len() < 32 {
        return validate_log_row_max_f32_v3(token.v3(), values);
    }
    validate_log_row_max_v4_inner(values)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn validate_and_normalize_log_in_place_f32_v4(
    token: X64V4Token,
    values: &mut [f32],
) -> bool {
    if values.len() < 32 {
        return validate_and_normalize_log_in_place_f32_v3(token.v3(), values);
    }
    let Some(max) = validate_log_row_max_v4_inner(values) else {
        return false;
    };
    let max_pd = _mm512_set1_pd(f64::from(max));
    let (chunks, rest) = values.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        _mm256_storeu_ps(chunk, normalize_8f32_v4(_mm256_loadu_ps(&*chunk), max_pd));
    }
    if !rest.is_empty() {
        normalize_log_in_place_f32_v3(token.v3(), rest, max);
    }
    true
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn normalize_8f32_v4(v: __m256, max_pd: __m512d) -> __m256 {
    let zero = _mm256_setzero_ps();
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let neg_max = _mm256_set1_ps(-f32::MAX);
    let is_orig_ninf = _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(v, ninf);
    let diff = _mm512_cvtpd_ps(_mm512_sub_pd(_mm512_cvtps_pd(v), max_pd));
    let is_diff_ninf = _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(diff, ninf);
    let is_zero = _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(diff, zero);
    let sat = _mm256_mask_blend_ps(is_diff_ninf, diff, neg_max);
    let with_inf = _mm256_mask_blend_ps(is_orig_ninf, sat, ninf);
    _mm256_maskz_mov_ps(!is_zero, with_inf)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn normalize_log_into_f32_v4(token: X64V4Token, src: &[f32], max: f32, dst: &mut [f32]) {
    if src.len() < 32 {
        normalize_log_into_f32_v3(token.v3(), src, max, dst);
        return;
    }
    let max_pd = _mm512_set1_pd(f64::from(max));
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks) {
        _mm256_storeu_ps(dc, normalize_8f32_v4(_mm256_loadu_ps(sc), max_pd));
    }
    if !s_rest.is_empty() {
        normalize_log_into_f32_v3(token.v3(), s_rest, max, d_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn normalize_log_in_place_f32_v4(token: X64V4Token, values: &mut [f32], max: f32) {
    if values.len() < 32 {
        normalize_log_in_place_f32_v3(token.v3(), values, max);
        return;
    }
    let max_pd = _mm512_set1_pd(f64::from(max));
    let (chunks, rest) = values.as_chunks_mut::<8>();
    for chunk in chunks.iter_mut() {
        _mm256_storeu_ps(chunk, normalize_8f32_v4(_mm256_loadu_ps(&*chunk), max_pd));
    }
    if !rest.is_empty() {
        normalize_log_in_place_f32_v3(token.v3(), rest, max);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn probabilities_to_log_f32_v4(
    token: X64V4Token,
    probs: &[f32],
    max_p: f32,
    dst: &mut [f32],
) {
    let ln_max_scalar = math::ln_f64(f64::from(max_p));
    let ln_max = _mm512_set1_pd(ln_max_scalar);
    let zero = _mm256_setzero_ps();
    let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
    let max_v = _mm256_set1_ps(max_p);
    let (p_chunks, p_rest) = probs.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (pc, dc) in p_chunks.iter().zip(d_chunks) {
        let p = _mm256_loadu_ps(pc);
        let is_zero = _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(p, zero);
        let is_max = _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(p, max_v);
        let diff = _mm512_cvtpd_ps(_mm512_sub_pd(ln_f64_v4(_mm512_cvtps_pd(p)), ln_max));
        let clean = _mm256_maskz_mov_ps(
            !(is_max | _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(diff, zero)),
            diff,
        );
        _mm256_storeu_ps(dc, _mm256_mask_blend_ps(is_zero, clean, ninf));
    }
    if !p_rest.is_empty() {
        probabilities_to_log_f32_v3(token.v3(), p_rest, max_p, d_rest);
    }
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn log_to_probabilities_f32_v4(
    _token: X64V4Token,
    log: &[f32],
    max: f32,
    out: &mut [f32],
) {
    let max_f64 = f64::from(max);
    let max_pd = _mm512_set1_pd(max_f64);
    let cutoff = _mm512_set1_pd(-104.5);
    let zero_pd = _mm512_setzero_pd();
    let zero_ps = _mm256_setzero_ps();
    let one_ps = _mm256_set1_ps(1.0);
    let len = log.len();
    if len <= 256 {
        let mut buf = [0.0f64; 256];
        let mut sum = 0.0f64;
        let (l_chunks, l_rest) = log.as_chunks::<8>();
        let (b_chunks, b_rest) = buf[..len].as_chunks_mut::<8>();
        for (lc, bc) in l_chunks.iter().zip(b_chunks) {
            let shifted = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(lc)), max_pd);
            let valid = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(shifted, cutoff);
            let safe = _mm512_mask_blend_pd(valid, zero_pd, shifted);
            let e = _mm512_mask_blend_pd(valid, zero_pd, exp_f64_v4(safe));
            _mm512_storeu_pd(bc, e);
            for &val in bc.iter() {
                sum += val;
            }
        }
        for (&v, slot) in l_rest.iter().zip(b_rest.iter_mut()) {
            if v != f32::NEG_INFINITY {
                let shifted = f64::from(v) - max_f64;
                if shifted > -104.5 {
                    let e = math::exp_f64(shifted);
                    *slot = e;
                    sum += e;
                }
            }
        }
        let inv_sum = 1.0 / sum;
        let inv_pd = _mm512_set1_pd(inv_sum);
        let (b_chunks, b_rest) = buf[..len].as_chunks::<8>();
        let (o_chunks, o_rest) = out.as_chunks_mut::<8>();
        for (bc, oc) in b_chunks.iter().zip(o_chunks) {
            let p = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_loadu_pd(bc), inv_pd));
            _mm256_storeu_ps(oc, _mm256_max_ps(zero_ps, _mm256_min_ps(one_ps, p)));
        }
        for (&e, dst) in b_rest.iter().zip(o_rest.iter_mut()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = ((e * inv_sum) as f32).clamp(0.0, 1.0);
            }
        }
        return;
    }

    let mut sum = 0.0f64;
    let (l_chunks, l_rest) = log.as_chunks::<8>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<8>();
    for (lc, oc) in l_chunks.iter().zip(o_chunks) {
        let shifted = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(lc)), max_pd);
        let valid = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(shifted, cutoff);
        let safe = _mm512_mask_blend_pd(valid, zero_pd, shifted);
        let e = _mm512_mask_blend_pd(valid, zero_pd, exp_f64_v4(safe));
        let mut tmp = [0.0f64; 8];
        _mm512_storeu_pd(&mut tmp, e);
        for &val in &tmp {
            sum += val;
        }
        _mm256_storeu_ps(oc, _mm512_cvtpd_ps(e));
    }
    for (&v, dst) in l_rest.iter().zip(o_rest.iter_mut()) {
        if v == f32::NEG_INFINITY {
            *dst = 0.0;
        } else {
            let shifted = f64::from(v) - max_f64;
            if shifted <= -104.5 {
                *dst = 0.0;
            } else {
                let e = math::exp_f64(shifted);
                sum += e;
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = e as f32;
                }
            }
        }
    }
    let inv_sum = 1.0 / sum;
    let inv_pd = _mm512_set1_pd(inv_sum);
    let (o_chunks, o_rest) = out.as_chunks_mut::<8>();
    for oc in o_chunks.iter_mut() {
        let p = _mm512_cvtpd_ps(_mm512_mul_pd(
            _mm512_cvtps_pd(_mm256_loadu_ps(&*oc)),
            inv_pd,
        ));
        _mm256_storeu_ps(oc, _mm256_max_ps(zero_ps, _mm256_min_ps(one_ps, p)));
    }
    for dst in o_rest.iter_mut() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *dst = ((f64::from(*dst) * inv_sum) as f32).clamp(0.0, 1.0);
        }
    }
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn finish_quant_8f64_to_i32_v4(raw: __m512d, signed: __m512d, bound: f64, inf_i32: i32) -> __m256i {
    let neg_bound = _mm512_set1_pd(-bound);
    let pos_bound = _mm512_set1_pd(bound);
    let half = _mm512_castpd_si512(_mm512_set1_pd(0.5));
    let sign_mask = _mm512_set1_epi64(F64_NEG_ZERO.to_bits() as i64);
    let pinf = _mm512_set1_pd(f64::INFINITY);
    let ninf = _mm512_set1_pd(f64::NEG_INFINITY);
    let zero_i = _mm256_setzero_si256();
    let pinf_i = _mm256_set1_epi32(inf_i32);
    let ninf_i = _mm256_set1_epi32(-inf_i32);

    let clamped = _mm512_max_pd(_mm512_min_pd(signed, pos_bound), neg_bound);
    let rounded_in = _mm512_cvtps_pd(_mm512_cvtpd_ps(clamped));
    let bias_bits = _mm512_or_si512(
        half,
        _mm512_and_si512(sign_mask, _mm512_castpd_si512(rounded_in)),
    );
    let mut ints = _mm512_cvttpd_epi32(_mm512_add_pd(rounded_in, _mm512_castsi512_pd(bias_bits)));

    let is_nan: __mmask8 = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(raw, raw);
    let is_p: __mmask8 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(raw, pinf);
    let is_n: __mmask8 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(raw, ninf);
    ints = _mm256_mask_blend_epi32(is_nan, ints, zero_i);
    ints = _mm256_mask_blend_epi32(is_p, ints, pinf_i);
    _mm256_mask_blend_epi32(is_n, ints, ninf_i)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn quant_quasi_8f64_to_i32_v4(
    raw: __m512d,
    scale: __m512d,
    threshold: __m512d,
    growth: __m512d,
    bound: f64,
    inf_i32: i32,
) -> __m256i {
    let zero = _mm512_setzero_pd();
    let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
    let sign_mask = _mm512_set1_epi64(F64_NEG_ZERO.to_bits() as i64);
    let abs_raw = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(raw), abs_mask));
    let scaled = _mm512_mul_pd(abs_raw, scale);
    let in_lin = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(scaled, threshold);
    let high = _mm512_add_pd(
        threshold,
        _mm512_div_pd(_mm512_sub_pd(scaled, threshold), growth),
    );
    let mag = _mm512_mask_blend_pd(in_lin, high, scaled);
    let is_neg = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(raw, zero);
    let signed = _mm512_castsi512_pd(_mm512_mask_xor_epi64(
        _mm512_castpd_si512(mag),
        is_neg,
        _mm512_castpd_si512(mag),
        sign_mask,
    ));
    finish_quant_8f64_to_i32_v4(raw, signed, bound, inf_i32)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i8_v4(
    token: X64V4Token,
    scale: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm512_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (octs, _) = ic.as_chunks::<8>();
        let d0 = _mm512_cvtps_pd(_mm256_loadu_ps(&octs[0]));
        let d1 = _mm512_cvtps_pd(_mm256_loadu_ps(&octs[1]));
        let i0 = finish_quant_8f64_to_i32_v4(d0, _mm512_mul_pd(d0, scale_pd), 63.0, 127);
        let i1 = finish_quant_8f64_to_i32_v4(d1, _mm512_mul_pd(d1, scale_pd), 63.0, 127);
        let full = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1);
        _mm_storeu_si128(oc, _mm512_cvtsepi32_epi8(full));
    }
    uniform_quantize_i8_v3(token.v3(), scale, in_rest, out_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn uniform_quantize_i16_v4(
    token: X64V4Token,
    scale: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm512_set1_pd(f64::from(scale));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (octs, _) = ic.as_chunks::<8>();
        let d0 = _mm512_cvtps_pd(_mm256_loadu_ps(&octs[0]));
        let d1 = _mm512_cvtps_pd(_mm256_loadu_ps(&octs[1]));
        let i0 = finish_quant_8f64_to_i32_v4(d0, _mm512_mul_pd(d0, scale_pd), 16_383.0, 32_767);
        let i1 = finish_quant_8f64_to_i32_v4(d1, _mm512_mul_pd(d1, scale_pd), 16_383.0, 32_767);
        let full = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1);
        _mm256_storeu_si256(oc, _mm512_cvtsepi32_epi16(full));
    }
    uniform_quantize_i16_v3(token.v3(), scale, in_rest, out_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i8_v4(
    token: X64V4Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    let scale_pd = _mm512_set1_pd(f64::from(scale));
    let thr_pd = _mm512_set1_pd(f64::from(threshold));
    let growth_pd = _mm512_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (octs, _) = ic.as_chunks::<8>();
        let i0 = quant_quasi_8f64_to_i32_v4(
            _mm512_cvtps_pd(_mm256_loadu_ps(&octs[0])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let i1 = quant_quasi_8f64_to_i32_v4(
            _mm512_cvtps_pd(_mm256_loadu_ps(&octs[1])),
            scale_pd,
            thr_pd,
            growth_pd,
            63.0,
            127,
        );
        let full = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1);
        _mm_storeu_si128(oc, _mm512_cvtsepi32_epi8(full));
    }
    quasi_quantize_i8_v3(token.v3(), scale, threshold, growth, in_rest, out_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn quasi_quantize_i16_v4(
    token: X64V4Token,
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    let scale_pd = _mm512_set1_pd(f64::from(scale));
    let thr_pd = _mm512_set1_pd(f64::from(threshold));
    let growth_pd = _mm512_set1_pd(f64::from(growth));
    let (in_chunks, in_rest) = input.as_chunks::<16>();
    let (out_chunks, out_rest) = output.as_chunks_mut::<16>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks) {
        let (octs, _) = ic.as_chunks::<8>();
        let i0 = quant_quasi_8f64_to_i32_v4(
            _mm512_cvtps_pd(_mm256_loadu_ps(&octs[0])),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        let i1 = quant_quasi_8f64_to_i32_v4(
            _mm512_cvtps_pd(_mm256_loadu_ps(&octs[1])),
            scale_pd,
            thr_pd,
            growth_pd,
            16_383.0,
            32_767,
        );
        let full = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1);
        _mm256_storeu_si256(oc, _mm512_cvtsepi32_epi16(full));
    }
    quasi_quantize_i16_v3(token.v3(), scale, threshold, growth, in_rest, out_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i8_v4(
    _token: X64V4Token,
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm512_setzero_si512();
    let pinf = _mm512_set1_epi8(127);
    let neg1 = _mm512_set1_epi8(-1);
    let int_off = i8_int_offset(normalization, offset);
    let mut col = 0usize;
    while col + 64 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity: __mmask64 = 0;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<64>().expect("col + 64 <= lanes");
            let v = _mm512_loadu_epi8(chunk);
            parity ^= _mm512_cmplt_epi8_mask(v, zero);
            let (fin, is_p, is_n) = canon_i8_v4(v);
            let mag = _mm512_mask_mov_epi8(_mm512_abs_epi8(fin), is_p | is_n, pinf);
            let lt1 = _mm512_cmplt_epi8_mask(mag, min1);
            let lt2 = _mm512_cmplt_epi8_mask(mag, min2);
            min2 = _mm512_mask_mov_epi8(_mm512_mask_mov_epi8(min2, lt2, mag), lt1, min1);
            min1 = _mm512_mask_mov_epi8(min1, lt1, mag);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm512_set1_epi8(off);
            let adj1 = _mm512_max_epi8(zero, _mm512_sub_epi8(min1, off_v));
            let adj2 = _mm512_max_epi8(zero, _mm512_sub_epi8(min2, off_v));
            (
                _mm512_mask_mov_epi8(adj1, _mm512_cmpeq_epi8_mask(min1, pinf), pinf),
                _mm512_mask_mov_epi8(adj2, _mm512_cmpeq_epi8_mask(min2, pinf), pinf),
            )
        } else {
            let mut a1 = [0i8; 64];
            let mut a2 = [0i8; 64];
            _mm512_storeu_epi8(&mut a1, min1);
            _mm512_storeu_epi8(&mut a2, min2);
            for k in 0..64 {
                #[allow(clippy::cast_sign_loss)]
                {
                    a1[k] = adjusted_i8_mag(a1[k] as u8, normalization, offset);
                    a2[k] = adjusted_i8_mag(a2[k] as u8, normalization, offset);
                }
            }
            (_mm512_loadu_epi8(&a1), _mm512_loadu_epi8(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<64>()
                .expect("col + 64 <= lanes");
            let v = _mm512_loadu_epi8(&*chunk);
            let (fin, is_p, is_n) = canon_i8_v4(v);
            let mag = _mm512_mask_mov_epi8(_mm512_abs_epi8(fin), is_p | is_n, pinf);
            let out_mag = _mm512_mask_mov_epi8(m1, _mm512_cmpeq_epi8_mask(mag, min1), m2);
            let out_neg = _mm512_cmplt_epi8_mask(v, zero) ^ parity;
            let out_sign = _mm512_maskz_mov_epi8(out_neg, neg1);
            let signed = _mm512_sub_epi8(_mm512_xor_si512(out_mag, out_sign), out_sign);
            _mm512_storeu_epi8(chunk, signed);
        }
        col += 64;
    }
    min_sum_striped_i8_v3_range(messages, degree, lanes, col, normalization, offset);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_i16_v4(
    _token: X64V4Token,
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm512_setzero_si512();
    let pinf = _mm512_set1_epi16(32_767);
    let ninf = _mm512_set1_epi16(-32_767);
    let lo = _mm512_set1_epi16(-16_383);
    let hi = _mm512_set1_epi16(16_383);
    let neg1 = _mm512_set1_epi16(-1);
    let int_off = i16_int_offset(normalization, offset);
    let mut col = 0usize;
    while col + 32 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity = 0u32;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<32>().expect("col + 32 <= lanes");
            let v = _mm512_loadu_epi16(chunk);
            parity ^= _mm512_cmplt_epi16_mask(v, zero);
            let is_inf = _mm512_cmpeq_epi16_mask(v, pinf) | _mm512_cmpeq_epi16_mask(v, ninf);
            let fin = _mm512_max_epi16(lo, _mm512_min_epi16(hi, v));
            let mag = _mm512_mask_mov_epi16(_mm512_abs_epi16(fin), is_inf, pinf);
            let lt1 = _mm512_cmplt_epi16_mask(mag, min1);
            let lt2 = _mm512_cmplt_epi16_mask(mag, min2);
            min2 = _mm512_mask_mov_epi16(_mm512_mask_mov_epi16(min2, lt2, mag), lt1, min1);
            min1 = _mm512_mask_mov_epi16(min1, lt1, mag);
        }
        let (m1, m2) = if let Some(off) = int_off {
            let off_v = _mm512_set1_epi16(off);
            let adj1 = _mm512_max_epi16(zero, _mm512_sub_epi16(min1, off_v));
            let adj2 = _mm512_max_epi16(zero, _mm512_sub_epi16(min2, off_v));
            (
                _mm512_mask_mov_epi16(adj1, _mm512_cmpeq_epi16_mask(min1, pinf), pinf),
                _mm512_mask_mov_epi16(adj2, _mm512_cmpeq_epi16_mask(min2, pinf), pinf),
            )
        } else {
            let mut a1 = [0i16; 32];
            let mut a2 = [0i16; 32];
            _mm512_storeu_epi16(&mut a1, min1);
            _mm512_storeu_epi16(&mut a2, min2);
            for k in 0..32 {
                a1[k] = adjusted_i16_mag(a1[k], normalization, offset);
                a2[k] = adjusted_i16_mag(a2[k], normalization, offset);
            }
            (_mm512_loadu_epi16(&a1), _mm512_loadu_epi16(&a2))
        };
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<32>()
                .expect("col + 32 <= lanes");
            let v = _mm512_loadu_epi16(&*chunk);
            let is_inf = _mm512_cmpeq_epi16_mask(v, pinf) | _mm512_cmpeq_epi16_mask(v, ninf);
            let fin = _mm512_max_epi16(lo, _mm512_min_epi16(hi, v));
            let mag = _mm512_mask_mov_epi16(_mm512_abs_epi16(fin), is_inf, pinf);
            let out_mag = _mm512_mask_mov_epi16(m1, _mm512_cmpeq_epi16_mask(mag, min1), m2);
            let out_neg = _mm512_cmplt_epi16_mask(v, zero) ^ parity;
            let out_sign = _mm512_maskz_mov_epi16(out_neg, neg1);
            let signed = _mm512_sub_epi16(_mm512_xor_si512(out_mag, out_sign), out_sign);
            _mm512_storeu_epi16(chunk, signed);
        }
        col += 32;
    }
    min_sum_striped_i16_v3_range(messages, degree, lanes, col, normalization, offset);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_striped_f32_v4(
    token: X64V4Token,
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    if degree < 2 || lanes == 0 {
        scalar::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
        return;
    }
    let zero = _mm512_setzero_ps();
    let pinf = _mm512_set1_ps(f32::INFINITY);
    let sign_bit = _mm512_set1_epi32(0x8000_0000_u32 as i32);
    let mut col = 0usize;
    while col + 16 <= lanes {
        let mut min1 = pinf;
        let mut min2 = pinf;
        let mut parity: __mmask16 = 0;
        for row in messages.chunks_exact(lanes) {
            let chunk = row[col..].first_chunk::<16>().expect("col + 16 <= lanes");
            let v = _mm512_loadu_ps(chunk);
            parity ^= _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero);
            let mag = canon_abs_f32_v4(v);
            let lt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, min1);
            let lt2 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, min2);
            min2 = _mm512_mask_blend_ps(lt1, _mm512_mask_blend_ps(lt2, min2, mag), min1);
            min1 = _mm512_mask_blend_ps(lt1, min1, mag);
        }
        let mut a1 = [0.0f32; 16];
        let mut a2 = [0.0f32; 16];
        _mm512_storeu_ps(&mut a1, min1);
        _mm512_storeu_ps(&mut a2, min2);
        for k in 0..16 {
            a1[k] = adjusted_f32_mag(a1[k], normalization, offset);
            a2[k] = adjusted_f32_mag(a2[k], normalization, offset);
        }
        let m1 = _mm512_loadu_ps(&a1);
        let m2 = _mm512_loadu_ps(&a2);
        for row in messages.chunks_exact_mut(lanes) {
            let chunk = row[col..]
                .first_chunk_mut::<16>()
                .expect("col + 16 <= lanes");
            let v = _mm512_loadu_ps(&*chunk);
            let mag = canon_abs_f32_v4(v);
            let out_mag = _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_EQ_OQ>(mag, min1), m1, m2);
            let out_neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero) ^ parity;
            let signed = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                _mm512_castps_si512(out_mag),
                out_neg,
                _mm512_castps_si512(out_mag),
                sign_bit,
            ));
            let non_zero =
                _mm512_maskz_mov_ps(!_mm512_cmp_ps_mask::<_CMP_EQ_OQ>(out_mag, zero), signed);
            _mm512_storeu_ps(chunk, non_zero);
        }
        col += 16;
    }
    min_sum_striped_f32_v3_range(
        token.v3(),
        messages,
        degree,
        lanes,
        col,
        normalization,
        offset,
    );
}
