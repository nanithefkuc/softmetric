//! Safe `#[archmage::attune(wrap, import_intrinsics)]` x86-64 kernels (`V4`, `V3`, `V2`, `V1`).
//!
//! Every entry operates on typed slice chunks (`as_chunks` / `as_chunks_mut`)
//! using reference-based unaligned loads/stores, with exact scalar tails and
//! bit-exact behavior across all noncanonical encodings and sentinel lanes.

use super::scalar::{
    self, I8CheckState, I16CheckState, adjusted_i8_mag, adjusted_i16_mag, i8_check_state,
    write_i8_from_state, write_i16_from_state,
};
use crate::llr::Llr;
use archmage::{X64V1Token, X64V2Token, X64V3Token};
use core::arch::x86_64::{__m128i, __m256i};

#[cfg(feature = "simd512")]
use archmage::X64V4Token;
#[cfg(feature = "simd512")]
use core::arch::x86_64::{__m512i, __mmask64};

#[cfg(feature = "simd512")]
const LANES_64: [i8; 64] = {
    let mut arr = [0i8; 64];
    let mut i = 0usize;
    while i < 64 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        {
            arr[i] = i as i8;
        }
        i += 1;
    }
    arr
};

const LANES_32: [i8; 32] = {
    let mut arr = [0i8; 32];
    let mut i = 0usize;
    while i < 32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        {
            arr[i] = i as i8;
        }
        i += 1;
    }
    arr
};

const LANES_16: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const LANES_I16_16: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const LANES_I16_8: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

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
    let m2_vec = _mm_set1_epi8(m2);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let lanes = _mm_loadu_si128(&LANES_16);
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    let tail_start = chunks.len() * 16;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = chunk_idx * 16;
        let input = _mm_loadu_si128(&*chunk);
        let neg = _mm_cmpgt_epi8(zero, input);
        let out_sign = _mm_xor_si128(neg, parity);
        let argmin = if (pos..pos + 16).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            _mm_cmpeq_epi8(lanes, _mm_set1_epi8(rel))
        } else {
            zero
        };
        let mags = select_sse2(argmin, m2_vec, m1_vec);
        let signed = _mm_sub_epi8(_mm_xor_si128(mags, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    write_i8_from_state(rest, tail_start, state, normalization, offset);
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
    let m2_vec = _mm_set1_epi8(m2);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let lanes = _mm_loadu_si128(&LANES_16);
    let (chunks, tail) = rest.as_chunks_mut::<16>();
    let tail_start = base_offset + chunks.len() * 16;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = base_offset + chunk_idx * 16;
        let input = _mm_loadu_si128(&*chunk);
        let out_sign = _mm_xor_si128(_mm_cmpgt_epi8(zero, input), parity);
        let argmin = if (pos..pos + 16).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            _mm_cmpeq_epi8(lanes, _mm_set1_epi8(rel))
        } else {
            zero
        };
        let mags = _mm_blendv_epi8(m1_vec, m2_vec, argmin);
        let signed = _mm_sub_epi8(_mm_xor_si128(mags, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    write_i8_from_state(tail, tail_start, state, normalization, offset);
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
    let m2_vec = _mm_set1_epi16(m2);
    let zero = _mm_setzero_si128();
    let parity = _mm_set1_epi16(if state.negative_parity { -1 } else { 0 });
    let lanes = _mm_loadu_si128(&LANES_I16_8);
    let (chunks, tail) = rest.as_chunks_mut::<8>();
    let tail_start = base_offset + chunks.len() * 8;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = base_offset + chunk_idx * 8;
        let input = _mm_loadu_si128(&*chunk);
        let out_sign = _mm_xor_si128(_mm_cmpgt_epi16(zero, input), parity);
        let argmin = if (pos..pos + 8).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i16;
            _mm_cmpeq_epi16(lanes, _mm_set1_epi16(rel))
        } else {
            zero
        };
        let mags = _mm_blendv_epi8(m1_vec, m2_vec, argmin);
        let signed = _mm_sub_epi16(_mm_xor_si128(mags, out_sign), out_sign);
        _mm_storeu_si128(chunk, signed);
    }
    write_i16_from_state(tail, tail_start, state, normalization, offset);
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
    let m2_vec = _mm256_set1_epi8(m2);
    let zero = _mm256_setzero_si256();
    let parity = _mm256_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let lanes = _mm256_loadu_si256(&LANES_32);
    let (chunks, tail) = rest.as_chunks_mut::<32>();
    let tail_start = base_offset + chunks.len() * 32;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = base_offset + chunk_idx * 32;
        let input = _mm256_loadu_si256(&*chunk);
        let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi8(zero, input), parity);
        let argmin = if (pos..pos + 32).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            _mm256_cmpeq_epi8(lanes, _mm256_set1_epi8(rel))
        } else {
            zero
        };
        let mags = _mm256_blendv_epi8(m1_vec, m2_vec, argmin);
        let signed = _mm256_sub_epi8(_mm256_xor_si256(mags, out_sign), out_sign);
        _mm256_storeu_si256(chunk, signed);
    }
    write_i8_v2_tail(tail, tail_start, state, normalization, offset);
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
    let pinf = _mm256_set1_epi16(32_767);
    let ninf = _mm256_set1_epi16(-32_767);
    let lo = _mm256_set1_epi16(-16_383);
    let hi = _mm256_set1_epi16(16_383);
    let zero = _mm256_setzero_si256();
    let mut min1 = u16::MAX;
    let mut min2 = u16::MAX;
    let mut min_index = 0usize;
    let mut parity_bits = 0u32;
    let (in_chunks, in_tail) = messages.as_chunks::<16>();
    for (idx, chunk) in in_chunks.iter().enumerate() {
        let pos = idx * 16;
        let v = _mm256_loadu_si256(chunk);
        #[allow(clippy::cast_sign_loss)]
        {
            parity_bits ^= (_mm256_movemask_epi8(_mm256_cmpgt_epi16(zero, v)) as u32) & 0xAAAA_AAAA;
        }
        let is_inf = _mm256_or_si256(_mm256_cmpeq_epi16(v, pinf), _mm256_cmpeq_epi16(v, ninf));
        let fin = _mm256_max_epi16(lo, _mm256_min_epi16(hi, v));
        let mags = _mm256_blendv_epi8(_mm256_abs_epi16(fin), pinf, is_inf);
        update_min2_u16x8(
            _mm256_castsi256_si128(mags),
            pos,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
        update_min2_u16x8(
            _mm256_extracti128_si256::<1>(mags),
            pos + 8,
            &mut min1,
            &mut min2,
            &mut min_index,
        );
    }
    let mut negative_parity = (parity_bits.count_ones() & 1) != 0;
    i16_check_state_v2_tail(
        in_tail,
        in_chunks.len() * 16,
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

    let m1 = adjusted_i16_mag(state.min1, normalization, offset);
    let m2 = adjusted_i16_mag(state.min2, normalization, offset);
    let m1_vec = _mm256_set1_epi16(m1);
    let m2_vec = _mm256_set1_epi16(m2);
    let parity = _mm256_set1_epi16(if state.negative_parity { -1 } else { 0 });
    let lanes = _mm256_loadu_si256(&LANES_I16_16);
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    let tail_start = chunks.len() * 16;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = chunk_idx * 16;
        let input = _mm256_loadu_si256(&*chunk);
        let out_sign = _mm256_xor_si256(_mm256_cmpgt_epi16(zero, input), parity);
        let argmin = if (pos..pos + 16).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i16;
            _mm256_cmpeq_epi16(lanes, _mm256_set1_epi16(rel))
        } else {
            zero
        };
        let mags = _mm256_blendv_epi8(m1_vec, m2_vec, argmin);
        let signed = _mm256_sub_epi16(_mm256_xor_si256(mags, out_sign), out_sign);
        _mm256_storeu_si256(chunk, signed);
    }
    write_i16_v2_tail(rest, tail_start, state, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_v3(_token: X64V3Token, values: &mut [f32]) {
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
    if half == 4 && len >= 8 {
        for block in values.as_chunks_mut::<8>().0 {
            let (left, right) = block.split_at_mut(4);
            let lc = left.as_chunks_mut::<4>().0;
            let rc = right.as_chunks_mut::<4>().0;
            let a = _mm_loadu_ps(&lc[0]);
            let b = _mm_loadu_ps(&rc[0]);
            _mm_storeu_ps(&mut lc[0], _mm_add_ps(a, b));
            _mm_storeu_ps(&mut rc[0], _mm_sub_ps(a, b));
        }
        half = 8;
    }
    while half < len {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            let (l_chunks, _) = left.as_chunks_mut::<8>();
            let (r_chunks, _) = right.as_chunks_mut::<8>();
            for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                let a = _mm256_loadu_ps(&*lc);
                let b = _mm256_loadu_ps(&*rc);
                _mm256_storeu_ps(lc, _mm256_add_ps(a, b));
                _mm256_storeu_ps(rc, _mm256_sub_ps(a, b));
            }
        }
        half *= 2;
    }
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
    canonicalize_i8_v3(token.v3(), rest);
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
    add_assign_i8_v3(token.v3(), d_rest, s_rest);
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
    sub_assign_i8_v3(token.v3(), d_rest, s_rest);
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
    add_assign_i16_v3(token.v3(), d_rest, s_rest);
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
    sub_assign_i16_v3(token.v3(), d_rest, s_rest);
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
pub(crate) fn hard_into_i8_v4(token: X64V4Token, values: &[i8], bits: &mut [u8]) {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi8(1);
    let (v_chunks, v_rest) = values.as_chunks::<64>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<64>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi8(vc);
        let m = _mm512_cmplt_epi8_mask(v, zero);
        _mm512_storeu_epi8(bc, _mm512_maskz_mov_epi8(m, one));
    }
    hard_into_i8_v3(token.v3(), v_rest, b_rest);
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
    magnitudes_into_i8_v3(token.v3(), v_rest, o_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_v4(
    _token: X64V4Token,
    messages: &mut [i8],
    normalization: f32,
    offset: f32,
) {
    if messages.len() < 2 {
        scalar::min_sum_i8(messages, normalization, offset);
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
    i8_check_state_v3_tail(
        in_tail,
        in_chunks.len() * 64,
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

    let m1 = adjusted_i8_mag(state.min1, normalization, offset);
    let m2 = adjusted_i8_mag(state.min2, normalization, offset);
    let m1_vec = _mm512_set1_epi8(m1);
    let m2_vec = _mm512_set1_epi8(m2);
    let parity = _mm512_set1_epi8(if state.negative_parity { -1 } else { 0 });
    let neg1 = _mm512_set1_epi8(-1);
    let lanes = _mm512_loadu_epi8(&LANES_64);
    let (chunks, rest) = messages.as_chunks_mut::<64>();
    let tail_start = chunks.len() * 64;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = chunk_idx * 64;
        let input = _mm512_loadu_epi8(&*chunk);
        let is_neg = _mm512_cmplt_epi8_mask(input, zero);
        let out_sign = _mm512_xor_si512(_mm512_maskz_mov_epi8(is_neg, neg1), parity);
        let argmin = if (pos..pos + 64).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            _mm512_cmpeq_epi8_mask(lanes, _mm512_set1_epi8(rel))
        } else {
            0
        };
        let mags = _mm512_mask_mov_epi8(m1_vec, argmin, m2_vec);
        let signed = _mm512_sub_epi8(_mm512_xor_si512(mags, out_sign), out_sign);
        _mm512_storeu_epi8(chunk, signed);
    }
    write_i8_v3_tail(rest, tail_start, state, normalization, offset);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_v4(_token: X64V4Token, values: &mut [f32]) {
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
    if half == 4 && len >= 8 {
        for block in values.as_chunks_mut::<8>().0 {
            let (left, right) = block.split_at_mut(4);
            let lc = left.as_chunks_mut::<4>().0;
            let rc = right.as_chunks_mut::<4>().0;
            let a = _mm_loadu_ps(&lc[0]);
            let b = _mm_loadu_ps(&rc[0]);
            _mm_storeu_ps(&mut lc[0], _mm_add_ps(a, b));
            _mm_storeu_ps(&mut rc[0], _mm_sub_ps(a, b));
        }
        half = 8;
    }
    if half == 8 && len >= 16 {
        for block in values.as_chunks_mut::<16>().0 {
            let (left, right) = block.split_at_mut(8);
            let lc = left.as_chunks_mut::<8>().0;
            let rc = right.as_chunks_mut::<8>().0;
            let a = _mm256_loadu_ps(&lc[0]);
            let b = _mm256_loadu_ps(&rc[0]);
            _mm256_storeu_ps(&mut lc[0], _mm256_add_ps(a, b));
            _mm256_storeu_ps(&mut rc[0], _mm256_sub_ps(a, b));
        }
        half = 16;
    }
    while half < len {
        for block in values.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            let (l_chunks, _) = left.as_chunks_mut::<16>();
            let (r_chunks, _) = right.as_chunks_mut::<16>();
            for (lc, rc) in l_chunks.iter_mut().zip(r_chunks) {
                let a = _mm512_loadu_ps(&*lc);
                let b = _mm512_loadu_ps(&*rc);
                _mm512_storeu_ps(lc, _mm512_add_ps(a, b));
                _mm512_storeu_ps(rc, _mm512_sub_ps(a, b));
            }
        }
        half *= 2;
    }
}
