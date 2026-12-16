//! Safe `#[archmage::attune(wrap, import_intrinsics)]` WebAssembly `simd128` kernels.

use super::scalar::{self, adjusted_i8_mag, i8_check_state, write_i8_from_state};
use archmage::Wasm128Token;
use core::arch::wasm32::v128;

const LANES_16: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[inline]
#[archmage::attune(wasm128, import_intrinsics)]
fn canon_i8_wasm(x: v128) -> (v128, v128, v128) {
    let pinf = i8x16_splat(127);
    let ninf = i8x16_splat(-127);
    let lo = i8x16_splat(-63);
    let hi = i8x16_splat(63);
    let is_p = i8x16_eq(x, pinf);
    let is_n = i8x16_eq(x, ninf);
    let fin = i8x16_max(lo, i8x16_min(hi, x));
    (fin, is_p, is_n)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn canonicalize_i8_wasm(_token: Wasm128Token, values: &mut [i8]) {
    let pinf = i8x16_splat(127);
    let ninf = i8x16_splat(-127);
    let (chunks, rest) = values.as_chunks_mut::<16>();
    for chunk in chunks {
        let (fin, is_p, is_n) = canon_i8_wasm(v128_load(&*chunk));
        let res = v128_bitselect(ninf, v128_bitselect(pinf, fin, is_p), is_n);
        v128_store(chunk, res);
    }
    scalar::canonicalize_in_place(rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i8_wasm(_token: Wasm128Token, dst: &mut [i8], src: &[i8]) {
    let pinf = i8x16_splat(127);
    let ninf = i8x16_splat(-127);
    let lo = i8x16_splat(-63);
    let hi = i8x16_splat(63);
    let zero = i8x16_splat(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_wasm(v128_load(&*dc));
        let (sf, sp, sn) = canon_i8_wasm(v128_load(sc));
        let sum = i8x16_max(lo, i8x16_min(hi, i8x16_add_sat(df, sf)));
        let has_p = v128_or(dp, sp);
        let has_n = v128_or(dn, sn);
        let cancel = v128_and(has_p, has_n);
        let res = v128_bitselect(ninf, v128_bitselect(pinf, sum, has_p), has_n);
        v128_store(dc, v128_bitselect(zero, res, cancel));
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i8_wasm(_token: Wasm128Token, dst: &mut [i8], src: &[i8]) {
    let pinf = i8x16_splat(127);
    let ninf = i8x16_splat(-127);
    let lo = i8x16_splat(-63);
    let hi = i8x16_splat(63);
    let zero = i8x16_splat(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let (df, dp, dn) = canon_i8_wasm(v128_load(&*dc));
        let (sf, sp, sn) = canon_i8_wasm(v128_load(sc));
        let diff = i8x16_max(lo, i8x16_min(hi, i8x16_sub_sat(df, sf)));
        let has_p = v128_or(dp, sn);
        let has_n = v128_or(dn, sp);
        let cancel = v128_and(has_p, has_n);
        let res = v128_bitselect(ninf, v128_bitselect(pinf, diff, has_p), has_n);
        v128_store(dc, v128_bitselect(zero, res, cancel));
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn add_assign_i16_wasm(_token: Wasm128Token, dst: &mut [i16], src: &[i16]) {
    let pinf = i16x8_splat(32_767);
    let ninf = i16x8_splat(-32_767);
    let lo = i16x8_splat(-16_383);
    let hi = i16x8_splat(16_383);
    let zero = i16x8_splat(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = v128_load(&*dc);
        let sv = v128_load(sc);
        let dp = i16x8_eq(dv, pinf);
        let dn = i16x8_eq(dv, ninf);
        let sp = i16x8_eq(sv, pinf);
        let sn = i16x8_eq(sv, ninf);
        let df = i16x8_max(lo, i16x8_min(hi, dv));
        let sf = i16x8_max(lo, i16x8_min(hi, sv));
        let sum = i16x8_max(lo, i16x8_min(hi, i16x8_add_sat(df, sf)));
        let has_p = v128_or(dp, sp);
        let has_n = v128_or(dn, sn);
        let cancel = v128_and(has_p, has_n);
        let res = v128_bitselect(ninf, v128_bitselect(pinf, sum, has_p), has_n);
        v128_store(dc, v128_bitselect(zero, res, cancel));
    }
    scalar::add_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn sub_assign_i16_wasm(_token: Wasm128Token, dst: &mut [i16], src: &[i16]) {
    let pinf = i16x8_splat(32_767);
    let ninf = i16x8_splat(-32_767);
    let lo = i16x8_splat(-16_383);
    let hi = i16x8_splat(16_383);
    let zero = i16x8_splat(0);
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let (s_chunks, s_rest) = src.as_chunks::<8>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let dv = v128_load(&*dc);
        let sv = v128_load(sc);
        let dp = i16x8_eq(dv, pinf);
        let dn = i16x8_eq(dv, ninf);
        let sp = i16x8_eq(sv, pinf);
        let sn = i16x8_eq(sv, ninf);
        let df = i16x8_max(lo, i16x8_min(hi, dv));
        let sf = i16x8_max(lo, i16x8_min(hi, sv));
        let diff = i16x8_max(lo, i16x8_min(hi, i16x8_sub_sat(df, sf)));
        let has_p = v128_or(dp, sn);
        let has_n = v128_or(dn, sp);
        let cancel = v128_and(has_p, has_n);
        let res = v128_bitselect(ninf, v128_bitselect(pinf, diff, has_p), has_n);
        v128_store(dc, v128_bitselect(zero, res, cancel));
    }
    scalar::sub_assign(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn all_finite_i8_wasm(_token: Wasm128Token, values: &[i8]) -> bool {
    let pinf = i8x16_splat(127);
    let ninf = i8x16_splat(-127);
    let (chunks, rest) = values.as_chunks::<16>();
    for chunk in chunks {
        let v = v128_load(chunk);
        let s = v128_or(i8x16_eq(v, pinf), i8x16_eq(v, ninf));
        if v128_any_true(s) {
            return false;
        }
    }
    scalar::all_finite(rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_into_i8_wasm(_token: Wasm128Token, values: &[i8], bits: &mut [u8]) {
    let zero = i8x16_splat(0);
    let one = u8x16_splat(1);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (b_chunks, b_rest) = bits.as_chunks_mut::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let res = v128_and(i8x16_lt(v128_load(vc), zero), one);
        v128_store(bc, res);
    }
    scalar::hard_into(v_rest, b_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn magnitudes_into_i8_wasm(_token: Wasm128Token, values: &[i8], out: &mut [i8]) {
    let pinf = i8x16_splat(127);
    let (v_chunks, v_rest) = values.as_chunks::<16>();
    let (o_chunks, o_rest) = out.as_chunks_mut::<16>();
    for (vc, oc) in v_chunks.iter().zip(o_chunks) {
        let (fin, is_p, is_n) = canon_i8_wasm(v128_load(vc));
        let abs = i8x16_abs(fin);
        v128_store(oc, v128_bitselect(pinf, abs, v128_or(is_p, is_n)));
    }
    scalar::magnitudes_into(v_rest, o_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn min_sum_i8_wasm(
    _token: Wasm128Token,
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
    let m1_vec = i8x16_splat(m1);
    let m2_vec = i8x16_splat(m2);
    let zero = i8x16_splat(0);
    let parity = i8x16_splat(if state.negative_parity { -1 } else { 0 });
    let lanes = v128_load(&LANES_16);
    let (chunks, rest) = messages.as_chunks_mut::<16>();
    let tail_start = chunks.len() * 16;
    for (chunk_idx, chunk) in chunks.iter_mut().enumerate() {
        let pos = chunk_idx * 16;
        let input = v128_load(&*chunk);
        let out_sign = v128_xor(i8x16_lt(input, zero), parity);
        let argmin = if (pos..pos + 16).contains(&state.min_index) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let rel = (state.min_index - pos) as i8;
            i8x16_eq(lanes, i8x16_splat(rel))
        } else {
            zero
        };
        let mags = v128_bitselect(m2_vec, m1_vec, argmin);
        let signed = i8x16_sub(v128_xor(mags, out_sign), out_sign);
        v128_store(chunk, signed);
    }
    write_i8_from_state(rest, tail_start, state, normalization, offset);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hadamard_f32_wasm(_token: Wasm128Token, values: &mut [f32]) {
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
                let a = v128_load(&*lc);
                let b = v128_load(&*rc);
                v128_store(lc, f32x4_add(a, b));
                v128_store(rc, f32x4_sub(a, b));
            }
        }
        half *= 2;
    }
}
