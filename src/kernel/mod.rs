//! Single-source `simdispatch` runtime backend selection and safe kernel routing.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod aarch64;
pub(crate) mod scalar;
#[cfg(all(feature = "simd", target_arch = "wasm32"))]
pub(crate) mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;

use simdispatch::Backend;

#[cfg(feature = "simd")]
use simdispatch::Selection;

/// Tiers implemented for likelihood metric kernels (`V4` optional via `simd512`).
#[cfg_attr(not(any(feature = "simd", feature = "internals")), allow(dead_code))]
pub(crate) const SOFTMETRIC_TIERS: &[Backend] = &[
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    Backend::V4,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V3,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V2,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V1,
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    Backend::Neon,
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    Backend::Wasm128,
    Backend::Scalar,
];

#[cfg(feature = "simd")]
struct Resolved {
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    backend: Backend,
    #[cfg(target_arch = "x86_64")]
    x86: X86Token,
    #[cfg(target_arch = "aarch64")]
    neon: Option<archmage::NeonToken>,
    #[cfg(target_arch = "wasm32")]
    wasm: Option<archmage::Wasm128Token>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
enum X86Token {
    #[cfg(feature = "simd512")]
    V4(archmage::X64V4Token),
    V3(archmage::X64V3Token),
    V2(archmage::X64V2Token),
    V1(archmage::X64V1Token),
    Scalar,
}

#[cfg(feature = "simd")]
static DISPATCH: std::sync::LazyLock<Resolved> = std::sync::LazyLock::new(|| {
    use archmage::SimdToken as _;

    let backend = Selection::new("SIMD_BACKEND")
        .supports(SOFTMETRIC_TIERS)
        .resolve();

    #[cfg(target_arch = "x86_64")]
    let x86 = match backend {
        #[cfg(feature = "simd512")]
        Backend::V4 => X86Token::V4(
            archmage::X64V4Token::summon()
                .expect("selected x86 V4 backend must summon its capability token"),
        ),
        Backend::V3 => X86Token::V3(
            archmage::X64V3Token::summon()
                .expect("selected x86 V3 backend must summon its capability token"),
        ),
        Backend::V2 => X86Token::V2(
            archmage::X64V2Token::summon()
                .expect("selected x86 V2 backend must summon its capability token"),
        ),
        Backend::V1 => X86Token::V1(
            archmage::X64V1Token::summon()
                .expect("selected x86 V1 backend must summon its capability token"),
        ),
        _ => X86Token::Scalar,
    };

    #[cfg(target_arch = "aarch64")]
    let neon = if backend == Backend::Neon {
        Some(
            archmage::NeonToken::summon()
                .expect("selected NEON backend must summon its capability token"),
        )
    } else {
        None
    };

    #[cfg(target_arch = "wasm32")]
    let wasm = if backend == Backend::Wasm128 {
        Some(
            archmage::Wasm128Token::summon()
                .expect("selected Wasm128 backend must summon its capability token"),
        )
    } else {
        None
    };

    Resolved {
        backend,
        #[cfg(target_arch = "x86_64")]
        x86,
        #[cfg(target_arch = "aarch64")]
        neon,
        #[cfg(target_arch = "wasm32")]
        wasm,
    }
});

/// Active backend tier resolved for this process.
#[cfg(feature = "internals")]
#[inline]
#[must_use]
pub(crate) fn backend() -> Backend {
    #[cfg(feature = "simd")]
    {
        DISPATCH.backend
    }
    #[cfg(not(feature = "simd"))]
    {
        Backend::Scalar
    }
}

pub(crate) fn canonicalize_i8(values: &mut [i8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::canonicalize_i8_v4(t, values),
        X86Token::V3(t) => return x86::canonicalize_i8_v3(t, values),
        X86Token::V2(t) => return x86::canonicalize_i8_v2(t, values),
        X86Token::V1(t) => return x86::canonicalize_i8_v1(t, values),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::canonicalize_i8_neon(t, values);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::canonicalize_i8_wasm(t, values);
    }
    scalar::canonicalize_in_place(values);
}

pub(crate) fn canonicalize_i16(values: &mut [i16]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::canonicalize_i16_v4(t, values),
        X86Token::V3(t) => return x86::canonicalize_i16_v3(t, values),
        X86Token::V2(t) => return x86::canonicalize_i16_v1(t.v1(), values),
        X86Token::V1(t) => return x86::canonicalize_i16_v1(t, values),
        X86Token::Scalar => {}
    }
    scalar::canonicalize_in_place(values);
}

pub(crate) fn canonicalize_f32(values: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::canonicalize_f32_v4(t, values),
        X86Token::V3(t) => return x86::canonicalize_f32_v3(t, values),
        X86Token::V2(t) => return x86::canonicalize_f32_v1(t.v1(), values),
        X86Token::V1(t) => return x86::canonicalize_f32_v1(t, values),
        X86Token::Scalar => {}
    }
    scalar::canonicalize_in_place(values);
}

pub(crate) fn add_assign_i8(dst: &mut [i8], src: &[i8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::add_assign_i8_v4(t, dst, src),
        X86Token::V3(t) => return x86::add_assign_i8_v3(t, dst, src),
        X86Token::V2(t) => return x86::add_assign_i8_v2(t, dst, src),
        X86Token::V1(t) => return x86::add_assign_i8_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::add_assign_i8_neon(t, dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::add_assign_i8_wasm(t, dst, src);
    }
    scalar::add_assign(dst, src);
}

pub(crate) fn add_assign_i16(dst: &mut [i16], src: &[i16]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::add_assign_i16_v4(t, dst, src),
        X86Token::V3(t) => return x86::add_assign_i16_v3(t, dst, src),
        X86Token::V2(t) => return x86::add_assign_i16_v1(t.v1(), dst, src),
        X86Token::V1(t) => return x86::add_assign_i16_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::add_assign_i16_neon(t, dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::add_assign_i16_wasm(t, dst, src);
    }
    scalar::add_assign(dst, src);
}

pub(crate) fn add_assign_f32(dst: &mut [f32], src: &[f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::add_assign_f32_v4(t, dst, src),
        X86Token::V3(t) => return x86::add_assign_f32_v3(t, dst, src),
        X86Token::V2(t) => return x86::add_assign_f32_v1(t.v1(), dst, src),
        X86Token::V1(t) => return x86::add_assign_f32_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    scalar::add_assign(dst, src);
}

pub(crate) fn sub_assign_i8(dst: &mut [i8], src: &[i8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::sub_assign_i8_v4(t, dst, src),
        X86Token::V3(t) => return x86::sub_assign_i8_v3(t, dst, src),
        X86Token::V2(t) => return x86::sub_assign_i8_v2(t, dst, src),
        X86Token::V1(t) => return x86::sub_assign_i8_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::sub_assign_i8_neon(t, dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::sub_assign_i8_wasm(t, dst, src);
    }
    scalar::sub_assign(dst, src);
}

pub(crate) fn sub_assign_i16(dst: &mut [i16], src: &[i16]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::sub_assign_i16_v4(t, dst, src),
        X86Token::V3(t) => return x86::sub_assign_i16_v3(t, dst, src),
        X86Token::V2(t) => return x86::sub_assign_i16_v1(t.v1(), dst, src),
        X86Token::V1(t) => return x86::sub_assign_i16_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::sub_assign_i16_neon(t, dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::sub_assign_i16_wasm(t, dst, src);
    }
    scalar::sub_assign(dst, src);
}

pub(crate) fn sub_assign_f32(dst: &mut [f32], src: &[f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::sub_assign_f32_v4(t, dst, src),
        X86Token::V3(t) => return x86::sub_assign_f32_v3(t, dst, src),
        X86Token::V2(t) => return x86::sub_assign_f32_v1(t.v1(), dst, src),
        X86Token::V1(t) => return x86::sub_assign_f32_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    scalar::sub_assign(dst, src);
}

#[must_use]
pub(crate) fn all_finite_i8(values: &[i8]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::all_finite_i8_v4(t, values),
        X86Token::V3(t) => return x86::all_finite_i8_v3(t, values),
        X86Token::V2(t) => return x86::all_finite_i8_v1(t.v1(), values),
        X86Token::V1(t) => return x86::all_finite_i8_v1(t, values),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::all_finite_i8_neon(t, values);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::all_finite_i8_wasm(t, values);
    }
    scalar::all_finite(values)
}

#[must_use]
pub(crate) fn all_finite_i16(values: &[i16]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::all_finite_i16_v4(t, values),
        X86Token::V3(t) => return x86::all_finite_i16_v3(t, values),
        X86Token::V2(t) => return x86::all_finite_i16_v1(t.v1(), values),
        X86Token::V1(t) => return x86::all_finite_i16_v1(t, values),
        X86Token::Scalar => {}
    }
    scalar::all_finite(values)
}

#[must_use]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::all_finite_f32_v4(t, values),
        X86Token::V3(t) => return x86::all_finite_f32_v3(t, values),
        X86Token::V2(t) => return x86::all_finite_f32_v1(t.v1(), values),
        X86Token::V1(t) => return x86::all_finite_f32_v1(t, values),
        X86Token::Scalar => {}
    }
    scalar::all_finite_f32(values)
}

#[must_use]
pub(crate) fn find_first_zero_f32(values: &[f32]) -> Option<usize> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::find_first_zero_f32_v4(t, values),
        X86Token::V3(t) => return x86::find_first_zero_f32_v3(t, values),
        X86Token::V2(t) => return x86::find_first_zero_f32_v1(t.v1(), values),
        X86Token::V1(t) => return x86::find_first_zero_f32_v1(t, values),
        X86Token::Scalar => {}
    }
    scalar::find_first_zero_f32(values)
}

pub(crate) fn argmax_zero_rows_f32<T, F: Fn(usize) -> T>(
    values: &[f32],
    order: usize,
    out: &mut [T],
    convert: F,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::argmax_zero_rows_f32_v4(t, values, order, out, convert),
        X86Token::V3(t) => return x86::argmax_zero_rows_f32_v3(t, values, order, out, convert),
        X86Token::V2(t) => {
            return x86::argmax_zero_rows_f32_v1(t.v1(), values, order, out, convert);
        }
        X86Token::V1(t) => return x86::argmax_zero_rows_f32_v1(t, values, order, out, convert),
        X86Token::Scalar => {}
    }
    scalar::argmax_zero_rows_f32(values, order, out, convert);
}

pub(crate) fn hard_into_i8(values: &[i8], bits: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hard_into_i8_v4(t, values, bits),
        X86Token::V3(t) => return x86::hard_into_i8_v3(t, values, bits),
        X86Token::V2(t) => return x86::hard_into_i8_v1(t.v1(), values, bits),
        X86Token::V1(t) => return x86::hard_into_i8_v1(t, values, bits),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::hard_into_i8_neon(t, values, bits);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::hard_into_i8_wasm(t, values, bits);
    }
    scalar::hard_into(values, bits);
}

pub(crate) fn hard_into_i16(values: &[i16], bits: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hard_into_i16_v4(t, values, bits),
        X86Token::V3(t) => return x86::hard_into_i16_v3(t, values, bits),
        X86Token::V2(t) => return x86::hard_into_i16_v1(t.v1(), values, bits),
        X86Token::V1(t) => return x86::hard_into_i16_v1(t, values, bits),
        X86Token::Scalar => {}
    }
    scalar::hard_into(values, bits);
}

pub(crate) fn hard_into_f32(values: &[f32], bits: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hard_into_f32_v3(t.v3(), values, bits),
        X86Token::V3(t) => return x86::hard_into_f32_v3(t, values, bits),
        X86Token::V2(t) => return x86::hard_into_f32_v1(t.v1(), values, bits),
        X86Token::V1(t) => return x86::hard_into_f32_v1(t, values, bits),
        X86Token::Scalar => {}
    }
    scalar::hard_into(values, bits);
}

pub(crate) fn magnitudes_into_i8(values: &[i8], out: &mut [i8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::magnitudes_into_i8_v4(t, values, out),
        X86Token::V3(t) => return x86::magnitudes_into_i8_v3(t, values, out),
        X86Token::V2(t) => return x86::magnitudes_into_i8_v2(t, values, out),
        X86Token::V1(t) => return x86::magnitudes_into_i8_v1(t, values, out),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::magnitudes_into_i8_neon(t, values, out);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::magnitudes_into_i8_wasm(t, values, out);
    }
    scalar::magnitudes_into(values, out);
}

pub(crate) fn magnitudes_into_i16(values: &[i16], out: &mut [i16]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::magnitudes_into_i16_v4(t, values, out),
        X86Token::V3(t) => return x86::magnitudes_into_i16_v3(t, values, out),
        X86Token::V2(t) => return x86::magnitudes_into_i16_v1(t.v1(), values, out),
        X86Token::V1(t) => return x86::magnitudes_into_i16_v1(t, values, out),
        X86Token::Scalar => {}
    }
    scalar::magnitudes_into(values, out);
}

pub(crate) fn magnitudes_into_f32(values: &[f32], out: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::magnitudes_into_f32_v4(t, values, out),
        X86Token::V3(t) => return x86::magnitudes_into_f32_v3(t, values, out),
        X86Token::V2(t) => return x86::magnitudes_into_f32_v1(t.v1(), values, out),
        X86Token::V1(t) => return x86::magnitudes_into_f32_v1(t, values, out),
        X86Token::Scalar => {}
    }
    scalar::magnitudes_into(values, out);
}

pub(crate) fn min_sum_i8(messages: &mut [i8], normalization: f32, offset: f32) {
    if messages.len() < 16 {
        scalar::min_sum_i8(messages, normalization, offset);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::min_sum_i8_v4(t, messages, normalization, offset),
        X86Token::V3(t) => return x86::min_sum_i8_v3(t, messages, normalization, offset),
        X86Token::V2(t) => return x86::min_sum_i8_v2(t, messages, normalization, offset),
        X86Token::V1(t) => return x86::min_sum_i8_v1(t, messages, normalization, offset),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::min_sum_i8_neon(t, messages, normalization, offset);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::min_sum_i8_wasm(t, messages, normalization, offset);
    }
    scalar::min_sum_i8(messages, normalization, offset);
}

pub(crate) fn min_sum_i16(messages: &mut [i16], normalization: f32, offset: f32) {
    if messages.len() < 8 {
        scalar::min_sum_i16(messages, normalization, offset);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::min_sum_i16_v4(t, messages, normalization, offset),
        X86Token::V3(t) => return x86::min_sum_i16_v3(t, messages, normalization, offset),
        X86Token::V2(t) => return x86::min_sum_i16_v2(t, messages, normalization, offset),
        X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::min_sum_i16(messages, normalization, offset);
}

pub(crate) fn min_sum_f32(messages: &mut [f32], normalization: f32, offset: f32) {
    if messages.len() < 8 {
        scalar::min_sum_f32(messages, normalization, offset);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::min_sum_f32_v4(t, messages, normalization, offset),
        X86Token::V3(t) => return x86::min_sum_f32_v3(t, messages, normalization, offset),
        X86Token::V2(t) => return x86::min_sum_f32_v1(t.v1(), messages, normalization, offset),
        X86Token::V1(t) => return x86::min_sum_f32_v1(t, messages, normalization, offset),
        X86Token::Scalar => {}
    }
    scalar::min_sum_f32(messages, normalization, offset);
}

pub(crate) fn uniform_quantize_i8(scale: f32, input: &[f32], output: &mut [i8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::uniform_quantize_i8_v4(t, scale, input, output),
        X86Token::V3(t) => return x86::uniform_quantize_i8_v3(t, scale, input, output),
        X86Token::V2(t) => return x86::uniform_quantize_i8_v2(t, scale, input, output),
        X86Token::V1(t) => return x86::uniform_quantize_i8_v1(t, scale, input, output),
        X86Token::Scalar => {}
    }
    scalar::uniform_quantize_i8(scale, input, output);
}

pub(crate) fn uniform_quantize_i16(scale: f32, input: &[f32], output: &mut [i16]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::uniform_quantize_i16_v4(t, scale, input, output),
        X86Token::V3(t) => return x86::uniform_quantize_i16_v3(t, scale, input, output),
        X86Token::V2(t) => return x86::uniform_quantize_i16_v2(t, scale, input, output),
        X86Token::V1(t) => return x86::uniform_quantize_i16_v1(t, scale, input, output),
        X86Token::Scalar => {}
    }
    scalar::uniform_quantize_i16(scale, input, output);
}

pub(crate) fn quasi_quantize_i8(
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i8],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::quasi_quantize_i8_v4(t, scale, threshold, growth, input, output);
        }
        X86Token::V3(t) => {
            return x86::quasi_quantize_i8_v3(t, scale, threshold, growth, input, output);
        }
        X86Token::V2(t) => {
            return x86::quasi_quantize_i8_v2(t, scale, threshold, growth, input, output);
        }
        X86Token::V1(t) => {
            return x86::quasi_quantize_i8_v1(t, scale, threshold, growth, input, output);
        }
        X86Token::Scalar => {}
    }
    scalar::quasi_quantize_i8(scale, threshold, growth, input, output);
}

pub(crate) fn quasi_quantize_i16(
    scale: f32,
    threshold: f32,
    growth: f32,
    input: &[f32],
    output: &mut [i16],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::quasi_quantize_i16_v4(t, scale, threshold, growth, input, output);
        }
        X86Token::V3(t) => {
            return x86::quasi_quantize_i16_v3(t, scale, threshold, growth, input, output);
        }
        X86Token::V2(t) => {
            return x86::quasi_quantize_i16_v2(t, scale, threshold, growth, input, output);
        }
        X86Token::V1(t) => {
            return x86::quasi_quantize_i16_v1(t, scale, threshold, growth, input, output);
        }
        X86Token::Scalar => {}
    }
    scalar::quasi_quantize_i16(scale, threshold, growth, input, output);
}

pub(crate) fn min_sum_striped_i8(
    messages: &mut [i8],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::min_sum_striped_i8_v4(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V3(t) => {
            return x86::min_sum_striped_i8_v3(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V2(t) => {
            return x86::min_sum_striped_i8_v2(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V1(t) => {
            return x86::min_sum_striped_i8_v1(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::Scalar => {}
    }
    scalar::min_sum_striped_i8(messages, degree, lanes, normalization, offset);
}

pub(crate) fn min_sum_striped_i16(
    messages: &mut [i16],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::min_sum_striped_i16_v4(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V3(t) => {
            return x86::min_sum_striped_i16_v3(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V2(t) => {
            return x86::min_sum_striped_i16_v2(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V1(t) => {
            return x86::min_sum_striped_i16_v1(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::Scalar => {}
    }
    scalar::min_sum_striped_i16(messages, degree, lanes, normalization, offset);
}

pub(crate) fn min_sum_striped_f32(
    messages: &mut [f32],
    degree: usize,
    lanes: usize,
    normalization: f32,
    offset: f32,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::min_sum_striped_f32_v4(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V3(t) => {
            return x86::min_sum_striped_f32_v3(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::V2(t) => {
            return x86::min_sum_striped_f32_v1(
                t.v1(),
                messages,
                degree,
                lanes,
                normalization,
                offset,
            );
        }
        X86Token::V1(t) => {
            return x86::min_sum_striped_f32_v1(t, messages, degree, lanes, normalization, offset);
        }
        X86Token::Scalar => {}
    }
    scalar::min_sum_striped_f32(messages, degree, lanes, normalization, offset);
}

pub(crate) fn spa_fast_f64(scratch: &mut [f64]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::spa_fast_f64_v4(t, scratch),
        X86Token::V3(t) => return x86::spa_fast_f64_v3(t, scratch),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::spa_fast_f64(scratch);
}

pub(crate) fn validate_log_row_max_f32(values: &[f32]) -> Option<f32> {
    if values.len() < 8 {
        return None;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::validate_log_row_max_f32_v4(t, values),
        X86Token::V3(t) => return x86::validate_log_row_max_f32_v3(t, values),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    let _ = values;
    None
}

pub(crate) fn validate_and_normalize_log_in_place_f32(values: &mut [f32]) -> bool {
    if values.len() < 8 {
        return false;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::validate_and_normalize_log_in_place_f32_v4(t, values),
        X86Token::V3(t) => return x86::validate_and_normalize_log_in_place_f32_v3(t, values),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    let _ = values;
    false
}

pub(crate) fn normalize_log_into_f32(src: &[f32], max: f32, dst: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::normalize_log_into_f32_v4(t, src, max, dst),
        X86Token::V3(t) => return x86::normalize_log_into_f32_v3(t, src, max, dst),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::normalize_log_into_f32(src, max, dst);
}

pub(crate) fn normalize_log_in_place_f32(values: &mut [f32], max: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::normalize_log_in_place_f32_v4(t, values, max),
        X86Token::V3(t) => return x86::normalize_log_in_place_f32_v3(t, values, max),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::normalize_log_in_place_f32(values, max);
}

pub(crate) fn probabilities_to_log_f32(probs: &[f32], max_p: f32, dst: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::probabilities_to_log_f32_v4(t, probs, max_p, dst),
        X86Token::V3(t) => return x86::probabilities_to_log_f32_v3(t, probs, max_p, dst),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::probabilities_to_log_f32(probs, max_p, dst);
}

pub(crate) fn log_to_probabilities_f32(log: &[f32], max: f32, out: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::log_to_probabilities_f32_v4(t, log, max, out),
        X86Token::V3(t) => return x86::log_to_probabilities_f32_v3(t, log, max, out),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    scalar::log_to_probabilities_f32(log, max, out);
}

pub(crate) fn hadamard_f32(values: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hadamard_f32_v4(t, values),
        X86Token::V3(t) => return x86::hadamard_f32_v3(t, values),
        X86Token::V2(t) => return x86::hadamard_f32_v1(t.v1(), values),
        X86Token::V1(t) => return x86::hadamard_f32_v1(t, values),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::hadamard_f32_neon(t, values);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::hadamard_f32_wasm(t, values);
    }
    scalar::hadamard(values);
}

pub(crate) fn inverse_hadamard_f32(values: &mut [f32], inv: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::inverse_hadamard_f32_v4(t, values, inv),
        X86Token::V3(t) => return x86::inverse_hadamard_f32_v3(t, values, inv),
        X86Token::V2(_) | X86Token::V1(_) | X86Token::Scalar => {}
    }
    hadamard_f32(values);
    for slot in values.iter_mut() {
        *slot *= inv;
    }
}
