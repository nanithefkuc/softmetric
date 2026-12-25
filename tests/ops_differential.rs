use softmetric::ops;

const LENGTHS: &[usize] = &[
    0, 1, 2, 3, 5, 6, 7, 8, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
    513,
];

fn make_i8_vec(len: usize, seed: u64) -> Vec<i8> {
    let table = [
        -128i8, -127, -126, -64, -63, -40, -17, -1, 0, 1, 17, 40, 63, 64, 126, 127,
    ];
    (0..len)
        .map(|i| table[((i as u64).wrapping_mul(13) ^ seed) as usize % table.len()])
        .collect()
}

fn make_i16_vec(len: usize, seed: u64) -> Vec<i16> {
    let table = [
        i16::MIN,
        -32_767,
        -32_766,
        -16_384,
        -16_383,
        -2_000,
        -1,
        0,
        1,
        2_000,
        16_383,
        16_384,
        32_766,
        32_767,
    ];
    (0..len)
        .map(|i| table[((i as u64).wrapping_mul(17) ^ seed) as usize % table.len()])
        .collect()
}

fn make_f32_vec(len: usize, seed: u64) -> Vec<f32> {
    let table = [
        f32::NEG_INFINITY,
        -1.5e6,
        -1.0e6,
        -25.5,
        -0.0,
        0.0,
        0.25,
        25.5,
        1.0e6,
        1.5e6,
        f32::INFINITY,
        f32::NAN,
    ];
    (0..len)
        .map(|i| table[((i as u64).wrapping_mul(19) ^ seed) as usize % table.len()])
        .collect()
}

#[test]
fn public_bulk_ops_across_all_lengths() {
    for &len in LENGTHS {
        let base_a8 = make_i8_vec(len, 1);
        let base_b8 = make_i8_vec(len, 7);
        let base_a16 = make_i16_vec(len, 3);
        let base_b16 = make_i16_vec(len, 11);
        let base_af32 = make_f32_vec(len, 5);

        let mut c8 = base_a8.clone();
        ops::canonicalize_in_place(&mut c8);
        let mut c16 = base_a16.clone();
        ops::canonicalize_in_place(&mut c16);

        let mut add8 = base_a8.clone();
        ops::add_assign(&mut add8, &base_b8);
        let mut sub8 = base_a8.clone();
        ops::sub_assign(&mut sub8, &base_b8);
        let mut add16 = base_a16.clone();
        ops::add_assign(&mut add16, &base_b16);
        let mut sub16 = base_a16.clone();
        ops::sub_assign(&mut sub16, &base_b16);

        let mut bits = vec![0u8; len];
        ops::hard_into(&base_a8, &mut bits);
        ops::hard_into(&base_a16, &mut bits);
        ops::hard_into(&base_af32, &mut bits);

        let mut mag8 = vec![0i8; len];
        ops::magnitudes_into(&base_a8, &mut mag8);
        let mut mag16 = vec![0i16; len];
        ops::magnitudes_into(&base_a16, &mut mag16);

        let mut ms8 = base_a8;
        ops::min_sum_extrinsic(&mut ms8, 0.75, 1.0);
        let mut ms16 = base_a16;
        ops::min_sum_extrinsic(&mut ms16, 0.75, 2.0);
        assert_eq!(
            ops::all_finite(&c8),
            c8.iter().all(|&v| v != 127 && v != -127)
        );
        assert_eq!(
            ops::all_finite(&c16),
            c16.iter().all(|&v| v != 32_767 && v != -32_767)
        );
    }
}

#[cfg(feature = "internals")]
mod tier_diff {
    use super::*;
    use softmetric::internals;
    use softmetric::llr::Llr;

    #[test]
    fn active_x86_tiers_match_scalar_across_all_boundaries() {
        #[cfg(target_arch = "x86_64")]
        {
            // Verify baseline x86 tiers actually execute instead of skipping.
            let mut probe = [1i8; 64];
            assert!(internals::x86_v1::canonicalize_i8(&mut probe).is_some());
            assert!(internals::x86_v2::canonicalize_i8(&mut probe).is_some());
            assert!(internals::x86_v3::canonicalize_i8(&mut probe).is_some());
        }

        for &len in LENGTHS {
            let base_a8 = make_i8_vec(len, 1);
            let base_b8 = make_i8_vec(len, 7);
            let base_a16 = make_i16_vec(len, 3);
            let base_b16 = make_i16_vec(len, 11);
            let base_af32 = make_f32_vec(len, 5);

            // Scalar reference outputs
            let mut ref_canon8 = base_a8.clone();
            internals::scalar::canonicalize_in_place(&mut ref_canon8);
            let mut ref_canon16 = base_a16.clone();
            internals::scalar::canonicalize_in_place(&mut ref_canon16);
            let mut ref_add8 = base_a8.clone();
            internals::scalar::add_assign(&mut ref_add8, &base_b8);
            let mut ref_sub8 = base_a8.clone();
            internals::scalar::sub_assign(&mut ref_sub8, &base_b8);
            let mut ref_add16 = base_a16.clone();
            internals::scalar::add_assign(&mut ref_add16, &base_b16);
            let mut ref_sub16 = base_a16.clone();
            internals::scalar::sub_assign(&mut ref_sub16, &base_b16);
            let ref_fin8 = internals::scalar::all_finite(&base_a8);
            let ref_fin16 = internals::scalar::all_finite(&base_a16);
            let mut ref_hard8 = vec![0u8; len];
            internals::scalar::hard_into(&base_a8, &mut ref_hard8);
            let mut ref_hard16 = vec![0u8; len];
            internals::scalar::hard_into(&base_a16, &mut ref_hard16);
            let mut ref_hardf32 = vec![0u8; len];
            internals::scalar::hard_into(&base_af32, &mut ref_hardf32);
            let mut ref_mag8 = vec![0i8; len];
            internals::scalar::magnitudes_into(&base_a8, &mut ref_mag8);
            let mut ref_mag16 = vec![0i16; len];
            internals::scalar::magnitudes_into(&base_a16, &mut ref_mag16);

            let mut ref_ms8 = base_a8.clone();
            internals::scalar::min_sum_i8(&mut ref_ms8, 0.75, 1.0);
            let mut ref_ms16 = base_a16.clone();
            internals::scalar::min_sum_i16(&mut ref_ms16, 0.75, 2.0);

            let mut ref_ms_f32 = base_af32.clone();
            internals::scalar::min_sum_f32(&mut ref_ms_f32, 0.75, 0.5);
            let mut act_ms_f32 = base_af32.clone();
            ops::min_sum_extrinsic(&mut act_ms_f32, 0.75, 0.5);
            assert_eq!(act_ms_f32, ref_ms_f32);
            assert_eq!(
                internals::scalar::all_finite_f32(&base_af32),
                ops::all_finite(&base_af32)
            );

            // Dispatched ops must match scalar identically.
            let mut act_canon8 = base_a8.clone();
            ops::canonicalize_in_place(&mut act_canon8);
            assert_eq!(act_canon8, ref_canon8);
            let mut act_add8 = base_a8.clone();
            ops::add_assign(&mut act_add8, &base_b8);
            assert_eq!(act_add8, ref_add8);
            let mut act_sub8 = base_a8.clone();
            ops::sub_assign(&mut act_sub8, &base_b8);
            assert_eq!(act_sub8, ref_sub8);
            let mut act_ms8 = base_a8.clone();
            ops::min_sum_extrinsic(&mut act_ms8, 0.75, 1.0);
            assert_eq!(act_ms8, ref_ms8);
            assert_eq!(ops::all_finite(&base_a8), ref_fin8);
            assert_eq!(ops::all_finite(&base_a16), ref_fin16);

            // Test finite fast-path as well as mixed sentinel inputs.
            let mut finite_8: Vec<i8> = base_a8
                .iter()
                .map(|&v| if v.is_infinite() { 19 } else { v })
                .collect();
            let mut ref_fin8_ms = finite_8.clone();
            internals::scalar::min_sum_i8(&mut ref_fin8_ms, 0.875, 0.5);
            ops::min_sum_extrinsic(&mut finite_8, 0.875, 0.5);
            assert_eq!(finite_8, ref_fin8_ms);

            assert!(!internals::supported_backends().is_empty());
            let _ = internals::active_backend();

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut v = base_a8.clone();
                if internals::x86_v1::canonicalize_i8(&mut v).is_some() {
                    assert_eq!(v, ref_canon8);
                }
                let mut v = base_a16.clone();
                if internals::x86_v1::canonicalize_i16(&mut v).is_some() {
                    assert_eq!(v, ref_canon16);
                }
                let mut v = base_a8.clone();
                if internals::x86_v1::add_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_add8);
                }
                let mut v = base_a8.clone();
                if internals::x86_v1::sub_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_sub8);
                }
                let mut v = base_a16.clone();
                if internals::x86_v1::add_assign_i16(&mut v, &base_b16).is_some() {
                    assert_eq!(v, ref_add16);
                }
                let mut v = base_a16.clone();
                if internals::x86_v1::sub_assign_i16(&mut v, &base_b16).is_some() {
                    assert_eq!(v, ref_sub16);
                }
                assert_eq!(internals::x86_v1::all_finite_i8(&base_a8), Some(ref_fin8));
                assert_eq!(
                    internals::x86_v1::all_finite_i16(&base_a16),
                    Some(ref_fin16)
                );
                let mut b = vec![0u8; len];
                if internals::x86_v1::hard_into_i8(&base_a8, &mut b).is_some() {
                    assert_eq!(b, ref_hard8);
                }
                if internals::x86_v1::hard_into_i16(&base_a16, &mut b).is_some() {
                    assert_eq!(b, ref_hard16);
                }
                if internals::x86_v1::hard_into_f32(&base_af32, &mut b).is_some() {
                    assert_eq!(b, ref_hardf32);
                }
                let mut m8 = vec![0i8; len];
                if internals::x86_v1::magnitudes_into_i8(&base_a8, &mut m8).is_some() {
                    assert_eq!(m8, ref_mag8);
                }
                let mut m16 = vec![0i16; len];
                if internals::x86_v1::magnitudes_into_i16(&base_a16, &mut m16).is_some() {
                    assert_eq!(m16, ref_mag16);
                }
                let mut ms = base_a8.clone();
                if internals::x86_v1::min_sum_i8(&mut ms, 0.75, 1.0).is_some() {
                    assert_eq!(ms, ref_ms8);
                }

                // V2
                let mut v = base_a8.clone();
                if internals::x86_v2::canonicalize_i8(&mut v).is_some() {
                    assert_eq!(v, ref_canon8);
                }
                let mut v = base_a8.clone();
                if internals::x86_v2::add_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_add8);
                }
                let mut v = base_a8.clone();
                if internals::x86_v2::sub_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_sub8);
                }
                let mut m8 = vec![0i8; len];
                if internals::x86_v2::magnitudes_into_i8(&base_a8, &mut m8).is_some() {
                    assert_eq!(m8, ref_mag8);
                }
                let mut ms = base_a8.clone();
                if internals::x86_v2::min_sum_i8(&mut ms, 0.75, 1.0).is_some() {
                    assert_eq!(ms, ref_ms8);
                }
                let mut ms = base_a16.clone();
                if internals::x86_v2::min_sum_i16(&mut ms, 0.75, 2.0).is_some() {
                    assert_eq!(ms, ref_ms16);
                }

                // V3
                let mut v = base_a8.clone();
                if internals::x86_v3::canonicalize_i8(&mut v).is_some() {
                    assert_eq!(v, ref_canon8);
                }
                let mut v = base_a16.clone();
                if internals::x86_v3::canonicalize_i16(&mut v).is_some() {
                    assert_eq!(v, ref_canon16);
                }
                let mut v = base_a8.clone();
                if internals::x86_v3::add_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_add8);
                }
                let mut v = base_a8.clone();
                if internals::x86_v3::sub_assign_i8(&mut v, &base_b8).is_some() {
                    assert_eq!(v, ref_sub8);
                }
                let mut v = base_a16.clone();
                if internals::x86_v3::add_assign_i16(&mut v, &base_b16).is_some() {
                    assert_eq!(v, ref_add16);
                }
                let mut v = base_a16.clone();
                if internals::x86_v3::sub_assign_i16(&mut v, &base_b16).is_some() {
                    assert_eq!(v, ref_sub16);
                }
                assert_eq!(internals::x86_v3::all_finite_i8(&base_a8), Some(ref_fin8));
                assert_eq!(
                    internals::x86_v3::all_finite_i16(&base_a16),
                    Some(ref_fin16)
                );
                let mut b = vec![0u8; len];
                if internals::x86_v3::hard_into_i8(&base_a8, &mut b).is_some() {
                    assert_eq!(b, ref_hard8);
                }
                if internals::x86_v3::hard_into_i16(&base_a16, &mut b).is_some() {
                    assert_eq!(b, ref_hard16);
                }
                if internals::x86_v3::hard_into_f32(&base_af32, &mut b).is_some() {
                    assert_eq!(b, ref_hardf32);
                }
                let mut m8 = vec![0i8; len];
                if internals::x86_v3::magnitudes_into_i8(&base_a8, &mut m8).is_some() {
                    assert_eq!(m8, ref_mag8);
                }
                let mut m16 = vec![0i16; len];
                if internals::x86_v3::magnitudes_into_i16(&base_a16, &mut m16).is_some() {
                    assert_eq!(m16, ref_mag16);
                }
                let mut ms = base_a8.clone();
                if internals::x86_v3::min_sum_i8(&mut ms, 0.75, 1.0).is_some() {
                    assert_eq!(ms, ref_ms8);
                }
                let mut ms = base_a16.clone();
                if internals::x86_v3::min_sum_i16(&mut ms, 0.75, 2.0).is_some() {
                    assert_eq!(ms, ref_ms16);
                }

                // V4 (optional simd512)
                #[cfg(feature = "simd512")]
                {
                    let mut v = base_a8.clone();
                    if internals::x86_v4::canonicalize_i8(&mut v).is_some() {
                        assert_eq!(v, ref_canon8);
                    }
                    let mut v = base_a16.clone();
                    if internals::x86_v4::canonicalize_i16(&mut v).is_some() {
                        assert_eq!(v, ref_canon16);
                    }
                    let mut v = base_a8.clone();
                    if internals::x86_v4::add_assign_i8(&mut v, &base_b8).is_some() {
                        assert_eq!(v, ref_add8);
                    }
                    let mut v = base_a8.clone();
                    if internals::x86_v4::sub_assign_i8(&mut v, &base_b8).is_some() {
                        assert_eq!(v, ref_sub8);
                    }
                    let mut v = base_a16.clone();
                    if internals::x86_v4::add_assign_i16(&mut v, &base_b16).is_some() {
                        assert_eq!(v, ref_add16);
                    }
                    let mut v = base_a16.clone();
                    if internals::x86_v4::sub_assign_i16(&mut v, &base_b16).is_some() {
                        assert_eq!(v, ref_sub16);
                    }
                    if let Some(fin) = internals::x86_v4::all_finite_i8(&base_a8) {
                        assert_eq!(fin, ref_fin8);
                    }
                    if let Some(fin) = internals::x86_v4::all_finite_i16(&base_a16) {
                        assert_eq!(fin, ref_fin16);
                    }
                    let mut b = vec![0u8; len];
                    if internals::x86_v4::hard_into_i8(&base_a8, &mut b).is_some() {
                        assert_eq!(b, ref_hard8);
                    }
                    if internals::x86_v4::hard_into_i16(&base_a16, &mut b).is_some() {
                        assert_eq!(b, ref_hard16);
                    }
                    let mut m8 = vec![0i8; len];
                    if internals::x86_v4::magnitudes_into_i8(&base_a8, &mut m8).is_some() {
                        assert_eq!(m8, ref_mag8);
                    }
                    let mut m16 = vec![0i16; len];
                    if internals::x86_v4::magnitudes_into_i16(&base_a16, &mut m16).is_some() {
                        assert_eq!(m16, ref_mag16);
                    }
                    let mut ms = base_a8.clone();
                    if internals::x86_v4::min_sum_i8(&mut ms, 0.75, 1.0).is_some() {
                        assert_eq!(ms, ref_ms8);
                    }
                    let mut ms = base_a16.clone();
                    if internals::x86_v4::min_sum_i16(&mut ms, 0.75, 2.0).is_some() {
                        assert_eq!(ms, ref_ms16);
                    }
                }
            }
        }
    }

    fn assert_f32_bits_eq(actual: &[f32], expected: &[f32], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{ctx}[{i}]: actual={a:?} (0x{:08x}) expected={e:?} (0x{:08x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn f32_bulk_and_min_sum_tiers_match_scalar_bit_for_bit() {
        for &len in LENGTHS {
            let a = make_f32_vec(len, 13);
            let b = make_f32_vec(len, 29);

            let mut ref_canon = a.clone();
            internals::scalar::canonicalize_in_place(&mut ref_canon);
            let mut ref_add = a.clone();
            internals::scalar::add_assign(&mut ref_add, &b);
            let mut ref_sub = a.clone();
            internals::scalar::sub_assign(&mut ref_sub, &b);
            let ref_fin = internals::scalar::all_finite_f32(&a);
            let mut ref_mag = vec![0.0f32; len];
            internals::scalar::magnitudes_into(&a, &mut ref_mag);

            let mut d_canon = a.clone();
            ops::canonicalize_in_place(&mut d_canon);
            assert_f32_bits_eq(&d_canon, &ref_canon, "disp canon_f32");
            let mut d_add = a.clone();
            ops::add_assign(&mut d_add, &b);
            assert_f32_bits_eq(&d_add, &ref_add, "disp add_f32");
            let mut d_sub = a.clone();
            ops::sub_assign(&mut d_sub, &b);
            assert_f32_bits_eq(&d_sub, &ref_sub, "disp sub_f32");
            assert_eq!(ops::all_finite(&a), ref_fin);
            let mut d_mag = vec![0.0f32; len];
            ops::magnitudes_into(&a, &mut d_mag);
            assert_f32_bits_eq(&d_mag, &ref_mag, "disp mag_f32");

            // Test all-finite subset too.
            let fin_only: Vec<f32> = a
                .iter()
                .map(|&v| if v.is_finite() { v } else { 1.5 })
                .collect();
            assert!(ops::all_finite(&fin_only));

            for &(norm, off) in &[(1.0f32, 0.0f32), (0.75, 0.5), (1.0, 2.0), (0.5, 100.0)] {
                let mut ref_ms = a.clone();
                internals::scalar::min_sum_f32(&mut ref_ms, norm, off);
                let mut disp_ms = a.clone();
                ops::min_sum_extrinsic(&mut disp_ms, norm, off);
                assert_f32_bits_eq(&disp_ms, &ref_ms, "disp ms_f32");

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    let mut v1 = a.clone();
                    if internals::x86_v1::min_sum_f32(&mut v1, norm, off).is_some() {
                        assert_f32_bits_eq(&v1, &ref_ms, "v1 ms_f32");
                    }
                    let mut v3 = a.clone();
                    if internals::x86_v3::min_sum_f32(&mut v3, norm, off).is_some() {
                        assert_f32_bits_eq(&v3, &ref_ms, "v3 ms_f32");
                    }
                    #[cfg(feature = "simd512")]
                    {
                        let mut v4 = a.clone();
                        if internals::x86_v4::min_sum_f32(&mut v4, norm, off).is_some() {
                            assert_f32_bits_eq(&v4, &ref_ms, "v4 ms_f32");
                        }
                    }
                }
            }

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut v = a.clone();
                if internals::x86_v1::canonicalize_f32(&mut v).is_some() {
                    assert_f32_bits_eq(&v, &ref_canon, "v1 canon_f32");
                }
                let mut v = a.clone();
                if internals::x86_v1::add_assign_f32(&mut v, &b).is_some() {
                    assert_f32_bits_eq(&v, &ref_add, "v1 add_f32");
                }
                let mut v = a.clone();
                if internals::x86_v1::sub_assign_f32(&mut v, &b).is_some() {
                    assert_f32_bits_eq(&v, &ref_sub, "v1 sub_f32");
                }
                assert_eq!(internals::x86_v1::all_finite_f32(&a), Some(ref_fin));
                assert_eq!(internals::x86_v1::all_finite_f32(&fin_only), Some(true));
                let mut m = vec![0.0f32; len];
                if internals::x86_v1::magnitudes_into_f32(&a, &mut m).is_some() {
                    assert_f32_bits_eq(&m, &ref_mag, "v1 mag_f32");
                }

                let mut v = a.clone();
                if internals::x86_v3::canonicalize_f32(&mut v).is_some() {
                    assert_f32_bits_eq(&v, &ref_canon, "v3 canon_f32");
                }
                let mut v = a.clone();
                if internals::x86_v3::add_assign_f32(&mut v, &b).is_some() {
                    assert_f32_bits_eq(&v, &ref_add, "v3 add_f32");
                }
                let mut v = a.clone();
                if internals::x86_v3::sub_assign_f32(&mut v, &b).is_some() {
                    assert_f32_bits_eq(&v, &ref_sub, "v3 sub_f32");
                }
                assert_eq!(internals::x86_v3::all_finite_f32(&a), Some(ref_fin));
                assert_eq!(internals::x86_v3::all_finite_f32(&fin_only), Some(true));
                let mut m = vec![0.0f32; len];
                if internals::x86_v3::magnitudes_into_f32(&a, &mut m).is_some() {
                    assert_f32_bits_eq(&m, &ref_mag, "v3 mag_f32");
                }

                #[cfg(feature = "simd512")]
                {
                    let mut v = a.clone();
                    if internals::x86_v4::canonicalize_f32(&mut v).is_some() {
                        assert_f32_bits_eq(&v, &ref_canon, "v4 canon_f32");
                    }
                    let mut v = a.clone();
                    if internals::x86_v4::add_assign_f32(&mut v, &b).is_some() {
                        assert_f32_bits_eq(&v, &ref_add, "v4 add_f32");
                    }
                    let mut v = a.clone();
                    if internals::x86_v4::sub_assign_f32(&mut v, &b).is_some() {
                        assert_f32_bits_eq(&v, &ref_sub, "v4 sub_f32");
                    }
                    if let Some(f) = internals::x86_v4::all_finite_f32(&a) {
                        assert_eq!(f, ref_fin);
                    }
                    let mut m = vec![0.0f32; len];
                    if internals::x86_v4::magnitudes_into_f32(&a, &mut m).is_some() {
                        assert_f32_bits_eq(&m, &ref_mag, "v4 mag_f32");
                    }
                }
            }
        }
        // All-infinite check node preserves sentinels and lowest min_index.
        let infs = vec![f32::INFINITY; 24];
        let mut ref_infs = infs.clone();
        internals::scalar::min_sum_f32(&mut ref_infs, 0.75, 1.0);
        let mut act_infs = infs;
        ops::min_sum_extrinsic(&mut act_infs, 0.75, 1.0);
        assert_f32_bits_eq(&act_infs, &ref_infs, "all inf ms_f32");
    }

    #[test]
    fn min_sum_i8_and_i16_modes_match_scalar() {
        let modes = [
            (1.0f32, 0.0f32),
            (1.0, 1.0),
            (1.0, 100.0),
            (1.0, 0.5),
            (0.75, 1.0),
        ];
        for &len in &[0usize, 1, 2, 6, 15, 16, 24, 31, 32, 64, 65] {
            let a8 = make_i8_vec(len, 21);
            let a16 = make_i16_vec(len, 23);
            for &(norm, off) in &modes {
                let mut r8 = a8.clone();
                internals::scalar::min_sum_i8(&mut r8, norm, off);
                let mut d8 = a8.clone();
                ops::min_sum_extrinsic(&mut d8, norm, off);
                assert_eq!(d8, r8, "i8 len={len} ({norm}, {off})");

                let mut r16 = a16.clone();
                internals::scalar::min_sum_i16(&mut r16, norm, off);
                let mut d16 = a16.clone();
                ops::min_sum_extrinsic(&mut d16, norm, off);
                assert_eq!(d16, r16, "i16 len={len} ({norm}, {off})");
            }
        }
    }

    #[test]
    fn quantize_tiers_match_scalar_bit_for_bit() {
        use softmetric::quantize::{QuasiUniformQuantizer, UniformQuantizer};
        let special = [
            f32::NAN,
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.0e20,
            -100.0,
            -8.0,
            -4.0,
            -0.5,
            -0.125,
            -1.0 / 512.0,
            -0.49999997,
            -0.0,
            0.0,
            f32::from_bits(1),
            1.0 / 512.0,
            0.125,
            0.49999997,
            0.5,
            0.707_106_77,
            4.0,
            8.0,
            100.0,
            1.0e20,
            f32::MAX,
            f32::INFINITY,
        ];
        let u8q = UniformQuantizer::<i8>::new(4.0);
        let u16q = UniformQuantizer::<i16>::new(256.0);
        let q8q = QuasiUniformQuantizer::<i8>::default();
        let q16q = QuasiUniformQuantizer::<i16>::default();
        let ufq = UniformQuantizer::<f32>::new(2.0);
        let qfq = QuasiUniformQuantizer::<f32>::new(2.0, 10.0, 4.0);

        for &len in LENGTHS {
            let input: Vec<f32> = (0..len)
                .map(|i| special[(i * 7 + len) % special.len()])
                .collect();
            let mut ref_u8 = vec![0i8; len];
            let mut ref_u16 = vec![0i16; len];
            let mut ref_q8 = vec![0i8; len];
            let mut ref_q16 = vec![0i16; len];
            internals::scalar::uniform_quantize_i8(4.0, &input, &mut ref_u8);
            internals::scalar::uniform_quantize_i16(256.0, &input, &mut ref_u16);
            internals::scalar::quasi_quantize_i8(
                q8q.scale(),
                q8q.threshold(),
                q8q.growth(),
                &input,
                &mut ref_q8,
            );
            internals::scalar::quasi_quantize_i16(
                q16q.scale(),
                q16q.threshold(),
                q16q.growth(),
                &input,
                &mut ref_q16,
            );

            let mut out8 = vec![0i8; len];
            let mut out16 = vec![0i16; len];
            u8q.quantize_into(&input, &mut out8);
            assert_eq!(out8, ref_u8);
            u16q.quantize_into(&input, &mut out16);
            assert_eq!(out16, ref_u16);
            q8q.quantize_into(&input, &mut out8);
            assert_eq!(out8, ref_q8);
            q16q.quantize_into(&input, &mut out16);
            assert_eq!(out16, ref_q16);

            let mut outf = vec![0.0f32; len];
            ufq.quantize_into(&input, &mut outf);
            for (&x, &y) in input.iter().zip(&outf) {
                assert_eq!(y.to_bits(), ufq.quantize(x).to_bits());
            }
            qfq.quantize_into(&input, &mut outf);
            for (&x, &y) in input.iter().zip(&outf) {
                assert_eq!(y.to_bits(), qfq.quantize(x).to_bits());
            }

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut o8 = vec![0i8; len];
                let mut o16 = vec![0i16; len];
                if internals::x86_v1::uniform_quantize_i8(4.0, &input, &mut o8).is_some() {
                    assert_eq!(o8, ref_u8);
                }
                if internals::x86_v1::uniform_quantize_i16(256.0, &input, &mut o16).is_some() {
                    assert_eq!(o16, ref_u16);
                }
                if internals::x86_v1::quasi_quantize_i8(
                    q8q.scale(),
                    q8q.threshold(),
                    q8q.growth(),
                    &input,
                    &mut o8,
                )
                .is_some()
                {
                    assert_eq!(o8, ref_q8);
                }
                if internals::x86_v1::quasi_quantize_i16(
                    q16q.scale(),
                    q16q.threshold(),
                    q16q.growth(),
                    &input,
                    &mut o16,
                )
                .is_some()
                {
                    assert_eq!(o16, ref_q16);
                }

                if internals::x86_v2::uniform_quantize_i8(4.0, &input, &mut o8).is_some() {
                    assert_eq!(o8, ref_u8);
                }
                if internals::x86_v2::uniform_quantize_i16(256.0, &input, &mut o16).is_some() {
                    assert_eq!(o16, ref_u16);
                }
                if internals::x86_v2::quasi_quantize_i8(
                    q8q.scale(),
                    q8q.threshold(),
                    q8q.growth(),
                    &input,
                    &mut o8,
                )
                .is_some()
                {
                    assert_eq!(o8, ref_q8);
                }
                if internals::x86_v2::quasi_quantize_i16(
                    q16q.scale(),
                    q16q.threshold(),
                    q16q.growth(),
                    &input,
                    &mut o16,
                )
                .is_some()
                {
                    assert_eq!(o16, ref_q16);
                }

                if internals::x86_v3::uniform_quantize_i8(4.0, &input, &mut o8).is_some() {
                    assert_eq!(o8, ref_u8);
                }
                if internals::x86_v3::uniform_quantize_i16(256.0, &input, &mut o16).is_some() {
                    assert_eq!(o16, ref_u16);
                }
                if internals::x86_v3::quasi_quantize_i8(
                    q8q.scale(),
                    q8q.threshold(),
                    q8q.growth(),
                    &input,
                    &mut o8,
                )
                .is_some()
                {
                    assert_eq!(o8, ref_q8);
                }
                if internals::x86_v3::quasi_quantize_i16(
                    q16q.scale(),
                    q16q.threshold(),
                    q16q.growth(),
                    &input,
                    &mut o16,
                )
                .is_some()
                {
                    assert_eq!(o16, ref_q16);
                }

                #[cfg(feature = "simd512")]
                {
                    if internals::x86_v4::uniform_quantize_i8(4.0, &input, &mut o8).is_some() {
                        assert_eq!(o8, ref_u8);
                    }
                    if internals::x86_v4::uniform_quantize_i16(256.0, &input, &mut o16).is_some() {
                        assert_eq!(o16, ref_u16);
                    }
                    if internals::x86_v4::quasi_quantize_i8(
                        q8q.scale(),
                        q8q.threshold(),
                        q8q.growth(),
                        &input,
                        &mut o8,
                    )
                    .is_some()
                    {
                        assert_eq!(o8, ref_q8);
                    }
                    if internals::x86_v4::quasi_quantize_i16(
                        q16q.scale(),
                        q16q.threshold(),
                        q16q.growth(),
                        &input,
                        &mut o16,
                    )
                    .is_some()
                    {
                        assert_eq!(o16, ref_q16);
                    }
                }
            }
        }
    }

    #[test]
    fn spa_and_qary_tiers_match_scalar() {
        for &n in &[
            2usize, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 100,
        ] {
            let input: Vec<f64> = (0..n).map(|i| 0.05 + (i % 31) as f64 * 0.45).collect();
            let mut ref_spa = input.clone();
            internals::scalar::spa_fast_f64(&mut ref_spa);

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut v3 = input.clone();
                if internals::x86_v3::spa_fast_f64(&mut v3).is_some() {
                    for (i, (&a, &b)) in v3.iter().zip(&ref_spa).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "v3 spa_fast n={n} [{i}]: {a} != {b}"
                        );
                    }
                }
                #[cfg(feature = "simd512")]
                {
                    let mut v4 = input.clone();
                    if internals::x86_v4::spa_fast_f64(&mut v4).is_some() {
                        for (i, (&a, &b)) in v4.iter().zip(&ref_spa).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "v4 spa_fast n={n} [{i}]: {a} != {b}"
                            );
                        }
                    }
                }
            }
        }

        // Exercise stack scratch (<= 64), heap scratch (65..=100), and fallback (> 100).
        for &n in &[6usize, 24, 64, 65, 101] {
            let init: Vec<f32> = (0..n)
                .map(|i| {
                    let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                    s * (0.3 + (i % 13) as f32 * 0.5)
                })
                .collect();
            let mut via_stack = init.clone();
            ops::sum_product_extrinsic(&mut via_stack);
            let mut via_scratch = init.clone();
            let mut scratch = vec![0.0f64; n];
            ops::sum_product_extrinsic_with_scratch(&mut via_scratch, &mut scratch);
            assert_f32_bits_eq(&via_stack, &via_scratch, "spa stack vs scratch");
        }

        // Q-ary normalization, probabilities_to_log, and log_to_probabilities (incl. > 256).
        for &len in &LENGTHS[1..] {
            let log_table = [
                f32::NEG_INFINITY,
                -3.0e38,
                -150.0,
                -104.5,
                -104.0,
                -20.0,
                -1.5,
                -0.0,
                0.0,
                3.0,
                3.0e38,
            ];
            let logs: Vec<f32> = (0..len)
                .map(|i| log_table[(i * 5 + len) % log_table.len()])
                .collect();
            let max_log = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut ref_norm = vec![0.0f32; len];
            internals::scalar::normalize_log_into_f32(&logs, max_log, &mut ref_norm);
            let mut ref_norm_ip = logs.clone();
            internals::scalar::normalize_log_in_place_f32(&mut ref_norm_ip, max_log);
            assert_f32_bits_eq(&ref_norm, &ref_norm_ip, "scalar norm into vs ip");

            let prob_table = [
                0.0f32,
                f32::from_bits(1),
                f32::MIN_POSITIVE,
                1.0e-12,
                0.05,
                0.25,
                0.5,
                1.0,
            ];
            let probs: Vec<f32> = (0..len)
                .map(|i| prob_table[(i * 3 + len) % prob_table.len()])
                .collect();
            let max_p = probs.iter().copied().fold(0.0f32, f32::max).max(1.0e-30);
            let mut ref_p2l = vec![0.0f32; len];
            internals::scalar::probabilities_to_log_f32(&probs, max_p, &mut ref_p2l);

            let safe_logs: Vec<f32> = (0..len)
                .map(|i| {
                    if i == 0 {
                        0.0
                    } else if i % 7 == 0 {
                        f32::NEG_INFINITY
                    } else if i % 11 == 0 {
                        -120.0
                    } else {
                        -((i % 19) as f32) * 0.5
                    }
                })
                .collect();
            let mut ref_l2p = vec![0.0f32; len];
            internals::scalar::log_to_probabilities_f32(&safe_logs, 0.0, &mut ref_l2p);

            let mut disp_l2p = vec![0.0f32; len];
            ops::log_to_probabilities(&safe_logs, &mut disp_l2p).unwrap();
            assert_f32_bits_eq(&disp_l2p, &ref_l2p, "disp l2p");

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut dst = vec![0.0f32; len];
                if internals::x86_v3::normalize_log_into_f32(&logs, max_log, &mut dst).is_some() {
                    assert_f32_bits_eq(&dst, &ref_norm, "v3 norm into");
                }
                let mut ip = logs.clone();
                if internals::x86_v3::normalize_log_in_place_f32(&mut ip, max_log).is_some() {
                    assert_f32_bits_eq(&ip, &ref_norm, "v3 norm ip");
                }
                if internals::x86_v3::probabilities_to_log_f32(&probs, max_p, &mut dst).is_some() {
                    assert_f32_bits_eq(&dst, &ref_p2l, "v3 p2l");
                }
                if internals::x86_v3::log_to_probabilities_f32(&safe_logs, 0.0, &mut dst).is_some()
                {
                    assert_f32_bits_eq(&dst, &ref_l2p, "v3 l2p");
                }
                #[cfg(feature = "simd512")]
                {
                    if internals::x86_v4::normalize_log_into_f32(&logs, max_log, &mut dst).is_some()
                    {
                        assert_f32_bits_eq(&dst, &ref_norm, "v4 norm into");
                    }
                    let mut ip = logs.clone();
                    if internals::x86_v4::normalize_log_in_place_f32(&mut ip, max_log).is_some() {
                        assert_f32_bits_eq(&ip, &ref_norm, "v4 norm ip");
                    }
                    if internals::x86_v4::probabilities_to_log_f32(&probs, max_p, &mut dst)
                        .is_some()
                    {
                        assert_f32_bits_eq(&dst, &ref_p2l, "v4 p2l");
                    }
                    if internals::x86_v4::log_to_probabilities_f32(&safe_logs, 0.0, &mut dst)
                        .is_some()
                    {
                        assert_f32_bits_eq(&dst, &ref_l2p, "v4 l2p");
                    }
                }
            }
        }
    }

    #[test]
    fn striped_min_sum_tiers_match_scalar_and_single_check() {
        let degrees = [0usize, 1, 2, 3, 6, 7, 24, 64];
        let lanes_list = [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65];
        let modes = [(1.0f32, 0.0f32), (1.0, 1.0), (1.0, 100.0), (0.75, 0.5)];
        for &degree in &degrees {
            for &lanes in &lanes_list {
                let total = degree * lanes;
                let base8 = make_i8_vec(total, (degree * 13 + lanes) as u64);
                let base16 = make_i16_vec(total, (degree * 17 + lanes) as u64);
                let basef = make_f32_vec(total, (degree * 19 + lanes) as u64);
                for &(norm, off) in &modes {
                    let mut ref8 = base8.clone();
                    internals::scalar::min_sum_striped_i8(&mut ref8, degree, lanes, norm, off);
                    let mut ref16 = base16.clone();
                    internals::scalar::min_sum_striped_i16(&mut ref16, degree, lanes, norm, off);
                    let mut reff = basef.clone();
                    internals::scalar::min_sum_striped_f32(&mut reff, degree, lanes, norm, off);

                    // Verify scalar striped matches single-node min_sum_extrinsic column-by-column.
                    if degree > 0 && lanes > 0 {
                        let mut col8 = vec![0i8; degree];
                        let mut col16 = vec![0i16; degree];
                        let mut colf = vec![0.0f32; degree];
                        for c in 0..lanes {
                            for e in 0..degree {
                                col8[e] = base8[e * lanes + c];
                                col16[e] = base16[e * lanes + c];
                                colf[e] = basef[e * lanes + c];
                            }
                            internals::scalar::min_sum_i8(&mut col8, norm, off);
                            internals::scalar::min_sum_i16(&mut col16, norm, off);
                            internals::scalar::min_sum_f32(&mut colf, norm, off);
                            for e in 0..degree {
                                assert_eq!(ref8[e * lanes + c], col8[e]);
                                assert_eq!(ref16[e * lanes + c], col16[e]);
                                assert_eq!(reff[e * lanes + c].to_bits(), colf[e].to_bits());
                            }
                        }
                    }

                    let mut d8 = base8.clone();
                    ops::min_sum_extrinsic_striped(&mut d8, degree, lanes, norm, off);
                    assert_eq!(d8, ref8);
                    let mut d16 = base16.clone();
                    ops::min_sum_extrinsic_striped(&mut d16, degree, lanes, norm, off);
                    assert_eq!(d16, ref16);
                    let mut df = basef.clone();
                    ops::min_sum_extrinsic_striped(&mut df, degree, lanes, norm, off);
                    assert_f32_bits_eq(&df, &reff, "disp striped f32");

                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        let mut v = base8.clone();
                        if internals::x86_v1::min_sum_striped_i8(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref8);
                        }
                        let mut v = base16.clone();
                        if internals::x86_v1::min_sum_striped_i16(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref16);
                        }
                        let mut v = basef.clone();
                        if internals::x86_v1::min_sum_striped_f32(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_f32_bits_eq(&v, &reff, "v1 striped f32");
                        }

                        let mut v = base8.clone();
                        if internals::x86_v2::min_sum_striped_i8(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref8);
                        }
                        let mut v = base16.clone();
                        if internals::x86_v2::min_sum_striped_i16(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref16);
                        }

                        let mut v = base8.clone();
                        if internals::x86_v3::min_sum_striped_i8(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref8);
                        }
                        let mut v = base16.clone();
                        if internals::x86_v3::min_sum_striped_i16(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_eq!(v, ref16);
                        }
                        let mut v = basef.clone();
                        if internals::x86_v3::min_sum_striped_f32(&mut v, degree, lanes, norm, off)
                            .is_some()
                        {
                            assert_f32_bits_eq(&v, &reff, "v3 striped f32");
                        }

                        #[cfg(feature = "simd512")]
                        {
                            let mut v = base8.clone();
                            if internals::x86_v4::min_sum_striped_i8(
                                &mut v, degree, lanes, norm, off,
                            )
                            .is_some()
                            {
                                assert_eq!(v, ref8);
                            }
                            let mut v = base16.clone();
                            if internals::x86_v4::min_sum_striped_i16(
                                &mut v, degree, lanes, norm, off,
                            )
                            .is_some()
                            {
                                assert_eq!(v, ref16);
                            }
                            let mut v = basef.clone();
                            if internals::x86_v4::min_sum_striped_f32(
                                &mut v, degree, lanes, norm, off,
                            )
                            .is_some()
                            {
                                assert_f32_bits_eq(&v, &reff, "v4 striped f32");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hadamard_tiers_match_scalar_from_1_to_256() {
        for exp in 0..=8u32 {
            let n = 1usize << exp;
            let src: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            let mut ref_wht = src.clone();
            internals::scalar::hadamard_f32(&mut ref_wht);

            let mut disp = src.clone();
            ops::hadamard_in_place(&mut disp);
            for (&a, &b) in disp.iter().zip(&ref_wht) {
                assert!((a - b).abs() < 1.0e-5, "n={n}: {a} != {b}");
            }

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                let mut v1 = src.clone();
                if internals::x86_v1::hadamard_f32(&mut v1).is_some() {
                    assert_eq!(v1, ref_wht);
                }
                let mut v3 = src.clone();
                if internals::x86_v3::hadamard_f32(&mut v3).is_some() {
                    assert_eq!(v3, ref_wht);
                }
                let inv = 1.0f32 / (n as f32);
                let mut ref_iwht = ref_wht.clone();
                for s in &mut ref_iwht {
                    *s *= inv;
                }
                let mut disp_inv = src.clone();
                ops::inverse_hadamard_in_place(&mut disp_inv);
                assert_f32_bits_eq(&disp_inv, &ref_iwht, "disp inverse_hadamard");

                let mut v3_inv = src.clone();
                if internals::x86_v3::inverse_hadamard_f32(&mut v3_inv, inv).is_some() {
                    assert_f32_bits_eq(&v3_inv, &ref_iwht, "v3 inverse_hadamard");
                }
                #[cfg(feature = "simd512")]
                {
                    let mut v4 = src.clone();
                    if internals::x86_v4::hadamard_f32(&mut v4).is_some() {
                        assert_eq!(v4, ref_wht);
                    }
                    let mut v4_inv = src.clone();
                    if internals::x86_v4::inverse_hadamard_f32(&mut v4_inv, inv).is_some() {
                        assert_f32_bits_eq(&v4_inv, &ref_iwht, "v4 inverse_hadamard");
                    }
                }
            }
        }
    }

    #[test]
    fn find_first_zero_f32_tiers_match_scalar() {
        fn check_all_tiers(slice: &[f32], expected: Option<usize>) {
            assert_eq!(internals::scalar::find_first_zero_f32(slice), expected);
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                assert_eq!(
                    internals::x86_v1::find_first_zero_f32(slice),
                    Some(expected)
                );
                assert_eq!(
                    internals::x86_v3::find_first_zero_f32(slice),
                    Some(expected)
                );
                #[cfg(feature = "simd512")]
                if let Some(res) = internals::x86_v4::find_first_zero_f32(slice) {
                    assert_eq!(res, expected);
                }
            }
        }

        // Explicit signed-zero tie-breaking cases.
        check_all_tiers(&[-0.0, 0.0, -1.0], Some(0));
        check_all_tiers(&[-1.0, -0.0, 0.0], Some(1));
        check_all_tiers(&[-1.0, f32::NAN, -0.0, 0.0], Some(2));

        let non_zeros = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            f32::NAN,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            f32::INFINITY,
        ];
        for &len in LENGTHS {
            let mut base: Vec<f32> = (0..len)
                .map(|i| non_zeros[(i * 3 + len) % non_zeros.len()])
                .collect();
            // No mathematical zero anywhere -> must return None on all tiers.
            check_all_tiers(&base, None);

            if len == 0 {
                continue;
            }
            let positions: Vec<usize> = if len <= 35 {
                (0..len).collect()
            } else {
                vec![0, 1, 3, 4, 7, 8, 15, 16, len / 2, len - 1]
            };
            for &pos in &positions {
                for &z in &[0.0f32, -0.0f32] {
                    let saved = base[pos];
                    base[pos] = z;
                    check_all_tiers(&base, Some(pos));
                    if pos + 1 < len {
                        let saved_next = base[pos + 1];
                        base[pos + 1] = 0.0;
                        check_all_tiers(&base, Some(pos));
                        base[pos + 1] = saved_next;
                    }
                    base[pos] = saved;
                }
            }
        }
    }
}

#[test]
fn binary_sum_product_boxplus_and_combine_identities() {
    // Eliminates legacy 20.0 clipping artifact: [100.0, 2.0] -> [2.0, 100.0].
    let mut pair = [100.0f32, 2.0];
    ops::sum_product_extrinsic(&mut pair);
    assert_eq!(pair, [2.0, 100.0]);

    // Degree 0 and 1.
    let mut empty: [i8; 0] = [];
    ops::sum_product_extrinsic(&mut empty);
    let mut deg1 = [-12i8];
    ops::sum_product_extrinsic(&mut deg1);
    assert_eq!(deg1, [127]);

    // Scaled SPA preserves sentinels, clamps finite magnitudes to ±MAX, never ±INFINITY.
    let mut scaled = [60i8, 60, 60];
    ops::sum_product_extrinsic_scaled(&mut scaled, 0.01);
    assert_eq!(scaled, [60, 60, 60]);

    let mut scaled_pair = [63i8, 63];
    ops::sum_product_extrinsic_scaled(&mut scaled_pair, 4.0);
    assert_eq!(scaled_pair, [63, 63]);

    let mut sent_pair = [127i8, 60];
    ops::sum_product_extrinsic_scaled(&mut sent_pair, 4.0);
    assert_eq!(sent_pair, [60, 127]);

    let mut sent_neg = [-127i8, 127];
    ops::sum_product_extrinsic(&mut sent_neg);
    assert_eq!(sent_neg, [127, -127]);

    let mut both_inf = [f32::INFINITY, f32::INFINITY];
    ops::sum_product_extrinsic(&mut both_inf);
    assert_eq!(both_inf, [f32::INFINITY, f32::INFINITY]);

    let mut scaled_empty: [i8; 0] = [];
    ops::sum_product_extrinsic_scaled(&mut scaled_empty, 2.0);
    let mut scaled_deg1 = [5i8];
    ops::sum_product_extrinsic_scaled(&mut scaled_deg1, 2.0);
    assert_eq!(scaled_deg1, [127]);

    let mut scratch_zero: [f64; 0] = [];
    ops::sum_product_extrinsic_with_scratch(&mut scaled_deg1, &mut scratch_zero);
    assert_eq!(scaled_deg1, [127]);

    // Multi-edge SPA matches f64 oracle boxplus across remaining terms.
    let mut spa = [3.2f32, -1.7, 0.8, 100.0, -0.4];
    let orig = spa;
    let mut scratch = [0.0f64; 5];
    ops::sum_product_extrinsic_with_scratch(&mut spa, &mut scratch);
    for (i, &actual) in spa.iter().enumerate() {
        let oracle = orig
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &v)| f64::from(v))
            .reduce(|x, y| {
                let xa = x.abs();
                let yb = y.abs();
                let s = if (x < 0.0) ^ (y < 0.0) { -1.0 } else { 1.0 };
                let mag =
                    xa.min(yb) + (-(xa + yb)).exp().ln_1p() - (-(xa - yb).abs()).exp().ln_1p();
                s * mag
            })
            .unwrap();
        assert!(
            (f64::from(actual) - oracle).abs() < 1.0e-5,
            "edge {i}: actual={actual} oracle={oracle}"
        );
    }

    // boxplus_exact & boxplus_min_sum & combine
    assert_eq!(ops::boxplus_exact(100.0, 2.0), 2.0);
    assert_eq!(ops::boxplus_exact(0.0, f32::INFINITY), 0.0);
    assert_eq!(ops::boxplus_exact(f32::INFINITY, -3.5), -3.5);
    assert_eq!(
        ops::boxplus_exact(f32::INFINITY, f32::NEG_INFINITY),
        f32::NEG_INFINITY
    );
    assert_eq!(ops::boxplus_exact(2.0, f32::INFINITY), 2.0);
    assert_eq!(ops::boxplus_exact(-2.0, f32::NEG_INFINITY), 2.0);
    assert_eq!(ops::boxplus_exact(-100.0, 2.0), -2.0);
    assert_eq!(ops::boxplus_min_sum(-4.0, 2.5), -2.5);
    assert_eq!(ops::boxplus_min_sum(0.0, -5.0), 0.0);
    assert_eq!(ops::boxplus_min_sum(3.0, f32::INFINITY), 3.0);
    assert_eq!(ops::combine(3.0, 10.0, 0), 13.0);
    assert_eq!(ops::combine(3.0, 10.0, 1), 7.0);
    assert_eq!(ops::combine(f32::INFINITY, f32::INFINITY, 1), 0.0);

    // variable_extrinsic_into uses widened Evidence.
    let mut var_out = [0i8; 2];
    ops::variable_extrinsic_into(60, &[10, 5], &mut var_out);
    assert_eq!(var_out, [63, 63]);
    let mut var_out2 = [0i8; 1];
    ops::variable_extrinsic_into(60, &[10], &mut var_out2);
    assert_eq!(var_out2, [60]);
}

#[test]
fn bulk_ops_f32_i16_and_qary_helpers() {
    // Public ops across f32 & i16 (canonicalize, add/sub, hard, magnitudes, min_sum).
    let mut fvals = [f32::NAN, -0.0, 1.5e6, -1.5e6, f32::INFINITY];
    ops::canonicalize_in_place(&mut fvals);
    assert_eq!(fvals[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(fvals[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(fvals[2], 1.0e6);
    assert_eq!(fvals[3], -1.0e6);
    assert_eq!(fvals[4], f32::INFINITY);

    ops::add_assign(&mut fvals, &[1.0, -2.0, 10.0, -10.0, f32::NEG_INFINITY]);
    assert_eq!(fvals, [1.0, -2.0, 1.0e6, -1.0e6, 0.0]);
    ops::sub_assign(&mut fvals, &[2.0, -2.0, 0.0, 0.0, 5.0]);
    assert_eq!(fvals, [-1.0, 0.0, 1.0e6, -1.0e6, -5.0]);

    let mut bits = [0u8; 5];
    ops::hard_into(&fvals, &mut bits);
    assert_eq!(bits, [1, 0, 0, 1, 1]);

    let mut mags = [0.0f32; 5];
    ops::magnitudes_into(&fvals, &mut mags);
    assert_eq!(mags, [1.0, 0.0, 1.0e6, 1.0e6, 5.0]);

    let mut ms_f32_empty: [f32; 0] = [];
    ops::min_sum_extrinsic(&mut ms_f32_empty, 1.0, 0.0);
    let mut ms_f32_deg1 = [-2.0f32];
    ops::min_sum_extrinsic(&mut ms_f32_deg1, 1.0, 0.0);
    assert_eq!(ms_f32_deg1, [f32::INFINITY]);

    let mut ms_f32_inf = [f32::INFINITY, -f32::INFINITY, 2.0];
    ops::min_sum_extrinsic(&mut ms_f32_inf, 1.0, 0.0);
    assert_eq!(ms_f32_inf, [-2.0, 2.0, f32::NEG_INFINITY]);

    let mut ms_f32 = [1.0f32, -3.0, 5.0, f32::NEG_INFINITY];
    ops::min_sum_extrinsic(&mut ms_f32, 0.5, 0.5);
    // Wait: index 0 has min1 = 1.0 -> gets min2 = 3.0 -> (3 - 0.5)*0.5 = 1.25. Negative parity = 2 negs -> even.
    // Sign of idx 0 = +, so +1.25; idx 1 neg -> -0.25; idx 2 + -> +0.25; idx 3 neg -> -0.25.
    assert_eq!(ms_f32, [1.25, -0.25, 0.25, -0.25]);

    // normalize_log failure leaves buffer untouched.
    let mut bad_log = [-1.0f32, f32::INFINITY, -2.0];
    assert!(ops::normalize_log(&mut bad_log).is_err());
    assert_eq!(bad_log[0], -1.0);
    assert!(bad_log[1].is_infinite());

    let mut good_log = [5.0f32, 3.0, f32::NEG_INFINITY];
    ops::normalize_log(&mut good_log).unwrap();
    assert_eq!(good_log, [0.0, -2.0, f32::NEG_INFINITY]);

    // Arbitrary finite-max log_to_probabilities and probabilities_to_log roundtrip.
    let mut probs = [0.0f32; 3];
    ops::log_to_probabilities(&[10.0, 8.0, f32::NEG_INFINITY], &mut probs).unwrap();
    assert_eq!(probs[2], 0.0);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);

    let mut log_rt = [0.0f32; 3];
    ops::probabilities_to_log(&probs, &mut log_rt).unwrap();
    assert!((log_rt[0] - 0.0).abs() < 1.0e-6);
    assert!((log_rt[1] + 2.0).abs() < 1.0e-5);
    assert_eq!(log_rt[2], f32::NEG_INFINITY);

    // WHT roundtrip
    let orig = [1.0f32, -2.0, 3.5, 0.25, 4.0, -1.5, 0.0, 2.0];
    let mut buf = orig;
    ops::hadamard_in_place(&mut buf);
    ops::inverse_hadamard_in_place(&mut buf);
    for (&a, &b) in buf.iter().zip(&orig) {
        assert!((a - b).abs() < 1.0e-6);
    }

    // select_top_indices canonicalizes -0.0 and excludes -INFINITY.
    let scores = [-0.0f32, f32::NEG_INFINITY, 0.0, -1.5, 2.0, -0.5];
    let mut out = [0usize; 6];
    let mut sc = [0usize; 6];
    let n = ops::select_top_indices(&scores, 4, &mut out, &mut sc);
    assert_eq!(n, 4);
    assert_eq!(&out[..n], &[4, 0, 2, 5]);
    assert_eq!(ops::select_top_indices(&scores, 0, &mut out, &mut sc), 0);
    assert_eq!(
        ops::select_top_indices(&[f32::NEG_INFINITY; 3], 2, &mut out, &mut sc),
        0
    );
}

#[test]
#[should_panic]
fn min_sum_striped_rejects_length_mismatch() {
    let mut buf = [0i8; 5];
    ops::min_sum_extrinsic_striped(&mut buf, 2, 3, 1.0, 0.0);
}

#[test]
#[should_panic]
fn min_sum_striped_rejects_overflow() {
    let mut buf = [0i8; 0];
    ops::min_sum_extrinsic_striped(&mut buf, usize::MAX, 2, 1.0, 0.0);
}

#[test]
#[should_panic]
fn min_sum_striped_rejects_bad_normalization() {
    let mut buf = [0i8; 4];
    ops::min_sum_extrinsic_striped(&mut buf, 2, 2, 0.0, 0.0);
}

#[test]
#[should_panic]
fn min_sum_striped_rejects_negative_offset() {
    let mut buf = [0i8; 4];
    ops::min_sum_extrinsic_striped(&mut buf, 2, 2, 1.0, -0.5);
}
