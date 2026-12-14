use softmetric::llr::Llr;
use softmetric::ops;

fn expected_canon_i8(v: i8) -> i8 {
    if v == 127 || v == -127 {
        v
    } else {
        v.clamp(-63, 63)
    }
}

fn expected_add_i8(a: i8, b: i8) -> i8 {
    match (a, b) {
        (127, -127) | (-127, 127) => 0,
        (127, _) | (_, 127) => 127,
        (-127, _) | (_, -127) => -127,
        _ => {
            (i16::from(expected_canon_i8(a)) + i16::from(expected_canon_i8(b))).clamp(-63, 63) as i8
        }
    }
}

#[test]
fn exhaustive_all_256_i8_encodings() {
    for raw in i8::MIN..=i8::MAX {
        let canon = raw.canonicalize();
        assert_eq!(canon, expected_canon_i8(raw), "canonicalize({raw})");
        assert_eq!(canon.canonicalize(), canon, "idempotent({raw})");
        assert_eq!(raw.is_negative(), raw < 0);
        assert_eq!(raw.is_infinite(), raw == 127 || raw == -127);
        assert_eq!(raw.neg_sat(), -canon);

        let expected_mag = if raw.is_infinite() { 127 } else { canon.abs() };
        assert_eq!(raw.magnitude(), expected_mag);

        let as_f32 = raw.to_f32();
        assert_eq!(i8::from_f32(as_f32), canon);
    }

    // Check explicit gap codes.
    assert_eq!((-128i8).canonicalize(), -63);
    assert_eq!((-126i8).canonicalize(), -63);
    assert_eq!((-64i8).canonicalize(), -63);
    assert_eq!(64i8.canonicalize(), 63);
    assert_eq!(126i8.canonicalize(), 63);
    assert_eq!(i8::from_f32(f32::NAN), 0);
    assert_eq!(i8::from_f32(f32::INFINITY), 127);
    assert_eq!(i8::from_f32(f32::NEG_INFINITY), -127);
}

#[test]
fn exhaustive_all_65536_i8_pairs() {
    for a in i8::MIN..=i8::MAX {
        for b in i8::MIN..=i8::MAX {
            assert_eq!(a.add_sat(b), expected_add_i8(a, b), "{a}.add_sat({b})");
            assert_eq!(
                a.sub_sat(b),
                expected_add_i8(a, b.neg_sat()),
                "{a}.sub_sat({b})"
            );
        }
    }
}

#[test]
fn stratified_i16_canonicalization_and_arithmetic() {
    let special = [
        i16::MIN,
        -32_767,
        -32_766,
        -16_384,
        -16_383,
        -1,
        0,
        1,
        16_383,
        16_384,
        32_766,
        32_767,
    ];
    for &a in &special {
        let ca = a.canonicalize();
        assert_eq!(ca.canonicalize(), ca);
        assert_eq!(i16::from_f32(a.to_f32()), ca);
        assert_eq!(a.neg_sat(), -ca);
        for &b in &special {
            let expected = match (a, b) {
                (32_767, -32_767) | (-32_767, 32_767) => 0,
                (32_767, _) | (_, 32_767) => 32_767,
                (-32_767, _) | (_, -32_767) => -32_767,
                _ => (i32::from(ca) + i32::from(b.canonicalize())).clamp(-16_383, 16_383) as i16,
            };
            assert_eq!(a.add_sat(b), expected);
            assert_eq!(a.sub_sat(b), a.add_sat(b.neg_sat()));
        }
    }
    assert_eq!(i16::from_f32(f32::NAN), 0);
    assert_eq!(i16::from_f32(f32::INFINITY), 32_767);
    assert_eq!(i16::from_f32(f32::NEG_INFINITY), -32_767);
    assert_eq!(32_767i16.magnitude(), 32_767);
    assert_eq!((-32_767i16).magnitude(), 32_767);
    assert_eq!((-32_768i16).magnitude(), 16_383);
}

#[test]
fn f32_canonicalization_sentinels_and_all_finite() {
    assert_eq!((-0.0f32).canonicalize().to_bits(), 0.0f32.to_bits());
    assert_eq!(f32::NAN.canonicalize(), 0.0);
    assert_eq!(1.5e6f32.canonicalize(), 1.0e6);
    assert_eq!((-1.5e6f32).canonicalize(), -1.0e6);
    assert_eq!(f32::INFINITY.canonicalize(), f32::INFINITY);
    assert_eq!(f32::NEG_INFINITY.canonicalize(), f32::NEG_INFINITY);
    assert_eq!(f32::INFINITY.add_sat(f32::NEG_INFINITY), 0.0);
    assert_eq!(f32::NEG_INFINITY.add_sat(1.0), f32::NEG_INFINITY);
    assert_eq!(f32::INFINITY.sub_sat(f32::INFINITY), 0.0);
    assert_eq!((-0.0f32).neg_sat().to_bits(), 0.0f32.to_bits());
    assert_eq!(f32::NEG_INFINITY.magnitude(), f32::INFINITY);
    assert_eq!((-1.0e6f32).sub_sat(1.0e6), -1.0e6);
    assert!(!(-0.0f32).is_negative());
    assert!(f32::INFINITY.is_infinite());

    assert!(ops::all_finite(&[-0.0f32, 1.0e6, -1.0e6]));
    assert!(!ops::all_finite(&[0.0f32, f32::NAN]));
    assert!(!ops::all_finite(&[0.0f32, f32::INFINITY]));
    assert!(!ops::all_finite(&[0.0f32, f32::NEG_INFINITY]));

    assert!(ops::all_finite(&[-63i8, -128, 63, 126]));
    assert!(!ops::all_finite(&[0i8, 127]));
    assert!(!ops::all_finite(&[0i8, -127]));

    assert!(ops::all_finite(&[-16_383i16, i16::MIN, 16_383, 32_766]));
    assert!(!ops::all_finite(&[0i16, 32_767]));
    assert!(!ops::all_finite(&[0i16, -32_767]));

    assert_eq!(<f32 as Llr>::from_f32(f32::NAN), 0.0);
    assert_eq!(f32::INFINITY.neg_sat(), f32::NEG_INFINITY);
    assert_eq!(f32::INFINITY.magnitude(), f32::INFINITY);
    assert_eq!(f32::NEG_INFINITY.add_sat(f32::INFINITY), 0.0);
    assert_eq!(5.0f32.add_sat(f32::INFINITY), f32::INFINITY);
}
