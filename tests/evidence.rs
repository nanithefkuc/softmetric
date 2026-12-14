use softmetric::llr::{Evidence, Llr};

fn oracle_exclude<L: Llr>(channel: L, msgs: &[L], skip: Option<usize>) -> L {
    let ch_f = channel.canonicalize().to_f32();
    let mut sum_f64 = if ch_f.is_infinite() {
        0.0
    } else {
        f64::from(ch_f)
    };
    let mut pos = u64::from(ch_f == f32::INFINITY);
    let mut neg = u64::from(ch_f == f32::NEG_INFINITY);

    for (idx, &m) in msgs.iter().enumerate() {
        if skip == Some(idx) {
            continue;
        }
        let f = m.canonicalize().to_f32();
        if f == f32::INFINITY {
            pos += 1;
        } else if f == f32::NEG_INFINITY {
            neg += 1;
        } else {
            sum_f64 += f64::from(f);
        }
    }
    match (pos > 0, neg > 0) {
        (true, false) => L::INFINITY,
        (false, true) => L::INFINITY.neg_sat(),
        (true, true) => L::default(),
        (false, false) => {
            let bound = f64::from(L::MAX.to_f32());
            L::from_f32(sum_f64.clamp(-bound, bound) as f32)
        }
    }
}

#[test]
fn saturation_does_not_corrupt_extrinsic_exclusion() {
    let mut ev = Evidence::new(60i8);
    ev.add(10);
    assert_eq!(ev.posterior(), 63);
    assert_eq!(ev.excluding(10), 60);
    assert_eq!(ev.excluding(60), 10);

    // Noncanonical input gap code (-128 -> -63) is canonicalized inside Evidence.
    let mut ev_gap = Evidence::new(-128i8);
    ev_gap.add(10);
    assert_eq!(ev_gap.posterior(), -53);
    assert_eq!(ev_gap.excluding(-128), 10);

    // Exercise Default, Debug, PartialEq, and FloatAcc sentinel/clamp paths.
    let mut def8 = Evidence::<i8>::default();
    assert_eq!(def8, Evidence::new(0));
    def8.add(10);
    assert_ne!(def8, Evidence::default());
    assert!(!format!("{def8:?}").is_empty());

    let mut evf = Evidence::<f32>::default();
    assert_eq!(evf.posterior(), 0.0);
    evf.add(-0.0);
    assert_eq!(evf.posterior().to_bits(), 0.0f32.to_bits());
    evf.add(6.0e5);
    evf.add(6.0e5);
    assert_eq!(evf.posterior(), 1.0e6);
    evf.replace(6.0e5, f32::INFINITY);
    assert_eq!(evf.posterior(), f32::INFINITY);
    evf.add(f32::NEG_INFINITY);
    assert_eq!(evf.posterior(), 0.0);
    assert_eq!(evf.excluding(f32::INFINITY), f32::NEG_INFINITY);
    evf.replace(f32::INFINITY, -2.0e6);
    assert_eq!(evf.posterior(), f32::NEG_INFINITY);
    evf.replace(f32::NEG_INFINITY, -1.0);
    assert_eq!(evf.posterior(), -400_001.0);
    assert!(!format!("{evf:?}").is_empty());
}

#[test]
fn sentinel_multiplicity_cancellation_and_replace() {
    let mut ev = Evidence::new(0i8);
    ev.add(127);
    ev.add(127);
    ev.add(-127);
    ev.add(12);
    assert_eq!(ev.posterior(), 0);
    // Excluding one +INFINITY still leaves (+1, -1) -> cancels to 0.
    assert_eq!(ev.excluding(127), 0);
    // Excluding the lone -INFINITY leaves (+2, 0) -> +INFINITY.
    assert_eq!(ev.excluding(-127), 127);

    // Replace +127 with -127 -> (+1, -2) -> still cancels to 0.
    ev.replace(127, -127);
    assert_eq!(ev.posterior(), 0);
    // Replace remaining +127 with 5 -> (0, -2) -> -INFINITY.
    ev.replace(127, 5);
    assert_eq!(ev.posterior(), -127);
    // Remove both -INFINITY and verify widened finite evidence remains intact.
    ev.replace(-127, 0);
    assert_eq!(ev.excluding(-127), 17);
}

#[test]
fn high_degree_i16_never_overflows_widened_accumulator() {
    // 1000 edges at +16383 (= 16,383,000, exceeds i16::MAX) plus opposite
    // 999 edges at -16383 leaving net finite +16383 + channel 5 = 21383 -> 16383,
    // excluding +16383 leaves +5!
    let max16 = <i16 as Llr>::MAX;
    let mut ev = Evidence::new(5i16);
    for _ in 0..1000 {
        ev.add(max16);
    }
    for _ in 0..999 {
        ev.add(-max16);
    }
    assert_eq!(ev.posterior(), max16);
    assert_eq!(ev.excluding(max16), 5);
}

#[test]
fn randomized_evidence_matches_omitted_edge_oracle() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for _ in 0..50 {
        let msgs_i8: Vec<i8> = (0..17).map(|_| next_u64() as i8).collect();
        let ch_i8 = next_u64() as i8;
        let mut ev8 = Evidence::new(ch_i8);
        for &m in &msgs_i8 {
            ev8.add(m);
        }
        assert_eq!(ev8.posterior(), oracle_exclude(ch_i8, &msgs_i8, None));
        for (i, &m) in msgs_i8.iter().enumerate() {
            assert_eq!(ev8.excluding(m), oracle_exclude(ch_i8, &msgs_i8, Some(i)));
        }

        let msgs_i16: Vec<i16> = (0..17).map(|_| next_u64() as i16).collect();
        let ch_i16 = next_u64() as i16;
        let mut ev16 = Evidence::new(ch_i16);
        for &m in &msgs_i16 {
            ev16.add(m);
        }
        assert_eq!(ev16.posterior(), oracle_exclude(ch_i16, &msgs_i16, None));
        for (i, &m) in msgs_i16.iter().enumerate() {
            assert_eq!(
                ev16.excluding(m),
                oracle_exclude(ch_i16, &msgs_i16, Some(i))
            );
        }

        let msgs_f32: Vec<f32> = (0..11)
            .map(|k| match k % 5 {
                0 => f32::INFINITY,
                1 => f32::NEG_INFINITY,
                2 => -0.0,
                _ => ((next_u64() % 2001) as f32 - 1000.0) * 1.25,
            })
            .collect();
        let ch_f32 = 250.0f32;
        let mut evf = Evidence::new(ch_f32);
        for &m in &msgs_f32 {
            evf.add(m);
        }
        assert_eq!(evf.posterior(), oracle_exclude(ch_f32, &msgs_f32, None));
        for (i, &m) in msgs_f32.iter().enumerate() {
            assert_eq!(evf.excluding(m), oracle_exclude(ch_f32, &msgs_f32, Some(i)));
        }
    }
}
