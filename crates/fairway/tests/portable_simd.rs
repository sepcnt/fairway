use fairway::{algo, dot, float_distribution};

#[test]
fn two_key_runs_can_end_inside_any_packet() {
    fn check<T: algo::UniqueElement + From<u8> + std::fmt::Debug>() {
        for len in [0, 1, 7, 16, 31, 32, 33, 63, 64, 65, 127, 193] {
            for split in 0..=len {
                let mut input: Vec<T> = (0..len)
                    .map(|i| {
                        let key = if i >= split {
                            2 + (i / 3) % 5
                        } else if i < 35 {
                            0
                        } else {
                            (i / 5) % 2
                        };
                        T::from(key as u8)
                    })
                    .collect();
                let mut expected = input.clone();
                expected.dedup();
                let written = algo::unique(&mut input);
                assert_eq!(&input[..written], expected, "len={len}, split={split}");
            }
        }
    }
    check::<u8>();
    check::<u16>();
    check::<u32>();
    check::<u64>();
}

#[test]
fn filter_preserves_byte_order_and_the_unused_suffix() {
    let input: Vec<_> = (0..513u32)
        .map(|i| f32::from_bits((i * 197) << 23))
        .collect();
    for threshold in [0.0, 1.0, f32::MAX, f32::INFINITY] {
        let mut actual = [0xa5; 520];
        let mut expected = actual;
        let written = float_distribution::filter(&input, threshold, &mut actual);
        assert_eq!(
            written,
            float_distribution::filter_scalar(&input, threshold, &mut expected)
        );
        assert_eq!(actual, expected);
    }
}

#[test]
fn byte_dot_widens_before_adding_and_wraps_the_total() {
    let a = vec![255; 70013];
    let mut b = vec![255; 70011];
    b[16..21].fill(3);
    assert_eq!(dot::u8(&a, &b), dot::u8_scalar(&a, &b));
}

#[test]
fn fast_log_normal_and_mixed_packets_agree() {
    use fairway::math::log::{double, single};
    use fearless_simd::{f32x4, f64x2, prelude::*};

    fn check<S: Simd>(s: S) {
        let regular = f32x4::from_slice(s, &[0.25, 0.75, 2.0, 16.0]);
        let result = single::vector_log::<S, _, true, 0, true>(regular);
        let mut mixed = regular;
        mixed[1] = f32::from_bits(1);
        mixed[2] = -1.0;
        mixed[3] = 0.0;
        let other = single::vector_log::<S, _, true, 0, true>(mixed);
        assert_eq!(result[0], other[0]);
        assert!(other[1].is_finite() && other[1] < -100.0);
        assert!(other[2].is_nan());
        assert_eq!(other[3], f32::NEG_INFINITY);

        let x = f64x2::from_slice(s, &[0.125, 0.5]);
        let normal = double::vector_log1p::<S, _, true, true>(x);
        let y = f64x2::from_slice(s, &[0.125, -0.0]);
        let mixed = double::vector_log1p::<S, _, true, true>(y);
        assert_eq!(normal[0], mixed[0]);
        assert_eq!(mixed[1].to_bits(), (-0.0f64).to_bits());
    }

    fairytile::select_simd!(s, simd => check(s), scalar => ());
}
