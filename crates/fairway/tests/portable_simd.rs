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

#[test]
fn inner_products_use_the_common_prefix_and_wrap_integers() {
    let a =
        core::array::from_fn::<_, 261, _>(|i| if i < 3 { i16::MIN } else { (i * 17407) as i16 });
    let b = a.map(|x| {
        if x == i16::MIN {
            x
        } else {
            x.wrapping_add(277)
        }
    });
    let wide = a.map(|x| i32::from(x) << 9);
    let other = b.map(i32::from);
    for n in 0..=259 {
        let expected = a.iter().zip(&b[..n]).fold(0i32, |sum, (&x, &y)| {
            sum.wrapping_add(i32::from(x) * i32::from(y))
        });
        assert_eq!(dot::i16(&a, &b[..n]), expected);
        assert_eq!(dot::i16(&a[..n], &b), expected);
        assert_eq!(
            dot::i32(&wide, &other[..n]),
            dot::i32_scalar(&wide, &other[..n])
        );
    }
}

#[test]
fn overlapping_dot_tails_do_not_multiply_infinity_by_zero() {
    for i in 1..16 {
        let mut a = [1.0f32; 17];
        a[i] = f32::INFINITY;
        let b = [1.0; 17];
        assert_eq!(dot::f32(&a, &b), f32::INFINITY);
        assert_eq!(dot::f32(&b, &a), f32::INFINITY);

        let a = a.map(f64::from);
        let b = b.map(f64::from);
        assert_eq!(dot::f64(&a, &b), f64::INFINITY);
        assert_eq!(dot::f64(&b, &a), f64::INFINITY);
    }
}

#[test]
fn dot_and_matvec_cover_partial_and_empty_rows() {
    use fairway::matvec;
    let data = core::array::from_fn::<_, { 3 * 129 }, _>(|i| (i % 37) as f32 - 11.0);
    let v = core::array::from_fn::<_, 129, _>(|i| (i % 17) as f32 - 8.0);
    let doubles = data.map(f64::from);
    let v64 = v.map(f64::from);
    for cols in 0..=129 {
        let mut actual = [0.0; 3];
        let mut actual64 = [0.0; 3];
        matvec::f32(&data[..3 * cols], &v[..cols], None, &mut actual, None).unwrap();
        matvec::f64(
            &doubles[..3 * cols],
            &v64[..cols],
            None,
            &mut actual64,
            None,
        )
        .unwrap();
        for row in 0..3 {
            let start = row * cols;
            let expected: f32 = data[start..]
                .iter()
                .zip(&v[..cols])
                .map(|(x, y)| x * y)
                .sum();
            assert_eq!(actual[row], expected);
            assert_eq!(dot::f32(&data[start..], &v[..cols]), expected);
            assert_eq!(actual64[row], f64::from(expected));
            assert_eq!(
                dot::f64(&v64[..cols], &doubles[start..]),
                f64::from(expected)
            );
        }
    }
}
