use fairway::{algo, dot, float_distribution};

#[test]
fn portable_dispatch_does_not_emulate_vector_kernels_on_scalar_targets() {
    use fairytile::dispatch::Tier;
    use fearless_simd::Simd;

    let selected = fairytile::select_simd!(
        s,
        simd => Some(s.level().is_fallback()),
        scalar => None,
    );
    if matches!(Tier::best(), Tier::Scalar) {
        assert_eq!(selected, None);
    } else {
        assert_eq!(selected, Some(false));
    }
}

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
    // Exercise every output length in a 16-byte packet, including overlaps
    // with the next packet and an exact-sized destination.
    for live in 0..=16 {
        let input: [f32; 48] = core::array::from_fn(|i| {
            if (i * 7) % 16 < live {
                (i + 2) as f32
            } else {
                0.0
            }
        });
        let mut actual: [u8; 48] = core::array::from_fn(|i| i as u8);
        let mut expected = actual;
        let n = float_distribution::filter_scalar(&input, 1.0, &mut expected);
        assert_eq!(float_distribution::filter(&input, 1.0, &mut actual), n);
        assert_eq!(actual, expected);
    }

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
        let mut biased = [0.0; 3];
        let bias = [0.25, -1.0, 0.5];
        matvec::f32(
            &data[..3 * cols],
            &v[..cols],
            Some(&bias),
            &mut biased,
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
            assert_eq!(biased[row], expected + bias[row]);
            assert_eq!(dot::f32(&data[start..], &v[..cols]), expected);
            assert_eq!(actual64[row], f64::from(expected));
            assert_eq!(
                dot::f64(&v64[..cols], &doubles[start..]),
                f64::from(expected)
            );
        }
    }
}

#[cfg(feature = "half")]
#[test]
fn packed_loads_zero_tails_and_widen_binary16() {
    use dot::F16;
    use fearless_simd::prelude::*;

    fn check<S: fairway_simd::Native>(s: S) {
        let words = S::u16s::LEN;
        let values = core::array::from_fn::<_, 35, _>(|i| i as u16 + 1);
        let ints = values.map(i32::from);
        for n in 0..=words + 1 {
            let src = &values[1..1 + n];
            let bits = s.load_u16_prefix(src);
            let wide = s.load_f16_pair(src);
            let single = s.load_i32_prefix(&ints[1..1 + n]);
            for (i, &f) in wide
                .0
                .as_slice()
                .iter()
                .chain(wide.1.as_slice())
                .enumerate()
            {
                let word = src.get(i).copied().unwrap_or_default();
                assert_eq!(bits[i], word);
                assert_eq!(f, F16::from_bits(word).to_f32());
            }
            for (i, &f) in single.as_slice().iter().enumerate() {
                assert_eq!(f, i32::from(src.get(i).copied().unwrap_or_default()));
            }
        }
        let all: Vec<_> = (0..=u16::MAX).collect();
        for packet in all.chunks(words) {
            let (lo, hi) = s.load_f16_pair(packet);
            for (&bits, &actual) in packet.iter().zip(lo.as_slice().iter().chain(hi.as_slice())) {
                let expected = F16::from_bits(bits).to_f32();
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "bits={bits:#06x}");
                    assert_eq!(s.demote_f16(actual), bits);
                    if expected.is_finite() {
                        // Include tie cases in both signs and at overflow.
                        let next = if bits & 0x7fff == 0x7bff {
                            65536.0f32.copysign(expected)
                        } else {
                            F16::from_bits(bits + 1).to_f32()
                        };
                        let mid = (expected + next) * 0.5;
                        assert_eq!(s.demote_f16(mid), F16::from_f32_const(mid).to_bits());
                    }
                }
            }
        }
    }
    fairytile::select_simd!(s, simd => check(s), scalar => ());
}

#[cfg(feature = "half")]
#[test]
fn half_dots_and_rows_use_the_common_prefix_in_single_precision() {
    use dot::{Bf16, F16};
    use fairway::matvec;

    let x = core::array::from_fn::<_, 390, _>(|i| (i % 21) as f32 * 0.125 - 1.0);
    let y = core::array::from_fn::<_, 132, _>(|i| (i % 13) as f32 * 0.125 - 0.5);
    let hx = x.map(F16::from_f32);
    let hy = y.map(F16::from_f32);
    let bx = x.map(Bf16::from_f32);
    let by = y.map(Bf16::from_f32);
    let bias = [0.25, -1.0, 0.5].map(F16::from_f32);
    for n in 0..=129 {
        let expected = |r: usize| {
            x[1 + r * n..][..n]
                .iter()
                .zip(&y[3..])
                .map(|(a, b)| a * b)
                .sum::<f32>()
        };
        let v = &hy[3..3 + n];
        assert_eq!(dot::f16(&hx[1..], v), F16::from_f32(expected(0)));
        assert_eq!(dot::f16(v, &hx[1..]), F16::from_f32(expected(0)));
        assert_eq!(dot::bf16(&bx[1..], &by[3..3 + n]), expected(0));
        assert_eq!(dot::f32_bf16(&x[1..1 + n], &by[3..]), expected(0));
        let mut rows = [F16::NAN; 3];
        matvec::f16(&hx[1..1 + 3 * n], v, Some(&bias), &mut rows, None).unwrap();
        let mut mixed = [f32::NAN; 3];
        let mut packed = [f32::NAN; 3];
        let matrix = &bx[1..1 + 3 * n];
        matvec::bf16_f32(matrix, &y[3..3 + n], None, &mut mixed, None).unwrap();
        matvec::bf16(matrix, &by[3..3 + n], None, &mut packed, None).unwrap();
        for r in 0..3 {
            assert_eq!(mixed[r], expected(r));
            assert_eq!(packed[r], expected(r));
            let sum = F16::from_f32(expected(r));
            assert_eq!(rows[r], F16::from_f32(sum.to_f32() + bias[r].to_f32()));
        }
    }
    // Each product would overflow if multiplied in binary16.
    let a = [F16::MAX, -F16::MAX, F16::ONE];
    let mut b = [F16::from_f32(2.0); 3];
    assert_eq!(dot::f16(&a, &b), b[0]);
    b[2] = F16::INFINITY;
    assert_eq!(dot::f16(&a, &b), F16::INFINITY);
    b[2] = F16::NAN;
    assert!(dot::f16(&a, &b).is_nan());
}

#[cfg(feature = "half")]
#[test]
fn bf16_tail_keeps_lane_order_and_excludes_neighbors() {
    use dot::Bf16;

    for n in [3, 6, 7, 11, 14, 15].into_iter().chain(65..=80) {
        let mut x = [Bf16::NAN; 82];
        let row = &mut x[1..=n];
        for (i, v) in row.iter_mut().enumerate() {
            *v = Bf16::from_f32((i + 1) as f32);
        }
        let ones = [Bf16::ONE; 80];
        let sum = (n * (n + 1) / 2) as f32;
        assert_eq!(dot::bf16(row, &ones[..n]), sum);
        let mut out = [f32::NAN];
        fairway::matvec::bf16(row, &ones[..n], None, &mut out, None).unwrap();
        assert_eq!(out, [sum]);
        let mut basis = [0.0; 80];
        for i in 0..n {
            basis[i] = 1.0;
            assert_eq!(dot::f32_bf16(&basis[..n], row), (i + 1) as f32);
            basis[i] = 0.0;
        }
    }
}
