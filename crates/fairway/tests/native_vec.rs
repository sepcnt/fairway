use fairway::prelude::*;

#[test]
fn dedup_shrinks_vec_and_preserves_non_adjacent_runs() {
    macro_rules! check {
        ($t:ty) => {{
            for n in 0..=193 {
                let mut v: Vec<$t> = (0..n).map(|i| (i / 3 % 5) as $t).collect();
                let mut expected = v.clone();
                expected.dedup();
                let mut slice = v.clone();
                assert_eq!(slice.simd_dedup_prefix(), expected.as_slice());
                assert_eq!(v.simd_has_adjacent_duplicates(), n != expected.len());
                let cap = v.capacity();
                v.simd_dedup();
                assert_eq!(v.capacity(), cap);
                assert_eq!(v, expected);
                assert!(!v.simd_has_adjacent_duplicates());
            }
        }};
    }
    check!(i8);
    check!(u8);
    check!(i16);
    check!(u16);
    check!(i32);
    check!(u32);
    check!(i64);
    check!(u64);
}

#[test]
fn retain_matches_std_at_packet_boundaries() {
    macro_rules! check {
        ($t:ty) => {{
            for n in 0..=137 {
                let mut v: Vec<_> = (0..n).map(|i| (i * 37 % 89) as $t).collect();
                let mut expected = v.clone();
                let cap = v.capacity();
                let mut visited = Vec::new();
                v.simd_retain(|&x| {
                    visited.push(x);
                    x > 42 as $t
                });
                assert_eq!(visited, expected);
                expected.retain(|&x| x > 42 as $t);
                assert_eq!(v, expected);
                assert_eq!(v.capacity(), cap);
                v.simd_retain(|_| true);
                assert_eq!(v, expected);
                v.simd_retain(|_| false);
                assert!(v.is_empty());
            }
        }};
    }
    check!(u8);
    check!(i16);
    check!(i32);
    check!(u64);
    check!(f32);
    check!(f64);
}

#[test]
fn retain_mut_keeps_the_updated_values_in_order() {
    let mut v: Vec<_> = (-200..213).collect();
    let mut expected = v.clone();
    let f = |x: &mut i32| {
        *x = 3 * *x + 1;
        *x % 4 != 0
    };
    expected.retain_mut(f);
    v.simd_retain_mut(f);
    assert_eq!(v, expected);
}

#[test]
fn retain_preserves_selected_float_bits() {
    let values = [0.0, -0.0, f32::from_bits(0x7fc0_1234), f32::INFINITY, -1.0];
    let mut v = values.repeat(17);
    let expected: Vec<_> = v
        .iter()
        .filter(|x| x.is_nan() || x.is_sign_negative())
        .map(|x| x.to_bits())
        .collect();
    v.simd_retain(|x| x.is_nan() || x.is_sign_negative());
    assert!(v.into_iter().map(f32::to_bits).eq(expected));
}

#[test]
fn unwind_keeps_unvisited_elements() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut v: Vec<i32> = (0..150).collect();
    let result = catch_unwind(AssertUnwindSafe(|| {
        v.simd_retain(|&x| {
            assert_ne!(x, 91);
            x % 3 == 0
        });
    }));
    assert!(result.is_err());
    assert!(v.ends_with(&(91..150).collect::<Vec<_>>()));
    assert!(v.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn filtered_collections_match_iterators_across_block_boundaries() {
    fn check<T: fairway::algo::FindElement + core::fmt::Debug>(items: &[T]) {
        let mut seen = 0;
        let expected: Vec<_> = items.iter().copied().step_by(3).collect();
        let actual = items.simd_filter_to_vec(|x| {
            assert_eq!(*x, items[seen]);
            seen += 1;
            seen % 3 == 1
        });
        assert_eq!(seen, items.len());
        assert_eq!(actual, expected);
        let mut dst = Vec::with_capacity(items.len() * 2);
        dst.extend_from_slice(items);
        let allocated = dst.as_ptr();
        dst.simd_extend_filtered(items, |_| false);
        assert_eq!(dst, items);
        dst.simd_extend_filtered(items, |_| true);
        assert_eq!(dst.as_ptr(), allocated);
        assert_eq!(&dst[..items.len()], items);
        assert_eq!(&dst[items.len()..], items);
    }

    for n in (0..=67).chain([255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 10001]) {
        check(&(0..n).map(|i| i as u8).collect::<Vec<_>>());
        check(&(0..n).map(|i| i as i16).collect::<Vec<_>>());
        check(&(0..n).collect::<Vec<i32>>());
        check(&(0..n).map(|i| i as i64).collect::<Vec<_>>());
        check(&(0..n).map(|i| i as f32).collect::<Vec<_>>());
        check(&(0..n).map(|i| i as f64).collect::<Vec<_>>());
    }
}

#[test]
fn float_filter_and_dedup_preserve_original_bits() {
    macro_rules! check {
        ($float:ty, $nan:expr) => {{
            let nan = <$float>::from_bits($nan);
            let input = [nan, nan, -0., 0., 1., 1., 0., -0., -nan, -nan, 2., 1., 1.].repeat(200);
            let bits = |xs: &[$float]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for skip in 0..32 {
                let data = &input[skip..];
                let filtered = data.simd_filter_to_vec(|x| x.is_nan() || *x == 0.);
                let std: Vec<_> = data
                    .iter()
                    .copied()
                    .filter(|x| x.is_nan() || *x == 0.)
                    .collect();
                assert_eq!(bits(&filtered), bits(&std));
                let mut expected = data.to_vec();
                expected.dedup();
                let mut actual = data.to_vec();
                assert!(actual.simd_has_adjacent_duplicates());
                actual.simd_dedup();
                assert_eq!(bits(&actual), bits(&expected));
                assert!(!actual.simd_has_adjacent_duplicates());
            }
        }};
    }
    check!(f32, 0x7fc0_6789);
    check!(f64, 0x7ff8_0000_0000_5678);
}

#[test]
fn word_dedup_and_equal_copy_follow_std() {
    use fairway::algo::{Equal, copy_if};
    let mut ids = [0usize, 0, usize::MAX, usize::MAX, 1].repeat(70);
    let mut expected = ids.clone();
    expected.dedup();
    assert_eq!(ids.simd_dedup_prefix(), expected);
    let mut words = [isize::MIN, isize::MIN, 0, isize::MAX, 0].repeat(101);
    let mut expected = words.clone();
    expected.dedup();
    words.simd_dedup();
    assert_eq!(words, expected);
    let input = [i64::MIN, 7, 8, i64::MIN, i64::MAX].repeat(121);
    let mut out = vec![42; input.len()];
    assert_eq!(copy_if(&input, &mut out, Equal(i64::MIN)), Some(242));
    assert_eq!(&out[..242], &[i64::MIN; 242]);
    assert!(out[242..].iter().all(|&x| x == 42));
    assert_eq!(copy_if(&input, &mut out[..241], Equal(i64::MIN)), None);
}

#[test]
fn adjacent_runs_can_switch_to_arbitrary_values_at_any_lane() {
    for n in [31, 32, 33, 63, 64, 65, 1000, 4097] {
        for stop in (0..=n.min(100)).chain([n / 2, n - 1, n]) {
            for stride in [1, 2, 7, 31, 100] {
                let values = (0..n).map(|i| {
                    if i < stop {
                        ((i / stride) % 2) as u8
                    } else {
                        (i * 77 % 251 + 2) as u8
                    }
                });
                fn check<T: fairway::algo::UniqueElement + core::fmt::Debug>(mut values: Vec<T>) {
                    let mut expected = values.clone();
                    expected.dedup();
                    values.simd_dedup();
                    assert_eq!(values, expected);
                }
                check(values.clone().collect());
                check(
                    values
                        .clone()
                        .map(|x| i16::from(x).wrapping_mul(193).wrapping_sub(16000))
                        .collect(),
                );
                check(values.clone().map(|x| i32::from(x) << 24).collect());
                check(values.map(|x| i64::from(x) << 56).collect());
            }
        }
    }
}
