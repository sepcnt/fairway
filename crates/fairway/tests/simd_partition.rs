use fairway_simd::Partition;
use fearless_simd::{i32x4, i32x8, prelude::*};

// Partition and compress preserve selected lanes, but only compress zeroes
// the rejected suffix. Exercise every control row, including empty masks.
#[test]
fn partition_preserves_both_groups_and_compress_clears_the_tail() {
    fn exercise<S: fairway_simd::Native>(s: S) {
        macro_rules! check_lanes {
            ($vector:ident, $n:literal) => {
                for bits in 0..1usize << $n {
                    let input: [i32; $n] = core::array::from_fn(|i| {
                        let value = i as i32 + 1;
                        if bits & (1 << i) != 0 { -value } else { value }
                    });
                    let lanes = $vector::from_slice(s, &input);
                    let mask = lanes.simd_lt($vector::splat(s, 0));
                    let (packed, count) = lanes.partition(mask);
                    let mut expected = input;
                    expected.sort_by_key(|&x| x >= 0);
                    assert_eq!(count, bits.count_ones() as usize);
                    assert_eq!(*packed, expected);
                    expected[count..].fill(0);
                    assert_eq!(*lanes.compress(mask), expected);
                }
            };
        }
        check_lanes!(i32x4, 4);
        check_lanes!(i32x8, 8);
    }

    fairytile::select_simd!(
        s,
        avx2 => exercise(s),
        portable => exercise(s),
        scalar => (),
    );
}
