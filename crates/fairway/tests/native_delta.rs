use fairway::{delta, random::Xoshiro};

#[test]
fn differences_follow_input_order_in_both_directions() {
    let mut rng = Xoshiro::new(7351);
    let special = [
        -0.0,
        0.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NAN,
        f32::NEG_INFINITY,
    ];
    for n in (0..=70).chain([127, 128, 129, 3456, 4099]) {
        let input: Vec<_> = (0..n)
            .map(|i| {
                special
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| f32::from_bits(rng.next_u64() as u32))
            })
            .collect();
        let mut expected = input.clone();
        for (out, pair) in expected.iter_mut().skip(1).zip(input.windows(2)) {
            *out = pair[1] - pair[0];
        }
        let check = |out: &[f32]| {
            assert_eq!(out.len(), expected.len());
            for (a, b) in out.iter().zip(&expected) {
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
            }
        };
        check(&delta::differences(&input));
        let mut values = input.clone();
        delta::differences_in_place(&mut values);
        check(&values);
        let mut dest = vec![37.0; n + 5];
        check(delta::differences_into(&input, &mut dest[1..]));
        assert_eq!(dest[0], 37.0);
        assert_eq!(&dest[n + 1..], &[37.0; 4]);
    }
}

#[test]
fn differences_only_write_the_common_prefix() {
    let mut dst = [0.0; 3];
    let written = delta::differences_into(&[-0.0, 3.0, 1.0, 4.0], &mut dst);
    assert_eq!(written[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(&written[1..], &[3.0, -2.0]);
    assert!(delta::differences_into(&[1.0], &mut []).is_empty());
}
