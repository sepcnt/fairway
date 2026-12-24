use fairway::{hash::lemac::LeMacKey, iguana};

#[test]
fn striped_hash_agrees_across_step_and_padding_boundaries() {
    fn check<const F: bool>(key: LeMacKey<2, F>) {
        let nonce = [9; 16];
        let data: Vec<_> = (0..65539).map(|i| (i * 37 + i / 53) as u8).collect();
        for len in [
            1023, 1024, 1025, 1151, 1152, 1153, 2305, 32767, 32768, 32769, 65539,
        ] {
            let input = &data[..len];
            let mut state = key.state();
            state.update(&input[..257]);
            let expected = key.hash_scalar(nonce, input);
            assert_eq!(key.hash(nonce, input), expected);
            assert_eq!(state.finalize(&key, nonce, &input[257..]), expected);
        }
    }
    check(LeMacKey::<2>::new([7; 16]));
    check(LeMacKey::<2, true>::public());
}

#[test]
fn iguana_repeated_offsets_round_trip_across_chunks() {
    let mut workspace = iguana::EncodeWorkspace::default();
    let mut scratch = vec![0; 2 << 20];
    let input: Vec<_> = (0..(256 * 1024 + 529))
        .map(|i| {
            if i % 17 == 0 {
                (i / 17) as u8
            } else {
                (i % 97) as u8
            }
        })
        .collect();
    let mut encoded = vec![0; iguana::max_compressed_size(input.len()).unwrap()];
    let len = iguana::compress_scalar(&input, &mut encoded, &mut workspace).unwrap();
    for decode in [iguana::decompress_scalar, iguana::decompress_simd] {
        let mut output = vec![0; input.len()];
        assert_eq!(
            decode(&encoded[..len], &mut output, &mut scratch),
            Some(input.len())
        );
        assert_eq!(output, input);
    }
}
