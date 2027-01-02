use fairway::{
    iguana::{self, EncodeWorkspace},
    random::Xoshiro,
};

#[test]
fn owned_and_borrowed_blocks_round_trip() {
    let mut rng = Xoshiro::new(839);
    let mut enc = EncodeWorkspace::default();
    for n in [0, 1, 12, 31, 32, 33, 8000, 262143, 262144, 262145, 532201] {
        let mut input: Vec<_> = (0..n).map(|_| rng.next_u64() as u8).collect();
        for mask in [255, 15, 0] {
            for v in &mut input {
                *v &= mask;
            }
            let block = iguana::compress(&input).unwrap();
            let mut storage = vec![77; iguana::max_compressed_size(n).unwrap() + 16];
            let packed = enc.compress_into(&input, &mut storage).unwrap();
            assert_eq!(packed, block);
            let mut out = vec![37; n + 11];
            let written = iguana::decompress_into(packed, &mut out).unwrap();
            assert_eq!(written, input);
            assert_eq!(&out[n..], &[37; 11]);
            assert_eq!(iguana::decompress(packed).unwrap(), input);
            if n > 0 {
                assert!(iguana::decompress_into(packed, &mut out[..n - 1]).is_none());
            }
        }
    }
}

#[test]
fn missing_control_stream_is_not_a_block() {
    assert!(iguana::decompress(&[]).is_none());
    assert!(iguana::decompress_into(&[], &mut [0; 32]).is_none());
}
