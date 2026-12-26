use fairway::{hash::lemac::LeMacKey, iguana};

#[test]
fn striped_hash_agrees_across_step_and_padding_boundaries() {
    fn check<const F: bool>(key: LeMacKey<2, F>) {
        let nonce = [9; 16];
        let data: Vec<_> = (0..65539).map(|i| (i * 37 + i / 53) as u8).collect();
        for len in [
            511, 512, 513, 575, 576, 577, 639, 640, 767, 768, 895, 896, 1023, 1024, 1025, 1151,
            1152, 1153, 2305, 32767, 32768, 32769, 65539,
        ] {
            let input = &data[..len];
            let mut state = key.state();
            state.update(&input[..257]);
            let expected = key.hash_scalar(nonce, input);
            assert_eq!(key.hash(nonce, input), expected);
            assert_eq!(state.finalize(&key, nonce, &input[257..]), expected);
            let mut chunked = key.state();
            for block in input.chunks(512) {
                chunked.update(block);
            }
            assert_eq!(chunked.finalize(&key, nonce, &[]), expected);
            // A complete unit leaves live delayed words and no buffered tail.
            let mut aligned = key.state();
            aligned.update(&input[..256]);
            assert_eq!(aligned.finalize(&key, nonce, &input[256..]), expected);
        }
    }
    check(LeMacKey::<2>::new([7; 16]));
    check(LeMacKey::<2, true>::public());
}

#[test]
fn fragmented_updates_preserve_an_unfinished_unit() {
    fn check<const S: usize, const F: bool>(key: LeMacKey<S, F>) {
        let nonce = [11; 16];
        let data = core::array::from_fn::<_, 2049, _>(|i| (i * 37 + i / 53) as u8);
        let mut state = key.state();
        let mut start = 0;
        for size in [1, 31, 0, 127, 97, 255, 256, 257, 512] {
            state.update(&data[start..start + size]);
            start += size;
            // Finalization borrows the prefix. Finish just short of, at,
            // and just past the next whole unit, then keep appending.
            let unit = 128 * S;
            let next = (start / unit + 1) * unit;
            for end in [next - 1, next, next + 1] {
                let expected = key.hash_scalar(nonce, &data[..end]);
                assert_eq!(state.finalize(&key, nonce, &data[start..end]), expected);
            }
        }
    }
    check(LeMacKey::<1>::new([7; 16]));
    check(LeMacKey::<1, true>::public());
    check(LeMacKey::<2>::new([7; 16]));
    check(LeMacKey::<2, true>::public());
}

#[test]
fn full_units_can_be_finalized_or_extended() {
    let key = LeMacKey::<2>::new([7; 16]);
    let nonce = [11; 16];
    let data = core::array::from_fn::<_, 3073, _>(|i| (i * 37 + i / 53) as u8);
    let mut state = key.state();
    let mut used = 0;
    // Cover whole groups both with and without a pending single unit.
    for n in [768, 256, 512, 256, 256, 256, 0, 256, 1, 512] {
        state.update(&data[used..used + n]);
        used += n;
        assert_eq!(
            state.finalize(&key, nonce, &[]),
            key.hash(nonce, &data[..used])
        );
        assert_eq!(
            state.finalize(&key, nonce, &data[used..]),
            key.hash(nonce, &data)
        );
    }
}

#[test]
fn streaming_hash_preserves_delayed_words_across_tiles() {
    fn check<const S: usize>(data: &[u8]) {
        let key = LeMacKey::<S>::new([7; 16]);
        let nonce = [9; 16];
        let mut reference = key.state();
        for chunk in data.chunks(4096) {
            reference.update(chunk);
        }
        let expected = reference.finalize(&key, nonce, &[]);
        assert_eq!(key.hash(nonce, data), expected);

        // Strided AES starts tiling at 64 or 256 KiB. A single stripe
        // changes its wide loop at 1 MiB. Cover both ends of the last step.
        let boundaries: &[usize] = if S == 2 {
            &[1 << 16, 1 << 18]
        } else {
            &[1 << 20]
        };
        for &len in boundaries {
            let (prefix, tail) = data.split_at(len);
            let mut aligned = key.state();
            aligned.update(prefix);
            for n in [0, 1, 64 * S - 1, 64 * S, 128 * S + 3] {
                let expected = aligned.finalize(&key, nonce, &tail[..n]);
                assert_eq!(key.hash(nonce, &data[..len + n]), expected);
            }
        }

        let mut state = key.state();
        state.update(&data[..257]);
        assert_eq!(state.finalize(&key, nonce, &data[257..]), expected);
        state.update(&data[257..]);
        assert_eq!(state.finalize(&key, nonce, &[]), expected);
    }
    let data: Vec<_> = (0..(1 << 20) + 32768 + 511)
        .map(|i| (i * 37 + i / 53) as u8)
        .collect();
    check::<1>(&data);
    check::<2>(&data);
}

#[test]
fn striped_hash_handles_streaming_tiles_and_a_partial_step() {
    let data: Vec<_> = (0..(4 << 20) + 3 * 16384 + 391)
        .map(|i| (i * 37 + i / 53) as u8)
        .collect();
    let key = LeMacKey::<2>::new([17; 16]);
    let mut state = key.state();
    for chunk in data.chunks(4096) {
        state.update(chunk);
    }
    let expected = state.finalize(&key, [5; 16], &[]);
    assert_eq!(key.hash([5; 16], &data), expected);
}

#[test]
fn iguana_ans_round_trips_across_vector_and_word_tails() {
    use iguana::ans;
    let mut scratch = vec![0; ans::scratch_size(8192).unwrap()];
    for alphabet in [1, 13, 256] {
        let data: Vec<_> = (0..8192)
            .map(|i| ((i * 193 + i / 23) % alphabet) as u8)
            .collect();
        for n in [31, 32, 33, 511, 512, 513, 8191, 8192] {
            let input = &data[..n];
            let stream = ans::encode(input, &mut scratch).unwrap();
            let mut output = vec![0xff; n];
            ans::decode_simd(stream, &mut output).unwrap();
            assert_eq!(output, input);
        }
    }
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

#[test]
fn iguana_parallel_chunks_preserve_order_and_reuse_workspace() {
    const CHUNK: usize = 256 << 10;
    let data: Vec<_> = (0..4 * CHUNK + 197)
        .map(|i| ((i / CHUNK) * 17 + i % 113) as u8)
        .collect();
    let mut serial = iguana::EncodeWorkspace::default();
    let mut pool = iguana::Workspace::new(3).unwrap();
    pool.reserve(data.len()).unwrap();
    let mut reference = vec![0; iguana::max_compressed_size(data.len()).unwrap()];
    let mut encoded = vec![0; reference.len()];
    let mut decoded = vec![0; data.len()];
    for n in [data.len(), CHUNK + 1, CHUNK, 3 * CHUNK] {
        let input = &data[..n];
        let len = iguana::compress_scalar(input, &mut reference, &mut serial).unwrap();
        let enc = pool.encoder().unwrap();
        assert_eq!(enc.compress(input, &mut encoded), Some(len));
        assert_eq!(encoded[..len], reference[..len]);
        let dec = pool.decoder().unwrap();
        let stream = &encoded[..len];
        assert_eq!(dec.decompress(stream, &mut decoded), Some(n));
        assert_eq!(&decoded[..n], input);
        decoded[..n].fill(0);
        assert_eq!(dec.decompress_scalar(stream, &mut decoded), Some(n));
        assert_eq!(&decoded[..n], input);
    }
}

#[test]
fn iguana_scratch_scales_with_active_workers() {
    use iguana::Workspace;
    let size = (256 << 10) + 1;
    let mut workspace = Workspace::new(8).unwrap();
    let mut two = Workspace::new(2).unwrap();
    assert_eq!(Workspace::size_for(size, 8), Workspace::size_for(size, 2));
    workspace.reserve(size).unwrap();
    two.reserve(size).unwrap();
    assert_eq!(workspace.capacity(), two.capacity());
    let larger = 1 << 20;
    workspace.reserve(larger).unwrap();
    let capacity = workspace.capacity();
    assert!(capacity >= Workspace::size_for(larger, 8).unwrap());
    workspace.reserve(size).unwrap();
    assert_eq!(workspace.capacity(), capacity);
}
