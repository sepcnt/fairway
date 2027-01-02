use fairway::base64::{Error, decode, decode_into, encode, encode_into, encoded_size};

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn reference(input: &[u8]) -> Vec<u8> {
    let mut code = Vec::new();
    for chunk in input.chunks(3) {
        let mut word = [0; 4];
        word[1..=chunk.len()].copy_from_slice(chunk);
        let bits = u32::from_be_bytes(word);
        for i in 0..4 {
            code.push(if i <= chunk.len() {
                ALPHABET[((bits >> (18 - 6 * i)) & 63) as usize]
            } else {
                b'='
            });
        }
    }
    code
}

#[test]
fn packet_boundaries_match_rfc4648_and_leave_the_suffix_alone() {
    let bytes: Vec<_> = (0..=4096).map(|i| (i * 233 + i / 7) as u8).collect();
    for n in (0..=389).chain([511, 768, 1024, 4095, 4096]) {
        let input = &bytes[1..=n];
        let expected = reference(input);
        let size = expected.len();
        assert_eq!(encoded_size(n), Some(size));
        let mut code = vec![0xfe; size + 2];
        assert_eq!(encode(input).as_bytes(), expected);
        assert_eq!(
            encode_into(input, &mut code[1..]).unwrap(),
            expected,
            "encoding {n} bytes"
        );
        assert_eq!((code[0], code[size + 1]), (0xfe, 0xfe));

        let cap = size / 4 * 3;
        let mut out = vec![0xfd; cap + 2];
        assert_eq!(decode(&expected).unwrap(), input);
        assert_eq!(
            decode_into(&code[1..=size], &mut out[1..=n]).unwrap(),
            input,
            "decoding {n} bytes"
        );
        assert_eq!(decode_into(&expected, &mut out[1..]).unwrap(), input);
        assert_eq!(out[0], 0xfd);
        assert!(out[n + 1..].iter().all(|&b| b == 0xfd));
        if n != 0 {
            assert_eq!(
                encode_into(input, &mut code[..size - 1]),
                Err(Error::OutputTooSmall { required: size })
            );
            assert_eq!(
                decode_into(&expected, &mut out[..n - 1]),
                Err(Error::OutputTooSmall { required: n })
            );
        }
    }
    assert_eq!(encoded_size(usize::MAX), None);
}

#[test]
fn every_lane_is_validated_including_high_bit_aliases() {
    // A full group, another packet and a scalar quartet.
    let mut input = [b'A'; 324];
    let mut out = [0; 243];
    for i in 0..input.len() {
        for invalid in [b' ', b'_', b'=', 0xc1] {
            // A single trailing '=' with zero padding bits is legal.
            input[i] = invalid;
            let valid = invalid == b'=' && i == input.len() - 1;
            assert_eq!(
                decode_into(input.as_slice(), &mut out).is_ok(),
                valid,
                "lane {i}, byte {invalid}"
            );
        }
        input[i] = b'A';
    }
    for ch in 0..=u8::MAX {
        input[77] = ch;
        assert_eq!(
            decode_into(input.as_slice(), &mut out).is_ok(),
            ALPHABET.contains(&ch)
        );
    }
}

#[test]
fn padded_final_quartet_must_be_canonical_even_in_a_full_packet() {
    let mut code = [b'A'; 256];
    let mut out = [0; 192];
    for n in [4, 16, 32, 64, 128, 256] {
        for bad in [b"AB==", b"AAB=", b"A===", b"A=AA", b"AA=A"] {
            code[n - 4..n].copy_from_slice(bad);
            assert_eq!(
                decode_into(&code[..n], &mut out),
                Err(Error::InvalidEncoding)
            );
            code[n - 4..n].fill(b'A');
        }
        assert_eq!(
            decode_into(&code[..n - 1], &mut out),
            Err(Error::InvalidLength)
        );
    }
}
