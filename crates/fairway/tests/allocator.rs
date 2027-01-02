use fairway::{
    base64, delta, iguana,
    image::{self, Image, Image3},
    prelude::*,
    sort::{self, Ties},
};
use std::alloc::{Allocator, System};

#[test]
fn vec_methods_keep_the_custom_allocation() {
    let mut data = Vec::with_capacity_in(256, System);
    let base = data.as_ptr();
    data.simd_extend_filtered(&[1i32, 1, 2, 3], |_| true);
    data.simd_dedup();
    data.simd_retain(|&x| x != 2);
    data.simd_retain_mut(|x| {
        *x *= 2;
        true
    });
    assert_eq!(data, [2, 6]);
    assert_eq!(base, data.as_ptr());

    let source: Vec<_> = (0u32..1093).collect();
    let mut filtered = source.simd_filter_to_vec_in(|x| x % 3 == 1, System);
    filtered.simd_retain_mut(|n| {
        *n += 1;
        *n % 2 == 0
    });
    assert!(filtered.iter().copied().eq((2..=1093).step_by(6)));
    let _: Vec<u32, System> = filtered;
}

#[test]
fn borrowed_allocator_and_written_order() {
    let alloc: &dyn Allocator = &System;
    let indices = sort::sorted_indices_in(
        &[3i32, 9, 3, 1],
        Order::Descending,
        Ties::OriginalOrder,
        alloc,
    );
    assert_eq!(indices, [1, 0, 2, 3]);
    assert_eq!(delta::differences_in(&[1., 4., 3.], alloc), [1., 3., -1.]);
    for data in [b"".as_slice(), b"f", b"fo", b"foo", &[0xff; 401]] {
        let bytes = base64::encode_bytes_in(data, alloc);
        assert_eq!(bytes, base64::encode(data).as_bytes());
        assert_eq!(base64::decode_in(bytes, alloc).unwrap(), data);
        let packed = iguana::compress_in(data, alloc).unwrap();
        assert_eq!(iguana::decompress_in(&packed, alloc).unwrap(), data);
    }
    assert_eq!(
        base64::decode_in("AB==", alloc),
        Err(base64::Error::InvalidEncoding)
    );
}

#[test]
fn custom_storage_respects_layout_and_cropping() {
    let gray = Image::<u16>::with_vector_bytes_in(17, 3, 32, System).unwrap();
    let _: &System = gray.allocator();
    for row in &gray {
        assert_eq!(row.len(), 17);
        assert_eq!(row.as_ptr().addr() % 128, 0);
    }
    let mut planes = Image3::<u8>::new_in(4, 2, &System).unwrap();
    for (i, n) in [1, 2, 3].into_iter().enumerate() {
        planes.row_mut(i, 0).unwrap().fill(n);
    }
    planes.shrink_to(2, 1).unwrap();
    let rgb = planes.to_rgb24_in(System);
    assert_eq!(rgb, [1, 2, 3, 1, 2, 3]);
    assert_eq!(rgb, image::rgb24_in([&[1; 2], &[2; 2], &[3; 2]], System));
    let empty = Image3::<u8>::new_in(0, 3, System).unwrap();
    assert!(empty.to_rgb24().is_empty());
}

#[test]
fn table_storage_follows_allocator_through_conversion() {
    use fairway::hash::{
        cuckoo::{Config, Table},
        cuckoo2x2::Cuckoo2x2,
    };
    let keys: Vec<_> = (0u32..257).collect();
    let config = Config::new(keys.len(), 0.25, 2, 1 << 18, true).unwrap();
    let table = Table::build_in(config, &keys, Default::default(), System).unwrap();
    let _: &System = table.allocator();
    assert_eq!(table.slots().as_ptr().addr() % 128, 0);
    assert_eq!(table.iter().len(), keys.len());
    assert!(table.contains_all(&keys));
    let fingerprints = table.into_fingerprints().unwrap();
    let _: &System = fingerprints.allocator();
    assert!(fingerprints.contains_all(&keys));
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let other = Cuckoo2x2::build_in(&keys, &workers, &System).unwrap();
    let _: &&System = other.allocator();
    assert!(other.contains_all(&keys));
}

#[test]
fn reusable_encoder_uses_borrowed_storage() {
    let mut workspace = iguana::EncodeWorkspace::new_in(&System);
    let _: &&System = workspace.allocator();
    let input = vec![61; 300_000];
    let mut dst = vec![0; iguana::max_compressed_size(input.len()).unwrap()];
    for bytes in [&input[..], &input[..37]] {
        let block = workspace.compress_into(bytes, &mut dst).unwrap();
        assert_eq!(iguana::decompress_in(block, System).unwrap(), bytes);
    }
}
