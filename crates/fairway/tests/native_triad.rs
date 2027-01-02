use fairway::stream_triad::{par_simd, scalar, simd, threaded_simd};
use std::num::NonZeroUsize;

#[test]
fn common_prefix_and_fused_results_across_workers_and_tiles() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for n in [0, 1, 3, 7, 16, 33, 1023, 16383, 16384, 16385, 65545, 131103] {
        let b: Vec<_> = (0..n + 2).map(|i| (i as f32 - 13.0) * 0.07).collect();
        let c: Vec<_> = (0..n).map(|i| (i as f32 + 3.0) * -1.05).collect();
        let q = 0.1234567f32;
        let expected: Vec<_> = b.iter().zip(&c).map(|(&x, &y)| q.mul_add(y, x)).collect();
        let mut dst = vec![99.; n + 5];
        assert_eq!(simd(&mut dst, &b, &c, q), expected);
        for count in [1, 3, 4] {
            dst.fill(99.);
            assert_eq!(
                threaded_simd(&mut dst, &b, &c, q, NonZeroUsize::new(count).unwrap()),
                expected
            );
            assert_eq!(&dst[n..], &[99.; 5]);
        }
        dst.fill(99.);
        pool.install(|| assert_eq!(par_simd(&mut dst, &b, &c, q), expected));
        assert_eq!(&dst[n..], &[99.; 5]);
        let m = n / 2;
        assert_eq!(par_simd(&mut dst[..m], &b, &c, q), &expected[..m]);
        assert_eq!(scalar(&mut dst, &b, &c, q).len(), n);
        assert_eq!(&dst[n..], &[99.; 5]);
    }
}
