use fairway::image::{Image3, rgb24, rgb24_into, rgb24_scalar_into};

#[test]
fn planar_rgb_writes_only_the_borrowed_prefix() {
    let channels = [7u8, 53, 211].map(|seed| {
        (0..519)
            .map(|i| seed.wrapping_mul(i as u8))
            .collect::<Vec<_>>()
    });
    for n in 0..=514 {
        let rgb = channels.each_ref().map(|p| &p[2..2 + n]);
        let want = (0..n).flat_map(|i| rgb.map(|p| p[i])).collect::<Vec<_>>();
        assert_eq!(rgb24(rgb), want);
        for convert in [rgb24_into, rgb24_scalar_into] {
            let mut dst = vec![0xa7; 3 * n + 7];
            let prefix = convert(rgb, &mut dst[1..]);
            assert_eq!(prefix, want);
            assert_eq!(dst[0], 0xa7);
            assert_eq!(dst[1 + 3 * n..], [0xa7; 6]);
        }
    }
}

#[test]
fn owned_rgb_omits_alignment_and_cropped_columns() {
    for (w, h) in [(0, 0), (0, 7), (4, 0), (1, 2), (31, 3), (64, 4), (129, 9)] {
        let mut image = Image3::<u8>::new(w + 3, h).unwrap();
        for y in 0..h {
            for c in 0..3 {
                for (x, v) in image.row_mut(c, y).unwrap().iter_mut().enumerate() {
                    *v = (3 * x + 47 * y + c) as u8;
                }
            }
        }
        image.shrink_to(w, h).unwrap();
        let want = (0..h)
            .flat_map(|y| (0..w * 3).map(move |i| (i + 47 * y) as u8))
            .collect::<Vec<_>>();
        assert_eq!(image.to_rgb24(), want);
    }
}

#[test]
#[should_panic(expected = "RGB plane lengths differ")]
fn mixed_plane_lengths_are_not_zipped_short() {
    rgb24([&[0], &[], &[1]]);
}

#[test]
#[should_panic]
fn output_must_fit_every_pixel() {
    rgb24_into([&[1; 3]; 3], &mut [0; 8]);
}
