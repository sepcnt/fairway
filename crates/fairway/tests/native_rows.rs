use fairway::image::{Image, Rows, RowsMut};
use std::iter::FusedIterator;

fn exact<I: DoubleEndedIterator + FusedIterator + ExactSizeIterator>(_: &I) {}

#[test]
fn rows_have_logical_width_in_padded_storage() {
    let mut pixels = [255u8; 37];
    let mut image = Image::<u8, _>::from_storage(&mut pixels[..], 4, 5, 7, 1).unwrap();
    for (y, row) in (&mut image).into_iter().enumerate() {
        row.fill(y as u8);
    }
    let mut it: Rows<'_, u8> = image.rows();
    exact(&it);
    assert_eq!(it.len(), 5);
    assert_eq!(it.nth(1), Some([1; 4].as_slice()));
    assert_eq!(it.nth_back(1), Some([3; 4].as_slice()));
    assert_eq!(it.clone().last(), image.row(2));
    assert_eq!(it.len(), 1);
    assert_eq!(it.next(), image.row(2));
    assert_eq!(it.next_back(), None);

    image.shrink_to(2, 4).unwrap();
    let mut it: RowsMut<'_, u8> = image.rows_mut();
    exact(&it);
    let last = it.next_back().unwrap();
    let first = it.next().unwrap();
    let third = it.nth(1).unwrap();
    assert_eq!(it.len(), 0);
    first.fill(21);
    third.fill(23);
    last.fill(24);
    assert_eq!(
        (&image).into_iter().map(|x| x[0]).collect::<Vec<_>>(),
        [21, 1, 23, 24]
    );
    for (i, row) in pixels.as_chunks::<7>().0.iter().enumerate() {
        assert_eq!(&row[2..4], &[i as u8; 2]);
        assert_eq!(&row[4..], &[255; 3]);
    }
    assert_eq!(&pixels[35..], &[255; 2]);
}

#[test]
fn exact_empty_rows_and_skips() {
    for (width, height) in [(0, 0), (0, 9), (8, 0), (3, 11), (719, 33)] {
        let mut image = Image::<u32>::new(width, height).unwrap();
        for row in &mut image {
            assert_eq!(row.len(), width);
            row.fill(39);
        }
        let rows: Vec<_> = image.rows_mut().rev().collect();
        assert_eq!(rows.len(), height);
        for row in rows {
            assert_eq!(row, vec![39; width]);
        }
        assert_eq!(image.rows().count(), height);
        let mut front = image.rows();
        assert!(front.nth(usize::MAX).is_none());
        assert!(front.next_back().is_none());
        let mut back = image.rows_mut();
        assert!(back.nth_back(usize::MAX).is_none());
        assert!(back.next().is_none());
    }
}

#[test]
fn indexing_only_exposes_visible_pixels() {
    let mut pixels = [13u8; 24];
    let mut image = Image::from_storage(&mut pixels[..], 6, 3, 8, 1).unwrap();
    image[1][2] = 17;
    image.shrink_to(3, 2).unwrap();
    assert_eq!(&image[1], &[13, 13, 17]);
    assert_eq!(image[1].get(3), None);
    assert_eq!(image.row(2), None);
    assert_eq!(pixels[10], 17);
}
