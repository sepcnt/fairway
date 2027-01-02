use super::Image;
use bytemuck::Pod;
use core::{iter::FusedIterator, mem};

macro_rules! rows {
    ($(#[$attr:meta])* $name:ident, $split:ident $(, $mut:tt)?) => {
        $(#[$attr])*
        pub struct $name<'a, T> {
            data: &'a $($mut)? [T],
            width: usize,
            stride: usize,
            remaining: usize,
        }

        impl<'a, T> Iterator for $name<'a, T> {
            type Item = &'a $($mut)? [T];

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                self.nth(0)
            }

            #[inline]
            fn nth(&mut self, n: usize) -> Option<Self::Item> {
                if n >= self.remaining {
                    self.remaining = 0;
                    return None;
                }
                let start = n * self.stride;
                let (head, rest) = mem::take(&mut self.data).$split(start + self.stride);
                self.data = rest;
                self.remaining -= n + 1;
                Some(& $($mut)? head[start..start + self.width])
            }

            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.remaining, Some(self.remaining))
            }

            #[inline]
            fn last(mut self) -> Option<Self::Item> {
                self.next_back()
            }

            #[inline]
            fn count(self) -> usize {
                self.remaining
            }
        }

        impl<T> DoubleEndedIterator for $name<'_, T> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                self.nth_back(0)
            }

            #[inline]
            fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
                if n >= self.remaining {
                    self.remaining = 0;
                    return None;
                }
                self.remaining -= n + 1;
                let (rest, tail) = mem::take(&mut self.data).$split(self.remaining * self.stride);
                self.data = rest;
                Some(& $($mut)? tail[..self.width])
            }
        }

        impl<T> ExactSizeIterator for $name<'_, T> {}
        impl<T> FusedIterator for $name<'_, T> {}
    };
}

rows!(
    /// Logical rows of an image, without the stride padding.
    #[derive(Clone)]
    Rows,
    split_at
);
rows!(
    /// Disjoint mutable rows of an image, without the stride padding.
    RowsMut,
    split_at_mut,
    mut
);

impl<T: Pod, B: AsRef<[T]>> Image<T, B> {
    /// Iterate over rows from top to bottom. A zero-width image still has
    /// one empty slice per row.
    ///
    /// ```
    /// use fairway::image::Image;
    /// let mut gray = Image::<u8>::new(3, 2).unwrap();
    /// for (y, row) in gray.rows_mut().enumerate() {
    ///     row.fill(y as u8);
    /// }
    /// assert_eq!(gray.rows().next_back().unwrap(), &[1, 1, 1]);
    /// ```
    pub fn rows(&self) -> Rows<'_, T> {
        Rows {
            data: &self.storage.as_ref()[self.origin..],
            width: self.layout.width,
            stride: self.layout.stride,
            remaining: self.layout.height,
        }
    }
}

impl<T: Pod, B: AsRef<[T]> + AsMut<[T]>> Image<T, B> {
    /// Iterate over disjoint mutable pixel slices. Padding stays untouched.
    pub fn rows_mut(&mut self) -> RowsMut<'_, T> {
        RowsMut {
            data: &mut self.storage.as_mut()[self.origin..],
            width: self.layout.width,
            stride: self.layout.stride,
            remaining: self.layout.height,
        }
    }
}

impl<'a, T: Pod, B: AsRef<[T]>> IntoIterator for &'a Image<T, B> {
    type Item = &'a [T];
    type IntoIter = Rows<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows()
    }
}

impl<'a, T: Pod, B: AsRef<[T]> + AsMut<[T]>> IntoIterator for &'a mut Image<T, B> {
    type Item = &'a mut [T];
    type IntoIter = RowsMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows_mut()
    }
}

impl<T: Pod, B: AsRef<[T]>> core::ops::Index<usize> for Image<T, B> {
    type Output = [T];

    #[inline]
    fn index(&self, y: usize) -> &[T] {
        self.row(y).expect("image row out of bounds")
    }
}

impl<T: Pod, B: AsRef<[T]> + AsMut<[T]>> core::ops::IndexMut<usize> for Image<T, B> {
    #[inline]
    fn index_mut(&mut self, y: usize) -> &mut [T] {
        self.row_mut(y).expect("image row out of bounds")
    }
}
