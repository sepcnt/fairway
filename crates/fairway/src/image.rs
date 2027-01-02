//! Aligned single- and three-plane images with explicit row padding.

use std::{
    alloc::{Allocator, Global},
    marker::PhantomData,
    ops::Range,
};

use bytemuck::Pod;

mod rgb;
mod rows;
pub use rgb::{rgb24, rgb24_in, rgb24_into, rgb24_scalar_into};
pub use rows::{Rows, RowsMut};

const ROW_ALIGNMENT: usize = 128;

/// SIMD width used for owned row layout under Fairway's dispatch policy.
pub fn vector_bytes() -> usize {
    fairytile::select_simd!(
        _s,
        avx512 => 64,
        avx2 => 32,
        portable => 16,
        scalar => 1,
    )
}

#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    stride: usize,
}

impl Layout {
    fn new<T: Pod>(width: usize, height: usize, vector: usize) -> Option<Self> {
        let size = size_of::<T>();
        if !matches!(size, 1 | 2 | 4 | 8)
            || !vector.is_power_of_two()
            || (vector != 1 && vector < size)
            || u32::try_from(width).is_err()
            || u32::try_from(height).is_err()
        {
            return None;
        }

        let stride = if width == 0 || height == 0 {
            0
        } else {
            let pad = vector.saturating_sub(size);
            let alignment = vector.max(ROW_ALIGNMENT);
            let bytes = width.checked_mul(size)?.checked_add(pad)?;
            let aligned = bytes.checked_next_multiple_of(alignment)?;
            // Alignment is a power-of-two multiple of ROW_ALIGNMENT.
            // Highway reserves one extra alignment unit after rounding up.
            aligned.checked_add(alignment)? / size
        };

        Some(Self {
            width,
            height,
            stride,
        })
    }

    fn row(self, y: usize, origin: usize) -> Option<Range<usize>> {
        if y >= self.height {
            return None;
        }
        let start = origin + y * self.stride;
        Some(start..start + self.stride)
    }

    fn shrink(&mut self, width: usize, height: usize) -> Option<()> {
        if width > self.width || height > self.height {
            return None;
        }
        self.width = width;
        self.height = height;
        Some(())
    }
}

/// A single plane. `B` owns or borrows initialized storage, including padding.
/// Index it as `image[y][x]` or use [`Image::row`] for a checked row lookup.
pub struct Image<T, B = Vec<T>> {
    storage: B,
    origin: usize,
    layout: Layout,
    component: PhantomData<T>,
}

impl<T: Pod> Image<T> {
    /// Allocate an image using the current SIMD width and pinned row padding.
    pub fn new(width: usize, height: usize) -> Option<Self> {
        Self::new_in(width, height, Global)
    }

    /// Allocate the aligned pixel buffer in `alloc`. Returns `None` on allocation failure.
    pub fn new_in<A: Allocator>(
        width: usize,
        height: usize,
        alloc: A,
    ) -> Option<Image<T, Vec<T, A>>> {
        Self::with_vector_bytes_in(width, height, vector_bytes(), alloc)
    }

    /// Allocate with an explicit layout width, independent of dispatch.
    pub fn with_vector_bytes(width: usize, height: usize, vector: usize) -> Option<Self> {
        Self::with_vector_bytes_in(width, height, vector, Global)
    }

    /// As [`Self::with_vector_bytes`], using the supplied allocator.
    pub fn with_vector_bytes_in<A: Allocator>(
        width: usize,
        height: usize,
        vector: usize,
        alloc: A,
    ) -> Option<Image<T, Vec<T, A>>> {
        let layout = Layout::new::<T>(width, height, vector)?;
        let len = layout.stride.checked_mul(height)?;
        let mut storage = Vec::new_in(alloc);
        let mut origin = 0;
        if len != 0 {
            let alignment = ROW_ALIGNMENT.max(vector);
            let slack = alignment / size_of::<T>() - 1;
            storage.try_reserve_exact(len.checked_add(slack)?).ok()?;
            storage.resize(len + slack, T::zeroed());
            let address = storage.as_ptr().addr();
            // A packed POD can have weaker alignment than its size. A typed
            // offset cannot fix such a base unless it already lies on the
            // element-size grid.
            if align_of::<T>() != size_of::<T>() && address % size_of::<T>() != 0 {
                return None;
            }
            origin = (address.wrapping_neg() & (alignment - 1)) / size_of::<T>();
        }
        Some(Image {
            storage,
            origin,
            layout,
            component: PhantomData,
        })
    }
}

impl<T, A: Allocator> Image<T, Vec<T, A>> {
    /// The allocator backing the pixel storage.
    pub fn allocator(&self) -> &A {
        self.storage.allocator()
    }
}

impl<T: Pod, B: AsRef<[T]>> Image<T, B> {
    /// Wrap an initialized aligned backing buffer without copying.
    /// Stride is measured in components, including any padding.
    pub fn from_storage(
        storage: B,
        width: usize,
        height: usize,
        stride: usize,
        vector: usize,
    ) -> Option<Self> {
        let mut layout = Layout::new::<T>(width, height, vector)?;
        let stride_bytes = stride.checked_mul(size_of::<T>())?;
        let len = stride.checked_mul(height)?;
        let data = storage.as_ref();
        if stride < width
            || len > data.len()
            || stride_bytes % vector != 0
            || (len != 0 && data.as_ptr().addr() % vector != 0)
        {
            return None;
        }
        layout.stride = stride;
        Some(Self {
            storage,
            origin: 0,
            layout,
            component: PhantomData,
        })
    }

    /// Current logical dimensions, excluding padding.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.layout.width, self.layout.height)
    }

    /// Distance between rows in bytes.
    pub fn bytes_per_row(&self) -> usize {
        self.layout.stride * size_of::<T>()
    }

    /// Shorten the visible dimensions without moving rows.
    pub fn shrink_to(&mut self, width: usize, height: usize) -> Option<()> {
        self.layout.shrink(width, height)
    }

    /// Logical row without padding.
    pub fn row(&self, y: usize) -> Option<&[T]> {
        Some(&self.padded_row(y)?[..self.layout.width])
    }

    /// Whole row, including initialized padding.
    pub fn padded_row(&self, y: usize) -> Option<&[T]> {
        self.storage.as_ref().get(self.layout.row(y, self.origin)?)
    }

    /// Byte view of the current rows including padding.
    pub fn bytes(&self) -> &[u8] {
        let end = self.origin + self.layout.stride * self.layout.height;
        bytemuck::cast_slice(&self.storage.as_ref()[self.origin..end])
    }
}

impl<T: Pod, B: AsRef<[T]> + AsMut<[T]>> Image<T, B> {
    /// Exclusive logical row.
    pub fn row_mut(&mut self, y: usize) -> Option<&mut [T]> {
        let width = self.layout.width;
        Some(&mut self.padded_row_mut(y)?[..width])
    }

    /// Exclusive initialized row and its padding.
    pub fn padded_row_mut(&mut self, y: usize) -> Option<&mut [T]> {
        self.storage
            .as_mut()
            .get_mut(self.layout.row(y, self.origin)?)
    }

    /// Exclusive byte view of the current rows including padding.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let end = self.origin + self.layout.stride * self.layout.height;
        bytemuck::cast_slice_mut(&mut self.storage.as_mut()[self.origin..end])
    }
}

/// Three separately owned planes with the same logical dimensions.
pub struct Image3<T, B = Vec<T>>([Image<T, B>; 3]);

impl<T: Pod> Image3<T> {
    /// Allocate three equal-sized planes.
    pub fn new(width: usize, height: usize) -> Option<Self> {
        Self::new_in(width, height, Global)
    }

    /// Allocate all three planes in `alloc`. Pass a reference to share an allocator.
    pub fn new_in<A: Allocator + Clone>(
        width: usize,
        height: usize,
        alloc: A,
    ) -> Option<Image3<T, Vec<T, A>>> {
        let vector = vector_bytes();
        Some(Image3([
            Image::with_vector_bytes_in(width, height, vector, alloc.clone())?,
            Image::with_vector_bytes_in(width, height, vector, alloc.clone())?,
            Image::with_vector_bytes_in(width, height, vector, alloc)?,
        ]))
    }
}

impl<T: Pod, B: AsRef<[T]>> Image3<T, B> {
    /// Combine three equal-sized planes without moving pixel buffers.
    pub fn from_planes(planes: [Image<T, B>; 3]) -> Option<Self> {
        let [a, b, c] = &planes;
        (a.dimensions() == b.dimensions() && a.dimensions() == c.dimensions())
            .then_some(Self(planes))
    }

    /// Logical dimensions shared by the planes.
    pub fn dimensions(&self) -> (usize, usize) {
        self.0[0].dimensions()
    }

    /// Borrow a plane without allowing its dimensions to change independently.
    pub fn plane(&self, channel: usize) -> Option<&Image<T, B>> {
        self.0.get(channel)
    }

    /// Borrow a mutable logical row of the specified plane.
    pub fn row_mut(&mut self, channel: usize, y: usize) -> Option<&mut [T]>
    where
        B: AsMut<[T]>,
    {
        self.0.get_mut(channel)?.row_mut(y)
    }

    /// Shorten all planes without moving rows.
    pub fn shrink_to(&mut self, width: usize, height: usize) -> Option<()> {
        for plane in &mut self.0 {
            plane.shrink_to(width, height)?;
        }
        Some(())
    }
}

/// A logical rectangle inside an image, possibly clipped at a border.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rect {
    /// Beginning column.
    pub x: usize,
    /// Beginning row.
    pub y: usize,
    /// Number of columns.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
}

impl Rect {
    /// Clip a rectangle to absolute image ends.
    pub fn clipped(self, end_x: usize, end_y: usize) -> Self {
        Self {
            width: self.width.min(end_x.saturating_sub(self.x)),
            height: self.height.min(end_y.saturating_sub(self.y)),
            ..self
        }
    }

    /// Construct a clipped subrectangle with origin relative to this one.
    pub fn subrect(self, relative: Self) -> Self {
        let limited = relative.clipped(self.width, self.height);
        Self {
            x: self.x.saturating_add(limited.x),
            y: self.y.saturating_add(limited.y),
            ..limited
        }
    }

    /// Check the rectangle against the given logical image dimensions.
    pub fn is_inside(self, (width, height): (usize, usize)) -> bool {
        self.x.checked_add(self.width).is_some_and(|x| x <= width)
            && self.y.checked_add(self.height).is_some_and(|y| y <= height)
    }

    /// Borrow one logical row of this rectangle.
    pub fn row<T: Pod, B: AsRef<[T]>>(self, image: &Image<T, B>, y: usize) -> Option<&[T]> {
        if y >= self.height {
            return None;
        }
        image
            .row(self.y.checked_add(y)?)?
            .get(self.x..self.x.checked_add(self.width)?)
    }

    /// Borrow one exclusive logical row of this rectangle.
    pub fn row_mut<T: Pod, B: AsRef<[T]> + AsMut<[T]>>(
        self,
        image: &mut Image<T, B>,
        y: usize,
    ) -> Option<&mut [T]> {
        if y >= self.height {
            return None;
        }
        image
            .row_mut(self.y.checked_add(y)?)?
            .get_mut(self.x..self.x.checked_add(self.width)?)
    }

    /// Borrow one exclusive row of a plane within this rectangle.
    pub fn plane_row_mut<T: Pod, B: AsRef<[T]> + AsMut<[T]>>(
        self,
        image: &mut Image3<T, B>,
        channel: usize,
        y: usize,
    ) -> Option<&mut [T]> {
        self.row_mut(image.0.get_mut(channel)?, y)
    }
}

/// Mirror a coordinate at the edges, repeating the border pixel once.
pub fn mirror(coord: i64, size: usize) -> Option<usize> {
    if size == 0 {
        return None;
    }
    if let Ok(inside) = usize::try_from(coord)
        && inside < size
    {
        return Some(inside);
    }
    let n = size as i128;
    let period = 2 * n;
    let wrapped = i128::from(coord).rem_euclid(period);
    Some(if wrapped < n {
        wrapped
    } else {
        period - 1 - wrapped
    } as usize)
}

impl<T: Pod, B: AsRef<[T]>> Image<T, B> {
    /// Borrow a logical row using mirrored edge coordinates.
    pub fn mirrored_row(&self, y: i64) -> Option<&[T]> {
        self.row(mirror(y, self.layout.height)?)
    }
}
