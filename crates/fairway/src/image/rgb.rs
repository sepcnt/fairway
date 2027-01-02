//! Interleave planar color data without copying row padding.
use super::Image3;
use fearless_simd::prelude::*;
use std::alloc::{Allocator, Global};

/// Pack equal-length red, green and blue planes in RGB byte order.
///
/// Panics if the planes have different lengths.
///
/// ```
/// use fairway::image::rgb24;
/// assert_eq!(rgb24([&[1, 2], &[3, 4], &[5, 6]]), [1, 3, 5, 2, 4, 6]);
/// ```
pub fn rgb24(rgb: [&[u8]; 3]) -> Vec<u8> {
    rgb24_in(rgb, Global)
}

/// Pack three planes into a byte vector allocated in `alloc`.
pub fn rgb24_in<A: Allocator>(rgb: [&[u8]; 3], alloc: A) -> Vec<u8, A> {
    let mut bytes = crate::filled_in(0, byte_len(rgb), alloc);
    interleave(rgb, &mut bytes);
    bytes
}

/// Like [`rgb24`], but borrow the written prefix of an existing buffer.
/// The bytes after that prefix are unchanged.
///
/// Panics if plane lengths differ or the output is too short.
#[inline]
pub fn rgb24_into<'a>(rgb: [&[u8]; 3], out: &'a mut [u8]) -> &'a mut [u8] {
    let out = &mut out[..byte_len(rgb)];
    interleave(rgb, out);
    out
}

/// Pack RGB bytes with scalar expressions, using the same layout and
/// length requirements as [`rgb24_into`].
#[inline]
pub fn rgb24_scalar_into<'a>(rgb: [&[u8]; 3], out: &'a mut [u8]) -> &'a mut [u8] {
    let out = &mut out[..byte_len(rgb)];
    // As in the tutorial's scalar loop, use ordinary byte stores. Let the
    // compiler auto-vectorize them for the same target as the SIMD kernel.
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || rgb_scalar(rgb, out)),
        scalar => rgb_scalar(rgb, out),
    );
    out
}

#[inline]
fn byte_len([r, g, b]: [&[u8]; 3]) -> usize {
    assert_eq!([g.len(), b.len()], [r.len(); 2], "RGB plane lengths differ");
    r.len().checked_mul(3).expect("RGB byte length overflow")
}

impl<B: AsRef<[u8]>> Image3<u8, B> {
    /// Pack the logical pixels in row-major RGB order, omitting all padding.
    pub fn to_rgb24(&self) -> Vec<u8> {
        self.to_rgb24_in(Global)
    }

    /// Like [`Self::to_rgb24`], allocating the packed result in `alloc`.
    pub fn to_rgb24_in<A: Allocator>(&self, alloc: A) -> Vec<u8, A> {
        let (w, h) = self.dimensions();
        let mut out = crate::filled_in(
            0,
            (w * h).checked_mul(3).expect("RGB byte length overflow"),
            alloc,
        );
        if !out.is_empty() {
            let [r, g, b] = self
                .0
                .each_ref()
                .map(|plane| plane.bytes().chunks_exact(plane.bytes_per_row()));
            for (((r, g), b), row) in r.zip(g).zip(b).zip(out.chunks_exact_mut(w * 3)) {
                interleave([&r[..w], &g[..w], &b[..w]], row);
            }
        }
        out
    }
}

#[inline]
fn interleave(rgb: [&[u8]; 3], out: &mut [u8]) {
    fairytile::select_simd!(
        s,
        avx512 => s.vectorize(#[inline(always)] || rgb_simd(s, rgb, out)),
        avx2 => s.vectorize(#[inline(always)] || rgb_simd256(s, rgb, out)),
        neon => s.vectorize(#[inline(always)] || rgb_scalar(rgb, out)),
        portable => s.vectorize(#[inline(always)] || rgb_simd128(s, rgb, out)),
        scalar => rgb_scalar(rgb, out),
    );
}

#[inline(always)]
fn rgb_scalar([r, g, b]: [&[u8]; 3], out: &mut [u8]) {
    // Independent stores let LLVM lower the three byte streams to ST3.
    for (((&r, &g), &b), [red, green, blue]) in
        r.iter().zip(g).zip(b).zip(out.as_chunks_mut::<3>().0)
    {
        *red = r;
        *green = g;
        *blue = b;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn rgb_simd<S: Simd>(s: S, [r, g, b]: [&[u8]; 3], out: &mut [u8]) {
    let l = S::u8s::LEN;
    let (mut r, mut g, mut b) = (r.chunks_exact(l), g.chunks_exact(l), b.chunks_exact(l));
    let mut out = out.chunks_exact_mut(3 * l);
    let controls = core::array::from_fn::<_, 3, _>(
        #[inline(always)]
        |block| {
            let rg = S::u8s::from_fn(s, |i| {
                let j = block * l + i;
                (j / 3 + usize::from(j % 3 == 1) * l) as u8
            });
            let blue = S::u8s::from_fn(s, |i| ((block * l + i) / 3) as u8);
            let selected = S::u8s::from_fn(s, |i| u8::from((block * l + i) % 3 == 2))
                .simd_eq(S::u8s::splat(s, 1));
            (rg, blue, selected)
        },
    );
    for (((r, g), b), out) in r.by_ref().zip(g.by_ref()).zip(b.by_ref()).zip(out.by_ref()) {
        let r = S::u8s::from_slice(s, r);
        let g = S::u8s::from_slice(s, g);
        let b = S::u8s::from_slice(s, b);
        macro_rules! store {
            ($i:literal) => {
                let (rg, blue, mask) = controls[$i];
                mask.select(b.swizzle_dyn(blue), r.concat_swizzle_dyn(g, rg))
                    .store_slice(&mut out[$i * l..($i + 1) * l]);
            };
        }
        fairytile::unroll!(3, store!);
    }
    rgb_scalar(
        [r.remainder(), g.remainder(), b.remainder()],
        out.into_remainder(),
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
const fn rgb_control(block: usize, channel: usize) -> [u8; 16] {
    let mut result = [255; 16];
    let mut i = 0;
    while i < 16 {
        let index = block * 16 + i;
        if index % 3 == channel {
            result[i] = (index / 3) as u8;
        }
        i += 1;
    }
    result
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "wasm32"))]
#[inline(always)]
fn rgb_simd128<S: Simd>(s: S, [r, g, b]: [&[u8]; 3], out: &mut [u8]) {
    use fearless_simd::u8x16;
    let (r, rr) = r.as_chunks::<16>();
    let (g, gr) = g.as_chunks::<16>();
    let (b, br) = b.as_chunks::<16>();
    let (out, rest) = out.as_chunks_mut::<48>();
    for (((r, g), b), out) in r.iter().zip(g).zip(b).zip(out) {
        let r = u8x16::load_array_ref(s, r);
        let g = u8x16::load_array_ref(s, g);
        let b = u8x16::load_array_ref(s, b);
        macro_rules! store {
            ($i:literal) => {
                let a = r.swizzle_dyn_precise(rgb_control($i, 0));
                let b0 = g.swizzle_dyn_precise(rgb_control($i, 1));
                let c = b.swizzle_dyn_precise(rgb_control($i, 2));
                (a | b0 | c).store_slice(&mut out[$i * 16..($i + 1) * 16]);
            };
        }
        fairytile::unroll!(3, store!);
    }
    rgb_scalar([rr, gr, br], rest);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn rgb_simd256(s: fearless_simd::Avx2, [r, g, b]: [&[u8]; 3], out: &mut [u8]) {
    use fearless_simd::u8x32;
    let (r, rr) = r.as_chunks::<32>();
    let (g, gr) = g.as_chunks::<32>();
    let (b, br) = b.as_chunks::<32>();
    let (out, rest) = out.as_chunks_mut::<96>();
    for (((r, g), b), out) in r.iter().zip(g).zip(b).zip(out) {
        let r = u8x32::load_array_ref(s, r);
        let g = u8x32::load_array_ref(s, g);
        let b = u8x32::load_array_ref(s, b);
        macro_rules! pack {
            ($i:literal) => {{
                // AVX2 PSHUFB zeros controls with a set high bit. The
                // same three masks interleave each independent 128-bit lane.
                let a = r
                    .swizzle_dyn_within_blocks(u8x32::block_splat(rgb_control($i, 0).simd_into(s)));
                let c = g
                    .swizzle_dyn_within_blocks(u8x32::block_splat(rgb_control($i, 1).simd_into(s)));
                let d = b
                    .swizzle_dyn_within_blocks(u8x32::block_splat(rgb_control($i, 2).simd_into(s)));
                (a | c | d).split()
            }};
        }
        let (a0, a1) = pack!(0);
        let (b0, b1) = pack!(1);
        let (c0, c1) = pack!(2);
        a0.combine(b0).store_slice(&mut out[..32]);
        c0.combine(a1).store_slice(&mut out[32..64]);
        b1.combine(c1).store_slice(&mut out[64..]);
    }
    rgb_simd128(s, [rr, gr, br], rest);
}
