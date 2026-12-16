//! The pinned tutorial's Newton orbit color map (named Mandelbrot upstream).

use fearless_simd::prelude::*;

/// The mutable coordinate and color planes, all of the same length.
pub struct Planes<'a> {
    pub x: &'a mut [f32],
    pub y: &'a mut [f32],
    pub r: &'a mut [u8],
    pub g: &'a mut [u8],
    pub b: &'a mut [u8],
}

impl Planes<'_> {
    fn len(&self) -> usize {
        let len = self.x.len();
        assert_eq!(
            [self.y.len(), self.r.len(), self.g.len(), self.b.len()],
            [len; 4]
        );
        len
    }
}

/// Initializes the tutorial's coordinate convention and clears the colors.
pub fn setup(p: Planes<'_>, width: usize, height: usize, simd: bool) {
    assert_eq!(width.checked_mul(height), Some(p.len()));
    if p.x.is_empty() {
        return;
    }
    p.r.fill(0);
    p.g.fill(0);
    p.b.fill(0);
    if simd {
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || setup_simd(s, p, width, height)),
            scalar => setup_scalar(p, width, height),
        );
    } else {
        setup_scalar(p, width, height);
    }
}

// In this range ij, i, and ij - i are all exactly representable as f32.
// Each row therefore has the same x coordinates and only one y value.
#[inline(always)]
fn setup_grid(
    p: &mut Planes<'_>,
    width: usize,
    height: usize,
    first_row: impl FnOnce(&mut [f32]),
    scale_y: impl Fn(f32) -> f32,
) -> bool {
    if p.x.len().saturating_add(width / 2) > 1 << f32::MANTISSA_DIGITS {
        return false;
    }
    let (first, remaining) = p.x.split_at_mut(height);
    first_row(first);
    for row in remaining.chunks_exact_mut(height) {
        row.copy_from_slice(first);
    }
    let ymax = (height / 2) as f32;
    for (row, dest) in p.y.chunks_exact_mut(height).enumerate() {
        let j = ((row * height + width / 2) as f32) / height as f32 - ymax;
        dest.fill(scale_y(j));
    }
    true
}

fn setup_scalar(mut p: Planes<'_>, width: usize, height: usize) {
    let xmax = (width / 2) as f32;
    let ymax = (height / 2) as f32;
    if setup_grid(
        &mut p,
        width,
        height,
        |first| {
            for (col, x) in first.iter_mut().enumerate() {
                *x = 3.0 * (col as f32 - xmax) / xmax;
            }
        },
        |j| 3.0 * j / ymax,
    ) {
        return;
    }
    for (row, (xs, ys)) in
        p.x.chunks_exact_mut(height)
            .zip(p.y.chunks_exact_mut(height))
            .enumerate()
    {
        let start = row * height;
        for (col, (x, y)) in xs.iter_mut().zip(ys).enumerate() {
            let i = col as f32 - xmax;
            let j = ((start + col) as f32 - i) / height as f32 - ymax;
            *x = 3.0 * i / xmax;
            *y = 3.0 * j / ymax;
        }
    }
}

#[inline(always)]
fn setup_simd<S: Simd>(s: S, mut p: Planes<'_>, width: usize, height: usize) {
    let l = S::f32s::LEN;
    let xmax = (width / 2) as f32;
    let ymax = (height / 2) as f32;
    if setup_grid(
        &mut p,
        width,
        height,
        |first| {
            let mut tiles = first.chunks_exact_mut(l);
            let offset = S::f32s::from_fn(s, |i| i as f32);
            for (tile, out) in tiles.by_ref().enumerate() {
                let i = (offset + (tile * l) as f32) - xmax;
                (i * (3.0 / xmax)).store_slice(out);
            }
            for (i, out) in tiles.into_remainder().iter_mut().enumerate() {
                *out = (((height / l * l + i) as f32) - xmax) * (3.0 / xmax);
            }
        },
        |j| j * (3.0 / ymax),
    ) {
        return;
    }
    let mut xrow = p.x.chunks_exact_mut(l);
    let mut yrow = p.y.chunks_exact_mut(l);
    for (block, (x, y)) in xrow.by_ref().zip(yrow.by_ref()).enumerate() {
        let start = block * l;
        let ij = S::f32s::from_fn(s, |i| (start + i) as f32);
        let i = S::f32s::from_fn(s, |i| ((start + i) % height) as f32) - xmax;
        let j = (ij - i) / height as f32 - ymax;
        (i * (3.0 / xmax)).store_slice(x);
        (j * (3.0 / ymax)).store_slice(y);
    }
    let start = p.r.len() / l * l;
    for (offset, (x, y)) in xrow
        .into_remainder()
        .iter_mut()
        .zip(yrow.into_remainder())
        .enumerate()
    {
        let ij = start + offset;
        let i = (ij % height) as f32 - xmax;
        let j = (ij as f32 - i) / height as f32 - ymax;
        *x = (3.0 / xmax) * i;
        *y = (3.0 / ymax) * j;
    }
}

/// Evolves coordinates and fills the three color planes initialized by [`setup`].
pub fn compute(p: Planes<'_>, limits: [usize; 3], escape: f32, simd: bool) {
    p.len();
    assert!(limits[0] != 0 && limits[0] <= limits[1] && limits[1] <= limits[2]);
    if p.x.is_empty() {
        return;
    }
    let threshold = (10.0 * escape * escape).floor() as u8;
    let colors: Vec<_> = (0..limits[2])
        .map(|step| {
            limits.map(|limit| {
                if step < limit {
                    (255.0 * (limit as f32 - step as f32) / limit as f32).ceil() as u8
                } else {
                    0
                }
            })
        })
        .collect();
    if simd {
        fairytile::select_simd!(
            s,
            simd => s.vectorize(#[inline(always)] || compute_simd(s, p, &colors, threshold)),
            scalar => compute_scalar(p, &colors, threshold),
        );
    } else {
        compute_scalar(p, &colors, threshold);
    }
}

#[inline(always)]
fn next_scalar(x: f32, y: f32) -> (f32, f32, u8) {
    let xx = x * x;
    let yy = y * y;
    let xy = x * y;
    let norm = xx + yy;
    let a = xx - yy;
    let b = 1.0 - 2.0 * (xx * x - (3.0 * x) * yy);
    let c = (3.0 * xx) * y - yy * y;
    let d = 3.0 * (norm * norm);
    (
        (a * b - (4.0 * xy) * c) / d,
        (-2.0 * (a * c + xy * b)) / d,
        (10.0 * norm) as u8,
    )
}

#[inline(always)]
fn compute_scalar(p: Planes<'_>, colors: &[[u8; 3]], threshold: u8) {
    for ((((x, y), r), g), b) in p.x.iter_mut().zip(p.y).zip(p.r).zip(p.g).zip(p.b) {
        let (mut a, mut z) = (*x, *y);
        for &[nr, ng, nb] in colors {
            let norm;
            (a, z, norm) = next_scalar(a, z);
            if norm > threshold {
                (*r, *g, *b) = (nr, ng, nb);
                break;
            }
        }
        (*x, *y) = (a, z);
    }
}

#[inline(always)]
fn next_simd<S: Simd>(s: S, x: &mut S::f32s, y: &mut S::f32s) -> S::u32s {
    let xx = *x * *x;
    let yy = *y * *y;
    let xy = *x * *y;
    let norm = xx + yy;
    let a = xx - yy;
    let b = S::f32s::splat(s, -2.0).mul_add(S::f32s::splat(s, -3.0).mul_add(*x * yy, xx * *x), 1.0);
    let c = S::f32s::splat(s, 3.0).mul_sub(xx * *y, yy * *y);
    let d = (norm * norm) * 3.0;
    *x = a.mul_sub(b, (xy * c) * 4.0) / d;
    *y = (a.mul_add(c, xy * b) * -2.0) / d;
    (norm * 10.0).to_int_precise()
}

#[inline(always)]
fn orbit_tile<S: Simd>(s: S, p: Planes<'_>, colors: &[[u8; 3]], threshold: u8) {
    let l = S::f32s::LEN;
    let mut xs = core::array::from_fn::<_, 4, _>(
        #[inline(always)]
        |i| S::f32s::from_slice(s, &p.x[i * l..(i + 1) * l]),
    );
    let mut ys = core::array::from_fn::<_, 4, _>(
        #[inline(always)]
        |i| S::f32s::from_slice(s, &p.y[i * l..(i + 1) * l]),
    );
    let zero = S::u8s::splat(s, 0);
    let [mut r, mut g, mut b] = [zero; 3];
    let threshold = S::u8s::splat(s, threshold);
    for &[nr, ng, nb] in colors {
        macro_rules! iterate {
            ($i:literal) => {
                next_simd(s, &mut xs[$i], &mut ys[$i])
            };
        }
        let a = iterate!(0).narrow(iterate!(1));
        let z = iterate!(2).narrow(iterate!(3));
        let norm = a.narrow(z);
        let escaped = norm.simd_gt(threshold);
        let channel = if nr != 0 {
            r
        } else if ng != 0 {
            g
        } else {
            b
        };
        let newly = escaped & channel.simd_eq(zero);
        r = newly.select(S::u8s::splat(s, nr), r);
        g = newly.select(S::u8s::splat(s, ng), g);
        b = newly.select(S::u8s::splat(s, nb), b);
        if escaped.to_bitmask().count_ones() as usize == S::u8s::LEN {
            break;
        }
    }
    r.store_slice(p.r);
    g.store_slice(p.g);
    b.store_slice(p.b);
    macro_rules! save {
        ($i:literal) => {
            xs[$i].store_slice(&mut p.x[$i * l..($i + 1) * l]);
            ys[$i].store_slice(&mut p.y[$i * l..($i + 1) * l]);
        };
    }
    fairytile::unroll!(4, save!);
}

#[inline(always)]
fn compute_simd<S: Simd>(s: S, p: Planes<'_>, colors: &[[u8; 3]], threshold: u8) {
    let l = S::u8s::LEN;
    let (mut x, mut y) = (p.x.chunks_exact_mut(l), p.y.chunks_exact_mut(l));
    let (mut r, mut g, mut b) = (
        p.r.chunks_exact_mut(l),
        p.g.chunks_exact_mut(l),
        p.b.chunks_exact_mut(l),
    );
    for ((((x, y), r), g), b) in x
        .by_ref()
        .zip(y.by_ref())
        .zip(r.by_ref())
        .zip(g.by_ref())
        .zip(b.by_ref())
    {
        orbit_tile(s, Planes { x, y, r, g, b }, colors, threshold);
    }
    compute_scalar(
        Planes {
            x: x.into_remainder(),
            y: y.into_remainder(),
            r: r.into_remainder(),
            g: g.into_remainder(),
            b: b.into_remainder(),
        },
        colors,
        threshold,
    );
}

/// Converts three equal-sized color planes into packed RGB888 bytes.
pub fn rgb24(rgb: [&[u8]; 3], out: &mut [u8], simd: bool) {
    let [r, g, b] = rgb;
    assert_eq!([r.len(), r.len().saturating_mul(3)], [g.len(), out.len()]);
    assert_eq!(r.len(), b.len());
    if simd {
        fairytile::select_simd!(
            s,
            avx512 => s.vectorize(#[inline(always)] || rgb_simd(s, rgb, out)),
            avx2 => s.vectorize(#[inline(always)] || rgb_simd256(s, rgb, out)),
            portable => s.vectorize(#[inline(always)] || rgb_simd128(s, rgb, out)),
            scalar => rgb_scalar(rgb, out),
        );
    } else {
        rgb_scalar(rgb, out);
    }
}

#[inline(always)]
fn rgb_scalar([r, g, b]: [&[u8]; 3], out: &mut [u8]) {
    for (((&r, &g), &b), dest) in r.iter().zip(g).zip(b).zip(out.as_chunks_mut::<3>().0) {
        *dest = [r, g, b];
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
