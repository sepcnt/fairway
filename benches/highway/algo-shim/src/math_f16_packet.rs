//! The original f16 cases, wired to the portable SIMD packet implementation.
use core::slice;
use fairway::math::f16::packet;
use fearless_simd::{f32x4, f32x8, f32x16, prelude::*};

#[derive(Clone, Copy)]
enum Operation {
    Unary(packet::Unary),
    Binary(packet::Binary),
    SinCos,
}

#[inline(always)]
fn run<S, V>(
    token: S,
    op: Operation,
    x: &[u16],
    y: Option<&[u16]>,
    out: &mut [u16],
    cosine: Option<&mut [u16]>,
) where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let mut cosine = cosine.map(|x| x.chunks_mut(V::LEN));
    let mut rhs = y.map(|x| x.chunks(V::LEN));
    let load =
        |values: &[u16]| V::Bits::from_fn(token, |i| u32::from(*values.get(i).unwrap_or(&0)));
    for (x, out) in x.chunks(V::LEN).zip(out.chunks_mut(V::LEN)) {
        let a = load(x);
        let result = match op {
            Operation::Unary(k) => packet::unary::<S, V>(k, a),
            Operation::Binary(k) => {
                let b = rhs.as_mut().and_then(Iterator::next).expect("paired input");
                packet::binary::<S, V>(k, a, load(b))
            }
            Operation::SinCos => {
                let (s, c) = packet::sin_cos::<S, V>(a);
                let cosine = cosine
                    .as_mut()
                    .and_then(Iterator::next)
                    .expect("cosine result");
                for (i, z) in cosine.iter_mut().enumerate() {
                    *z = c[i] as u16;
                }
                s
            }
        };
        for (i, z) in out.iter_mut().enumerate() {
            *z = result[i] as u16;
        }
    }
}

fn select(
    op: Operation,
    x: &[u16],
    y: Option<&[u16]>,
    out: &mut [u16],
    cosine: Option<&mut [u16]>,
) {
    fairytile::select_simd!(
        token,
        simd => token.vectorize(#[inline(always)] || {
            if x.len() > 16 {
                run::<_, f32x16<_>>(token, op, x, y, out, cosine);
            } else if x.len() > 8 {
                run::<_, f32x8<_>>(token, op, x, y, out, cosine);
            } else {
                run::<_, f32x4<_>>(token, op, x, y, out, cosine);
            }
        }),
        scalar => {
            // The only callers are the AVX2 and AVX3_ZEN4 original fixtures.
            let _ = (op, x, y, out, cosine);
            unreachable!("original f16 SIMD fixture requires its selected target");
        },
    );
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_packet_unary(
    op: u32,
    x: *const u16,
    out: *mut u16,
    n: usize,
) {
    // SAFETY: the original fixture passes separate input and result arrays.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let out = unsafe { slice::from_raw_parts_mut(out, n) };
    select(
        Operation::Unary(packet::Unary::ALL[op as usize]),
        x,
        None,
        out,
        None,
    );
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_packet_binary(
    op: u32,
    x: *const u16,
    y: *const u16,
    out: *mut u16,
    n: usize,
) {
    // SAFETY: equal-sized, disjoint arrays supplied by the original fixture.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let y = unsafe { slice::from_raw_parts(y, n) };
    let out = unsafe { slice::from_raw_parts_mut(out, n) };
    select(
        Operation::Binary(packet::Binary::ALL[op as usize]),
        x,
        Some(y),
        out,
        None,
    );
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_packet_sincos(
    x: *const u16,
    sine: *mut u16,
    cosine: *mut u16,
    n: usize,
) {
    // SAFETY: both output arrays are disjoint from each other and from the input.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let sine = unsafe { slice::from_raw_parts_mut(sine, n) };
    let cosine = unsafe { slice::from_raw_parts_mut(cosine, n) };
    select(Operation::SinCos, x, None, sine, Some(cosine));
}
