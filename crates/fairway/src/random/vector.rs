use fearless_simd::prelude::*;

#[inline(always)]
fn next<S: Simd, V: SimdInt<S, Element = u64>>(state: &mut [V; 4]) -> V {
    let [a, b, c, d] = *state;
    let sum = a + d;
    let value = ((sum << 23) | (sum >> 41)) + a;
    let c = c ^ a;
    let d = d ^ b;
    *state = [a ^ d, b ^ c, c ^ (b << 17), (d << 45) | (d >> 19)];
    value
}

#[inline(always)]
pub(super) fn fill<S, V, W, const N: usize>(
    s: S,
    state: &mut [[u64; N]; 4],
    output: &mut [W::Element],
    convert: impl Fn(V) -> W,
) where
    S: Simd,
    V: SimdInt<S, Element = u64>,
    W: SimdBase<S>,
{
    let mut rows = (*state).map(|row| V::from_slice(s, &row));
    let (blocks, tail) = output.as_chunks_mut::<N>();
    for block in blocks {
        convert(next(&mut rows)).store_slice(block);
    }

    if !tail.is_empty() {
        let last = convert(next(&mut rows));
        tail.copy_from_slice(&last.as_slice()[..tail.len()]);
    }

    for (dest, row) in state.iter_mut().zip(rows) {
        row.store_slice(dest);
    }
}
