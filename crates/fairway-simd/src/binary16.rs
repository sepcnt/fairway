//! Lossless binary16 expansion and ties-to-even rounding on f32 packets.
use fearless_simd::prelude::*;

/// Convert an IEEE binary16 encoding in each u32 lane to f32 exactly.
#[inline(always)]
pub fn widen_f16<S, V>(bits: V::Bits) -> V
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let mag = bits & 0x7fff;
    let payload = mag << 13;
    let normal = V::from_bits(payload + 0x3800_0000);
    // The f32 spacing at 0.5 is exactly the f16 subnormal spacing.
    let subnormal = V::from_bits(mag + 0x3f00_0000) - 0.5;
    let special = V::from_bits(payload + 0x7000_0000);
    let finite = mag.simd_lt(0x0400).select(subnormal, normal);
    let value = mag.simd_lt(0x7c00).select(finite, special);
    let sign = (bits & 0x8000) << 16;
    V::from_bits(value.to_bits() | sign)
}

#[inline(always)]
fn bits_select<S, V>(mask: V::Mask, yes: V::Bits, no: V::Bits) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    mask.select(V::from_bits(yes), V::from_bits(no)).to_bits()
}

/// Round f32 lanes to binary16, ties to even, including underflow and overflow.
#[inline(always)]
pub fn round_f16<S, V>(value: V) -> V::Bits
where
    S: Simd,
    V: SimdFloat<S, Element = f32>,
{
    let token = value.token();
    let sign = (value.to_bits() >> 16) & 0x8000;
    let x = value.abs();
    let bits = x.to_bits();
    let nearest = (bits + (((bits >> 13) & 1) + 0x0fff) - 0x3800_0000) >> 13;
    let small = x.min(V::splat(token, f32::from_bits(0x3880_0000))) * 16777216.0;
    let sub = (small.round_ties_even() + 8388608.0).to_bits() & 0x007f_ffff;
    let finite = bits_select::<S, V>(bits.simd_lt(0x3880_0000), sub, nearest);
    let inf = V::Bits::splat(token, 0x7c00);
    let nan = ((bits >> 13) & 0x03ff) | 0x7e00;
    let special = bits_select::<S, V>(x.is_nan(), nan, inf);
    let unsigned = bits_select::<S, V>(bits.simd_lt(0x477f_f000), finite, special);
    sign | unsigned
}
