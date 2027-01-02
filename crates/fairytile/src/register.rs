//! Single-register SIMD primitives, inlined into the calling ISA.
use crate::dispatch::backend;
/// Materialize a compile-time XOR lane map inside the caller's SIMD context.
#[inline(always)]
pub fn xor_lanes<S, V, const DISTANCE: usize>(row: V) -> V
where
    S: backend::prelude::Simd,
    V: backend::prelude::SimdBase<S>,
{
    let Some(layout) = (const { crate::LaneXor::try_new(V::LEN, DISTANCE) }) else {
        unreachable!("the selected vector width must support the lane map");
    };
    // A full reversal of eight 32-bit words crosses the 128-bit boundary.
    // Use the backend reversal primitive instead of rebuilding lanes here.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if DISTANCE == 7
        && V::LEN == 8
        && size_of::<V::Element>() == 4
        && row.token().level().as_avx512().is_some()
    {
        return row.reverse();
    }
    layout.materialize(row, |row, distance| {
        V::from_fn(row.token(), |lane| row[lane ^ distance])
    })
}

/// Compare the endpoints of each XOR pair inside the caller's SIMD context.
/// The lower endpoint receives the earlier value in the selected order.
#[inline(always)]
pub fn compare_exchange_xor<S, V, const DISTANCE: usize, const DESC: bool>(row: V) -> V
where
    S: backend::prelude::Simd,
    V: backend::prelude::SimdBase<S, Element: Ord>,
{
    use backend::prelude::{Select, SimdMask};

    let Some(lower) = (const {
        match crate::LaneXor::try_new(V::LEN, DISTANCE) {
            Some(layout) => Some(layout.pair_lower_mask()),
            None => None,
        }
    }) else {
        unreachable!("the selected vector width must support the lane map");
    };
    let peer = xor_lanes::<S, V, DISTANCE>(row);
    let mask = V::Mask::from_bitmask(row.token(), lower);
    #[cfg(target_arch = "aarch64")]
    if size_of::<V::Element>() == 8 {
        // Compare once, inverting the choice on the lower endpoint.
        // For integer keys either endpoint is identical on a tie.
        let earlier = if DESC {
            row.simd_gt(peer)
        } else {
            row.simd_lt(peer)
        };
        return (earlier ^ mask).select(peer, row);
    }
    let lo = row.min(peer);
    let hi = row.max(peer);
    if DESC {
        mask.select(hi, lo)
    } else {
        mask.select(lo, hi)
    }
}

/// Load a partial row without requiring a complete memory vector.
#[inline(always)]
pub fn load_n<S, V>(s: S, prefix: &[V::Element], padding: V::Element) -> V
where
    S: backend::prelude::Simd,
    V: backend::prelude::SimdBase<S>,
{
    V::from_fn(s, |lane| prefix.get(lane).copied().unwrap_or(padding))
}

/// Store only live elements, in constant lane order.
#[inline(always)]
pub fn store_n<S, V>(row: V, prefix: &mut [V::Element])
where
    S: backend::prelude::Simd,
    V: backend::prelude::SimdBase<S>,
{
    for lane in 0..V::LEN {
        if let Some(word) = prefix.get_mut(lane) {
            *word = row[lane];
        }
    }
}
