//! Highway's six cache-line draws, lane-wise medians of three and tie-aware
//! rank choice. The random state persists across sorts on each thread.

use core::cell::Cell;
use fearless_simd::prelude::*;

use crate::sort::traits::KeyLane;

#[derive(Clone, Copy)]
pub(in crate::sort) struct State([u64; 3]);

std::thread_local! {
    static STATE: Cell<State> = const { Cell::new(State([
        0xaec4_9ef0_b7ce_7075,
        0xd598_31ca_265e_35da,
        0xaf26_f0e6_27d6_c133,
    ])) };
}

impl State {
    pub(in crate::sort) fn load() -> Self {
        STATE.get()
    }

    pub(in crate::sort) fn save(self) {
        STATE.set(self);
    }

    #[inline]
    pub(in crate::sort) fn next(&mut self) -> u64 {
        let [a, b, counter] = self.0;
        let next_counter = counter.wrapping_add(1);
        let output = a ^ next_counter;
        self.0 = [
            b.wrapping_add(b << 3) ^ (b >> 11),
            b.rotate_left(24).wrapping_add(output),
            next_counter,
        ];
        output
    }
}

/// Highway forms six 32-bit draws from three PRNG words.
#[inline(always)]
pub(in crate::sort) fn draw_samples<const CHUNK: usize>(
    chunks: usize,
    state: &mut State,
) -> [usize; 6] {
    let available = chunks.min(u32::MAX as usize) as u64;
    let mut offsets = [0; 6];
    for pair in offsets.as_chunks_mut::<2>().0 {
        let bits = state.next();
        pair[0] = (((bits & u32::MAX as u64) * available) >> 32) as usize * CHUNK;
        pair[1] = (((bits >> 32) * available) >> 32) as usize * CHUNK;
    }
    offsets
}

pub(in crate::sort) enum Pivot<T> {
    Done,
    Normal(T),
    First(T),
    BeforeLast(T),
}

#[inline(always)]
fn first_other<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    s: S,
    keys: &[V::Element],
    value: V::Element,
) -> Option<usize> {
    let pivot = V::splat(s, value);
    let mut chunks = keys.chunks_exact(V::LEN);
    for (i, block) in chunks.by_ref().enumerate() {
        let bits = V::from_slice(s, block).simd_ne(pivot).to_bitmask();
        if bits != 0 {
            return Some(i * V::LEN + bits.trailing_zeros() as usize);
        }
    }
    let tail = chunks.remainder();
    tail.iter()
        .position(|&word| word != value)
        .map(|i| keys.len() - tail.len() + i)
}

// Scan four packets per reduction. Return the length of the known
// equal prefix so the two-value pass can start at the first change.
#[inline(always)]
fn first_other_banked<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    s: S,
    keys: &[V::Element],
    value: V::Element,
) -> Option<usize> {
    let pivot = V::splat(s, value);
    let mut banks = keys.chunks_exact(4 * V::LEN);
    for (i, bank) in banks.by_ref().enumerate() {
        let matched = |i| {
            let start = i * V::LEN;
            V::from_slice(s, &bank[start..start + V::LEN]).simd_eq(pivot)
        };
        if !(matched(0) & matched(1) & matched(2) & matched(3)).all_true() {
            return first_other::<S, V>(s, bank, value).map(|j| i * 4 * V::LEN + j);
        }
    }
    let tail = banks.remainder();
    first_other::<S, V>(s, tail, value).map(|j| keys.len() - tail.len() + j)
}

/// Return the third value if found, otherwise finish two-value sorting.
#[inline(always)]
fn two_value_fill<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
    mut left: V::Element,
    mut right: V::Element,
    prefix: usize,
) -> Option<V::Element> {
    let swap = if DESC { left < right } else { left > right };
    if swap {
        core::mem::swap(&mut left, &mut right);
    }
    let a = V::splat(s, left);
    let b = V::splat(s, right);
    let mut count = if swap { 0 } else { prefix };
    let chunks = keys[prefix..].chunks_exact(V::LEN);
    let tail = chunks.remainder();
    let all = u64::MAX >> (64 - V::LEN);
    for block in chunks {
        let v = V::from_slice(s, block);
        let is_a = v.simd_eq(a);
        let either = (is_a | v.simd_eq(b)).to_bitmask();
        if either != all {
            return Some(block[(!either).trailing_zeros() as usize]);
        }
        count += is_a.to_bitmask().count_ones() as usize;
    }
    for &word in tail {
        if word == left {
            count += 1;
        } else if word != right {
            return Some(word);
        }
    }
    // Only overwrite the part of the known prefix that changes sides.
    if swap {
        keys[..count].fill(left);
        keys[prefix.max(count)..].fill(right);
    } else {
        keys[prefix..count].fill(left);
        keys[count..].fill(right);
    }
    None
}

#[inline(always)]
fn equal_sample_pivot<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
    common: V::Element,
) -> Pivot<V::Element> {
    let Some(prefix) = first_other_banked::<S, V>(s, keys, common) else {
        return Pivot::Done;
    };
    let second = keys[prefix];
    let Some(third) = two_value_fill::<S, V, DESC>(s, keys, common, second, prefix) else {
        return Pivot::Done;
    };

    let before = |word| if DESC { word > common } else { word < common };
    let has_before = before(second) || before(third);
    let has_after = !before(second) || !before(third);
    if has_before && has_after {
        return Pivot::Normal(common);
    }

    let pivot = V::splat(s, common);
    let desired = |v: V| {
        if DESC == has_before {
            v.simd_lt(pivot)
        } else {
            v.simd_gt(pivot)
        }
    };
    let chunks = keys[prefix..].chunks_exact(V::LEN);
    let tail = chunks.remainder();
    let found = chunks
        .into_iter()
        .any(|block| desired(V::from_slice(s, block)).to_bitmask() != 0)
        || tail
            .iter()
            .copied()
            .any(|word| word != common && before(word) != has_before);
    if found {
        Pivot::Normal(common)
    } else if has_before {
        // A known smaller-in-order key proves a predecessor exists.
        Pivot::BeforeLast(common.predecessor::<DESC, 0>().unwrap())
    } else {
        Pivot::First(common)
    }
}

#[inline(always)]
pub(in crate::sort) fn choose_pivot<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    const CHUNK: usize,
    const GROUP: u32,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
    state: &mut State,
    rank: Option<usize>,
) -> Pivot<V::Element> {
    let mut space = [V::Element::MIN; 32];
    let values = &mut space[..2 * CHUNK];
    sample::<S, V, CHUNK>(s, keys, state, values, core::convert::identity);

    // Match the original ungrouped equal-sample lane fast path.
    // Grouped keys can compare equal without being interchangeable.
    let replaceable = GROUP == 0;
    if replaceable && first_other::<S, V>(s, values, values[0]).is_none() {
        return equal_sample_pivot::<S, V, DESC>(s, keys, values[0]);
    }
    crate::sort::sorting_networks::sort::<S, V, DESC>(s, values);
    if replaceable
        && values[2 * CHUNK - 1].predecessor::<DESC, 0>() == Some(values[0])
        && two_value_fill::<S, V, DESC>(s, keys, values[0], values[2 * CHUNK - 1], 0).is_none()
    {
        return Pivot::Done;
    }
    Pivot::Normal(sample_cut::<_, GROUP>(values, keys.len(), rank))
}

#[inline(always)]
pub(in crate::sort) fn sample<S: Simd, V: SimdBase<S, Element: KeyLane>, const CHUNK: usize>(
    s: S,
    keys: &[V::Element],
    state: &mut State,
    values: &mut [V::Element],
    project: impl Fn(V) -> V,
) {
    use fairytile::network::{KeyLanes, NetworkLanes};

    let misalignment = ((keys.as_ptr() as usize) / size_of::<V::Element>()) & (CHUNK - 1);
    let aligned = &keys[(CHUNK - misalignment) & (CHUNK - 1)..];
    let offsets = draw_samples::<CHUNK>(aligned.len() / CHUNK, state);

    for (dst, group) in values
        .as_chunks_mut::<CHUNK>()
        .0
        .iter_mut()
        .zip(offsets.as_chunks::<3>().0)
    {
        for i in (0..CHUNK).step_by(V::LEN) {
            let a = project(V::from_slice(s, &aligned[group[0] + i..][..V::LEN]));
            let b = project(V::from_slice(s, &aligned[group[1] + i..][..V::LEN]));
            let c = project(V::from_slice(s, &aligned[group[2] + i..][..V::LEN]));
            // Share the first comparison; single-result exchanges lower
            // to min/max on targets with native instructions for the key.
            let (lo, hi) = KeyLanes::<S, false>::sort2(a, b);
            let (mid, _) = KeyLanes::<S, false>::sort2(c, hi);
            let (_, median) = KeyLanes::<S, false>::sort2(lo, mid);
            median.store_slice(&mut dst[i..][..V::LEN]);
        }
    }
}

#[inline(always)]
pub(in crate::sort) fn sample_cut<T: KeyLane, const GROUP: u32>(
    values: &[T],
    len: usize,
    rank: Option<usize>,
) -> T {
    // A selection keeps just one side. Aim at the local rank instead
    // of repeatedly bisecting ranges when the target is close to an edge.
    // Leave one sample on each side of the cut for the tie-aware choice.
    let cut = match rank {
        Some(k) => 1 + k / len.div_ceil(values.len() - 1),
        None => values.len() / 2,
    };
    let middle = values[cut];
    let Some(previous) = values[..cut]
        .iter()
        .rposition(|&x| !x.same_rank::<GROUP>(middle))
    else {
        return values[0];
    };
    let Some(next) = values[cut + 1..]
        .iter()
        .position(|&x| !x.same_rank::<GROUP>(middle))
    else {
        return values[previous];
    };
    if next + 1 < cut - previous {
        middle
    } else {
        values[previous]
    }
}
