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
) -> Option<V::Element> {
    let pivot = V::splat(s, value);
    let chunks = keys.chunks_exact(V::LEN);
    let tail = chunks.remainder();
    for block in chunks {
        let bits = V::from_slice(s, block).simd_ne(pivot).to_bitmask();
        if bits != 0 {
            return Some(block[bits.trailing_zeros() as usize]);
        }
    }
    tail.iter().copied().find(|&word| word != value)
}

// Only the whole-range equality probe uses banks. Keep the first packet
// cheap, then test four masks together for long equal stretches.
#[inline(always)]
fn first_other_banked<S: Simd, V: SimdBase<S, Element: KeyLane>>(
    s: S,
    keys: &[V::Element],
    value: V::Element,
) -> Option<V::Element> {
    let (head, keys) = keys.split_at(V::LEN);
    if let Some(other) = first_other::<S, V>(s, head, value) {
        return Some(other);
    }
    let pivot = V::splat(s, value);
    let mut banks = keys.chunks_exact(4 * V::LEN);
    for bank in &mut banks {
        let matched = |i| {
            let start = i * V::LEN;
            V::from_slice(s, &bank[start..start + V::LEN]).simd_eq(pivot)
        };
        if !(matched(0) & matched(1) & matched(2) & matched(3)).all_true() {
            // Find the same first mismatch as the original linear probe.
            return first_other::<S, V>(s, bank, value);
        }
    }
    first_other::<S, V>(s, banks.remainder(), value)
}

/// Return the third value if found, otherwise finish two-value sorting.
#[inline(always)]
fn two_value_fill<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
    mut left: V::Element,
    mut right: V::Element,
) -> Option<V::Element> {
    if if DESC { left < right } else { left > right } {
        core::mem::swap(&mut left, &mut right);
    }
    let a = V::splat(s, left);
    let b = V::splat(s, right);
    let mut count = 0;
    let chunks = keys.chunks_exact(V::LEN);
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
    let (a, b) = keys.split_at_mut(count);
    a.fill(left);
    b.fill(right);
    None
}

#[inline(always)]
fn equal_sample_pivot<S: Simd, V: SimdBase<S, Element: KeyLane>, const DESC: bool>(
    s: S,
    keys: &mut [V::Element],
    common: V::Element,
) -> Pivot<V::Element> {
    let other = if cfg!(any(target_arch = "x86", target_arch = "x86_64"))
        && V::LEN == 8
        && size_of::<V::Element>() == 4
    {
        first_other_banked::<S, V>(s, keys, common)
    } else {
        first_other::<S, V>(s, keys, common)
    };
    let Some(second) = other else {
        return Pivot::Done;
    };
    let Some(third) = two_value_fill::<S, V, DESC>(s, keys, common, second) else {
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
    let chunks = keys.chunks_exact(V::LEN);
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
) -> Pivot<V::Element> {
    let misalignment = ((keys.as_ptr() as usize) / size_of::<V::Element>()) & (CHUNK - 1);
    let aligned = &keys[(CHUNK - misalignment) & (CHUNK - 1)..];
    let offsets = draw_samples::<CHUNK>(aligned.len() / CHUNK, state);

    let mut space = [V::Element::MIN; 32];
    let values = &mut space[..2 * CHUNK];
    for (dst, group) in values
        .as_chunks_mut::<CHUNK>()
        .0
        .iter_mut()
        .zip(offsets.as_chunks::<3>().0)
    {
        for i in (0..CHUNK).step_by(V::LEN) {
            let a = V::from_slice(s, &aligned[group[0] + i..][..V::LEN]);
            let b = V::from_slice(s, &aligned[group[1] + i..][..V::LEN]);
            let c = V::from_slice(s, &aligned[group[2] + i..][..V::LEN]);
            a.min(b)
                .max(c.min(a.max(b)))
                .store_slice(&mut dst[i..][..V::LEN]);
        }
    }

    // Match the original ungrouped equal-sample lane fast path.
    // Grouped keys can compare equal without being interchangeable.
    let replaceable = GROUP == 0;
    if replaceable && first_other::<S, V>(s, values, values[0]).is_none() {
        return equal_sample_pivot::<S, V, DESC>(s, keys, values[0]);
    }
    crate::sort::sorting_networks::sort::<S, V, DESC>(s, values);
    if replaceable
        && values[2 * CHUNK - 1].predecessor::<DESC, 0>() == Some(values[0])
        && two_value_fill::<S, V, DESC>(s, keys, values[0], values[2 * CHUNK - 1]).is_none()
    {
        return Pivot::Done;
    }
    let middle = values[CHUNK];
    let Some(previous) = values[..CHUNK]
        .iter()
        .rposition(|&x| !x.same_rank::<GROUP>(middle))
    else {
        return Pivot::Normal(values[0]);
    };
    let Some(next) = values[CHUNK + 1..]
        .iter()
        .position(|&x| !x.same_rank::<GROUP>(middle))
    else {
        return Pivot::Normal(values[previous]);
    };
    Pivot::Normal(if next + 1 < CHUNK - previous {
        middle
    } else {
        values[previous]
    })
}
