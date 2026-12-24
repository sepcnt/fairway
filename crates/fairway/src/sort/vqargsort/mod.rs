//! Highway vqargsort: Ties selects the arbitrary or original-order variant.
#[cfg(target_pointer_width = "64")]
pub(super) mod pack_keys;
pub(super) mod wide;
pub(super) mod counted {
    use super::Order;

    pub(in crate::sort) fn i32(keys: &[i32], indices: &mut [usize], order: Order) -> bool {
        let Some(&first) = keys.first() else {
            return false;
        };
        let bits = |key: i32| u64::from(key as u32);
        by_byte(keys, indices, order, bits(first) & !255, bits, |_, _| true)
    }

    macro_rules! integral_float {
        ($t:ident, $mantissa:literal) => {
            pub(in crate::sort) fn $t(keys: &[$t], indices: &mut [usize], order: Order) -> bool {
                let Some(&first) = keys.first() else {
                    return false;
                };
                // At 2^mantissa, neighboring floats are exactly one apart.
                // Translate the first key's aligned integer window there.
                const BIAS: $t = (1u64 << $mantissa) as $t;
                let shift = BIAS - ((first as i32) & !255) as $t;
                by_byte(
                    keys,
                    indices,
                    order,
                    u64::from(BIAS.to_bits()),
                    |key| u64::from((key + shift).to_bits()),
                    // Reject rounding, nonfinite keys, and a mixed window
                    // before emitting any index. Both zeros compare equal.
                    |key, bits| $t::from_bits(bits as _) - shift == key,
                )
            }
        };
    }
    integral_float!(f32, 23);
    integral_float!(f64, 52);

    fn by_byte<T: Copy>(
        keys: &[T],
        indices: &mut [usize],
        order: Order,
        prefix: u64,
        bits: impl Fn(T) -> u64,
        exact: impl Fn(T, u64) -> bool,
    ) -> bool {
        let (rows, tail) = keys.as_chunks::<4>();
        let Some((&first, rows)) = rows.split_first() else {
            return false;
        };
        let fits = |[k0, k1, k2, k3]: [T; 4], [a, b, c, d]: [u64; 4]| {
            (((a ^ prefix) | (b ^ prefix) | (c ^ prefix) | (d ^ prefix)) & !255 == 0)
                & exact(k0, a)
                & exact(k1, b)
                & exact(k2, c)
                & exact(k3, d)
        };
        let row = first.map(&bits);
        if !fits(first, row) {
            return false;
        }
        let mut counts = [[0usize; 256]; 4];
        let add = |counts: &mut [[usize; 256]; 4], [a, b, c, d]: [u64; 4]| {
            counts[0][usize::from(a as u8)] += 1;
            counts[1][usize::from(b as u8)] += 1;
            counts[2][usize::from(c as u8)] += 1;
            counts[3][usize::from(d as u8)] += 1;
        };
        add(&mut counts, row);
        for &row in rows {
            let words = row.map(&bits);
            if !fits(row, words) {
                return false;
            }
            add(&mut counts, words);
        }
        for &key in tail {
            let word = bits(key);
            if word & !255 != prefix || !exact(key, word) {
                return false;
            }
            counts[0][usize::from(word as u8)] += 1;
        }

        // The whole domain is now proved. Appending in input order keeps
        // ties stable regardless of the bucket traversal direction.
        let mut start = 0;
        for rank in 0..256 {
            let bucket = if order == Order::Descending {
                255 - rank
            } else {
                rank
            };
            let n = counts[0][bucket] + counts[1][bucket] + counts[2][bucket] + counts[3][bucket];
            counts[0][bucket] = start;
            start += n;
        }
        let offsets = &mut counts[0];
        for (source, &key) in keys.iter().enumerate() {
            let next = &mut offsets[usize::from(bits(key) as u8)];
            indices[*next] = source;
            *next += 1;
        }
        true
    }
}
use super::{
    IndexKey, IndexOp, Order, Ties,
    vqsort::{select_impl, sort_impl},
};
use core::cmp::Ordering;
fn index_cmp<T: IndexKey>(
    keys: &[T],
    order: Order,
    ties: Ties,
) -> impl Fn(usize, usize) -> Ordering + '_ {
    move |a, b| {
        let ord = T::compare(keys[a], keys[b], order);
        if ties == Ties::OriginalOrder {
            ord.then_with(|| a.cmp(&b))
        } else {
            ord
        }
    }
}

/// Write an ordered permutation into the caller's index buffer without
/// mutating keys. A larger buffer's suffix is left untouched.
pub fn arg_sort<T: IndexKey>(keys: &[T], indices: &mut [usize], order: Order, ties: Ties) {
    order_indices(keys, indices, None, order, ties, IndexOp::Sort);
}

/// Write an ordered index permutation, optionally using initialized,
/// caller-owned 128-bit scratch (one word per key). Insufficient scratch
/// falls back to the allocation-free ordinary interface.
pub fn arg_sort_with_scratch<T: IndexKey>(
    keys: &[T],
    indices: &mut [usize],
    scratch: &mut [u128],
    order: Order,
    ties: Ties,
) {
    order_indices_with_scratch(keys, indices, scratch, order, ties, IndexOp::Sort);
}

/// Order indices using initialized caller scratch where the key type supports
/// it. Return the selected index for `IndexOp::Select`; the other modes
/// return None. Insufficient scratch falls back without allocating.
pub fn order_indices_with_scratch<T: IndexKey>(
    keys: &[T],
    indices: &mut [usize],
    scratch: &mut [u128],
    order: Order,
    ties: Ties,
    op: IndexOp,
) -> Option<usize> {
    order_indices(keys, indices, Some(scratch), order, ties, op)
}

/// Partial index sort; the untouched suffix of the permutation is unordered.
pub fn arg_partial_sort<T: IndexKey>(
    keys: &[T],
    indices: &mut [usize],
    k: usize,
    order: Order,
    ties: Ties,
) {
    order_indices(keys, indices, None, order, ties, IndexOp::Partial(k));
}

/// Return the original index at rank `k` and partition the index permutation.
pub fn arg_select<T: IndexKey>(
    keys: &[T],
    indices: &mut [usize],
    k: usize,
    order: Order,
    ties: Ties,
) -> usize {
    order_indices(keys, indices, None, order, ties, IndexOp::Select(k)).expect("selected index")
}

fn order_indices<T: IndexKey>(
    keys: &[T],
    indices: &mut [usize],
    scratch: Option<&mut [u128]>,
    order: Order,
    ties: Ties,
    op: IndexOp,
) -> Option<usize> {
    let n = keys.len();
    match op {
        IndexOp::Partial(k) => assert!(k <= n, "prefix exceeds input length"),
        IndexOp::Select(k) => assert!(k < n, "rank exceeds input length"),
        IndexOp::Sort => {}
    }
    let (indices, _) = indices
        .split_at_mut_checked(n)
        .expect("output is smaller than the input");
    if matches!(op, IndexOp::Sort) && n >= 16_384 && T::counted_order(keys, indices, order) {
        return None;
    }
    if !matches!(op, IndexOp::Partial(0))
        && (scratch
            .and_then(|scratch| scratch.get_mut(..n))
            .is_some_and(|scratch| T::packed_wide_order(keys, indices, scratch, order, ties, op))
            || T::packed_order(keys, indices, order, ties, op))
    {
        return match op {
            IndexOp::Select(k) => Some(indices[k]),
            _ => None,
        };
    }
    for (i, index) in indices.iter_mut().enumerate() {
        *index = i;
    }
    let cmp = index_cmp(keys, order, ties);
    match op {
        IndexOp::Partial(0) => {}
        IndexOp::Partial(k) => {
            if k < n {
                select_impl(indices, k, &cmp, |_, _| None);
            }
            sort_impl(&mut indices[..k], cmp, |_| false, |_, _| None);
        }
        IndexOp::Select(k) => return Some(select_impl(indices, k, cmp, |_, _| None)),
        IndexOp::Sort => sort_impl(indices, cmp, |_| false, |_, _| None),
    }
    None
}
