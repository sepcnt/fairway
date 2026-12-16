//! In-place heapsort and heap-selection fallbacks from Highway's VQSort.
use core::cmp::Ordering;

pub(in crate::sort) const RECURSION_BUDGET: u32 = 50;

#[cold]
#[inline(never)]
pub(in crate::sort) fn sort_by<T>(keys: &mut [T], compare: impl Fn(&T, &T) -> Ordering) {
    make_heap(keys, &compare);
    for end in (1..keys.len()).rev() {
        keys.swap(0, end);
        sift_down(&mut keys[..end], 0, &compare);
    }
}

/// Keep the first rank + 1 values in a max heap, then move its root
/// (the selected value) to rank. The preceding prefix remains unordered.
#[cold]
#[inline(never)]
pub(in crate::sort) fn select_by<T>(
    keys: &mut [T],
    rank: usize,
    compare: impl Fn(&T, &T) -> Ordering,
) {
    let (heap, rest) = keys.split_at_mut(rank + 1);
    make_heap(heap, &compare);
    for key in rest {
        if compare(key, &heap[0]).is_lt() {
            core::mem::swap(key, &mut heap[0]);
            sift_down(heap, 0, &compare);
        }
    }
    heap.swap(0, rank);
}

#[inline]
fn make_heap<T>(heap: &mut [T], compare: &impl Fn(&T, &T) -> Ordering) {
    for root in (0..heap.len() / 2).rev() {
        sift_down(heap, root, compare);
    }
}

#[inline]
fn sift_down<T>(heap: &mut [T], mut root: usize, compare: &impl Fn(&T, &T) -> Ordering) {
    // A root has a left child precisely in this range; doubling cannot overflow.
    while root < heap.len() / 2 {
        let left = 2 * root + 1;
        let right = left + 1;
        let mut largest = root;
        if compare(&heap[largest], &heap[left]).is_lt() {
            largest = left;
        }
        if right < heap.len() && compare(&heap[largest], &heap[right]).is_lt() {
            largest = right;
        }
        if largest == root {
            break;
        }
        heap.swap(root, largest);
        root = largest;
    }
}
