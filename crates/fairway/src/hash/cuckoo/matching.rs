//! Layered matching over implicit edges from a key to its two buckets.

use super::{
    AlignedSlots, Placement,
    min_cost::{self, FREE},
};
use std::alloc::Allocator;

pub(super) fn match_keys<A: Allocator + Clone>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    bucket_width: usize,
    placement: Placement,
    alloc: A,
) -> Option<(AlignedSlots<u32, A>, usize)> {
    macro_rules! width {
        ($n:literal) => {
            match_keys_at::<$n, _>(candidates, bucket_count, bucket_width, placement, alloc)
        };
    }
    match bucket_width {
        1 => width!(1),
        2 => width!(2),
        4 => width!(4),
        8 => width!(8),
        16 => width!(16),
        32 => width!(32),
        _ => width!(0),
    }
}

fn match_keys_at<const WIDTH: usize, A: Allocator + Clone>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    bucket_width: usize,
    placement: Placement,
    alloc: A,
) -> Option<(AlignedSlots<u32, A>, usize)> {
    let bucket_width = if WIDTH == 0 { bucket_width } else { WIDTH };
    let slot_count = bucket_count.checked_mul(bucket_width)?;
    if slot_count >= FREE as usize || candidates.len() > slot_count {
        return None;
    }
    if placement == Placement::LocalSearch {
        // A label can overshoot the search cutoff through an already
        // saturated neighbor; reserve up to a bucket count of headroom.
        if WIDTH == 1 && bucket_count <= (u32::MAX / 2) as usize {
            return local_search_single(candidates, bucket_count, alloc);
        }
        let mut owners = AlignedSlots::new_in(slot_count, FREE, alloc.clone());
        let mut fill = crate::filled_in(
            0u32,
            if WIDTH == 1 { 0 } else { bucket_count },
            alloc.clone(),
        );
        let roots = greedy_misses::<WIDTH, _>(
            candidates,
            bucket_width,
            &mut owners,
            &mut fill,
            alloc.clone(),
        );
        if !roots.is_empty() {
            if WIDTH == 1 {
                local_search::<WIDTH>(
                    candidates,
                    bucket_width,
                    &roots,
                    &mut owners,
                    &mut [],
                    || 0,
                    alloc,
                )?;
            } else {
                let engine = crate::random::AesCtrEngine::deterministic();
                let mut rng = engine.stream(0);
                local_search::<WIDTH>(
                    candidates,
                    bucket_width,
                    &roots,
                    &mut owners,
                    &mut fill,
                    || rng.next_u64() as usize,
                    alloc,
                )?;
            }
        }
        return Some((owners, roots.len()));
    }
    let mut owners = AlignedSlots::new_in(slot_count, FREE, alloc.clone());
    let mut roots = if placement == Placement::HopcroftKarp {
        // Layered matching needs the unmatched keys, not the per-key
        // assignment array required by the min-cost solver.
        let mut fill = crate::filled_in(
            0u32,
            if WIDTH == 1 { 0 } else { bucket_count },
            alloc.clone(),
        );
        greedy_misses::<WIDTH, _>(
            candidates,
            bucket_width,
            &mut owners,
            &mut fill,
            alloc.clone(),
        )
    } else {
        let mut assignment = crate::filled_in(FREE, candidates.len(), alloc.clone());
        let mut fill =
            crate::filled_in(0, if WIDTH == 2 { 0 } else { bucket_count }, alloc.clone());
        let (pairs, flat) = if WIDTH == 2 {
            (owners.as_chunks_mut::<2>().0, &mut [][..])
        } else {
            (&mut [][..], &mut owners[..])
        };

        // The first pass has no assigned keys. Visit the secondary only
        // for primary misses and collect the remaining roots on that pass.
        let mut place = |key: usize, bucket: usize, assigned: &mut u32| {
            let slot = if WIDTH == 2 {
                // Greedy fills from the front and never evicts, so the
                // last occupied slot proves the whole pair is full.
                let row = &mut pairs[bucket];
                if row[1] != FREE {
                    return false;
                }
                let next = usize::from(row[0] != FREE);
                row[next] = key as u32;
                2 * bucket + next
            } else {
                let next = &mut fill[bucket];
                if *next == bucket_width {
                    return false;
                }
                let slot = bucket * bucket_width + *next;
                flat[slot] = key as u32;
                *next += 1;
                slot
            };
            *assigned = slot as u32;
            true
        };
        for (key, (&[primary, _], assigned)) in candidates.iter().zip(&mut assignment).enumerate() {
            place(key, primary as usize, assigned);
        }
        let mut roots = Vec::new_in(alloc.clone());
        for (key, (&[_, secondary], assigned)) in candidates.iter().zip(&mut assignment).enumerate()
        {
            if *assigned == FREE && !place(key, secondary as usize, assigned) {
                roots.push(key as u32);
            }
        }
        let greedy_remaining = roots.len();
        min_cost::complete(
            candidates,
            bucket_width,
            roots,
            &mut owners,
            &mut assignment,
        )?;
        return Some((owners, greedy_remaining));
    };
    let greedy_remaining = roots.len();
    let mut layer = crate::filled_in(FREE, candidates.len(), alloc.clone());
    let mut queue = Vec::new_in(alloc.clone());
    let mut path = Vec::new_in(alloc.clone());
    let mut chain = Vec::new_in(alloc);
    while !roots.is_empty() {
        layer.fill(FREE);
        queue.clear();
        queue.extend_from_slice(&roots);
        for &root in &roots {
            layer[root as usize] = 0;
        }

        // Preserve the stock BFS frontier: once a free slot is found,
        // finish the queued vertices without enqueueing further levels.
        let mut found = false;
        let mut head = 0;
        while let Some(&key) = queue.get(head) {
            head += 1;
            let depth = layer[key as usize];
            let [a, b] = candidates[key as usize].map(|bucket| bucket as usize * bucket_width);
            for (start, end) in [(a, a + bucket_width), (b, b + bucket_width)] {
                for &owner in &owners[start..end] {
                    if owner == FREE {
                        found = true;
                    } else if !found && layer[owner as usize] == FREE {
                        layer[owner as usize] = depth + 1;
                        queue.push(owner);
                    }
                }
            }
        }
        if !found {
            return None;
        }
        let before = roots.len();
        roots.retain(|&root| {
            if WIDTH == 1 {
                !augment_chain(root, candidates, &mut layer, &mut owners, &mut chain)
            } else {
                !augment::<WIDTH>(
                    root,
                    candidates,
                    bucket_width,
                    &mut layer,
                    &mut owners,
                    &mut path,
                )
            }
        });
        if roots.len() == before {
            return None;
        }
    }
    Some((owners, greedy_remaining))
}

// After a one-slot resident is displaced along a matched edge, it has
// exactly one other possible outgoing edge. Only the unmatched root forks.
fn augment_chain(
    root: u32,
    candidates: &[[u32; 2]],
    layer: &mut [u32],
    owners: &mut [u32],
    chain: &mut Vec<(u32, u32), impl Allocator>,
) -> bool {
    for first in candidates[root as usize] {
        chain.clear();
        let mut key = root;
        let mut slot = first;
        loop {
            let other = owners[slot as usize];
            if other == FREE {
                owners[slot as usize] = key;
                for &(key, outgoing) in chain.iter().rev() {
                    owners[outgoing as usize] = key;
                }
                return true;
            }
            if layer[other as usize] != layer[key as usize] + 1 {
                break;
            }
            let [a, b] = candidates[other as usize];
            chain.push((key, slot));
            key = other;
            slot = if a == slot { b } else { a };
        }
        if key != root {
            layer[key as usize] = FREE;
            for &(key, _) in &chain[1..] {
                layer[key as usize] = FREE;
            }
        }
    }
    layer[root as usize] = FREE;
    false
}

struct Frame {
    key: u32,
    edge: usize,
    parent_slot: usize,
}

fn augment<const WIDTH: usize>(
    root: u32,
    candidates: &[[u32; 2]],
    width: usize,
    layer: &mut [u32],
    owners: &mut [u32],
    path: &mut Vec<Frame, impl Allocator>,
) -> bool {
    let width = if WIDTH == 0 { width } else { WIDTH };
    path.clear();
    path.push(Frame {
        key: root,
        edge: 0,
        parent_slot: 0,
    });
    while let Some(frame) = path.last_mut() {
        let key = frame.key as usize;
        let edge = frame.edge;
        if edge == 2 * width {
            layer[key] = FREE;
            path.pop();
            continue;
        }
        let [a, b] = candidates[key];
        let (bucket, offset) = if edge < width {
            (a, edge)
        } else {
            (b, edge - width)
        };
        let slot = bucket as usize * width + offset;
        frame.edge += 1;
        let owner = owners[slot];
        let next_depth = layer[key] + 1;
        if owner == FREE {
            let mut free = slot;
            while let Some(frame) = path.pop() {
                owners[free] = frame.key;
                free = frame.parent_slot;
            }
            return true;
        }
        if layer[owner as usize] == next_depth {
            path.push(Frame {
                key: owner,
                edge: 0,
                parent_slot: slot,
            });
        }
    }
    false
}

/// Greedily fill primary buckets in key order, then revisit only primary
/// misses in the same order. LocalSearch does not need reverse assignments.
fn greedy_misses<const WIDTH: usize, A: Allocator>(
    candidates: &[[u32; 2]],
    width: usize,
    owners: &mut [u32],
    fill: &mut [u32],
    alloc: A,
) -> Vec<u32, A> {
    let mut place = |key: u32, bucket: usize| {
        if WIDTH == 1 {
            let owner = &mut owners[bucket];
            if *owner != FREE {
                return false;
            }
            *owner = key;
        } else {
            let count = &mut fill[bucket];
            if *count as usize == width {
                return false;
            }
            let slot = bucket * width + *count as usize;
            owners[slot] = key;
            *count += 1;
        }
        true
    };
    let mut misses = Vec::new_in(alloc);
    for (key, &[primary, _]) in candidates.iter().enumerate() {
        if !place(key as u32, primary as usize) {
            misses.push(key as u32);
        }
    }
    misses.retain(|&key| !place(key, candidates[key as usize][1] as usize));
    misses
}

fn local_search<const WIDTH: usize>(
    candidates: &[[u32; 2]],
    width: usize,
    roots: &[u32],
    owners: &mut [u32],
    fill: &mut [u32],
    mut next_slot: impl FnMut() -> usize,
    alloc: impl Allocator,
) -> Option<()> {
    let bucket_count = owners.len() / width;
    // A bucket acquires its first positive label only when full and
    // stays full on eviction. Reuse the cursor as width + label.
    // With width >= 2, width + 2*(bucket_count - 1) fits in the table's
    // u32 slot bound. Singletons have no cursor.
    let mut single_labels =
        crate::filled_in(0_usize, if WIDTH == 1 { bucket_count } else { 0 }, alloc);
    let max_label = bucket_count.saturating_sub(1).max(1);
    let mut moves_left = candidates.len().saturating_mul(128).saturating_add(10_000);
    for &root in roots {
        let mut key = root;
        loop {
            moves_left = moves_left.checked_sub(1)?;
            if moves_left == 0 {
                return None;
            }
            let [a, b] = candidates[key as usize].map(|x| x as usize);
            let label = |i: usize| {
                if WIDTH == 1 {
                    single_labels[i]
                } else {
                    (fill[i] as usize).saturating_sub(width)
                }
            };
            let (la, lb) = (label(a), label(b));
            let (bucket, low, high) = if la <= lb { (a, la, lb) } else { (b, lb, la) };
            if low >= max_label {
                return None;
            }
            if WIDTH == 1 {
                let resident = &mut owners[bucket];
                if *resident == FREE {
                    *resident = key;
                    break;
                }
                single_labels[bucket] = high + 1;
                // A one-slot bucket always chooses slot zero. The per-build
                // RNG does not affect choices or any externally visible state.
                core::mem::swap(resident, &mut key);
            } else {
                let occupancy = &mut fill[bucket];
                let base = bucket * width;
                if (*occupancy as usize) < width {
                    owners[base + *occupancy as usize] = key;
                    *occupancy += 1;
                    break;
                }
                *occupancy = (width + high + 1) as u32;
                let slot = next_slot() & (width - 1);
                core::mem::swap(&mut owners[base + slot], &mut key);
            }
        }
    }
    Some(())
}

#[inline(never)]
fn local_search_single<A: Allocator + Clone>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    alloc: A,
) -> Option<(AlignedSlots<u32, A>, usize)> {
    #[derive(Clone, Copy)]
    struct Bucket {
        label: u32,
        owner: u32,
    }

    let mut rows = crate::filled_in(
        Bucket {
            label: 0,
            owner: FREE,
        },
        bucket_count,
        alloc.clone(),
    );
    let mut insert = |bucket: u32, key: u32| {
        let owner = &mut rows[bucket as usize].owner;
        if *owner != FREE {
            return false;
        }
        *owner = key;
        true
    };
    let mut roots = Vec::new_in(alloc.clone());
    for (key, &[primary, _]) in candidates.iter().enumerate() {
        if !insert(primary, key as u32) {
            roots.push(key as u32);
        }
    }
    roots.retain(|&key| !insert(candidates[key as usize][1], key));
    if !roots.is_empty() {
        // Labels can overshoot max_label by at most one per bucket.
        // The caller ensures twice the bucket count fits u32.
        let max_label = (bucket_count as u32).saturating_sub(1).max(1);
        let mut moves_left = candidates.len().saturating_mul(128).saturating_add(10_000);
        for &root in &roots {
            let mut key = root;
            loop {
                moves_left = moves_left.checked_sub(1)?;
                if moves_left == 0 {
                    return None;
                }
                let [a, b] = candidates[key as usize].map(|x| x as usize);
                let (label_a, label_b) = (rows[a].label, rows[b].label);
                let (bucket, low, high) = if label_a <= label_b {
                    (a, label_a, label_b)
                } else {
                    (b, label_b, label_a)
                };
                if low >= max_label {
                    return None;
                }
                let row = &mut rows[bucket];
                if row.owner == FREE {
                    row.owner = key;
                    break;
                }
                row.label = high + 1;
                core::mem::swap(&mut row.owner, &mut key);
            }
        }
    }
    // Public aligned rows omit search-only state.
    let mut owners = AlignedSlots::new_in(bucket_count, FREE, alloc);
    for (dst, src) in owners.iter_mut().zip(rows) {
        *dst = src.owner;
    }
    Some((owners, roots.len()))
}
