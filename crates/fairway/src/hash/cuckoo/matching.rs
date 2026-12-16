//! Layered matching over implicit edges from a key to its two buckets.

use super::{
    AlignedSlots, Placement,
    min_cost::{self, FREE},
};

pub(super) fn match_keys(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    bucket_width: usize,
    placement: Placement,
) -> Option<(AlignedSlots<u32>, usize)> {
    macro_rules! width {
        ($n:literal) => {
            match_keys_at::<$n>(candidates, bucket_count, bucket_width, placement)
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

pub(super) fn local_search_four(
    candidates: &[[u32; 2]],
    bucket_count: usize,
) -> Option<(AlignedSlots<u32>, usize)> {
    let slots = bucket_count.checked_mul(4)?;
    if slots >= FREE as usize || candidates.len() > slots {
        return None;
    }
    local_search_small::<4, 2>(candidates, bucket_count)
}

fn match_keys_at<const WIDTH: usize>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    bucket_width: usize,
    placement: Placement,
) -> Option<(AlignedSlots<u32>, usize)> {
    let bucket_width = if WIDTH == 0 { bucket_width } else { WIDTH };
    let slot_count = bucket_count.checked_mul(bucket_width)?;
    if slot_count >= FREE as usize || candidates.len() > slot_count {
        return None;
    }
    if placement == Placement::LocalSearch {
        // A label can overshoot the search cutoff through an already
        // saturated neighbor; reserve up to a bucket count of headroom.
        if WIDTH == 1 && bucket_count <= (u32::MAX / 2) as usize {
            return local_search_fused::<1>(candidates, bucket_count);
        }
        if WIDTH == 2 {
            return local_search_pairs(candidates, bucket_count);
        }
        let mut owners = AlignedSlots::new(slot_count, FREE);
        let mut fill = vec![0u32; if WIDTH == 1 { 0 } else { bucket_count }];
        let roots = greedy_misses::<WIDTH>(candidates, bucket_width, &mut owners, &mut fill);
        if !roots.is_empty() {
            if WIDTH == 1 {
                local_search::<WIDTH>(
                    candidates,
                    bucket_width,
                    &roots,
                    &mut owners,
                    &mut [],
                    || 0,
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
                )?;
            }
        }
        return Some((owners, roots.len()));
    }
    let mut owners = AlignedSlots::new(slot_count, FREE);
    let mut roots = if placement == Placement::HopcroftKarp && WIDTH != 2 {
        // Layered matching needs the unmatched keys, not the per-key
        // assignment array required by the min-cost solver.
        let mut fill = vec![0u32; if WIDTH == 1 { 0 } else { bucket_count }];
        greedy_misses::<WIDTH>(candidates, bucket_width, &mut owners, &mut fill)
    } else {
        let mut assignment = vec![FREE; candidates.len()];
        let mut fill = vec![0; if WIDTH == 2 { 0 } else { bucket_count }];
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
        let mut roots = Vec::new();
        for (key, (&[_, secondary], assigned)) in candidates.iter().zip(&mut assignment).enumerate()
        {
            if *assigned == FREE && !place(key, secondary as usize, assigned) {
                roots.push(key as u32);
            }
        }
        let greedy_remaining = roots.len();
        match placement {
            Placement::MinCost => {
                min_cost::complete(
                    candidates,
                    bucket_width,
                    roots,
                    &mut owners,
                    &mut assignment,
                )?;
                return Some((owners, greedy_remaining));
            }
            Placement::HopcroftKarp => {}
            Placement::LocalSearch => unreachable!(),
        }
        roots
    };
    let greedy_remaining = roots.len();
    let mut layer = vec![FREE; candidates.len()];
    let mut queue = Vec::new();
    let mut path = Vec::new();
    let mut chain = Vec::new();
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
    chain: &mut Vec<(u32, u32)>,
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
    path: &mut Vec<Frame>,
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
fn greedy_misses<const WIDTH: usize>(
    candidates: &[[u32; 2]],
    width: usize,
    owners: &mut [u32],
    fill: &mut [u32],
) -> Vec<u32> {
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
    let mut misses = Vec::new();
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
) -> Option<()> {
    if roots.is_empty() {
        return Some(());
    }
    let bucket_count = owners.len() / width;
    let mut labels = vec![0_usize; bucket_count];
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
            let (bucket, other) = if labels[a] <= labels[b] {
                (a, b)
            } else {
                (b, a)
            };
            if labels[bucket] >= max_label {
                return None;
            }
            if WIDTH == 1 {
                let resident = &mut owners[bucket];
                if *resident == FREE {
                    *resident = key;
                    break;
                }
                labels[bucket] = labels[other] + 1;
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
                labels[bucket] = labels[other] + 1;
                let slot = next_slot() & (width - 1);
                core::mem::swap(&mut owners[base + slot], &mut key);
            }
        }
    }
    Some(())
}

// Two-slot rows encode occupancy directly. Keep the specialized loops out
// of the wider local-search and matching bodies.
#[inline(never)]
fn local_search_pairs(
    candidates: &[[u32; 2]],
    bucket_count: usize,
) -> Option<(AlignedSlots<u32>, usize)> {
    local_search_small::<2, 1>(candidates, bucket_count)
}

#[inline]
fn local_search_small<const WIDTH: usize, const WORDS: usize>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
) -> Option<(AlignedSlots<u32>, usize)> {
    let owner_bits = (u32::BITS - (candidates.len() as u32).leading_zeros()).max(1);
    let label_limit = (2 * bucket_count) as u32;
    let label_bits = u32::BITS - label_limit.leading_zeros();
    if 2 * owner_bits + label_bits <= u64::BITS {
        return local_search_packed::<WIDTH, WORDS>(candidates, bucket_count, owner_bits);
    }

    local_search_fused::<WIDTH>(candidates, bucket_count)
}

#[inline(never)]
fn local_search_fused<const WIDTH: usize>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
) -> Option<(AlignedSlots<u32>, usize)> {
    #[derive(Clone, Copy)]
    struct Bucket<const N: usize> {
        label: u32,
        residents: [u32; N],
    }

    let mut rows = vec![
        Bucket {
            label: 0,
            residents: [FREE; WIDTH]
        };
        bucket_count
    ];
    let mut roots = Vec::new();
    for (key, &[primary, _]) in candidates.iter().enumerate() {
        if !insert_resident(&mut rows[primary as usize].residents, key as u32) {
            roots.push(key as u32);
        }
    }
    roots.retain(|&key| {
        !insert_resident(
            &mut rows[candidates[key as usize][1] as usize].residents,
            key,
        )
    });
    if !roots.is_empty() {
        let engine = (WIDTH != 1).then(crate::random::AesCtrEngine::deterministic);
        let mut rng = engine.as_ref().map(|engine| engine.stream(0));
        // The caller bounds WIDTH * bucket_count below FREE, bounding overshoot
        // by the number of buckets that can still accept a label update.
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
                if insert_resident(&mut row.residents, key) {
                    break;
                }
                row.label = high + 1;
                let slot = rng.as_mut().map_or(0, |rng| rng.next_u64() as usize) & (WIDTH - 1);
                core::mem::swap(&mut row.residents[slot], &mut key);
            }
        }
    }
    // Public aligned rows omit search-only state.
    let mut owners = AlignedSlots::new(WIDTH * bucket_count, FREE);
    for (dst, src) in owners.as_chunks_mut::<WIDTH>().0.iter_mut().zip(rows) {
        *dst = src.residents;
    }
    Some((owners, roots.len()))
}

#[inline]
fn insert_resident<const N: usize>(residents: &mut [u32; N], key: u32) -> bool {
    if let Some(slot) = residents.iter_mut().find(|slot| **slot == FREE) {
        *slot = key;
        true
    } else {
        false
    }
}

// The fit check reserves a distinct empty owner and the full label range.
#[inline(never)]
fn local_search_packed<const WIDTH: usize, const WORDS: usize>(
    candidates: &[[u32; 2]],
    bucket_count: usize,
    bits: u32,
) -> Option<(AlignedSlots<u32>, usize)> {
    let mask = (1u64 << bits) - 1;
    let label_shift = 2 * bits;
    let owner_fields = (1u64 << label_shift) - 1;
    let mut owners = AlignedSlots::new(WIDTH * bucket_count, 0u32);
    // The aligned owner buffer has WIDTH dwords per bucket, exactly
    // WORDS native u64s for either supported shape (2/1 or 4/2).
    let (rows, _) = bytemuck::cast_slice_mut::<u32, u64>(&mut owners).as_chunks_mut::<WORDS>();
    rows.fill([owner_fields; WORDS]);
    let roots = {
        // During greedy placement only the next free field is needed.
        // This byte-sized cursor is discarded before any relocation.
        let mut fill = vec![0u8; bucket_count];
        let mut insert = |key: u32, bucket: usize| {
            let next = &mut fill[bucket];
            let slot = usize::from(*next);
            if slot == WIDTH {
                return false;
            }
            let shift = ((slot & 1) as u32) * bits;
            let word = &mut rows[bucket][slot / 2];
            *word = (*word & !(mask << shift)) | (u64::from(key) << shift);
            *next += 1;
            true
        };
        let mut roots = Vec::new();
        for (key, &[primary, _]) in candidates.iter().enumerate() {
            if !insert(key as u32, primary as usize) {
                roots.push(key as u32);
            }
        }
        roots.retain(|&key| !insert(key, candidates[key as usize][1] as usize));
        roots
    };
    if !roots.is_empty() {
        let engine = crate::random::AesCtrEngine::deterministic();
        let mut rng = engine.stream(0);
        let max_label = bucket_count.saturating_sub(1).max(1) as u64;
        let mut moves_left = candidates.len().saturating_mul(128).saturating_add(10_000);
        for &root in &roots {
            let mut key = u64::from(root);
            loop {
                moves_left = moves_left.checked_sub(1)?;
                if moves_left == 0 {
                    return None;
                }
                let [a, b] = candidates[key as usize].map(|x| x as usize);
                let (label_a, label_b) = (rows[a][0] >> label_shift, rows[b][0] >> label_shift);
                let (bucket, low, high) = if label_a <= label_b {
                    (a, label_a, label_b)
                } else {
                    (b, label_b, label_a)
                };
                if low >= max_label {
                    return None;
                }
                let row = &mut rows[bucket];
                if insert_packed(row, key, bits, mask) {
                    break;
                }
                let slot = (rng.next_u64() as usize) & (WIDTH - 1);
                let shift = ((slot & 1) as u32) * bits;
                let word = &mut row[slot / 2];
                let evicted = (*word >> shift) & mask;
                *word = (*word & !(mask << shift)) | (key << shift);
                row[0] = (row[0] & owner_fields) | ((high + 1) << label_shift);
                key = evicted;
            }
        }
    }
    // Write owners in platform order over the private bits, in place.
    for row in rows.iter_mut().flatten() {
        let unpack = |shift| {
            let field = (*row >> shift) & mask;
            if field == mask { FREE } else { field as u32 }
        };
        *row = bytemuck::cast([unpack(0), unpack(bits)]);
    }
    Some((owners, roots.len()))
}

#[inline]
fn insert_packed<const N: usize>(row: &mut [u64; N], key: u64, bits: u32, mask: u64) -> bool {
    row.iter_mut()
        .any(|word| insert_packed_pair(word, key, bits, mask))
}

#[inline]
fn insert_packed_pair(row: &mut u64, key: u64, bits: u32, mask: u64) -> bool {
    let shift = if *row & mask == mask {
        0
    } else if (*row >> bits) & mask == mask {
        bits
    } else {
        return false;
    };
    *row = (*row & !(mask << shift)) | (key << shift);
    true
}
