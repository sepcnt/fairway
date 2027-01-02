//! Cost-layered augmentation. Primary edges cost zero; secondary cost one.

use std::collections::VecDeque;

pub(super) const FREE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Label {
    layer: usize,
    cost: i64,
}

impl Label {
    const UNSEEN: Self = Self {
        layer: usize::MAX,
        cost: i64::MAX,
    };

    fn next(self, cost: i64) -> Self {
        Self {
            layer: self.layer + 1,
            cost: self.cost + cost,
        }
    }
}

#[derive(Clone, Copy)]
struct Node(u64);

impl Node {
    fn key(key: usize) -> Self {
        Self((key as u64) << 1)
    }

    fn slot(slot: usize) -> Self {
        Self(((slot as u64) << 1) | 1)
    }

    fn unpack(self) -> (bool, usize) {
        (self.0 & 1 == 0, (self.0 >> 1) as usize)
    }
}

trait CsrWord: Copy {
    fn from_u64(value: u64) -> Self;
    fn as_u64(self) -> u64;
}

impl CsrWord for u32 {
    fn from_u64(value: u64) -> Self {
        value as Self
    }
    fn as_u64(self) -> u64 {
        u64::from(self)
    }
}

impl CsrWord for u64 {
    fn from_u64(value: u64) -> Self {
        value
    }
    fn as_u64(self) -> u64 {
        self
    }
}

struct Neighbors<W> {
    starts: Vec<W>,
    keys: Vec<W>,
}

impl<W: CsrWord> Neighbors<W> {
    fn new(candidates: &[[u32; 2]], buckets: usize) -> Self {
        let mut starts = vec![W::from_u64(0); buckets + 1];
        fn increment<W: CsrWord>(value: &mut W) {
            *value = W::from_u64(value.as_u64() + 1);
        }

        for &[a, b] in candidates {
            increment(&mut starts[a as usize + 1]);
            if a != b {
                increment(&mut starts[b as usize + 1]);
            }
        }
        for b in 0..buckets {
            starts[b + 1] = W::from_u64(starts[b + 1].as_u64() + starts[b].as_u64());
        }
        let mut keys = vec![W::from_u64(0); starts[buckets].as_u64() as usize];
        let mut cursor = starts[..buckets].to_vec();
        // Preserve the primary-before-secondary traversal.
        for side in 0..2 {
            for (key, &[a, b]) in candidates.iter().enumerate() {
                if side == 1 && a == b {
                    continue;
                }
                let bucket = if side == 0 { a } else { b } as usize;
                keys[cursor[bucket].as_u64() as usize] =
                    W::from_u64((key as u64) << 1 | side as u64);
                increment(&mut cursor[bucket]);
            }
        }
        Self { starts, keys }
    }

    fn range(&self, bucket: usize) -> core::ops::Range<usize> {
        self.starts[bucket].as_u64() as usize..self.starts[bucket + 1].as_u64() as usize
    }
}

pub(super) fn complete(
    candidates: &[[u32; 2]],
    width: usize,
    roots: Vec<u32>,
    owners: &mut [u32],
    matching: &mut [u32],
) -> Option<()> {
    // The single-slot graph benefits from a smaller reverse index.
    // Two edges per key bound the encoded edge and every prefix offset.
    if width == 1 && candidates.len() <= u32::MAX as usize / 2 {
        complete_impl::<u32>(candidates, width, roots, owners, matching)
    } else {
        complete_impl::<u64>(candidates, width, roots, owners, matching)
    }
}

fn complete_impl<W: CsrWord>(
    candidates: &[[u32; 2]],
    width: usize,
    mut roots: Vec<u32>,
    owners: &mut [u32],
    matching: &mut [u32],
) -> Option<()> {
    if roots.is_empty() {
        return Some(());
    }
    let slot_count = owners.len();
    let mut graph = Graph {
        candidates,
        shift: width.trailing_zeros(),
        width,
        owners,
        matching,
        left: vec![Label::UNSEEN; candidates.len()],
        right: vec![Label::UNSEEN; slot_count / width],
        dirty_left: Vec::new(),
        dirty_right: Vec::new(),
        queue: VecDeque::new(),
        sinks: Vec::new(),
    };
    let reverse = Neighbors::<W>::new(candidates, graph.right.len());
    let mut visited = vec![false; slot_count];
    let mut dirty_visited = Vec::new();
    let mut path = Vec::new();
    for cost in 1..=candidates.len() as i64 {
        loop {
            graph.relax(cost, &roots);
            if graph.sinks.is_empty() {
                // No sink means the FIFO ran without a target-layer
                // cutoff. Only the requested sink cost can change in
                // later rounds; an exhausted component with no free
                // slot will never yield a sink. Reuse the visited list
                // so the relaxation hot loop needs no extra tracking.
                if width == 1
                    && !graph
                        .dirty_right
                        .iter()
                        .any(|&slot| graph.owners[slot] == FREE)
                {
                    return None;
                }
                break;
            }
            for slot in dirty_visited.drain(..) {
                visited[slot] = false;
            }
            let mut count = 0;
            for i in 0..graph.sinks.len() {
                let sink = graph.sinks[i];
                if !visited[sink]
                    && graph.augment(sink, &reverse, &mut visited, &mut dirty_visited, &mut path)
                {
                    count += 1;
                }
            }
            if count == 0 {
                break;
            }
            roots.retain(|&key| graph.matching[key as usize] == FREE);
            if roots.is_empty() {
                return Some(());
            }
        }
    }
    None
}

struct Graph<'a> {
    candidates: &'a [[u32; 2]],
    shift: u32,
    width: usize,
    owners: &'a mut [u32],
    matching: &'a mut [u32],
    left: Vec<Label>,
    right: Vec<Label>,
    dirty_left: Vec<usize>,
    dirty_right: Vec<usize>,
    queue: VecDeque<Node>,
    sinks: Vec<usize>,
}

struct Frame {
    slot: usize,
    edges: core::ops::Range<usize>,
    right: Label,
    // Key traversed by the parent edge; installed on path rewind.
    parent_key: usize,
}

impl Graph<'_> {
    fn relax(&mut self, cost: i64, roots: &[u32]) {
        for key in self.dirty_left.drain(..) {
            self.left[key] = Label::UNSEEN;
        }
        for bucket in self.dirty_right.drain(..) {
            self.right[bucket] = Label::UNSEEN;
        }
        self.queue.clear();
        self.sinks.clear();
        for &root in roots {
            let key = root as usize;
            self.left[key] = Label { layer: 0, cost: 0 };
            self.dirty_left.push(key);
            self.queue.push_back(Node::key(key));
        }
        let mut target_layer = usize::MAX;
        while let Some(node) = self.queue.pop_front() {
            match node.unpack() {
                (true, key) => {
                    let label = self.left[key];
                    if label.layer >= target_layer {
                        continue;
                    }
                    let [a, b] = self.candidates[key];
                    for (bucket, edge_cost) in [(a, 0), (b, 1)] {
                        if edge_cost == 1 && a == b {
                            continue;
                        }
                        let next = label.next(edge_cost);
                        // Right labels start equal within each bucket.
                        // A matched key was reached from its resident slot:
                        // traversing back to that bucket cannot lower its
                        // cost, which only decreases during this pass.
                        // Therefore every improving edge updates the whole
                        // bucket, in the original slot order below.
                        let bucket = bucket as usize;
                        let previous = self.right[bucket];
                        if previous.cost <= next.cost {
                            continue;
                        }
                        if previous.layer == usize::MAX {
                            self.dirty_right.push(bucket);
                        }
                        self.right[bucket] = next;
                        let begin = bucket * self.width;
                        for slot in begin..begin + self.width {
                            if self.owners[slot] == FREE {
                                if next.cost == cost {
                                    target_layer = target_layer.min(next.layer);
                                    if target_layer == next.layer {
                                        self.sinks.push(slot);
                                    }
                                }
                            } else {
                                self.queue.push_back(Node::slot(slot));
                            }
                        }
                    }
                }
                (false, slot) => {
                    let bucket = slot >> self.shift;
                    let label = self.right[bucket];
                    if label.layer >= target_layer {
                        continue;
                    }
                    let key = self.owners[slot] as usize;
                    let primary = self.candidates[key][0] as usize;
                    let next = label.next(-i64::from(bucket != primary));
                    if next.cost < 0 || self.left[key].cost <= next.cost {
                        continue;
                    }
                    if self.left[key].layer == usize::MAX {
                        self.dirty_left.push(key);
                    }
                    self.left[key] = next;
                    self.queue.push_back(Node::key(key));
                }
            }
        }
    }

    fn augment<W: CsrWord>(
        &mut self,
        sink: usize,
        reverse: &Neighbors<W>,
        visited: &mut [bool],
        dirty: &mut Vec<usize>,
        path: &mut Vec<Frame>,
    ) -> bool {
        path.clear();
        let push =
            |slot, parent_key, visited: &mut [bool], dirty: &mut Vec<_>, path: &mut Vec<_>| {
                visited[slot] = true;
                dirty.push(slot);
                path.push(Frame {
                    slot,
                    edges: reverse.range(slot >> self.shift),
                    right: self.right[slot >> self.shift],
                    parent_key,
                });
            };
        push(sink, 0, visited, dirty, path);
        while let Some(frame) = path.last_mut() {
            let Some(edge) = frame.edges.next() else {
                path.pop();
                continue;
            };
            let encoded = reverse.keys[edge].as_u64();
            let key = (encoded >> 1) as usize;
            let cost = (encoded & 1) as i64;
            let right = frame.right;
            let left = self.left[key];
            let old = self.matching[key];
            if left.layer != right.layer.saturating_sub(1)
                || left.cost + cost != right.cost
                || old as usize == frame.slot
            {
                continue;
            }
            if old == FREE {
                let mut key = key;
                while let Some(frame) = path.pop() {
                    self.matching[key] = frame.slot as u32;
                    self.owners[frame.slot] = key as u32;
                    key = frame.parent_key;
                }
                return true;
            }
            let old = old as usize;
            if !visited[old] && self.right[old >> self.shift].layer != usize::MAX {
                push(old, key, visited, dirty, path);
            }
        }
        false
    }
}
