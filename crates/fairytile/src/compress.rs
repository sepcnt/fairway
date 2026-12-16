//! Two-ended CompressStore scheduling.
/// Read and write frontiers of a two-ended in-place partition.
pub struct CompressWindow {
    pub write_left: usize,
    pub read_left: usize,
    pub read_right: usize,
    pub write_right: usize,
}

impl CompressWindow {
    /// Initialize after saving a block at each end; the input has at least two blocks.
    #[inline(always)]
    pub fn new<const BLOCK: usize>(len: usize) -> Self {
        Self {
            write_left: 0,
            read_left: BLOCK,
            read_right: len - BLOCK,
            write_right: len,
        }
    }

    /// Advance through a full unread block. Before refill the two gaps together
    /// have width `2 * BLOCK`. Taking from the smaller gap leaves at least
    /// one block free on either side for the partitioned values.
    #[inline(always)]
    pub fn next_refill<const BLOCK: usize>(&mut self) -> Option<usize> {
        self.next_refill_with_lookahead::<BLOCK, 0>()
            .map(|(at, _)| at)
    }

    /// Returns the refill index and the prefetch index in the chosen direction.
    /// The latter is a hint; the caller only prefetches if it lies in its slice.
    #[inline(always)]
    pub fn next_refill_with_lookahead<const BLOCK: usize, const AHEAD: usize>(
        &mut self,
    ) -> Option<(usize, usize)> {
        if self.read_right - self.read_left < BLOCK {
            return None;
        }
        // The two gaps always total 2 * BLOCK before a refill.
        // Comparing one gap with BLOCK selects the same bank.
        if self.read_left - self.write_left <= BLOCK {
            let start = self.read_left;
            self.read_left += BLOCK;
            Some((start, self.read_left + AHEAD * BLOCK))
        } else {
            self.read_right -= BLOCK;
            Some((
                self.read_right,
                self.read_right.saturating_sub(AHEAD * BLOCK),
            ))
        }
    }
    /// Save the two endpoint banks, then hand each newly opened interior
    /// block to the backend. Residual and endpoint stores remain caller-owned.
    /// Inline a SIMD `emit` closure into its caller's target-feature context:
    /// this loop passes four vectors to it on every refill.
    #[inline(always)]
    pub fn refill_banks<T, V, const BLOCK: usize>(
        keys: &mut [T],
        load: impl Fn(&[T; BLOCK]) -> [V; 4],
        emit: impl FnMut(&mut Self, &mut [T], [V; 4]),
    ) -> (Self, [V; 4], [V; 4]) {
        Self::refill_banks_with_prefetch::<_, _, BLOCK>(keys, false, load, emit)
    }

    /// Optionally warm the next input bank for a backend that benefits from it.
    #[inline(always)]
    pub fn refill_banks_with_prefetch<T, V, const BLOCK: usize>(
        keys: &mut [T],
        prefetch: bool,
        load: impl Fn(&[T; BLOCK]) -> [V; 4],
        mut emit: impl FnMut(&mut Self, &mut [T], [V; 4]),
    ) -> (Self, [V; 4], [V; 4]) {
        let first = load(keys.first_chunk::<BLOCK>().unwrap());
        let last = load(keys.last_chunk::<BLOCK>().unwrap());
        let mut window = Self::new::<BLOCK>(keys.len());
        while let Some((start, ahead)) = if prefetch {
            window.next_refill_with_lookahead::<BLOCK, 3>()
        } else {
            window.next_refill_with_lookahead::<BLOCK, 0>()
        } {
            let batch = load(keys[start..].first_chunk::<BLOCK>().unwrap());
            if prefetch && let Some(next) = keys.get(ahead) {
                fearless_simd::prefetch_read(next);
            }
            emit(&mut window, keys, batch);
        }
        (window, first, last)
    }

    /// Save four endpoint banks. Take one bank from each end when both
    /// gaps can accept it, or both from the tighter end under skew.
    /// The input must contain at least four banks.
    #[inline(always)]
    pub fn refill_opposite_pairs<T, V, const BLOCK: usize>(
        keys: &mut [T],
        load: impl Fn(&[T; BLOCK]) -> [V; 4],
        mut emit: impl FnMut(&mut Self, &mut [T], [V; 4]),
    ) -> (Self, [[V; 4]; 4]) {
        let pair = 2 * BLOCK;
        let len = keys.len();
        let bank = |keys: &[T], at: usize| load(keys[at..].first_chunk::<BLOCK>().unwrap());
        let saved = [
            bank(keys, 0),
            bank(keys, BLOCK),
            bank(keys, len - pair),
            bank(keys, len - BLOCK),
        ];
        let mut window = Self {
            write_left: 0,
            read_left: pair,
            read_right: len - pair,
            write_right: len,
        };
        while window.read_right - window.read_left >= pair {
            // The gaps sum to 2 * pair. Leave at least pair free on
            // each side before emitting either of the two banks.
            let gap = window.read_left - window.write_left;
            let (first, second) = if gap < BLOCK {
                let start = window.read_left;
                window.read_left += pair;
                (start, start + BLOCK)
            } else if gap > 3 * BLOCK {
                window.read_right -= pair;
                (window.read_right, window.read_right + BLOCK)
            } else {
                let start = window.read_left;
                window.read_left += BLOCK;
                window.read_right -= BLOCK;
                (start, window.read_right)
            };
            let a = bank(keys, first);
            let b = bank(keys, second);
            emit(&mut window, keys, a);
            emit(&mut window, keys, b);
        }
        if window.read_right - window.read_left >= BLOCK {
            // The unchosen gap is already at least pair wide.
            let at = if window.read_left - window.write_left <= pair {
                let start = window.read_left;
                window.read_left += BLOCK;
                start
            } else {
                window.read_right -= BLOCK;
                window.read_right
            };
            let batch = bank(keys, at);
            emit(&mut window, keys, batch);
        }
        (window, saved)
    }

    /// Write the just-refilled block. The refill opens one disjoint bank
    /// of `BLOCK` elements at each end. The backend receives full-width
    /// slices, chooses its physical stores, and returns the live left count
    /// in the same units as `width` (keys, not storage lanes).
    #[inline(always)]
    pub fn write_block<T, V, const BLOCK: usize>(
        &mut self,
        keys: &mut [T],
        batch: [V; 4],
        width: usize,
        mut pack: impl FnMut(V, &mut [T], &mut [T]) -> usize,
    ) {
        let active = &mut keys[self.write_left..self.write_right];
        let (left, middle) = active.split_first_chunk_mut::<BLOCK>().unwrap();
        let (_, right) = middle.split_last_chunk_mut::<BLOCK>().unwrap();
        // Each packet consumes one fixed width; only the count going
        // left depends on its mask. Derive both write positions from it.
        let mut lo = 0;
        let [a, b, c, d] = batch;
        macro_rules! commit {
            ($remaining:expr, $vector:ident) => {{
                let hi = $remaining + lo;
                lo += pack(
                    $vector,
                    &mut left[lo..lo + width],
                    &mut right[hi - width..hi],
                );
            }};
        }
        commit!(BLOCK, a);
        commit!(BLOCK - width, b);
        commit!(BLOCK - 2 * width, c);
        commit!(BLOCK - 3 * width, d);
        self.write_left += lo;
        self.write_right -= BLOCK - lo;
    }

    /// Read all remaining input before the output stores can overlap it.
    /// Each backend returns the counts written at the low and high ends.
    #[inline(always)]
    pub fn write_tail<T, V, const LANES: usize>(
        &mut self,
        keys: &mut [T],
        load: impl Fn(&[T]) -> V,
        mut store: impl FnMut(V, usize, &mut [T]) -> (usize, usize),
    ) {
        let tail = &keys[self.read_left..self.read_right];
        if tail.is_empty() {
            return;
        }
        let vectors = frozen_prefixes::<_, _, LANES>(tail, load);
        for (block, live) in vectors {
            if live == 0 {
                break;
            }
            let (left, right) = store(block, live, &mut keys[self.write_left..self.write_right]);
            self.write_left += left;
            self.write_right -= right;
        }
    }

    /// Write one already loaded, packed vector at both frontiers.
    /// The last two destinations may coincide; write that vector only once.
    #[inline(always)]
    pub fn write_saved<T, V: Copy>(
        &mut self,
        keys: &mut [T],
        width: usize,
        left_count: usize,
        packed: V,
        store: impl Fn(V, &mut [T]),
    ) {
        let right = self.write_right - width;
        store(packed, &mut keys[self.write_left..self.write_left + width]);
        if self.write_left != right {
            store(packed, &mut keys[right..right + width]);
        }
        self.write_left += left_count;
        self.write_right -= width - left_count;
    }
}

/// Freeze the unread suffix before either output bank can overlap it.
/// The staged remainder is at most four vectors; the final prefix owns what remains.
#[inline(always)]
fn frozen_prefixes<T, V, const LANES: usize>(
    tail: &[T],
    load: impl Fn(&[T]) -> V,
) -> [(V, usize); 4] {
    let (a, tail) = tail.split_at(tail.len().min(LANES));
    let (b, tail) = tail.split_at(tail.len().min(LANES));
    let (c, d) = tail.split_at(tail.len().min(LANES));
    [
        (load(a), a.len()),
        (load(b), b.len()),
        (load(c), c.len()),
        (load(d), d.len()),
    ]
}
