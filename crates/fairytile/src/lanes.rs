//! Lane permutations and overlapping SIMD tail blocks.
/// A lane selector whose destination i reads source i XOR distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneXor {
    width: usize,
    distance: usize,
}

impl LaneXor {
    pub const fn new(width: usize, distance: usize) -> Self {
        match Self::try_new(width, distance) {
            Some(layout) => layout,
            None => panic!("invalid XOR lane layout"),
        }
    }

    pub const fn try_new(width: usize, distance: usize) -> Option<Self> {
        if width > 0 && width <= 64 && width.is_power_of_two() && distance < width {
            Some(Self { width, distance })
        } else {
            None
        }
    }

    pub const fn distance(self) -> usize {
        self.distance
    }

    pub const fn partner(self, lane: usize) -> usize {
        assert!(lane < self.width);
        fairytile_schedule::xor_partner(lane, self.distance)
    }

    /// Mask of the low endpoint in every unordered XOR pair.
    pub const fn pair_lower_mask(self) -> u64 {
        fairytile_schedule::low_endpoints(self.width, self.distance)
    }

    /// Composition is expressed in the logical layout rather than materialized.
    pub const fn then(self, next: Self) -> Self {
        assert!(self.width == next.width);
        // XOR is closed over the validated power-of-two lane domain.
        Self {
            width: self.width,
            distance: fairytile_schedule::compose_xor(self.distance, next.distance),
        }
    }

    /// Lift a record permutation into a lane permutation. Words within
    /// each record retain their order and move together.
    pub const fn lift_records(self, words_per_record: usize) -> Self {
        assert!(words_per_record.is_power_of_two());
        assert!(self.width <= 64 / words_per_record);
        Self {
            width: self.width * words_per_record,
            distance: self.distance * words_per_record,
        }
    }

    pub const fn is_identity(self) -> bool {
        self.distance == 0
    }

    /// Apply the net layout once. Identity plans return the input without
    /// calling the physical shuffle backend.
    #[inline(always)]
    pub fn materialize<T>(self, value: T, shuffle: impl FnOnce(T, usize) -> T) -> T {
        if self.is_identity() {
            value
        } else {
            shuffle(value, self.distance)
        }
    }
}

/// Divide a slice into complete lane blocks and, if needed, one trailing
/// window overlapping the prior block. Overlap is valid for idempotent
/// reductions such as mask OR. Short slices stay on the caller's narrow path.
#[inline(always)]
pub fn overlapping_tail<T>(lanes: &[T], width: usize) -> Option<(&[T], Option<&[T]>)> {
    let tail = lanes.len().checked_sub(width)?;
    let remainder = lanes.len() % width;
    let blocks = &lanes[..lanes.len() - remainder];
    Some((blocks, (remainder != 0).then(|| &lanes[tail..])))
}
