//! Comparison order of the Highway sorting networks.
use super::xor_partner;
pub fn merge_steps(rows: usize, mut emit: impl FnMut(usize, usize, Option<usize>)) {
    let mut span = rows;
    while span > 1 {
        for start in (0..rows).step_by(span) {
            for i in 0..span / 2 {
                let (lo, hi) = (start + i, start + span - 1 - i);
                let align = (span == rows).then_some(if i % 2 == 0 { hi } else { lo });
                emit(lo, hi, align);
            }
        }
        span /= 2;
    }
}

/// Const builder: record the original order, without sorting or deduping
/// pairs that happen to repeat in a later layer.
struct Columns<const N: usize> {
    pairs: [(usize, usize); N],
    used: usize,
}

impl<const N: usize> Columns<N> {
    const fn new() -> Self {
        Self {
            pairs: [(0, 0); N],
            used: 0,
        }
    }

    const fn push(&mut self, left: usize, right: usize) {
        self.pairs[self.used] = (left, right);
        self.used += 1;
    }

    const fn run(&mut self, mut first: usize, end: usize, stride: usize, gap: usize) {
        while first < end {
            self.push(first, first + gap);
            first += stride;
        }
    }

    const fn xor_layer(&mut self, rows: usize, distance: usize) {
        let mut lane = 0;
        while lane < rows {
            let peer = xor_partner(lane, distance);
            if lane < peer {
                self.push(lane, peer);
            }
            lane += 1;
        }
    }

    const fn finish(self) -> [(usize, usize); N] {
        assert!(self.used == N);
        self.pairs
    }
}

const SORT4: [(usize, usize); 5] = {
    let mut c = Columns::new();
    c.xor_layer(4, 2);
    c.xor_layer(4, 1);
    c.run(1, 2, 1, 1);
    c.finish()
};

const SORT8: [(usize, usize); 19] = {
    let mut c = Columns::new();
    c.xor_layer(8, 2);
    c.xor_layer(8, 4);
    c.xor_layer(8, 1);
    c.run(2, 4, 1, 2);
    c.run(1, 5, 2, 3);
    c.run(1, 7, 2, 1);
    c.finish()
};

// Green's irregular 16-row network has a regular butterfly prefix,
// but this suffix is not a single XOR-layer or odd-even merge rule.
// Keep its exact pinned Highway order.
const GREEN16_SUFFIX: &[(usize, usize)] = &[
    (5, 10),
    (6, 9),
    (3, 12),
    (7, 11),
    (13, 14),
    (4, 8),
    (1, 2),
    (1, 4),
    (7, 13),
    (2, 8),
    (11, 14),
    (2, 4),
    (5, 6),
    (9, 10),
    (11, 13),
    (3, 8),
    (7, 12),
    (3, 5),
    (6, 8),
    (7, 9),
    (10, 12),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (6, 7),
    (8, 9),
];

const SORT16: [(usize, usize); 4 * 8 + GREEN16_SUFFIX.len()] = {
    let mut c = Columns::new();
    let mut distance = 1;
    while distance < 16 {
        c.xor_layer(16, distance);
        distance *= 2;
    }
    let mut i = 0;
    while i < GREEN16_SUFFIX.len() {
        let (left, right) = GREEN16_SUFFIX[i];
        c.push(left, right);
        i += 1;
    }
    c.finish()
};

/// The pinned Highway column schedules, materialized at compile time.
pub const fn column_pairs(rows: usize) -> Option<&'static [(usize, usize)]> {
    match rows {
        1 => Some(&[]),
        2 => Some(&[(0, 1)]),
        4 => Some(&SORT4),
        8 => Some(&SORT8),
        16 => Some(&SORT16),
        _ => None,
    }
}
