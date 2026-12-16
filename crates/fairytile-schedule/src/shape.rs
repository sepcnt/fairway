//! Highway's column network followed by the mirror merge at each lane depth.
use crate::{column_pairs, merge_steps};

pub const MAX_ROWS: usize = 16;
pub const MAX_LANES: usize = 16;
pub const MAX_UNROLL: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkOp {
    Sort2(usize, usize),
    ReverseKeys { row: usize, xor: usize },
    SortPairsReverse { row: usize, xor: usize },
    SortPairsDistance { row: usize, distance: usize },
}

/// Logical dimensions, in keys (not storage lanes).
#[derive(Clone, Copy)]
pub struct NetworkShape {
    rows: usize,
    lanes: usize,
}
impl NetworkShape {
    pub const fn new(rows: usize, lanes: usize) -> Option<Self> {
        if rows.is_power_of_two()
            && rows <= MAX_ROWS
            && lanes.is_power_of_two()
            && lanes <= MAX_LANES
        {
            Some(Self { rows, lanes })
        } else {
            None
        }
    }
    pub fn operations(self, mut emit: impl FnMut(NetworkOp)) {
        use NetworkOp::*;
        for &(a, b) in column_pairs(self.rows).unwrap() {
            emit(Sort2(a, b));
        }
        for depth in 1..=self.lanes.ilog2() {
            let xor = (1 << depth) - 1;
            merge_steps(self.rows, |a, b, mirror| {
                if let Some(row) = mirror {
                    emit(ReverseKeys { row, xor });
                }
                emit(Sort2(a, b));
            });
            for row in 0..self.rows {
                emit(SortPairsReverse { row, xor });
                for bit in (0..depth - 1).rev() {
                    emit(SortPairsDistance {
                        row,
                        distance: 1 << bit,
                    });
                }
            }
        }
    }
}
