//! Four-stream SIMD scheduling with ordered commits and one masked tail.

use core::{num::NonZeroUsize, ops::ControlFlow};

/// A logical vector tile, with no pointer arithmetic for inactive lanes.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    base: usize,
    first: usize,
    count: usize,
    width: usize,
}

impl Tile {
    #[inline]
    fn full(base: usize, width: usize) -> Self {
        Self {
            base,
            first: 0,
            count: width,
            width,
        }
    }

    /// Logical element index corresponding to lane zero.
    pub const fn base(self) -> usize {
        self.base
    }

    /// First active lane. A suffix tail may begin after lane zero.
    pub const fn first(self) -> usize {
        self.first
    }

    /// Number of active lanes.
    pub const fn len(self) -> usize {
        self.count
    }

    /// Whether the tile has no active lanes.
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }

    /// Total number of lanes, including the inactive region.
    pub const fn width(self) -> usize {
        self.width
    }

    /// Active input elements in lane order. The slice must cover the run.
    #[inline]
    pub fn active<T>(self, input: &[T]) -> &[T] {
        let begin = self.base + self.first;
        &input[begin..begin + self.count]
    }

    /// Active output elements in lane order. The slice must cover the run.
    #[inline]
    pub fn active_mut<T>(self, output: &mut [T]) -> &mut [T] {
        let begin = self.base + self.first;
        &mut output[begin..begin + self.count]
    }
}

/// A monomorphized packet operation with one or more captured input slices.
///
/// The unit may accumulate a reduction, write an output, or stop a scan.
/// Decoupling lookup, arithmetic and ordered commit lets four independent
/// packets overlap without changing which successful match is observed first.
pub trait Unit {
    /// Loaded operands for one packet.
    type Input;
    /// Result or accumulator carried by each of the four streams.
    type State: Copy;
    /// Completed result or early exit.
    type Output;

    /// Width common to input and output packet operands.
    fn width(&self) -> NonZeroUsize;
    /// Initial state of any independent stream.
    fn init(&self) -> Self::State;
    /// Read the active inputs, filling inactive lanes with identity data.
    fn load(&mut self, tile: Tile) -> Self::Input;
    /// Apply the operation to this stream.
    fn step(&mut self, tile: Tile, input: Self::Input, state: Self::State) -> Self::State;

    /// Commit a result in index order or terminate the run.
    #[inline(always)]
    fn commit(&mut self, _tile: Tile, _state: Self::State) -> ControlFlow<Self::Output> {
        ControlFlow::Continue(())
    }

    /// Combine four independent streams, in logical order.
    #[inline(always)]
    fn fold(&mut self, states: [Self::State; 4]) -> Self::State {
        states[0]
    }

    /// Finish the reduction or return the scan's default result.
    fn finish(self, state: Self::State) -> Self::Output;
}

/// Process full packets, then a single prefix/suffix packet when needed.
#[inline(always)]
pub fn run<U: Unit>(mut unit: U, len: usize) -> U::Output {
    let width = unit.width().get();
    let initial = unit.init();
    let mut state = initial;
    let mut offset = 0;
    if let Some(block) = width.checked_mul(4).filter(|&block| len > block) {
        let mut streams = [initial; 4];
        while len - offset >= block {
            let tiles = [
                Tile::full(offset, width),
                Tile::full(offset + width, width),
                Tile::full(offset + 2 * width, width),
                Tile::full(offset + 3 * width, width),
            ];
            let [a, b, c, d] = tiles;
            let [x0, x1, x2, x3] = [unit.load(a), unit.load(b), unit.load(c), unit.load(d)];
            streams = [
                unit.step(a, x0, streams[0]),
                unit.step(b, x1, streams[1]),
                unit.step(c, x2, streams[2]),
                unit.step(d, x3, streams[3]),
            ];
            macro_rules! commit {
                ($i:literal) => {
                    if let ControlFlow::Break(result) = unit.commit(tiles[$i], streams[$i]) {
                        return result;
                    }
                };
            }
            crate::unroll!(4, commit!);
            offset += block;
        }
        state = unit.fold(streams);
    }
    while len - offset >= width {
        let tile = Tile::full(offset, width);
        let input = unit.load(tile);
        state = unit.step(tile, input, state);
        if let ControlFlow::Break(result) = unit.commit(tile, state) {
            return result;
        }
        offset += width;
    }
    if offset < len {
        let base = len.saturating_sub(width);
        let tile = Tile {
            base,
            first: offset - base,
            count: len - offset,
            width,
        };
        let input = unit.load(tile);
        state = unit.step(tile, input, state);
        if let ControlFlow::Break(result) = unit.commit(tile, state) {
            return result;
        }
    }
    unit.finish(state)
}
