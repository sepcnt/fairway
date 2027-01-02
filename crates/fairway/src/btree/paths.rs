//! Pending spans in reverse key order. Push and pop one frame per branch,
//! not per child. A reverse walk only shifts frames at branch boundaries.
use std::alloc::Allocator;

pub(super) struct Paths<T, A: Allocator>(pub(super) Vec<T, A>);

impl<T, A: Allocator> Paths<T, A> {
    #[inline]
    pub(super) fn edge<const BACK: bool>(&mut self) -> Option<&mut T> {
        if BACK {
            self.0.first_mut()
        } else {
            self.0.last_mut()
        }
    }

    #[inline]
    pub(super) fn push<const BACK: bool>(&mut self, frame: T) {
        if BACK {
            self.0.insert(0, frame);
        } else {
            self.0.push(frame);
        }
    }

    #[inline]
    pub(super) fn discard<const BACK: bool>(&mut self) {
        if BACK {
            self.0.remove(0);
        } else {
            self.0.pop();
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter().rev()
    }
}
