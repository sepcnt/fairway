//! Explicit ownership for an engine that can attach to caller-owned state.

use std::{cell::RefCell, rc::Rc};

/// Caller-owned tree state that can be borrowed by several handles on one
/// thread. The state never changes merely because a handle is dropped.
pub struct SharedTree<T>(Rc<RefCell<T>>);

impl<T> SharedTree<T> {
    pub fn new(tree: T) -> Self {
        Self(Rc::new(RefCell::new(tree)))
    }

    pub fn attach(&self) -> TreeHandle<T> {
        TreeHandle(State::External(Rc::clone(&self.0)))
    }
}

enum State<T> {
    Owned(T),
    External(Rc<RefCell<T>>),
}

/// A tree engine with either owned or shared external storage. A borrow is
/// confined to the callback, so it cannot outlive a move from the state.
pub struct TreeHandle<T>(State<T>);

impl<T> TreeHandle<T> {
    pub fn owned(tree: T) -> Self {
        Self(State::Owned(tree))
    }

    pub fn read<R>(&self, read: impl FnOnce(&T) -> R) -> R {
        match &self.0 {
            State::Owned(tree) => read(tree),
            State::External(tree) => read(&tree.borrow()),
        }
    }

    pub fn write<R>(&mut self, write: impl FnOnce(&mut T) -> R) -> R {
        match &mut self.0 {
            State::Owned(tree) => write(tree),
            State::External(tree) => write(&mut tree.borrow_mut()),
        }
    }

    fn same_state(&self, other: &Self) -> bool {
        matches!((&self.0, &other.0),
            (State::External(left), State::External(right)) if Rc::ptr_eq(left, right))
    }
}

impl<T: Default> TreeHandle<T> {
    /// Take the tree without rebuilding, leaving an empty source.
    pub fn take_owned(&mut self) -> Self {
        Self::owned(self.write(core::mem::take))
    }

    /// Replace the contents at the destination, preserving its ownership mode.
    /// Two adapters to the same external state leave that state unchanged.
    pub fn move_from(&mut self, source: &mut Self) {
        if !self.same_state(source) {
            let tree = source.write(core::mem::take);
            self.write(|dest| *dest = tree);
        }
    }
}

impl<T: Clone> TreeHandle<T> {
    /// Copy contents into the existing destination, not its attachment.
    pub fn copy_from(&mut self, source: &Self) {
        if !self.same_state(source) {
            let tree = source.read(Clone::clone);
            self.write(|dest| *dest = tree);
        }
    }
}
