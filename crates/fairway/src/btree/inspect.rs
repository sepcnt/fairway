//! Projection of owned nodes for the pinned upstream acceptance adapter.

use super::{
    BTreeMap, BTreeSet, Branch, BranchWord, Children, Leaf, Root, TreeKey, TreeValue,
    cursor::Cursor, leaf::Mode,
};
use std::alloc::Allocator;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TreeState {
    pub root: usize,
    pub first: usize,
    pub last: usize,
    pub size: usize,
    pub branch_height: usize,
    pub slots: usize,
}

#[repr(C)]
pub struct CursorState {
    pub leaf: usize,
    pub slot: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NodeState {
    pub base: u64,
    pub children: [usize; 17],
    pub separators: [u64; 16],
    pub left: usize,
    pub right: usize,
    pub len: usize,
    pub data: [u8; 492],
    pub kind: u8,
    pub mode: u8,
}

const NONE: usize = usize::MAX;

pub struct Snapshot {
    pub state: TreeState,
    pub nodes: Vec<(usize, NodeState)>,
}

fn blank() -> NodeState {
    NodeState {
        base: 0,
        children: [NONE; 17],
        separators: [u64::MAX; 16],
        left: NONE,
        right: NONE,
        len: 0,
        data: [0; 492],
        kind: 0,
        mode: 0,
    }
}

impl Snapshot {
    fn leaf(&mut self, leaf: &Leaf, previous: &mut Option<usize>) -> usize {
        let id = core::ptr::from_ref(leaf).addr();
        let (base, data) = leaf.physical_data();
        let mut info = blank();
        info.kind = 1;
        info.base = base;
        info.data = *data;
        info.len = leaf.len();
        info.mode = match leaf.allocation_mode() {
            Mode::Offset8 => 0,
            Mode::Offset16 => 1,
            Mode::Offset32 | Mode::Raw32 => 2,
            Mode::Raw64 => 3,
        };
        if let Some(last) = *previous {
            info.left = self.nodes[last].0;
            self.nodes[last].1.right = id;
        } else {
            self.state.first = id;
        }
        *previous = Some(self.nodes.len());
        self.state.last = id;
        self.nodes.push((id, info));
        id
    }
    fn branch<K: TreeKey, A: Allocator + Clone>(
        &mut self,
        branch: &Branch<K, A>,
        previous: &mut Option<usize>,
    ) -> usize {
        let id = core::ptr::from_ref(branch).addr();
        let mut info = blank();
        info.kind = 2;
        info.len = branch.len - 1;
        info.separators = branch.separators.map(BranchWord::expand);
        match &branch.children {
            Children::Branches(slots) => {
                for (out, child) in info.children.iter_mut().zip(slots) {
                    if let Some(child) = child.as_deref() {
                        *out = self.branch(child, previous);
                    }
                }
            }
            Children::Leaves(slots) => {
                for (out, child) in info.children.iter_mut().zip(slots) {
                    if let Some(child) = child.as_deref() {
                        *out = self.leaf(child, previous);
                    }
                }
            }
        }
        self.nodes.push((id, info));
        id
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    pub fn physical_root_address(&self) -> usize {
        match &self.root {
            Root::Empty => 0,
            Root::Leaf(leaf) => core::ptr::from_ref(&**leaf).addr(),
            Root::Branch(branch) => core::ptr::from_ref(&**branch).addr(),
        }
    }
    pub fn physical_state(&self) -> TreeState {
        TreeState {
            root: match self.physical_root_address() {
                0 => NONE,
                address => address,
            },
            first: NONE,
            last: NONE,
            size: self.len(),
            branch_height: self.height().saturating_sub(1),
            slots: 0,
        }
    }
    pub fn physical_snapshot(&self) -> Snapshot {
        let mut result = Snapshot {
            state: self.physical_state(),
            nodes: Vec::new(),
        };
        let mut previous = None;
        match &self.root {
            Root::Empty => {}
            Root::Leaf(leaf) => {
                result.leaf(leaf, &mut previous);
            }
            Root::Branch(branch) => {
                result.branch(branch, &mut previous);
            }
        }
        result.state.slots = result.nodes.len();
        result
    }
    pub fn physical_position(&self, key: K) -> CursorState {
        Cursor::bound(&self.root, key.storage(), false).physical_position()
    }
}

impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    pub fn physical_root_address(&self) -> usize {
        self.0.physical_root_address()
    }
    pub fn physical_state(&self) -> TreeState {
        self.0.physical_state()
    }
    pub fn physical_snapshot(&self) -> Snapshot {
        self.0.physical_snapshot()
    }
    pub fn physical_position(&self, key: K) -> CursorState {
        self.0.physical_position(key)
    }
}
