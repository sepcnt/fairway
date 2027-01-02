//! Publish team commands without lost wakes, using a changing epoch.

use core::{
    hint::spin_loop,
    sync::atomic::{AtomicU32, Ordering},
};
use std::thread::{self, Thread};

/// How helpers wait for a new command.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Wait {
    /// Park the helper until the publisher unparks it.
    #[default]
    Block,
    /// All helpers poll a single published epoch.
    SharedSpin,
    /// Each helper polls its own cache line.
    SeparateSpin,
}

#[repr(align(64))]
struct Slot(AtomicU32);

/// Release/acquire handoff from one publisher to its team.
///
/// Only one command may be outstanding. All helpers must consume the current
/// epoch before the publisher advances again. Use wrapping epoch increments.
pub struct EpochGate {
    shared: Slot,
    separate: Box<[Slot]>,
}

impl EpochGate {
    /// Allocate one slot per helper (not including the publishing caller).
    pub fn new(helpers: usize) -> Self {
        Self {
            shared: Slot(AtomicU32::new(0)),
            separate: (0..helpers).map(|_| Slot(AtomicU32::new(0))).collect(),
        }
    }

    /// Publish the command to the waiting helpers. For blocking waits, pass
    /// the handles of all helpers, collected before publishing.
    pub fn wake(&self, epoch: u32, mode: Wait, parked: &[Thread]) {
        match mode {
            Wait::Block => {
                self.shared.0.store(epoch, Ordering::Release);
                for thread in parked {
                    thread.unpark();
                }
            }
            Wait::SharedSpin => self.shared.0.store(epoch, Ordering::Release),
            Wait::SeparateSpin => {
                for slot in &self.separate {
                    slot.0.store(epoch, Ordering::Release);
                }
            }
        }
    }

    // Only for the currently idle layout, before changing policy.
    pub(super) fn prepare(&self, previous: u32, mode: Wait) {
        if mode == Wait::SeparateSpin {
            for slot in &self.separate {
                slot.0.store(previous, Ordering::Relaxed);
            }
        } else {
            self.shared.0.store(previous, Ordering::Relaxed);
        }
    }

    /// Wait for the specified command. A blocking helper's park token must
    /// be reserved for this protocol; the epoch still filters spurious wakes.
    pub fn wait(&self, helper: usize, epoch: u32, mode: Wait) {
        match mode {
            Wait::Block => {
                while self.shared.0.load(Ordering::Acquire) != epoch {
                    thread::park();
                }
            }
            Wait::SharedSpin => spin_until(&self.shared, epoch),
            Wait::SeparateSpin => spin_until(&self.separate[helper], epoch),
        }
    }
}

#[inline]
fn spin_until(slot: &Slot, epoch: u32) {
    while slot.0.load(Ordering::Acquire) != epoch {
        spin_loop();
    }
}
