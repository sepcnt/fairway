//! Thread-pool work assignment primitives.
mod epoch;
mod permutation;
mod runtime;

pub use permutation::{ShuffledIota, coprime_nonzero};
mod assignments;
pub use assignments::Assignments;
pub use epoch::{EpochGate, Wait};
pub use runtime::ThreadPool;
