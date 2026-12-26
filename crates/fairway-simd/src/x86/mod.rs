//! Native x86 operations requiring an AVX2 or AVX-512 token.
mod bf16;
mod bytes;
mod log_reduce;
mod partition;
mod prefix;
mod scalef;
mod windows;
pub use crate::compress_store::x86::*;
pub use bf16::Avx512Bf16;
pub use bytes::{maddubs_32, maddubs_64};
pub use log_reduce::Avx512LogReduce;
pub use partition::*;
pub use prefix::*;
pub use scalef::Avx512Scale;
pub use windows::byte_windows;

#[cfg(target_arch = "x86")]
pub(crate) use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
pub(crate) use core::arch::x86_64 as arch;
