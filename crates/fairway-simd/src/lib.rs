//! Fairway-specific SIMD operations. CPU tokens prove instruction availability;
//! memory operations take bounded slices and keep raw pointers inside the kernel.
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

mod binary16;
mod native;
mod partition;
mod word_table;
pub use binary16::{round_f16, widen_f16};
pub use native::Native;
pub use partition::Partition;
pub use word_table::{QwordTable, WordTable};

mod compress_store;
pub use compress_store::CompressDestination;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub use x86::Avx512Bf16;

#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_bf16;
#[cfg(target_arch = "aarch64")]
pub use neon_bf16::NeonBf16;

#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
))]
mod clmul;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
))]
pub use clmul::ClMul;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod aes;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub use aes::{Aes, AesBlock};

#[cfg(target_arch = "aarch64")]
mod aes_aarch64;
#[cfg(target_arch = "aarch64")]
pub use aes_aarch64::Aes;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aes_aarch64_block;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub use aes_aarch64_block::AesBlock;

#[cfg(target_arch = "x86_64")]
pub use aes::{AesPair, AesPairBlock};

/// Hint that a borrowed value will be read soon. No-op without SSE.
#[inline(always)]
pub fn prefetch_read<T>(value: &T) {
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    use core::arch::x86 as arch;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64 as arch;

    #[cfg(target_feature = "sse")]
    // SAFETY: the compilation target provides SSE and the borrow is live.
    unsafe {
        arch::_mm_prefetch::<{ arch::_MM_HINT_T0 }>(core::ptr::from_ref(value).cast());
    }
    #[cfg(not(target_feature = "sse"))]
    let _ = value;
}
