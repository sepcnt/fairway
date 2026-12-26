//! Select typed SIMD implementations without exposing target tests to kernels.

#[doc(hidden)]
pub use fearless_simd as backend;

/// The enabled backend under the current dispatch policy.
#[derive(Clone, Copy)]
pub enum Tier {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512(backend::Avx512),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2(backend::Avx2),
    #[cfg(target_arch = "aarch64")]
    Neon(backend::Neon),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm(backend::WasmSimd128),
    Scalar,
}

// One policy for production and benchmark labels. Emit branches directly
// for kernels: building a Tier and immediately matching it can leave a
// redundant discriminant remap in optimized code.
/// Select a typed kernel with the native, forced-AVX2 or scalar policy.
/// Only the matching target's kernel expressions are emitted. Use `simd`
/// for a generic kernel shared by all vector backends.
/// Omit the AVX-512 arm for an AVX2-width kernel, or use `portable`
/// for the same Neon and Wasm body. After an explicit neon arm, use
/// portable for a generic kernel or wasm for a SIMD128-specific one.
/// Supply `level` if already detected.
#[macro_export]
macro_rules! select_simd {
    ($token:ident,
        $(level = $level:expr,)?
        simd => $kernel:expr,
        scalar => $scalar:expr $(,)?) => {
        $crate::select_simd!(
            $token,
            $(level = $level,)?
            avx512 => $kernel,
            avx2 => $kernel,
            portable => $kernel,
            scalar => $scalar,
        )
    };
    ($token:ident,
        $(level = $level:expr,)?
        $(avx512 => $avx512:expr,)?
        avx2 => $avx2:expr,
        portable => $portable:expr,
        scalar => $scalar:expr $(,)?) => {
        $crate::select_simd!(
            $token,
            $(level = $level,)?
            $(avx512 => $avx512,)?
            avx2 => $avx2,
            neon => $portable,
            portable => $portable,
            scalar => $scalar,
        )
    };
    ($token:ident,
        $(level = $level:expr,)?
        $(avx512 => $avx512:expr,)?
        avx2 => $avx2:expr,
        neon => $neon:expr,
        $kind:ident => $wasm:expr,
        scalar => $scalar:expr $(,)?) => {{
        let level = $crate::select_simd!(@level $($level)?);
        '__fairytile_tier: {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                $(if !$crate::dispatch::FORCE_AVX2 && let Some($token) = level.as_avx512() {
                    break '__fairytile_tier $avx512;
                })?
                if let Some($token) = level.as_avx2() {
                    break '__fairytile_tier $avx2;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if let Some($token) = level.as_neon() {
                break '__fairytile_tier $neon;
            }
            $crate::select_simd!(@$kind level, $token, '__fairytile_tier, $wasm);
            let _ = level;
            $scalar
        }
    }};
    (@wasm $level:ident, $token:ident, $exit:lifetime, $body:expr) => {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some($token) = $level.as_wasm_simd128() {
            break $exit $body;
        }
    };
    (@portable $level:ident, $token:ident, $exit:lifetime, $body:expr) => {
        // Wasm chooses its backend at compile time. Keep the portable
        // expression type-checked against Fallback without instantiating
        // scalarized vector kernels, even in unoptimized builds.
        #[cfg(target_arch = "wasm32")]
        if cfg!(target_feature = "simd128")
            && let $crate::dispatch::PortableLevel($token) = $level
        {
            break $exit $body;
        }
    };
    (@level $level:expr) => { $level };
    (@level) => { $crate::dispatch::backend::Level::new() };
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[doc(hidden)]
pub use backend::{Fallback as Portable, Level::Fallback as PortableLevel};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[doc(hidden)]
pub use backend::{Level::WasmSimd128 as PortableLevel, WasmSimd128 as Portable};

#[doc(hidden)]
pub const FORCE_AVX2: bool = cfg!(feature = "internal-force-avx2");

impl Tier {
    /// Report the selected backend without invoking a kernel.
    #[inline(always)]
    pub fn best() -> Self {
        crate::select_simd!(
            token,
            avx512 => Self::Avx512(token),
            avx2 => Self::Avx2(token),
            neon => Self::Neon(token),
            wasm => Self::Wasm(token),
            scalar => Self::Scalar
        )
    }
}

/// Instantiate a block with a literal boolean, evaluating the selector once.
#[macro_export]
macro_rules! const_bool {
    ($flag:ident, $condition:expr, $body:block) => {
        match $condition {
            false => {
                const $flag: bool = false;
                $body
            }
            true => {
                const $flag: bool = true;
                $body
            }
        }
    };
}
