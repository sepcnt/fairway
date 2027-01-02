//! Floating-point primitives and approximation kernels.

pub mod cbrt;
pub mod erf;
pub mod exp;
#[cfg(feature = "half")]
pub mod f16;
pub mod float_manip;
pub mod gamma;
pub mod hyper;
pub mod log;
pub mod pow;
pub mod trig;

mod slice;
pub use slice::SimdFloatSlice;
