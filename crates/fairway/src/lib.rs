//! Safe, runtime-dispatched counterparts to Highway contrib algorithms.
#![forbid(unsafe_code)]

// Static backends need no target-feature trampoline.
macro_rules! typed_kernel {
    (@type Portable) => { fairytile::dispatch::Portable };
    (@type $backend:ident) => { fearless_simd::$backend };
    (Portable, $kernel:item) => {
        use fairytile::dispatch::Portable;
        $kernel
    };
    ($backend:ident, $($kernel:tt)*) => {
        fearless_simd::kernel!($($kernel)*);
    };
}

pub mod algo;
pub mod base64;
pub mod bit_pack;
pub mod btree;
pub mod crc;
pub mod delta;
pub mod dot;
pub mod float_distribution;
pub mod game_of_life;
pub mod hash;
pub mod iguana;
pub mod image;
pub mod intdiv;
pub mod mandelbrot;
pub mod math;
pub mod matvec;
pub mod random;
pub mod range_coder;
pub mod sort;
pub mod stream_triad;
pub mod sum;
pub mod sum_hex;
pub mod thread_pool;
