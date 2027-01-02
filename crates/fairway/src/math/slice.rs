use super::{exp, hyper, log};
use fearless_simd::prelude::*;

macro_rules! float_methods {
    ($t:ident, $v:ident, $m:ident;
        $($method:ident => $op:ident::$scalar:ident, $packet:ident $(<$($arg:literal),*>)?;)*
    ) => {
        impl SimdFloatSlice for [$t] {
            $(fn $method(&mut self) {
                fn run<S: Simd>(s: S, xs: &mut [$t]) {
                    s.vectorize(#[inline(always)] || {
                        #[inline(always)]
                        fn eval<S: Simd>(x: S::$v) -> S::$v {
                            $op::$m::$packet::<S, S::$v, $($($arg,)*)?>(x)
                        }
                        let mut chunks = xs.chunks_exact_mut(S::$v::LEN);
                        for chunk in chunks.by_ref() {
                            eval::<S>(S::$v::from_slice(s, chunk)).store_slice(chunk);
                        }
                        let tail = chunks.into_remainder();
                        if let Some(&first) = tail.first() {
                            let x = S::$v::from_fn(s, |i| tail.get(i).copied().unwrap_or(first));
                            tail.copy_from_slice(&eval::<S>(x).as_slice()[..tail.len()]);
                        }
                    });
                }
                fairytile::select_simd!(
                    s,
                    simd => run(s, self),
                    scalar => for x in self { *x = $op::$m::$scalar(*x); },
                )
            })*
        }
    }
}

macro_rules! float_slice {
    ($($(#[$doc:meta])* fn $method:ident => $op:ident::$scalar:ident, $packet:ident $(<$($arg:literal),*>)?;)*) => {
        /// In-place, element-wise math for `[f32]` and `[f64]`.
        ///
        /// Each call selects the SIMD backend once and handles any trailing
        /// elements. Results use Fairway's approximations, not necessarily
        /// the same rounding as the standard library.
        ///
        /// ```
        /// use fairway::prelude::*;
        /// let mut xs = [-1.0_f32, 0.0, 1.0];
        /// xs.simd_exp2_in_place();
        /// assert_eq!(xs, [0.5, 1.0, 2.0]);
        /// ```
        pub trait SimdFloatSlice {
            $($(#[$doc])* fn $method(&mut self);)*
        }
        float_methods!(f32, f32s, single; $($method => $op::$scalar, $packet $(<$($arg),*>)?;)*);
        float_methods!(f64, f64s, double; $($method => $op::$scalar, $packet $(<$($arg),*>)?;)*);
    };
}

float_slice! {
    /// Replace each x by e raised to x.
    fn simd_exp_in_place => exp::exp, vector_exp_bulk<false, false, true>;
    /// Replace each x by two raised to x.
    fn simd_exp2_in_place => exp::exp2, vector_exp_bulk<true, false, true>;
    /// Compute exp(x) − 1, retaining precision near zero.
    fn simd_exp_m1_in_place => exp::expm1, vector_expm1;
    /// Compute natural logarithms.
    fn simd_ln_in_place => log::ln, vector_log<false, 0, true>;
    /// Compute ln(1 + x), retaining precision near zero.
    fn simd_ln_1p_in_place => log::ln_1p, vector_log1p<false, true>;
    /// Compute hyperbolic tangents.
    fn simd_tanh_in_place => hyper::tanh, vector_tanh;
}
