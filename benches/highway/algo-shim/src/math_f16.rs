//! Pinned f16 correctness bridge; the ABI exposes only IEEE binary16 bits.
use core::slice;
use fairway::math::f16::{self, Float16};

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_unary(op: u32, x: *const u16, out: *mut u16, n: usize) {
    // SAFETY: supplied by the test fixture as disjoint n-lane arrays.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let out = unsafe { slice::from_raw_parts_mut(out, n) };
    let kernel = match op {
        0 => f16::acos,
        1 => f16::acosh,
        2 => f16::asin,
        3 => f16::asinh,
        4 => f16::atan,
        5 => f16::atanh,
        6 => f16::cbrt,
        7 => f16::cos,
        8 => f16::cosh,
        9 => f16::erf,
        10 => f16::exp,
        11 => f16::exp2,
        12 => f16::expm1,
        13 => f16::ln,
        14 => f16::log10,
        15 => f16::ln_1p,
        16 => f16::log2,
        17 => f16::log_gamma,
        18 => f16::sin,
        19 => f16::sinh,
        20 => f16::tan,
        21 => f16::tanh,
        22 => f16::tgamma,
        23 => f16::cbrt_no_subnormals,
        _ => unreachable!("pinned unary f16 operation"),
    };
    for (&x, out) in x.iter().zip(out) {
        *out = kernel(Float16::from_bits(x)).to_bits();
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_binary(
    op: u32,
    a: *const u16,
    b: *const u16,
    out: *mut u16,
    n: usize,
) {
    // SAFETY: supplied by the test fixture as three disjoint n-lane arrays.
    let a = unsafe { slice::from_raw_parts(a, n) };
    let b = unsafe { slice::from_raw_parts(b, n) };
    let out = unsafe { slice::from_raw_parts_mut(out, n) };
    let kernel = match op {
        0 => f16::atan2,
        1 => f16::hypot,
        2 => f16::pow,
        _ => unreachable!("pinned binary f16 operation"),
    };
    for ((&a, &b), out) in a.iter().zip(b).zip(out) {
        *out = kernel(Float16::from_bits(a), Float16::from_bits(b)).to_bits();
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_math_f16_sincos(
    x: *const u16,
    sine: *mut u16,
    cosine: *mut u16,
    n: usize,
) {
    // SAFETY: the two output spans and input are disjoint.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let sine = unsafe { slice::from_raw_parts_mut(sine, n) };
    let cosine = unsafe { slice::from_raw_parts_mut(cosine, n) };
    for ((&bits, sine), cosine) in x.iter().zip(sine).zip(cosine) {
        let (s, c) = f16::sin_cos(Float16::from_bits(bits));
        *sine = s.to_bits();
        *cosine = c.to_bits();
    }
}
