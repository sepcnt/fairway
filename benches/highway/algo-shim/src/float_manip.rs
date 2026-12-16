//! FloatManip test ABI; each transfer retains all lanes requested by Highway.

use core::slice;
use fairway::math::float_manip::{double, single};

macro_rules! forward {
    ($mod:ident, $float:ty, $int:ty, $ilogb:ident, $logb:ident, $modf:ident, $next:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $ilogb(x: *const $float, y: *mut $int, n: usize) {
            let input = unsafe { slice::from_raw_parts(x, n) };
            let output = unsafe { slice::from_raw_parts_mut(y, n) };
            for (&x, y) in input.iter().zip(output) {
                *y = $mod::ilogb(x);
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $logb(x: *const $float, y: *mut $float, n: usize) {
            let input = unsafe { slice::from_raw_parts(x, n) };
            let output = unsafe { slice::from_raw_parts_mut(y, n) };
            for (&x, y) in input.iter().zip(output) {
                *y = $mod::logb(x);
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $modf(
            x: *const $float,
            frac: *mut $float,
            int: *mut $float,
            n: usize,
        ) {
            let input = unsafe { slice::from_raw_parts(x, n) };
            let frac = unsafe { slice::from_raw_parts_mut(frac, n) };
            let int = unsafe { slice::from_raw_parts_mut(int, n) };
            for (&x, (frac, int)) in input.iter().zip(frac.iter_mut().zip(int)) {
                (*frac, *int) = $mod::modf(x);
            }
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $next(
            from: *const $float,
            to: *const $float,
            y: *mut $float,
            n: usize,
        ) {
            let from = unsafe { slice::from_raw_parts(from, n) };
            let to = unsafe { slice::from_raw_parts(to, n) };
            let output = unsafe { slice::from_raw_parts_mut(y, n) };
            for ((&a, &b), y) in from.iter().zip(to).zip(output) {
                *y = $mod::next_after(a, b);
            }
        }
    };
}

forward!(
    single,
    f32,
    i32,
    fairway_ilogb_f32,
    fairway_logb_f32,
    fairway_modf_f32,
    fairway_nextafter_f32
);
forward!(
    double,
    f64,
    i64,
    fairway_ilogb_f64,
    fairway_logb_f64,
    fairway_modf_f64,
    fairway_nextafter_f64
);
