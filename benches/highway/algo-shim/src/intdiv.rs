use core::ffi::c_void;
use core::slice;

use fairway::intdiv::Divisor;

macro_rules! plans {
    ($($variant:ident: $t:ty = $kind:literal),* $(,)?) => {
        enum Plan {
            $($variant(Divisor<$t>)),*
        }

        /// # Safety
        /// The input and output pointers refer to the indicated integer type;
        /// the input is initialized and nonzero. The shift pointer is writable.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn fairway_intdiv_create(
            input: *const c_void,
            output: *mut c_void,
            kind: u32,
            shift: *mut i32,
        ) -> *mut c_void {
            let plan = match kind {
                $($kind => {
                    let input = unsafe { input.cast::<$t>().read() };
                    let divisor = Divisor::<$t>::new(input).expect("original divisor is nonzero");
                    let power = divisor.power_of_two_shift().map_or(-1, |s| s as i32);
                    unsafe {
                        output.cast::<$t>().write(divisor.get());
                        shift.write(power);
                    }
                    Plan::$variant(divisor)
                }),*
                _ => unreachable!(),
            };
            Box::into_raw(Box::new(plan)).cast()
        }

        /// # Safety
        /// The plan is live and `values` is an exclusive initialized array
        /// of the matching integer type and given length.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn fairway_intdiv_apply(
            plan: *const c_void,
            values: *mut c_void,
            len: usize,
            floor: bool,
        ) {
            match unsafe { &*plan.cast::<Plan>() } {
                $(Plan::$variant(divisor) => {
                    let xs = unsafe { slice::from_raw_parts_mut(values.cast::<$t>(), len) };
                    if floor {
                        divisor.floor_slice(xs);
                    } else {
                        divisor.divide_slice(xs);
                    }
                }),*
            }
        }

        /// # Safety
        /// The handle is uniquely owned and was returned by create.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn fairway_intdiv_drop(plan: *mut c_void) {
            drop(unsafe { Box::from_raw(plan.cast::<Plan>()) });
        }
    };
}

plans! {
    U8: u8 = 1, U16: u16 = 2, U32: u32 = 4, U64: u64 = 8,
    I8: i8 = 9, I16: i16 = 10, I32: i32 = 12, I64: i64 = 16,
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_intdiv_div128(high: u64, divisor: u64) -> u64 {
    fairway::intdiv::div128_high_by(high, divisor).expect("original quotient fits in 64 bits")
}
