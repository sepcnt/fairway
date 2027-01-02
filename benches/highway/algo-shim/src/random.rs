use core::{ffi::c_void, slice};

use fairway::random::{CachedXoshiro, VectorXoshiro};

macro_rules! variants {
    ($($name:ident = $n:literal),+ $(,)?) => {
        enum Vector {
            $($name(VectorXoshiro<$n>)),+
        }

        enum Cache {
            $($name(Box<CachedXoshiro<$n>>)),+
        }

        #[unsafe(no_mangle)]
        extern "C" fn fairway_xoshiro_create(seed: u64, thread: u64, lanes: usize) -> *mut c_void {
            Box::into_raw(Box::new(match lanes {
                $($n => Vector::$name(VectorXoshiro::new(seed, thread)),)+
                _ => unreachable!("unsupported original width"),
            })).cast()
        }

        /// Drops a uniquely owned live vector handle.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_xoshiro_drop(ptr: *mut c_void) {
            drop(unsafe { Box::from_raw(ptr.cast::<Vector>()) });
        }

        /// `ptr` is a live vector handle. `out` is writable for 4 * lanes
        /// u64s and is disjoint from the state.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_xoshiro_state(ptr: *const c_void, out: *mut u64) {
            let state = match unsafe { &*ptr.cast::<Vector>() } {
                $(Vector::$name(rng) => rng.state().as_flattened(),)+
            };
            unsafe { out.copy_from_nonoverlapping(state.as_ptr(), state.len()) };
        }

        /// `ptr` is an exclusively borrowed vector handle. `out` is a
        /// disjoint initialized buffer containing `n` f64s or u64s.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_xoshiro_fill(
            ptr: *mut c_void, out: *mut c_void, n: usize, uniform: bool,
        ) {
            if n == 0 {
                return;
            }
            match unsafe { &mut *ptr.cast::<Vector>() } {
                $(Vector::$name(rng) => {
                    if uniform {
                        rng.fill_f64(unsafe { slice::from_raw_parts_mut(out.cast(), n) });
                    } else {
                        rng.fill_u64(unsafe { slice::from_raw_parts_mut(out.cast(), n) });
                    }
                })+
            }
        }

        #[unsafe(no_mangle)]
        extern "C" fn fairway_cached_xoshiro_create(
            seed: u64, thread: u64, lanes: usize,
        ) -> *mut c_void {
            Box::into_raw(Box::new(match lanes {
                $($n => Cache::$name(Box::new(CachedXoshiro::new(seed, thread))),)+
                _ => unreachable!("unsupported original width"),
            })).cast()
        }

        /// Drops a uniquely owned live cache handle.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_cached_xoshiro_drop(ptr: *mut c_void) {
            drop(unsafe { Box::from_raw(ptr.cast::<Cache>()) });
        }

        /// `ptr` is an exclusively borrowed cache handle.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_cached_xoshiro_next(ptr: *mut c_void) -> u64 {
            match unsafe { &mut *ptr.cast::<Cache>() } {
                $(Cache::$name(rng) => rng.next_u64(),)+
            }
        }
    };
}

variants!(L1 = 1, L2 = 2, L4 = 4, L8 = 8);

use fairway::random::{AesCtrEngine, RngStream};

#[unsafe(no_mangle)]
extern "C" fn fairway_aes_ctr_create(deterministic: bool) -> *mut c_void {
    let engine = if deterministic {
        AesCtrEngine::deterministic()
    } else {
        #[cfg(any(unix, all(target_os = "wasi", target_env = "p1")))]
        {
            AesCtrEngine::from_entropy().expect("OS entropy for original AES test")
        }
        #[cfg(not(any(unix, all(target_os = "wasi", target_env = "p1"))))]
        {
            panic!("OS entropy is not wired in this adapter on this platform")
        }
    };
    Box::into_raw(Box::new(engine)).cast()
}

/// The unique handle must outlive all streams borrowed from it.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_aes_ctr_drop(engine: *mut c_void) {
    drop(unsafe { Box::from_raw(engine.cast::<AesCtrEngine>()) });
}

/// The engine is live and remains valid until the returned stream is dropped.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_aes_ctr_stream(engine: *const c_void, id: u64) -> *mut c_void {
    let engine = unsafe { &*engine.cast::<AesCtrEngine>() };
    Box::into_raw(Box::new(engine.stream(id))).cast()
}

/// Drops an owned live stream whose engine remains valid.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_aes_ctr_stream_drop(stream: *mut c_void) {
    drop(unsafe { Box::from_raw(stream.cast::<RngStream<'_>>()) });
}

/// The stream handle and borrowed engine are live; the stream is exclusive.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_aes_ctr_next(stream: *mut c_void) -> u64 {
    unsafe { &mut *stream.cast::<RngStream<'_>>() }.next_u64()
}

/// The stream handle and borrowed engine are live; the stream is exclusive.
#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_aes_ctr_normalized(stream: *mut c_void) -> f32 {
    unsafe { &mut *stream.cast::<RngStream<'_>>() }.normalized_f32()
}
