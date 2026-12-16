use core::ffi::c_void;

use fairway::image::Image;

macro_rules! images {
    ($($variant:ident: $t:ty = $size:literal),+ $(,)?) => {
        enum Handle { $($variant(Image<$t>)),+ }

        #[unsafe(no_mangle)]
        extern "C" fn fairway_image_create(x: usize, y: usize, size: usize, vector: usize) -> *mut c_void {
            let image = match size {
                $($size => Handle::$variant(Image::with_vector_bytes(x, y, vector)
                    .expect("original image dimensions and layout are supported")),)+
                _ => unreachable!(),
            };
            Box::into_raw(Box::new(image)).cast()
        }

        /// The handle is live and owned.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_image_drop(ptr: *mut c_void) {
            drop(unsafe { Box::from_raw(ptr.cast::<Handle>()) });
        }

        /// The handle is exclusively available; the returned row remains
        /// valid until the next access or drop of the handle.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_image_row(ptr: *mut c_void, y: usize) -> *mut c_void {
            match unsafe { &mut *ptr.cast::<Handle>() } {
                $(Handle::$variant(image) => image.padded_row_mut(y)
                    .expect("original row is in the image").as_mut_ptr().cast(),)+
            }
        }

        /// The handle is live and exclusively available.
        #[unsafe(no_mangle)]
        unsafe extern "C" fn fairway_image_init_padding(ptr: *mut c_void) {
            match unsafe { &mut *ptr.cast::<Handle>() } {
                $(Handle::$variant(image) => image.initialize_padding_for_unaligned_accesses(),)+
            }
        }
    };
}

images!(Byte: u8 = 1, Word: u16 = 2, Dword: u32 = 4, Qword: u64 = 8);
