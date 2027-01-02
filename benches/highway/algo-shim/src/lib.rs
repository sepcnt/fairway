//! Link the pinned Highway correctness driver to the safe Rust slice API.

use core::{ffi::c_void, mem::MaybeUninit, slice};
use fairway::SimdSlice;
use fairway::algo::{
    CopyPredicate, Equal, GreaterThan, copy, copy_if, count, count_if, fill, reverse_span,
};
use fearless_simd::prelude::*;

/// # Safety
///
/// The caller must provide a writable allocation for `count` initialized
/// elements of the integer type encoded by `kind`, with exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_unique(
    input: *mut c_void,
    count: usize,
    kind: u32,
) -> usize {
    if count == 0 {
        return 0;
    }
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: caller provides the matching, exclusively borrowed buffer.
            unsafe { slice::from_raw_parts_mut(input.cast::<$t>(), count) }
                .simd_dedup_prefix()
                .len()
        }};
    }
    match kind {
        1 => forward!(u8),
        2 => forward!(u16),
        4 => forward!(u32),
        8 => forward!(u64),
        17 => forward!(i8),
        18 => forward!(i16),
        20 => forward!(i32),
        24 => forward!(i64),
        _ => unreachable!("unsupported Highway lane type"),
    }
}

struct Odd<T>(T);

impl<T: SimdIntElement> CopyPredicate<T> for Odd<T> {
    #[inline(always)]
    fn test(&self, value: T) -> bool {
        value & self.0 == self.0
    }

    #[inline(always)]
    fn mask<S: Simd, V: SimdInt<S, Element = T>>(&self, s: S, row: V) -> V::Mask {
        (row & self.0).simd_eq(V::splat(s, self.0))
    }
}

/// # Safety
///
/// The input and output must be disjoint buffers of the indicated integer
/// type. The input must be initialized; the output exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_copy_if(
    input: *const c_void,
    count: usize,
    output: *mut c_void,
    capacity: usize,
    kind: u32,
) -> usize {
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the caller provides the buffers described above.
            let input = unsafe { slice::from_raw_parts(input.cast::<$t>(), count) };
            let output =
                unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<$t>>(), capacity) };
            copy_if(input, output, Odd(1)).expect("original CopyIf output capacity")
        }};
    }
    match kind {
        2 => forward!(u16),
        4 => forward!(u32),
        8 => forward!(u64),
        18 => forward!(i16),
        20 => forward!(i32),
        24 => forward!(i64),
        _ => unreachable!("unsupported Highway lane type"),
    }
}

macro_rules! lane_types {
    ($kind:expr, $forward:ident) => {
        match $kind {
            1 => $forward!(u8),
            2 => $forward!(u16),
            4 => $forward!(u32),
            8 => $forward!(u64),
            17 => $forward!(i8),
            18 => $forward!(i16),
            20 => $forward!(i32),
            24 => $forward!(i64),
            34 => $forward!(fairway::sort::f16),
            36 => $forward!(f32),
            40 => $forward!(f64),
            _ => unreachable!("unsupported Highway lane type"),
        }
    };
}

/// # Safety
///
/// The input and needle are live initialized values of the indicated type;
/// input covers the requested length and may be shared.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_count(
    input: *const c_void,
    len: usize,
    value: *const c_void,
    kind: u32,
    op: u32,
) -> usize {
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original case provides the typed input and needle.
            let input = unsafe { slice::from_raw_parts(input.cast::<$t>(), len) };
            let value = unsafe { *value.cast::<$t>() };
            match op {
                0 => count(input, value),
                1 => count_if(input, GreaterThan(value)),
                2 => count_if(input, Equal(value)),
                _ => unreachable!("unsupported Count forwarding operation"),
            }
        }};
    }
    lane_types!(kind, forward)
}

/// # Safety
///
/// Output has exclusive access to len correctly aligned destination slots.
/// For fill, source points to one initialized value. For copy, source points
/// to len disjoint initialized values. For reverse, output is initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_span(
    output: *mut c_void,
    source: *const c_void,
    len: usize,
    kind: u32,
    op: u32,
) {
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original test supplies storage as described by op.
            unsafe {
                let output = output.cast::<$t>();
                let source = source.cast::<$t>();
                match op {
                    0 => fill(
                        slice::from_raw_parts_mut(output.cast::<MaybeUninit<$t>>(), len),
                        *source,
                    ),
                    1 => copy(
                        slice::from_raw_parts(source, len),
                        slice::from_raw_parts_mut(output.cast::<MaybeUninit<$t>>(), len),
                    )
                    .expect("original copy output capacity"),
                    2 => reverse_span(slice::from_raw_parts_mut(output, len)),
                    _ => unreachable!("unsupported span forwarding operation"),
                }
            }
        }};
    }
    lane_types!(kind, forward)
}

#[derive(Clone, Copy)]
struct TestRelation<T> {
    value: T,
    mode: u32,
}

impl<T: Copy + PartialOrd> fairway::algo::FindPredicate<T> for TestRelation<T> {
    #[inline(always)]
    fn test(&self, lane: T) -> bool {
        match self.mode {
            0 => lane > self.value,
            1 => lane.partial_cmp(&lane).is_some(),
            2 => lane.partial_cmp(&lane).is_none(),
            3 => lane >= self.value,
            4 => lane < self.value,
            _ => unreachable!("unsupported original predicate"),
        }
    }

    #[inline(always)]
    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, s: S, row: V) -> V::Mask
    where
        T: SimdElement,
    {
        match self.mode {
            0 => row.simd_gt(V::splat(s, self.value)),
            1 => row.simd_eq(row),
            2 => row.simd_ne(row),
            3 => row.simd_ge(V::splat(s, self.value)),
            4 => row.simd_lt(V::splat(s, self.value)),
            _ => unreachable!("unsupported original predicate"),
        }
    }
}

/// # Safety
///
/// Input points to len initialized elements. Aux points to a matching typed
/// value for searching or to another initialized slice of len for comparison.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_find(
    input: *const c_void,
    len: usize,
    aux: *const c_void,
    kind: u32,
    op: u32,
    relation: u32,
) -> usize {
    use fairway::algo::{
        all_of, any_of, equal_span, find, find_if, find_last, find_last_if, none_of,
    };
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original tests pass the typed values described above.
            unsafe {
                let input = slice::from_raw_parts(input.cast::<$t>(), len);
                if op == 7 {
                    usize::from(equal_span(
                        input,
                        slice::from_raw_parts(aux.cast::<$t>(), len),
                    ))
                } else {
                    let value = *aux.cast::<$t>();
                    let cmp = TestRelation {
                        value,
                        mode: relation,
                    };
                    match op {
                        0 => find(input, value).unwrap_or(len),
                        1 => find_last(input, value).unwrap_or(len),
                        2 => find_if(input, cmp).unwrap_or(len),
                        3 => find_last_if(input, cmp).unwrap_or(len),
                        4 => usize::from(any_of(input, cmp)),
                        5 => usize::from(all_of(input, cmp)),
                        6 => usize::from(none_of(input, cmp)),
                        _ => unreachable!("unsupported original find operation"),
                    }
                }
            }
        }};
    }
    lane_types!(kind, forward)
}

/// # Safety
///
/// Input is a live, initialized slice of the indicated type and length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_is_sorted(
    input: *const c_void,
    len: usize,
    kind: u32,
    descending: bool,
) -> bool {
    use fairway::algo::{SortAscending, SortDescending, is_sorted_by};
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: original driver supplies storage of the indicated type.
            let input = unsafe { slice::from_raw_parts(input.cast::<$t>(), len) };
            if descending {
                is_sorted_by(input, SortDescending)
            } else {
                is_sorted_by(input, SortAscending)
            }
        }};
    }
    lane_types!(kind, forward)
}

/// # Safety
///
/// Input is an initialized slice. Output has two writable slots, either
/// the input lane type (value operations) or usize (index operations).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_extrema(
    input: *const c_void,
    len: usize,
    kind: u32,
    op: u32,
    output: *mut c_void,
) {
    use fairway::algo::{
        index_of_max, index_of_min, index_of_min_max, max_value, min_max_value, min_value,
    };
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original operation supplies storage as described above.
            unsafe {
                let input = slice::from_raw_parts(input.cast::<$t>(), len);
                let dst = output.cast::<$t>();
                let indices = output.cast::<usize>();
                match op {
                    0 => dst.write(min_value(input)),
                    1 => dst.add(1).write(max_value(input)),
                    2 => {
                        let (lo, hi) = min_max_value(input);
                        dst.write(lo);
                        dst.add(1).write(hi);
                    }
                    3 => indices.write(index_of_min(input).unwrap_or(len)),
                    4 => indices.add(1).write(index_of_max(input).unwrap_or(len)),
                    5 => {
                        let (lo, hi) = index_of_min_max(input).unwrap_or((len, len));
                        indices.write(lo);
                        indices.add(1).write(hi);
                    }
                    _ => unreachable!("unsupported extrema operation"),
                }
            }
        }};
    }
    lane_types!(kind, forward)
}

/// # Safety
///
/// Input is an exclusive initialized slice; old_value and new_value point
/// to live values of its lane type outside the exclusive borrow.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_replace(
    input: *mut c_void,
    len: usize,
    new_value: *const c_void,
    old_value: *const c_void,
    kind: u32,
    use_predicate: bool,
) {
    use fairway::algo::{replace, replace_if};
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original driver supplies the initialized slice and typed needles.
            unsafe {
                let input = slice::from_raw_parts_mut(input.cast::<$t>(), len);
                let (prior, next) = (*old_value.cast::<$t>(), *new_value.cast::<$t>());
                if use_predicate {
                    replace_if(input, next, Equal(prior));
                } else {
                    replace(input, prior, next);
                }
            }
        }};
    }
    lane_types!(kind, forward)
}

trait OriginalFloat: Copy + core::ops::Mul<Output = Self> {
    fn fused(a: Self, b: Self, c: Self) -> Self;
}

impl OriginalFloat for f32 {
    fn fused(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
}

impl OriginalFloat for f64 {
    fn fused(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
}

impl OriginalFloat for fairway::sort::f16 {
    fn fused(a: Self, b: Self, c: Self) -> Self {
        Self::from_f64(a.to_f64().mul_add(b.to_f64(), c.to_f64()))
    }
}

struct OriginalTransform<T>(T);

impl<T: OriginalFloat, const N: usize> fairway::algo::TransformKernel<T, N>
    for OriginalTransform<T>
{
    #[inline(always)]
    fn scalar(&self, current: T, inputs: [T; N]) -> T {
        match inputs.as_slice() {
            [] => self.0 * current,
            [a] => T::fused(self.0, current, *a),
            [a, b] => T::fused(current, *a, *b),
            _ => unreachable!("original transform arity"),
        }
    }

    #[inline(always)]
    fn vector<S: Simd, V: SimdBase<S, Element = T>>(&self, s: S, current: V, inputs: [V; N]) -> V
    where
        T: SimdElement,
    {
        if N == 0 {
            current * V::splat(s, self.0)
        } else {
            // This acceptance-only kernel expresses the original fused lane
            // operation; the production transform path is still vector-based.
            V::from_fn(s, |lane| {
                fairway::algo::TransformKernel::scalar(
                    self,
                    current[lane],
                    inputs.map(|row| row[lane]),
                )
            })
        }
    }
}

/// # Safety
///
/// Output is an exclusive initialized slice. Input pointers used by this
/// operation refer to initialized disjoint slices of the same length and type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_transform(
    output: *mut c_void,
    len: usize,
    a: *const c_void,
    b: *const c_void,
    alpha: *const c_void,
    width: u32,
    op: u32,
) {
    use fairway::algo::{transform, transform1, transform2};
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original test supplied the stated buffers for this arity.
            unsafe {
                let output = slice::from_raw_parts_mut(output.cast::<$t>(), len);
                let kernel = OriginalTransform(*alpha.cast::<$t>());
                match op {
                    0 => transform(output, kernel),
                    1 => transform1(output, slice::from_raw_parts(a.cast::<$t>(), len), kernel)
                        .expect("original transform input length"),
                    2 => transform2(
                        output,
                        slice::from_raw_parts(a.cast::<$t>(), len),
                        slice::from_raw_parts(b.cast::<$t>(), len),
                        kernel,
                    )
                    .expect("original transform input lengths"),
                    _ => unreachable!("unsupported transform arity"),
                }
            }
        }};
    }
    match width {
        2 => forward!(fairway::sort::f16),
        4 => forward!(f32),
        8 => forward!(f64),
        _ => unreachable!("unsupported original float width"),
    }
}

trait OriginalIndex: fairway::algo::GenerateElement {
    fn from_index(index: Self::Index) -> Self;
    fn doubled(index: Self::Index) -> Self;
}

macro_rules! original_index {
    ($($ty:ty),+ $(,)?) => {$(
        impl OriginalIndex for $ty {
            #[inline(always)]
            fn from_index(index: Self::Index) -> Self {
                index as Self
            }
            #[inline(always)]
            fn doubled(index: Self::Index) -> Self {
                index.wrapping_add(index) as Self
            }
        }
    )+};
}
original_index!(i8, u8, i16, u16, i32, u32, i64, u64);

struct DoubleIndex;

impl<T: OriginalIndex> fairway::algo::GenerateKernel<T> for DoubleIndex {
    #[inline(always)]
    fn scalar(&mut self, index: T::Index) -> T {
        T::doubled(index)
    }

    #[inline(always)]
    fn vector<S: Simd, V: SimdBase<S, Element = T>>(
        &mut self,
        s: S,
        indices: <T::Index as SimdIntElement>::Native<S>,
    ) -> V
    where
        T: SimdElement,
    {
        let indices = indices + indices;
        V::from_fn(s, |lane| T::from_index(indices[lane]))
    }
}

/// # Safety
///
/// Output is an exclusive, aligned allocation of len slots of the indicated
/// integer lane type. Slots need not be initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_generate(output: *mut c_void, len: usize, kind: u32) {
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: storage was allocated for this integer type and length.
            let output =
                unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<$t>>(), len) };
            fairway::algo::generate::<$t>(output, DoubleIndex);
        }};
    }
    match kind {
        1 => forward!(u8),
        2 => forward!(u16),
        4 => forward!(u32),
        8 => forward!(u64),
        17 => forward!(i8),
        18 => forward!(i16),
        20 => forward!(i32),
        24 => forward!(i64),
        _ => unreachable!("unsupported Generate lane type"),
    }
}

struct MaxVisitor<T>(T);

impl<T: PartialOrd> fairway::algo::ForeachVisitor<T> for MaxVisitor<T> {
    #[inline(always)]
    fn scalar(&mut self, lane: T) {
        if lane > self.0 {
            self.0 = lane;
        }
    }

    #[inline(always)]
    fn vector<S: Simd, V: SimdBase<S, Element = T>>(&mut self, _s: S, row: V)
    where
        T: SimdElement,
    {
        self.scalar(row.reduce_max());
    }
}

/// # Safety
///
/// Input is a shared initialized slice. Value points to an exclusive live
/// lane of the same type containing the original padding and max identity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_foreach(
    input: *const c_void,
    len: usize,
    kind: u32,
    value: *mut c_void,
) {
    macro_rules! forward {
        ($t:ty) => {{
            // SAFETY: the original test supplied a typed live slice and state.
            unsafe {
                let input = slice::from_raw_parts(input.cast::<$t>(), len);
                let initial = *value.cast::<$t>();
                let mut visitor = MaxVisitor(initial);
                fairway::algo::foreach(input, |_| initial, &mut visitor);
                value.cast::<$t>().write(visitor.0);
            }
        }};
    }
    lane_types!(kind, forward)
}

/// # Safety
///
/// Input points to the initialized source block (raw or packed); output is
/// exclusive disjoint storage for the inverse block at the same lane shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_bit_pack(
    input: *const c_void,
    output: *mut c_void,
    lanes: usize,
    size: usize,
    bits: usize,
    pack: bool,
) {
    use fairway::bit_pack::{
        Packing, pack8, pack16, pack32, pack64, unpack8, unpack16, unpack32, unpack64,
    };

    macro_rules! forward {
        ($ty:ty, $pack:ident, $unpack:ident, [$($width:literal),+], $mode:ident) => {{
            let (raw, packed) = (lanes * size * 8, lanes * bits);
            let (read, write) = if pack { (raw, packed) } else { (packed, raw) };
            // SAFETY: the original driver supplied these exact, disjoint block sizes.
            let input = unsafe { slice::from_raw_parts(input.cast::<$ty>(), read) };
            let output = unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<$ty>>(), write) };
            match bits {
                $($width => if pack {
                    forward!(@call $pack, $width, input, output, lanes, $mode)
                } else {
                    forward!(@call $unpack, $width, input, output, lanes, $mode)
                },)+
                _ => unreachable!("unsupported original bit pack width"),
            }
            .expect("original bit pack buffers");
        }};
        (@call $f:ident, $width:literal, $input:ident, $output:ident, $lanes:ident, narrow) => {
            $f::<$width>($input, $output, $lanes)
        };
        (@call $f:ident, $width:literal, $input:ident, $output:ident, $lanes:ident, wide) => {
            $f::<$width>($input, $output, $lanes, Packing::Fixed)
        };
    }
    match size {
        1 => forward!(u8, pack8, unpack8, [1, 2, 3, 4, 5, 6, 7, 8], narrow),
        2 => forward!(
            u16,
            pack16,
            unpack16,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            narrow
        ),
        4 => forward!(u32, pack32, unpack32, [1, 2, 6, 11, 16, 31, 32], wide),
        8 => forward!(
            u64,
            pack64,
            unpack64,
            [1, 5, 12, 16, 27, 31, 33, 41, 61],
            wide
        ),
        _ => unreachable!("unsupported original bit pack type"),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_base64_size(size: usize) -> usize {
    fairway::base64::encoded_size(size).expect("original representable size")
}

/// # Safety
///
/// Input and output are disjoint and valid for the lengths supplied by the
/// original driver; the source is initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_base64_encode(
    input: *const u8,
    size: usize,
    output: *mut u8,
) -> usize {
    let capacity = fairway_original_base64_size(size);
    if size == 0 {
        return 0;
    }
    // SAFETY: the original test supplies the full required buffer extent.
    let input = unsafe { slice::from_raw_parts(input, size) };
    let output = unsafe { slice::from_raw_parts_mut(output, capacity) };
    fairway::base64::encode_into(input, output)
        .expect("original encode capacity")
        .len()
}

/// # Safety
///
/// Input and output are disjoint and valid for the original test extents.
/// The source is initialized and written is a valid exclusive size slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_base64_decode(
    input: *const u8,
    size: usize,
    output: *mut u8,
    written: *mut usize,
) -> bool {
    // SAFETY: the test always supplies the exclusive output length slot.
    unsafe { written.write(0) };
    if size == 0 {
        return true;
    }
    let capacity = size / 4 * 3;
    // SAFETY: input size is nonzero; use an empty slice for a null-sized output.
    let input = unsafe { slice::from_raw_parts(input, size) };
    let output = if capacity == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(output, capacity) }
    };
    if let Ok(bytes) = fairway::base64::decode_into(input, output) {
        // SAFETY: same exclusive output size slot.
        unsafe { written.write(bytes.len()) };
        true
    } else {
        false
    }
}

/// # Safety
///
/// A nonempty original input is initialized for exactly `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_crc64(input: *const u8, size: usize, prev: u64) -> u64 {
    if size == 0 {
        return prev;
    }
    // SAFETY: the original driver supplies this initialized extent.
    let input = unsafe { slice::from_raw_parts(input, size) };
    fairway::crc::crc64_xz(input, prev)
}

/// # Safety
///
/// The source contains `size` initialized bytes and its region is separate
/// from the writable output region of MAX_MODEL_BYTES bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_ans_model(
    source: *const u8,
    size: usize,
    output: *mut u8,
) -> usize {
    use fairway::iguana::ans::{MAX_MODEL_BYTES, Model};
    let input = if size == 0 {
        &[]
    } else {
        // SAFETY: the driver owns this initialized extent.
        unsafe { slice::from_raw_parts(source, size) }
    };
    let mut bytes = [0; MAX_MODEL_BYTES];
    let written = Model::from_data(input)
        .and_then(|model| model.serialize(&mut bytes))
        .expect("original model extent");
    // SAFETY: output is writable even if it is not initially initialized.
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), output, written) };
    written
}

/// # Safety
///
/// The source contains `size` initialized bytes and output is writable for
/// the original dense table. The two regions are separate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_ans_dense(
    source: *const u8,
    size: usize,
    output: *mut u32,
) -> usize {
    use fairway::iguana::ans::deserialize_table;
    if size == 0 {
        return usize::MAX;
    }
    // SAFETY: the driver owns this initialized extent.
    let input = unsafe { slice::from_raw_parts(source, size) };
    let mut table = [0u32; 4096];
    let Some(payload) = deserialize_table(input, &mut table) else {
        return usize::MAX;
    };
    // SAFETY: the dense destination is writable, possibly uninitialized.
    unsafe { core::ptr::copy_nonoverlapping(table.as_ptr(), output, table.len()) };
    payload
}

/// # Safety
///
/// Source and scratch are disjoint regions of the given lengths. Source bytes
/// are initialized; scratch may be uninitialized. Offset is an output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_ans_encode(
    source: *const u8,
    size: usize,
    scratch: *mut u8,
    capacity: usize,
    offset: *mut usize,
) -> usize {
    let source = if size == 0 {
        &[]
    } else {
        // SAFETY: original initialized source extent.
        unsafe { slice::from_raw_parts(source, size) }
    };
    if capacity == 0 {
        return 0;
    }
    // SAFETY: the original exclusively owns the full writable scratch.
    unsafe { core::ptr::write_bytes(scratch, 0, capacity) };
    let output = unsafe { slice::from_raw_parts_mut(scratch, capacity) };
    let Some(encoded) = fairway::iguana::ans::encode(source, output) else {
        return 0;
    };
    // SAFETY: encode returns a subrange of the same scratch allocation.
    unsafe { offset.write(encoded.as_ptr().offset_from_unsigned(scratch.cast_const())) };
    encoded.len()
}

/// # Safety
///
/// The source and destination are disjoint initialized regions of the given
/// lengths, or empty with a possibly null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_ans_decode(
    source: *const u8,
    size: usize,
    output: *mut u8,
    count: usize,
) -> bool {
    if size == 0 {
        return false;
    }
    // SAFETY: original initialized source extent.
    let source = unsafe { slice::from_raw_parts(source, size) };
    let output = if count == 0 {
        &mut []
    } else {
        // SAFETY: original initialized, exclusive output extent.
        unsafe { slice::from_raw_parts_mut(output, count) }
    };
    fairway::iguana::ans::decode_simd(source, output).is_some()
}

#[derive(Default)]
pub struct IguanaTestWorkspace {
    scalar_encoder: fairway::iguana::EncodeWorkspace,
    scalar_scratch: Vec<u8>,
    parallel: Option<(usize, fairway::iguana::Workspace)>,
}

impl IguanaTestWorkspace {
    fn parallel(&mut self, workers: usize) -> Option<&mut fairway::iguana::Workspace> {
        if self.parallel.as_ref().is_none_or(|(n, _)| *n != workers) {
            self.parallel = fairway::iguana::Workspace::new(workers).map(|ws| (workers, ws));
        }
        self.parallel.as_mut().map(|(_, ws)| ws)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_workspace_size_for(size: usize, workers: usize) -> usize {
    fairway::iguana::Workspace::size_for(size, workers).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_workspace_capacity(ws: &IguanaTestWorkspace) -> usize {
    ws.parallel.as_ref().map_or(0, |(_, ws)| ws.capacity())
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_workspace_reserve(
    ws: &mut IguanaTestWorkspace,
    size: usize,
    workers: usize,
) -> bool {
    ws.parallel(workers)
        .and_then(|ws| ws.reserve(size))
        .is_some()
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_workspace_new() -> *mut IguanaTestWorkspace {
    Box::into_raw(Box::new(IguanaTestWorkspace::default()))
}

/// # Safety
///
/// The pointer must come from the corresponding allocation function and
/// ownership must not have already been transferred.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_iguana_workspace_drop(ws: *mut IguanaTestWorkspace) {
    drop(unsafe { Box::from_raw(ws) });
}

/// # Safety
///
/// A nonempty input must be initialized for its stated size. The output
/// size pointer must be valid and exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_iguana_size(
    input: *const u8,
    size: usize,
    decoded: &mut usize,
) -> bool {
    size != 0
        && fairway::iguana::decompressed_size(unsafe { slice::from_raw_parts(input, size) })
            .is_some_and(|n| {
                *decoded = n;
                true
            })
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_max_size(size: usize) -> usize {
    fairway::iguana::max_compressed_size(size).unwrap_or(0)
}

/// # Safety
///
/// Nonempty source and destination must be initialized, disjoint and valid
/// for their given extents. Workspace must be exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_iguana_decode(
    input: *const u8,
    size: usize,
    output: *mut u8,
    count: usize,
    ws: &mut IguanaTestWorkspace,
    workers: usize,
    scalar: bool,
) -> usize {
    use fairway::iguana::{decompress_scalar, decompress_simd};
    if size == 0 {
        return usize::MAX;
    }
    let input = unsafe { slice::from_raw_parts(input, size) };
    let output = if count == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(output, count) }
    };
    if workers <= 1 {
        if ws.scalar_scratch.is_empty() {
            ws.scalar_scratch.resize(2 << 20, 0);
        }
        return if scalar {
            decompress_scalar(input, output, &mut ws.scalar_scratch)
        } else {
            decompress_simd(input, output, &mut ws.scalar_scratch)
        }
        .unwrap_or(usize::MAX);
    }
    ws.parallel(workers)
        .and_then(|ws| {
            let decoder = ws.decoder()?;
            if scalar {
                decoder.decompress_scalar(input, output)
            } else {
                decoder.decompress(input, output)
            }
        })
        .unwrap_or(usize::MAX)
}

/// # Safety
///
/// Nonempty source and destination must be initialized, disjoint and valid
/// for their given extents. Workspace must be exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_iguana_encode(
    input: *const u8,
    size: usize,
    output: *mut u8,
    capacity: usize,
    ws: &mut IguanaTestWorkspace,
    workers: usize,
) -> usize {
    use fairway::iguana::compress_scalar;
    if capacity == 0 {
        return 0;
    }
    let input = if size == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(input, size) }
    };
    let output = unsafe { slice::from_raw_parts_mut(output, capacity) };
    if workers <= 1 {
        return compress_scalar(input, output, &mut ws.scalar_encoder).unwrap_or(0);
    }
    ws.parallel(workers)
        .and_then(|ws| ws.encoder()?.compress(input, output))
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn fairway_original_iguana_reserve_phase(
    ws: &mut IguanaTestWorkspace,
    size: usize,
    workers: usize,
    decode: bool,
) -> bool {
    ws.parallel(workers)
        .and_then(|ws| {
            if decode {
                ws.decoder()?.reserve(size)
            } else {
                ws.encoder()?.reserve(size)
            }
        })
        .is_some()
}

/// # Safety
/// The inputs are shared, aligned slices of `count` initialized elements
/// of the types identified by `kind` (float, double, f16, bf16, i16 or mixed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_dot(
    a: *const c_void,
    b: *const c_void,
    count: usize,
    kind: u32,
) -> f64 {
    use fairway::dot;
    macro_rules! forward {
        ($call:ident, $a:ty, $b:ty) => {{
            // SAFETY: the caller specifies both types and the logical extent.
            let (a, b) = unsafe {
                (
                    slice::from_raw_parts(a.cast::<$a>(), count),
                    slice::from_raw_parts(b.cast::<$b>(), count),
                )
            };
            dot::$call(a, b)
        }};
    }
    match kind {
        0 => f64::from(forward!(f32, f32, f32)),
        1 => forward!(f64, f64, f64),
        2 => forward!(f16, dot::F16, dot::F16).to_f64(),
        3 => f64::from(forward!(bf16, dot::Bf16, dot::Bf16)),
        4 => f64::from(forward!(i16, i16, i16)),
        5 => f64::from(forward!(f32_bf16, f32, dot::Bf16)),
        _ => unreachable!("unsupported Highway dot operands"),
    }
}

/// # Safety
/// Inputs must point to initialized arrays of the indicated types and extents.
/// The output must be aligned, writable for `rows` elements, and disjoint
/// from the inputs. A null bias denotes MatVec rather than MatVecAdd.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_matvec(
    matrix: *const core::ffi::c_void,
    vector: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    output: *mut core::ffi::c_void,
    rows: usize,
    cols: usize,
    kind: u32,
) {
    use fairway::{
        dot::{Bf16, F16},
        matvec,
    };
    macro_rules! run {
        ($name:ident, $a:ty, $b:ty, $r:ty) => {{
            let output = output.cast::<$r>();
            // Highway's AllocateAligned does not initialize output storage.
            // Initialize before borrowing it as a Rust slice.
            unsafe {
                output.write_bytes(0, rows);
                matvec::$name(
                    slice::from_raw_parts(matrix.cast::<$a>(), rows * cols),
                    slice::from_raw_parts(vector.cast::<$b>(), cols),
                    (!bias.is_null()).then(|| slice::from_raw_parts(bias.cast::<$b>(), rows)),
                    slice::from_raw_parts_mut(output, rows),
                    None,
                )
            }
            .expect("original MatVec has consistent extents");
        }};
    }
    match kind {
        0 => run!(f32, f32, f32, f32),
        1 => run!(f64, f64, f64, f64),
        2 => run!(f16, F16, F16, F16),
        3 => run!(bf16_f32, Bf16, f32, f32),
        4 => run!(bf16, Bf16, Bf16, f32),
        _ => unreachable!(),
    }
}

/// # Safety
/// `freq` and `out` are disjoint writable arrays of `n` and `n + 1` u32s
/// respectively, and the frequencies are initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_range_cumulative(freq: *mut u32, n: usize, out: *mut u32) -> bool {
    let freq = unsafe { slice::from_raw_parts_mut(freq, n) };
    let Some(prefix) = fairway::range_coder::cumulative_probs(freq) else {
        return false;
    };
    unsafe { out.copy_from_nonoverlapping(prefix.as_ptr(), prefix.len()) };
    true
}

/// # Safety
/// `prefix` is initialized for `n` u32s. `out` is writable for 4096 u32s
/// and does not overlap `prefix`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_range_table(prefix: *const u32, n: usize, out: *mut u32) {
    let prefix = unsafe { slice::from_raw_parts(prefix, n) };
    let model = fairway::range_coder::Model::from_cumulative(prefix)
        .expect("original range model is valid");
    let table = model.decode_table();
    unsafe { out.copy_from_nonoverlapping(table.as_ptr(), table.len()) };
}

/// # Safety
/// `input` and `prefix` are initialized for their respective lengths.
/// `out` is writable for `capacity` bytes and disjoint from both inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_range_encode(
    input: *const u8,
    len: usize,
    prefix: *const u32,
    n: usize,
    out: *mut u8,
    capacity: usize,
) -> usize {
    let input = unsafe { slice::from_raw_parts(input, len) };
    let prefix = unsafe { slice::from_raw_parts(prefix, n) };
    let Some(encoded) =
        fairway::range_coder::Model::from_cumulative(prefix).and_then(|m| m.encode(input))
    else {
        return 0;
    };
    if encoded.len() > capacity {
        return 0;
    }
    unsafe { out.copy_from_nonoverlapping(encoded.as_ptr(), encoded.len()) };
    encoded.len()
}

/// # Safety
/// `input` and `table` are initialized for `len` bytes and 4096 u32s.
/// `out` is initialized, writable for `n` bytes and disjoint from both inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_range_decode(
    input: *const u8,
    len: usize,
    out: *mut u8,
    n: usize,
    table: *const u32,
    simd: bool,
) -> bool {
    let entries = unsafe { slice::from_raw_parts(table, 4096) };
    // Reconstruct the original ordered intervals at the test ABI boundary.
    let mut prefix = [4096; 257];
    let mut lo = 0;
    let mut first = 0;
    while lo < entries.len() {
        let entry = entries[lo];
        let symbol = entry as u8 as usize;
        let width = (entry >> 20) as usize;
        if symbol < first || width == 0 {
            return false;
        }
        prefix[first..=symbol].fill(lo as u32);
        lo += width;
        first = symbol + 1;
    }
    let Some(model) = fairway::range_coder::Model::from_cumulative(&prefix) else {
        return false;
    };
    let input = unsafe { slice::from_raw_parts(input, len) };
    let output = unsafe { slice::from_raw_parts_mut(out, n) };
    if simd {
        model.decode(input, output).is_some()
    } else {
        model.decode_scalar(input, output).is_some()
    }
}

mod float_manip;
mod float_manip_packet;
mod image;
mod int_hash;
mod intdiv;
mod math_atan;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod math_atan_native;
mod math_atan_packet;
mod math_exp;
mod math_f16;
mod math_f16_packet;
mod math_gamma;
mod math_gamma_packet;
mod math_hyper;
mod math_hyper_packet;
mod math_hypot;
mod math_log;
mod math_log_packet;
mod math_pow;
mod math_regular;
mod math_tan;
mod math_tan_packet;
mod math_trig;
mod random;

/// # Safety
/// Four key words and `len` input bytes are initialized; `out` is writable
/// for `words` words (1, 2 or 4) and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fairway_original_highwayhash(
    key: *const u64,
    input: *const u8,
    len: usize,
    out: *mut u64,
    words: usize,
) {
    use fairway::hash::highway_hash;
    let key = unsafe { key.cast::<[u64; 4]>().read() };
    let input = unsafe { slice::from_raw_parts(input, len) };
    match words {
        1 => unsafe { out.write(highway_hash::hash64(key, input)) },
        2 => unsafe {
            out.cast::<[u64; 2]>()
                .write(highway_hash::hash128(key, input))
        },
        4 => unsafe {
            out.cast::<[u64; 4]>()
                .write(highway_hash::hash256(key, input))
        },
        _ => unreachable!(),
    }
}

mod cuckoo;
mod cuckoo2x2;
mod lemac;
mod phast;
mod shardmul;

mod unroller;

mod thread_pool;

mod stream_triad;

mod tutorial_bench;

// Highway baseline used by the linked native fixtures.
fn native_target() -> i64 {
    match fairytile::dispatch::Tier::best() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx2(_) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        fairytile::dispatch::Tier::Avx512(_) => {
            if std::is_x86_feature_detected!("avx512fp16") {
                1 << 4 // AVX3_SPR
            } else {
                1 << 6 // AVX3_ZEN4
            }
        }
        #[cfg(target_arch = "aarch64")]
        fairytile::dispatch::Tier::Neon(_) => 1 << 28,
        _ => 0,
    }
}
