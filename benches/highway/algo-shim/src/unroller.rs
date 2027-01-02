//! Packet units used by the pinned Highway Unroller correctness driver.
use core::{mem::MaybeUninit, num::NonZeroUsize, ops::ControlFlow, slice};

use fairytile::unroller::{Tile, Unit, run};
use fearless_simd::prelude::*;

// Outside full packets, only the active portion is read or written.
#[inline(always)]
fn load<S, V>(s: S, tile: Tile, input: &[V::Element], padding: V::Element) -> V
where
    S: Simd,
    V: SimdBase<S>,
{
    let active = tile.active(input);
    if active.len() == V::LEN {
        V::from_slice(s, active)
    } else {
        V::from_fn(s, |lane| {
            active
                .get(lane.wrapping_sub(tile.first()))
                .copied()
                .unwrap_or(padding)
        })
    }
}

struct Scan<F> {
    width: NonZeroUsize,
    matches: F,
}

impl<F: Fn(Tile) -> Option<usize>> Unit for Scan<F> {
    type Input = Option<usize>;
    type State = Option<usize>;
    type Output = Option<usize>;

    #[inline(always)]
    fn width(&self) -> NonZeroUsize {
        self.width
    }
    #[inline(always)]
    fn init(&self) -> Self::State {
        None
    }
    #[inline(always)]
    fn load(&mut self, tile: Tile) -> Self::Input {
        (self.matches)(tile)
    }
    #[inline(always)]
    fn step(&mut self, _: Tile, found: Self::Input, _: Self::State) -> Self::State {
        found
    }
    #[inline(always)]
    fn commit(&mut self, tile: Tile, found: Self::State) -> ControlFlow<Self::Output> {
        match found {
            Some(lane) => ControlFlow::Break(Some(tile.base() + lane)),
            None => ControlFlow::Continue(()),
        }
    }
    #[inline(always)]
    fn finish(self, state: Self::State) -> Self::Output {
        state
    }
}

#[inline(always)]
fn first_match<S, V>(
    s: S,
    input: &[V::Element],
    needle: V::Element,
    padding: V::Element,
) -> Option<usize>
where
    S: Simd,
    V: SimdFloat<S>,
{
    run(
        Scan {
            width: NonZeroUsize::new(V::LEN).unwrap(),
            matches: |tile: Tile| {
                // Inactive lanes compare unequal, including when needle is NaN.
                let row: V = load(s, tile, input, padding);
                let bits = row.simd_eq(V::splat(s, needle)).to_bitmask();
                (bits != 0).then(|| bits.trailing_zeros() as usize)
            },
        },
        input.len(),
    )
}

macro_rules! find {
    ($function:ident, $t:ty, $v:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $function(data: *const $t, n: usize, needle: $t) -> isize {
            // SAFETY: the pinned fixture supplies n initialized elements.
            let input = unsafe { slice::from_raw_parts(data, n) };
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || { #[inline(always)] fn native<S: Simd>(s: S, input: &[$t], needle: $t) -> Option<usize> { first_match::<S, S::$v>(s, input, needle, <$t>::NAN) } native(s, input, needle) }),
                scalar => input.iter().position(|&x| x == needle),
            ).map_or(-1, |i| i as isize)
        }
    };
}

find!(fairway_unroller_find_f32, f32, f32s);
find!(fairway_unroller_find_f64, f64, f64s);

#[unsafe(no_mangle)]
unsafe extern "C" fn fairway_unroller_find_f16(data: *const u16, n: usize, needle: u16) -> isize {
    use fairway::math::f16::{Float16, packet};

    // SAFETY: binary16 is transferred as its two-byte encoding.
    let input = unsafe { slice::from_raw_parts(data, n) };
    let needle = Float16::from_bits(needle).to_f32();
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || {
            #[inline(always)]
            fn native<S: Simd>(s: S, input: &[u16], needle: f32) -> Option<usize> {
                type Row<S> = <S as Simd>::f32s;
                run(
                    Scan {
                        width: NonZeroUsize::new(Row::<S>::LEN).unwrap(),
                        matches: |tile: Tile| {
                            let active = tile.active(input);
                            let encodings = <Row<S> as SimdFloat<S>>::Bits::from_fn(s, |i| {
                                active.get(i.wrapping_sub(tile.first())).copied()
                                    .map_or(0x7e00, u32::from)
                            });
                            let row = packet::widen::<S, Row<S>>(encodings);
                            let bits = row.simd_eq(Row::<S>::splat(s, needle)).to_bitmask();
                            (bits != 0).then(|| bits.trailing_zeros() as usize)
                        },
                    },
                    input.len(),
                )
            }
            native(s, input, needle)
        }),
        scalar => input.iter().position(|&x| Float16::from_bits(x).to_f32() == needle),
    )
    .map_or(-1, |i| i as isize)
}

struct Rows<B, L, F, C> {
    width: NonZeroUsize,
    initial: B,
    load: L,
    apply: F,
    write: C,
}

impl<A, B: Copy, L: Fn(Tile) -> A, F: Fn(A) -> B, C: FnMut(Tile, B)> Unit for Rows<B, L, F, C> {
    type Input = A;
    type State = B;
    type Output = ();

    #[inline(always)]
    fn width(&self) -> NonZeroUsize {
        self.width
    }
    #[inline(always)]
    fn init(&self) -> B {
        self.initial
    }
    #[inline(always)]
    fn load(&mut self, tile: Tile) -> A {
        (self.load)(tile)
    }
    #[inline(always)]
    fn step(&mut self, _: Tile, input: A, _: B) -> B {
        (self.apply)(input)
    }
    #[inline(always)]
    fn commit(&mut self, tile: Tile, row: B) -> ControlFlow<()> {
        (self.write)(tile, row);
        ControlFlow::Continue(())
    }
    #[inline(always)]
    fn finish(self, _: B) {}
}

#[inline(always)]
fn store<S: Simd, V: SimdBase<S>>(tile: Tile, vector: V, output: &mut [MaybeUninit<V::Element>]) {
    for (lane, out) in tile.active_mut(output).iter_mut().enumerate() {
        out.write(vector[tile.first() + lane]);
    }
}

enum Reduce {
    Sum,
    Min,
    Dot,
}

struct Reduction<'a, S, V: SimdBase<S>, const OP: u8>
where
    S: Simd,
{
    token: S,
    a: &'a [V::Element],
    b: &'a [V::Element],
    zero: V::Element,
    highest: V::Element,
}

impl<S: Simd, V: SimdFloat<S>, const OP: u8> Unit for Reduction<'_, S, V, OP> {
    type Input = (V, V);
    type State = V;
    type Output = V::Element;

    #[inline(always)]
    fn width(&self) -> NonZeroUsize {
        NonZeroUsize::new(V::LEN).unwrap()
    }
    #[inline(always)]
    fn init(&self) -> V {
        V::splat(
            self.token,
            if OP == Reduce::Min as u8 {
                self.highest
            } else {
                self.zero
            },
        )
    }
    #[inline(always)]
    fn load(&mut self, tile: Tile) -> Self::Input {
        let padding = if OP == Reduce::Min as u8 {
            self.highest
        } else {
            self.zero
        };
        let a = load(self.token, tile, self.a, padding);
        let b = if OP == Reduce::Dot as u8 {
            load(self.token, tile, self.b, self.zero)
        } else {
            a
        };
        (a, b)
    }
    #[inline(always)]
    fn step(&mut self, _: Tile, (a, b): Self::Input, state: V) -> V {
        if OP == Reduce::Min as u8 {
            state.min(a)
        } else if OP == Reduce::Dot as u8 {
            a.mul_add(b, state)
        } else {
            state + a
        }
    }
    #[inline(always)]
    fn fold(&mut self, [a, b, c, d]: [V; 4]) -> V {
        if OP == Reduce::Min as u8 {
            c.min(d).min(a.min(b))
        } else {
            (a + d) + (c + b)
        }
    }
    #[inline(always)]
    fn finish(self, state: V) -> Self::Output {
        if OP == Reduce::Min as u8 {
            state.reduce_min()
        } else {
            state.reduce_sum()
        }
    }
}

#[inline(always)]
fn dot_ops<S, T>(s: S, op: u32, a: &[T], b: &[T], out: &mut [MaybeUninit<T>], highest: T)
where
    S: Simd,
    T: SimdFloatElement,
{
    let zero = T::from(0u8);
    let len = a.len();
    let unit = || Reduction::<S, T::Native<S>, { Reduce::Sum as u8 }> {
        token: s,
        a,
        b,
        zero,
        highest,
    };
    match op {
        0 => run(
            Rows {
                width: NonZeroUsize::new(T::Native::<S>::LEN).unwrap(),
                initial: T::Native::<S>::splat(s, zero),
                load: |tile| {
                    (
                        load::<S, T::Native<S>>(s, tile, a, zero),
                        load::<S, T::Native<S>>(s, tile, b, zero),
                    )
                },
                apply: |(a, b): (T::Native<S>, T::Native<S>)| a * b,
                write: |tile, row| store::<S, T::Native<S>>(tile, row, out),
            },
            len,
        ),
        1 => {
            out[0].write(run(unit(), len));
        }
        2 => {
            out[0].write(run(
                Reduction::<S, T::Native<S>, { Reduce::Dot as u8 }> {
                    token: s,
                    a,
                    b,
                    zero,
                    highest,
                },
                len,
            ));
        }
        3 => {
            out[0].write(run(
                Reduction::<S, T::Native<S>, { Reduce::Min as u8 }> {
                    token: s,
                    a,
                    b,
                    zero,
                    highest,
                },
                len,
            ));
        }
        _ => unreachable!("unsupported original Unroller operation"),
    }
}

macro_rules! dot_entry {
    ($fn:ident, $t:ty) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $fn(op: u32, a: *const $t, b: *const $t, out: *mut $t, len: usize) {
            // SAFETY: test inputs and output are disjoint. Only binary units
            // supply b; only Multiply writes more than one element.
            let a = unsafe { slice::from_raw_parts(a, len) };
            let b = if matches!(op, 0 | 2) { unsafe { slice::from_raw_parts(b, len) } } else { &[] };
            let out = unsafe { slice::from_raw_parts_mut(out.cast::<MaybeUninit<$t>>(), if op == 0 { len } else { 1 }) };
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || dot_ops(s, op, a, b, out, <$t>::MAX)),
                scalar => match op {
                    0 => { for ((a,b),out) in a.iter().zip(b).zip(out) { out.write(a*b); } },
                    1 => { out[0].write(a.iter().sum()); },
                    2 => { out[0].write(a.iter().zip(b).map(|(a,b)| a*b).sum()); },
                    3 => { out[0].write(a.iter().copied().fold(<$t>::MAX, <$t>::min)); },
                    _ => unreachable!("unsupported original Unroller operation"),
                },
            );
        }
    };
}
dot_entry!(fairway_unroller_dot_f32, f32);
dot_entry!(fairway_unroller_dot_f64, f64);

#[inline(always)]
fn convert<S, V, U>(
    s: S,
    input: &[V::Element],
    output: &mut [MaybeUninit<U::Element>],
    f: impl Fn(S, V) -> U,
) where
    S: Simd,
    V: SimdBase<S>,
    U: SimdBase<S>,
    V::Element: Default,
    U::Element: Default,
{
    run(
        Rows {
            width: NonZeroUsize::new(V::LEN.min(U::LEN)).unwrap(),
            initial: U::splat(s, U::Element::default()),
            load: |tile| load::<S, V>(s, tile, input, V::Element::default()),
            apply: |value| f(s, value),
            write: |tile, value| store::<S, U>(tile, value, output),
        },
        input.len(),
    );
}

macro_rules! convert_entry {
    ($fn:ident, $in:ty, $out:ty, $v:ident, $u:ident, $f:expr) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $fn(input: *const $in, output: *mut $out, len: usize) {
            // SAFETY: the pinned tests pass distinct length-len input/output slices.
            let input = unsafe { slice::from_raw_parts(input, len) };
            let output = unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<$out>>(), len) };
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || {
                    #[inline(always)]
                    fn native<S: Simd>(s: S, input: &[$in], output: &mut [MaybeUninit<$out>]) {
                        convert::<S, S::$v, S::$u>(s, input, output, $f)
                    }
                    native(s,input,output)
                }),
                scalar => { for (&src, dst) in input.iter().zip(output) { dst.write(src as $out); } },
            );
        }
    };
}
convert_entry!(fairway_unroller_f32_i32, f32, i32, f32s, i32s, |_, x| x
    .to_int());
convert_entry!(fairway_unroller_i32_f32, i32, f32, i32s, f32s, |_, x| x
    .to_float());
convert_entry!(fairway_unroller_f64_i32, f64, i32, f64s, i32s, |s, x| {
    let rows: S::i64s = x.to_int_precise();
    rows.saturating_narrow(S::i64s::splat(s, 0))
});
convert_entry!(fairway_unroller_i32_f64, i32, f64, i32s, f64s, |_, x| {
    x.widen().0.to_float()
});
