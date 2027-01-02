//! Single-lane keys and their base-case policy (Highway traits-inl.h).
pub(super) mod lane16;
pub(super) mod lane32;
pub(super) mod lane64;
use fearless_simd::prelude::*;
pub(super) trait KeyLane: Ord + Copy {
    const MIN: Self;
    const MAX: Self;
    fn predecessor<const DESC: bool, const GROUP: u32>(self) -> Option<Self>;
    fn same_rank<const GROUP: u32>(self, other: Self) -> bool;
    fn boundary<const DESC: bool, const GROUP: u32>(self) -> Self;
}

macro_rules! impl_key_lane {
    ($($t:ty),+ $(,)?) => {$(
        impl KeyLane for $t {
            const MIN: Self = <$t>::MIN;
            const MAX: Self = <$t>::MAX;
            #[inline(always)]
            fn predecessor<const DESC: bool, const GROUP: u32>(self) -> Option<Self> {
                let step = (1 as $t) << GROUP;
                if DESC { self.checked_add(step) } else { self.checked_sub(step) }
            }
            #[inline(always)]
            fn same_rank<const GROUP: u32>(self, other: Self) -> bool {
                self >> GROUP == other >> GROUP
            }
            #[inline(always)]
            fn boundary<const DESC: bool, const GROUP: u32>(self) -> Self {
                let low = ((1 as $t) << GROUP) - 1;
                if DESC { self & !low } else { self | low }
            }
        }
    )+};
}
impl_key_lane!(u8, i8, u16, i32, u32, i64, u64);

/// A type-level base-case policy; only the selected physical kernel is instantiated.
pub(super) trait BaseCase<S: Simd, V: SimdBase<S>> {
    const MAX_LEN: usize = 16 * V::LEN;
    fn sort<const DESC: bool>(s: S, keys: &mut [V::Element]);
}

pub(super) struct GenericBaseCase;

impl<S: Simd, V: SimdBase<S, Element: KeyLane>> BaseCase<S, V> for GenericBaseCase {
    #[inline(always)]
    fn sort<const DESC: bool>(s: S, keys: &mut [V::Element]) {
        super::sorting_networks::sort::<S, V, DESC>(s, keys);
    }
}
