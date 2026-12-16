//! Direct sort order and tie policy for indirect sorting (Highway order.h).
use core::cmp::Ordering;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Order {
    Ascending,
    Descending,
}

impl Order {
    pub(super) fn apply(self, cmp: Ordering) -> Ordering {
        match self {
            Self::Ascending => cmp,
            Self::Descending => cmp.reverse(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ties {
    Arbitrary,
    OriginalOrder,
}

/// Instantiate the ordering once, outside the SIMD kernel.
macro_rules! with_order {
    ($order:expr, $desc:ident => $body:block) => {
        fairytile::const_bool!($desc, $order == $crate::sort::Order::Descending, $body)
    };
}
pub(crate) use with_order;
