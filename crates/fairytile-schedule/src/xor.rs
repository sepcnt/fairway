//! Logical schedules shared by the runtime facade and compile-time DSL.

/// Compose two already validated XOR permutations of the same width.
pub const fn compose_xor(first: usize, next: usize) -> usize {
    first ^ next
}

pub const fn xor_partner(lane: usize, distance: usize) -> usize {
    lane ^ distance
}

pub const fn low_endpoints(width: usize, distance: usize) -> u64 {
    let mut lane = 0;
    let mut mask = 0;
    while lane < width {
        if lane < xor_partner(lane, distance) {
            mask |= 1 << lane;
        }
        lane += 1;
    }
    mask
}
