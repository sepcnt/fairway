//! Packet reducer. Each pair of input vectors feeds one vector of results.

use fearless_simd::prelude::*;

use super::{ShardMul, shard};

#[inline(always)]
pub(super) fn reduce<S: Simd>(s: S, table: &ShardMul, keys: &[u64], out: &mut [u32]) {
    let n = S::u64s::LEN;
    let mut inputs = keys.chunks_exact(2 * n);
    let mut outputs = out.chunks_exact_mut(2 * n);
    let [f0, f1, f2, f3] = table.rounds;
    let lane_table = (S::u32s::LEN == table.multipliers.len() && cfg!(target_endian = "little"))
        .then(|| S::u32s::from_slice(s, &table.multipliers));
    for (keys, out) in (&mut inputs).zip(&mut outputs) {
        let (a, b) = keys.split_at(n);
        let a = S::u64s::from_slice(s, a);
        let b = S::u64s::from_slice(s, b);
        let mut left: S::u32s = a.narrow(b);
        let mut right: S::u32s = (a >> 32).narrow(b >> 32);

        let [mixed] = f0.hash_vectors::<S, 1>([right]);
        left ^= mixed;
        let [mixed] = f1.hash_vectors::<S, 1>([left]);
        right ^= mixed;
        let [mixed] = f2.hash_vectors::<S, 1>([right]);
        left ^= mixed;
        let [mixed] = f3.hash_vectors::<S, 1>([left]);
        right ^= mixed;

        let mul = if let Some(lane_table) = lane_table {
            // Each four-byte index group selects one whole table word.
            let indices = ((left >> 28) * 0x0404_0404 + 0x0302_0100).to_bytes();
            lane_table.swizzle_dyn(indices)
        } else {
            S::u32s::from_fn(
                s,
                #[inline(always)]
                |i| table.multipliers[shard(left[i])],
            )
        };
        let lo = ((right & 0xffff) * (mul & 0xffff)) >> 16;
        let hi = ((right >> 16) * (mul >> 16)) & 0x0fff_0000;
        (left ^ (lo | hi)).store_slice(out);
    }
    table.reduce_scalar(inputs.remainder(), outputs.into_remainder());
}
