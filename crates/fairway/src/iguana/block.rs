//! Framing and execution of Iguana container commands.

use std::{alloc::Allocator, ops::Range};

use super::{CHUNK, ans};

const MAX_SIZE: usize = 1 << 30;
const STREAMS: usize = 6;
const WORKER_SCRATCH: usize = 2 << 20;
// Legal wider commands still use the single worst-case arena, with
// the same per-chunk history boundary.
const CHUNK_SCRATCH: usize = super::encode::FULL_CHUNK_STREAM_LIMIT;
type EntropyDecoder = fn(&[u8], &mut [u8]) -> Option<()>;

/// Upper bound on the encoded block length.
pub const fn max_compressed_size(size: usize) -> Option<usize> {
    if size > MAX_SIZE {
        None
    } else {
        Some(size + 128)
    }
}

/// Parse the declared output size, without allocating or expanding the block.
pub fn decompressed_size(input: &[u8]) -> Option<usize> {
    let mut rest = input;
    header(&mut rest)
}

fn header(input: &mut &[u8]) -> Option<usize> {
    let size = control_length(input)?;
    (size <= MAX_SIZE && (size != 0 || input.is_empty())).then_some(size)
}

fn control_length(input: &mut &[u8]) -> Option<usize> {
    let mut value = 0u64;
    for _ in 0..10 {
        let byte = take_back(input)?;
        value = value.checked_mul(128)?.checked_add(u64::from(byte & 127))?;
        if byte & 128 != 0 {
            return usize::try_from(value).ok();
        }
    }
    None
}

fn take_back(input: &mut &[u8]) -> Option<u8> {
    let (&byte, rest) = input.split_last()?;
    *input = rest;
    Some(byte)
}

fn take<'a>(input: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (bytes, rest) = input.split_at_checked(count)?;
    *input = rest;
    Some(bytes)
}

fn bytes<const N: usize>(input: &mut &[u8]) -> Option<[u8; N]> {
    let (value, rest) = input.split_first_chunk::<N>()?;
    *input = rest;
    Some(*value)
}

fn stream_length(input: &mut &[u8]) -> Option<usize> {
    let [tag] = bytes(input)?;
    match tag {
        254 => {
            let [a, b] = bytes(input)?.map(usize::from);
            Some(a + b * 254)
        }
        255 => {
            let [a, b, c] = bytes(input)?.map(usize::from);
            Some(a + (b + c * 254) * 254)
        }
        n => Some(usize::from(n)),
    }
}

struct BlockReader<'a> {
    remaining: &'a [u8],
    payload: usize,
}

impl BlockReader<'_> {
    fn take_payload(&mut self, count: usize) -> Option<Range<usize>> {
        take(&mut self.remaining, count)?;
        let start = self.payload;
        self.payload += count;
        Some(start..self.payload)
    }

    fn command(&mut self) -> Option<(Command, bool)> {
        let tag = take_back(&mut self.remaining)?;
        let command = match tag & 127 {
            0 => {
                let size = control_length(&mut self.remaining)?;
                Command::Raw(self.take_payload(size)?)
            }
            1 => {
                let mode = control_length(&mut self.remaining)?;
                let mut lengths = [0; STREAMS];
                let mut total = 0usize;
                for count in &mut lengths {
                    *count = control_length(&mut self.remaining)?;
                    total = total.checked_add(*count)?;
                    if total > MAX_SIZE {
                        return None;
                    }
                }

                let mut streams = std::array::from_fn(|_| StreamDesc::default());
                for (i, (stream, count)) in streams.iter_mut().zip(lengths).enumerate() {
                    *stream = match (mode >> (4 * i)) & 15 {
                        0 => StreamDesc {
                            payload: self.take_payload(count)?,
                            decoded: None,
                        },
                        1 => {
                            let size = control_length(&mut self.remaining)?;
                            StreamDesc {
                                payload: self.take_payload(size)?,
                                decoded: Some(count),
                            }
                        }
                        _ => return None,
                    };
                }
                Command::Lz(streams)
            }
            2 => {
                let count = control_length(&mut self.remaining)?;
                let size = control_length(&mut self.remaining)?;
                Command::Ans {
                    payload: self.take_payload(size)?,
                    count,
                }
            }
            _ => return None,
        };
        Some((command, tag & 128 != 0))
    }
}

#[derive(Default)]
struct StreamDesc {
    payload: Range<usize>,
    decoded: Option<usize>,
}

enum Command {
    Raw(Range<usize>),
    Ans { payload: Range<usize>, count: usize },
    Lz([StreamDesc; STREAMS]),
}

impl Command {
    fn matches_chunk(&self, count: usize) -> bool {
        match self {
            Self::Raw(payload) => payload.len() == count,
            Self::Ans { count: decoded, .. } => *decoded == count,
            Self::Lz(_) => true,
        }
    }

    fn scratch_bytes(&self) -> usize {
        match self {
            // The parser has already bounded the sum of all stream sizes.
            Self::Lz(streams) => streams.iter().filter_map(|stream| stream.decoded).sum(),
            // Raw and ANS-only commands write straight into the output.
            _ => 0,
        }
    }

    #[inline]
    fn decode_chunk(
        &self,
        input: &[u8],
        dst: &mut [u8],
        scratch: &mut [u8],
        decode_entropy: EntropyDecoder,
    ) -> Option<()> {
        let mut pos = 0;
        self.decode(input, dst, &mut pos, scratch, decode_entropy)?;
        (pos == dst.len()).then_some(())
    }

    fn decode(
        &self,
        input: &[u8],
        output: &mut [u8],
        pos: &mut usize,
        mut scratch: &mut [u8],
        decode_entropy: EntropyDecoder,
    ) -> Option<()> {
        match self {
            Self::Raw(payload) => append(output, pos, &input[payload.clone()]),
            Self::Ans { payload, count } => {
                let decoded = output.get_mut(*pos..)?.get_mut(..*count)?;
                decode_entropy(&input[payload.clone()], decoded)?;
                *pos += count;
                Some(())
            }
            Self::Lz(descs) => {
                let mut streams: [&[u8]; STREAMS] = [&[]; STREAMS];
                for (stream, desc) in streams.iter_mut().zip(descs) {
                    let payload = &input[desc.payload.clone()];
                    *stream = if let Some(count) = desc.decoded {
                        let (dst, rest) = scratch.split_at_mut_checked(count)?;
                        scratch = rest;
                        decode_entropy(payload, dst)?;
                        dst
                    } else {
                        payload
                    };
                }
                decode_lz(streams, output, pos)
            }
        }
    }
}

/// Decode a block and return the written prefix of the destination.
/// Scratch is allocated as needed for the current command. For repeated
/// calls, [`ParallelDecoder`] can retain its scratch across blocks.
/// A malformed block or a short destination returns `None`; in that case
/// the destination may be partially written.
pub fn decompress_into<'a>(input: &[u8], output: &'a mut [u8]) -> Option<&'a mut [u8]> {
    let n = decompress_serial(input, output, &mut Vec::new(), ans::decode_simd)?;
    Some(&mut output[..n])
}

/// Decode a block into a new vector. The header determines the allocation
/// (up to 1 GiB). Use [`decompress_into`] to bound output storage.
pub fn decompress(input: &[u8]) -> Option<Vec<u8>> {
    decompress_in(input, std::alloc::Global)
}

/// Allocate both the result and serial decode scratch in `alloc`.
pub fn decompress_in<A: Allocator + Clone>(input: &[u8], alloc: A) -> Option<Vec<u8, A>> {
    let mut remaining = input;
    let mut output = Vec::new_in(alloc.clone());
    grow_scratch(&mut output, header(&mut remaining)?)?;
    decode_commands(
        input,
        remaining,
        &mut output,
        &mut Vec::new_in(alloc),
        ans::decode_simd,
    )?;
    Some(output)
}

/// Decode a complete block serially into a caller-owned output.
/// Scratch only holds entropy-decoded LZ streams of the current command.
/// An error may leave a partial output; only trust the returned byte count.
pub fn decompress_scalar(input: &[u8], output: &mut [u8], scratch: &mut [u8]) -> Option<usize> {
    decompress_serial(input, output, scratch, ans::decode)
}

/// Decode a complete block serially, with SIMD entropy decoding when available.
pub fn decompress_simd(input: &[u8], output: &mut [u8], scratch: &mut [u8]) -> Option<usize> {
    decompress_serial(input, output, scratch, ans::decode_simd)
}

trait DecodeScratch {
    fn for_command(&mut self, command: &Command) -> Option<&mut [u8]>;
}

impl DecodeScratch for [u8] {
    fn for_command(&mut self, _: &Command) -> Option<&mut [u8]> {
        Some(self)
    }
}

impl<A: Allocator> DecodeScratch for Vec<u8, A> {
    fn for_command(&mut self, command: &Command) -> Option<&mut [u8]> {
        let needed = command.scratch_bytes();
        if needed > WORKER_SCRATCH {
            return None;
        }
        grow_scratch(self, needed)?;
        Some(self)
    }
}

fn grow_scratch(scratch: &mut Vec<u8, impl Allocator>, needed: usize) -> Option<()> {
    if needed > scratch.len() {
        scratch.try_reserve_exact(needed - scratch.len()).ok()?;
        scratch.resize(needed, 0);
    }
    Some(())
}

fn decompress_serial<S: DecodeScratch + ?Sized>(
    input: &[u8],
    output: &mut [u8],
    scratch: &mut S,
    decode_entropy: EntropyDecoder,
) -> Option<usize> {
    let mut remaining = input;
    let total = header(&mut remaining)?;
    let output = output.get_mut(..total)?;
    decode_commands(input, remaining, output, scratch, decode_entropy)
}

fn decode_commands<S: DecodeScratch + ?Sized>(
    input: &[u8],
    remaining: &[u8],
    output: &mut [u8],
    scratch: &mut S,
    decode_entropy: EntropyDecoder,
) -> Option<usize> {
    let total = output.len();
    if total == 0 {
        return Some(0);
    }
    let mut reader = BlockReader {
        remaining,
        payload: 0,
    };
    let mut pos = 0;
    loop {
        let before = pos;
        let (command, last) = reader.command()?;
        command.decode(
            input,
            output,
            &mut pos,
            scratch.for_command(&command)?,
            decode_entropy,
        )?;
        if pos == before {
            return None;
        }
        if last {
            return (pos == total && reader.remaining.is_empty()).then_some(pos);
        }
    }
}

/// Reusable worker scratch for decoding independently framed chunks.
pub struct ParallelDecoder<A: Allocator = std::alloc::Global> {
    pool: super::ChunkPool,
    scratch: Vec<Vec<u8, A>, A>,
    commands: Vec<Command, A>,
    reserved_parallel: bool,
}

impl ParallelDecoder {
    /// Count the caller as one of the requested workers.
    pub fn new(workers: usize) -> Option<Self> {
        Self::new_in(workers, std::alloc::Global)
    }
}

impl<A: Allocator + Clone + Send> ParallelDecoder<A> {
    /// Allocate the per-worker buffers and chunk metadata in `alloc`.
    pub fn new_in(workers: usize, alloc: A) -> Option<Self> {
        Some(Self::with_pool(
            workers,
            super::ChunkPool::new(workers)?,
            alloc,
        ))
    }

    /// Allocator for the worker buffers.
    pub fn allocator(&self) -> &A {
        self.scratch.allocator()
    }

    pub(super) fn with_pool(workers: usize, pool: super::ChunkPool, alloc: A) -> Self {
        Self {
            pool,
            scratch: crate::collect_in(
                (0..workers).map(|_| Vec::new_in(alloc.clone())),
                alloc.clone(),
            ),
            commands: Vec::new_in(alloc),
            reserved_parallel: false,
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.scratch.iter().map(Vec::capacity).sum::<usize>()
            + self.commands.capacity() * size_of::<Command>()
    }

    pub(super) fn size_for(size: usize, workers: usize) -> Option<usize> {
        let count = size.div_ceil(CHUNK);
        if count <= 1 || workers == 1 {
            Some(WORKER_SCRATCH)
        } else {
            (workers.min(count) - 1)
                .checked_mul(CHUNK_SCRATCH)?
                .checked_add(WORKER_SCRATCH + count * size_of::<Command>())
        }
    }

    /// Reserve command descriptors and per-worker scratch for an output size.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        max_compressed_size(size)?;
        let count = size.div_ceil(CHUNK);
        grow_scratch(&mut self.scratch[0], WORKER_SCRATCH)?;
        if count > 1 && self.scratch.len() > 1 {
            self.commands
                .try_reserve_exact(count.saturating_sub(self.commands.len()))
                .ok()?;
            self.reserve_worker_scratch(count.min(self.scratch.len()), CHUNK_SCRATCH)?;
            self.reserved_parallel = true;
        }
        Some(())
    }

    fn reserve_worker_scratch(&mut self, active: usize, needed: usize) -> Option<()> {
        for scratch in &mut self.scratch[..active] {
            grow_scratch(scratch, needed)?;
        }
        Some(())
    }

    /// Decode fixed-size chunks in parallel, or arbitrary framing serially.
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Option<usize> {
        self.decode_with(input, output, ans::decode_simd)
    }

    /// Decode with the same worker policy, but keep the entropy kernel scalar.
    pub fn decompress_scalar(&mut self, input: &[u8], output: &mut [u8]) -> Option<usize> {
        self.decode_with(input, output, ans::decode)
    }

    fn decode_with(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        decode_entropy: EntropyDecoder,
    ) -> Option<usize> {
        let mut remaining = input;
        let total = header(&mut remaining)?;
        let output = output.get_mut(..total)?;
        if total == 0 {
            return Some(0);
        }
        let count = total.div_ceil(CHUNK);
        let needed = if count > 1 && self.scratch.len() > 1 {
            self.commands
                .try_reserve_exact(count.saturating_sub(self.commands.len()))
                .ok()?;
            self.parse_chunks(
                BlockReader {
                    remaining,
                    payload: 0,
                },
                total,
                count,
            )
        } else {
            None
        };
        let Some(needed) = needed else {
            return decompress_serial(input, output, &mut self.scratch[0], decode_entropy);
        };
        if self.reserved_parallel && needed > CHUNK_SCRATCH {
            let scratch = &mut self.scratch[0];
            // Keep the same chunk boundaries even when sharing the large
            // arena. Later commands must not read history from earlier chunks.
            for (dst, command) in output.chunks_mut(CHUNK).zip(&self.commands) {
                command.decode_chunk(input, dst, scratch, decode_entropy)?;
            }
            return Some(total);
        }
        let active = count.min(self.scratch.len());
        self.reserve_worker_scratch(active, needed)?;
        self.pool.run_chunks(
            &mut self.scratch[..active],
            output.chunks_mut(CHUNK).zip(&self.commands),
            |scratch, (dst, command)| command.decode_chunk(input, dst, scratch, decode_entropy),
        )?;
        Some(total)
    }

    fn parse_chunks(
        &mut self,
        mut reader: BlockReader<'_>,
        total: usize,
        count: usize,
    ) -> Option<usize> {
        self.commands.clear();
        let mut needed = 0;
        for i in 0..count {
            let (command, last) = reader.command()?;
            let bytes = command.scratch_bytes();
            if last != (i + 1 == count)
                || !command.matches_chunk(CHUNK.min(total - i * CHUNK))
                || bytes > WORKER_SCRATCH
            {
                return None;
            }
            needed = needed.max(bytes);
            self.commands.push(command);
        }
        reader.remaining.is_empty().then_some(needed)
    }
}

fn decode_lz(
    [
        tokens,
        mut off16,
        mut off24,
        mut literal_len,
        mut match_len,
        mut literals,
    ]: [&[u8]; STREAMS],
    output: &mut [u8],
    pos: &mut usize,
) -> Option<()> {
    let mut distance = 0;
    for &token in tokens {
        if fast_short(token, &mut off16, &mut literals, output, pos, &mut distance).is_some() {
            continue;
        }
        let len = if token < 32 {
            let len = if token == 31 {
                47 + stream_length(&mut match_len)?
            } else {
                16 + usize::from(token)
            };
            let [a, b, c] = bytes(&mut off24)?;
            distance = u32::from_le_bytes([a, b, c, 0]) as usize;
            len
        } else {
            if token == 128 {
                return None;
            }
            let mut length = usize::from(token & 7);
            if length == 7 {
                length += stream_length(&mut literal_len)?;
            }
            append_literals(output, pos, &mut literals, length)?;
            if token & 128 == 0 {
                distance = usize::from(u16::from_le_bytes(bytes(&mut off16)?));
            }
            let mut length = usize::from((token >> 3) & 15);
            if length == 15 {
                length += stream_length(&mut match_len)?;
            }
            length
        };
        copy_match(output, pos, distance, len)?;
    }
    if !off16.is_empty() || !off24.is_empty() || !literal_len.is_empty() || !match_len.is_empty() {
        return None;
    }
    append(output, pos, literals)
}

// Prove both fixed-size writes from one bounded output window. No state
// is committed until all speculative reads have succeeded.
#[inline(always)]
fn fast_short(
    token: u8,
    off16: &mut &[u8],
    literals: &mut &[u8],
    output: &mut [u8],
    pos: &mut usize,
    distance: &mut usize,
) -> Option<()> {
    // Zero sends extended lengths, long offsets, and the reserved 0x80
    // token to the general decoder. All other tokens advance by 1..=20.
    const ADVANCE: [u8; 256] = {
        let mut table = [0; 256];
        let mut t = 32;
        while t < 256 {
            let lit = t & 7;
            let len = (t >> 3) & 15;
            if lit != 7 && len != 15 {
                table[t] = (lit + len) as u8;
            }
            t += 1;
        }
        table
    };
    let advance = ADVANCE[token as usize];
    if advance == 0 {
        return None;
    }
    let literal_len = usize::from(token & 7);
    let literal = *literals.first_chunk::<8>()?;
    let (next_distance, next_off16) = if token & 128 == 0 {
        let (bytes, tail) = off16.split_first_chunk::<2>()?;
        (usize::from(u16::from_le_bytes(*bytes)), tail)
    } else {
        (*distance, *off16)
    };
    // Only the bytes through the logical end of the match must already
    // exist in the history. The rest of the window is discarded.
    if next_distance < usize::from(advance) {
        return None;
    }
    let start = (*pos + literal_len).checked_sub(next_distance)?;
    let source = *output.get(start..)?.first_chunk::<16>()?;
    let dst = output.get_mut(*pos..)?.first_chunk_mut::<24>()?;
    dst[..8].copy_from_slice(&literal);
    dst[literal_len..literal_len + 16].copy_from_slice(&source);
    *literals = &literals[literal_len..];
    *off16 = next_off16;
    *distance = next_distance;
    *pos += usize::from(advance);
    Some(())
}

// Interior runs can copy a whole window, advancing only by the decoded
// length. Near either end the exact copy below handles the tail.
#[inline]
fn append_literals(
    output: &mut [u8],
    pos: &mut usize,
    literals: &mut &[u8],
    length: usize,
) -> Option<()> {
    if length < 7
        && let Some(src) = literals.first_chunk::<8>()
        && let Some(dst) = output.get_mut(*pos..)?.first_chunk_mut::<8>()
    {
        *dst = *src;
        *literals = &literals[length..];
        *pos += length;
        return Some(());
    }
    if length <= 16
        && let Some(src) = literals.first_chunk::<16>()
        && let Some(dst) = output.get_mut(*pos..)?.first_chunk_mut::<16>()
    {
        *dst = *src;
        *literals = &literals[length..];
        *pos += length;
        return Some(());
    }
    append(output, pos, take(literals, length)?)
}

fn append(output: &mut [u8], position: &mut usize, bytes: &[u8]) -> Option<()> {
    let dst = output.get_mut(*position..)?.get_mut(..bytes.len())?;
    dst.copy_from_slice(bytes);
    *position += bytes.len();
    Some(())
}

fn copy_match(output: &mut [u8], pos: &mut usize, distance: usize, mut len: usize) -> Option<()> {
    if len == 0 {
        return Some(());
    }
    if distance == 0 || distance > *pos || len > output.len() - *pos {
        return None;
    }
    // Only the logical match must be disjoint. The unused end of the
    // window may overlap the destination; copy_within preserves the
    // original bytes, and only len bytes become history.
    if len <= 32 && distance >= len && output.len() - *pos >= 32 {
        let start = *pos - distance;
        output.copy_within(start..start + 32, *pos);
        *pos += len;
        return Some(());
    }
    // The match repeats its initial period. Each copied prefix is itself
    // valid history, so double the available run for overlapping matches.
    let start = *pos - distance;
    while len != 0 {
        let (history, tail) = output.split_at_mut(*pos);
        let fragment = (history.len() - start).min(len);
        tail[..fragment].copy_from_slice(&history[start..start + fragment]);
        len -= fragment;
        *pos += fragment;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::{append_literals, copy_match, fast_short};

    #[test]
    fn literal_windows_advance_by_the_run_not_the_copy_width() {
        let source = std::array::from_fn::<_, 32, _>(|i| i as u8);
        for len in [6, 7, 8, 9, 15, 16, 17] {
            for (available, space) in [(32, 32), (len, 32), (32, len)] {
                let mut output = [0xff; 34];
                let mut pos = 1;
                let mut literals = &source[..available];
                append_literals(&mut output[..space + 1], &mut pos, &mut literals, len).unwrap();
                assert_eq!(&output[1..pos], &source[..len]);
                assert_eq!(literals, &source[len..available]);
                assert_eq!(output[space + 1], 0xff);
            }
        }
    }

    #[test]
    fn short_token_dispatch_preserves_stream_positions() {
        for token in 0..=u8::MAX {
            let mut output = [0; 96];
            let mut pos = 64;
            let mut distance = 48;
            let mut offsets = &[32, 0][..];
            let mut literals = &[1; 8][..];
            let handled = fast_short(
                token,
                &mut offsets,
                &mut literals,
                &mut output,
                &mut pos,
                &mut distance,
            );
            let lit = usize::from(token & 7);
            let len = usize::from((token >> 3) & 15);
            let short = token >= 32 && token != 128 && lit < 7 && len < 15;
            let fresh = short && token < 128;
            assert_eq!(handled.is_some(), short, "token {token:#x}");
            assert_eq!(pos, if short { 64 + lit + len } else { 64 });
            assert_eq!(literals.len(), if short { 8 - lit } else { 8 });
            assert_eq!(offsets.len(), if fresh { 0 } else { 2 });
            assert_eq!(distance, if fresh { 32 } else { 48 });
        }
    }

    #[test]
    fn only_the_logical_part_of_a_short_match_needs_history() {
        // One new literal and a 12-byte match at the previous offset.
        // Distance 13 ends exactly at the old cursor; distance 12 needs
        // the newly written literal and must use the general path.
        for offset in [12, 13] {
            let mut bytes = core::array::from_fn::<_, 48, _>(|i| i as u8);
            let mut pos = 13;
            let mut distance = offset;
            let mut literals = &[0xab; 8][..];
            let mut offsets = &[][..];
            let handled = fast_short(
                0xe1,
                &mut offsets,
                &mut literals,
                &mut bytes,
                &mut pos,
                &mut distance,
            );
            if offset == 13 {
                assert_eq!(handled, Some(()));
                assert_eq!(pos, 26);
                assert_eq!(bytes[13], 0xab);
                assert_eq!(bytes[14..26], bytes[1..13]);
            } else {
                assert_eq!(handled, None);
                assert_eq!(pos, 13);
                assert_eq!(literals.len(), 8);
                assert_eq!(bytes[13], 13);
            }
        }
    }

    #[test]
    fn overlapping_matches_repeat_the_original_period() {
        for distance in [1, 2, 3, 7, 13, 15, 16, 17, 31, 32, 33] {
            for len in [0, 1, 13, 15, 16, 17, 31, 32, 33, 131, 1025] {
                for space in [len, len.max(32)] {
                    let mut bytes = vec![0; distance + space];
                    for (i, byte) in bytes[..distance].iter_mut().enumerate() {
                        *byte = i as u8 + 1;
                    }
                    let mut pos = distance;
                    copy_match(&mut bytes, &mut pos, distance, len).unwrap();
                    assert_eq!(pos, distance + len);
                    for (i, &byte) in bytes[..pos].iter().enumerate() {
                        assert_eq!(byte, (i % distance) as u8 + 1);
                    }
                }
            }
        }
    }
}
