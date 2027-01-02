//! Serial chunk encoder for the Iguana block format.

use super::{CHUNK, ans, max_compressed_size};
use std::alloc::{Allocator, Global};

const CHAIN_BITS: u32 = 15;
const BUCKETS: usize = 1 << CHAIN_BITS;
const STREAMS: usize = 6;
const MIN_MATCH: usize = 4;
const NICE_MATCH: usize = 32;
const LAZY_MATCH: usize = 12;
const COPY_TAIL: usize = 32;
const MAX_SHORT_DISTANCE: usize = u16::MAX as usize;
const MIN_ANS_BYTES: usize = 225;

// Aggregate bound on this encoder's six streams, before entropy coding.
// Match metadata, including the first byte of a literal-run length, fits
// in the input consumed by the match (at least four bytes, or sixteen for
// a long offset). Stored literal bytes account for the other input bytes.
// Extra literal-length bytes cost at most two for a run of at least 261
// bytes, or three for at least 64,523; the runs are disjoint, so n/64
// covers all surplus. The final literal run has no token or length entry.
pub(super) const FULL_CHUNK_STREAM_LIMIT: usize = CHUNK + CHUNK / 64;

/// Reusable scratch for the serial compressor.
pub struct EncodeWorkspace<A: Allocator = Global> {
    chains: Vec<[u32; 4], A>,
    streams: [Vec<u8, A>; STREAMS],
    entropy: Vec<u8, A>,
    control: Vec<u8, A>,
}

impl Default for EncodeWorkspace {
    fn default() -> Self {
        Self::new_in(Global)
    }
}

impl<A: Allocator> EncodeWorkspace<A> {
    /// Allocate scratch lazily in `alloc`, sharing it across all streams.
    pub fn new_in(alloc: A) -> Self
    where
        A: Clone,
    {
        Self {
            chains: Vec::new_in(alloc.clone()),
            streams: std::array::from_fn(|_| Vec::new_in(alloc.clone())),
            entropy: Vec::new_in(alloc.clone()),
            control: Vec::new_in(alloc),
        }
    }

    /// Allocator used by the serial encoder.
    pub fn allocator(&self) -> &A {
        self.control.allocator()
    }

    fn capacity(&self) -> usize {
        self.chains.capacity() * size_of::<[u32; 4]>()
            + self.streams.iter().map(Vec::capacity).sum::<usize>()
            + self.entropy.capacity()
            + self.control.capacity()
    }

    fn size_for(size: usize) -> Option<usize> {
        let chunk = size.min(CHUNK);
        let control = size.div_ceil(CHUNK) * 128 + 10;
        if chunk == 0 {
            Some(control)
        } else {
            Some(
                BUCKETS * size_of::<[u32; 4]>()
                    + stream_capacities(chunk).into_iter().sum::<usize>()
                    + ans::scratch_size(chunk)?
                    + control,
            )
        }
    }

    /// Reserve reusable storage for an input of the given length.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        max_compressed_size(size)?;
        let chunk = size.min(CHUNK);
        if chunk != 0 {
            reserve(&mut self.chains, BUCKETS)?;
            self.chains.resize(BUCKETS, [0; 4]);
            for (stream, capacity) in self.streams.iter_mut().zip(stream_capacities(chunk)) {
                reserve(stream, capacity)?;
            }
            reserve(&mut self.entropy, ans::scratch_size(chunk)?)?;
            self.entropy.resize(ans::scratch_size(chunk)?, 0);
        }
        reserve(
            &mut self.control,
            size.div_ceil(CHUNK).checked_mul(128)?.checked_add(10)?,
        )
    }
}

// Bound each stream over one chunk. Every match consumes at least four
// bytes, and the long-offset form needs at least sixteen. A match can emit
// at most two tokens and one offset. Long varints are charged to disjoint
// matches or literal runs; n/64 covers the extra bytes of those encodings.
// The extra 64 bytes cover rounding; a stream never needs more than n.
fn stream_capacities(n: usize) -> [usize; STREAMS] {
    let lengths = n / 4 + n / 64 + 64;
    [
        n / 2 + n / 1024 + 64,
        n / 2 + 64,
        3 * (n / 8) + 64,
        lengths,
        lengths,
        n,
    ]
    .map(|capacity| capacity.min(n))
}

fn reserve<T>(v: &mut Vec<T, impl Allocator>, count: usize) -> Option<()> {
    v.try_reserve_exact(count.saturating_sub(v.len())).ok()
}

/// Compress one Iguana block into a new vector.
pub fn compress(input: &[u8]) -> Option<Vec<u8>> {
    compress_in(input, Global)
}

/// Allocate both the result and serial compression scratch in `alloc`.
pub fn compress_in<A: Allocator + Clone>(input: &[u8], alloc: A) -> Option<Vec<u8, A>> {
    let size = super::max_compressed_size(input.len())?;
    let mut output = Vec::new_in(alloc.clone());
    reserve(&mut output, size)?;
    output.resize(size, 0);
    let len = EncodeWorkspace::new_in(alloc)
        .compress_into(input, &mut output)?
        .len();
    output.truncate(len);
    Some(output)
}

impl<A: Allocator> EncodeWorkspace<A> {
    /// Compress into an existing buffer, retaining scratch for the next block.
    /// [`super::max_compressed_size`] gives a sufficient destination length.
    /// If compression fails the destination may be partially written.
    pub fn compress_into<'a>(
        &mut self,
        input: &[u8],
        output: &'a mut [u8],
    ) -> Option<&'a mut [u8]> {
        let n = compress_scalar(input, output, self)?;
        Some(&mut output[..n])
    }
}

/// Serial Iguana compression with independent 256 KiB chunks.
pub fn compress_scalar(
    input: &[u8],
    output: &mut [u8],
    ws: &mut EncodeWorkspace<impl Allocator>,
) -> Option<usize> {
    ws.reserve(input.len())?;
    ws.control.clear();
    emit_control(&mut ws.control, input.len());
    let mut written = 0;
    let chunks = input.chunks(CHUNK);
    let last = chunks.len().saturating_sub(1);
    for (i, chunk) in chunks.enumerate() {
        let size = encode_chunk(chunk, output.get_mut(written..)?, ws, i == last)?;
        written += size;
    }
    let ctl = output.get_mut(written..)?.get_mut(..ws.control.len())?;
    for (dst, &byte) in ctl.iter_mut().zip(ws.control.iter().rev()) {
        *dst = byte;
    }
    Some(written + ctl.len())
}

fn encode_chunk(
    input: &[u8],
    output: &mut [u8],
    ws: &mut EncodeWorkspace<impl Allocator>,
    last: bool,
) -> Option<usize> {
    const MIN_INPUT: usize = 37;
    let marker = if last { 128 } else { 0 };
    if input.len() >= MIN_INPUT {
        for stream in &mut ws.streams {
            stream.clear();
        }
        lz_encode(input, &mut ws.chains, &mut ws.streams);
        let mut mask = 0;
        let mut lengths = [0; STREAMS];
        let mut written = 0;
        let limit = output.len().min(input.len() - STREAMS - 2);
        let mut fits = true;

        // Use the already reserved chunk slot; raw fallback overwrites
        // the tentative encoded prefix if the streams cannot beat it.
        for (i, stream) in ws.streams.iter().enumerate() {
            let compressed = if stream.len() > MIN_ANS_BYTES {
                ans::encode(stream, &mut ws.entropy).filter(|data| data.len() < stream.len())
            } else {
                None
            };
            if compressed.is_some() {
                mask |= 1 << (4 * i);
            }
            let data = compressed.unwrap_or(stream);
            let end = written + data.len();
            if end > limit {
                fits = false;
                break;
            }
            output[written..end].copy_from_slice(data);
            written = end;
            lengths[i] = data.len();
        }
        if fits {
            ws.control.push(marker | 1);
            emit_control(&mut ws.control, mask);
            for stream in &ws.streams {
                emit_control(&mut ws.control, stream.len());
            }
            for (i, size) in lengths.into_iter().enumerate() {
                if mask & (1 << (4 * i)) != 0 {
                    emit_control(&mut ws.control, size);
                }
            }
            return Some(written);
        }
    }
    output.get_mut(..input.len())?.copy_from_slice(input);
    ws.control.push(marker);
    emit_control(&mut ws.control, input.len());
    Some(input.len())
}

fn emit_control(out: &mut Vec<u8, impl Allocator>, value: usize) {
    let groups = (usize::BITS - value.leading_zeros()) / 7 + 1;
    for i in (0..groups).rev() {
        let tag = if i == 0 { 128 } else { 0 };
        out.push(((value >> (7 * i)) as u8 & 127) | tag);
    }
}

fn emit_stream_length(out: &mut Vec<u8, impl Allocator>, mut value: usize) {
    if value < 254 {
        out.push(value as u8);
    } else {
        let three = value >= 254 * 254;
        out.push(if three { 255 } else { 254 });
        out.push((value % 254) as u8);
        value /= 254;
        out.push((value % 254) as u8);
        if three {
            out.push((value / 254) as u8);
        }
    }
}

fn hash(word: u64) -> (usize, u32) {
    let mixed = (word << 24).wrapping_mul(889_523_592_379);
    (
        (mixed >> (64 - CHAIN_BITS)) as usize,
        ((mixed >> (56 - CHAIN_BITS)) as u32 & 255) << 24,
    )
}

#[inline]
fn word(input: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(
        input[at..at + 8]
            .try_into()
            .expect("eight-byte match lookahead"),
    )
}

fn insert(bucket: &mut [u32; 4], pos: usize, tag: u32) {
    let [a, b, c, _] = *bucket;
    *bucket = [tag | (pos as u32 + 1), a, b, c];
}

#[derive(Clone, Copy, Default)]
struct Match {
    start: usize,
    distance: usize,
    len: usize,
}

fn legal(distance: usize, len: usize) -> bool {
    len != 0 && (distance <= MAX_SHORT_DISTANCE || len >= 16)
}

struct Matcher<'a> {
    input: &'a [u8],
    chains: &'a mut [[u32; 4]],
    literal: usize,
    previous: usize,
}

impl Matcher<'_> {
    // The allocator-generic stream loop is monomorphized in the caller.
    #[inline]
    fn insert(&mut self, pos: usize) {
        let (bucket, tag) = hash(word(self.input, pos));
        insert(&mut self.chains[bucket], pos, tag);
    }

    #[inline(always)]
    fn chain_match(
        &self,
        entries: [u32; 4],
        pos: usize,
        cur: u64,
        tag: u32,
        floor: usize,
    ) -> Match {
        let mut best = Match::default();
        // The bucket has four slots; expose each slot at a constant index so
        // the scanner need not address a copied bucket on the stack.
        'chain: {
            macro_rules! probe {
                ($index:literal) => {
                    'entry: {
                        let entry = entries[$index];
                        if entry == 0 {
                            break 'chain;
                        }
                        let at = ((entry & 0x00ff_ffff) - 1) as usize;
                        if at >= pos {
                            break 'chain;
                        }
                        if entry & 0xff00_0000 != tag {
                            break 'entry;
                        }
                        let distance = pos - at;
                        let max_back = at.min(pos - self.literal);
                        let floor = floor.max(best.len).max(if distance > MAX_SHORT_DISTANCE {
                            15
                        } else {
                            3
                        });
                        let diff = (word(self.input, at) ^ cur) & 0x00ff_ffff_ffff_ffff;
                        if diff << 24 != 0 {
                            break 'entry;
                        }
                        let forward = if diff != 0 {
                            let len = diff.trailing_zeros() as usize / 8;
                            if len + max_back <= floor {
                                break 'entry;
                            }
                            len
                        } else {
                            let need = (floor + 1).saturating_sub(max_back);
                            if need > 7
                                && pos + need <= self.input.len()
                                && self.input[at + need - 4..at + need]
                                    != self.input[pos + need - 4..pos + need]
                            {
                                break 'entry;
                            }
                            7 + common_prefix(&self.input[at + 7..], &self.input[pos + 7..])
                        };

                        let back = self.input[at - max_back..at]
                            .iter()
                            .rev()
                            .zip(self.input[pos - max_back..pos].iter().rev())
                            .take_while(|(source, dest)| source == dest)
                            .count();
                        let len = forward + back;
                        if len > best.len && legal(distance, len) {
                            best = Match {
                                start: pos - back,
                                distance,
                                len,
                            };
                            if len >= NICE_MATCH {
                                break 'chain;
                            }
                        }
                    }
                };
            }
            fairytile::unroll!(4, probe!);
        }
        best
    }

    fn best_at(&mut self, pos: usize, last: usize) -> Match {
        let cur = word(self.input, pos);
        let (bucket, tag) = hash(cur);
        let mut best = Match {
            start: pos,
            ..Match::default()
        };
        if self.previous != 0 && self.previous <= pos {
            let at = pos - self.previous;
            let diff = word(self.input, at) ^ cur;
            let (skip, remaining, lookahead) = if diff as u32 == 0 {
                (0, diff, 8)
            } else if pos < last && (diff >> 8) as u32 == 0 {
                (1, diff >> 8, 7)
            } else {
                (0, 1, 8)
            };
            let len = if remaining == 0 {
                lookahead
                    + common_prefix(
                        &self.input[at + skip + lookahead..],
                        &self.input[pos + skip + lookahead..],
                    )
            } else {
                remaining.trailing_zeros() as usize / 8
            };
            if legal(self.previous, len) {
                best = Match {
                    start: pos + skip,
                    distance: self.previous,
                    len,
                };
            }
        }

        let entries = self.chains[bucket];
        insert(&mut self.chains[bucket], pos, tag);
        if best.len < NICE_MATCH {
            let chain = self.chain_match(entries, pos, cur, tag, best.len + 1);
            if chain.len > best.len + 1 {
                best = chain;
            }
            if best.len < LAZY_MATCH && pos < last {
                let (bucket, tag) = hash(cur >> 8);
                let chain = self.chain_match(self.chains[bucket], pos + 1, cur >> 8, tag, best.len);
                if chain.len > best.len {
                    best = chain;
                }
            }
        }

        // Keep the tail compatible with Highway's 32-byte match writes.
        if best.len != 0 && best.start + best.len > last {
            if best.distance >= COPY_TAIL {
                if best.start + best.len.next_multiple_of(COPY_TAIL) > self.input.len() {
                    best.len &= !(COPY_TAIL - 1);
                }
            } else if best.start + best.len / best.distance * best.distance > last {
                best.len = (last - best.start) / best.distance * best.distance;
            }
        }
        best
    }
}

fn lz_encode(
    input: &[u8],
    chains: &mut [[u32; 4]],
    streams: &mut [Vec<u8, impl Allocator>; STREAMS],
) {
    const STEP: usize = 2;
    chains.fill([0; 4]);
    let mut matcher = Matcher {
        input,
        chains,
        literal: 0,
        previous: 0,
    };
    let last = input.len() - COPY_TAIL;
    let mut pos = 5;
    matcher.insert(0);
    while pos <= last {
        let Match {
            start,
            distance,
            len,
        } = matcher.best_at(pos, last);
        if len < MIN_MATCH {
            pos += STEP;
            continue;
        }
        emit_match(
            streams,
            &input[matcher.literal..start],
            distance,
            len,
            matcher.previous,
        );
        matcher.previous = distance;
        let end = start + len;
        let early_end = if len <= 64 { end } else { start + 16 };
        for at in (start..early_end.min(last)).step_by(STEP) {
            if at != pos {
                matcher.insert(at);
            }
        }
        if len > 64 {
            for at in (end - 8..end.min(last)).step_by(STEP) {
                if at != pos {
                    matcher.insert(at);
                }
            }
        }
        pos = end;
        matcher.literal = end;
    }
    streams[5].extend_from_slice(&input[matcher.literal..]);
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let (aa, _) = a.as_chunks::<8>();
    let (bb, _) = b.as_chunks::<8>();
    let mut pos = 0;
    for (x, y) in aa.iter().zip(bb) {
        let diff = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        if diff != 0 {
            return pos + (diff.trailing_zeros() as usize / 8);
        }
        pos += 8;
    }
    pos + a[pos..]
        .iter()
        .zip(&b[pos..])
        .take_while(|(x, y)| x == y)
        .count()
}

fn emit_match(
    [
        tokens,
        off16,
        off24,
        literal_lengths,
        match_lengths,
        literals,
    ]: &mut [Vec<u8, impl Allocator>; STREAMS],
    literal: &[u8],
    distance: usize,
    length: usize,
    previous: usize,
) {
    literals.extend_from_slice(literal);
    let count = literal.len().min(7);
    if count == 7 {
        emit_stream_length(literal_lengths, literal.len() - 7);
    }
    if distance == previous || distance <= u16::MAX as usize {
        let mut tag = (count | length.min(15) << 3) as u8;
        if distance == previous {
            tag |= 128;
        } else {
            off16.extend_from_slice(&(distance as u16).to_le_bytes());
        }
        if length >= 15 {
            emit_stream_length(match_lengths, length - 15);
        }
        tokens.push(tag);
    } else {
        if count != 0 {
            tokens.push(128 | count as u8);
        }
        off24.extend_from_slice(&(distance as u32).to_le_bytes()[..3]);
        tokens.push((length - 16).min(31) as u8);
        if length >= 47 {
            emit_stream_length(match_lengths, length - 47);
        }
    }
}

struct EncodedChunk<A: Allocator> {
    payload: Vec<u8, A>,
    control: [u8; 128],
    payload_size: usize,
    control_size: usize,
}

impl<A: Allocator> EncodedChunk<A> {
    fn new_in(alloc: A) -> Self {
        Self {
            payload: Vec::new_in(alloc),
            control: [0; 128],
            payload_size: 0,
            control_size: 0,
        }
    }
}

/// Chunk-parallel Iguana encoder with reusable worker scratch.
pub struct ParallelEncoder<A: Allocator = std::alloc::Global> {
    pool: super::ChunkPool,
    workers: Vec<EncodeWorkspace<A>, A>,
    chunks: Vec<EncodedChunk<A>, A>,
}

impl ParallelEncoder {
    /// Count the caller as one of the requested workers.
    pub fn new(workers: usize) -> Option<Self> {
        Self::new_in(workers, std::alloc::Global)
    }
}

impl<A: Allocator + Clone + Send> ParallelEncoder<A> {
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
        self.workers.allocator()
    }

    pub(super) fn with_pool(workers: usize, pool: super::ChunkPool, alloc: A) -> Self {
        Self {
            pool,
            workers: crate::collect_in(
                (0..workers).map(|_| EncodeWorkspace::new_in(alloc.clone())),
                alloc.clone(),
            ),
            chunks: Vec::new_in(alloc),
        }
    }

    /// Working bytes allocated by reserve; excludes the worker pool itself.
    pub(super) fn capacity(&self) -> usize {
        self.workers
            .iter()
            .map(EncodeWorkspace::capacity)
            .sum::<usize>()
            + self.chunks.capacity() * size_of::<EncodedChunk<A>>()
            + self
                .chunks
                .iter()
                .map(|chunk| chunk.payload.capacity())
                .sum::<usize>()
    }

    pub(super) fn size_for(size: usize, workers: usize) -> Option<usize> {
        max_compressed_size(size)?;
        if size <= CHUNK || workers == 1 {
            return EncodeWorkspace::<A>::size_for(size);
        }
        let count = size.div_ceil(CHUNK);
        workers
            .min(count)
            .checked_mul(EncodeWorkspace::<A>::size_for(CHUNK)?)?
            .checked_add(count * size_of::<EncodedChunk<A>>() + size)
    }

    /// Reserve all memory needed to encode a block of at most `size` bytes.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        max_compressed_size(size)?;
        if size <= CHUNK || self.workers.len() == 1 {
            return self.workers[0].reserve(size);
        }
        let count = size.div_ceil(CHUNK);
        if count > self.chunks.len() {
            self.chunks
                .try_reserve_exact(count - self.chunks.len())
                .ok()?;
            let alloc = self.workers.allocator();
            self.chunks
                .resize_with(count, || EncodedChunk::new_in(alloc.clone()));
        }
        for (i, slot) in self.chunks[..count].iter_mut().enumerate() {
            let extent = CHUNK.min(size - i * CHUNK);
            reserve(&mut slot.payload, extent)?;
            if slot.payload.len() < extent {
                slot.payload.resize(extent, 0);
            }
        }
        for ws in self.workers.iter_mut().take(count) {
            ws.reserve(CHUNK)?;
        }
        Some(())
    }

    /// Encode with independent chunks, concatenating the results in input order.
    pub fn compress(&mut self, input: &[u8], output: &mut [u8]) -> Option<usize> {
        let count = input.len().div_ceil(CHUNK);
        if count <= 1 || self.workers.len() == 1 {
            return compress_scalar(input, output, &mut self.workers[0]);
        }
        self.reserve(input.len())?;
        let chunks = &mut self.chunks[..count];
        let active = count.min(self.workers.len());
        self.pool.run_chunks(
            &mut self.workers[..active],
            chunks.iter_mut().zip(input.chunks(CHUNK)).enumerate(),
            |ws, (chunk, (slot, input))| {
                ws.control.clear();
                slot.payload_size = encode_chunk(input, &mut slot.payload, ws, chunk + 1 == count)?;
                slot.control_size = ws.control.len();
                slot.control
                    .get_mut(..slot.control_size)?
                    .copy_from_slice(&ws.control);
                Some(())
            },
        )?;

        let mut cursor = 0;
        for slot in &*chunks {
            let bytes = &slot.payload[..slot.payload_size];
            output
                .get_mut(cursor..)?
                .get_mut(..bytes.len())?
                .copy_from_slice(bytes);
            cursor += bytes.len();
        }
        let header = &mut self.workers[0].control;
        header.clear();
        emit_control(header, input.len());
        let header_len = header.len();
        let controls = chunks.iter().map(|slot| slot.control_size).sum::<usize>() + header_len;
        let tail = output.get_mut(cursor..)?.get_mut(..controls)?;
        for (dst, byte) in tail.iter_mut().rev().zip(
            header.iter().copied().chain(
                chunks
                    .iter()
                    .flat_map(|slot| slot.control[..slot.control_size].iter().copied()),
            ),
        ) {
            *dst = byte;
        }
        Some(cursor + controls)
    }
}
