//! Serial chunk encoder for the Iguana block format.

use std::sync::Mutex;

use super::{CHUNK, ans, max_compressed_size};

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
#[derive(Default)]
pub struct EncodeWorkspace {
    chains: Vec<[u32; 4]>,
    streams: [Vec<u8>; STREAMS],
    entropy: Vec<u8>,
    control: Vec<u8>,
}

impl EncodeWorkspace {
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

fn reserve<T>(v: &mut Vec<T>, count: usize) -> Option<()> {
    if v.capacity() < count {
        v.try_reserve_exact(count.saturating_sub(v.len())).ok()?;
    }
    Some(())
}

/// Serial Iguana compression with independent 256 KiB chunks.
pub fn compress_scalar(input: &[u8], output: &mut [u8], ws: &mut EncodeWorkspace) -> Option<usize> {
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
    ws: &mut EncodeWorkspace,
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

fn emit_control(out: &mut Vec<u8>, value: usize) {
    let groups = (usize::BITS - value.leading_zeros()) / 7 + 1;
    for i in (0..groups).rev() {
        let tag = if i == 0 { 128 } else { 0 };
        out.push(((value >> (7 * i)) as u8 & 127) | tag);
    }
}

fn emit_stream_length(out: &mut Vec<u8>, mut value: usize) {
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
    start: u32,
    distance: u32,
    len: u32,
}

impl Match {
    // The matcher only sees one 256 KiB chunk. Keep a returned match small
    // enough for the native ABI to pass it in registers.
    fn new(start: usize, distance: usize, len: usize) -> Self {
        Self {
            start: start as u32,
            distance: distance as u32,
            len: len as u32,
        }
    }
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
    fn insert(&mut self, pos: usize) {
        let (bucket, tag) = hash(word(self.input, pos));
        insert(&mut self.chains[bucket], pos, tag);
    }

    fn chain_match(
        &self,
        entries: [u32; 4],
        pos: usize,
        cur: u64,
        tag: u32,
        floor: usize,
    ) -> Match {
        let mut best = Match::default();
        let next_pos = pos as u32 + 1;
        // The bucket has four slots; expose each slot at a constant index so
        // the scanner need not address a copied bucket on the stack.
        'chain: {
            macro_rules! probe {
                ($index:literal) => {
                    'entry: {
                        let entry = entries[$index];
                        // The low 24 bits hold position + 1. The wrapped
                        // difference also rejects an empty slot (> pos).
                        let distance = (next_pos.wrapping_sub(entry) & 0x00ff_ffff) as usize;
                        if distance == 0 || distance > pos {
                            break 'chain;
                        }
                        if entry & 0xff00_0000 != tag {
                            break 'entry;
                        }
                        let at = pos - distance;
                        let max_back = at.min(pos - self.literal);
                        let floor = floor
                            .max(best.len as usize)
                            .max(if distance > MAX_SHORT_DISTANCE { 15 } else { 3 });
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
                        if len > best.len as usize && legal(distance, len) {
                            best = Match::new(pos - back, distance, len);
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
        let mut best = Match::new(pos, 0, 0);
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
                best = Match::new(pos + skip, self.previous, len);
            }
        }

        let entries = self.chains[bucket];
        insert(&mut self.chains[bucket], pos, tag);
        if (best.len as usize) < NICE_MATCH {
            let chain = self.chain_match(entries, pos, cur, tag, best.len as usize + 1);
            if chain.len > best.len + 1 {
                best = chain;
            }
            if (best.len as usize) < LAZY_MATCH && pos < last {
                let (bucket, tag) = hash(cur >> 8);
                let chain = self.chain_match(
                    self.chains[bucket],
                    pos + 1,
                    cur >> 8,
                    tag,
                    best.len as usize,
                );
                if chain.len > best.len {
                    best = chain;
                }
            }
        }

        // Keep the tail compatible with Highway's 32-byte match writes.
        let (last, input_len, tail) = (last as u32, self.input.len() as u32, COPY_TAIL as u32);
        if best.len != 0 && best.start + best.len > last {
            if best.distance >= tail {
                if best.start + best.len.next_multiple_of(tail) > input_len {
                    best.len &= !(tail - 1);
                }
            } else if best.start + best.len / best.distance * best.distance > last {
                best.len = (last - best.start) / best.distance * best.distance;
            }
        }
        best
    }
}

fn lz_encode(input: &[u8], chains: &mut [[u32; 4]], streams: &mut [Vec<u8>; STREAMS]) {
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
        let (start, distance, len) = (start as usize, distance as usize, len as usize);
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
    ]: &mut [Vec<u8>; STREAMS],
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

struct EncodedChunk {
    payload: Vec<u8>,
    control: [u8; 128],
    payload_size: usize,
    control_size: usize,
}

impl Default for EncodedChunk {
    fn default() -> Self {
        Self {
            payload: Vec::new(),
            control: [0; 128],
            payload_size: 0,
            control_size: 0,
        }
    }
}

/// Chunk-parallel Iguana encoder with a fixed, reusable worker pool.
pub struct ParallelEncoder {
    pool: rayon::ThreadPool,
    workers: Vec<Mutex<EncodeWorkspace>>,
    chunks: Vec<EncodedChunk>,
}

impl ParallelEncoder {
    /// Create a pool with the requested total number of workers.
    pub fn new(workers: usize) -> Option<Self> {
        if workers == 0 {
            return None;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .ok()?;
        Some(Self {
            pool,
            workers: (0..workers)
                .map(|_| Mutex::new(EncodeWorkspace::default()))
                .collect(),
            chunks: Vec::new(),
        })
    }

    /// Working bytes allocated by reserve; excludes the worker pool itself.
    pub(super) fn capacity(&self) -> usize {
        self.workers
            .iter()
            .map(|ws| ws.lock().map_or(0, |ws| ws.capacity()))
            .sum::<usize>()
            + self.chunks.capacity() * size_of::<EncodedChunk>()
            + self
                .chunks
                .iter()
                .map(|chunk| chunk.payload.capacity())
                .sum::<usize>()
    }

    pub(super) fn size_for(size: usize, workers: usize) -> Option<usize> {
        max_compressed_size(size)?;
        if size <= CHUNK || workers == 1 {
            return EncodeWorkspace::size_for(size);
        }
        let count = size.div_ceil(CHUNK);
        workers
            .checked_mul(EncodeWorkspace::size_for(CHUNK)?)?
            .checked_add(count * size_of::<EncodedChunk>() + size)
    }

    /// Reserve all memory needed to encode a block of at most `size` bytes.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        max_compressed_size(size)?;
        if size <= CHUNK || self.workers.len() == 1 {
            return self.workers[0].get_mut().ok()?.reserve(size);
        }
        let count = size.div_ceil(CHUNK);
        if count > self.chunks.len() {
            self.chunks
                .try_reserve_exact(count - self.chunks.len())
                .ok()?;
            self.chunks.resize_with(count, EncodedChunk::default);
        }
        for (i, slot) in self.chunks[..count].iter_mut().enumerate() {
            let extent = CHUNK.min(size - i * CHUNK);
            reserve(&mut slot.payload, extent)?;
            if slot.payload.len() < extent {
                slot.payload.resize(extent, 0);
            }
        }
        for ws in &mut self.workers {
            ws.get_mut().ok()?.reserve(size.min(CHUNK))?;
        }
        Some(())
    }

    /// Encode with independent chunks, concatenating the results in input order.
    pub fn compress(&mut self, input: &[u8], output: &mut [u8]) -> Option<usize> {
        use rayon::prelude::*;

        let count = input.len().div_ceil(CHUNK);
        if count <= 1 || self.workers.len() == 1 {
            return compress_scalar(input, output, self.workers[0].get_mut().ok()?);
        }
        self.reserve(input.len())?;
        let chunks = &mut self.chunks[..count];
        // Each chunk is stealable; the executing worker reuses its own scratch.
        // Output slots remain disjoint and in input order.
        let workers = &self.workers;
        self.pool.install(|| {
            chunks
                .par_iter_mut()
                .zip(input.par_chunks(CHUNK))
                .enumerate()
                .try_for_each(|(chunk, (slot, input))| {
                    let worker = rayon::current_thread_index()?;
                    let mut ws = workers[worker].lock().ok()?;
                    ws.control.clear();
                    slot.payload_size =
                        encode_chunk(input, &mut slot.payload, &mut ws, chunk + 1 == count)?;
                    slot.control_size = ws.control.len();
                    slot.control
                        .get_mut(..slot.control_size)?
                        .copy_from_slice(&ws.control);
                    Some(())
                })
        })?;

        let mut cursor = 0;
        for slot in &*chunks {
            let bytes = &slot.payload[..slot.payload_size];
            output
                .get_mut(cursor..)?
                .get_mut(..bytes.len())?
                .copy_from_slice(bytes);
            cursor += bytes.len();
        }
        let header = &mut self.workers[0].get_mut().ok()?.control;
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
