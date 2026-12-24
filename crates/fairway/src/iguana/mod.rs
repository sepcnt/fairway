//! Portable components of the Iguana block format.

pub mod ans;

const CHUNK: usize = 256 << 10;

mod block;
pub use block::{
    ParallelDecoder, decompress_scalar, decompress_simd, decompressed_size, max_compressed_size,
};

mod encode;
pub use encode::{EncodeWorkspace, ParallelEncoder, compress_scalar};

/// Reusable compression and decompression storage for a fixed worker count.
pub struct Workspace {
    workers: usize,
    encoder: Option<ParallelEncoder>,
    decoder: Option<ParallelDecoder>,
}

impl Workspace {
    /// Start with no scratch allocated.
    pub fn new(workers: usize) -> Option<Self> {
        (workers != 0).then_some(Self {
            workers,
            encoder: None,
            decoder: None,
        })
    }

    /// Working bytes held by the codec; excludes thread pools.
    pub fn capacity(&self) -> usize {
        self.encoder.as_ref().map_or(0, ParallelEncoder::capacity)
            + self.decoder.as_ref().map_or(0, ParallelDecoder::capacity)
    }

    /// Minimum working capacity for the given extent and worker count.
    pub fn size_for(size: usize, workers: usize) -> Option<usize> {
        if workers == 0 {
            return None;
        }
        ParallelEncoder::size_for(size, workers)?
            .checked_add(ParallelDecoder::size_for(size, workers)?)
    }

    /// Reserve working capacity for both directions without shrinking it.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        Self::size_for(size, self.workers)?;
        self.encoder()?.reserve(size)?;
        self.decoder()?.reserve(size)
    }

    /// Get the encoder with its retained buffers and pool.
    pub fn encoder(&mut self) -> Option<&mut ParallelEncoder> {
        if self.encoder.is_none() {
            self.encoder = Some(ParallelEncoder::new(self.workers)?);
        }
        self.encoder.as_mut()
    }

    /// Get the decoder with its retained buffers and pool.
    pub fn decoder(&mut self) -> Option<&mut ParallelDecoder> {
        if self.decoder.is_none() {
            self.decoder = Some(ParallelDecoder::new(self.workers)?);
        }
        self.decoder.as_mut()
    }
}

// The calling thread is one of the requested workers. Only handing out the
// next disjoint chunk is serialized; each worker owns its scratch throughout.
fn run_chunks<W: Send, I: Iterator + Send>(
    pool: &rayon::ThreadPool,
    workers: &mut [W],
    chunks: I,
    process: impl Fn(&mut W, I::Item) -> Option<()> + Sync,
) -> Option<()> {
    let pending = std::sync::Mutex::new(Some(chunks));
    let drain = |worker: &mut W| loop {
        let next = pending.lock().unwrap().as_mut().and_then(Iterator::next);
        let Some(chunk) = next else { break };
        if process(worker, chunk).is_none() {
            *pending.lock().unwrap() = None;
            break;
        }
    };
    let (caller, helpers) = workers.split_first_mut()?;
    pool.in_place_scope(|scope| {
        for helper in helpers {
            scope.spawn(|_| drain(helper));
        }
        drain(caller);
    });
    pending.into_inner().unwrap().map(|_| ())
}
