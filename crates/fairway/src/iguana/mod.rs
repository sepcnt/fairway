//! Compress and decompress Iguana blocks.
//!
//! ```
//! use fairway::iguana;
//! let input = b"one two one two";
//! let compressed = iguana::compress(input).unwrap();
//! assert_eq!(iguana::decompress(&compressed).unwrap(), input);
//! let mut buf = [0; 64];
//! assert_eq!(iguana::decompress_into(&compressed, &mut buf).unwrap(), input);
//! ```

use std::{
    alloc::{Allocator, Global},
    sync::Arc,
};

pub mod ans;

const CHUNK: usize = 256 << 10;

mod block;
pub use block::{
    ParallelDecoder, decompress, decompress_in, decompress_into, decompress_scalar,
    decompress_simd, decompressed_size, max_compressed_size,
};

mod encode;
pub use encode::{EncodeWorkspace, ParallelEncoder, compress, compress_in, compress_scalar};

/// Reusable compression and decompression storage for a fixed worker count.
pub struct Workspace<A: Allocator = Global> {
    alloc: A,
    workers: usize,
    pool: Option<ChunkPool>,
    encoder: Option<ParallelEncoder<A>>,
    decoder: Option<ParallelDecoder<A>>,
}

impl Workspace {
    /// Start with no scratch allocated.
    pub fn new(workers: usize) -> Option<Self> {
        Self::new_in(workers, Global)
    }
    /// Working capacity for global allocation, excluding thread pool metadata.
    pub fn size_for(size: usize, workers: usize) -> Option<usize> {
        Self::working_size(size, workers)
    }
}

impl<A: Allocator + Clone + Send> Workspace<A> {
    /// Create a workspace with caller-allocated chunk buffers and worker scratch.
    pub fn new_in(workers: usize, alloc: A) -> Option<Self> {
        (workers != 0).then_some(Self {
            alloc,
            workers,
            pool: None,
            encoder: None,
            decoder: None,
        })
    }

    /// The allocator used for encoder and decoder storage.
    pub fn allocator(&self) -> &A {
        &self.alloc
    }

    /// Working bytes held by the codec; excludes thread pools.
    pub fn capacity(&self) -> usize {
        self.encoder.as_ref().map_or(0, ParallelEncoder::capacity)
            + self.decoder.as_ref().map_or(0, ParallelDecoder::capacity)
    }

    /// Minimum working capacity for the given extent and worker count.
    fn working_size(size: usize, workers: usize) -> Option<usize> {
        if workers == 0 {
            return None;
        }
        ParallelEncoder::<A>::size_for(size, workers)?
            .checked_add(ParallelDecoder::<A>::size_for(size, workers)?)
    }

    /// Reserve working capacity for both directions without shrinking it.
    pub fn reserve(&mut self, size: usize) -> Option<()> {
        Self::working_size(size, self.workers)?;
        self.encoder()?.reserve(size)?;
        self.decoder()?.reserve(size)
    }

    // Encoding and decoding borrow the workspace exclusively. Both can
    // reuse the same helpers, even when their scratch is retained separately.
    fn pool(&mut self) -> Option<ChunkPool> {
        if self.pool.is_none() {
            self.pool = Some(ChunkPool::new(self.workers)?);
        }
        self.pool.clone()
    }

    /// Get the encoder with its retained buffers.
    pub fn encoder(&mut self) -> Option<&mut ParallelEncoder<A>> {
        if self.encoder.is_none() {
            self.encoder = Some(ParallelEncoder::with_pool(
                self.workers,
                self.pool()?,
                self.alloc.clone(),
            ));
        }
        self.encoder.as_mut()
    }

    /// Get the decoder with its retained buffers.
    pub fn decoder(&mut self) -> Option<&mut ParallelDecoder<A>> {
        if self.decoder.is_none() {
            self.decoder = Some(ParallelDecoder::with_pool(
                self.workers,
                self.pool()?,
                self.alloc.clone(),
            ));
        }
        self.decoder.as_mut()
    }
}

#[derive(Clone)]
enum ChunkPool {
    Caller,
    Scoped,
    Retained(Arc<rayon::ThreadPool>),
}

impl ChunkPool {
    fn new(workers: usize) -> Option<Self> {
        let helpers = workers.checked_sub(1)?;
        if helpers == 0 {
            return Some(Self::Caller);
        }
        // On macOS fresh helpers keep cores active across short decode batches.
        if cfg!(target_os = "macos") {
            return Some(Self::Scoped);
        }
        match rayon::ThreadPoolBuilder::new().num_threads(helpers).build() {
            Ok(pool) => Some(Self::Retained(Arc::new(pool))),
            Err(error) => {
                // Threadless hosts can still process the identical chunk stream.
                // Preserve allocation and other startup errors for the caller.
                use std::{error::Error, io};
                let cause = error.source()?.downcast_ref::<io::Error>()?;
                (cause.kind() == io::ErrorKind::Unsupported).then_some(Self::Caller)
            }
        }
    }

    // The calling thread is one of the requested workers. Only handing out the
    // next disjoint chunk is serialized; each worker owns its scratch throughout.
    fn run_chunks<W: Send, I: Iterator + Send>(
        &self,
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
        match self {
            Self::Caller => drain(caller),
            Self::Retained(pool) => pool.in_place_scope(|scope| {
                for helper in helpers {
                    scope.spawn(|_| drain(helper));
                }
                drain(caller);
            }),
            Self::Scoped => std::thread::scope(|scope| {
                for helper in helpers {
                    if std::thread::Builder::new()
                        .spawn_scoped(scope, || drain(helper))
                        .is_err()
                    {
                        break;
                    }
                }
                drain(caller);
            }),
        }
        pending.into_inner().unwrap().map(|_| ())
    }
}
