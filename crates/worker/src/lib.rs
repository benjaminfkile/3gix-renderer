//! The client's worker (`space-model.md` section 2, "The worker runs
//! compiler modules"; `client-compute.md` sections 1, 4, 5.2, and 6).
//!
//! The worker is generic: it runs any module and knows nothing about what a
//! module computes. It only ever sees modules, requests, tile bytes, and
//! section bytes. Given one `missing` or `local` direction it fetches the
//! module and the source tiles the module asks for, all by hash and all
//! checked, runs `gx_sources` then `gx_compile`, validates the section
//! with the library validator, and hands it to the renderer at once. A
//! section of a shared layer then waits in the upload queue until storage
//! has it (section 2.5); an unshared one never leaves the client.
//!
//! - [`job`]: the job, the blob kinds, and the checks on every byte read
//!   and returned, shared by both platforms.
//! - [`stats`]: counters for the overlay.
//! - [`queue`]: the work list's order: three lanes (computes, uploads,
//!   checks) and the compute queue, highest priority first, shared by
//!   both platforms.
//! - [`resolve`]: input resolution (section 10.3), async over a small
//!   platform trait, shared by both platforms.
//! - [`upload`]: the upload queue over a small storage trait, and the
//!   outcome of each try, shared by both platforms.
//! - [`upload_disk`]: the native upload queue's directory (native only).
//! - [`check`]: the bounded check lane and the outcome of each check,
//!   shared by both platforms.
//! - [`cache`]: the native local cache directory (native only).
//! - [`native`]: the thread pool running modules with `gx-module-host`
//!   (native only).
//!
//! The browser runs modules with its own `WebAssembly` in a dedicated Web
//! Worker (`web/module-worker.js` and the renderer's `web` module), through
//! the same [`job`] checks.

#![warn(missing_docs)]

pub mod check;
pub mod job;
pub mod queue;
pub mod resolve;
pub mod stats;
pub mod upload;

#[cfg(not(target_arch = "wasm32"))]
pub mod background;
#[cfg(not(target_arch = "wasm32"))]
pub mod cache;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
#[cfg(not(target_arch = "wasm32"))]
pub mod upload_disk;

pub use check::{CheckJob, CheckLane, CheckOutcome, CHECK_LANE_CAPACITY};
pub use job::{BlobKind, ComputeJob, Computed, FailureKind, TileRef, WorkerError};
pub use queue::{ComputeQueue, Lane};
pub use resolve::{InputDirection, InputResolver, Platform};
pub use stats::{LayerTime, WorkerSnapshot, WorkerStats};
pub use upload::{
    backoff_ms, EntryMeta, LinkHold, MemoryStore, QueueStore, UploadOutcome, UploadQueue,
    BROWSER_QUEUE_BYTES, LINK_BATCH, MAX_UPLOADS_IN_FLIGHT, MIN_RETRY_AFTER_MS, NATIVE_QUEUE_BYTES,
};

#[cfg(not(target_arch = "wasm32"))]
pub use background::lower_this_thread;
#[cfg(not(target_arch = "wasm32"))]
pub use cache::DiskCache;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{
    default_threads, Blobs, CheckRunner, InputSource, LaneSource, ModuleRunner, PoolWaker,
    Resolver, Uploader, WorkerPool,
};
#[cfg(not(target_arch = "wasm32"))]
pub use upload_disk::{queue_dir, DiskQueueStore};
