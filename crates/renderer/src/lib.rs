//! The 3GIX renderer engine.
//!
//! The renderer applies the laws to compiled matter and draws whatever is
//! near the camera (`space-model.md` section 2, "The renderer runs the
//! laws"). The one rule: the renderer may know physics, never objects. No
//! module, identifier, string, or comment here names anything in the
//! universe; frames are integers, and a frame is "frame 7".
//!
//! This crate is the engine as a library, so the desktop binary, the
//! headless tests, and the later browser build share one code path:
//!
//! - [`config`]: environment and command line configuration.
//! - [`options`]: the view and time options and their start, shared by the
//!   native flags and the browser's `config.js` and query string.
//! - [`protocol`]: the hub's wire protocol without I/O, shared by the
//!   native and browser clients.
//! - [`plan`]: reads without directions: the client config, storage URLs,
//!   the corrections, and every key's layers decided from the build
//!   (`client-compute.md` sections 2.3, 2.4, 2.7, and 7).
//! - [`check_tasks`]: when to ask the hub for check tasks and which are
//!   held (`client-compute.md` sections 2.6 and 2.8).
//! - [`hub`]: the hub client for directions, sections, uploads, check
//!   tasks, and the frame registry (native only).
//! - [`mock_hub`]: a small in-process hub for tests and local runs (native
//!   only).
//! - [`sim`]: the simulation clock between the origin and now, and the
//!   integration of every frame to it with the relativistic laws and
//!   checkpoints (`space-model.md` sections 6.1, 6.2, and 7).
//! - [`seen`]: every frame at its retarded state for the observer and every
//!   light from its emitter's retarded position (`space-model.md` section
//!   6.4).
//! - [`clock`]: the monotonic clock and the step durations of the frame
//!   thread's matter work (`rendering.md` section 4).
//! - [`camera`]: the free camera parented to its nearest frame, the floating
//!   origin of `space-model.md` section 5.
//! - [`spawn`]: spawning the camera just above a frame's matter and
//!   carrying it with that frame.
//! - [`controls`]: keyboard and mouse bindings, shared by the window and the
//!   browser canvas (native, or with the `web` feature).
//! - [`stream`]: cell selection, asking ahead, the cell cache, decoding and
//!   compositing (`space-model.md` sections 2, 5, 7, 8; `rendering.md`
//!   section 3).
//! - [`selector`]: the selection on its own thread natively, inline in the
//!   browser (`rendering.md` sections 3.4 and 4).
//! - [`extract`]: Transvoxel extraction of drawn cells on a worker pool.
//! - [`volume`]: gas and plasma drawn by ray marching.
//! - [`farfield`]: far frames drawn as point sprites.
//! - [`gas`]: gas tiles held for a frame, the level they are fetched to,
//!   and the gas field they give.
//! - [`reference`]: the reference computation of gas and light on the
//!   CPU (`rendering.md` section 9 items 1, 3, 4, and 8).
//! - [`light`]: lights and emission from hot matter (`matter-format.md`
//!   section 3.3).
//! - [`world`]: the matter pipeline from selection to drawable meshes and
//!   lights, one bounded step of the frame thread (`rendering.md` section
//!   4).
//! - [`render`]: camera-relative scene data, the wgpu renderer, the overlay,
//!   and the headless offscreen target.
//! - [`app`]: the desktop window loop and the headless screenshot run
//!   (native only).
//! - [`benchmark`]: the benchmark start picked by rule
//!   (`rendering.md` section 5.1, native only).
//! - `web`: the browser build on a canvas with WebGPU (`wasm32` with the
//!   `web` feature; see `docs/web.md`).
//!
//! All world math stays in `gx-core`'s `f64` types. `f32` appears only in
//! data handed to the GPU, and only after the camera position has been
//! subtracted with [`gx_core::frames::FrameSystem::relative`].

#![warn(missing_docs)]
// The headless stats object (`app.rs`) is one `serde_json::json!` call.
#![recursion_limit = "256"]

/// Runs `$e`, timed into `crate::memory::$timer` with the `memory-report`
/// feature; without it, just `$e`.
#[cfg(feature = "memory-report")]
macro_rules! timed {
    ($timer:ident, $e:expr) => {
        crate::memory::timed(&crate::memory::$timer, || $e)
    };
}

/// Without the `memory-report` feature: `$e` itself.
#[cfg(not(feature = "memory-report"))]
macro_rules! timed {
    ($timer:ident, $e:expr) => {
        $e
    };
}

// The API drives the built-in controls' state, so it is built where they
// are: native, and the browser build (`web` feature).
/// The allocator every native build of the program uses.
///
/// The frame thread makes a few hundred small allocations a tick while
/// the module workers, the extraction pool, and the tile builders
/// allocate and free megabytes a second on twenty threads. With the
/// system's allocator on Windows they all take one heap's lock: measured
/// 2026-12-05 on a 20 thread machine with 13 threads building and
/// dropping tile-sized buffers, a tick's worth of allocations (0.24 ms
/// alone) took 6 ms at the median, 54 ms at the 95th percentile, and up
/// to 100 ms; with this allocator, which keeps a heap per thread, 0.32 ms
/// and never more than 0.7 ms, and the background threads built 2.8
/// times as much. Flights showed the same from the inside: every phase of
/// the frame thread slow at once while tiles were built and let go.
#[cfg(not(target_arch = "wasm32"))]
pub type ProgramAllocator = mimalloc::MiMalloc;

/// [`ProgramAllocator`], ready to forward to.
#[cfg(not(target_arch = "wasm32"))]
pub const PROGRAM_ALLOCATOR: ProgramAllocator = mimalloc::MiMalloc;

/// The browser keeps the system's allocator: one thread, nothing to wait
/// for.
#[cfg(target_arch = "wasm32")]
pub type ProgramAllocator = std::alloc::System;

/// [`ProgramAllocator`], ready to forward to.
#[cfg(target_arch = "wasm32")]
pub const PROGRAM_ALLOCATOR: ProgramAllocator = std::alloc::System;

// With the memory report, the counting allocator is the global one and
// forwards to this (`src/memory.rs`).
#[cfg(all(not(target_arch = "wasm32"), not(feature = "memory-report")))]
#[global_allocator]
static ALLOCATOR: ProgramAllocator = PROGRAM_ALLOCATOR;

pub mod agitation;
#[cfg(any(not(target_arch = "wasm32"), feature = "web"))]
pub mod api;
pub mod blockers;
pub mod budget;
pub mod camera;
pub mod check_tasks;
pub mod clock;
pub mod config;
#[cfg(any(not(target_arch = "wasm32"), feature = "web"))]
pub mod controls;
pub mod directions;
pub mod discard;
pub mod extract;
pub mod farfield;
pub mod gas;
pub mod inside;
pub mod layers;
pub mod light;
#[cfg(feature = "memory-report")]
pub mod memory;
pub mod multiple;
pub mod options;
pub mod plan;
pub mod protocol;
pub mod read_order;
pub mod redraw;
pub mod reference;
pub mod render;
pub mod rhythm;
pub mod seen;
pub mod selector;
pub mod settings;
pub mod sheet_mesh;
pub mod sim;
pub mod spawn;
pub mod stream;
pub mod tiles;
pub mod transvoxel;
pub mod triangle_sizes;
pub mod volume;
pub mod world;

#[cfg(not(target_arch = "wasm32"))]
pub mod app;
#[cfg(not(target_arch = "wasm32"))]
pub mod benchmark;
#[cfg(not(target_arch = "wasm32"))]
pub mod flight_report;
#[cfg(not(target_arch = "wasm32"))]
pub mod flight_script;
#[cfg(not(target_arch = "wasm32"))]
pub mod hub;
#[cfg(not(target_arch = "wasm32"))]
pub mod mock_hub;
#[cfg(all(target_arch = "wasm32", feature = "web"))]
pub mod web;
