# Architecture

The client applies the laws to compiled matter and draws whatever is near
the camera. It is one program with two parts that share nothing but section
bytes: the worker, which runs compiler modules, and the renderer, which
draws. The specification is `space-model.md` (v2), `client-compute.md`, and
`matter-format.md` in the hub repository's `docs/architecture/`.

## The one rule

The renderer may know physics, never objects.

No module, identifier, string, comment, or file in this repository names
anything in the universe. A frame is an integer: "frame 7". The enforcement is
the core library's vocabulary lint, `scripts/vocab-lint.sh` with
`scripts/vocab-banned.txt` and `scripts/vocab-numbers.txt`, copied here
unchanged and run by `scripts/ci.sh` (with its own test,
`scripts/vocab-lint-test.sh`). A banned word anywhere in a tracked file or
file name, or a banned number (one body's size, mass, spin, orbit, day, or
temperature) in a tracked file, fails the build. Test fixtures use made-up
values. The lint's one exception, a file under `tests/` whose first comment
block carries a `measured-reference:` line, is for a test of a law against a
real measurement; no renderer test uses it.

## Module map

All engine code is in the library crate `renderer` (`crates/renderer`), so the
desktop binary, the headless tests, and the browser build share it. The
worker is its own crate, `gx-worker` (`crates/worker`), so its boundary is a
crate boundary: it only ever sees modules, requests, tile bytes, and section
bytes, and depends on `gx-core` (and natively `gx-module-host`) only.

| `gx-worker` module | What it does | Spec |
|---|---|---|
| `job` | The job (`missing` or `local` direction, with its layer and whether it is shared), the address check, blob hash checks, manifest and tile resolution, section validation; shared by both platforms | `client-compute.md` 1, 3, 4, 5.2 |
| `resolve` | Input resolution, written once as async code over a small platform trait: `gx_inputs`, then memory, cache, directions, stream or compute per input, one flight per address, `X-Inputs-Sha256`, computed `missing` inputs offered; a blocking executor for the native pool | `client-compute.md` 2.8, 10.3, 10.4 |
| `native` | The pool of worker threads running modules with `gx-module-host` (default: cores minus two, at least one), fetching by hash with single flight per name, caching, handing sections over, then offering `missing` sections to the upload lane | `client-compute.md` 1, 4 |
| `queue` | The work order: the three lanes (computes, uploads, checks) and the compute queue, highest priority first, reprioritized and pruned by the wanted set | `client-compute.md` 2.8 |
| `upload` | The upload queue over a small storage trait (`QueueStore`, `MemoryStore`), its 1 GB and 256 MB caps, oldest dropped when full, retries after 2, 4, 8 s up to 5 min, the lane's hold after a `429` from the links route (`LinkHold`), entries of other builds dropped, and the outcome of each try; `upload_disk` is the native queue directory | `client-compute.md` 2.5, 2.8 |
| `check` | The check lane: bounded at 4 (the most check tasks a client holds), a new check skipped when full, a waiting check removed when its task is dropped, and the outcome of each status (`200` match, `202` disputed) | `client-compute.md` 2.6, 2.8 |
| `cache` | The native local cache directory, keyed by kind and hash or address, evicted least recently used by size (default 20 GB) | `client-compute.md` 6 |
| `stats` | Counters for the overlay: modules loaded, module runs, sections computed, the upload queue (entries and bytes), uploads offered, sent, already stored, refused, dropped full, dropped for an old build, retried, link requests, holds of the upload lane; check tasks received, checks queued, run, skipped, reported, matched, disputed, failed | |

`renderer` modules:

| Module | What it does | Spec |
|---|---|---|
| `config` | Environment, `.env`, and command line flags, flags winning | |
| `protocol` | The hub protocol without I/O: clock and its sync, builds and layer configs, directions, upload headers, statuses, URLs, the frame system from the union of the layers' registries | `client-compute.md` 2.2 to 2.5, `matter-format.md` 5 and 6 |
| `hub` | The native hub client v2: client config, clock, active build, build, kept on disk and refreshed in the background; reads from storage through the CDN (sections by address, corrections, modules, frame records, sources, manifests, epoch indexes); directions for the old loop; uploads with the section 2.5 headers; hub requests counted by route | `client-compute.md` 2.3 to 2.7, 7 |
| `plan` | Reads without directions, no I/O: the client config and storage URLs, `corrections.json`, and every key's layers decided from the build (the empty rule, unshared layers, addresses, epoch manifests, corrections) | `client-compute.md` 2.3, 2.4, 2.7, 5.4, 7 |
| `directions` | The client loop as a state machine without I/O: keys decided from a `plan::Plan` (reads by address, a `404` computed) or, in the browser, directions batches of at most 512 keys; deduplication in flight, retries with backoff | `client-compute.md` 1, 2.4, 2.8 |
| `mock_hub` | A small v2 hub for tests and `gx-mock-hub` | `client-compute.md` 2 |
| `sim` | `SimClock` between the origin and now, the relativistic integration of every frame with checkpoints (a coarse history every 65 536 simulated seconds, a fine one around the simulation time for light time) | `space-model.md` 6.1, 6.2, 7 |
| `seen` | Every frame at its retarded state for the camera (position and orientation), the camera re-expressed among them, the emitter shift per lit frame, the frame nearest the crosshair | `space-model.md` 6.4 |
| `camera` | Free camera that floats in root coordinates (or follows a frame), parented to its nearest frame for precision, re-parenting | `space-model.md` 5 |
| `stream` | Cell selection (a target that asks up to three depths ahead from arrived occupancy, and the drawn selection pruned from it, `rendering.md` 3), the cell cache keyed by hash map, decode and composite, the depth transition rule, the native fetcher driving `directions`, the local cache, and the worker pool | `space-model.md` 2, 5, 7, 8; `matter-format.md` 3.5, 6 |
| `extract` | The inputs of one drawn cell's Transvoxel extraction, the surface mesh, the extraction worker pool | `rendering.md` 2, 3.3 |
| `volume` | Gas and plasma as 3D grids, the ray march and its CPU reference | `space-model.md` 2, `matter-format.md` 3.3 |
| `gas` | Gas tiles held for a frame, the level they are fetched to, the gas field over the frame's tops | `matter-format.md` 14, `rendering.md` 9.2, 9.7 |
| `reference` | The reference computation of gas and light on the CPU in `f64`: what hides a light, the share of its disc seen, the line through gas, the light at a surface | `rendering.md` 9.1, 9.3, 9.4, 9.8 |
| `farfield` | Frames too small on screen drawn as point sprites, the transition | `space-model.md` 1 and 2, `matter-format.md` 3.3 |
| `light` | Emitters from the light escaping each frame's depth-0 cell, point lights, the emission lookup table | `matter-format.md` 3.3 |
| `world` | Ties stream, extract, volume, light, and farfield together for one frame | |
| `render::scene` | Camera-relative `f32` positions, surface placement, projection, depth strategy | `space-model.md` 5 |
| `render::overlay` | The overlay text | |
| `render::gpu` | wgpu pipelines: surface, volume, and sprite passes, exposure, display pass | |
| `render::gas_pass` | Gas tiles drawn: the light grid, the march along every pixel's line, the blend over what is behind | `rendering.md` 9.1, 9.2, 9.3 |
| `render::headless` | Offscreen RGBA8 target, readback of it and of the float radiance, PNG | |
| `controls` | Keyboard and mouse bindings for the window and the canvas | |
| `api` | The renderer API (`docs/api.md`): command queue, state snapshot, events, the `Consumer` trait | |
| `app` | Desktop window loop and the headless run; the window is a consumer of `api`, driving each tick through it | |
| `memory` | The memory report, `memory-report` feature only: counting allocator, decode timings, the report types | |
| `redraw` | Whether a scene differs visibly from the last one drawn | `rendering.md` 4 |
| `agitation` | The agitation pattern: CPU reference, uniforms, displacement bounds | `rendering.md` 7.13 |
| `inside` | Where the camera is among a frame's sheets, and what the sheet holding it adds to the view | `rendering.md` 7.14 |
| `web` | The browser build: canvas loop, `fetch` and `WebSocket` hub client, the Cache API cache, the Web Worker driver, the browser fetcher, the `Renderer` class (the web binding of `docs/api.md`) | `space-model.md` 2 and 10, `client-compute.md` 4 and 6 |

Shaders: `src/shaders/surface.wgsl` (lit surfaces), `src/shaders/shade.wgsl`
(the lights, the coarse matter, and the shadow test `V`, put after the
text of `surface.wgsl` and of `gas.wgsl`: one source for both passes),
`src/shaders/gas.wgsl` (gas tiles), `src/shaders/volume.wgsl`
(the ray march), `src/shaders/volume_light.wgsl` (the shares of the lights
cells scatter, with `shade.wgsl` after it), `src/shaders/sprite.wgsl` (far field sprites),
`src/shaders/exposure.wgsl` (luminance, adaptation, tone curve),
`src/render/markers.wgsl` (markers and lines).

Binaries: `gx-renderer` (`src/main.rs`) and `gx-mock-hub`
(`src/bin/gx-mock-hub.rs`).

The workspace also holds `tools/png-stats`, a small crate with no renderer
code that measures screenshots (bright blobs, a lit disc and its two sides,
the centroid of bright pixels, the steepest step between neighboring
pixels) for the end to end run, `scripts/e2e.sh` (`docs/e2e/README.md`).

## The headless run

`app::render_headless_view` draws the simulation at its time (entered at
now, or wherever `--start` and `--start-offset-seconds` put it, clamped
between the origin and now), places the camera for the run's view (`Home`, or the view of a number key, at a factor
of its distance), selects once, and streams until every selected and pinned
cell is resolved. With `--wait-ready-seconds` it waits for every one to be
drawable (`World::ready`: `Ready` with its mesh, or `Empty`; a `Gone` cell
is not ready) and the binary exits non-zero after writing the image when
the time runs out; without it the run renders whatever has settled within
60 s. `--stats-json` writes the overlay statistics of the rendered frame
(`app::HeadlessStats`), including the request totals of the fetcher
(`stream::FetchTally`): cells requested, cells decoded, bytes, and the
round trips of the first and the latest cell; and the counts of
`directions` and the worker: directions requests (0 for a native client,
which decides from the build), sections streamed from the edge, read from
storage (`sections_from_storage`), and read from the local cache,
`corrections_applied`, `hub_requests` (every request sent to the hub, by
route), sections computed here, module
runs, modules loaded, the upload queue (`uploads_queued`,
`uploads_queued_bytes`) and uploads offered, sent, already stored,
refused, dropped full, dropped for an old build, and retried,
`link_requests`, `upload_link_holds` (links requests answered `429`, each
holding the whole upload lane), and `check_tasks_received`, checks queued, run,
skipped, reported (`checks_reported`), matched, disputed, and failed
(`checks_failed`). `--no-overlay`
leaves out the text, the frame markers, and the lines, so only matter is
in the image. `--stay-seconds <s>` (default 0) keeps the run going after
the image and the screenshot are written: the same matter step, the view
held, for that many seconds (uploads, check tasks, and background
requests go on), then the statistics are taken and written and the
binary exits.

`hub`, `mock_hub`, `app`, and `render::headless` are native only. The library
builds for `wasm32-unknown-unknown` without them, with the `web` feature off
or on; with it on, `web` adds the canvas loop and the browser fetch path
(`docs/web.md`). The binaries are empty stubs on `wasm32`, so the whole
package builds for that target.

## The frame loop

The loop ticks: steps 1 to 5 below run about once per display frame while
the camera flies, matter streams, or the exposure settles, and ten times a
second otherwise. A tick builds the scene and draws it only when it differs
visibly from the last one drawn (`redraw`, `rendering.md` section 4).

1. The `SimClock` takes the hub's now (`protocol::ClockSync`, measured at
   start and every minute) as universe time, seconds since the origin
   (`gx_core::clock::universe_seconds` from the hub's `originUtcMs`, or
   from the hub's now at start while the hub has no origin yet; the
   registry epoch is 0, the origin), and advances by the wall-clock delta
   times the rate, clamped between the origin and now; at now it follows
   now. Instants leave the renderer (`getTime`, the HUD, directions) as
   wall-clock milliseconds through `gx_core::clock::wall_ms`.
2. Every frame is integrated to the clock's time with
   `gx_core::integrate::Scheme::Relativistic` (first post-Newtonian gravity,
   oblateness, rotation with torques) in steps of at most 600 s and at most
   1/256 of the shortest dynamical time `sqrt(d^3 / (G (m1 + m2)))` of two
   frames (`sim::max_step`), read from a
   fine `gx_core::history::History` that is rebuilt from a coarse one
   (checkpoints every 65 536 simulated seconds from the origin) whenever the time
   leaves it. A jump anywhere costs at most one coarse interval.
3. The camera moves (`camera::advance`): it keeps its place and view
   direction in root coordinates through the integration, free flight
   moves it, and if `FrameSystem::nearest_frame` of its position differs
   from its frame, it re-parents.
4. Light time: `seen::Seen` solves the light-time equation of every frame
   for the camera's position (for a frame with drawn meshes, over the
   distance to the nearest of them, so a camera at a large body's surface
   sees the surface with its own light time, not its center's) against the
   fine history
   (`gx_core::light::retarded_state`) and builds the frame system of
   retarded states, with the camera at the same place in space among them.
   Everything below reads it.
5. Matter streams: selection (on arrivals, camera moves, and every 100 ms; natively on its own thread, `selector`), requests, directions at the
   simulation time, streamed and computed sections,
   finished meshes, eviction. See "From selection to pixels" below.
6. The scene is built camera-relative with the drawn cells and their lights
   and drawn with the overlay. Each surface draw carries its own light
   positions: where each emitter was one light-travel time before that
   draw's frame is seen (`gx_core::light::retarded_emitter`).

## `f64` versus `f32`

Everything about the world is `f64` and lives in `gx-core` types
(`Vec3`, `Quat`, `Seconds`, `Meters`): frame states, the integrator, the
camera position and orientation, and every transform.

`f32` appears only in data handed to the GPU, built in `render::scene`:
marker and line positions after the camera position has been subtracted with
`FrameSystem::relative`, the rotation from root axes into camera axes, and the
projection. `glam` is used for that GPU-side math only.

## Where the floating origin lives

The camera is a frame id, a position in that frame (relative to its origin,
in its axes), and an orientation relative to the frame axes. Because the
camera lives in its frame's axes it turns with a frame that spins, like any
point addressed in that frame.

Every drawn position is `FrameSystem::relative(point, frame, camera.position,
camera.frame_id)`: the vector from the camera to the point, computed by
carrying both up the frame tree only to their nearest common ancestor, so the
large offsets above it never enter the arithmetic. The result is small near
the camera and is cast to `f32` only then. Nothing on the GPU has a
translation.

Re-parenting converts the position with `FrameSystem::relative` and the
orientation with the frame orientations, so the camera's place and view
direction in space are unchanged. The tests check that the root-space point
agrees to within 1e-6 m and that the camera-relative positions and view
rotation handed to the GPU do not change.

## Depth strategy

Reversed-z with an infinite far plane in `f32` depth (`Depth32Float`). A point
at view distance `z` gets depth `near / z`: 1 at the near plane, falling
toward 0 at infinity. The depth buffer clears to 0 and the test keeps the
greater value. Reversed-z puts the dense end of the float range at the far
distances, which is where a perspective depth needs it, and the infinite far
plane removes the far plane choice. The near plane is chosen per frame as half
the distance to the nearest marker in front of the camera or to the nearest
drawn mesh's bounds, whichever is closer (at least 1 mm).

## Memory budget

One budget in bytes (`src/budget.rs`) covers everything the renderer
caches: built surface tiles (section bytes, summary, geometry material and
shape, composited material), compact surface tiles with their overlays,
cached cells (each ready cell's decoded sections, counted by
`stream::section_heap_bytes`), and extracted meshes
(`SurfaceMesh::heap_bytes`). These byte counts are always compiled; only
the counting allocator is behind the `memory-report` feature.

The budget is chosen once at start by the platform layer
(`budget::platform_budget`); no API option sets it:

| Platform | Budget | Why |
|---|---|---|
| native, headless | 2 GiB | memory to spare, and the same on every machine a benchmark runs on |
| native, the window | a quarter of the physical memory available at launch, at least 512 MiB and at most 2 GiB (`budget::launch_budget`); `--memory-budget` replaces it | most of the budget is tiles kept in case the view returns, and a machine with little memory free begins paging when the process grows by gigabytes |
| browser | 512 MiB | WebAssembly memory never shrinks: the highest point while loading is what the page keeps |
| browser, `matchMedia("(pointer: coarse)")` matches and `navigator.deviceMemory` is 8 or more | 384 MiB | large phones and tablets keep a tab this size, with room to move |
| browser, `matchMedia("(pointer: coarse)")` matches and `navigator.deviceMemory` is under 8 or not reported (Safari), or `navigator.deviceMemory` is at most 4 | 192 MiB | other phones and small tablets end tabs that hold much more |

Eviction runs where it ran before: after each surface selection and every
`EVICT_INTERVAL_SECONDS` for cells (`World::enforce_budget`); the pass
after a surface selection takes the cells' and meshes' bytes from the
latest cell pass instead of counting every cell again. Eviction keeps
to a limit (`budget::Detail::limit`): the budget while the camera moves,
and 70 percent of it (`budget::SETTLE_FRACTION`) once the camera has
been still for 2 s (`budget::DETAIL_WAIT_SECONDS`), so a still view
leaves about 30 percent free for the tiles a pan or a zoom brings in.
Under the limit nothing is evicted for size (cells still age out after
60 s). While over it, what is held and not needed is let go one step at
a time in one order, least recently used first, the deepest level first
on a tie (then by key, so the order is the same on every run):

- A built tile not level-0 and not wanted built (drawn tiles are) goes
  compact; the ancestors the selection walks need only their summaries.
  A later pass drops it if it is still the least recently used.
- A compact tile, a cell, and a mesh not drawn and not in the current
  target go.

One order for both steps: a tile the view left long ago goes before a
tile the view just turned away from loses its built form. With every
built tile taken compact before any tile went (measured 2026-12-05), the
compact tiles of a whole flight filled the budget, none was ever dropped,
and each turn of the view took hundreds of tiles a second to compact and
back.

What the current frame draws, the ancestors the selection walks to reach
it, level-0 tiles, the tiles the latest selection wants built (drawn,
children a split waits on, split tiles about to join) or asked for, the
cell target, and pinned cells are never evicted, even over the limit.
The rest of the selection's `used` set protects nothing past the budget.

When what the view wants at full detail does not fit, detail yields to
the budget instead (`budget::Detail`): after a surface pass that leaves
held bytes over the limit, once the previous step has taken effect (no
build or request outstanding) or 2 s have passed, every split distance
is scaled down one more step of 0.8 (`budget::DETAIL_STEP`, at most 16
steps), so the view draws fewer, coarser tiles; joins wait for the parent
to be built as always, so the view is never open. While the camera
moves the limit is the budget, so the factor steps down only when
eviction cannot get under the budget without dropping what the
selection wants. The factor goes up a step only at a camera still for
2 s, once the held bytes expected after the step (held bytes over
`DETAIL_STEP^2`) have stayed under `SETTLE_FRACTION` of the budget for
2 s, never while the camera moves, and never back to a step found over
the limit since the camera, the view size, or the budget last changed,
so the factor does not swing. Under `SETTLE_FRACTION` of the budget the
factor stays 1 and the drawn tiles do not change.

While the camera moves, built tiles that are no longer wanted built stay
built past `tiles::BUILT_GRACE_SECONDS` (`Surfaces::set_keep_built`): the
free room holds what the view just left, so a pan back draws them at
once. Over the budget eviction compacts them first; once the camera has
been still for 2 s they go compact as before.

While held bytes exceed the limit, the selection asks only for what it
needs at the current view: children of tiles within their split distance
(not out to `PREFETCH` times it) and cells of the drawn target (no cell
whose parent has not arrived, the `AHEAD_DEPTHS` prediction). Asking ahead
resumes once held bytes fall below 90 percent of the limit
(`budget::RESUME_FRACTION`). This keeps the highest point near the budget.

A compact tile is built off the frame thread (`tiles::build_tile`, on a
decode thread natively, in the fetcher's slice in the browser), and
composited there too for the hidden layers of the request, so
`Surfaces::complete_build` only stores the result; it composites again
only when the hidden layers or the tile's overlays changed meanwhile. A
tile that arrives not wanted built is not composited.

## Memory report

A developer tool for measuring what the renderer holds (`src/memory.rs`).
It is the cargo feature `memory-report`, off by default; without it none
of it is compiled, the allocator is the system's, and the release wasm is
unchanged. With it:

- A counting global allocator wraps `std::alloc::System`: live and peak
  bytes in atomics, updated in `alloc`, `alloc_zeroed`, `dealloc`, and
  `realloc`.
- `World::memory_report()` returns `MemoryReport` (serde), in bytes and
  counts. Bytes are `Vec` capacity times element size plus the struct
  itself, counted by each type (`TileGeometry::heap_bytes` for a geometry's
  material, `TileShape::heap_bytes` for its shape,
  `SurfaceMesh::heap_bytes`, `tiles::overlay_heap_bytes`,
  `stream::section_heap_bytes`, which counts samples by length since the
  core library keeps their arrays private). Data shared through an `Arc`
  is counted once, by pointer.
  - `allocator`: `live` and `peak`.
  - `budget`: the `budget`, the bytes it counts (`held`: tiles, cells,
    meshes, and `gas`), whether asking
    ahead is held, the `detail` factor the surface selection scales split
    distances by (1 unless the view's full detail did not fit), whether
    the camera counts as `moving` for it (the limit is the budget while
    it moves, `SETTLE_FRACTION` of it while still), and what
    the latest pass and all passes evicted
    (`compacted`, `tiles`, `cells`, `meshes`).
  - `surfaces`: entries `requested`, `ready` (built or compact),
    `empty`, `gone`; `compact` and `compact_bytes` (section bytes,
    summaries, overlays), `built` and `built_bytes` (the same plus their
    geometries), and the built tiles by reason: `built_drawn`,
    `built_for_split` (children a drawn tile's split waits for),
    `built_for_join` (split tiles about to be drawn again),
    `built_fallback` (ancestors of drawn tiles, kept built so a child
    that cannot cover its part falls back to its nearest built ancestor
    for its own part),
    `built_level_0`, and `built_in_grace` (within the grace time); the
    selection's `used` set, `drawn` count, and `drawn_quarters` (drawn
    entries that are one quarter of a tile); `geometries` and
    `geometry_bytes`, every distinct `TileGeometry` held (tile states,
    bases, the drawn list): each one's material plus each distinct
    `TileShape` once (`shapes`, `shape_bytes`), since a base and its
    composites share one shape `Arc`; of which `composited` copies
    (geometries that are no tile's base) and their material bytes;
    `drawn_geometry_bytes`, what the drawn tiles need (their drawn
    geometry and their bases, each shape once);
    `overlay_bytes` and `drawn_overlay_bytes` for overlay tiles.
  - `cells`: `cached`, `ready`, `selected`; `sample_bytes` of every
    distinct decoded section held (composites and layers) and
    `selected_sample_bytes` for the drawn selection.
  - `meshes`: `count` and `bytes` (positions, vertices, indices by
    capacity) of every held mesh, `shown` and `shown_bytes` for the shown
    selection.
  - `gas`: the CPU copies of the frames' packed gas (`packed`,
    `packed_bytes`, `GasGpu::heap_bytes`) and coarse matter (`coarse`,
    `coarse_bytes`, `CoarseMatter::heap_bytes`), one per frame; both are
    in `held`. Their GPU copies are in `Gpu::gpu_cache_bytes`, with the
    gas pass's grids, maps, and targets (`GasPass::bytes`), the share
    textures of gas in cells (`VolumeLightPass::bytes`), and the storage
    buffer of the coarse matter.
  - `timings`: `count` and `mean_us` of `TileGeometry::new`, of
    `decode_tile` (which includes its `TileGeometry::new` calls), and of a
    cell section's decode, on the session clock (`performance.now()` in
    the browser, which some browsers coarsen).
- Native: `--stats-json` gains a `memory` object, the report when the
  headless frame was drawn, and the overlay gains the line
  `memory live <MB> MB  tile geometry <MB> MB` (megabytes of 10^6 bytes).
  Build with `cargo build --release --features memory-report`.
- Browser: `sh web/build.sh --memory-report`; the loop logs
  `console.log("gx-memory", <json>)` every 5 s. `scripts/memory-pan.mjs`
  pans a page in headless Chrome and prints the WebAssembly memory sizes
  and the latest report every 30 s (`docs/web.md`, "Measuring memory").

`scripts/ci.sh` runs clippy and the renderer's tests with the feature, so
it builds on both platforms.

## Overlay text

The overlay uses `wgpu_text` (a thin wrapper over `glyph_brush`) with the
Hack typeface embedded through `epaint_default_fonts`. `wgpu_text` takes font
bytes directly and does no system font discovery, so every machine draws the
same glyphs and headless images are reproducible. `glyphon` would bring
`cosmic-text` with system font lookup and shaping, which this overlay does not
need.

## Hub client and the client loop

Native reads come without directions (`client-compute.md` sections 1, 2.3,
2.4, 2.7, 6, and 7, approved 2026-12-01). The browser still asks the hub
for directions until it moves too; the coordinator serves both.

**Startup, kept on disk** (`hub::HubClient::connect`, `hub::Kept`). The
client config (`GET /space/{s}/client-config`: `storageUrl` and
`sourceStorageUrl`), the clock origin, the active build id, every build
description read, and `corrections.json` are kept in `kept/{spaceId}/`
under the cache directory, outside the size-evicted cache. With a whole
kept copy the client starts at once without asking the hub; without one it
reads the client config (unless `--edge-url`/`GX_EDGE_URL` and
`--source-storage-url` override both URLs), `GET /space/{s}/clock` (which
sets the origin), `GET /space/{s}/build/active` unless `GX_BUILD_ID` names
a build, and `GET /space/{s}/build/{b}`, and keeps each. In the background
(`HubClient::keep_up`) it measures the clock every minute, reads the client
config once after a kept start, and every 5 minutes reads the corrections
and the active build. A newer build's description is read and kept, then
switched to at the fetcher's next pump (`stream::Fetcher::switch_build`):
work in flight finishes, keys decided from then on take the new build's
addresses, and what is drawn stays drawn. A build with another layer list
(more, fewer, or other layers, matched by layer id) is switched to the
same way, in both clients: the coordinator keeps each key's layers that
are in both builds under their new indices
(`directions::Coordinator::switch_layers`), a gone layer's work in flight
finishes and its result is dropped and never uploaded, and
`FetchEvent::Layers` tells the driver, whose world moves every held cell
and surface tile to the new indices, keeps the shown or hidden state of
each layer in both builds, and asks for every cell and tile again while
it stays drawn (`world::World::switch_layers`), so a new layer's sections
arrive and a gone layer's are no longer drawn. A layer whose address is
unchanged is found again in memory or the local cache. With the hub down and a kept copy, the
client draws from its cache, storage, and computes, and keeps retrying the
hub in the background. The layer configs drive the depth limit of each
frame: the deepest of the registry's `max_depth` and every attached
layer's `maxDepth` (`protocol::frame_system_from_registries`).

**Deciding from the build** (`plan::Plan`, no I/O). For each key and layer:
`empty` when the layer is not attached to the key's frame, when an
exclusive layer of another id owns the frame and this layer is neither an
overlay nor a sheet layer, when the depth (a surface tile's level) exceeds
the layer's max depth for the frame, or when the key is a cell key and the
layer is an overlay or a sheet layer (such a cell is never read, computed,
uploaded, or waited for, and the mock hub applies the same rule); the
registry key and frame keys are never `empty`; an unshared layer
is computed and kept; otherwise the address of
`protocol::BuildDescription::layer_job` at the span of the drawn moment
(clamped between the origin and the hub's now). An epoch layer's manifest
is the one of its span by the core's epoch rule
(`gx_core::epochs::manifest_for_span`) over the epoch index, read by hash
from `{sourceStorageUrl}epochs/` before the registry is asked for. A
correction listed with a later version is read from its `object` and
checked against its `sha256`; a gone one is computed.

Every key, the registry included, goes through `directions::Coordinator`
with that plan (`Coordinator::set_plan`); a hub whose clock reports no
origin keeps the directions loop of the browser:

1. Per layer: `empty` contributes nothing; an unshared layer goes to the
   worker; a shared one is read in this order: memory (the worker's
   in-flight and remembered sections), the local cache by address, then
   `{storageUrl}sections/{address}` through the CDN (at most 16 reads in
   flight, largest projected size first). A section from storage passes
   the library validator against its key before it is drawn and cached by
   address. A `404`, or bytes the validator refuses, is computed; the
   computed section is cached by address exactly like a downloaded one.
   There is no readiness socket: nothing waits on another client.
2. Any other storage answer, a network failure, or a transient worker
   failure is retried after a backoff of 0.25 s doubling to at most 8 s. A
   permanent worker failure (the module failed, or its output fails
   validation) fails the key, which becomes `Gone`.
3. Once every layer has its section, the key completes with the sections
   in the build's layer order and is composited (`matter-format.md` 3.5).

Modules and frame records are read from `{storageUrl}modules/` and
`{storageUrl}frame-records/`, source tiles, manifests, and epoch indexes
from `{sourceStorageUrl}sources/`, `manifests/`, and `epochs/`: the local
cache first, then the CDN, every byte checked against its hash. No hub
`GET` route for blobs is used. Storage reads carry no API key.

Corrections (`client-compute.md` 2.7): `{storageUrl}corrections.json` is
read at startup (the kept copy first, else once before the registry) and
every 5 minutes, and kept; a `404` is no corrections yet. When they
change, every cached copy of a listed address whose hash differs is
deleted.

The directions loop (the browser, and a native client on a hub whose clock
reports no origin): keys are asked about in `POST .../directions` batches
of at most 512, at most two in flight; `ready` sections are streamed by
address and checked against the answer's `sha256`; `missing` and `local`
go to the worker.

The registry is just another key. The renderer waits for the union of all
layers' registries before starting the integrator; the registry load gives
up after 300 s natively and 120 s in the browser with a clear error.

The worker (`gx-worker`), for each `missing` or `local` direction: checks that the
address is the address of the job's inputs (`client-compute.md` 3), fetches
the module by hash (local cache first, every byte checked against its
hash), runs `gx_sources`, resolves the ids through the layer's manifest
(fetched by hash), fetches and checks each tile, runs `gx_compile`,
validates the section with the library validator, hands it to the renderer
at once, and caches it. A section of a shared layer then enters the
upload queue (`client-compute.md` 2.5 and 2.8; `gx_worker::upload`): on
disk beside the cache directory natively (`{cache}-uploads/{space}`, 1 GB,
survives restarts), in IndexedDB in the browser's upload Web Worker
(`web/upload-worker.js`, 256 MB, survives a reload and a closed tab; the
page posts each section to it once, transferring the bytes, and keeps no
upload state); the oldest entry is dropped and counted when full. The
sender asks `POST .../upload-links` for up to 64 entries due now, then
sends each with `PUT url` and exactly the link's headers straight to
storage, at most 4 in flight, on the async runtime (natively) or in the
upload Web Worker (browser), which also computes the SHA-256. Storage `200`,
`stored` (a different hash is reported through the check route), and
`refused` `400`, `403`, `409` end an entry; anything else is tried again
after 2, 4, 8 seconds and so on up to 5 minutes. A `429` from the links
route is the key's limit, not a section's: the batch goes back without
counting a try and the whole lane holds (`gx_worker::LinkHold`, the same
rule in the upload Web Worker), asking for no links until the hold ends:
2 seconds, doubling with each `429` in a row up to 5 minutes, or the
hub's `Retry-After` (at least 1 second) when it sends one; the first
answer that is not `429` clears it, and each hold is counted
(`upload_link_holds`). Entries of a build that is
no longer active are dropped, and nothing is sent at a compute budget of 0.
Uploads never delay a result reaching the renderer. An unshared section is
never queued. The hub's `PUT .../section/{address}` is no longer used.
Natively the modules run on a pool of threads with `gx-module-host`
(1 GiB and 60 s per call); in the browser in a dedicated Web Worker with
the browser's `WebAssembly` (`docs/web.md`).

Work order (`client-compute.md` 2.8, `gx_worker::queue`): three lanes,
strictly ordered: wanted computes, then uploads, then checks. A lower lane
starts work only when no higher lane has any waiting, and a free thread
never waits while a compute does. Computes start highest priority first
(the key's projected size on screen), with one rule before it
(`rendering.md` 7.6, `directions::drawn_first`): a surface tile already
drawn and waiting only on overlays (it has had a partial completion) goes
before every key with nothing drawn, from that completion on and through
every later change of priorities; within each group the order stays the
projected size. On every new wanted set, and on every partial
completion, the waiting
ones take their key's new priority, and those whose key left the set are
removed before they start and reported as dropped, so the coordinator
takes them up again from the kept answer if the key comes back. A
running job finishes and its section is cached. Uploads are network I/O
and never take a compute thread or wait for computes: natively the
fetcher sends each offer on its tokio runtime as soon as it enters the
lane, in the browser in its own upload Web Worker, off the page's thread
and apart from the module worker. At
most four are in flight (`gx_worker::MAX_UPLOADS_IN_FLIGHT`); while four
are in flight the lane keeps the rest (bounded at 64, oldest dropped)
and a finished request sends the next. Uploads used to wait until no
compute waited; a burst of computes then overflowed the lane and most
offers were dropped, so the hub never filled.

Checks (`client-compute.md` 2.6 and 2.8, `check_tasks`,
`gx_worker::check`): the hub hands out check tasks; the client chooses
nothing to check itself (the seeded random choice and `checkRate` are
gone). Both clients ask `POST .../check-tasks` with `max` 4 minus the
tasks they hold and `near` the 16 highest-priority wanted cells and
surface tiles (`directions::Coordinator::near_keys`; once the view is
settled and its wanted set holds none, those of the last wanted set that
held any), only once the view has wanted a cell or a tile
(`directions::Coordinator::view_started`, which stays true after the view
settles: a settled view still asks) and while no compute for the view waits
(natively the pool's waiting computes, in the browser the page's job
queue) and no key of the view is in flight (a read in flight can still
miss and turn into a compute), with computing on and the origin known,
at most once every 10 seconds, and 60 seconds after an empty answer. A
task (`{layer, key, spanIndex}`) is built from the build the normal way:
`plan::Plan::check_task_job` (the epoch layer's manifest of the task's
span included), or `protocol::check_task_job` without a plan
(`BuildDescription::layer_job`, slots and frame records included). It
goes into the check lane (at most 4), which runs only when no compute
and no upload waits: natively the recompute runs on a pool thread and
the report on the tokio runtime; in the browser the recompute runs in
the Web Worker when it is idle and no compute waits (uploads there run
in the upload Web Worker and do not hold it back). Inputs are resolved
as for a compute, and the report
`POST .../section/{address}/check` (body `{"sha256"}`, headers `X-Layer`,
`X-Key`, `X-Span-Index`, and `X-Inputs-Sha256` for a layer with inputs)
is sent once per task. Every task held ends: reported, or finished at
once and counted in `checks_failed` with its reason logged (natively
through `tracing`, in the browser on the console) when it cannot be built
(an unshared layer, a layer the build lacks), queued, recomputed, or
reported (no answer, or an answer other than `200`, `202`, or `409`); a
task not finished within 5 minutes of being received
(`check_tasks::TASK_TIMEOUT_SECONDS`) is taken out of the check lane if
it waits there, finished, and counted as failed, and a later end of it is
not counted again. When the hub
answers `disputed`, the computed section takes the stored one's place
for that address (`directions::Coordinator::replace`): a read of the
address (not a correction's object) draws the computed section, and a
cell or tile the view still wants completes again with it. The counts
are `check_tasks_received`, `checks_reported` (reports the hub took:
`match`, `disputed`, or `409`), `checks_matched`, `checks_disputed`, and
`checks_failed`, in the headless JSON and the API's `stats` event (with
`checks_queued`, `checks_run`, `checks_skipped` in the headless JSON).
Received tasks end as `checks_reported` plus `checks_failed`.

`tests/mock_hub.rs`,
`check_tasks_for_registry_and_frame_keys_after_the_view_settled_are_reported`,
holds the hub's answer until the view settled, hands out tasks for the
registry key and frame keys of layers the view draws, then a second
round that needs a new request from the settled view, whose wanted set
is empty.

The local cache (`client-compute.md` 6) holds modules, manifests, tiles,
and sections keyed by kind and hash or address. Natively it is a
directory, by default `gx-renderer` under the platform cache directory,
moved with `--cache-dir`, limited with `--cache-max-bytes` (default 20 GB),
and turned off with `--no-cache`. In the browser it is the Cache API under
the same keys. Everything in it is immutable, so it is evicted by size
alone, least recently used first. A hit never touches the network.

**Open item: the cost of many small files under a virus scanner.** The
native cache writes one file per entry, and the upload queue beside it one
per section, so a flight that streams and computes writes thousands of
small files a minute. A scanner that checks every file as it is written
then does more CPU work than the renderer. Measured 2026-12-06 on a
Windows laptop (20 threads) with Microsoft Defender's real-time protection:
the renderer used 3.7 cores while it loaded and the whole machine ran at
75%; with the protection off the renderer used 3.1 cores and the machine
ran at 29%. With it on, the laptop's firmware raised its thermal alarm and
hibernated the machine 2 to 10 minutes into each of five flights; with it
off, a flight of 14.5 minutes raised none. Excluding the two directories
from scanning is a workaround for one machine, not something to ask of
every user. Not decided: how the renderer stops causing this. Candidates
are a cache held in a few large files instead of one per entry, fewer or
batched writes, and a lower default for the worker threads; none is
measured yet.

## From selection to pixels

Each step knows physics and geometry only. A cell is a cell, a hot sample is
a light, a dense sample is a surface.

Surface tile selection (`tiles::Surfaces::select`, `rendering.md` 7.2
and 7.6) runs every frame on the frame's clock. A tile replaces its
parent only when each child has its surface tile and every shown overlay
layer has arrived for it, failed for it (an invalid section or a module
error, logged once), or is not `required` (`client-compute.md` 2.2) and
`tiles::OVERLAY_WAIT_SECONDS` (2 s) have passed since the child's surface
tile arrived, and every shown sheet layer's tile (`rendering.md` 7.9)
has arrived or failed, with no time limit. A hidden overlay or sheet
layer is never waited for, and level-0 tiles draw as soon as their
surface tiles arrive.

Sections under a surface key are decoded by their layer's kind
(`protocol::LayerKinds`, from the build's `overlay`, `sheet`, and
`target`): plain layers give the base, overlay layers overlays, sheet
layers sheet tiles (`gx_core::sheet::Sheet`). The coordinator treats
overlay and sheet layers alike (`directions::Coordinator::set_late_layers`):
a surface key completes as soon as its plain layers have, and again as
each overlay or sheet arrives, so sheet tiles are fetched or computed
with the key's priority. A tile of an overlay or sheet layer that
arrives flagged ENDS (`matter-format.md` 12.4 and 13.5, `rendering.md`
7.16, read with `gx_core::overlay::ends` and `gx_core::sheet::ends`) is
remembered by the coordinator per layer and span; every surface key
below it (`SurfaceKey::is_below`) then takes an empty tile of that
layer at once, with no stream, read, or compute, and the rest of the
renderer sees it as an empty tile that arrived. The key's other layers
are asked for as before, and a key below that was already asked for
finishes normally. The memory holds no key below another and is cleared
when answers are forgotten or layers switched
(`directions` module docs, item 7). The debug text's sheet line,
`sheet tiles N  failed N  ended N  X MB`, and the flight report's
`sheet_tiles_ended` count the layers of keys answered this way
(`DirectionStats::layers_ended`). An exclusive layer empties neither. Each tile
holds its sheets in layer order beside its overlays
(`tiles::Surfaces::sheets`); an invalid one is logged once and left out.
An overlay with a `target` is held, marked with its sheet
(`tiles::DecodedTile::targets`), and never composited over the base:
when shown it is composited over that sheet's albedo and roughness per
vertex in layer order (`rendering.md` 7.13,
`gx_core::overlay::composite_material`, so an AGITATION_ONLY tile leaves
them alone), and waited for and rebuilt on arrival or on showing and
hiding exactly as an overlay of the base. On a fluid sheet the same
overlays give per vertex the agitation (`SheetMesh::agitation`,
`gx_core::overlay::composite_agitation`; the direction is its part along
the top, normalized, or zero for none; empty for a solid sheet or where
no overlay gives height). The agitation pattern (below, "The agitation
pattern") moves the top by the bands the tile's quads can carry; the
sheet's vertex roughness sent to the GPU is the mirror reflection's,
`SheetMesh::mirror_roughness`, which widens the GGX `alpha = r^2` by the
root mean square slope of the share of the height in the bands not
displaced, `alpha' = min(1, sqrt(alpha^2 + (q h_f / L)^2))` with `q = 2
pi` (`sheet_mesh::SLOPE_TO_ALPHA`, derived in its docs) and `h_f` that
share (`agitation::undisplaced_height`). Checked headless by
`tests/sheets_agitated.rs`.
Each shown sheet of a built tile becomes its own mesh on the tile's
vertex grid (`sheet_mesh::with_sheets`, `rendering.md` 7.9): positions
from its top over the base tile's reference ellipsoid by the core
library's geometry in `f64`, normals from the top's border ring, morph
targets from the parent's top, and per vertex its presence and the
parent's, its thickness and the parent's (what is below is the highest
of the base height and the earlier shown sheets' tops present there;
the thickness is kept signed, `sheet_mesh::signed_thickness`: below 0
where the top is under what is below, 0 where the sheet is not
present), how much of what is below it is the top of an earlier sheet
with rhythms (`SheetMesh::rides_on` and `rides`: the sheet lies on that
one there), albedo (the tile's 16 bit values as `value / 65535`,
`gx_core::sheet::albedo_ratio`, in `sheet_mesh`'s `material` alone, so a
version 3 tile keeps its finer steps and a version 1 or 2 value `v`,
held as `257 v`, draws as `v / 255` exactly), extinction per band, roughness, radiating temperature, its
mirror reflectance at normal incidence (`gx_core::sheet::mirror_reflectance`
of the tile's refractive index), and the optical depth along the normal
of the shown sheets above it, own and the parent's, per band (the sum of
extinction times thickness); the base of a tile with shown sheets
carries the same (`tiles::TileGeometry::depth_above`), uploaded as a
second vertex buffer. Both are used only while the camera is inside a
sheet (below). Sheets are seen through by `rendering.md` 7.10
(the rule is written out at the top of `shaders/surface.wgsl`): the
bases are drawn as without sheets; then, after
every base, each tile's sheets in layer order from the lowest up, each
drawn twice with the depth test on and depth written: `fs_sheet_through`
multiplies what is in the target by `(1 - F) T(s_v) T_l` per band (plain
blending, target times source), and `fs_sheet` adds the mirror
reflection (GGX with Schlick's F from the mirror reflectance), the
returned light `(1 - F) (1 - T(s_v)) (albedo / pi) E`, and the emission
times `1 - T(s_v)` (target plus source). `s_v = d / max(n . v, c)` from
the morphed thickness; `F` in the `1 - F` factors is Schlick's at
`n . v`. `T_l` is the light that reaches what is below through the
sheet, `T(s_l)` with `s_l = d / max(n . l, c)` at the fragment of the
top the line of sight crosses: one light's exactly, several lights'
weighted by the irradiance each gives the top, 1 where none reaches it.
What is below is therefore lit as without the sheet and dimmed where,
and only where, the sheet is drawn over it: beside a sheet's edge
nothing is darkened (until 2026-12-10 the base and the lower sheets
were lit through an optical depth interpolated between their own
vertices, which drew a dark band half a quad wide along every edge of
an opaque sheet; `tests/sheets_seen_through.rs`,
`beside_the_edge_of_a_sheet_the_base_is_lit_as_without_it`). The
emission of what is below is multiplied by `T_l` too, which the rule
does not ask for. While the camera is inside a sheet of the frame no
top lies between it and what is below, so that frame's bases are drawn
by `vs_tile_below` and `fs_tile_below`, each light's irradiance
multiplied by `exp(-tau / max(n . l, c))` with `tau` the stored optical
depth above. The floor `c` is `sheet_mesh::COSINE_FLOOR`, 0.05: a line stays
inside a sheet for at most 20 times its thickness. Both builds use the
same shader and blending. A sheet is discarded where the morphed
presence is below one half or the morphed thickness, signed, is not
above 0 (`not_shown`: `rendering.md` 7.9, drawn only where its top is
above what is below it), and drawn with the tile's own index range, so
it follows every quarter and part fallback. The thickness decides which
of two tops is in front; the depth test only agrees with it: each
sheet above the lowest is lifted along its own normal by 4 steps of an
`f32` of its distance from the frame's anchor per place above the
lowest, and every sheet's depth is brought toward the camera along the
line of sight by 16 steps of an `f32` of its distance per place (a step
is 2^-23 of the size; `SHEET_ANCHOR_STEPS`, `SHEET_CAMERA_STEPS`), more than `f32` positions
and the depth buffer can blur, so a sheet a few millimeters thick on
another shows whole, without specks of the one under it. A tile without shown sheets
is drawn by `vs_tile` and `fs_surface` as before. A tile's drawn bounds hold the tops of its
shown sheets only (`tiles::TileGeometry::drawn_bounds`, `rendering.md`
7.7 and 7.9): a compact tile keeps each sheet's top box
(`sheet_mesh::top_bounds`, worked out when the tile is decoded) and its
summary is widened by the shown ones, so hiding every sheet layer
selects exactly the tiles of a build without them. The base heights
that tell what is below a sheet are kept only by a tile decoded with a
sheet layer's section (`tiles::TileGeometry::under_sheets`); any other
tile holds the bytes it held before sheets. Where a sheet is present at
every vertex, own and parent, and hides what is below it
(`gx_core::sheet::hides`) at every vertex, the base and the lower sheets
are left out (`rendering.md` 7.11), counted as `FrameStats::hidden_below`.
A tile without shown sheets keeps its geometry as before. Sheet counts and bytes are
`tiles::Surfaces::sheet_counts`, shown on the overlay text once a sheet
tile has come and written to `--stats-json`.

Gas tiles (`matter-format.md` 14, `rendering.md` 9.2 and 9.7, module
`gas`): a sheet layer's answer to a surface key may be a gas tile
(`gx_core::gas::is_gas`). It is decoded off the frame thread with the
other sections into `tiles::DecodedTile::gas`, apart from the sheets, so
nothing of the stack (`sheetTop`, `raycast`, the camera limit, the
selection's extents, the hidden-below rule, the far view's albedo) sees
it. A layer is a gas layer once a tile of it is a gas tile
(`tiles::Surfaces::gas_layers`); a tile of the other kind from a layer
that already answered with one kind fails like an invalid tile. Gas tiles
are fetched to level `gas::GAS_LEVEL` (0 for now, to be fixed by
measurement): the coordinator answers every finer key of a gas layer
with an empty gas tile at once, as below a tile flagged ENDS
(`directions`, module docs, item 8), so it is never asked for and nothing
waits for it. At level 0 the six root tiles every selection already holds
carry the gas of the whole frame. Non-empty gas tiles are held whole,
never compacted, and counted in the memory budget; counts and bytes are
`tiles::Surfaces::gas_counts`, shown on the overlay text once a gas tile
has come, written to `--stats-json` and the flight report.
`tiles::Surfaces::gas_field` gives a frame's `gas::GasField` (none for a
frame without surface tiles): per band the extinction and scattering at
a point, each shown layer's absorption, `forward`, and temperature, from
`gx_core::gas::density_at`, in `f64` and owning its tiles so it can be
used off the frame thread. Given the frame's tops
(`GasField::set_tops`, a `reference::Tops`), the gas is only above the
base surface and every solid and fluid sheet present, read from the
finest tiles held at the place.

The gas is drawn by `render::gas_pass` (`rendering.md` 9.1 to 9.3).
`World::draw_list` packs each frame's shown gas layers into one array
of words (`gas::GasGpu`: per layer and face the tile's heights,
constants, band radiance of its temperature, and densities), packed
again only when a gas tile arrives or a layer is shown or hidden
(`DrawList::gas`); the scene places it (`render::scene::GasDraw`, the
farthest frame first, only for a frame whose tiles are drawn). After the
sprite pass and before the view from inside a sheet, for each frame: a
compute pass makes the light let through (`T_l V`) at a grid of
`32 x 32` places per face and 24 heights per light, made again only
when the gas, the lights or frames tested change, or a light turned by
1/512 rad as seen from the frame; a full-screen pass marches every
pixel's line in 64 steps up to the surface depth or out of the ball
around the gas, writing the gas's radiance and the share let through;
two blended draws multiply the radiance target by the share and add the
radiance. A scene without gas begins no pass. The checks against the
reference are `tests/gas_drawn.rs`.

The reference computation of gas and light (`rendering.md` 9.1, 9.3,
9.4, and 9.8, module `reference`) runs on the CPU in `f64` and draws
nothing; later passes are checked against it. A `reference::Scene` holds
each frame's matter that can hide a light (`reference::Matter`: the
tops of the tiles of level `reference::LIGHT_LEVEL`, 0 for now, for a
frame with surface tiles; the level set `occupancy = 0.5` of the solid
and fluid samples of the depth-0 cell otherwise), each frame's gas
field, and the lights. `reference::visibility` is the share of a light's
disc seen (256 points on a sunflower spiral, error at most
`reference::DISC_ERROR` for a straight edge), `reference::light_irradiance`
is `E_l = (I / d^2) V T_l`, `reference::march_line` integrates the rule
of 9.1 along a line (with `M = 0`) by the step rule in the module docs,
and `reference::surface_irradiance` and `reference::gas_irradiance` give
the light at a surface point (9.4). The checks are `tests/gas_light.rs`.

Light scattered more than once (`rendering.md` 9.6): the reference is
`reference::scattered_more`, random walks with a fixed seed and their
standard error. The estimate is module `multiple`, on the CPU in `f64`
(built for wasm too): after Hillaire (2020), everything after the first
scattering spread evenly over directions, `M = L_2 / (1 - f)` from the
light scattered twice and the share scattered again, along 64 lines
from each point, from the frame's own gas tiles and coarse tops.
`multiple::Table` holds `M` per unit of a light's irradiance with
nothing in the way by place, height, the light's cosine from the normal,
and its direction around the normal, so it does not depend on where a
light is (`multiple::GPU_SIZE`: 3.0 MiB a frame, 8 filtered reads a
light); it is made in parts. `reference::march_line_with` and
`reference::gas_irradiance_with` add `k_s M` from the tables, the CPU
result the GPU port matches. The checks and the measured errors are
`tests/scattered_more.rs`.

Rhythms (`rendering.md` 7.12, `matter-format.md` 13.4, module
`rhythm`): a sheet mesh keeps its tile's rhythm rates and own and parent
terms (`SheetMesh::rhythms`, `None` without rhythms). Each tick
`World::draw_list` gives every drawn tile with rhythms its offset grids
(`rhythm::Rhythms::evaluate`, into `TileDrawInfo::rhythms`): the
layer's span time at the moment the frame is seen
(`rhythm::span_seconds` of `Seen::shown_time`, from the Unix epoch when
the layer's `usesOrigin` is false, from the origin when true; the origin
comes with the view, `Seen::with_origin_utc_ms`), then
`gx_core::sheet::rhythm_phases` once per distinct rate list and time,
`rhythm_grid`, and `parent_rhythm_grid`. Grids whose time has not
changed are reused, so a stopped clock does no work, and so are grids
whose rhythms cannot have moved the top by more than
`rhythm::LAG_PX` (1/16) pixel at the tile's nearest distance since they
were worked out (`rhythm::speed`, the fastest a stored vertex moves);
a view without rhythms does none of this. The GPU gets per sheet mesh a 480 byte uniform
(group 2 of the sheet pipelines, at a dynamic offset; entry 0 all zero
for sheets without rhythms) with both grids, the frame's anchor, and the
reference ellipsoid's radii; `vs_sheet` interpolates the grids at the
vertex's `(i, j)` (from its vertex index) and moves the position along
the ellipsoid's normal there by the own offset and the morph target by
the parent offset, so a tile still meets a coarser neighbor
(`rhythm::displaced` is its CPU mirror, used by the seam proof
`tiles::tests::a_sheet_with_rhythms_meets_without_gaps`). The sheet's
own thickness, and so `s_v` and `T_l`, moves with the offset where the
sheet is present, less the offset of what is below it where it lies on
an earlier sheet with rhythms (`SheetMesh::rides_on`; that sheet's
grids go into the uniform beside its own, and `rides` weights them per
vertex): a sheet floating on one that rises and falls keeps its
thickness (`api::query` tests,
`a_sheet_on_a_moving_sheet_keeps_its_thickness`). The grids of all
sheets of a tile are worked out at the same moment
(`rhythm::Rhythms::evaluate`), so one is never drawn ahead of the other.
The stored optical depth used from inside a sheet uses the stored tops. A scene needs drawing when the largest change of a
drawn tile's offsets since the last frame, seen from the tile's nearest
distance, reaches a quarter pixel (`redraw::rhythm_moved`).

The view from inside a sheet (`rendering.md` 7.14, module `inside`):
`render::scene::add_matter` sets `Scene::inside` each frame from the
drawn tiles (`inside::view`): along the camera's direction from each
frame's origin with drawn sheets, the finest drawn tile there gives the
base and each shown sheet's top (rhythms included, agitation not), and
the camera is inside the sheet it is below the top of, above what is
below, where present. `render::gpu` then draws every shown sheet of the
frame above it from beneath over the radiance target, outermost first,
draws that sheet's top from beneath into its own depth target, and runs
`shaders/inside.wgsl` after the sprites (`docs/shading.md`, "Inside a sheet"). `Scene::inside` is
`None` outside every sheet, and the frame is drawn as before.

An arrived tile is held built (its geometry and decoded sheets) or
compact (its surface and sheet section bytes, its overlays, its empty
sheets, and a `tiles::TileSummary`). The selection
walks on summaries, so only drawn tiles need geometry. A tile is built
while it is drawn, while it is a level-0 tile, while it is a child (in
the view cone, not below the horizon) of a drawn tile within its split
distance, or while it is split, beyond its split distance, and about to
be drawn again; split ancestors the walk passes through are not; a
compact tile wanted built is built off the
frame thread (`tiles::Surfaces::take_builds`, on the native fetcher's
decode threads, in the browser fetcher's slice of at most
`web::fetch::BUILD_SLICE_SECONDS`, largest projected size first). A tile
splits only when the tiles its children will draw are built; a split
tile beyond its split distance and not built keeps drawing its children
until it is built, then joins. A built tile not
wanted built for `tiles::BUILT_GRACE_SECONDS` (2 s) goes back to compact.

1. **Selection** (`stream::select_all`, run by `selector` on its own thread natively and inline in the browser, when results arrive, when the camera or view changes, and every 100 ms). Pixel error, view cone, and refinability from occupancy only; no occlusion culling and no shape model (`rendering.md` 1.1 and 3.1). It builds the target (asking up to three depths ahead of what has arrived, balanced 2:1) and the drawn selection (only arrived cells, split only when every child and its same-depth neighbors have arrived). The `stream` module docs have the details; `rendering.md` is the contract.
2. **The cell cache** (`stream::CellCache`), keyed by
   `(frame_id, depth, x, y, z)`:

   | State | Meaning |
   |---|---|
   | `Missing` | Selected, not requested yet |
   | `Requested` | The client loop is resolving it (directions, streams, or a module run); at most 512 at once, largest projected size first |
   | `Ready(cell)` | Every layer's section, decoded and composited |
   | `Empty` | Every layer is `empty`, or the composite holds no matter |
   | `Gone` | Sections that fail validation, or a module that failed |

   A request stays `Requested` until every layer has its section; the
   client loop retries on its own. Cells not
   selected (or drawn as a stand-in) for 60 s are evicted; past that, the
   memory budget evicts (see "Memory budget"). Cells of the target,
   pinned cells, and requests in flight are never evicted.
3. **Decode and composite** (`stream::decode_cell`).
   `gx_core::matter::decode` validates every layer's section; each
   section's `cell_origin` and `cell_edge` must also match the registry's
   geometry for the key (`matter-format.md` 3.1); then
   `gx_core::matter::composite` combines the layers. The composited
   `Section` is kept together with its emitter if it is a depth-0 cell
   (step 5).
4. **Extraction** (`extract`) runs on a pool of `std::thread` workers fed by
   a channel: every drawn cell is extracted with the Transvoxel algorithm
   (`transvoxel`, `rendering.md` section 2) at the level set
   `occupancy = 0.5` of its solid and fluid samples. Gas and plasma samples
   count as occupancy 0 here. Its inputs (`extract::CellInputs`) are the
   drawn selection and the sections, one depth coarser, at its depth, and
   one depth finer, in the region of the cell grown by one cell of its
   depth on every side: same-depth neighbors give the values on shared
   faces, a face with a neighbor drawn one depth finer gets transition
   cells, and a face with a neighbor drawn one depth coarser is owned by
   this, the finer, side. A cell is extracted only from inputs that are
   present or known empty; an extraction that reads anything else gives no
   mesh and waits. `World` extracts a cell again only when its inputs
   change, found from arrivals and selection changes; the previous mesh is
   drawn until the new one is done. The browser build, with no threads,
   extracts inline. Extraction time per cell (median and 95th percentile)
   is reported in `--stats-json` (`extraction_ms_p50`,
   `extraction_ms_p95`) and by the budget test.
   **Volumes** (`volume`): the gas and plasma samples of the same section
   become a `VolumeGrid` at decode time, drawn by ray marching
   (`docs/shading.md`). A cell whose densest sample is gas or plasma is
   therefore a volume, and a cell with both kinds draws a mesh and a
   volume.
5. **Lights** (`light`). Every frame with mass has its depth-0 cell pinned
   (fetched once, never evicted). That cell holds all of the frame's
   matter, so its boundary is the frame's boundary with space, and the
   light escaping it is the light the frame sends out:
   `gx_core::emission::summarize(section, 0 K)`, radiative transfer
   through the section (opaque solids and fluids radiate from their exposed
   faces, gas and plasma by their extinction) at each sample's radiating
   temperature (`matter-format.md` 3.3). Finer cells give no lights: their
   boundaries face other matter of the same frame. There is no temperature
   cutoff: an emitter is a light when its light, at its own matter's
   radius, reaches the faintest radiance the exposure pass shows
   (`light::MIN_LIGHT_RADIANCE`). Frame emitters are point lights of
   radiant intensity `band_power / (4 pi)` per band, and every frame
   reflects them toward every other (`rendering.md` 9.5); each lit frame
   receives the eight that deliver the most to it
   (`light::choose_frame_lights`), and the far sprites the eight strongest
   emitters.
6. **Draw set** (`stream::CellCache::draw_set`), with the depth transition
   rule below, and the **far field** (`farfield`): a frame with mass whose
   matter (the ball of the volume its depth-0 cell fills; before that cell
   arrives, the ball around its cube) projects to under 2 px has no cells selected
   and is a point sprite instead; between 2 and 8 px the sprite fades out
   as the cells fade in. The sprite's brightness comes from the frame's
   pinned depth-0 cell, with the albedo of a frame with surface tiles the
   mean its level-0 tiles show once they and their shown overlays and
   sheets have arrived (`World::far_field_cell`, `docs/shading.md`).
7. **Placement** (`render::scene::add_matter`). A mesh is uploaded once
   with positions relative to its cell origin in `f32`. Per frame, the cell
   origin is made relative to the camera in `f64` with
   `FrameSystem::relative` and cast to `f32`; that offset and the frame's
   rotation are the draw's model transform. Volumes are placed the same way
   and sorted farthest first; light and sprite positions go through the
   same `f64` camera-relative step. The near plane also comes in to half the
   distance to the nearest mesh bounds or gas box.
8. **Shading and exposure** (`render::gpu`, `docs/shading.md`): the lit
   surface pass into a float target, the volume pass, the sprite pass,
   the exposure (automatic, or fixed with `--exposure-stops`), the tone
   curve, then markers, lines, and the overlay.

## The agitation pattern

`rendering.md` section 7 item 13, `matter-format.md` section 12.3. The
shape the renderer gives an agitated fluid sheet's top: one continuous
function of the position `p` in frame coordinates (meters) and the
universe time `t` (seconds) shown, so nothing changes at a tile edge, a
level change, a face edge, or when the anchor moves. The reference is
`src/agitation.rs` (`agitation::height`, in `f64`); `pattern` in
`shaders/surface.wgsl` is the same function in `f32` through the
anchor's split, and `agitation::at_anchor` is that path on the CPU,
which `tests/agitation_pattern.rs` compares the shader against.

Per vertex the agitation is the composited overlays' height `h`, length
`L`, and unit direction `u` along the top (zero for none). The frame's
gravity `g` is one value per frame: the magnitude of
`gx_core::gravity::acceleration_at` with the frame's own mass at its
origin, at the point `(a, 0, 0)` of its reference ellipsoid of radius `a`
(`agitation::frame_gravity`).

1. **Bands.** Band `j` is a lattice of cell size `2^j` meters. With
   `l = log2 L`, `j0 = floor(l)`, `f = l - j0`, a vertex uses the bands
   `j0 - 1`, `j0`, `j0 + 1` with weights `c = ((1 - f) / 2, (1 - f) + f
   / 2, f)` (`agitation::band_weights`) and amplitudes `h c_k / (|c|
   N)`, `N = 0.2699` the root mean square of one band of noise
   (`agitation::NOISE_RMS`), so the pattern's root mean square height is
   `h`. The uniforms carry bands `-5 ..= 14` (`J_LOW`, `BANDS`), which
   every length a code gives uses.
2. **Lattice axes.** Positions and directions are first turned by a
   fixed rotation (`agitation::TURN`, `AGIT_TURN`), so no level top in
   frame axes lies along a lattice plane.
3. **Noise.** Gradient noise over the lattice: at cell `c` and fraction
   `x` (each in `0 ..= 1`), the eight corners' gradients dotted with the
   offsets from them, blended by the fade `6x^5 - 15x^4 + 10x^3`. A
   corner's gradient is one of the twelve `(+-1, +-1, 0)` and its
   permutations, picked by `hash % 12` from the hash of the band and the
   corner, each axis taken modulo 4096 (`agitation::cell_hash`, the 32
   bit `hash` of `agitation::hash`), so every band repeats every 4096
   cells per axis.
4. **Travel and two phases.** `s = gx_core::overlay::agitation_speed(g,
   2^j)` and the window `W = 8 2^j / s`. Phase `k` (0 or 1) runs on
   `t_k = t + k W / 2`: window `n_k = floor(t_k / W)`, `tau_k = t_k - n_k
   W`. Each phase is the noise at `p / 2^j - u s tau_k / 2^j + o(n_k, j,
   k)`, with `o` a lattice offset of three whole cells from the hash of
   the window's index (`agitation::window_offset`), so the pattern does
   not repeat from one window to the next. They blend with `w_a =
   sin^2(pi tau_0 / W)`, `w_b = 1 - w_a`, divided by `sqrt(w_a^2 +
   w_b^2)`: a phase weighs zero where it restarts, and the root mean
   square is kept.
5. **Precision.** Per band and phase the CPU splits the anchor's lattice
   position in `f64` into a whole cell plus the window's offset, modulo
   4096, and a fraction, and sends them with the travel `s tau / 2^j` and
   `w_a` as uniforms (`agitation::Bands`, 60 `vec4` after the rhythms in
   the `Rhythm` uniform, one entry per sheet mesh with rhythms or
   displaced agitation). The shader adds the anchor-relative position
   over `2^j`. The same point gives the same pattern before and after an
   anchor move.
6. **Displacement.** A band moves the top when its cell is at least 4
   quads of the tile long: from `agitation::displaced_from` of the
   level's nominal quad length (`agitation::quad_length`), own and the
   parent's (one band coarser), so tiles of one level agree. In
   `vs_sheet` the vertex moves along the reference ellipsoid's normal by
   the displaced bands at its stored position; the morph target moves by
   the mean of the moves at the parent's two vertices whose mean it is
   (`agitation::moved` is the reference), so a vertex shared by two tiles
   of any levels moves alike in both. The normal follows the moved top:
   the stored normal tilted by the pattern's slope along two tangents, by
   forward differences of step `2^j_min / 16` (`agit_normal`,
   `agitation::normal_at_anchor`). The thickness grows by the move where
   the sheet has matter. Finer bands only widen the roughness (above).
   Presence, the stored top, and the camera are never moved.
7. **Redraw.** While the displaced bands can move a drawn vertex by a
   quarter pixel or more between two frames (`redraw::agitation_moved`,
   bounded by `agitation::largest_move`), frames are drawn; the world
   attaches uniforms only to tiles with a displacing mesh, so a view where
   no band is displaced carries no pattern and rests.

A mesh whose top the pattern moves is drawn by pipelines of its own
(`vs_sheet_agitated`, `render::gpu`); every other sheet mesh is drawn by
`vs_sheet`, which holds none of the pattern, and a frame without such
meshes uploads no pattern uniforms, so a frame without agitation, or
without sheets, does the work it did before. `vs_sheet_agitated`
evaluates the morph target's moves only where the morph uses them (`k >
0`) and the own normal only where `k < 1`. `tests/agitation_cost.rs`
times a view full of agitated tiles against the same view calm and
without the sheet.

## The depth transition rule

No holes, ever. For every selected cell:

- if it can be drawn (its mesh is ready, or it is `Empty`), it is drawn;
- else, if its descendants down to two levels are loaded and cover it, they
  are drawn (the camera moved away and the coarse cell has not arrived);
- else its nearest drawable ancestor is drawn instead.

Then any drawn cell with a drawn ancestor is dropped. So while any child of
a cell is not ready, the parent keeps drawing and none of the children do;
the moment every child is ready, the children replace the parent. A `Gone`
cell never counts as ready, so its parent stays rather than leaving a hole.

## The extraction determinism contract

The same inputs always give bit-identical vertex and index buffers, whatever
thread extracts them and however many times:

- The inputs are held in ordered maps; the lattice is walked in index order
  and vertices are shared through an ordered table keyed by position.
- Every lattice point gets one value from one rule (`rendering.md` section
  2.3), so two cells that share a point compute the same bits.
- Every value is plain `f64` arithmetic with `sqrt`, both correctly rounded
  in IEEE 754; attributes are narrowed to `f32` last.
- A mesh depends only on its inputs, so the order the pool finishes jobs in
  changes only which frame a mesh first appears in.
