# 3gix-renderer

The renderer of the 3GIX space runtime. It applies the laws to compiled matter and draws whatever is near the camera. It runs natively on the desktop and in the browser from one Rust codebase through wgpu.

## The one rule

The renderer may know physics. It may never know objects.

Nothing in this repository knows what any piece of matter is. There is no code path, file, identifier, string, or comment named after any object in the universe. The vocabulary lint from the core library enforces the banned word list, and a failed lint fails the build.

## What it does

- Fetches the frame registry for a build and integrates every frame from the origin with first post-Newtonian gravity, oblateness, and rotation under torques, keeping checkpoints so any moment between the origin and now is one checkpoint interval away.
- Enters at the hub's now and can go back to the origin and replay forward at any rate, never past now.
- Draws every frame where it was when the light now reaching the camera left it, and lights every frame from where each emitter was one light-travel time earlier.
- Decides from the build, with no request to the hub, every layer of every cell near the camera, at a depth chosen by distance: `empty`, an unshared layer computed and kept, or an address (`client-compute.md` sections 1 and 2.4). A section is read from memory, the local cache, then storage through the CDN (`{storageUrl}sections/{address}`), validated against its key; when storage has none (`404`) it is computed here: the worker runs the layer's compiler module (WebAssembly, by hash, read from storage) on its source tiles and hands the section to the renderer at once, and caches it by address. A computed section of a shared layer is then offered to the hub once from a bounded upload lane (64 offers, oldest dropped when full, a failure counted and never retried). The client config, clock origin, build, and corrections are kept on disk, so a restarted client draws at once and with the hub down. The browser still asks the hub for directions. Nothing waits on an upload or on another client. The registry is just another key.
- Composites overlapping sections, relaxes fluid matter toward the local equipotential, derives emission from temperature.
- Extracts surfaces from solid and fluid matter, ray marches gas and plasma as volumes, and draws with camera-relative single precision over a floating origin.
- Draws the gas tiles of a frame's shown gas layers over its surface and sheets (`rendering.md` section 9): light along each line through the gas, scattered by it and sent by it; surfaces under gas lit through it and by it. Gas tiles are drawn at level 0 (`G`, `src/gas.rs`).
- Lets matter block light: a light's disc is hidden by each frame's coarse matter (the tops of its level-0 surface tiles, `L` in `src/reference.rs`, or its depth-0 cell), and frames that reflect light light the others.
- Draws frames too far away for cells as point sprites of the right brightness, so hot matter is visible from anywhere.
- Lets the camera go anywhere.

## What it depends on

- `gx-core`, the shared library: matter format decoder and validator, units, laws, chunk keys, section addresses, the module request and tile formats, source manifests, the frame registry.
- `gx-module-host` (native) to run modules; the browser uses its own `WebAssembly` in a Web Worker.
- `wgpu` and `winit` for graphics and windowing. Headless tests run on a software Vulkan driver with no window.

## Running

Configuration comes from the environment, or a `.env` file in the working
directory (see `.env.example`). The API key needs the `fetch:chunks`
capability and is never logged.

```sh
GX_HUB_URL=...      # hub base URL
GX_API_KEY=...      # API key with fetch:chunks
GX_SPACE_ID=...     # space id
GX_BUILD_ID=...     # optional, defaults to the active build
```

Desktop, with a window:

```sh
cargo run --release --bin gx-renderer
```

Headless screenshot, no window or display needed (a software Vulkan driver is
enough):

```sh
cargo run --release --bin gx-renderer -- --headless --screenshot out.png --width 1280 --height 720
```

Flags: `--start <now|origin>` (default now), `--start-offset-seconds <f64>`
(offset from that start, clamped between the origin and now),
`--time-scale <f64>` (playback rate of a start in the past), `--headless`,
`--screenshot <path.png>` (implies `--headless`), `--width`, `--height`, and
`--hub-url`, `--space-id`, `--build-id` to override the environment. See
`--help`.

The renderer asks for the high performance adapter, so a machine with an
integrated and a discrete GPU draws on the discrete one; `GX_ADAPTER` or
`--adapter <name>` picks an adapter by a part of its name instead (the log
names the one in use). The window draws a frame only when what it shows changes visibly
(`src/redraw.rs`, `rendering.md` section 4): at most 60 a second while you
fly or matter streams in, about one a second (the overlay clock) when
nothing moves; `--max-fps <u32>` sets another cap, and `--max-fps 0` draws
one per display refresh. The overlay's `fps` is
frames drawn in the last second. `matter step` beside it is the frame
thread's matter work per frame (CPU). The line under it splits the drawing
itself: `gpu` is how long the GPU takes per frame, from timestamps at the
start and end of the frame (`src/render/gpu_timer.rs`; `gpu not timed` on a
device without timestamp queries), and `draw cpu` is how long the CPU takes
to upload and record the frame. All three are the 95th percentile of the
latest frames. A low fps with a large `gpu` and small CPU times means the
GPU is the limit; the other way round, the CPU. The native window adds a
line: `tick cpu` is a whole tick of the frame thread (input, the
simulation, the matter step, building the scene) and `display wait` is how
long a frame waits for the display (taking the surface texture and
presenting it).

Native builds allocate with mimalloc (`src/lib.rs`, `ProgramAllocator`):
with the system's allocator on Windows the frame thread's small
allocations waited behind the background threads' large ones.

Background threads (module workers, extraction, decoding, tile builds) run
below the default priority (`crates/worker/src/background.rs`), so the
frame thread never waits behind them (`rendering.md` section 4). What the
tile store lets go of (a built tile going back to compact, a tile
evicted) is freed on such a thread too (`src/discard.rs`), and at most 64
built tiles go back to compact per frame.

### Settings file

`--settings <path.json>` reads a machine's tuning from a file, so it need
not be repeated on the command line. Every key is optional, and a key left
out keeps its default:

```json
{
  "preset": "high",
  "maxFps": 60,
  "width": 1280,
  "height": 720,
  "adapter": "part of the adapter's name",
  "workers": 6,
  "computeBudget": 4,
  "memoryBudget": 1073741824,
  "cacheDir": "path",
  "cacheMaxBytes": 20000000000,
  "detailScale": 1.0,
  "renderScale": 1.0,
  "maxStreams": 16,
  "compactPerPass": 64
}
```

| Key | Flag | What it sets |
|---|---|---|
| `preset` | `--preset` | `detailScale`, `renderScale`, and `maxFps` at once: `low` is 0.5, 0.5, 30; `medium` 0.75, 0.75, 60; `high` (the defaults) 1, 1, 60 |
| `maxFps` | `--max-fps` | most frames a second in the window; 0 is one per display refresh |
| `width`, `height` | `--width`, `--height` | the window's size at start, pixels |
| `adapter` | `--adapter` | the graphics adapter, by a part of its name |
| `workers` | `--workers` | threads that run modules |
| `computeBudget` | `--compute-budget` | how many of them may run at once; 0 computes and uploads nothing |
| `memoryBudget` | `--memory-budget` | bytes of matter held in memory |
| `cacheDir`, `cacheMaxBytes` | `--cache-dir`, `--cache-max-bytes` | where the local cache is and how large it may grow |
| `detailScale` | `--detail-scale` | factor on the distance at which surface tiles are split, 0.25 to 2: 0.5 draws about a quarter of the triangles, coarser; above 1 draws more, finer |
| `renderScale` | `--render-scale` | matter is drawn at this fraction of the picture's width and height and stretched over it, 0.25 to 1: 0.75 shades a little over half the pixels, softer; the crosshair and the overlay text stay sharp |
| `maxStreams` | `--max-streams` | most sections streamed at once, 1 to 64 |
| `compactPerPass` | `--compact-per-pass` | most built tiles returned to compact per frame, 1 to 4096 |

A flag on the command line wins over the file, and `GX_ADAPTER` wins over
the file's `adapter`. A setting given by itself, in either place, wins
over a preset from either. A key the renderer does not know, or a value out of
range, stops the launch with a message naming it. The file is read once,
at launch. A flight report's first line records `max_fps`, `detail_scale`,
`render_scale`, `max_streams`, and `compact_per_pass` as the flight ran
with them, and its graphics line the window's `size` and the `render_size`
matter was drawn at
(`src/settings.rs`).

### Flight report

`--flight-report <dir>` makes a windowed run write what it did, second by
second, to a new file `flight-YYYYMMDD-HHMMSS.jsonl` in that directory
(`src/flight_report.rs`). It is for finding where a flight's time went
without reading numbers off the overlay. Each line is a JSON object:

- `header`: the machine (system, cores, threads), the build known at
  launch, the version. The first `second` line names the build drawn, and
  so does the line where it changes.
- `note`: the graphics adapter, the present mode, the size.
- `second`, one a second: frames drawn; the spread (count, median, 95th
  percentile, longest) of the tick, the matter step, `draw cpu`, `gpu`,
  `display wait`, and the gap between frames; where the matter steps' time
  went by phase (taking arrivals, selecting cells and tiles, building the
  draw list, handing out requests); triangles and meshes; the surface
  tiles' triangles by how large they come out on the screen and by tile
  level (`src/triangle_sizes.rs`); cells and tiles; sheet tiles arrived,
  failed, and ended (layers of tiles never asked for because a coarser
  tile of the layer is flagged ENDS, `docs/architecture.md`);
  what was streamed, read from the cache, and computed; compute jobs
  waiting; the upload queue; the camera; the process's memory, CPU use,
  and page faults; and, on Windows, the system's memory and how much of
  it is available. When a layer's totals moved, also what each layer's computed
  sections cost so far: how many, how many empty, their bytes, and the
  seconds spent preparing, getting source tiles, and inside the module.
  Each line also carries `gpu_scopes`: the GPU time so far of the parts
  timed apart (`src/render/gpu_timer.rs`): `surface` (the surface pass),
  and what gas and light add, `gas` (the gas pass), `gas_lookups` (its
  rebuilds), and `volume_light` (the volumes' shares of the lights'
  discs), each with `runs`, the median, 95th percentile, and longest of
  the frames it ran in, and `per_frame_ms`, its time spread over every
  frame timed (for a rebuild, its cost over the frames it serves);
  `added_per_frame_ms` sums the last three.
- `summary`, when the window closes: the whole flight's spreads, the
  seconds flown under 30 frames a second, stalls, the most triangles and
  memory, the layers' totals, and `gpu_scopes`.

`--flight-script <steps>` flies the window by a list of steps instead of
the keys and closes it when the last one ends, so a flight can be repeated
exactly with nobody at the controls (`src/flight_script.rs`). Steps are
separated by commas, each
`<seconds>:<direction>[@<speed>][^<pitch>][~<yaw>]`:
the direction is `forward`, `back`, `left`, `right`, `up`, `down`, or
`hold`; the speed, meters per second, is set as the step starts; the pitch
turns the camera up that many degrees per second (negative: down), which a
flight ahead over a round surface needs to stay near it; the yaw turns it
left that many degrees per second (`10:hold~36` looks all the way around). For example
`5:hold,15:up@8000,60:forward@100000^-0.88`. `--memory-budget <bytes>`
replaces the window's memory budget for a run (a quarter of the memory
available at launch, between 512 MiB and 2 GiB, `docs/architecture.md`).

The report costs the frame thread one copy of numbers it already has, once
a second. Sorting, the system calls, and the file are a background
thread's, at lowered priority, and each line is flushed, so a run that is
killed leaves everything up to its last second.

Headless runs also take `--view <home|0-9>` (the `Home` view, the default,
or the view a number key jumps to), `--view-distance-scale <f64>` (a factor
on that view's distance from its frame origin), `--wait-ready-seconds <f64>`
(wait until every selected cell is ready and exit non-zero if that takes
longer), `--stats-json <path.json>` (the overlay statistics: cells selected
and fetched, bytes, the first and last round trip, and the check tasks:
`check_tasks_received`, `checks_reported`, `checks_matched`,
`checks_disputed`, `checks_failed`), `--stay-seconds <f64>` (after the
view is ready and the screenshot written, keep running uploads, check
tasks, and background requests this long before writing the statistics
and exiting; default 0), and `--no-overlay`
(matter only: no overlay text, frame markers, or lines).
Sections, modules, and frame records come from the space's `storageUrl`,
and source tiles, manifests, and epoch indexes from its `sourceStorageUrl`
(the hub's client config); `GX_EDGE_URL` or `--edge-url` overrides
`storageUrl` and `--source-storage-url` overrides `sourceStorageUrl`. The
`--stats-json` file also carries `sections_from_storage`,
`corrections_applied`, and `hub_requests` (by route), and `gpu`: after
its image the run draws the view 60 more times as it is (`with_gas`) and
60 times with its gas taken out (`without_gas`), each with the whole
frame's GPU time and the parts above (`gpu_scopes`), and `image`, the
same for the frames of the image itself, where the gas pass's lookups are
made whole (in a still view nothing is rebuilt after them, so their time
is there and not in `with_gas`);
`surface_added_ms` is the median surface pass with the gas less the one
without (what `T_l` and `E_g` cost; `V` is spent with or without gas and
cannot be told apart), and `added_per_frame_ms` the GPU time per frame of
everything gas and light add as far as it is timed: the gas pass, its
rebuilds, the volumes' shares, and `surface_added_ms`. Every time is
`null` on a device without timestamp queries. `scripts/perf-budget.sh`
prints it per view and judges it against `gpu_added_ms` of the view in
`perf/baseline.json` once the owner accepts one. The local cache is a directory under the platform
cache directory by default; `--cache-dir <path>` moves it,
`--cache-max-bytes <u64>` limits it (default 20 GB), and `--no-cache` turns
it off. `--workers <u32>` sets the threads that run modules (default: cores
minus two, at least one).
`--exposure-stops <f64>`, in the window too, fixes the exposure instead of
adapting it, in stops relative to the automatic exposure of a scene whose
log-average luminance is 1 W m^-2 sr^-1 (`docs/shading.md`):

```sh
cargo run --release --bin gx-renderer -- --screenshot frame-3.png --view 3 \
    --wait-ready-seconds 300 --stats-json frame-3.json --no-overlay
```

Without a hub, `gx-mock-hub` serves a whole space the way the hub does (a
layer declaring the frames of a registry file, and the core library's
example module on every frame up to `--depth`) and prints the variables to
use. The first client computes and uploads what it sees; the next streams
it:

```sh
cargo run --bin gx-mock-hub &          # prints GX_HUB_URL, GX_API_KEY, GX_SPACE_ID
export GX_HUB_URL=... GX_API_KEY=... GX_SPACE_ID=...
cargo run --bin gx-renderer -- --headless --screenshot out.png
```

A headless run streams the cells the `Home` view selects (for up to 60 s)
before it renders.

Browser, with WebGPU (see `docs/web.md`):

```sh
sh web/build.sh
cd web && python3 -m http.server 8000
```

The page asks for the hub URL, API key, space id, and build id
and keeps them in `localStorage`.

Controls are in `docs/controls.md`; the module map, the floating origin, the
depth strategy, and the matter pipeline are in `docs/architecture.md`; the
lighting model, volumes, the far field, exposure, and tone curve are in
`docs/shading.md`; the browser build is in `docs/web.md`.

## Checks

```sh
sh scripts/ci.sh
```

Runs format, clippy with `-D warnings`, the tests (including the headless
renders, the GPU volume against its CPU reference, the client against the
mock hub with the example module, and the worker against the example
module's conformance hashes), the vocabulary lint, the browser worker's
module runner under Node against the same hashes,
the wasm32 builds with the `web` feature off and on, and `web/build.sh`. The
matter render tests save their images as `target/tmp/matter-render.png` and
`target/tmp/full-scene.png` with pixel statistics beside them in `.txt`
files. The browser build is not run in CI; it is verified by hand
(`docs/web.md`). CI also runs the budget test in release
(`cargo test --release -p renderer --test budget`): frame-thread step at
4096 cells, refinement rounds, and no shape model, on synthetic worlds,
and the same limits with the two example gas modules as layers over a
frame with surface tiles, no gas tile finer than level 0 computed
(`3GIXHub/docs/architecture/rendering.md` section 5.3). The gas tests
over streamed tiles run in release too
(`cargo test --release -p renderer --test gas_tiles_drawn`): two of their
CPU references are too slow unoptimized and are ignored in debug builds.

### Performance budget on a real stack

```sh
GX_HUB_URL=... GX_API_KEY=... GX_SPACE_ID=... sh scripts/perf-budget.sh [--keep DIR]
```

Picks the benchmark start by rule from the hub's universe
(`gx-renderer --print-benchmark-start`, `rendering.md` section 5.1, printed
in the first line), then runs the benchmark views B1 to B4 headless, each
with a fresh cache, and checks them against section 5.2 and
`perf/baseline.json` (`tools/perf-budget`). Each view's line also gives
the GPU time per frame of gas and light and its parts (`gpu` of
`--stats-json`, above), judged against the view's `gpu_added_ms` in the
baseline once the owner accepts one and only reported until then. Exits
non-zero on any breach.
Every change that can affect what is drawn or how fast puts its overall line
in the commit message (`rendering.md` section 6).

### Push hook

`scripts/hooks/pre-push` runs format, clippy with `-D warnings`, the
vocabulary lint, and the library unit tests before every push and refuses
the push if any fails. Install it once per clone with
`sh scripts/install-hooks.sh` (sets `core.hooksPath` locally).

## End to end

```sh
sh scripts/e2e.sh
```

Starts the hub with its own container harness, clones and serves the system
compiler, takes four headless screenshots against them, and checks the
images with `tools/png-stats`. The recorded run, the screenshots, and their
statistics are in `docs/e2e/`.

## Specification

- Architecture: `3GIXHub/docs/architecture/space-model.md` (v2)
- Hub, client, and module contract: `3GIXHub/docs/architecture/client-compute.md`
- Matter format 3: `3GIXHub/docs/architecture/matter-format.md`
- Rendering contract and performance budget: `3GIXHub/docs/architecture/rendering.md`

## Contributing rules

- No word from the core library's `scripts/vocab-banned.txt`, and no proper noun for any body, anywhere in this repository.
- No infrastructure identifiers, secrets, hostnames, or LAN addresses in code, history, docs, or CI output. This repository is public.
- No em or en dashes in any text.
- `sh scripts/ci.sh` passes on every change, and the push hook is installed.
- The rendering contract (`rendering.md`) holds: no shape model, no rule fitted to one compiler, surfaces only at occupancy 0.5, one fix attempt per visual problem.
