//! The desktop window loop and the headless run.
//!
//! Each rendered frame follows the same order in both modes:
//!
//! 1. advance the [`SimClock`] by the wall-clock delta, clamped to the
//!    hub's now, and integrate every frame to the simulation time
//!    ([`crate::sim`], `space-model.md` sections 6 and 7),
//! 2. keep the free camera at its place in space through that step, fly
//!    it, and re-parent it to its nearest frame ([`crate::camera::advance`],
//!    `space-model.md` section 5),
//! 3. solve the light time of every frame for the camera's position
//!    ([`Seen`], `space-model.md` section 6.4); everything after this
//!    reads the retarded states,
//! 4. one step of matter ([`matter_step`], `rendering.md` section 4):
//!    apply what the fetcher brought in (streamed from the edge or the
//!    local cache, or computed here by the worker, decoded off the frame
//!    thread), select cells when something changed, start requests, gather
//!    extraction inputs within the step's time slice, evict, and build the
//!    draw list ([`crate::world`], [`crate::stream`], [`crate::directions`]);
//!    the step's duration is recorded for the statistics and the overlay,
//! 5. build the camera-relative scene with the drawn cells and their lights
//!    and draw it with the overlay ([`crate::render`]).
//!
//! The window, the headless run, and the budget test run the same
//! [`matter_step`].
//!
//! The desktop window is a consumer of the renderer API ([`crate::api`],
//! `docs/api.md`): each tick runs its [`Consumer`], applies the queued
//! commands, flies the camera with [`Api::flight`] (the keys while the
//! controls are [`api::Controls::Builtin`], plus any held flight input), and
//! ends with [`Api::end_tick`], which queues the API events.
//!
//! Key and mouse bindings are listed in `docs/controls.md`.

use crate::api::{self, Api, Consumer};
use crate::camera::Camera;
use crate::clock::now_seconds;
use crate::config::{Config, View};
use crate::controls::Controls;
pub use crate::controls::{EXPOSURE_BIAS_LIMITS, PIXELS_PER_NOTCH};
use crate::extract::default_threads;
use crate::farfield::focal_px;
use crate::render::gpu::{
    describe_adapter, pick_adapter, present_mode, wanted_features, Exposure, Renderer,
};
use crate::render::headless::{Headless, Image};
use crate::render::overlay::{MatterStats, OverlayInfo};
pub use crate::render::scene::matter_scene;
use crate::render::scene::scene_with;
use crate::render::scene::Scene;
use crate::seen::Seen;
use crate::sim::Simulation;
use crate::stream::{FetchEvent, Fetcher};
use crate::world::{DrawList, World};
use anyhow::{anyhow, Context, Result};
use gx_core::frames::FrameSystem;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// Longest wall-clock delta one frame applies, seconds, so a stalled window
/// does not turn into one giant step of flight or time.
pub const MAX_FRAME_SECONDS: f64 = 0.25;

/// Longest a headless run waits for the selected cells, seconds, before it
/// renders whatever has arrived.
pub const HEADLESS_STREAM_SECONDS: f64 = 60.0;

/// Longest a headless run waits for the fetcher between two steps.
pub const HEADLESS_STEP_WAIT: Duration = Duration::from_millis(4);

/// One step of the frame thread's matter work (`rendering.md` section 4):
/// takes what the fetcher has brought in, runs [`World::step`] for the view
/// `seen` of `view_px` pixels at session time `now` (seconds), hands the
/// requests to the fetcher, and records how long all of it took on this
/// thread ([`World::record_step`]). Returns the draw list.
pub fn matter_step(
    world: &mut World,
    fetcher: &mut Fetcher,
    seen: &Seen,
    view_px: (u32, u32),
    now: f64,
) -> DrawList {
    let started = now_seconds();
    let mut cells = Vec::new();
    for e in fetcher.drain() {
        match e {
            FetchEvent::Completed { key, outcome, .. } => cells.push((key, outcome)),
            FetchEvent::Surface {
                key,
                outcome,
                partial,
                ..
            } => world.complete_surface(key, outcome, partial),
            FetchEvent::SurfaceBuilt { key, outcome } => world.complete_surface_build(key, outcome),
            FetchEvent::GasPacked(packed) => world.complete_gas_pack(packed),
            // Loaded once at startup, before the integrator.
            FetchEvent::Registry(_) => {}
            FetchEvent::Layers { build, map } => {
                // Cells that arrived before the switch take its indices
                // first, then the world takes the new layer list.
                for (key, outcome) in cells.drain(..) {
                    world.complete(key, outcome, now);
                }
                world.switch_layers(&build, &map);
                fetcher.set_hidden_layers(world.hidden_layers().clone());
            }
        }
    }
    world.phases_mut().add(
        crate::clock::Phase::Arrivals,
        (now_seconds() - started) * 1e3,
    );
    let (requests, draw) = world.step(seen, view_px, now, cells, started);
    let mut laps = crate::clock::Laps::start();
    if let Some(cells) = requests {
        let tree = seen.system().tree();
        fetcher.set_wanted_cells(
            cells
                .into_iter()
                .filter_map(|(key, px)| tree.get(key.frame_id).map(|f| (key, f.root_extent, px)))
                .collect(),
        );
    }
    if let Some(tiles) = world.take_wanted_surfaces() {
        fetcher.set_wanted_surfaces(tiles);
    }
    fetcher.build_surfaces(world.take_surface_builds());
    fetcher.pack_gas(world.take_gas_packs());
    fetcher.flush();
    laps.lap(world.phases_mut(), crate::clock::Phase::Requests);
    world.record_step((now_seconds() - started) * 1e3);
    draw
}

/// Whether everything the current view asked for has arrived and is
/// drawn: no spawn is waiting and the world is ready
/// ([`World::ready`]). The condition the headless run (and so the budget
/// harness) times its settle by, and the API's `settled` event
/// (`docs/api.md` section 8).
pub fn view_settled(world: &World, spawner: &crate::spawn::Spawner) -> bool {
    spawner.pending.is_none() && world.ready()
}

/// The API's `stats` event values (`docs/api.md` section 8) of a drawn
/// scene.
pub fn api_stats(world: &World, fetcher: &Fetcher, scene: &Scene, fps: f64) -> api::Stats {
    let m = matter_stats(world, Some(fetcher), scene);
    api::Stats {
        fps,
        tiles_drawn: scene.tiles.len(),
        triangles: m.triangles_drawn,
        cells_drawn: scene.surfaces.len(),
        streaming: m.cells_pending,
        computing: m.module_runs,
        uploading: m.uploads_queued,
        from_storage: fetcher.stats().directions.sections_from_storage,
        corrections_applied: fetcher.stats().directions.corrections_applied,
        reads_failed: fetcher.stats().directions.reads_failed,
        check_tasks_received: m.check_tasks_received,
        checks_reported: m.checks_reported,
        checks_matched: m.checks_matched,
        checks_disputed: m.checks_disputed,
        checks_failed: m.checks_failed,
    }
}

/// The picture the API's queries run against (`docs/api.md` section 6):
/// the tiles and meshes of `draw` as `seen` saw them, with the drawn tiles
/// a finer tile is still on its way for and the build's layer ids.
pub fn api_picture(world: &World, draw: &DrawList, seen: &Seen, size: (u32, u32)) -> api::Picture {
    api::Picture::new(seen.system(), seen.camera(), draw, size)
        .with_coarse(world.surfaces().coarse_drawn())
        .with_layers(world.layer_view().ids.clone())
}

/// The matter values for the overlay.
pub fn matter_stats(world: &World, fetcher: Option<&Fetcher>, scene: &Scene) -> MatterStats {
    let counts = world.counts();
    MatterStats {
        cells_selected: counts.cache.selected,
        cells_ready: counts.cache.ready,
        cells_pending: counts.cache.pending,
        meshes_drawn: scene.surfaces.len() + scene.tiles.len(),
        triangles_drawn: scene
            .surfaces
            .iter()
            .map(|d| d.mesh.triangle_count())
            .sum::<usize>()
            + scene
                .tiles
                .iter()
                .map(|d| d.tile.triangles())
                .sum::<usize>(),
        volumes_drawn: scene.volumes.len(),
        sprites_drawn: scene.sprites.len(),
        lights_active: scene.lights.len(),
        sheets: world.surfaces().sheet_counts(),
        gas: world.surfaces().gas_counts(),
        frame_step_p95_ms: world
            .step_times()
            .recent_percentile(crate::clock::OVERLAY_STEPS, 95.0),
        #[cfg(feature = "memory-report")]
        memory_bytes: Some((
            crate::memory::AllocatorBytes::now().live,
            world.surfaces().geometry_bytes(),
        )),
        ..MatterStats::from_stats(fetcher.map(Fetcher::stats).unwrap_or_default())
    }
}

/// Tells the fetcher which moment is drawn, so directions are asked for it
/// (`client-compute.md` section 2.4): the simulation time as a wall-clock
/// instant in milliseconds ([`SimClock::wall_ms`]).
pub fn set_fetch_time(fetcher: &mut Fetcher, sim: &Simulation) {
    fetcher.set_time_utc_ms(sim.clock().wall_ms(sim.time()));
}

pub use crate::options::origin_ms_or_now;

/// The configured start (`--start`, `--start-offset-seconds`,
/// `--time-scale`) of a simulation of `system` (at its epoch, the origin)
/// with the hub's origin and now at the wall-clock instants `origin_ms`
/// and `now_ms`: at now by default ([`crate::options::launch_clock`]).
pub fn launch_simulation(
    system: FrameSystem,
    config: &Config,
    origin_ms: i64,
    now_ms: i64,
) -> Simulation {
    let clock = crate::options::launch_clock(&system, &config.options, origin_ms, now_ms);
    Simulation::new(system, clock)
}

/// The overlay values for the current state, with the fixed exposure in
/// stops or `None` for the automatic exposure.
pub fn overlay_info(
    sim: &Simulation,
    seen: &Seen,
    camera: &Camera,
    fps: Option<f64>,
    exposure_fixed: Option<f64>,
    matter: MatterStats,
) -> OverlayInfo {
    let clock = sim.clock();
    OverlayInfo {
        sim_time: sim.time(),
        origin_ms: clock.origin_ms(),
        offset_from_now: clock.offset_from_now(),
        at_now: clock.is_at_now(),
        rate: clock.rate(),
        rewinding: clock.rewinding(),
        paused: clock.paused(),
        crosshair: seen.nearest_to_crosshair().map(|(f, t)| (f, t.value())),
        camera_frame: camera.frame_id,
        camera_distance: camera.position.length(),
        camera_speed: camera.cruise,
        frame_count: sim.system().tree().frames().len(),
        fps,
        exposure_fixed,
        matter,
        frame_times: Default::default(),
    }
}

/// What a headless run renders and how long it waits for matter.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadlessRun {
    /// Image width, pixels.
    pub width: u32,
    /// Image height, pixels.
    pub height: u32,
    /// The camera view.
    pub view: View,
    /// Factor on the view's distance from its frame origin.
    pub view_distance_scale: f64,
    /// Wait at most this long, seconds, for every selected and pinned cell
    /// to be ready ([`World::ready`]). `None` waits at most
    /// [`HEADLESS_STREAM_SECONDS`] for them to settle ([`World::settled`]).
    pub wait_ready_seconds: Option<f64>,
    /// Draw the overlay text, the frame markers, and the lines between
    /// them into the image. Without them only matter is drawn.
    pub overlay: bool,
    /// A fixed exposure, stops ([`crate::render::gpu::fixed_exposure`]);
    /// `None` exposes for the frame's own log-average luminance.
    pub exposure_stops: Option<f64>,
    /// How surface meshes are drawn.
    pub mesh_mode: crate::render::scene::MeshMode,
    /// A part of the graphics adapter's name ([`crate::render::gpu::pick_adapter`]).
    pub adapter: Option<String>,
    /// Layer ids to hide (`--hide-layers`), overriding the build's `shown`
    /// defaults; `None` keeps them.
    pub hide_layers: Option<Vec<String>>,
    /// Where to write the image as PNG once it is rendered (`--screenshot`),
    /// before staying.
    pub screenshot: Option<std::path::PathBuf>,
    /// After the image (and the screenshot), keep the matter loop running
    /// this long, seconds, with a fetcher (`--stay-seconds`): uploads,
    /// check tasks, and background requests go on, and the statistics
    /// are taken at its end.
    pub stay_seconds: f64,
    /// The loop's tuning (`crate::settings`).
    pub tuning: crate::settings::Tuning,
    /// After the image, draw the scene this many more times to time the
    /// GPU, then as many again with no gas, for [`HeadlessGpu`]: 0 times
    /// nothing. `--stats-json` asks for [`GPU_TIMED_FRAMES`].
    pub gpu_frames: u32,
}

/// Frames a headless run with `--stats-json` draws after its image to time
/// the GPU, with the gas and without ([`HeadlessGpu`]).
pub const GPU_TIMED_FRAMES: u32 = 60;

/// The GPU time of a headless view, for `--stats-json`
/// (`rendering.md` section 5.2: the GPU time of everything section 9
/// adds): the scene drawn [`HeadlessRun::gpu_frames`] times as it is,
/// then as many times with its gas taken out.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct HeadlessGpu {
    /// The frames of the image itself: the first frames with the scene's
    /// gas, where the gas pass's lookups are made whole, so their
    /// rebuild's time is here.
    pub image: crate::render::gpu_timer::GpuReport,
    /// The frames as drawn after the image, with nothing to rebuild in a
    /// still view.
    pub with_gas: crate::render::gpu_timer::GpuReport,
    /// The same frames with no gas: no gas pass, no gas lookups, and the
    /// surfaces lit as under no gas.
    pub without_gas: crate::render::gpu_timer::GpuReport,
}

impl HeadlessGpu {
    /// What the gas adds to the surface pass, milliseconds: the median
    /// surface pass with the gas less the median without it. This is
    /// where `T_l` and `E_g` (`rendering.md` section 9 item 4) are spent;
    /// `V` (item 3) is spent with or without gas and is not in it.
    pub fn surface_added_ms(&self) -> Option<f64> {
        use crate::render::gpu_timer::Scope;
        Some(
            self.with_gas.scope(Scope::Surface).p50_ms?
                - self.without_gas.scope(Scope::Surface).p50_ms?,
        )
    }

    /// As a JSON object, for `--stats-json`.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "image": self.image.to_json(),
            "with_gas": self.with_gas.to_json(),
            "without_gas": self.without_gas.to_json(),
            "surface_added_ms": self.surface_added_ms(),
            "added_per_frame_ms": self.added_per_frame_ms(),
        })
    }

    /// The GPU time per frame of everything `rendering.md` section 9 adds,
    /// as far as it can be timed: the gas pass, its rebuilds spread over
    /// the frames they serve, the volumes' shares, and what the gas adds
    /// to the surface pass ([`HeadlessGpu::surface_added_ms`], taken as 0
    /// when below 0 from noise). The number `scripts/perf-budget.sh`
    /// compares with its limit.
    pub fn added_per_frame_ms(&self) -> Option<f64> {
        Some(self.with_gas.added_per_frame_ms()? + self.surface_added_ms().unwrap_or(0.0).max(0.0))
    }
}

impl HeadlessRun {
    /// The `Home` view with the overlay, waiting as long as
    /// [`HEADLESS_STREAM_SECONDS`].
    pub fn home(width: u32, height: u32) -> HeadlessRun {
        HeadlessRun {
            width,
            height,
            view: View::Home,
            view_distance_scale: 1.0,
            wait_ready_seconds: None,
            overlay: true,
            exposure_stops: None,
            mesh_mode: crate::render::scene::MeshMode::Surfaces,
            adapter: None,
            hide_layers: None,
            screenshot: None,
            stay_seconds: 0.0,
            tuning: crate::settings::Tuning::default(),
            gpu_frames: 0,
        }
    }

    /// The run a configuration asks for.
    pub fn from_config(config: &Config) -> HeadlessRun {
        HeadlessRun {
            width: config.width,
            height: config.height,
            view: config.options.effective_view(),
            view_distance_scale: config.options.view_distance_scale,
            wait_ready_seconds: config.wait_ready_seconds,
            overlay: config.overlay,
            exposure_stops: config.options.exposure_stops,
            mesh_mode: config.options.mesh_mode,
            adapter: config.adapter.clone(),
            hide_layers: config.options.hide_layers.clone(),
            screenshot: config.screenshot.clone(),
            stay_seconds: config.stay_seconds,
            tuning: config.tuning,
            gpu_frames: if config.stats_json.is_some() {
                GPU_TIMED_FRAMES
            } else {
                0
            },
        }
    }
}

/// What a headless run saw: the overlay values and how the wait for
/// matter ended. Written by `--stats-json`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadlessStats {
    /// The view rendered.
    pub view: View,
    /// The overlay values at the rendered frame.
    pub overlay: OverlayInfo,
    /// Pinned far field cells, besides the selection.
    pub cells_pinned: usize,
    /// Every selected and pinned cell was ready when the frame was drawn.
    pub ready: bool,
    /// Wall-clock seconds spent streaming before drawing.
    pub stream_seconds: f64,
    /// Wall-clock seconds until every selected cell was drawn at its
    /// selected depth ([`World::ready`]), or `None` if that never happened
    /// within the wait.
    pub settle_seconds: Option<f64>,
    /// Open edges of the drawn meshes of the camera's frame
    /// ([`World::open_edges`]): 0 when what is drawn is watertight
    /// (`rendering.md` 2.5).
    pub open_edges: usize,
    /// Frame-thread matter work per step over the run, milliseconds: the
    /// 50th and 95th percentiles and the maximum ([`matter_step`]).
    pub frame_step_ms: (Option<f64>, Option<f64>, Option<f64>),
    /// Steps measured.
    pub frame_steps: u64,
    /// Extraction time per cell over the run, milliseconds: the 50th and
    /// 95th percentiles ([`World::extraction_times`]).
    pub extraction_ms: (Option<f64>, Option<f64>),
    /// Extractions measured.
    pub extractions: u64,
    /// Selections made during the run ([`World::selection_rounds`]).
    pub selection_rounds: u64,
    /// Every request sent to the hub, by route
    /// ([`crate::hub::HubClient::hub_requests`]).
    pub hub_requests: std::collections::BTreeMap<String, u64>,
    /// Cells requested before their parent had arrived
    /// ([`crate::stream::CellCache::requested_ahead`]).
    pub cells_requested_ahead: u64,
    /// The far field sprites drawn, in ascending frame id order.
    pub sprites: Vec<SpriteStats>,
    /// The GPU time of the view, or `None` when not asked for
    /// ([`HeadlessRun::gpu_frames`]).
    pub gpu: Option<HeadlessGpu>,
    /// What the renderer held when the frame was drawn
    /// ([`World::memory_report`]).
    #[cfg(feature = "memory-report")]
    pub memory: crate::memory::MemoryReport,
}

/// What one far field sprite delivered, for `--stats-json`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpriteStats {
    /// The frame it stands for.
    pub frame_id: u64,
    /// Where its center projects, pixels from the top left corner, or
    /// `None` behind the camera.
    pub position_px: Option<(f32, f32)>,
    /// Diameter, pixels.
    pub size_px: f32,
    /// Luminance-weighted irradiance at the camera, W m^-2: the Rec. 709
    /// luma of the band irradiances, recovered from the sprite's radiance
    /// as `L pi (s / 2)^2 / f^2` (`docs/shading.md`, far field).
    pub irradiance: f64,
}

/// The [`SpriteStats`] of every sprite of `scene` in a view of
/// `width` x `height` pixels.
pub fn sprite_stats(scene: &Scene, width: u32, height: u32) -> Vec<SpriteStats> {
    let f = focal_px(f64::from(height.max(1)), f64::from(scene.fov_y));
    scene
        .sprites
        .iter()
        .map(|sp| {
            let luma = 0.2126 * f64::from(sp.radiance[0])
                + 0.7152 * f64::from(sp.radiance[1])
                + 0.0722 * f64::from(sp.radiance[2]);
            let r = 0.5 * f64::from(sp.size_px);
            SpriteStats {
                frame_id: sp.frame_id,
                position_px: scene.project(sp.position, width, height),
                size_px: sp.size_px,
                irradiance: luma * std::f64::consts::PI * r * r / (f * f),
            }
        })
        .collect()
}

impl HeadlessStats {
    /// The statistics as a JSON object, keys in a fixed order.
    pub fn to_json(&self) -> serde_json::Value {
        let o = &self.overlay;
        let m = &o.matter;
        let mut out = serde_json::json!({
            "view": self.view.to_string(),
            "sim_time_seconds": o.sim_time.value(),
            "camera_frame": o.camera_frame,
            "camera_distance_m": o.camera_distance,
            "frames": o.frame_count,
            "cells_selected": m.cells_selected,
            "cells_pinned": self.cells_pinned,
            "cells_ready": m.cells_ready,
            "cells_pending": m.cells_pending,
            "requests": m.requests,
            "cells_fetched": m.cells_fetched,
            "bytes_fetched": m.bytes_fetched,
            "sections_streamed": m.sections_streamed,
            "sections_cached": m.sections_cached,
            "sections_computed": m.sections_computed,
            "module_runs": m.module_runs,
            "modules_loaded": m.modules_loaded,
            "uploads_queued": m.uploads_queued,
            "uploads_queued_bytes": m.uploads_queued_bytes,
            "sheet_tiles_arrived": m.sheets.arrived,
            "sheet_tiles_failed": m.sheets.failed,
            "sheet_bytes": m.sheets.bytes,
            "gas_tiles_arrived": m.gas.arrived,
            "gas_tiles_failed": m.gas.failed,
            "gas_bytes": m.gas.bytes,
            "uploads_offered": m.uploads_offered,
            "uploads_sent": m.uploads_sent,
            "uploads_already_stored": m.uploads_already_stored,
            "uploads_refused": m.uploads_refused,
            "uploads_dropped_full": m.uploads_dropped_full,
            "uploads_dropped_build": m.uploads_dropped_build,
            "uploads_retried": m.uploads_retried,
            "link_requests": m.link_requests,
            "upload_link_holds": m.upload_link_holds,
            "directions_requests": m.directions_requests,
            "first_round_trip_seconds": m.first_round_trip,
            "last_round_trip_seconds": m.last_round_trip,
            "meshes_drawn": m.meshes_drawn,
            "triangles_drawn": m.triangles_drawn,
            "volumes_drawn": m.volumes_drawn,
            "sprites_drawn": m.sprites_drawn,
            "lights_active": m.lights_active,
            "exposure_fixed_stops": o.exposure_fixed,
            "ready": self.ready,
            "stream_seconds": self.stream_seconds,
            "sprites": self.sprites.iter().map(|s| serde_json::json!({
                "frame_id": s.frame_id,
                "position_px": s.position_px.map(|(x, y)| [x, y]),
                "size_px": s.size_px,
                "irradiance_w_m2": s.irradiance,
            })).collect::<Vec<_>>(),
        });
        let time = serde_json::json!({
            "sim_time_utc_ms": gx_core::clock::wall_ms(o.sim_time, o.origin_ms),
            "offset_from_now_seconds": o.offset_from_now.value(),
            "at_now": o.at_now,
            "crosshair_frame": o.crosshair.map(|(f, _)| f),
            "crosshair_light_time_seconds": o.crosshair.map(|(_, t)| t),
        });
        let budget = serde_json::json!({
            "settle_seconds": self.settle_seconds,
            "open_edges": self.open_edges,
            "frame_step_ms_p50": self.frame_step_ms.0,
            "frame_step_ms_p95": self.frame_step_ms.1,
            "frame_step_ms_max": self.frame_step_ms.2,
            "frame_steps": self.frame_steps,
            "extraction_ms_p50": self.extraction_ms.0,
            "extraction_ms_p95": self.extraction_ms.1,
            "extractions": self.extractions,
            "selection_rounds": self.selection_rounds,
            "cells_requested_ahead": self.cells_requested_ahead,
        });
        let checks = serde_json::json!({
            "check_tasks_received": m.check_tasks_received,
            "checks_queued": m.checks_queued,
            "checks_reported": m.checks_reported,
            "checks_run": m.checks_run,
            "checks_skipped": m.checks_skipped,
            "checks_matched": m.checks_matched,
            "checks_disputed": m.checks_disputed,
            "checks_failed": m.checks_failed,
        });
        let storage = serde_json::json!({
            "sections_from_storage": m.sections_from_storage,
            "corrections_applied": m.corrections_applied,
            "hub_requests": self.hub_requests,
        });
        let gpu = serde_json::json!({
            "gpu": self.gpu.map(|g| g.to_json()),
        });
        for more in [time, budget, checks, storage, gpu] {
            if let (Some(all), serde_json::Value::Object(more)) = (out.as_object_mut(), more) {
                all.extend(more);
            }
        }
        #[cfg(feature = "memory-report")]
        if let (Some(all), Ok(memory)) = (out.as_object_mut(), serde_json::to_value(self.memory)) {
            all.insert("memory".to_string(), memory);
        }
        out
    }
}

/// One headless frame and its statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadlessFrame {
    /// The image read back.
    pub image: Image,
    /// What the run saw.
    pub stats: HeadlessStats,
}

/// The camera of a view, at the view's distance scale. Fails when no frame
/// has the number key the view names.
pub fn view_camera(system: &FrameSystem, view: View, distance_scale: f64) -> Result<Camera> {
    let camera = match view {
        View::Home => Camera::home(system),
        View::Over(s) => {
            // A spawn (no distance) looks at the frame until it lands; its
            // pitch applies once it has spawned.
            Camera::over_pitched(
                system,
                s.frame_id,
                s.direction,
                s.distance,
                s.distance.and(s.pitch_deg),
            )
            .ok_or_else(|| anyhow!("frame {} is not in the registry", s.frame_id))?
        }
        View::Key(index) => Camera::view_of_index(system, index)
            .ok_or_else(|| anyhow!("no frame is bound to the number key of view {view}"))?,
    };
    Ok(camera.with_distance_scale(distance_scale))
}

/// Renders one headless frame of `sim` from the `Home` view (see
/// [`render_headless_view`] and [`HeadlessRun::home`]).
pub fn render_headless_frame(
    sim: &mut Simulation,
    fetcher: Option<&mut Fetcher>,
    width: u32,
    height: u32,
) -> Result<Image> {
    Ok(render_headless_view(sim, fetcher, &HeadlessRun::home(width, height))?.image)
}

/// Renders one headless frame of `sim` at its simulation time: places the
/// camera for the run's view, solves the light time of every frame for it
/// ([`Seen`]), streams the selected cells through `fetcher` until they are
/// ready (or the wait ends), and reads the image back.
pub fn render_headless_view(
    sim: &mut Simulation,
    mut fetcher: Option<&mut Fetcher>,
    run: &HeadlessRun,
) -> Result<HeadlessFrame> {
    let (width, height) = (run.width, run.height);
    let mut camera = view_camera(sim.system(), run.view, run.view_distance_scale)?;
    camera.update_parent(sim.system());
    sim.prepare_light(&camera);
    // A `--start-on` without a distance spawns the camera onto the frame's
    // matter, as in the window ([`crate::spawn`]).
    let mut spawner = crate::spawn::Spawner {
        active: None,
        pending: match run.view {
            View::Over(s) if s.distance.is_none() => Some(s),
            _ => None,
        },
    };
    let mut controls = Controls::new(None);
    let mut world = World::new(default_threads());
    world.set_tuning(&run.tuning);
    if let Some(f) = &fetcher {
        world.start_layers(f.client().build(), run.hide_layers.as_deref());
    }
    if let Some(f) = fetcher.as_mut() {
        f.set_hidden_layers(world.hidden_layers().clone());
    }
    let start = Instant::now();
    let limit = run.wait_ready_seconds.unwrap_or(HEADLESS_STREAM_SECONDS);
    let done = |world: &World| match run.wait_ready_seconds {
        Some(_) => world.ready(),
        None => world.settled(),
    };
    let mut settle_seconds = None;
    match fetcher.as_deref_mut() {
        Some(f) => {
            set_fetch_time(f, sim);
            // The same step as the window's, as fast as results come in:
            // waiting for the fetcher between steps, never longer than
            // `HEADLESS_STEP_WAIT`, so extraction is picked up as it ends.
            loop {
                let now = start.elapsed().as_secs_f64();
                {
                    let near = world.matter_distances(sim.system(), &camera);
                    let seen = sim.seen_near(&camera, &near);
                    matter_step(&mut world, f, &seen, (width, height), now);
                }
                let placed = (camera.frame_id, camera.position);
                spawner.frame(
                    sim.system(),
                    &world,
                    &mut camera,
                    &mut controls,
                    &crate::camera::FlightInput::default(),
                    now,
                );
                let moved = placed != (camera.frame_id, camera.position);
                if moved {
                    sim.prepare_light(&camera);
                }
                if !moved && spawner.pending.is_none() && done(&world) {
                    if view_settled(&world, &spawner) {
                        settle_seconds = Some(start.elapsed().as_secs_f64());
                    }
                    break;
                }
                if now > limit {
                    tracing::warn!(seconds = limit, "not every cell arrived in time");
                    break;
                }
                f.wait_for_events(HEADLESS_STEP_WAIT);
            }
        }
        None => {
            let seen = sim.seen(&camera);
            world.select(seen.system(), seen.camera(), (width, height), 0.0, true);
        }
    }
    let near = world.matter_distances(sim.system(), &camera);
    let sim = &*sim;
    let seen = sim.seen_near(&camera, &near);
    world.finish_extraction();
    let stream_seconds = start.elapsed().as_secs_f64();
    let mut scene = matter_scene(&mut world, &seen, (width, height), stream_seconds);
    scene.mesh_mode = run.mesh_mode;
    if !run.overlay {
        // The markers and lines are visual aids like the text: only matter
        // remains.
        scene.markers.clear();
        scene.lines.clear();
    }
    let mut headless = Headless::new(width, height, run.adapter.as_deref())?;
    headless.set_render_scale(run.tuning.render_scale);
    tracing::info!(adapter = headless.adapter_name(), "headless rendering");
    let mut info = overlay_info(
        sim,
        &seen,
        &camera,
        None,
        run.exposure_stops,
        matter_stats(&world, fetcher.as_deref(), &scene),
    );
    let text = info.text();
    let exposure = Exposure {
        fixed_stops: run.exposure_stops,
        ..Exposure::default()
    };
    let image = headless.render_with(&scene, run.overlay.then_some(text.as_str()), exposure)?;
    if let Some(path) = &run.screenshot {
        image.write_png(path)?;
        tracing::info!(path = %path.display(), "screenshot written");
    }
    let gpu = (run.gpu_frames > 0).then(|| {
        let image = headless.gpu_report();
        let with_gas = headless.time_frames(&scene, exposure, run.gpu_frames);
        let mut bare = scene.clone();
        bare.gas.clear();
        let without_gas = headless.time_frames(&bare, exposure, run.gpu_frames);
        HeadlessGpu {
            image,
            with_gas,
            without_gas,
        }
    });
    // Whether the view was ready is decided at the image, not after a stay.
    let ready = world.ready();
    if let (Some(f), true) = (fetcher.as_deref_mut(), run.stay_seconds > 0.0) {
        stay(
            &mut world,
            f,
            &seen,
            (width, height),
            run.stay_seconds,
            start,
        );
        info.matter = matter_stats(&world, Some(f), &scene);
    }
    Ok(HeadlessFrame {
        image,
        stats: HeadlessStats {
            view: run.view,
            overlay: info,
            cells_pinned: world.counts().cache.pinned,
            ready,
            stream_seconds,
            settle_seconds,
            open_edges: sim.system().tree().get(camera.frame_id).map_or(0, |f| {
                let extent = f.root_extent.value();
                world.open_edges(f.frame_id, extent, extent * 1e-12)
            }),
            frame_step_ms: (
                world.step_times().percentile(50.0),
                world.step_times().percentile(95.0),
                world.step_times().max(),
            ),
            frame_steps: world.step_times().count(),
            extraction_ms: (
                world.extraction_times().percentile(50.0),
                world.extraction_times().percentile(95.0),
            ),
            extractions: world.extraction_times().count(),
            selection_rounds: world.selection_rounds(),
            hub_requests: fetcher
                .as_deref()
                .map(|f| f.client().hub_requests())
                .unwrap_or_default(),
            cells_requested_ahead: world.cache().requested_ahead(),
            sprites: sprite_stats(&scene, width, height),
            gpu,
            #[cfg(feature = "memory-report")]
            memory: world.memory_report(),
        },
    })
}

/// Keeps the matter loop of a finished headless view running for
/// `seconds` (`--stay-seconds`): the same step as before the image, with
/// the view held, so uploads, check tasks, and background requests go on.
fn stay(
    world: &mut World,
    fetcher: &mut Fetcher,
    seen: &Seen,
    view_px: (u32, u32),
    seconds: f64,
    start: Instant,
) {
    tracing::info!(seconds, "staying");
    let until = Instant::now() + Duration::from_secs_f64(seconds);
    while Instant::now() < until {
        matter_step(world, fetcher, seen, view_px, start.elapsed().as_secs_f64());
        let left = until.saturating_duration_since(Instant::now());
        fetcher.wait_for_events(HEADLESS_STEP_WAIT.min(left));
    }
}

/// The `--headless` run: one frame offscreen, written to the screenshot path
/// if one was given, with its statistics written to the `--stats-json`
/// path. Cells come through `fetcher`. With `--wait-ready-seconds`, fails
/// after writing both when the selection was not ready in time.
pub fn run_headless(config: &Config, system: FrameSystem, mut fetcher: Fetcher) -> Result<()> {
    let now_ms = fetcher.now_utc_ms();
    let origin_ms = origin_ms_or_now(fetcher.origin_utc_ms(), now_ms);
    let mut sim = launch_simulation(system, config, origin_ms, now_ms);
    let run = HeadlessRun::from_config(config);
    let frame = render_headless_view(&mut sim, Some(&mut fetcher), &run)?;
    if config.screenshot.is_none() {
        tracing::info!("headless frame rendered");
    }
    if let Some(path) = &config.stats_json {
        let json = serde_json::to_string_pretty(&frame.stats.to_json())?;
        std::fs::write(path, json + "\n").with_context(|| format!("writing {}", path.display()))?;
        tracing::info!(path = %path.display(), "statistics written");
    }
    if let Some(limit) = config.wait_ready_seconds {
        if !frame.stats.ready {
            let m = &frame.stats.overlay.matter;
            return Err(anyhow!(
                "the selection was not ready after {limit} s: {} of {} selected cells ready, {} pending",
                m.cells_ready,
                m.cells_selected,
                m.cells_pending
            ));
        }
    }
    Ok(())
}

/// Starts the flight report of a windowed run in `dir`
/// (`crate::flight_report`), with what is known before the window opens as
/// its header. A report that cannot be started is logged and left out: the
/// flight goes on without one.
fn start_report(
    dir: &std::path::Path,
    config: &Config,
    fetcher: &Fetcher,
) -> Option<crate::flight_report::FlightReport> {
    let utc_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64);
    let build = fetcher.client().build();
    let header = serde_json::json!({
        "started_utc": crate::render::overlay::format_utc(utc_ms),
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cores": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "compute_threads": fetcher.max_compute_budget(),
        "extraction_threads": default_threads(),
        "space": config.space_id,
        "build": build.build_id,
        "layers": build.layers.len(),
        "max_fps": config.max_fps,
        "detail_scale": config.tuning.detail_scale,
        "render_scale": config.tuning.render_scale,
        "max_streams": config.tuning.max_streams,
        "compact_per_pass": config.tuning.compact_per_pass,
        "cache": config.cache_dir.is_some(),
        "memory_available_bytes": crate::flight_report::process::system_memory().map(|m| m.1),
        "memory_total_bytes": crate::flight_report::process::system_memory().map(|m| m.0),
    });
    match crate::flight_report::FlightReport::start(dir, utc_ms, header, fetcher.worker_stats()) {
        Ok(report) => {
            tracing::info!(path = %report.path().display(), "writing the flight report");
            Some(report)
        }
        Err(e) => {
            tracing::warn!(dir = %dir.display(), "no flight report: {e}");
            None
        }
    }
}

/// The desktop run: a window, the frame loop, and the controls, with
/// `consumer` on the API each tick. Cells come through `fetcher`.
pub fn run_windowed(
    config: &Config,
    system: FrameSystem,
    mut fetcher: Fetcher,
    consumer: Box<dyn Consumer>,
) -> Result<()> {
    let event_loop = EventLoop::new().context("opening the window system")?;
    // Wait, not Poll: each frame asks for the next redraw, so the loop
    // still runs continuously, but paced by the surface's present mode (one
    // frame per display refresh) and the optional cap instead of spinning.
    event_loop.set_control_flow(ControlFlow::Wait);
    let now_ms = fetcher.now_utc_ms();
    let origin_ms = origin_ms_or_now(fetcher.origin_utc_ms(), now_ms);
    let launch = crate::options::launch(system, &config.options, origin_ms, now_ms);
    let report = config
        .flight_report
        .as_deref()
        .and_then(|dir| start_report(dir, config, &fetcher));
    let mut app = App {
        api: Api::new(launch.sim.system().tree(), &launch.camera)
            .with_build(fetcher.client().build())
            .with_compute_budget(fetcher.max_compute_budget(), config.options.compute_budget),
        consumer,
        sim: launch.sim,
        camera: launch.camera,
        spawner: crate::spawn::Spawner {
            active: None,
            pending: launch.pending_spawn,
        },
        world: {
            let mut w = World::new(default_threads());
            w.set_tuning(&config.tuning);
            w.start_layers(
                fetcher.client().build(),
                config.options.hide_layers.as_deref(),
            );
            fetcher.set_hidden_layers(w.hidden_layers().clone());
            // The window's budget follows the memory free at launch
            // (`crate::budget::launch_budget`) unless one was given.
            let available = crate::flight_report::process::system_memory().map(|m| m.1);
            w.set_memory_budget(
                config
                    .memory_budget
                    .unwrap_or_else(|| crate::budget::launch_budget(available)),
            );
            tracing::info!(bytes = w.memory_budget(), available, "memory budget");
            w
        },
        fetcher,
        started: Instant::now(),
        controls: {
            let mut c = Controls::new(config.options.exposure_stops);
            c.mesh_mode = config.options.mesh_mode;
            c
        },
        adapter: config.adapter.clone(),
        render_scale: config.tuning.render_scale,
        frame_interval: (config.max_fps > 0)
            .then(|| Duration::from_secs_f64(1.0 / f64::from(config.max_fps))),
        next_frame: None,
        gfx: None,
        size: (config.width, config.height),
        last_tick: None,
        next_tick: Instant::now(),
        last_draw: None,
        force_draw: true,
        redraw: crate::redraw::Redraw::new(),
        pending: None,
        occluded: false,
        occluded_try: None,
        fps: Fps::default(),
        tick_times: crate::clock::StepTimes::new(),
        wait_times: crate::clock::StepTimes::new(),
        report,
        cursor: (0.0, 0.0),
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .context("running the window loop")?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Frames drawn in the last second. The loop draws only when something
/// visible changes, so this is low when nothing does.
#[derive(Default)]
struct Fps {
    draws: std::collections::VecDeque<Instant>,
}

impl Fps {
    fn frame(&mut self, now: Instant) {
        self.draws.push_back(now);
        self.trim(now);
    }

    fn trim(&mut self, now: Instant) {
        while self
            .draws
            .front()
            .is_some_and(|t| now - *t > Duration::from_secs(1))
        {
            self.draws.pop_front();
        }
    }

    /// Draws in the last second.
    fn value(&mut self, now: Instant) -> Option<f64> {
        self.trim(now);
        Some(self.draws.len() as f64)
    }
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    /// The adapter in use ([`describe_adapter`]), for a flight report.
    adapter: String,
}

impl Gfx {
    fn new(event_loop: &ActiveEventLoop, size: (u32, u32), adapter: Option<&str>) -> Result<Gfx> {
        let attrs = Window::default_attributes()
            .with_title("gx-renderer")
            .with_inner_size(PhysicalSize::new(size.0, size.1));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("creating the window")?,
        );
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(event_loop.owned_display_handle()),
            ));
        let surface = instance
            .create_surface(window.clone())
            .context("creating the window surface")?;
        let adapter = pollster::block_on(pick_adapter(&instance, Some(&surface), adapter))
            .context("choosing the graphics adapter for the window")?;
        let described = describe_adapter(&adapter);
        tracing::info!(adapter = described, "rendering with");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("window"),
            required_features: wanted_features(&adapter),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .context("opening the graphics device")?;
        let inner = window.inner_size();
        let (w, h) = (inner.width.max(1), inner.height.max(1));
        let mut surface_config = surface
            .get_default_config(&adapter, w, h)
            .ok_or_else(|| anyhow!("the window surface is not supported by the adapter"))?;
        let caps = surface.get_capabilities(&adapter);
        if let Some(srgb) = caps.formats.iter().copied().find(|f| f.is_srgb()) {
            surface_config.format = srgb;
        }
        surface_config.present_mode = present_mode(&caps);
        tracing::info!(present_mode = ?surface_config.present_mode, "window surface");
        surface.configure(&device, &surface_config);
        let renderer = Renderer::new(&device, &queue, surface_config.format, w, h);
        Ok(Gfx {
            window,
            surface,
            device,
            queue,
            surface_config,
            renderer,
            adapter: described,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.renderer.resize(width, height);
    }
}

struct App {
    /// The renderer API the window drives its loop through
    /// (`docs/api.md` section 1).
    api: Api,
    /// The application on the API (`()` for the built-in controls only).
    consumer: Box<dyn Consumer>,
    sim: Simulation,
    camera: Camera,
    spawner: crate::spawn::Spawner,
    world: World,
    fetcher: Fetcher,
    started: Instant,
    controls: Controls,
    /// A part of the graphics adapter's name to render with, if chosen.
    adapter: Option<String>,
    /// The render scale the window draws at (`crate::settings`).
    render_scale: f64,
    /// Minimum time between frames when `--max-fps` is given.
    frame_interval: Option<Duration>,
    /// With a cap: the earliest the next frame may start.
    next_frame: Option<Instant>,
    gfx: Option<Gfx>,
    size: (u32, u32),
    /// When the last tick ran (input, simulation, streaming).
    last_tick: Option<Instant>,
    /// When the next tick is due.
    next_tick: Instant,
    /// When the last frame was drawn.
    last_draw: Option<Instant>,
    /// Draw the next tick's scene whatever it is (a window event came).
    force_draw: bool,
    /// What was drawn last and whether the next scene needs drawing
    /// (`crate::redraw`).
    redraw: crate::redraw::Redraw,
    /// The scene a tick decided to draw, until the window draws it.
    pending: Option<(Scene, String, crate::redraw::Need)>,
    /// The window is hidden (minimized, covered, the display asleep): no
    /// frame can be shown, so ticks go at the idle rate and a draw is
    /// tried at most once a second until it shows again.
    occluded: bool,
    /// When a draw was last asked for while occluded.
    occluded_try: Option<Instant>,
    fps: Fps,
    /// The whole of each tick on the frame thread, milliseconds.
    tick_times: crate::clock::StepTimes,
    /// Each drawn frame's wait for the display (taking the surface
    /// texture and presenting it), milliseconds.
    wait_times: crate::clock::StepTimes,
    /// The flight report being written (`--flight-report`), if any.
    report: Option<crate::flight_report::FlightReport>,
    /// The cursor's last position, physical pixels.
    cursor: (f64, f64),
    error: Option<anyhow::Error>,
}

/// The API's number for a mouse button: 0 left, 1 right, 2 middle, then
/// back, forward, and others from 3.
fn mouse_button(button: winit::event::MouseButton) -> u32 {
    use winit::event::MouseButton as B;
    match button {
        B::Left => 0,
        B::Right => 1,
        B::Middle => 2,
        B::Back => 3,
        B::Forward => 4,
        B::Other(n) => 5 + u32::from(n),
    }
}

/// Time between ticks while anything moves, streams, or settles: about one
/// display frame.
const ACTIVE_TICK: Duration = Duration::from_millis(16);

/// Time between ticks while nothing changes: time still passes (the clock
/// may move what is seen), cells and tiles may arrive, so the loop looks
/// ten times a second; it draws only if something visible changed.
const IDLE_TICK: Duration = Duration::from_millis(100);

impl App {
    /// One tick: input, the simulation, streaming, and the scene; draws
    /// only when the scene differs visibly from the last one drawn
    /// (`crate::redraw`). Schedules the next tick.
    fn tick(&mut self) {
        let now = Instant::now();
        let dt = self
            .last_tick
            .map_or(0.0, |t| (now - t).as_secs_f64().min(MAX_FRAME_SECONDS));
        self.last_tick = Some(now);

        let hub_now = self.sim.clock().universe_seconds(self.fetcher.now_utc_ms());
        self.consumer.tick(&mut self.api);
        self.api.begin_tick(api::Target {
            sim: &mut self.sim,
            camera: &mut self.camera,
            spawner: &mut self.spawner,
            keys: &mut self.controls,
        });
        if self.api.get_compute_budget() != self.fetcher.compute_budget() {
            self.fetcher
                .set_compute_budget(self.api.get_compute_budget());
        }
        if let Some(fps) = self.api.max_fps() {
            self.frame_interval = Some(Duration::from_secs_f64(1.0 / f64::from(fps)));
        }
        if let (Some((w, h, _)), Some(gfx)) = (self.api.take_size(), self.gfx.as_mut()) {
            gfx.resize(w, h);
            self.force_draw = true;
        }
        if self.api.paused() || self.api.destroyed() {
            // Paused: no simulation, streaming, computing, or drawing; the
            // clock holds its time (`docs/api.md` section 3).
            self.api.end_tick(&self.sim, &self.camera, &self.world);
            self.next_tick = now + IDLE_TICK;
            return;
        }
        let input = self.api.flight(self.controls.take_flight());
        let flying = input.forward
            || input.back
            || input.left
            || input.right
            || input.up
            || input.down
            || input.look != (0.0, 0.0)
            || input.wheel != 0.0
            || input.axes != (0.0, 0.0, 0.0)
            || input.turn != (0.0, 0.0, 0.0);
        self.spawner.frame(
            self.sim.system(),
            &self.world,
            &mut self.camera,
            &mut self.controls,
            &input,
            self.started.elapsed().as_secs_f64(),
        );
        crate::camera::advance(
            &mut self.sim,
            &mut self.camera,
            dt,
            hub_now,
            &input,
            self.controls.attached,
        );
        if self.spawner.pending.is_none() {
            self.api.keep_clearance(&mut self.camera);
        }
        self.api.end_tick(&self.sim, &self.camera, &self.world);

        let Some(gfx) = self.gfx.as_mut() else {
            self.next_tick = now + ACTIVE_TICK;
            return;
        };
        let size = gfx.renderer.size();
        let recent =
            |t: &crate::clock::StepTimes| t.recent_percentile(crate::clock::OVERLAY_STEPS, 95.0);
        let frame_times = crate::render::gpu::FrameTimes {
            tick_p95_ms: recent(&self.tick_times),
            display_wait_p95_ms: recent(&self.wait_times),
            ..gfx.renderer.frame_times()
        };
        let t = self.started.elapsed().as_secs_f64();
        self.sim.prepare_light(&self.camera);
        let near = self.world.matter_distances(self.sim.system(), &self.camera);
        let seen = self.sim.seen_near(&self.camera, &near);
        set_fetch_time(&mut self.fetcher, &self.sim);
        if self
            .world
            .toggle_layers(&self.controls.take_layer_toggles())
        {
            (self.fetcher).set_hidden_layers(self.world.hidden_layers().clone());
        }
        let draw = matter_step(&mut self.world, &mut self.fetcher, &seen, size, t);
        let mut scene = scene_with(&draw, &seen, size);
        scene.mesh_mode = self.controls.mesh_mode;
        if self.controls.hide_guides {
            scene.markers.clear();
            scene.lines.clear();
        }
        self.api
            .set_picture(api_picture(&self.world, &draw, &seen, size));
        let fps = self.fps.value(now);
        self.api.observe(
            view_settled(&self.world, &self.spawner),
            api_stats(&self.world, &self.fetcher, &scene, fps.unwrap_or(0.0)),
            t,
        );
        let stats = matter_stats(&self.world, Some(&self.fetcher), &scene);
        if let Some(report) = self.report.as_mut() {
            report.tick(flying);
            if report.due(now) {
                let phases = self.world.take_phases();
                let (gpu, draw_cpu) = gfx.renderer.frame_time_samples();
                let timers = crate::flight_report::Timers {
                    tick: &self.tick_times,
                    matter: self.world.step_times(),
                    draw_cpu,
                    gpu,
                    display_wait: &self.wait_times,
                };
                let counts = self.world.counts();
                let p = self.camera.position;
                let mut triangle_sizes = crate::triangle_sizes::TriangleSizes::default();
                let mut eyes = std::collections::BTreeMap::new();
                for d in &scene.tiles {
                    let frame = d.tile.geometry.key.frame_id;
                    let eye = eyes.entry(frame).or_insert_with(|| {
                        crate::triangle_sizes::Eye::of(self.sim.system(), &self.camera, size, frame)
                    });
                    triangle_sizes.add(&d.tile, eye);
                }
                let sample = crate::flight_report::Sample {
                    triangle_sizes,
                    gpu_scopes: gfx.renderer.gpu_report(),
                    detail_factor: self.world.detail_factor(),
                    build: self.fetcher.build().build_id.clone(),
                    #[cfg(feature = "memory-report")]
                    memory_report: serde_json::to_value(self.world.memory_report()).ok(),
                    held_bytes: self.world.held_bytes(),
                    budget_bytes: self.world.memory_budget(),
                    tiles_held: self.world.surfaces().cached(),
                    evicted: self.world.total_evicted(),
                    phases,
                    matter: stats,
                    meshes_held: counts.meshes,
                    extracting: counts.extracting,
                    compute_waiting: self.fetcher.compute_waiting(),
                    compute_budget: self.fetcher.compute_budget(),
                    unsettled: self.world.unsettled(),
                    occluded: self.occluded,
                    camera_frame: self.camera.frame_id,
                    camera_position: [p.x, p.y, p.z],
                    camera_speed: self.camera.cruise,
                    size,
                    ..Default::default()
                };
                report.sample(now, &timers, sample);
            }
        }
        let mut overlay = OverlayInfo {
            frame_times,
            ..overlay_info(
                &self.sim,
                &seen,
                &self.camera,
                self.fps.value(now),
                self.controls.exposure_fixed,
                stats,
            )
        }
        .text();
        if self.controls.attached {
            overlay.push('\n');
            overlay.push_str(&crate::spawn::Spawner::status_line(&self.camera));
        }
        if self.controls.spawning {
            overlay.push('\n');
            overlay.push_str(&crate::spawn::chooser_line(&crate::spawn::spawn_frames(
                self.world.cache(),
                self.sim.system().tree(),
            )));
        }
        if self.controls.choosing_layers {
            overlay.push('\n');
            overlay.push_str(&self.world.layer_view().chooser_line());
        }
        if let Some(line) = self.world.layer_view().hidden_line() {
            overlay.push('\n');
            overlay.push_str(&line);
        }
        for line in self.controls.status_lines() {
            overlay.push('\n');
            overlay.push_str(&line);
        }
        let overlay = self.api.overlay_text(overlay).unwrap_or_default();
        let exposure = self.controls.exposure(None);
        let focal = crate::farfield::focal_px(f64::from(size.1.max(1)), self.camera.fov_y);
        let need = self
            .redraw
            .decide(&scene, &overlay, &exposure, t, focal, self.force_draw);
        if tracing::enabled!(tracing::Level::DEBUG) {
            if let Some((last, _, _)) = self.redraw.last() {
                tracing::debug!(
                    reason = crate::redraw::change_reason(last, &scene, focal),
                    "change"
                );
            }
        }
        self.force_draw = false;
        if need.draw() {
            self.pending = Some((scene, overlay, need));
            let retry = self
                .occluded_try
                .is_none_or(|t| now - t >= Duration::from_secs(1));
            if !self.occluded || retry {
                if self.occluded {
                    self.occluded_try = Some(now);
                }
                gfx.window.request_redraw();
            }
        }
        let busy = flying
            || (self.pending.is_some() && !self.occluded)
            || self.world.busy()
            || (self.redraw.settling(t) && !self.occluded);
        tracing::debug!(
            ?need,
            flying,
            unsettled = self.world.unsettled(),
            settling = self.redraw.settling(t),
            occluded = self.occluded,
            "tick"
        );
        self.next_tick = now + if busy { ACTIVE_TICK } else { IDLE_TICK };
        // With a frame cap, the next draw waits for its slot.
        if let Some(next) = self.next_frame {
            if self.pending.is_some() && next > self.next_tick {
                self.next_tick = next;
            }
        }
    }

    /// With a frame cap: how far ahead of its slot a frame may start, an
    /// eighth of the interval between slots.
    fn frame_slack(&self) -> Duration {
        self.frame_interval.map_or(Duration::ZERO, |i| i / 8)
    }

    /// Draws the pending scene, or the last one again when the window asks
    /// without a tick having asked.
    fn draw(&mut self) {
        let now = Instant::now();
        if let Some(next) = self.next_frame {
            if now + self.frame_slack() < next && self.pending.is_some() {
                // Capped: the tick at the slot asks again.
                self.next_tick = self.next_tick.min(next - self.frame_slack());
                return;
            }
        }
        let (scene, overlay, need) = match self.pending.take() {
            Some(p) => p,
            None => match self.redraw.last() {
                Some((s, o, _)) => (s.clone(), o.clone(), crate::redraw::Need::Change),
                None => return,
            },
        };
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };
        // The exposure adapts over the wall-clock time since the last draw.
        let adapt = self
            .last_draw
            .map_or(0.0, |t| (now - t).as_secs_f64().min(MAX_FRAME_SECONDS));
        self.last_draw = Some(now);
        // With a cap, the slots lie one interval apart from each other, not
        // from each draw, so a draw that comes a little late does not push
        // every later one back; a draw that fell a whole interval behind
        // starts the slots over. The next tick waits for the slot (less the
        // slack, since the tick runs before its draw): a tick well ahead of
        // it would only have its frame held back for a whole tick more
        // (measured 2026-12-06: 34 frames a second under a cap of 60).
        self.next_frame = self.frame_interval.map(|i| match self.next_frame {
            Some(slot) if slot + i > now => slot + i,
            _ => now + i,
        });
        if let (Some(next), Some(i)) = (self.next_frame, self.frame_interval) {
            // Not later than a tick from now: a low cap does not slow the
            // ticks, whose early frame is held back to its slot above.
            self.next_tick = self.next_tick.max((next - i / 8).min(now + ACTIVE_TICK));
        }
        self.fps.frame(now);
        if let Some(report) = self.report.as_mut() {
            report.drawn(now);
        }
        let exposure = self.controls.exposure(Some(adapt));
        let wait_started = Instant::now();
        let texture = match gfx.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gfx.surface.configure(&gfx.device, &gfx.surface_config);
                self.force_draw = true;
                return;
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                // Keep the scene pending; ticks slow down until the window
                // shows again (`WindowEvent::Occluded(false)` or a retry).
                self.occluded = true;
                return;
            }
            _ => return,
        };
        self.occluded = false;
        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let text = (!overlay.is_empty()).then_some(overlay.as_str());
        let mut waited = wait_started.elapsed();
        gfx.renderer.render(&view, &scene, text, exposure);
        // A light grid still being made again: draw again until it is in.
        if gfx.renderer.gas_pending() {
            self.force_draw = true;
        }
        gfx.window.pre_present_notify();
        let present_started = Instant::now();
        gfx.queue.present(texture);
        waited += present_started.elapsed();
        self.wait_times.record(waited.as_secs_f64() * 1e3);
        let t = self.started.elapsed().as_secs_f64();
        self.redraw.drawn(scene, overlay, exposure, t, need);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match Gfx::new(event_loop, self.size, self.adapter.as_deref()) {
            Ok(mut gfx) => {
                gfx.renderer.set_render_scale(self.render_scale);
                gfx.window.request_redraw();
                if let Some(report) = &self.report {
                    let size = gfx.renderer.size();
                    let drawn = gfx.renderer.render_size();
                    report.note(serde_json::json!({
                        "adapter": gfx.adapter,
                        "present_mode": format!("{:?}", gfx.surface_config.present_mode),
                        "size": [size.0, size.1],
                        "render_size": [drawn.0, drawn.1],
                        "gpu_timed": gfx.renderer.frame_times().gpu_timed,
                    }));
                }
                self.gfx = Some(gfx);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.resize(size.width, size.height);
                }
                self.force_draw = true;
                self.next_tick = Instant::now();
            }
            WindowEvent::RedrawRequested => self.draw(),
            other => {
                match &other {
                    WindowEvent::Occluded(o) => self.occluded = *o,
                    WindowEvent::CursorMoved { position, .. } => {
                        self.cursor = (position.x, position.y);
                    }
                    WindowEvent::MouseInput { state, button, .. } => {
                        // `hit` in both control modes (`docs/api.md`
                        // section 8).
                        let (x, y) = self.cursor;
                        let b = mouse_button(*button);
                        match state {
                            winit::event::ElementState::Pressed => self.api.mouse_down(x, y, b),
                            winit::event::ElementState::Released => self.api.mouse_up(x, y, b),
                        }
                    }
                    _ => {}
                }
                let input = matches!(
                    other,
                    WindowEvent::KeyboardInput { .. }
                        | WindowEvent::MouseInput { .. }
                        | WindowEvent::MouseWheel { .. }
                        | WindowEvent::CursorMoved { .. }
                        | WindowEvent::Focused(_)
                        | WindowEvent::ScaleFactorChanged { .. }
                        | WindowEvent::Occluded(false)
                );
                // With controls `None` the keyboard and mouse leave the
                // camera, choosers, clock, and exposure alone.
                let builtin = self.api.controls() == api::Controls::Builtin;
                if builtin
                    && self
                        .controls
                        .handle(&other, &mut self.sim, &mut self.camera)
                {
                    event_loop.exit();
                }
                if input {
                    // Tick now: the input may change what is seen. Keys and
                    // buttons may change settings the scene does not show
                    // (clock, exposure): draw for them.
                    if !matches!(other, WindowEvent::CursorMoved { .. }) {
                        self.force_draw = true;
                    }
                    self.next_tick = Instant::now();
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_none() {
            return;
        }
        // Tick when due; draw only what a tick decided to draw
        // (`crate::redraw`). Between ticks the loop sleeps.
        if Instant::now() >= self.next_tick {
            let started = Instant::now();
            self.tick();
            self.tick_times
                .record(started.elapsed().as_secs_f64() * 1e3);
        }
        if self.api.destroyed() {
            // `destroy`: the loop stops; the window, its surface, and the
            // fetcher's workers are dropped with the app.
            self.gfx = None;
            event_loop.exit();
            return;
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_tick));
    }
}
