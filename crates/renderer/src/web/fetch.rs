//! The browser's fetcher: the client loop of `client-compute.md` section 1
//! on the page's event loop.
//!
//! Drives one [`crate::directions::Coordinator`], exactly as the native
//! [`crate::stream::Fetcher`] does, and carries out its actions with
//! futures on the page. Once the origin is known
//! ([`WebFetcher::load_registry`]: frame records and epoch indexes read by
//! hash, the corrections at startup) every key is decided from the build
//! ([`crate::plan::Plan`], `client-compute.md` sections 1 and 2.4), kept
//! current on every pump with the drawn moment, the corrections (every 5
//! minutes, [`WebHub::keep_up`]), and a newer active build. Its reads go to
//! memory, the Cache API ([`WebCache`]), then `{storageUrl}sections/{address}`
//! ([`crate::read_order`]: validated before drawing, cached by address); a
//! `404`, and any other failed read, is computed. An old hub whose clock
//! reports no origin keeps the directions loop: directions through
//! [`WebHub`], `ready` sections from the Cache API or `GET
//! /section/{address}?sha256={hex}`, checked against the hash the
//! directions carried. `missing` and `local` jobs on the Web Worker
//! ([`ModuleWorker`], one at a time so a queued call never runs into
//! another's time limit, the highest priority waiting job first, see
//! [`gx_worker::queue`]; a waiting job whose key left the wanted set is
//! dropped before it starts). A computed section is handed over at once. A
//! section of a shared layer is then posted to the upload Web Worker
//! ([`UploadWorker`], `client-compute.md` sections 2.5 and 2.8) with one
//! `postMessage` that transfers its bytes: the queue, its hashing, its
//! links, and its uploads all live there, off the page's thread, and the
//! page keeps no upload state. An unshared section is never queued.
//! Nothing waits
//! on another client, so there is no readiness socket.
//!
//! Every section is decoded once on its way in (`rendering.md` 3.5): a
//! streamed one when it arrives, a computed one by the worker's check.
//! Compositing a finished cell and deriving what the renderer keeps of it
//! is time-sliced: [`WebFetcher::drain_until`] does it only until the
//! frame's deadline and leaves the rest for the next frame
//! (`rendering.md` section 4).

use super::cache::WebCache;
use super::hub::{now_seconds, sleep, WebHub};
use super::upload::UploadWorker;
use super::worker::{ModuleWorker, WebPlatform};
use crate::check_tasks::{CheckTasks, MAX_NEAR_KEYS};
use crate::directions::{Action, Arrived, Completion, Coordinator, Origin, StreamResult};
use crate::plan::Plan;
use crate::protocol::{CheckTask, DirectionsResponse};
use crate::read_order::{self, ReadStore};
use crate::stream::{
    cell_from_arrived, directions_time, FetchEvent, FetchOutcome, FetchTally, FetcherStats,
};
use anyhow::{anyhow, Result};
use gx_core::frames::FrameSystem;
use gx_core::key::{CellKey, ChunkKey};
use gx_core::sha256::{sha256, to_hex};
use gx_core::units::Meters;
use gx_worker::{
    BlobKind, CheckJob, CheckLane, CheckOutcome, ComputeJob, ComputeQueue, Computed, InputResolver,
    WorkerError, WorkerStats,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// Seconds the registry may take to arrive.
pub const REGISTRY_DEADLINE_SECONDS: f64 = 120.0;

/// Longest the browser fetcher builds compact surface tiles in one call
/// of [`WebFetcher::drain_until`], seconds (`rendering.md` sections 3.5
/// and 4): 3 ms, a fifth of a 60 Hz frame, holds about 4 to 7 builds of
/// 0.4 to 0.8 ms each, so the frame keeps its rate while tiles about to
/// be drawn are built within a few frames.
pub const BUILD_SLICE_SECONDS: f64 = 0.003;

enum Internal {
    /// A check-tasks answer.
    CheckTasks(Result<Vec<CheckTask>, String>),
    /// A check task done: the status the hub answered its report, or why
    /// it was not reported; with the layer, the address, and the
    /// recompute when the hub disputed it.
    CheckDone {
        task: CheckTask,
        result: Result<u16, String>,
        replace: Option<(usize, [u8; 32], Computed)>,
    },
    Directions(Vec<ChunkKey>, Result<DirectionsResponse, String>),
    Stream {
        key: ChunkKey,
        layer: usize,
        address: [u8; 32],
        sha256: [u8; 32],
        result: StreamResult,
    },
    Compute {
        key: ChunkKey,
        layer: usize,
        address: [u8; 32],
        result: Result<Computed, WorkerError>,
    },
    Read {
        key: ChunkKey,
        layer: usize,
        address: [u8; 32],
        result: StreamResult,
    },
    /// A newer active build with its epoch indexes read.
    NewBuild(
        Box<crate::protocol::BuildDescription>,
        BTreeMap<[u8; 32], gx_core::epochs::EpochIndex>,
    ),
}

/// Fetches cells in the browser.
pub struct WebFetcher {
    hub: Rc<WebHub>,
    cache: Option<Rc<WebCache>>,
    worker: ModuleWorker,
    stats: Arc<WorkerStats>,
    resolver: Rc<InputResolver>,
    records: Rc<crate::protocol::FrameRecords>,
    coordinator: Coordinator,
    /// The upload Web Worker, which holds the upload queue.
    uploads: UploadWorker,
    checks: CheckLane,
    /// The check tasks held and when to ask for more
    /// (`client-compute.md` section 2.6).
    check_tasks: CheckTasks,
    /// The edge of each frame cells were wanted in, to draw a cell again
    /// when a check replaces one of its sections.
    frame_extents: BTreeMap<u64, Meters>,
    inbox: Rc<RefCell<VecDeque<Internal>>>,
    jobs: ComputeQueue<(usize, ComputeJob)>,
    job_running: Rc<Cell<bool>>,
    /// Module workers that may run: 0 or [`WEB_WORKERS`]
    /// ([`WebFetcher::set_compute_budget`]).
    budget: usize,
    extents: BTreeMap<CellKey, Meters>,
    completed: VecDeque<(CellKey, Completion, Meters, Duration)>,
    /// Compact surface tiles to build, largest projected size first
    /// ([`WebFetcher::build_surfaces`]).
    builds: Vec<crate::tiles::BuildRequest>,
    /// Frames' gas to pack in the build slice
    /// ([`WebFetcher::pack_gas`]).
    gas_packs: Vec<crate::gas::GasPack>,
    out: Vec<FetchEvent>,
    started: f64,
    wanted_utc_ms: Option<i64>,
    tally: FetchTally,
    /// The corrections generation the plan holds.
    corrections_seen: u64,
    /// The build in use: the hub's, until a newer active build is
    /// switched to.
    build: Rc<crate::protocol::BuildDescription>,
    /// The plan as input work sees it, once set.
    plan: Option<Rc<Plan>>,
    /// `true` while a newer build's epoch indexes are being read.
    switching: Rc<Cell<bool>>,
    /// The layer ids of the build in use: a section computed for any
    /// other layer (a job in flight for a layer a switch removed) is not
    /// offered.
    layer_ids: Rc<RefCell<BTreeSet<String>>>,
}

/// The browser's module workers: one Web Worker, the most a compute
/// budget can be here.
pub const WEB_WORKERS: usize = 1;

impl WebFetcher {
    /// `setComputeBudget` (`docs/api.md` section 7), as the native
    /// [`crate::stream::Fetcher::set_compute_budget`]: `workers` clamped
    /// to [`WEB_WORKERS`]. At 0 every waiting job is dropped before it
    /// starts, no job, check, or upload starts, and `missing` and `local`
    /// layers stay missing while `ready` ones still stream; a running job
    /// finishes and an upload already sent completes, whole. Returns the
    /// budget applied.
    pub fn set_compute_budget(&mut self, workers: usize) -> usize {
        self.budget = workers.min(WEB_WORKERS);
        self.uploads.set_budget(self.budget);
        self.coordinator.set_compute(self.budget > 0);
        if self.budget == 0 {
            let dropped = self.jobs.reprioritize(|_| None);
            let mut inbox = self.inbox.borrow_mut();
            for (layer, job) in dropped {
                inbox.push_back(Internal::Compute {
                    key: job.key(),
                    layer,
                    address: job.address,
                    result: Err(WorkerError::dropped()),
                });
            }
        }
        self.pump();
        self.budget
    }

    /// The module workers this page may run now.
    pub fn compute_budget(&self) -> usize {
        self.budget
    }

    /// A fetcher over `hub`, caching in `cache` when the page has one.
    /// Keeps the hub's answers current ([`WebHub::keep_up`]).
    pub fn new(hub: Rc<WebHub>, cache: Option<WebCache>) -> WebFetcher {
        hub.keep_up();
        let build = Rc::new(hub.build().clone());
        let stats = WorkerStats::new();
        let late_layers = hub.build().layer_kinds().late_layers();
        let hidden_layers = hub.build().initially_hidden_layers();
        let routes = hub.routes();
        let layer_ids = build.layers.iter().map(|l| l.layer.clone()).collect();
        let uploads = UploadWorker::start(
            &routes.hub,
            hub.api_key(),
            &routes.space_id,
            &build.build_id,
            WEB_WORKERS,
        );
        WebFetcher {
            hub,
            cache: cache.map(Rc::new),
            worker: ModuleWorker::new(),
            resolver: Rc::new(InputResolver::new()),
            records: Rc::default(),
            uploads,
            checks: CheckLane::new(stats.clone()),
            check_tasks: CheckTasks::new(),
            frame_extents: BTreeMap::new(),
            stats,
            coordinator: {
                let mut c = Coordinator::new();
                c.set_late_layers(late_layers);
                c.set_hidden_layers(hidden_layers, 0.0);
                c
            },
            inbox: Rc::default(),
            jobs: ComputeQueue::new(),
            job_running: Rc::new(Cell::new(false)),
            budget: WEB_WORKERS,
            extents: BTreeMap::new(),
            completed: VecDeque::new(),
            builds: Vec::new(),
            gas_packs: Vec::new(),
            out: Vec::new(),
            started: now_seconds(),
            wanted_utc_ms: None,
            tally: FetchTally::default(),
            corrections_seen: 0,
            build,
            plan: None,
            switching: Rc::default(),
            layer_ids: Rc::new(RefCell::new(layer_ids)),
        }
    }

    /// The build this fetcher reads: the hub's, until a newer active build
    /// is switched to.
    pub fn build(&self) -> &crate::protocol::BuildDescription {
        &self.build
    }

    /// Keeps the plan current before it decides anything, as the native
    /// fetcher does: the moment drawn, the corrections (cached copies of
    /// listed addresses whose hash differs are deleted), and a newer
    /// active build, whose epoch indexes are read first.
    fn refresh_plan(&mut self) {
        if self.coordinator.plan().is_none() {
            return;
        }
        if !self.switching.get() {
            if let Some(build) = self.hub.take_new_build() {
                self.start_switch(build);
            }
        }
        let t = directions_time(
            self.wanted_utc_ms,
            self.coordinator.origin_utc_ms(),
            self.hub.now_utc_ms(),
        );
        let (corrections, seen) = self.hub.corrections();
        let changed = seen != self.corrections_seen;
        let Some(plan) = self.coordinator.plan_mut() else {
            return;
        };
        plan.t_utc_ms = t;
        if !changed {
            return;
        }
        self.corrections_seen = seen;
        plan.corrections = (*corrections).clone();
        self.plan = Some(Rc::new(plan.clone()));
        if let Some(cache) = self.cache.clone() {
            // A cached copy of a listed address whose hash differs is
            // deleted (`client-compute.md` section 2.7).
            wasm_bindgen_futures::spawn_local(async move {
                for (address, later) in &corrections.sections {
                    let name = to_hex(address);
                    let Some(bytes) = cache.get(BlobKind::Section, &name).await else {
                        continue;
                    };
                    if later.as_ref().is_none_or(|c| sha256(&bytes) != c.sha256) {
                        cache.remove(BlobKind::Section, &name).await;
                    }
                }
            });
        }
    }

    /// Reads the epoch indexes of `build`, a newer active build, then
    /// switches to it ([`Internal::NewBuild`]), whatever its layers.
    fn start_switch(&mut self, build: crate::protocol::BuildDescription) {
        self.switching.set(true);
        let (hub, cache, inbox, switching) = (
            self.hub.clone(),
            self.cache.clone(),
            self.inbox.clone(),
            self.switching.clone(),
        );
        wasm_bindgen_futures::spawn_local(async move {
            match epoch_indexes(&hub, cache.as_deref(), &build).await {
                Ok(epochs) => inbox
                    .borrow_mut()
                    .push_back(Internal::NewBuild(Box::new(build), epochs)),
                Err(e) => web_sys::console::warn_1(
                    &format!("gx-renderer: cannot switch builds yet: {e:#}").into(),
                ),
            }
            switching.set(false);
        });
    }

    /// Switches to `build` with its epoch indexes: work in flight
    /// finishes, keys decided from then on take the new build's
    /// addresses. A build with another layer list is taken as natively
    /// ([`crate::stream::Fetcher::switch_build`]): finished cells waiting
    /// to be composited are composited first, under the old indices, then
    /// the coordinator moves to the new ones, queued builds (old indices)
    /// are dropped, and [`FetchEvent::Layers`] tells the driver.
    fn switch_build(
        &mut self,
        build: crate::protocol::BuildDescription,
        epochs: BTreeMap<[u8; 32], gx_core::epochs::EpochIndex>,
    ) {
        *self.layer_ids.borrow_mut() = build.layers.iter().map(|l| l.layer.clone()).collect();
        if !self.build.same_layers(&build) {
            while let Some((key, done, extent, round_trip)) = self.completed.pop_front() {
                let bytes = done.sections.iter().map(|s| s.len() as u64).sum();
                let outcome = cell_from_arrived(&key, &done.sections, &done.layers, extent);
                self.out.push(FetchEvent::Completed {
                    key,
                    outcome,
                    bytes,
                    round_trip,
                });
            }
            self.builds.clear();
            self.gas_packs.clear();
            let map = self.build.layer_map(&build);
            self.coordinator.switch_layers(
                &map,
                build.layers.len(),
                build.layer_kinds().late_layers(),
            );
            self.out.push(FetchEvent::Layers {
                build: Arc::new(build.clone()),
                map,
            });
        }
        self.build = Rc::new(build.clone());
        self.uploads.set_build(&build.build_id);
        self.coordinator
            .set_late_layers(build.layer_kinds().late_layers());
        if let Some(plan) = self.coordinator.plan_mut() {
            plan.build = build;
            plan.epochs = epochs;
            self.plan = Some(Rc::new(plan.clone()));
        }
        self.coordinator.forget_answers();
    }

    fn now(&self) -> f64 {
        now_seconds() - self.started
    }

    /// The hub connection.
    pub fn hub(&self) -> &Rc<WebHub> {
        &self.hub
    }

    /// The hub's now, UTC milliseconds ([`WebHub::now_utc_ms`]).
    pub fn now_utc_ms(&self) -> i64 {
        self.hub.now_utc_ms()
    }

    /// The space's origin, wall-clock milliseconds, once a directions
    /// answer or the hub's clock has reported it.
    pub fn origin_utc_ms(&self) -> Option<i64> {
        self.coordinator
            .origin_utc_ms()
            .or_else(|| self.hub.origin_utc_ms())
    }

    /// Asks for directions at `t` (UTC milliseconds) from now on, clamped
    /// to the hub's now and the space's origin.
    pub fn set_time_utc_ms(&mut self, t: i64) {
        self.wanted_utc_ms = Some(t);
    }

    /// Starts a request for `key`, a cell of a frame of edge `root_extent`.
    pub fn request(&mut self, key: CellKey, root_extent: Meters) {
        self.extents.insert(key, root_extent);
        self.frame_extents.insert(key.frame_id, root_extent);
        let now = self.now();
        self.coordinator.request(ChunkKey::Cell(key), now);
    }

    /// Replaces the wanted cells (`client-compute.md` section 2.8) with
    /// `cells`, each a cell of a frame of edge `root_extent` with its
    /// priority (projected size, pixels). Directions and streams follow
    /// the wanted set, highest priority first; a cell left out that has
    /// nothing in flight is dropped.
    pub fn set_wanted_cells(&mut self, cells: Vec<(CellKey, Meters, f64)>) {
        let now = self.now();
        let mut wanted = Vec::with_capacity(cells.len());
        for (key, root_extent, priority) in cells {
            self.extents.insert(key, root_extent);
            self.frame_extents.insert(key.frame_id, root_extent);
            wanted.push((key, priority));
        }
        self.coordinator.set_wanted_cells(wanted, now);
        self.follow_wanted();
    }

    /// Gives the waiting jobs their keys' new priorities and drops those
    /// whose key left the wanted set, reporting each as dropped.
    fn follow_wanted(&mut self) {
        let coordinator = &self.coordinator;
        let dropped = self.jobs.reprioritize(|k| coordinator.compute_priority(k));
        let mut inbox = self.inbox.borrow_mut();
        for (layer, job) in dropped {
            inbox.push_back(Internal::Compute {
                key: job.key(),
                layer,
                address: job.address,
                result: Err(WorkerError::dropped()),
            });
        }
    }

    /// Replaces the wanted surface tiles with `tiles`, each with its
    /// priority (projected size, pixels), like
    /// [`Self::set_wanted_cells`].
    pub fn set_wanted_surfaces(&mut self, tiles: Vec<(gx_core::key::SurfaceKey, f64)>) {
        let now = self.now();
        self.coordinator.set_wanted_surfaces(tiles, now);
        self.follow_wanted();
    }

    /// Queues compact surface tiles to build (`rendering.md` section 3.5):
    /// they are built in [`WebFetcher::drain_until`]'s time slice, at most
    /// [`BUILD_SLICE_SECONDS`] a call, largest projected size first, and
    /// each result arrives as [`FetchEvent::SurfaceBuilt`], as natively.
    pub fn build_surfaces(&mut self, builds: Vec<crate::tiles::BuildRequest>) {
        if builds.is_empty() {
            return;
        }
        self.builds.extend(builds);
        crate::tiles::sort_builds(&mut self.builds);
    }

    /// Queues frames' gas to pack (`rendering.md` section 4): packed in
    /// [`WebFetcher::drain_until`]'s build slice after the tile builds, at
    /// least one a call, and each result arrives as
    /// [`FetchEvent::GasPacked`], as natively. A newer pack of a frame
    /// replaces one still queued.
    pub fn pack_gas(&mut self, packs: Vec<crate::gas::GasPack>) {
        for pack in packs {
            self.gas_packs.retain(|p| p.frame_id != pack.frame_id);
            self.gas_packs.push(pack);
        }
    }

    /// Queues a request for a surface tile; the result arrives as
    /// [`FetchEvent::Surface`] through [`WebFetcher::drain`].
    pub fn request_surface(&mut self, key: gx_core::key::SurfaceKey) {
        let now = self.now();
        self.coordinator.request(ChunkKey::Surface(key), now);
    }

    /// The hidden layers, by index (`rendering.md` section 7 item 7): a
    /// hidden overlay is not fetched for drawing, and one shown again is
    /// wanted at once for every wanted surface tile
    /// ([`Coordinator::set_hidden_layers`]).
    pub fn set_hidden_layers(&mut self, hidden: std::collections::BTreeSet<usize>) {
        let now = self.now();
        self.coordinator.set_hidden_layers(hidden, now);
        self.pump();
    }

    /// Starts a request for the registry key.
    pub fn request_registry(&mut self) {
        let now = self.now();
        self.coordinator.request(ChunkKey::Registry, now);
        self.pump();
    }

    fn apply(&mut self, msg: Internal) -> Vec<Action> {
        let now = self.now();
        match msg {
            Internal::CheckTasks(answer) => {
                if let Ok(tasks) = &answer {
                    self.stats.check_tasks_received(tasks.len() as u64);
                }
                for task in self.check_tasks.answered(now, answer) {
                    self.queue_check(task);
                }
                Vec::new()
            }
            Internal::CheckDone {
                task,
                result,
                replace,
            } => {
                // A task dropped for its time was counted then.
                if self.check_tasks.finished(&task) {
                    match result {
                        Ok(status) => {
                            let outcome = self.stats.check_reported(&task.key.to_string(), status);
                            if outcome == CheckOutcome::Failed {
                                check_failed_log(
                                    &task,
                                    &format!("the report was answered {status}"),
                                );
                            }
                        }
                        Err(reason) => self.check_failed(&task, &reason),
                    }
                }
                let Some((layer, address, computed)) = replace else {
                    return Vec::new();
                };
                let key = task.key;
                if let ChunkKey::Cell(cell) = key {
                    if let Some(e) = self.frame_extents.get(&cell.frame_id) {
                        self.extents.entry(cell).or_insert(*e);
                    }
                }
                self.coordinator
                    .replace(key, layer, address, computed.into(), now)
            }
            Internal::Directions(keys, r) => self.coordinator.directions_done(&keys, r, now),
            Internal::Stream {
                key,
                layer,
                address,
                sha256,
                result,
            } => self
                .coordinator
                .stream_done(&key, layer, address, sha256, result, now),
            Internal::Compute {
                key,
                layer,
                address,
                result,
            } => self
                .coordinator
                .compute_done(&key, layer, address, result, now),
            Internal::Read {
                key,
                layer,
                address,
                result,
            } => self
                .coordinator
                .read_done(&key, layer, address, result, now),
            Internal::NewBuild(build, epochs) => {
                self.switch_build(*build, epochs);
                Vec::new()
            }
        }
    }

    fn pump(&mut self) {
        let mut actions = Vec::new();
        let inbox: Vec<Internal> = self.inbox.borrow_mut().drain(..).collect();
        for msg in inbox {
            actions.extend(self.apply(msg));
        }
        self.refresh_plan();
        actions.extend(self.coordinator.poll(self.now()));
        while !actions.is_empty() {
            for a in std::mem::take(&mut actions) {
                self.execute(a);
            }
            actions = self.coordinator.poll(self.now());
        }
        self.start_job();
        self.expire_check_tasks();
        self.ask_check_tasks();
        self.start_check();
        if let Some(c) = &self.cache {
            let c = c.clone();
            wasm_bindgen_futures::spawn_local(async move { c.flush_index().await });
        }
    }

    /// Asks the hub for check tasks when [`CheckTasks::ask`] allows: the
    /// view wanting a key, the origin known, computing on, no compute
    /// waiting, and no key of the view in flight
    /// (`client-compute.md` sections 2.6 and 2.8).
    fn ask_check_tasks(&mut self) {
        // Tasks are near what the view looks at: nothing is asked before
        // it wants a cell or a tile.
        if !self.coordinator.view_started() {
            return;
        }
        let computing = self.budget > 0 && self.coordinator.origin_utc_ms().is_some();
        // A key in flight may still turn into a compute: its read can miss.
        let waiting = !self.jobs.is_empty() || self.coordinator.in_flight() > 0;
        let Some(max) = self.check_tasks.ask(self.now(), waiting, computing) else {
            return;
        };
        let near = self.coordinator.near_keys(MAX_NEAR_KEYS);
        let (hub, inbox) = (self.hub.clone(), self.inbox.clone());
        wasm_bindgen_futures::spawn_local(async move {
            let r = hub
                .check_tasks(max, &near)
                .await
                .map_err(|e| format!("{e:#}"));
            inbox.borrow_mut().push_back(Internal::CheckTasks(r));
        });
    }

    /// Builds `task`'s job from the build (the plan's, else the hub's)
    /// and queues it in the check lane; a task that cannot be built or
    /// queued is finished at once.
    fn queue_check(&mut self, task: CheckTask) {
        let origin = self.coordinator.origin_utc_ms().unwrap_or(0);
        let job = match self.coordinator.plan() {
            Some(plan) => plan.check_task_job(&task),
            None => crate::protocol::check_task_job(&self.build, &task, origin, &self.records),
        };
        let queued = match job {
            Ok((layer_index, job)) => {
                if self.checks.push(CheckJob { job, layer_index }) {
                    Ok(())
                } else {
                    Err("the check lane is full or the layer is unshared".to_string())
                }
            }
            Err(e) => Err(format!("the job cannot be built: {e:#}")),
        };
        if let Err(reason) = queued {
            self.check_tasks.finished(&task);
            self.check_failed(&task, &reason);
        }
    }

    /// Counts `task` as failed and logs `reason` on the console.
    fn check_failed(&self, task: &CheckTask, reason: &str) {
        self.stats.check_failed(&task.key.to_string(), reason);
        check_failed_log(task, reason);
    }

    /// Drops every task held past [`crate::check_tasks::TASK_TIMEOUT_SECONDS`]
    /// (`client-compute.md` section 2.6): out of the check lane if it
    /// waits there, finished, and counted as failed.
    fn expire_check_tasks(&mut self) {
        for task in self.check_tasks.expire(self.now()) {
            self.checks.remove(&task.layer, &task.key, task.span_index);
            self.check_failed(
                &task,
                &format!(
                    "not finished within {} s of being received",
                    crate::check_tasks::TASK_TIMEOUT_SECONDS
                ),
            );
        }
    }

    /// Starts the queued job of the highest priority if none is running.
    fn start_job(&mut self) {
        if self.job_running.get() || self.budget == 0 {
            return;
        }
        let Some((key, priority, (layer, job))) = self.jobs.pop_with_priority() else {
            return;
        };
        self.job_running.set(true);
        let (hub, cache, worker, stats, uploads) = (
            self.hub.clone(),
            self.cache.clone(),
            self.worker.clone(),
            self.stats.clone(),
            self.uploads.clone(),
        );
        let (resolver, records, origin, plan, build) = (
            self.resolver.clone(),
            self.records.clone(),
            self.coordinator.origin_utc_ms(),
            self.plan.clone(),
            self.build.clone(),
        );
        let (inbox, running) = (self.inbox.clone(), self.job_running.clone());
        let layer_ids = self.layer_ids.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let mut job = job;
            let address = job.address;
            let platform = WebPlatform {
                hub: &hub,
                cache: cache.as_deref(),
                worker: &worker,
                stats: &stats,
                records: &records,
                origin,
                uploads: &uploads,
                plan: plan.as_deref(),
                build: &build,
            };
            // One flight per address (section 10.3): a section already
            // resolved as another job's input is handed over, neither
            // cached nor offered again.
            let result = resolver.run_wanted(&platform, &job, priority).await;
            let fresh = matches!(result, Ok((_, true)));
            let result = result.map(|(c, _)| c);
            if fresh || result.is_err() {
                stats.job_finished(result.is_ok());
            }
            if let Err(e) = &result {
                web_sys::console::warn_1(
                    &format!("gx-renderer: module job for {key} failed: {e}").into(),
                );
            }
            inbox.borrow_mut().push_back(Internal::Compute {
                key,
                layer,
                address,
                result: result.clone(),
            });
            running.set(false);
            let Ok(Computed {
                bytes: section,
                inputs_sha256,
                ..
            }) = result
            else {
                return;
            };
            if !fresh {
                return;
            }
            if let Some(c) = &cache {
                let _ = c.put(BlobKind::Section, &job.address_hex(), &section).await;
            }
            if job.share && layer_ids.borrow().contains(&job.layer) {
                job.inputs_sha256 = inputs_sha256;
                uploads.offer(&job, &section, &build.build_id);
            }
        });
    }

    /// Runs the check lane's oldest check on the Web Worker if it is idle
    /// and no wanted compute waits (`client-compute.md` section 2.8;
    /// uploads run in their own Web Worker and never wait for it), then
    /// reports its hash once. A recompute the hub answers `disputed`
    /// takes the stored section's place.
    fn start_check(&mut self) {
        if self.job_running.get() || self.budget == 0 || !self.jobs.is_empty() {
            return;
        }
        let Some(check) = self.checks.take() else {
            return;
        };
        self.job_running.set(true);
        let (hub, cache, worker, stats, uploads) = (
            self.hub.clone(),
            self.cache.clone(),
            self.worker.clone(),
            self.stats.clone(),
            self.uploads.clone(),
        );
        let (resolver, records, origin, plan, build) = (
            self.resolver.clone(),
            self.records.clone(),
            self.coordinator.origin_utc_ms(),
            self.plan.clone(),
            self.build.clone(),
        );
        let (inbox, running) = (self.inbox.clone(), self.job_running.clone());
        wasm_bindgen_futures::spawn_local(async move {
            let mut check = check;
            let platform = WebPlatform {
                hub: &hub,
                cache: cache.as_deref(),
                worker: &worker,
                stats: &stats,
                records: &records,
                origin,
                uploads: &uploads,
                plan: plan.as_deref(),
                build: &build,
            };
            // A layer with inputs resolves them like a compute (section
            // 10.3); its report carries `X-Inputs-Sha256` (10.4).
            let task = CheckTask {
                layer: check.job.layer.clone(),
                key: check.job.key(),
                span_index: check.job.request.span_index,
            };
            let result = resolver.compute(&platform, &check.job, 0.0).await;
            running.set(false);
            let computed = match result {
                Ok(c) => c,
                Err(e) => {
                    inbox.borrow_mut().push_back(Internal::CheckDone {
                        task,
                        result: Err(format!("the recompute failed: {e}")),
                        replace: None,
                    });
                    return;
                }
            };
            stats.check_run();
            check.job.inputs_sha256 = computed.inputs_sha256;
            let hash = sha256(&computed.bytes);
            let result = (hub.check(&check.job, &hash).await)
                .map_err(|e| format!("the report failed: {e:#}"));
            let disputed =
                matches!(result, Ok(s) if CheckOutcome::from_status(s) == CheckOutcome::Disputed);
            let replace = disputed.then_some((check.layer_index, check.job.address, computed));
            inbox.borrow_mut().push_back(Internal::CheckDone {
                task,
                result,
                replace,
            });
        });
    }

    fn execute(&mut self, action: Action) {
        // A partial completion draws the tile: its waiting jobs go before
        // every job with nothing drawn (`rendering.md` section 7 item 6).
        if matches!(&action, Action::Complete(c) if c.partial) {
            self.follow_wanted();
        }
        match action {
            Action::Read {
                key,
                layer,
                address,
                correction,
            } => {
                let (hub, cache, inbox, resolver) = (
                    self.hub.clone(),
                    self.cache.clone(),
                    self.inbox.clone(),
                    self.resolver.clone(),
                );
                wasm_bindgen_futures::spawn_local(async move {
                    let store = WebStore {
                        hub: &hub,
                        cache: cache.as_deref(),
                    };
                    let result =
                        shared_read(&resolver, &store, key, address, correction.as_ref()).await;
                    inbox.borrow_mut().push_back(Internal::Read {
                        key,
                        layer,
                        address,
                        result,
                    });
                });
            }
            Action::Directions(keys) => {
                let t = directions_time(
                    self.wanted_utc_ms,
                    self.coordinator.origin_utc_ms(),
                    self.hub.now_utc_ms(),
                );
                let (hub, inbox) = (self.hub.clone(), self.inbox.clone());
                wasm_bindgen_futures::spawn_local(async move {
                    let r = hub.directions(t, &keys).await.map_err(|e| format!("{e:#}"));
                    inbox.borrow_mut().push_back(Internal::Directions(keys, r));
                });
            }
            Action::Stream {
                key,
                layer,
                address,
                sha256,
            } => {
                let (hub, cache, inbox, resolver) = (
                    self.hub.clone(),
                    self.cache.clone(),
                    self.inbox.clone(),
                    self.resolver.clone(),
                );
                wasm_bindgen_futures::spawn_local(async move {
                    let result =
                        shared_stream(&resolver, &hub, cache.as_deref(), key, address, sha256)
                            .await;
                    inbox.borrow_mut().push_back(Internal::Stream {
                        key,
                        layer,
                        address,
                        sha256,
                        result,
                    });
                });
            }
            Action::Compute {
                key,
                layer,
                job,
                priority,
            } => {
                // A layer with inputs takes its slots and frame records from
                // the build (`client-compute.md` section 10), as the native
                // client does before it submits the job.
                let mut job = *job;
                let origin = self.coordinator.origin_utc_ms().unwrap_or(0);
                if let Err(e) = self.build.complete_job(&mut job, origin, &self.records) {
                    let address = job.address;
                    self.inbox.borrow_mut().push_back(Internal::Compute {
                        key,
                        layer,
                        address,
                        result: Err(WorkerError::permanent(format!("{e:#}"))),
                    });
                    return;
                }
                self.jobs.push(key, priority, (layer, job));
            }
            Action::Complete(done) => match done.key {
                ChunkKey::Registry => self.out.push(FetchEvent::Registry(Ok(done
                    .sections
                    .into_iter()
                    .map(|a| a.bytes)
                    .collect()))),
                ChunkKey::Cell(key) => {
                    let Some(extent) = self.extents.remove(&key) else {
                        return;
                    };
                    let round_trip =
                        Duration::from_secs_f64((self.now() - done.requested_at).max(0.0));
                    self.completed.push_back((key, done, extent, round_trip));
                }
                ChunkKey::Surface(key) => {
                    let bytes = done.sections.iter().map(|s| s.bytes.len() as u64).sum();
                    let sections: Vec<Arc<[u8]>> =
                        done.sections.iter().map(|a| a.bytes.clone()).collect();
                    let kinds = self.build.layer_kinds();
                    self.out.push(FetchEvent::Surface {
                        key,
                        outcome: crate::tiles::decode_tile_timed(
                            &key,
                            &sections,
                            &done.layers,
                            &kinds,
                        )
                        .map(|d| d.waiting_on(done.waiting)),
                        partial: done.partial,
                        bytes,
                    });
                }
                // The renderer never asks for a frame key: frame records
                // come from the build (section 10.2).
                ChunkKey::Frame(_) => {}
            },
            Action::Failed { key, reason } => match key {
                ChunkKey::Registry => self.out.push(FetchEvent::Registry(Err(reason))),
                ChunkKey::Surface(key) => self.out.push(FetchEvent::Surface {
                    key,
                    outcome: Err(reason),
                    partial: false,
                    bytes: 0,
                }),
                ChunkKey::Cell(key) => {
                    self.extents.remove(&key);
                    self.out.push(FetchEvent::Completed {
                        key,
                        outcome: FetchOutcome::Invalid(reason),
                        bytes: 0,
                        round_trip: Duration::ZERO,
                    });
                }
                ChunkKey::Frame(_) => {}
            },
        }
    }

    /// Carries out everything due and returns every event since the last
    /// call, compositing every finished cell.
    pub fn drain(&mut self) -> Vec<FetchEvent> {
        self.drain_until(f64::INFINITY)
    }

    /// [`WebFetcher::drain`], compositing finished cells only until the
    /// clock ([`crate::clock::now_seconds`]) passes `deadline`; the rest
    /// wait for a later call.
    pub fn drain_until(&mut self, deadline: f64) -> Vec<FetchEvent> {
        self.pump();
        while let Some((key, done, extent, round_trip)) = self.completed.pop_front() {
            let bytes = done.sections.iter().map(|s| s.len() as u64).sum();
            let outcome = cell_from_arrived(&key, &done.sections, &done.layers, extent);
            self.out.push(FetchEvent::Completed {
                key,
                outcome,
                bytes,
                round_trip,
            });
            if crate::clock::now_seconds() > deadline {
                break;
            }
        }
        // Builds take their own slice after the cells', at least one a
        // call so they always move on.
        let until = crate::clock::now_seconds() + BUILD_SLICE_SECONDS;
        while !self.builds.is_empty() {
            let req = self.builds.remove(0);
            let outcome = crate::tiles::build_tile(&req);
            self.out.push(FetchEvent::SurfaceBuilt {
                key: req.key,
                outcome,
            });
            if crate::clock::now_seconds() > until {
                break;
            }
        }
        // Gas packs share the build slice: one a call at least.
        let mut packed = false;
        while !self.gas_packs.is_empty() && (!packed || crate::clock::now_seconds() <= until) {
            let pack = self.gas_packs.remove(0);
            self.out.push(FetchEvent::GasPacked(pack.pack()));
            packed = true;
        }
        let events = std::mem::take(&mut self.out);
        self.tally.record(&events);
        events
    }

    /// The counters for the overlay.
    pub fn stats(&self) -> FetcherStats {
        FetcherStats {
            tally: self.tally,
            directions: self.coordinator.stats(),
            worker: self.uploads.counters().apply(self.stats.snapshot()),
        }
    }

    /// Every frame record the build lists (`client-compute.md` section
    /// 10.2), as `(frame id, bytes)`: the page's cache if it holds bytes
    /// with the right hash, else `{storageUrl}frame-records/{hash}`,
    /// checked against the hash and cached like sections. Fails for a
    /// record that is missing or does not hash to its name.
    pub async fn frame_records(&self) -> Result<Vec<(u64, Arc<[u8]>)>> {
        let kind = BlobKind::FrameRecord;
        let mut out = Vec::new();
        for (frame_id, hash) in self.hub.build().frame_record_hashes()? {
            let name = to_hex(&hash);
            let cached = match &self.cache {
                Some(c) => c.get(kind, &name).await.filter(|b| sha256(b) == hash),
                None => None,
            };
            let bytes = match cached {
                Some(b) => b,
                None => {
                    let b = self
                        .hub
                        .get_blob(kind, &name)
                        .await?
                        .ok_or_else(|| anyhow!("frame record {name} is not stored"))?;
                    if sha256(&b) != hash {
                        return Err(anyhow!("frame record {name}: the bytes do not hash to it"));
                    }
                    if let Some(c) = &self.cache {
                        if let Err(e) = c.put(kind, &name, &b).await {
                            tracing::warn!(name, "could not cache the frame record: {e}");
                        }
                    }
                    b
                }
            };
            out.push((frame_id, Arc::from(bytes)));
        }
        Ok(out)
    }

    /// Asks for the registry key and waits for every layer's registry,
    /// then builds the frame system from their union.
    pub async fn load_registry(&mut self) -> Result<FrameSystem> {
        // Frame records come from the build by hash before the registry is
        // asked for, as the native fetcher does: a layer with inputs whose
        // registry section the hub does not store is computed here, and its
        // job takes these records (section 10.2).
        let records = self.frame_records().await?;
        let by_hash: crate::protocol::FrameRecords = records
            .iter()
            .map(|(_, b)| (sha256(b), Arc::clone(b)))
            .collect();
        self.records = Rc::new(by_hash.clone());
        // With the origin known, every key is decided from the build
        // (`client-compute.md` section 2.4), as natively: the corrections
        // at startup (the kept copy, else read once now; a failure is
        // logged and read again in the background), then the epoch
        // indexes by hash. A hub whose clock reports no origin keeps the
        // directions loop.
        if let Some(origin) = self.hub.origin_utc_ms() {
            if self.hub.corrections().1 == 0 {
                if let Err(e) = self.hub.refresh_corrections().await {
                    web_sys::console::warn_1(&format!("gx-renderer: {e:#}").into());
                }
            }
            let epochs = epoch_indexes(&self.hub, self.cache.as_deref(), &self.build).await?;
            let mut plan = Plan::new((*self.build).clone(), origin);
            plan.records = by_hash;
            plan.epochs = epochs;
            self.coordinator.set_plan(plan);
            self.corrections_seen = u64::MAX;
            self.refresh_plan();
        }
        self.request_registry();
        let start = now_seconds();
        loop {
            for e in self.drain() {
                if let FetchEvent::Registry(r) = e {
                    let sections = r.map_err(|e| anyhow!("registry: {e}"))?;
                    if let Err(e) = crate::protocol::check_frame_records(&sections, &records) {
                        tracing::error!("refusing the build: {e}");
                        return Err(anyhow!("refusing the build: {e}"));
                    }
                    return crate::protocol::frame_system_from_registries(&sections, &self.build);
                }
            }
            if now_seconds() - start > REGISTRY_DEADLINE_SECONDS {
                return Err(anyhow!(
                    "the registry did not arrive within {REGISTRY_DEADLINE_SECONDS} s"
                ));
            }
            sleep(0.05).await;
        }
    }
}

/// Decodes a cell's section, the one validation it gets on its way in
/// (`rendering.md` 3.5); the registry key passes through as bytes.
fn decode_arrived(key: ChunkKey, bytes: Vec<u8>) -> Result<Arrived, String> {
    let bytes: Arc<[u8]> = Arc::from(bytes);
    match key {
        ChunkKey::Cell(cell) => timed!(CELL_DECODE, gx_core::matter::decode(&cell, &bytes))
            .map(|s| Arrived {
                bytes: bytes.clone(),
                decoded: Some(Arc::new(s)),
            })
            .map_err(|e| e.to_string()),
        ChunkKey::Registry | ChunkKey::Surface(_) | ChunkKey::Frame(_) => Ok(Arrived::raw(bytes)),
    }
}

/// [`stream_section`] under the address's flight in the shared resolver
/// (section 10.3): a `ready` section being streamed as an input is waited
/// for and taken from memory, not downloaded a second time, and one
/// streamed here is remembered for input work.
async fn shared_stream(
    resolver: &InputResolver,
    hub: &WebHub,
    cache: Option<&WebCache>,
    key: ChunkKey,
    address: [u8; 32],
    expected: [u8; 32],
) -> StreamResult {
    let _flight = resolver.flights().acquire(&address, 0.0, &|_| {}).await;
    if let Some(bytes) = resolver.remembered(&address) {
        if sha256(&bytes) == expected {
            if let Ok(a) = decode_arrived(key, bytes.to_vec()) {
                return StreamResult::Bytes(a, Origin::Cache);
            }
        }
    }
    let result = stream_section(hub, cache, key, address, expected).await;
    if let StreamResult::Bytes(a, _) = &result {
        resolver.remember(&address, a.bytes.clone());
    }
    result
}

/// Streams the version of the section at `address` whose bytes hash to
/// `expected`: the cache first (dropped if it is another version or
/// damaged), then the edge (checked, decoded, then cached).
async fn stream_section(
    hub: &WebHub,
    cache: Option<&WebCache>,
    key: ChunkKey,
    address: [u8; 32],
    expected: [u8; 32],
) -> StreamResult {
    let name = to_hex(&address);
    if let Some(c) = cache {
        if let Some(bytes) = c.get(BlobKind::Section, &name).await {
            if sha256(&bytes) != expected {
                c.remove(BlobKind::Section, &name).await;
            } else {
                match decode_arrived(key, bytes) {
                    Ok(a) => return StreamResult::Bytes(a, Origin::Cache),
                    Err(_) => c.remove(BlobKind::Section, &name).await,
                }
            }
        }
    }
    match hub.get_section(&address, &expected).await {
        Ok(Some(bytes)) if sha256(&bytes) != expected => StreamResult::Failed(format!(
            "section {name} from the edge does not hash to {}",
            to_hex(&expected)
        )),
        Ok(Some(bytes)) => {
            let arrived = match decode_arrived(key, bytes) {
                Ok(a) => a,
                Err(e) => {
                    return StreamResult::Failed(format!(
                        "section {name} from the edge is invalid: {e}"
                    ))
                }
            };
            if let Some(c) = cache {
                if let Err(e) = c.put(BlobKind::Section, &name, &arrived.bytes).await {
                    web_sys::console::warn_1(
                        &format!("gx-renderer: caching section {name}: {e}").into(),
                    );
                }
            }
            StreamResult::Bytes(arrived, Origin::Edge)
        }
        Ok(None) => StreamResult::NotFound,
        Err(e) => StreamResult::Failed(format!("{e:#}")),
    }
}

/// The browser's [`ReadStore`]: the Cache API and storage through `fetch`.
struct WebStore<'a> {
    hub: &'a WebHub,
    cache: Option<&'a WebCache>,
}

impl ReadStore for WebStore<'_> {
    async fn cache_get(&self, address: &str) -> Option<Vec<u8>> {
        self.cache?.get(BlobKind::Section, address).await
    }

    async fn cache_put(&self, address: &str, bytes: &[u8]) {
        if let Some(c) = self.cache {
            if let Err(e) = c.put(BlobKind::Section, address, bytes).await {
                web_sys::console::warn_1(
                    &format!("gx-renderer: caching section {address}: {e}").into(),
                );
            }
        }
    }

    async fn cache_remove(&self, address: &str) {
        if let Some(c) = self.cache {
            c.remove(BlobKind::Section, address).await;
        }
    }

    async fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>, String> {
        self.hub
            .get_storage(url, "section")
            .await
            .map_err(|e| format!("{e:#}"))
    }
}

/// A section decided from the build ([`Action::Read`]) under the address's
/// flight in the shared resolver: memory first (bytes another job
/// resolved, unless a correction says they are stale), then
/// [`read_order::read_section`] (the Cache API, then storage, validated
/// before it is drawn or cached). One read here is remembered for input
/// work.
async fn shared_read(
    resolver: &InputResolver,
    store: &WebStore<'_>,
    key: ChunkKey,
    address: [u8; 32],
    correction: Option<&(String, [u8; 32])>,
) -> StreamResult {
    let _flight = resolver.flights().acquire(&address, 0.0, &|_| {}).await;
    if let Some(bytes) = resolver.remembered(&address) {
        let current = correction.is_none_or(|(_, h)| sha256(&bytes) == *h);
        if current {
            if let Ok(a) = read_order::validate(key, bytes.to_vec()) {
                return StreamResult::Bytes(a, Origin::Cache);
            }
        }
    }
    let storage = store.hub.storage();
    let result = read_order::read_section(store, &storage, key, address, correction).await;
    if let StreamResult::Bytes(a, _) = &result {
        resolver.remember(&address, a.bytes.clone());
    }
    result
}

/// The epoch index of every epoch layer of `build` (`client-compute.md`
/// section 5.4), by hash: the Cache API or `{sourceStorageUrl}epochs/{hash}`,
/// checked against the hash and cached ([`super::worker::get_blob`]), then
/// decoded by the core library.
async fn epoch_indexes(
    hub: &WebHub,
    cache: Option<&WebCache>,
    build: &crate::protocol::BuildDescription,
) -> Result<BTreeMap<[u8; 32], gx_core::epochs::EpochIndex>> {
    let mut out = BTreeMap::new();
    for hash in Plan::epoch_hashes(build)? {
        let name = to_hex(&hash);
        let bytes = super::worker::get_blob(hub, cache, BlobKind::Epochs, &hash)
            .await
            .map_err(|e| anyhow!("epoch index {name}: {}", e.message))?;
        let index =
            gx_core::epochs::decode(&bytes).map_err(|e| anyhow!("epoch index {name}: {e}"))?;
        out.insert(hash, index);
    }
    Ok(out)
}

/// Logs on the console why check task `task` ended without a report the
/// hub took (`client-compute.md` section 2.6).
fn check_failed_log(task: &CheckTask, reason: &str) {
    web_sys::console::warn_1(
        &format!(
            "gx-renderer: check task {} {} span {} failed: {reason}",
            task.layer, task.key, task.span_index
        )
        .into(),
    );
}
