//! The browser's fetcher: the client loop of `client-compute.md` section 1
//! on the page's event loop.
//!
//! Drives one [`crate::directions::Coordinator`], exactly as the native
//! [`crate::stream::Fetcher`] does, and carries out its actions with
//! futures on the page: directions through [`WebHub`], sections from the
//! Cache API ([`WebCache`]) or the edge (`GET
//! /section/{address}?sha256={hex}`), checked against the hash the
//! directions carried (a cached copy that differs is discarded and fetched
//! again), and `missing` and `local` jobs on the Web Worker
//! ([`ModuleWorker`], one at a time so a queued call never runs into
//! another's time limit, the highest priority waiting job first, see
//! [`gx_worker::queue`]; a waiting job whose key left the wanted set is
//! dropped before it starts). A computed section is handed over at once. A
//! `missing` one then enters the upload lane ([`UploadLane`],
//! `client-compute.md` sections 2.5 and 2.8): bounded at 64, oldest
//! dropped when full, sent one at a time and once each, and only while no
//! compute waits, a failure counted
//! and never retried. A `local` section is never offered. Nothing waits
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
use super::worker::{ModuleWorker, WebPlatform};
use crate::directions::{Action, Arrived, Completion, Coordinator, Origin, StreamResult};
use crate::protocol::DirectionsResponse;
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
    UploadLane, UploadOffer, UploadOutcome, WorkerError, WorkerStats, MAX_UPLOADS_IN_FLIGHT,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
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
    Replace {
        key: ChunkKey,
        layer: usize,
        address: [u8; 32],
        sha256: [u8; 32],
        computed: Computed,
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
    lane: Rc<UploadLane>,
    uploading: Rc<Cell<usize>>,
    checks: CheckLane,
    asked_at: BTreeMap<ChunkKey, i64>,
    checked_extents: BTreeMap<CellKey, Meters>,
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
    out: Vec<FetchEvent>,
    started: f64,
    wanted_utc_ms: Option<i64>,
    tally: FetchTally,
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
    /// Keeps the hub's clock measured ([`WebHub::keep_clock`]).
    pub fn new(hub: Rc<WebHub>, cache: Option<WebCache>) -> WebFetcher {
        hub.keep_clock();
        let stats = WorkerStats::new();
        let overlay_layers = hub.build().overlay_layers();
        let hidden_layers = hub.build().initially_hidden_layers();
        WebFetcher {
            hub,
            cache: cache.map(Rc::new),
            worker: ModuleWorker::new(),
            resolver: Rc::new(InputResolver::new()),
            records: Rc::default(),
            lane: Rc::new(UploadLane::new(stats.clone())),
            uploading: Rc::new(Cell::new(0)),
            checks: CheckLane::new(stats.clone()),
            asked_at: BTreeMap::new(),
            checked_extents: BTreeMap::new(),
            stats,
            coordinator: {
                // Seeded once per page load, never from an address: it
                // only chooses which downloads to check.
                let mut c = Coordinator::new();
                c.set_overlay_layers(overlay_layers);
                c.set_hidden_layers(hidden_layers, 0.0);
                c.set_check_seed((js_sys::Math::random() * (u64::MAX as f64)) as u64);
                c
            },
            inbox: Rc::default(),
            jobs: ComputeQueue::new(),
            job_running: Rc::new(Cell::new(false)),
            budget: WEB_WORKERS,
            extents: BTreeMap::new(),
            completed: VecDeque::new(),
            builds: Vec::new(),
            out: Vec::new(),
            started: now_seconds(),
            wanted_utc_ms: None,
            tally: FetchTally::default(),
        }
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
            Internal::Replace {
                key,
                layer,
                address,
                sha256,
                computed,
            } => {
                if let ChunkKey::Cell(cell) = key {
                    if let Some(e) = self.checked_extents.remove(&cell) {
                        self.extents.entry(cell).or_insert(e);
                    }
                }
                self.coordinator
                    .replace(key, layer, address, sha256, computed.into(), now)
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
        }
    }

    fn pump(&mut self) {
        let mut actions = Vec::new();
        let inbox: Vec<Internal> = self.inbox.borrow_mut().drain(..).collect();
        for msg in inbox {
            actions.extend(self.apply(msg));
        }
        actions.extend(self.coordinator.poll(self.now()));
        while !actions.is_empty() {
            for a in std::mem::take(&mut actions) {
                self.execute(a);
            }
            actions = self.coordinator.poll(self.now());
        }
        self.start_job();
        self.start_upload();
        self.start_check();
        if let Some(c) = &self.cache {
            let c = c.clone();
            wasm_bindgen_futures::spawn_local(async move { c.flush_index().await });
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
        let (hub, cache, worker, stats, lane) = (
            self.hub.clone(),
            self.cache.clone(),
            self.worker.clone(),
            self.stats.clone(),
            self.lane.clone(),
        );
        let (resolver, records, origin) = (
            self.resolver.clone(),
            self.records.clone(),
            self.coordinator.origin_utc_ms(),
        );
        let (inbox, running) = (self.inbox.clone(), self.job_running.clone());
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
                lane: &lane,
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
            if job.share {
                job.inputs_sha256 = inputs_sha256;
                lane.offer(UploadOffer {
                    job,
                    bytes: section,
                });
            }
        });
    }

    /// Sends the upload lane's oldest offers, at most
    /// [`MAX_UPLOADS_IN_FLIGHT`] at once (`client-compute.md` section 2.8).
    /// An upload is an async `fetch` on the page's event loop and never
    /// occupies the Web Worker, so it does not wait for computes: waiting
    /// let a burst of computes overflow the bounded lane and drop most
    /// offers. Each offer is sent once; a failure is counted and dropped.
    fn start_upload(&mut self) {
        while self.budget > 0 && self.uploading.get() < MAX_UPLOADS_IN_FLIGHT {
            let Some((offer, ticket)) = self.lane.take() else {
                return;
            };
            self.uploading.set(self.uploading.get() + 1);
            let (hub, uploading) = (self.hub.clone(), self.uploading.clone());
            wasm_bindgen_futures::spawn_local(async move {
                let outcome = match hub.upload(&offer.job, offer.bytes.to_vec()).await {
                    Ok(status) => UploadOutcome::from_status(status),
                    Err(_) => UploadOutcome::Failed,
                };
                ticket.finish(outcome);
                uploading.set(uploading.get() - 1);
            });
        }
    }

    /// Runs the check lane's oldest check on the Web Worker if it is idle
    /// and no wanted compute and no upload waits (`client-compute.md`
    /// section 2.8: checks are below uploads), then reports its hash. A
    /// recompute that differs from the drawn bytes takes their place,
    /// whatever the hub answers.
    fn start_check(&mut self) {
        if self.job_running.get()
            || self.budget == 0
            || !self.jobs.is_empty()
            || !self.lane.is_empty()
        {
            return;
        }
        let Some(check) = self.checks.take() else {
            return;
        };
        self.job_running.set(true);
        let (hub, cache, worker, stats, lane) = (
            self.hub.clone(),
            self.cache.clone(),
            self.worker.clone(),
            self.stats.clone(),
            self.lane.clone(),
        );
        let (resolver, records, origin) = (
            self.resolver.clone(),
            self.records.clone(),
            self.coordinator.origin_utc_ms(),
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
                lane: &lane,
            };
            // A layer with inputs resolves them like a compute (section
            // 10.3); its report carries `X-Inputs-Sha256` (10.4).
            let result = resolver.compute(&platform, &check.job, 0.0).await;
            running.set(false);
            let Ok(computed) = result else {
                stats.check_skipped();
                return;
            };
            stats.check_run();
            check.job.inputs_sha256 = computed.inputs_sha256;
            let hash = sha256(&computed.bytes);
            if hash != check.drawn {
                inbox.borrow_mut().push_back(Internal::Replace {
                    key: check.job.key(),
                    layer: check.layer_index,
                    address: check.job.address,
                    sha256: check.drawn,
                    computed,
                });
            }
            let outcome = match hub.check(&check.job, &hash).await {
                Ok(status) => CheckOutcome::from_status(status),
                Err(_) => CheckOutcome::Failed,
            };
            stats.check_finished(outcome);
        });
    }

    fn execute(&mut self, action: Action) {
        if let Action::Complete(Completion { key, .. }) | Action::Failed { key, .. } = &action {
            self.asked_at.remove(key);
        }
        // A partial completion draws the tile: its waiting jobs go before
        // every job with nothing drawn (`rendering.md` section 7 item 6).
        if matches!(&action, Action::Complete(c) if c.partial) {
            self.follow_wanted();
        }
        match action {
            // The browser asks the hub for directions and never sets a
            // plan, so the coordinator returns no reads here (reads without
            // directions come to the browser in a later wave).
            Action::Read { .. } => {}
            Action::Directions(keys) => {
                let t = directions_time(
                    self.wanted_utc_ms,
                    self.coordinator.origin_utc_ms(),
                    self.hub.now_utc_ms(),
                );
                for k in &keys {
                    self.asked_at.insert(*k, t);
                }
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
                if let Err(e) = self
                    .hub
                    .build()
                    .complete_job(&mut job, origin, &self.records)
                {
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
            Action::Check {
                key,
                layer,
                address,
                sha256,
            } => {
                let job = match (self.asked_at.get(&key), self.coordinator.origin_utc_ms()) {
                    (Some(&t), Some(origin)) => crate::protocol::check_job(
                        self.hub.build(),
                        layer,
                        key,
                        address,
                        t,
                        origin,
                        Some(&self.records),
                    ),
                    _ => None,
                };
                if let ChunkKey::Cell(cell) = key {
                    if let Some(e) = self.extents.get(&cell) {
                        self.checked_extents.insert(cell, *e);
                    }
                }
                match job {
                    Some(job) => {
                        self.checks.push(CheckJob {
                            job,
                            layer_index: layer,
                            drawn: sha256,
                        });
                    }
                    None => self.stats.check_skipped(),
                }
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
                    let overlays = self.hub.build().overlay_layers();
                    self.out.push(FetchEvent::Surface {
                        key,
                        outcome: crate::tiles::decode_tile_timed(
                            &key,
                            &sections,
                            &done.layers,
                            &overlays,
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
        let events = std::mem::take(&mut self.out);
        self.tally.record(&events);
        events
    }

    /// The counters for the overlay.
    pub fn stats(&self) -> FetcherStats {
        FetcherStats {
            tally: self.tally,
            directions: self.coordinator.stats(),
            worker: self.stats.snapshot(),
        }
    }

    /// Every frame record the build lists (`client-compute.md` section
    /// 10.2), as `(frame id, bytes)`: the page's cache if it holds bytes
    /// with the right hash, else `GET /frame-record/{hash}` from the edge,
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
        self.records = Rc::new(
            records
                .iter()
                .map(|(_, b)| (sha256(b), Arc::clone(b)))
                .collect(),
        );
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
                    return crate::protocol::frame_system_from_registries(
                        &sections,
                        self.hub.build(),
                    );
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
