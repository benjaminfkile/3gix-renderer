//! The flight report: what a windowed run did, second by second, written
//! to a file as it goes (`--flight-report <dir>`, `README.md`).
//!
//! The report is for finding where a flight's time went without anyone
//! reading numbers off the overlay. It costs the frame thread almost
//! nothing:
//!
//! - Every number in it is one the renderer already measures (the step
//!   timers of [`crate::clock`], the overlay's [`MatterStats`], the
//!   worker's counters).
//! - Once a second the frame thread copies those numbers into a
//!   [`Sample`] and sends it down a channel ([`FlightReport::sample`]).
//!   It never sorts, formats, or touches the file.
//! - A background thread at lowered priority
//!   (`gx_worker::lower_this_thread`) takes each sample, works out the
//!   percentiles, asks the system for the process's memory and CPU time,
//!   and appends one line to the file.
//!
//! The file is JSON lines, one object per line, flushed as written, so a
//! run that is killed or a machine that sleeps leaves everything up to its
//! last second:
//!
//! - `{"kind":"header", ...}`: the machine, the build, and the options.
//! - `{"kind":"note", ...}`: something that happened once (the graphics
//!   adapter chosen, a resize).
//! - `{"kind":"second", ...}`: one per second ([`second_line`]).
//! - `{"kind":"summary", ...}`: the whole flight, written as it ends.
//!
//! The GPU time is `gpu_ms` per frame and `gpu_scopes`, the whole
//! flight's times of the parts the GPU timer times apart
//! (`crate::render::gpu_timer::GpuReport::to_json`): the surface pass, and
//! the gas pass, its rebuilds, and the volumes' shares that `rendering.md`
//! section 9 adds, each with `per_frame_ms`, its time spread over every
//! frame timed.
//!
//! Times are milliseconds unless the name says seconds. A list of times
//! is given as `{"n", "p50", "p95", "max"}`.

use crate::clock::{percentile, PhaseTimes, StepTimes, PHASES};
use crate::render::overlay::MatterStats;
use gx_worker::{LayerTime, WorkerStats};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

/// Seconds between two lines of the report.
pub const SAMPLE_SECONDS: f64 = 1.0;

/// A gap between two drawn frames this long, milliseconds, counts as a
/// stall in a second's line.
pub const STALL_MS: f64 = 100.0;

/// What the frame thread hands over once a second.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// Seconds since the report started.
    pub seconds: f64,
    /// Seconds this sample covers.
    pub span_seconds: f64,
    /// Ticks in the span, and how many of them had flight input.
    pub ticks: u32,
    /// Ticks in the span with flight input.
    pub flying_ticks: u32,
    /// Whole ticks of the frame thread.
    pub tick_ms: Vec<f64>,
    /// The frame thread's matter work per step.
    pub matter_ms: Vec<f64>,
    /// Uploading and recording each drawn frame on the CPU.
    pub draw_cpu_ms: Vec<f64>,
    /// Each timed frame on the GPU.
    pub gpu_ms: Vec<f64>,
    /// The GPU time of the whole flight so far, the frame's and each timed
    /// part's (`crate::render::gpu_timer::Scope`): what `rendering.md`
    /// section 9 adds, beside the surface pass.
    pub gpu_scopes: crate::render::gpu_timer::GpuReport,
    /// Each drawn frame's wait for the display.
    pub display_wait_ms: Vec<f64>,
    /// Time from each drawn frame to the next.
    pub draw_gap_ms: Vec<f64>,
    /// Where the matter steps' time went.
    pub phases: PhaseTimes,
    /// The overlay's matter statistics now.
    pub matter: MatterStats,
    /// Meshes held and extractions queued or running.
    pub meshes_held: usize,
    /// Extractions queued or running.
    pub extracting: usize,
    /// Compute jobs waiting for a worker thread.
    pub compute_waiting: usize,
    /// Worker threads allowed to compute.
    pub compute_budget: usize,
    /// What the world is still waiting for, if anything.
    pub unsettled: Option<&'static str>,
    /// The window is hidden.
    pub occluded: bool,
    /// The frame the camera is parented to.
    pub camera_frame: u64,
    /// The camera's position in that frame, meters.
    pub camera_position: [f64; 3],
    /// Flight speed, meters per second.
    pub camera_speed: f64,
    /// The drawn size, pixels.
    pub size: (u32, u32),
    /// The memory report (`crate::memory`), in a build with the
    /// `memory-report` feature: what the allocator holds and what each
    /// kind of thing the renderer keeps takes.
    pub memory_report: Option<Value>,
    /// The build drawn now: the active one once its description has
    /// arrived, which may be after the header was written.
    pub build: String,
    /// Bytes held against the memory budget, and the budget
    /// (`crate::budget`).
    pub held_bytes: u64,
    /// The memory budget, bytes.
    pub budget_bytes: u64,
    /// Surface tiles held, built or compact.
    pub tiles_held: usize,
    /// What went to keep to the budget so far.
    pub evicted: crate::budget::Evicted,
    /// The factor on the tiles' split distances: 1 unless the view's
    /// full detail did not fit the memory budget (`crate::budget`).
    pub detail_factor: f64,
    /// How large the drawn tiles' triangles are on the screen.
    pub triangle_sizes: crate::triangle_sizes::TriangleSizes,
}

enum Message {
    Note(Value),
    Sample(Box<Sample>),
    End,
}

/// The frame thread's side of the report (module docs).
pub struct FlightReport {
    path: PathBuf,
    tx: Sender<Message>,
    writer: Option<JoinHandle<()>>,
    started: Instant,
    last_sample: Instant,
    last_draw: Option<Instant>,
    ticks: u32,
    flying_ticks: u32,
    draw_gaps: Vec<f64>,
    /// How many of each timer's steps earlier samples carried.
    seen: [u64; 5],
}

/// The five step timers a sample reads, in the order of
/// [`FlightReport::seen`].
pub struct Timers<'a> {
    /// Whole ticks.
    pub tick: &'a StepTimes,
    /// Matter work per step.
    pub matter: &'a StepTimes,
    /// Recording each frame on the CPU.
    pub draw_cpu: &'a StepTimes,
    /// Each frame on the GPU.
    pub gpu: &'a StepTimes,
    /// Each frame's wait for the display.
    pub display_wait: &'a StepTimes,
}

impl FlightReport {
    /// Starts a report in `dir` (made if missing), named by the UTC time
    /// `utc_ms`, with `header` as its first line. `worker` is read by the
    /// writing thread for what each layer's sections cost.
    pub fn start(
        dir: &Path,
        utc_ms: i64,
        header: Value,
        worker: Arc<WorkerStats>,
    ) -> std::io::Result<FlightReport> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(file_name(utc_ms));
        let mut file = std::fs::File::create(&path)?;
        let mut first = json!({ "kind": "header" });
        merge(&mut first, header);
        write_line(&mut file, &first)?;
        let (tx, rx) = mpsc::channel::<Message>();
        let writer = std::thread::Builder::new()
            .name("flight report".to_string())
            .spawn(move || {
                gx_worker::lower_this_thread();
                let mut state = Writer::new(worker);
                for message in rx {
                    let line = match message {
                        Message::Note(n) => {
                            let mut line = json!({ "kind": "note" });
                            merge(&mut line, n);
                            line
                        }
                        Message::Sample(s) => state.second(&s),
                        Message::End => break,
                    };
                    if write_line(&mut file, &line).is_err() {
                        return;
                    }
                }
                let _ = write_line(&mut file, &state.summary());
            })?;
        let now = Instant::now();
        Ok(FlightReport {
            path,
            tx,
            writer: Some(writer),
            started: now,
            last_sample: now,
            last_draw: None,
            ticks: 0,
            flying_ticks: 0,
            draw_gaps: Vec::new(),
            seen: [0; 5],
        })
    }

    /// The file being written.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Adds a line about something that happened once.
    pub fn note(&self, note: Value) {
        let _ = self.tx.send(Message::Note(note));
    }

    /// Counts one tick, with or without flight input.
    pub fn tick(&mut self, flying: bool) {
        self.ticks += 1;
        self.flying_ticks += u32::from(flying);
    }

    /// Counts one drawn frame at `now`.
    pub fn drawn(&mut self, now: Instant) {
        if let Some(last) = self.last_draw {
            self.draw_gaps.push((now - last).as_secs_f64() * 1e3);
        }
        self.last_draw = Some(now);
    }

    /// Whether a second has passed since the last sample.
    pub fn due(&self, now: Instant) -> bool {
        (now - self.last_sample).as_secs_f64() >= SAMPLE_SECONDS
    }

    /// Sends the second that ends at `now`: the steps of `timers` not sent
    /// yet and the counts kept here go into `sample`, whose other fields
    /// the caller filled in.
    pub fn sample(&mut self, now: Instant, timers: &Timers<'_>, mut sample: Sample) {
        let all = [
            timers.tick,
            timers.matter,
            timers.draw_cpu,
            timers.gpu,
            timers.display_wait,
        ];
        let mut fresh = all.iter().zip(self.seen.iter_mut()).map(|(t, seen)| {
            let steps = t.since(*seen);
            *seen = t.count();
            steps
        });
        sample.tick_ms = fresh.next().unwrap_or_default();
        sample.matter_ms = fresh.next().unwrap_or_default();
        sample.draw_cpu_ms = fresh.next().unwrap_or_default();
        sample.gpu_ms = fresh.next().unwrap_or_default();
        sample.display_wait_ms = fresh.next().unwrap_or_default();
        drop(fresh);
        sample.seconds = (now - self.started).as_secs_f64();
        sample.span_seconds = (now - self.last_sample).as_secs_f64();
        sample.ticks = std::mem::take(&mut self.ticks);
        sample.flying_ticks = std::mem::take(&mut self.flying_ticks);
        sample.draw_gap_ms = std::mem::take(&mut self.draw_gaps);
        self.last_sample = now;
        let _ = self.tx.send(Message::Sample(Box::new(sample)));
    }
}

impl Drop for FlightReport {
    /// Ends the report: the writing thread adds the summary and stops.
    fn drop(&mut self) {
        let _ = self.tx.send(Message::End);
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

/// The report's file name for a start at the UTC time `utc_ms`:
/// `flight-YYYYMMDD-HHMMSS.jsonl`.
pub fn file_name(utc_ms: i64) -> String {
    let digits: String = crate::render::overlay::format_utc(utc_ms)
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    let (date, time) = digits.split_at(digits.len().min(8));
    format!("flight-{date}-{}.jsonl", &time[..time.len().min(6)])
}

fn write_line(file: &mut std::fs::File, line: &Value) -> std::io::Result<()> {
    let mut text = line.to_string();
    text.push('\n');
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Copies the keys of `from` (an object) into `into` (an object).
fn merge(into: &mut Value, from: Value) {
    if let (Some(into), Value::Object(from)) = (into.as_object_mut(), from) {
        into.extend(from);
    }
}

/// A number rounded to three decimals, so lines stay short.
fn round(x: f64) -> Value {
    json!((x * 1e3).round() / 1e3)
}

/// `{"n", "p50", "p95", "max"}` of a list of times, or `null` for none.
pub fn spread(values: &[f64]) -> Value {
    match (
        percentile(values, 50.0),
        percentile(values, 95.0),
        percentile(values, 100.0),
    ) {
        (Some(p50), Some(p95), Some(max)) => json!({
            "n": values.len(),
            "p50": round(p50),
            "p95": round(p95),
            "max": round(max),
        }),
        _ => Value::Null,
    }
}

/// The phases that took any time, by name: `[total, longest]`,
/// milliseconds.
fn phases(p: &PhaseTimes) -> Value {
    let mut out = Map::new();
    for (i, (_, name)) in PHASES.iter().enumerate() {
        if p.total_ms[i] > 0.0 {
            out.insert(
                (*name).to_string(),
                json!([round(p.total_ms[i]), round(p.longest_ms[i])]),
            );
        }
    }
    Value::Object(out)
}

/// The drawn tiles' triangles by size on the screen
/// (`crate::triangle_sizes`): `outside` the picture, `facing_away`, then
/// `under_<bound>` square pixels per class and `larger`; the pixels they
/// cover together; and per tile level `[tiles, triangles]`.
fn triangle_sizes(t: &crate::triangle_sizes::TriangleSizes) -> Value {
    let mut out = Map::new();
    out.insert("outside".to_string(), json!(t.outside));
    out.insert("facing_away".to_string(), json!(t.facing_away));
    for (bound, count) in crate::triangle_sizes::AREA_BOUNDS_PX.iter().zip(t.by_area) {
        out.insert(format!("under_{bound}_px"), json!(count));
    }
    out.insert(
        "larger".to_string(),
        json!(t.by_area[crate::triangle_sizes::AREA_BOUNDS_PX.len()]),
    );
    out.insert("covered_px".to_string(), json!(t.covered_px.round()));
    let levels: Map<String, Value> = (t.by_level.iter())
        .map(|(level, (tiles, triangles))| (level.to_string(), json!([tiles, triangles])))
        .collect();
    out.insert("levels".to_string(), Value::Object(levels));
    Value::Object(out)
}

/// What each layer's sections cost so far, by layer id.
fn layers(times: &[(String, LayerTime)]) -> Value {
    let mut out = Map::new();
    for (id, t) in times {
        out.insert(
            id.clone(),
            json!({
                "sections": t.sections,
                "empty": t.empty,
                "bytes": t.bytes,
                "prepare_seconds": round(t.prepare_seconds),
                "sources_seconds": round(t.sources_seconds),
                "run_seconds": round(t.run_seconds),
                "longest_seconds": round(t.longest_seconds),
            }),
        );
    }
    Value::Object(out)
}

/// One second's line from its sample, without the parts the writing
/// thread adds (the process and the layers).
pub fn second_line(s: &Sample) -> Value {
    let m = &s.matter;
    let span = s.span_seconds.max(1e-9);
    let draws = s.draw_cpu_ms.len();
    json!({
        "kind": "second",
        "t": round(s.seconds),
        "span": round(s.span_seconds),
        "fps": round(draws as f64 / span),
        "draws": draws,
        "ticks": s.ticks,
        "flying": round(f64::from(s.flying_ticks) / f64::from(s.ticks.max(1))),
        "stalls": s.draw_gap_ms.iter().filter(|g| **g >= STALL_MS).count(),
        "draw_gap_ms": spread(&s.draw_gap_ms),
        "tick_ms": spread(&s.tick_ms),
        "matter_ms": spread(&s.matter_ms),
        "draw_cpu_ms": spread(&s.draw_cpu_ms),
        "gpu_ms": spread(&s.gpu_ms),
        "gpu_scopes": s.gpu_scopes.to_json(),
        "display_wait_ms": spread(&s.display_wait_ms),
        "phases_ms": phases(&s.phases),
        "tile_triangles": triangle_sizes(&s.triangle_sizes),
        "scene": {
            "triangles": m.triangles_drawn,
            "meshes": m.meshes_drawn,
            "volumes": m.volumes_drawn,
            "sprites": m.sprites_drawn,
            "lights": m.lights_active,
            "size": [s.size.0, s.size.1],
            "occluded": s.occluded,
        },
        "world": {
            "cells_selected": m.cells_selected,
            "cells_ready": m.cells_ready,
            "cells_pending": m.cells_pending,
            "meshes_held": s.meshes_held,
            "extracting": s.extracting,
            "unsettled": s.unsettled,
            "detail_factor": round(s.detail_factor),
            "held_bytes": s.held_bytes,
            "budget_bytes": s.budget_bytes,
            "tiles_held": s.tiles_held,
            "evicted": {
                "tiles_compacted": s.evicted.compacted,
                "tiles": s.evicted.tiles,
                "cells": s.evicted.cells,
                "meshes": s.evicted.meshes,
            },
            "sheet_tiles": m.sheets.arrived,
            "sheet_tiles_failed": m.sheets.failed,
            "sheet_tiles_ended": m.layers_ended,
            "sheet_bytes": m.sheets.bytes,
            "gas_tiles": m.gas.arrived,
            "gas_tiles_failed": m.gas.failed,
            "gas_bytes": m.gas.bytes,
        },
        "stream": {
            "requests": m.requests,
            "bytes": m.bytes_fetched,
            "from_storage": m.sections_from_storage,
            "from_cache": m.sections_cached,
            "streamed": m.sections_streamed,
            "last_round_trip_seconds": m.last_round_trip,
        },
        "compute": {
            "computed": m.sections_computed,
            "module_runs": m.module_runs,
            "waiting": s.compute_waiting,
            "budget": s.compute_budget,
        },
        "uploads": {
            "queued": m.uploads_queued,
            "queued_bytes": m.uploads_queued_bytes,
            "offered": m.uploads_offered,
            "sent": m.uploads_sent,
            "already_stored": m.uploads_already_stored,
            "refused": m.uploads_refused,
            "dropped": m.uploads_dropped_full + m.uploads_dropped_build,
            "retried": m.uploads_retried,
            "link_requests": m.link_requests,
            "link_holds": m.upload_link_holds,
        },
        "camera": {
            "frame": s.camera_frame,
            "position_m": s.camera_position,
            "speed_m_s": s.camera_speed,
        },
    })
}

/// The writing thread's state: what the summary is made from.
struct Writer {
    worker: Arc<WorkerStats>,
    seconds: f64,
    draws: u64,
    stalls: u64,
    slow_flying_seconds: u64,
    flying_seconds: u64,
    most_triangles: usize,
    most_memory: u64,
    last_cpu: Option<f64>,
    last_layers: Vec<(String, LayerTime)>,
    last_build: String,
    tick: StepTimes,
    matter: StepTimes,
    draw_cpu: StepTimes,
    gpu: StepTimes,
    display_wait: StepTimes,
    draw_gap: StepTimes,
    last: Option<Sample>,
}

/// Under this many frames a second while flying, a second counts as slow
/// in the summary.
const SLOW_FPS: f64 = 30.0;

impl Writer {
    fn new(worker: Arc<WorkerStats>) -> Writer {
        Writer {
            worker,
            seconds: 0.0,
            draws: 0,
            stalls: 0,
            slow_flying_seconds: 0,
            flying_seconds: 0,
            most_triangles: 0,
            most_memory: 0,
            last_cpu: None,
            last_layers: Vec::new(),
            last_build: String::new(),
            tick: StepTimes::new(),
            matter: StepTimes::new(),
            draw_cpu: StepTimes::new(),
            gpu: StepTimes::new(),
            display_wait: StepTimes::new(),
            draw_gap: StepTimes::new(),
            last: None,
        }
    }

    /// The line of one second, with the process and the layers added.
    fn second(&mut self, s: &Sample) -> Value {
        let mut line = second_line(s);
        let usage = process::usage();
        let cores = match (usage.cpu_seconds, self.last_cpu) {
            (Some(now), Some(last)) => Some((now - last) / s.span_seconds.max(1e-9)),
            _ => None,
        };
        self.last_cpu = usage.cpu_seconds;
        self.most_memory = self.most_memory.max(usage.memory_bytes.unwrap_or(0));
        let mut extra = json!({
            "process": {
                "memory_bytes": usage.memory_bytes,
                "cpu_seconds": usage.cpu_seconds.map(round),
                "cpu_cores": cores.map(round),
                "page_faults": usage.page_faults,
                "committed_bytes": usage.committed_bytes,
                "discard_waiting": crate::discard::waiting(),
            },
            "system": {
                "memory_bytes": usage.system_memory.map(|m| m.0),
                "memory_available_bytes": usage.system_memory.map(|m| m.1),
            },
        });
        if let (Some(o), Some(m)) = (extra.as_object_mut(), &s.memory_report) {
            o.insert("memory_report".to_string(), m.clone());
        }
        // The build, when it is first known and when it changes.
        if s.build != self.last_build {
            if let Some(o) = extra.as_object_mut() {
                o.insert("build".to_string(), json!(s.build));
            }
            self.last_build = s.build.clone();
        }
        // The layers' running totals, only when they moved.
        let now = self.worker.layer_times();
        if now != self.last_layers {
            if let Some(o) = extra.as_object_mut() {
                o.insert("layers".to_string(), layers(&now));
            }
            self.last_layers = now;
        }
        merge(&mut line, extra);

        self.seconds = s.seconds;
        self.draws += s.draw_cpu_ms.len() as u64;
        self.stalls += s.draw_gap_ms.iter().filter(|g| **g >= STALL_MS).count() as u64;
        let flying = s.flying_ticks * 2 >= s.ticks.max(1);
        if flying {
            self.flying_seconds += 1;
            let fps = s.draw_cpu_ms.len() as f64 / s.span_seconds.max(1e-9);
            self.slow_flying_seconds += u64::from(fps < SLOW_FPS);
        }
        self.most_triangles = self.most_triangles.max(s.matter.triangles_drawn);
        for (all, new) in [
            (&mut self.tick, &s.tick_ms),
            (&mut self.matter, &s.matter_ms),
            (&mut self.draw_cpu, &s.draw_cpu_ms),
            (&mut self.gpu, &s.gpu_ms),
            (&mut self.display_wait, &s.display_wait_ms),
            (&mut self.draw_gap, &s.draw_gap_ms),
        ] {
            for ms in new {
                all.record(*ms);
            }
        }
        self.last = Some(s.clone());
        line
    }

    /// The whole flight.
    fn summary(&self) -> Value {
        let whole = |t: &StepTimes| match (t.percentile(50.0), t.max()) {
            (Some(p50), Some(max)) => json!({
                "n": t.count(),
                "p50": round(p50),
                "p95": t.percentile(95.0).map(round),
                "p99": t.percentile(99.0).map(round),
                "max": round(max),
            }),
            _ => Value::Null,
        };
        let m = self.last.as_ref().map(|s| s.matter).unwrap_or_default();
        json!({
            "kind": "summary",
            "seconds": round(self.seconds),
            "draws": self.draws,
            "flying_seconds": self.flying_seconds,
            "slow_flying_seconds": self.slow_flying_seconds,
            "slow_fps": SLOW_FPS,
            "stalls": self.stalls,
            "most_triangles": self.most_triangles,
            "most_memory_bytes": self.most_memory,
            "cpu_seconds": self.last_cpu.map(round),
            "tick_ms": whole(&self.tick),
            "matter_ms": whole(&self.matter),
            "draw_cpu_ms": whole(&self.draw_cpu),
            "gpu_ms": whole(&self.gpu),
            "gpu_scopes": self.last.as_ref().map(|s| s.gpu_scopes.to_json()),
            "display_wait_ms": whole(&self.display_wait),
            "draw_gap_ms": whole(&self.draw_gap),
            "computed": m.sections_computed,
            "from_storage": m.sections_from_storage,
            "from_cache": m.sections_cached,
            "uploads_sent": m.uploads_sent,
            "uploads_queued": m.uploads_queued,
            "layers": layers(&self.worker.layer_times()),
        })
    }
}

/// What the system says this process uses. Each value is `None` where
/// the system gave no answer.
pub mod process {
    /// Memory and CPU time of this process now.
    #[derive(Copy, Clone, Debug, Default, PartialEq)]
    pub struct Usage {
        /// Bytes of memory the system counts against the process.
        pub memory_bytes: Option<u64>,
        /// CPU seconds used since it started, every thread together.
        pub cpu_seconds: Option<f64>,
        /// Page faults since it started: every fault on Windows, the
        /// faults that read from disk elsewhere.
        pub page_faults: Option<u64>,
        /// Bytes of physical memory the system has, and has available
        /// now.
        pub system_memory: Option<(u64, u64)>,
        /// Bytes the process has committed, in memory or paged out
        /// (Windows only).
        pub committed_bytes: Option<u64>,
    }

    /// Asks the system.
    pub fn usage() -> Usage {
        imp::usage()
    }

    /// Bytes of physical memory the system has, and has available now,
    /// or `None` where the system gave no answer.
    pub fn system_memory() -> Option<(u64, u64)> {
        imp::system_memory()
    }

    #[cfg(windows)]
    mod imp {
        use super::Usage;

        /// `PROCESS_MEMORY_COUNTERS`.
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
            fn GetProcessTimes(
                process: isize,
                creation: *mut u64,
                exit: *mut u64,
                kernel: *mut u64,
                user: *mut u64,
            ) -> i32;
            fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        }

        /// `MEMORYSTATUSEX`.
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatus {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }

        pub fn usage() -> Usage {
            let mut counters = Counters::default();
            let size = std::mem::size_of::<Counters>() as u32;
            counters.cb = size;
            let (mut creation, mut exit, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
            // SAFETY: the pseudo handle of this process is always valid;
            // each pointer is to a live value of the size the call fills
            // (a `FILETIME` is 8 bytes, read here as one `u64`).
            let (memory, times) = unsafe {
                let process = GetCurrentProcess();
                (
                    K32GetProcessMemoryInfo(process, &mut counters, size) != 0,
                    GetProcessTimes(process, &mut creation, &mut exit, &mut kernel, &mut user) != 0,
                )
            };
            Usage {
                memory_bytes: memory.then_some(counters.working_set_size as u64),
                // 100 nanosecond units.
                cpu_seconds: times.then(|| (kernel + user) as f64 / 1e7),
                page_faults: memory.then_some(u64::from(counters.page_fault_count)),
                system_memory: system_memory(),
                committed_bytes: memory.then_some(counters.pagefile_usage as u64),
            }
        }

        pub fn system_memory() -> Option<(u64, u64)> {
            let mut status = MemoryStatus {
                length: std::mem::size_of::<MemoryStatus>() as u32,
                ..MemoryStatus::default()
            };
            // SAFETY: the pointer is to a live `MEMORYSTATUSEX` with its
            // length set, which the call fills.
            let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
            ok.then_some((status.total_phys, status.avail_phys))
        }
    }

    #[cfg(unix)]
    mod imp {
        use super::Usage;

        extern "C" {
            fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
        }

        /// CPU seconds from `getrusage`: user and system time, each a
        /// seconds field and a microseconds field whose low 32 bits hold
        /// the value on every 64-bit Unix.
        fn cpu_seconds_and_faults() -> Option<(f64, u64)> {
            let mut r = [0i64; 18];
            // SAFETY: `struct rusage` is 144 bytes of 8-byte fields on
            // 64-bit Unix systems, which the array covers; `who` 0 is this
            // process.
            if unsafe { getrusage(0, &mut r) } != 0 {
                return None;
            }
            let micros = |x: i64| f64::from(x as i32) / 1e6;
            // After the two times: the largest resident size, three
            // unused sizes, the minor faults, then the major faults.
            Some((
                r[0] as f64 + micros(r[1]) + r[2] as f64 + micros(r[3]),
                r[9].max(0) as u64,
            ))
        }

        #[cfg(target_vendor = "apple")]
        fn memory_bytes() -> Option<u64> {
            /// `struct rusage_info_v0`.
            #[repr(C)]
            #[derive(Default)]
            struct Info {
                uuid: [u8; 16],
                user_time: u64,
                system_time: u64,
                pkg_idle_wkups: u64,
                interrupt_wkups: u64,
                pageins: u64,
                wired_size: u64,
                resident_size: u64,
                phys_footprint: u64,
                proc_start_abstime: u64,
                proc_exit_abstime: u64,
            }
            extern "C" {
                fn getpid() -> i32;
                fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut Info) -> i32;
            }
            let mut info = Info::default();
            // SAFETY: flavor 0 fills exactly a `rusage_info_v0`, which
            // `Info` lays out field for field.
            let ok = unsafe { proc_pid_rusage(getpid(), 0, &mut info) } == 0;
            ok.then_some(info.phys_footprint)
        }

        #[cfg(not(target_vendor = "apple"))]
        fn memory_bytes() -> Option<u64> {
            // Resident pages, the second field, in 4096 byte pages.
            let text = std::fs::read_to_string("/proc/self/statm").ok()?;
            let pages: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
            Some(pages * 4096)
        }

        pub fn usage() -> Usage {
            let times = cpu_seconds_and_faults();
            Usage {
                memory_bytes: memory_bytes(),
                cpu_seconds: times.map(|t| t.0),
                page_faults: times.map(|t| t.1),
                system_memory: system_memory(),
                committed_bytes: None,
            }
        }

        /// From `/proc/meminfo`: `MemTotal` and `MemAvailable`, kilobytes.
        #[cfg(not(target_vendor = "apple"))]
        pub fn system_memory() -> Option<(u64, u64)> {
            let text = std::fs::read_to_string("/proc/meminfo").ok()?;
            let field = |name: &str| -> Option<u64> {
                let line = text.lines().find(|l| l.starts_with(name))?;
                let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
                Some(kb * 1024)
            };
            Some((field("MemTotal:")?, field("MemAvailable:")?))
        }

        /// The physical memory from `hw.memsize`, and as available the
        /// pages the kernel counts free, inactive, or purgeable, which it
        /// gives to whoever asks.
        #[cfg(target_vendor = "apple")]
        pub fn system_memory() -> Option<(u64, u64)> {
            extern "C" {
                fn sysctlbyname(
                    name: *const u8,
                    old: *mut u64,
                    old_len: *mut usize,
                    new: *const u8,
                    new_len: usize,
                ) -> i32;
                fn mach_host_self() -> u32;
                fn host_statistics64(
                    host: u32,
                    flavor: i32,
                    info: *mut u32,
                    count: *mut u32,
                ) -> i32;
            }
            let read = |name: &[u8]| -> Option<u64> {
                let mut value = 0u64;
                let mut len = std::mem::size_of::<u64>();
                // SAFETY: the name ends in a zero byte, and the value and
                // its length are live and 8 bytes, the most either name
                // gives.
                let ok = unsafe {
                    sysctlbyname(name.as_ptr(), &mut value, &mut len, std::ptr::null(), 0)
                } == 0;
                ok.then_some(value)
            };
            let total = read(b"hw.memsize\0")?;
            let page = read(b"hw.pagesize\0")?;
            // `vm_statistics64` as 32-bit words: its first four fields are
            // the free, active, inactive, and wired page counts, and the
            // purgeable count is the word after the nine 64-bit counters that
            // follow them.
            const HOST_VM_INFO64: i32 = 4;
            let mut words = [0u32; 64];
            let mut count = 38u32;
            // SAFETY: the buffer is longer than the `count` words asked
            // for, and the call writes at most that many.
            let ok = unsafe {
                host_statistics64(
                    mach_host_self(),
                    HOST_VM_INFO64,
                    words.as_mut_ptr(),
                    &mut count,
                )
            } == 0;
            if !ok {
                return None;
            }
            let (free, inactive, purgeable) = (words[0], words[2], words[22]);
            let pages = u64::from(free) + u64::from(inactive) + u64::from(purgeable);
            Some((total, (pages * page).min(total)))
        }
    }

    #[cfg(not(any(windows, unix)))]
    mod imp {
        pub fn usage() -> super::Usage {
            super::Usage::default()
        }

        pub fn system_memory() -> Option<(u64, u64)> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_is_named_by_its_start() {
        // 2026-12-04 19:39:21.099 UTC.
        assert_eq!(file_name(1_796_413_161_099), "flight-20261204-193921.jsonl");
    }

    #[test]
    fn a_spread_has_its_count_and_percentiles() {
        assert_eq!(spread(&[]), Value::Null);
        let s = spread(&[4.0, 1.0, 2.0, 3.0]);
        assert_eq!(s["n"], 4);
        assert_eq!(s["p50"], 2.0);
        assert_eq!(s["max"], 4.0);
    }

    #[test]
    fn the_system_answers_for_this_process() {
        let u = process::usage();
        assert!(u.memory_bytes.is_some_and(|b| b > 1 << 20));
        assert!(u.cpu_seconds.is_some_and(|s| s >= 0.0));
        let (total, available) = process::system_memory().expect("the system's memory");
        assert!(total > 1 << 30 && available > 0 && available <= total);
    }

    #[test]
    fn a_report_writes_a_header_its_seconds_and_a_summary() {
        let dir = std::env::temp_dir().join(format!("gx-flight-report-{}", std::process::id()));
        let worker = WorkerStats::new();
        worker.layer_computed("a", [0.1, 0.2, 0.3], 100, false);
        let mut tick = StepTimes::new();
        let empty = StepTimes::new();
        let path = {
            let mut report = FlightReport::start(
                &dir,
                1_796_413_161_099,
                json!({ "version": "test" }),
                Arc::clone(&worker),
            )
            .expect("the report starts");
            report.note(json!({ "adapter": "none" }));
            let now = Instant::now();
            for second in 1..=2u64 {
                tick.record(5.0);
                tick.record(7.0);
                report.tick(true);
                report.tick(false);
                report.drawn(now);
                report.drawn(now + std::time::Duration::from_millis(250));
                let timers = Timers {
                    tick: &tick,
                    matter: &empty,
                    draw_cpu: &tick,
                    gpu: &empty,
                    display_wait: &empty,
                };
                let at = now + std::time::Duration::from_secs(second);
                assert!(report.due(at));
                report.sample(at, &timers, Sample::default());
            }
            report.path().to_path_buf()
        };
        let text = std::fs::read_to_string(&path).expect("the report was written");
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("a line of JSON"))
            .collect();
        let kinds: Vec<&str> = lines.iter().filter_map(|l| l["kind"].as_str()).collect();
        assert_eq!(kinds, ["header", "note", "second", "second", "summary"]);
        assert_eq!(lines[0]["version"], "test");
        // Each second carries only its own two ticks.
        assert_eq!(lines[2]["tick_ms"]["n"], 2);
        assert_eq!(lines[3]["tick_ms"]["n"], 2);
        assert_eq!(lines[3]["tick_ms"]["max"], 7.0);
        // Two frames over a second measured from just after the start.
        let fps = lines[2]["fps"].as_f64().expect("the frame rate");
        assert!((fps - 2.0).abs() < 0.05, "{fps} fps");
        assert_eq!(lines[2]["flying"], 0.5);
        assert_eq!(lines[2]["stalls"], 1);
        // The layers are written when they change, and in the summary.
        assert_eq!(lines[2]["layers"]["a"]["sections"], 1);
        assert!(lines[3].get("layers").is_none());
        assert_eq!(lines[4]["layers"]["a"]["run_seconds"], 0.3);
        assert_eq!(lines[4]["draws"], 4);
        assert_eq!(lines[4]["tick_ms"]["n"], 4);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
