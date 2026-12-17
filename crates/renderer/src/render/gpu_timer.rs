//! How long the GPU takes per frame: a timestamp at the start of the
//! frame's first pass and at the end of its last, read back a few frames
//! later without waiting (`README.md`, the overlay).
//!
//! The frame's first render pass writes the start timestamp as it begins
//! and its last writes the end timestamp as it ends ([`GpuTimer::start`],
//! [`GpuTimer::finish`]). Empty passes made only to hold the timestamps
//! read 0 on Metal, so the timestamps ride on passes that draw. The two
//! values are resolved into a buffer and copied into one of [`SLOTS`] readback
//! buffers; a frame whose every slot is still in flight is not timed. Where
//! the end timestamp reaches the readback a frame late, it is paired with
//! the frame it belongs to ([`frame_ticks`]). On a
//! device without [`wgpu::Features::TIMESTAMP_QUERY`] nothing is recorded
//! and [`GpuTimer::p95_ms`] stays `None`.
//!
//! Besides the whole frame, the timer measures the passes `rendering.md`
//! section 9 adds, for the budget of section 5.2 ([`Scope`]): each pass of
//! a scope writes a timestamp as it begins and as it ends, into queries of
//! its own (at most [`PASSES`] passes per scope and frame; a frame with
//! more is not timed for that scope), and the scope's time in a frame is
//! the sum of its passes'. No query is written twice in a frame, and only
//! the queries written are resolved. A scope none of whose passes ran in a
//! frame counts as 0 for that frame ([`GpuTimer::scope`]).

use std::cell::Cell;
use std::sync::{Arc, Mutex};

use crate::clock::{StepTimes, OVERLAY_STEPS};

/// Readback buffers in flight at most: frames past this many un-read ones
/// are not timed.
const SLOTS: usize = 4;

/// The parts of a frame timed on their own (module docs): what
/// `rendering.md` section 9 adds, and the surface pass that holds the rest
/// of it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    /// The surface pass, from the frame's start: surfaces and sheets lit,
    /// with `V`, `T_l`, and `E_g` of section 9 items 3 and 4 inside its
    /// shaders. Timed whole: what those terms add cannot be told apart
    /// from the rest of the pass by timestamps.
    Surface,
    /// The gas pass's rebuilds before the surface pass: the optical depth
    /// table, the clearance map, and the surface lookup
    /// (`render::gas_pass`). Runs only in frames where one is stale.
    GasLookups,
    /// The shares of the lights' discs for the volumes' grids
    /// (`render::volume_light`). Runs only when a frame's grid is made.
    VolumeLight,
    /// The gas pass itself: the lattice, the composite, and the lines
    /// marched pixel by pixel (`render::gas_pass`).
    Gas,
}

/// Every [`Scope`], in the order of their timestamps.
pub const SCOPES: [Scope; 4] = [
    Scope::Surface,
    Scope::GasLookups,
    Scope::VolumeLight,
    Scope::Gas,
];

impl Scope {
    fn index(self) -> usize {
        match self {
            Scope::Surface => 0,
            Scope::GasLookups => 1,
            Scope::VolumeLight => 2,
            Scope::Gas => 3,
        }
    }

    /// The scope's name in `--stats-json` and the flight report.
    pub fn name(self) -> &'static str {
        match self {
            Scope::Surface => "surface",
            Scope::GasLookups => "gas_lookups",
            Scope::VolumeLight => "volume_light",
            Scope::Gas => "gas",
        }
    }

    /// The scope's first query index: its passes' begin and end
    /// timestamps follow in pairs.
    fn first_query(self) -> u32 {
        2 + 2 * PASSES * self.index() as u32
    }
}

/// The most passes of one scope timed in a frame.
pub const PASSES: u32 = 16;

/// Timestamp queries: the frame's two and [`PASSES`] pairs per scope.
const QUERIES: u32 = 2 + 2 * PASSES * SCOPES.len() as u32;

/// Bytes of one timestamp.
const STAMP: u64 = std::mem::size_of::<u64>() as u64;

/// Bytes of every timestamp in a readback buffer, laid out as the queries.
const BYTES: u64 = QUERIES as u64 * STAMP;

/// Where a resolve may write: offsets in the resolve buffer are multiples
/// of this (WebGPU's query resolve alignment).
const RESOLVE_ALIGN: u64 = 256;

/// Bytes of the resolve buffer: the frame's two timestamps, then each
/// scope's at an aligned offset.
const RESOLVE_BYTES: u64 = RESOLVE_ALIGN * (1 + SCOPES.len() as u64);

/// A scope's pass count in a frame past [`PASSES`]: not timed then.
const OVERFLOW: u32 = u32::MAX;

/// One readback: every timestamp, laid out as the queries, and each
/// scope's pass count in the frame, or `None` when the map failed.
type Read = Option<(Vec<u64>, [u32; SCOPES.len()])>;

/// Per-frame GPU time, milliseconds (module docs).
pub struct GpuTimer {
    inner: Option<Inner>,
    times: StepTimes,
    /// Per scope, the GPU time of the frames it ran in, milliseconds.
    scope_times: [StepTimes; SCOPES.len()],
    /// Per scope, the sum of [`GpuTimer::scope_times`], milliseconds.
    scope_sums: [f64; SCOPES.len()],
    /// Frames whose scope timestamps were read.
    scope_frames: u64,
}

struct Inner {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<Slot>,
    /// Nanoseconds per timestamp tick.
    period_ns: f64,
    /// The slot this frame writes, between [`GpuTimer::begin`] and
    /// [`GpuTimer::submitted`].
    current: Option<usize>,
    /// The start timestamp of the timed frame read before this one
    /// ([`frame_ticks`]).
    last_start: Option<u64>,
    /// Each scope's passes timed in this frame so far.
    written: [Cell<u32>; SCOPES.len()],
}

/// The longest a frame is taken to last, in timestamp ticks of at least a
/// nanosecond: a pairing further apart than this is not one frame.
const LONGEST_FRAME_TICKS: u64 = 10_000_000_000;

/// The GPU time, in timestamp ticks, that one readback of `start` and
/// `end` stands for, with `earlier` the start read from the timed frame
/// before it.
///
/// A readback normally holds its own frame's two timestamps, so the time
/// is `end - start`. On some systems (seen on Metal drawing to a window)
/// the end of the last pass is not in the query set yet when the frame
/// resolves it, so the readback holds this frame's start with the frame
/// before's end: then `end` lies between `earlier` and `start`, and the
/// time is `end - earlier`, the frame before's. Anything else (a reset or
/// wrapped counter, a first frame with no end yet) is `None`.
pub fn frame_ticks(start: u64, end: u64, earlier: Option<u64>) -> Option<u64> {
    let ticks = if end > start {
        end - start
    } else {
        let earlier = earlier?;
        if end > earlier && earlier < start {
            end - earlier
        } else {
            return None;
        }
    };
    (ticks < LONGEST_FRAME_TICKS).then_some(ticks)
}

struct Slot {
    buffer: wgpu::Buffer,
    /// `true` from the copy until the read value is taken.
    busy: bool,
    /// Each scope's passes in the frame copied into the buffer.
    written: [u32; SCOPES.len()],
    /// The two timestamps once read, or `Some(None)` when the read failed.
    result: Arc<Mutex<Option<Read>>>,
}

impl GpuTimer {
    /// A timer for `device`: off unless the device has timestamp queries.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuTimer {
        let inner = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| Inner {
                queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("frame gpu time"),
                    ty: wgpu::QueryType::Timestamp,
                    count: QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame gpu time resolve"),
                    size: RESOLVE_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                slots: (0..SLOTS)
                    .map(|_| Slot {
                        buffer: device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("frame gpu time readback"),
                            size: BYTES,
                            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                            mapped_at_creation: false,
                        }),
                        busy: false,
                        written: [0; SCOPES.len()],
                        result: Arc::new(Mutex::new(None)),
                    })
                    .collect(),
                period_ns: f64::from(queue.get_timestamp_period()),
                current: None,
                last_start: None,
                written: std::array::from_fn(|_| Cell::new(0)),
            });
        GpuTimer {
            inner,
            times: StepTimes::new(),
            scope_times: std::array::from_fn(|_| StepTimes::new()),
            scope_sums: [0.0; SCOPES.len()],
            scope_frames: 0,
        }
    }

    /// Whether the device can time frames.
    pub fn supported(&self) -> bool {
        self.inner.is_some()
    }

    /// Takes every finished readback into the recorded times. Call after
    /// the device was polled.
    pub fn collect(&mut self) {
        let Some(inner) = self.inner.as_mut() else {
            return;
        };
        for slot in &mut inner.slots {
            let Some(read) = slot.result.lock().expect("gpu timer").take() else {
                continue;
            };
            slot.busy = false;
            let Some((stamps, written)) = read else {
                continue;
            };
            let (start, end) = (stamps[0], stamps[1]);
            let earlier = inner.last_start.replace(start);
            match frame_ticks(start, end, earlier) {
                Some(ticks) => self.times.record(ticks as f64 * inner.period_ns / 1e6),
                None => tracing::debug!(start, end, "a frame's gpu time was not usable"),
            }
            self.scope_frames += 1;
            for scope in SCOPES {
                let i = scope.index();
                let passes = written[i];
                if passes == 0 || passes == OVERFLOW {
                    continue;
                }
                let first = scope.first_query() as usize;
                let ticks = (0..passes as usize).try_fold(0u64, |sum, k| {
                    let (a, b) = (stamps[first + 2 * k], stamps[first + 2 * k + 1]);
                    (b >= a).then(|| sum + (b - a))
                });
                match ticks {
                    Some(t) if t < LONGEST_FRAME_TICKS => {
                        let ms = t as f64 * inner.period_ns / 1e6;
                        self.scope_times[i].record(ms);
                        self.scope_sums[i] += ms;
                    }
                    _ => tracing::debug!(scope = scope.name(), "a scope's gpu time was not usable"),
                }
            }
        }
    }

    /// Picks this frame's readback buffer: call once per frame before
    /// [`GpuTimer::start`] and [`GpuTimer::finish`]. A frame with every
    /// buffer still in flight is not timed.
    pub fn begin_frame(&mut self) {
        if let Some(inner) = self.inner.as_mut() {
            inner.current = inner.slots.iter().position(|s| !s.busy);
            for w in &inner.written {
                w.set(0);
            }
        }
    }

    /// The timestamp writes of the frame's first render pass when it is
    /// also the whole of [`Scope::Surface`]: the frame's start, and the
    /// scope's start and end (the scope starts with the frame).
    pub fn start_surface(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let inner = self.inner.as_ref()?;
        inner.current?;
        // The surface scope's start is the frame's start: query 0 is
        // copied to it when read back ([`GpuTimer::submitted`]).
        let first = Scope::Surface.first_query();
        inner.written[Scope::Surface.index()].set(1);
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &inner.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(first + 1),
        })
    }

    /// The timestamp writes of a compute pass of `scope`: its own begin
    /// and end (module docs), or `None` past [`PASSES`] passes.
    pub fn scope_compute(&self, scope: Scope) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (inner, beginning, end) = self.scope_writes(scope)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &inner.queries,
            beginning_of_pass_write_index: Some(beginning),
            end_of_pass_write_index: Some(end),
        })
    }

    /// The timestamp writes of a render pass of `scope`, as
    /// [`GpuTimer::scope_compute`].
    pub fn scope_render(&self, scope: Scope) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (inner, beginning, end) = self.scope_writes(scope)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &inner.queries,
            beginning_of_pass_write_index: Some(beginning),
            end_of_pass_write_index: Some(end),
        })
    }

    fn scope_writes(&self, scope: Scope) -> Option<(&Inner, u32, u32)> {
        let inner = self.inner.as_ref()?;
        inner.current?;
        let written = &inner.written[scope.index()];
        let k = written.get();
        if k >= PASSES {
            written.set(OVERFLOW);
            return None;
        }
        written.set(k + 1);
        let at = scope.first_query() + 2 * k;
        Some((inner, at, at + 1))
    }

    /// The timestamp writes of the frame's first render pass: the start.
    pub fn start(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.writes(Some(0), None)
    }

    /// The timestamp writes of the frame's last render pass: the end.
    pub fn finish(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.writes(None, Some(1))
    }

    fn writes(
        &self,
        beginning: Option<u32>,
        end: Option<u32>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let inner = self.inner.as_ref()?;
        inner.current?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &inner.queries,
            beginning_of_pass_write_index: beginning,
            end_of_pass_write_index: end,
        })
    }

    /// Copies the frame's two timestamps to its readback buffer: call on
    /// the frame's encoder after the last pass.
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(inner) = self.inner.as_mut() else {
            return;
        };
        let Some(i) = inner.current else {
            return;
        };
        // Only the queries written in this frame are resolved, each
        // scope's at an aligned offset, then copied to where the readback
        // lays them out.
        let slot = &inner.slots[i].buffer;
        encoder.resolve_query_set(&inner.queries, 0..2, &inner.resolve, 0);
        encoder.copy_buffer_to_buffer(&inner.resolve, 0, slot, 0, 2 * STAMP);
        for scope in SCOPES {
            let passes = inner.written[scope.index()].get();
            if passes == 0 || passes == OVERFLOW {
                continue;
            }
            let first = scope.first_query();
            // The surface scope's start is query 0, resolved above.
            let from = if scope == Scope::Surface {
                first + 1
            } else {
                first
            };
            let to = first + 2 * passes;
            let at = RESOLVE_ALIGN * (1 + scope.index() as u64);
            encoder.resolve_query_set(&inner.queries, from..to, &inner.resolve, at);
            let bytes = u64::from(to - from) * STAMP;
            encoder.copy_buffer_to_buffer(&inner.resolve, at, slot, u64::from(from) * STAMP, bytes);
        }
        inner.slots[i].written = std::array::from_fn(|k| inner.written[k].get());
    }

    /// Starts reading this frame's timestamps back: call after the frame's
    /// encoder was submitted.
    pub fn submitted(&mut self) {
        let Some(inner) = self.inner.as_mut() else {
            return;
        };
        let Some(i) = inner.current.take() else {
            return;
        };
        let slot = &mut inner.slots[i];
        slot.busy = true;
        let result = Arc::clone(&slot.result);
        let buffer = slot.buffer.clone();
        let written = slot.written;
        slot.buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let mut value = None;
            if r.is_ok() {
                if let Ok(data) = buffer.get_mapped_range(..) {
                    let mut stamps: Vec<u64> = (data.as_chunks::<8>().0.iter())
                        .map(|w| u64::from_le_bytes(*w))
                        .collect();
                    // The surface scope starts with the frame (its start
                    // write is query 0).
                    stamps[Scope::Surface.first_query() as usize] = stamps[0];
                    value = Some((stamps, written));
                }
                buffer.unmap();
            }
            *result.lock().expect("gpu timer") = Some(value);
        });
    }

    /// Every timed frame's GPU time so far, milliseconds.
    pub fn times(&self) -> &StepTimes {
        &self.times
    }

    /// Forgets every time recorded: the frame's and the scopes'.
    pub fn reset_times(&mut self) {
        self.times = StepTimes::new();
        self.scope_times = std::array::from_fn(|_| StepTimes::new());
        self.scope_sums = [0.0; SCOPES.len()];
        self.scope_frames = 0;
    }

    /// Every time recorded so far, the frame's and each scope's.
    pub fn report(&self) -> GpuReport {
        GpuReport {
            timed: self.supported(),
            frames: self.times.count(),
            frame_p50_ms: self.times.percentile(50.0),
            frame_p95_ms: self.times.percentile(95.0),
            frame_max_ms: self.times.max(),
            scopes: SCOPES.map(|s| self.scope(s)),
        }
    }

    /// What `scope` took on the GPU over every frame read so far.
    pub fn scope(&self, scope: Scope) -> ScopeTimes {
        let i = scope.index();
        let t = &self.scope_times[i];
        ScopeTimes {
            frames: self.scope_frames,
            runs: t.count(),
            p50_ms: t.percentile(50.0),
            p95_ms: t.percentile(95.0),
            max_ms: t.max(),
            per_frame_ms: (self.scope_frames > 0)
                .then(|| self.scope_sums[i] / self.scope_frames as f64),
        }
    }

    /// The longest of the latest frames' GPU time, milliseconds, or `None`
    /// before the first read or on a device that cannot time.
    pub fn worst_ms(&self) -> Option<f64> {
        self.times.recent_percentile(OVERLAY_STEPS, 100.0)
    }

    /// 95th percentile of the latest frames' GPU time, milliseconds, or
    /// `None` before the first read or on a device that cannot time.
    pub fn p95_ms(&self) -> Option<f64> {
        self.times.recent_percentile(OVERLAY_STEPS, 95.0)
    }
}

/// What one [`Scope`] took on the GPU ([`GpuTimer::scope`]).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScopeTimes {
    /// Frames whose timestamps were read.
    pub frames: u64,
    /// Of those, the frames the scope ran in.
    pub runs: u64,
    /// Median over the frames it ran in, milliseconds.
    pub p50_ms: Option<f64>,
    /// 95th percentile over the frames it ran in, milliseconds.
    pub p95_ms: Option<f64>,
    /// The longest, milliseconds.
    pub max_ms: Option<f64>,
    /// Its whole time over every frame read, each frame it did not run in
    /// counted as 0: for a rebuild, its cost spread over the frames it
    /// serves.
    pub per_frame_ms: Option<f64>,
}

impl ScopeTimes {
    /// As a JSON object (milliseconds), for `--stats-json` and the flight
    /// report.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "runs": self.runs,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "per_frame_ms": self.per_frame_ms,
        })
    }
}

/// The GPU time of a run of frames ([`GpuTimer::report`]).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GpuReport {
    /// Whether the device can time the GPU at all; when not, every time is
    /// `None` and every count 0.
    pub timed: bool,
    /// Frames timed whole.
    pub frames: u64,
    /// Median GPU time of a whole frame, milliseconds.
    pub frame_p50_ms: Option<f64>,
    /// 95th percentile of a whole frame, milliseconds.
    pub frame_p95_ms: Option<f64>,
    /// The longest whole frame, milliseconds.
    pub frame_max_ms: Option<f64>,
    /// Each [`Scope`]'s times, in the order of [`SCOPES`].
    pub scopes: [ScopeTimes; SCOPES.len()],
}

impl GpuReport {
    /// What `scope` took.
    pub fn scope(&self, scope: Scope) -> ScopeTimes {
        self.scopes[scope.index()]
    }

    /// The GPU time per frame of everything `rendering.md` section 9 adds
    /// that can be timed apart: the gas pass, its rebuilds, and the
    /// volumes' shares, each spread over every frame
    /// ([`ScopeTimes::per_frame_ms`]); `None` where not timed. The cost of
    /// `V`, `T_l`, and `E_g` inside the surface pass is not in it.
    pub fn added_per_frame_ms(&self) -> Option<f64> {
        [Scope::Gas, Scope::GasLookups, Scope::VolumeLight]
            .iter()
            .map(|s| self.scope(*s).per_frame_ms)
            .sum()
    }

    /// As a JSON object (milliseconds), for `--stats-json` and the flight
    /// report: the whole frame, the sum of section 9's scopes, and each
    /// scope keyed by [`Scope::name`].
    pub fn to_json(&self) -> serde_json::Value {
        let scopes: serde_json::Map<String, serde_json::Value> = (SCOPES.iter())
            .map(|s| (s.name().to_string(), self.scope(*s).to_json()))
            .collect();
        serde_json::json!({
            "timed": self.timed,
            "frames": self.frames,
            "frame_p50_ms": self.frame_p50_ms,
            "frame_p95_ms": self.frame_p95_ms,
            "frame_max_ms": self.frame_max_ms,
            "added_per_frame_ms": self.added_per_frame_ms(),
            "scopes": scopes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scope_has_queries_of_its_own_within_the_set() {
        let mut used = vec![false; QUERIES as usize];
        used[0] = true;
        used[1] = true;
        for scope in SCOPES {
            let first = scope.first_query();
            for q in first..first + 2 * PASSES {
                assert!(!used[q as usize], "{} query {q}", scope.name());
                used[q as usize] = true;
            }
        }
        assert!(used.iter().all(|u| *u));
        // WebGPU's limit on a query set, and each scope's resolved
        // timestamps fit its aligned part of the resolve buffer.
        const { assert!(QUERIES <= 4096) };
        assert!(u64::from(2 * PASSES) * STAMP <= RESOLVE_ALIGN);
    }

    #[test]
    fn the_added_time_sums_the_parts_of_gas_and_light() {
        let mut r = GpuReport::default();
        assert_eq!(r.added_per_frame_ms(), None);
        let per = |ms: f64| ScopeTimes {
            per_frame_ms: Some(ms),
            ..ScopeTimes::default()
        };
        r.scopes = [per(9.0), per(0.5), per(0.25), per(2.0)];
        // The surface pass is not in it.
        assert_eq!(r.added_per_frame_ms(), Some(2.75));
        let json = r.to_json();
        assert_eq!(json["added_per_frame_ms"], 2.75);
        assert_eq!(json["scopes"]["gas"]["per_frame_ms"], 2.0);
        assert_eq!(json["scopes"]["surface"]["per_frame_ms"], 9.0);
    }

    #[test]
    fn a_readback_is_paired_with_its_own_frame() {
        // Its own two timestamps.
        assert_eq!(frame_ticks(100, 130, None), Some(30));
        assert_eq!(frame_ticks(100, 130, Some(40)), Some(30));
        // The end of the frame before: that frame's time.
        assert_eq!(frame_ticks(200, 130, Some(100)), Some(30));
        // No end yet, no frame before, or a counter that went backwards.
        assert_eq!(frame_ticks(100, 0, None), None);
        assert_eq!(frame_ticks(100, 0, Some(50)), None);
        assert_eq!(frame_ticks(200, 130, None), None);
        assert_eq!(frame_ticks(200, 130, Some(150)), None);
        // Too far apart to be one frame.
        assert_eq!(frame_ticks(0, 20_000_000_000, None), None);
    }
}
