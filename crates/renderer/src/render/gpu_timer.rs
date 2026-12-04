//! How long the GPU takes per frame: a timestamp at the start of the
//! frame's first pass and at the end of its last, read back a few frames
//! later without waiting (`README.md`, the overlay).
//!
//! The frame's first render pass writes the start timestamp as it begins
//! and its last writes the end timestamp as it ends ([`GpuTimer::start`],
//! [`GpuTimer::finish`]). Empty passes made only to hold the timestamps
//! read 0 on Metal, so the timestamps ride on passes that draw. The two
//! values are resolved into a buffer and copied into one of [`SLOTS`] readback
//! buffers; a frame whose every slot is still in flight is not timed. On a
//! device without [`wgpu::Features::TIMESTAMP_QUERY`] nothing is recorded
//! and [`GpuTimer::p95_ms`] stays `None`.

use std::sync::{Arc, Mutex};

use crate::clock::{StepTimes, OVERLAY_STEPS};

/// Readback buffers in flight at most: frames past this many un-read ones
/// are not timed.
const SLOTS: usize = 4;

/// Bytes of the two timestamps.
const BYTES: u64 = 2 * std::mem::size_of::<u64>() as u64;

/// One readback: the start and end timestamps, or `None` when the map
/// failed.
type Read = Option<(u64, u64)>;

/// Per-frame GPU time, milliseconds (module docs).
pub struct GpuTimer {
    inner: Option<Inner>,
    times: StepTimes,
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
}

struct Slot {
    buffer: wgpu::Buffer,
    /// `true` from the copy until the read value is taken.
    busy: bool,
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
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame gpu time resolve"),
                    size: BYTES,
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
                        result: Arc::new(Mutex::new(None)),
                    })
                    .collect(),
                period_ns: f64::from(queue.get_timestamp_period()),
                current: None,
            });
        GpuTimer {
            inner,
            times: StepTimes::new(),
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
            if let Some((start, end)) = read {
                // A reset or wrapped counter gives end before start: skip.
                if end > start {
                    let ms = (end - start) as f64 * inner.period_ns / 1e6;
                    self.times.record(ms);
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
        }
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
        encoder.resolve_query_set(&inner.queries, 0..2, &inner.resolve, 0);
        encoder.copy_buffer_to_buffer(&inner.resolve, 0, &inner.slots[i].buffer, 0, BYTES);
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
        slot.buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let mut value = None;
            if r.is_ok() {
                if let Ok(data) = buffer.get_mapped_range(..) {
                    let word =
                        |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().expect("8 bytes"));
                    value = Some((word(0), word(8)));
                }
                buffer.unmap();
            }
            *result.lock().expect("gpu timer") = Some(value);
        });
    }

    /// 95th percentile of the latest frames' GPU time, milliseconds, or
    /// `None` before the first read or on a device that cannot time.
    pub fn p95_ms(&self) -> Option<f64> {
        self.times.recent_percentile(OVERLAY_STEPS, 95.0)
    }
}
