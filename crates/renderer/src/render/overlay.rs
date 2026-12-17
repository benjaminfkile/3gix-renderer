//! The debug overlay: what it says and where it sits.
//!
//! The overlay is drawn in the same render pass as the markers, in the top
//! left corner, with `wgpu_text` and the Hack typeface embedded through
//! `epaint_default_fonts` (see `docs/architecture.md` for why). This module
//! only formats the text so it can be tested without a GPU.
//!
//! Simulation time is shown as the wall-clock date and time in UTC
//! (universe seconds converted from the origin's wall-clock instant with
//! [`gx_core::clock::wall_ms`]), with its offset from now in seconds, or "now"
//! when the clock follows now (`space-model.md` section 7). One line gives
//! the light-travel time to the frame nearest the crosshair
//! (`space-model.md` section 6.4).

use crate::stream::FetcherStats;
use gx_core::units::Seconds;

/// Left and top margin of the overlay, pixels.
pub const MARGIN_PX: f32 = 8.0;

/// Text size, pixels.
pub const TEXT_PX: f32 = 16.0;

/// Text color, linear RGBA.
pub const TEXT_COLOR: [f32; 4] = [0.9, 0.92, 0.95, 1.0];

/// The matter pipeline values the overlay reports.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MatterStats {
    /// Cells in the latest selection.
    pub cells_selected: usize,
    /// Selected cells fetched and composited (or known empty).
    pub cells_ready: usize,
    /// Selected cells requested or waiting for the hub.
    pub cells_pending: usize,
    /// Meshes drawn this frame.
    pub meshes_drawn: usize,
    /// Triangles drawn this frame.
    pub triangles_drawn: usize,
    /// Volumes drawn this frame.
    pub volumes_drawn: usize,
    /// Far field point sprites drawn this frame.
    pub sprites_drawn: usize,
    /// Point lights in use.
    pub lights_active: usize,
    /// Cell requests finished this session.
    pub requests: u64,
    /// Cell requests that ended with decoded sections this session.
    pub cells_fetched: u64,
    /// Section bytes received for cells this session.
    pub bytes_fetched: u64,
    /// Time to complete the first cell request, seconds.
    pub first_round_trip: Option<f64>,
    /// Time to complete the latest cell request, seconds.
    pub last_round_trip: Option<f64>,
    /// Sections streamed from the edge.
    pub sections_streamed: u64,
    /// Sections read from storage through the CDN (`client-compute.md`
    /// section 2.4).
    pub sections_from_storage: u64,
    /// Layers of keys the corrections decided (section 2.7).
    pub corrections_applied: u64,
    /// Sections read from the local cache.
    pub sections_cached: u64,
    /// Sections computed here by the worker.
    pub sections_computed: u64,
    /// Module calls the worker made.
    pub module_runs: u64,
    /// Distinct modules the worker has loaded.
    pub modules_loaded: u64,
    /// Sections in the upload queue now, waiting or being sent.
    pub uploads_queued: u64,
    /// Bytes in the upload queue now.
    pub uploads_queued_bytes: u64,
    /// Sections put into the upload queue.
    pub uploads_offered: u64,
    /// Sections storage took (`200`).
    pub uploads_sent: u64,
    /// Sections the links route answered `stored`, never sent.
    pub uploads_already_stored: u64,
    /// Sections the links route refused (`400`, `403`, `409`).
    pub uploads_refused: u64,
    /// Sections dropped from a full queue.
    pub uploads_dropped_full: u64,
    /// Sections dropped because their build is no longer active.
    pub uploads_dropped_build: u64,
    /// Failed tries kept for a later try.
    pub uploads_retried: u64,
    /// Requests to the links route.
    pub link_requests: u64,
    /// Holds of the whole upload lane: links requests answered `429`.
    pub upload_link_holds: u64,
    /// Check tasks the hub handed this client (`client-compute.md`
    /// section 2.6).
    pub check_tasks_received: u64,
    /// Check tasks queued in the check lane.
    pub checks_queued: u64,
    /// Check reports the hub took (`match`, `disputed`, or `409`).
    pub checks_reported: u64,
    /// Checks whose recompute ran.
    pub checks_run: u64,
    /// Checks skipped (a full check lane, or not runnable here).
    pub checks_skipped: u64,
    /// Checks the hub answered `match`.
    pub checks_matched: u64,
    /// Checks the hub answered `disputed`.
    pub checks_disputed: u64,
    /// Check tasks finished without a report the hub took: not built,
    /// not computed, not reported, or out of time.
    pub checks_failed: u64,
    /// Directions requests sent.
    pub directions_requests: u64,
    /// Sheet tiles arrived, sheet tiles failed, and bytes of the sheets
    /// held (`rendering.md` section 7 item 9,
    /// [`crate::tiles::Surfaces::sheet_counts`]).
    pub sheets: crate::tiles::SheetCounts,
    /// Gas tiles arrived, gas tiles failed, and bytes of the gas tiles
    /// held ([`crate::tiles::Surfaces::gas_counts`]).
    pub gas: crate::tiles::GasCounts,
    /// Layers of surface keys answered `empty` because a coarser tile of
    /// the layer is flagged ENDS, never asked for (`rendering.md` section
    /// 7 item 16, [`crate::directions::DirectionStats::layers_ended`]).
    pub layers_ended: u64,
    /// 95th percentile of the frame thread's matter work per step over the
    /// latest steps, milliseconds (`rendering.md` section 4), or `None`
    /// before the first step.
    pub frame_step_p95_ms: Option<f64>,
    /// Bytes the allocator holds and bytes of surface tile geometry
    /// (the memory report, `docs/architecture.md`), or `None` where not
    /// measured.
    #[cfg(feature = "memory-report")]
    pub memory_bytes: Option<(u64, u64)>,
}

impl MatterStats {
    /// The fetch and worker values from a fetcher's counts, every other
    /// value zero.
    pub fn from_stats(s: FetcherStats) -> MatterStats {
        let t = s.tally;
        MatterStats {
            requests: t.requests,
            cells_fetched: t.bodies,
            bytes_fetched: t.bytes,
            first_round_trip: t.first_round_trip.map(|d| d.as_secs_f64()),
            last_round_trip: t.last_round_trip.map(|d| d.as_secs_f64()),
            sections_streamed: s.directions.sections_streamed,
            sections_cached: s.directions.sections_cached,
            sections_from_storage: s.directions.sections_from_storage,
            corrections_applied: s.directions.corrections_applied,
            sections_computed: s.worker.sections_computed,
            module_runs: s.worker.module_runs,
            modules_loaded: s.worker.modules_loaded,
            uploads_queued: s.worker.uploads_queued,
            uploads_queued_bytes: s.worker.uploads_queued_bytes,
            uploads_offered: s.worker.uploads_offered,
            uploads_sent: s.worker.uploads_sent,
            uploads_already_stored: s.worker.uploads_already_stored,
            uploads_refused: s.worker.uploads_refused,
            uploads_dropped_full: s.worker.uploads_dropped_full,
            uploads_dropped_build: s.worker.uploads_dropped_build,
            uploads_retried: s.worker.uploads_retried,
            link_requests: s.worker.link_requests,
            upload_link_holds: s.worker.upload_link_holds,
            check_tasks_received: s.worker.check_tasks_received,
            checks_queued: s.worker.checks_queued,
            checks_reported: s.worker.checks_reported,
            checks_run: s.worker.checks_run,
            checks_skipped: s.worker.checks_skipped,
            checks_matched: s.worker.checks_matched,
            checks_disputed: s.worker.checks_disputed,
            checks_failed: s.worker.checks_failed,
            directions_requests: s.directions.directions_requests,
            layers_ended: s.directions.layers_ended,
            ..MatterStats::default()
        }
    }
}

/// The values the overlay reports.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OverlayInfo {
    /// Simulation time, universe seconds.
    pub sim_time: Seconds,
    /// The origin's wall-clock instant, milliseconds: what the simulation
    /// time is shown from.
    pub origin_ms: i64,
    /// Simulation time minus now, seconds: 0 at now.
    pub offset_from_now: Seconds,
    /// `true` while the clock follows now.
    pub at_now: bool,
    /// Simulated seconds per wall-clock second, above 0.
    pub rate: f64,
    /// `true` while time runs backwards.
    pub rewinding: bool,
    /// `true` while the clock is paused.
    pub paused: bool,
    /// The frame nearest the crosshair and the light-travel time from it,
    /// seconds, or `None` when no frame is in front of the camera.
    pub crosshair: Option<(u64, f64)>,
    /// The frame the camera is parented to.
    pub camera_frame: u64,
    /// Distance from the camera to its frame origin, meters.
    pub camera_distance: f64,
    /// Flight speed, meters per second.
    pub camera_speed: f64,
    /// Number of frames in the registry.
    pub frame_count: usize,
    /// Rendered frames per second, or `None` when not measured (headless).
    pub fps: Option<f64>,
    /// The fixed exposure, stops, or `None` for the automatic exposure.
    pub exposure_fixed: Option<f64>,
    /// The matter pipeline.
    pub matter: MatterStats,
    /// GPU and recording time of the latest frames; nothing is shown
    /// before the first frame was recorded.
    pub frame_times: crate::render::gpu::FrameTimes,
}

impl OverlayInfo {
    /// The overlay lines, top to bottom.
    pub fn lines(&self) -> Vec<String> {
        let utc = format_utc(gx_core::clock::wall_ms(self.sim_time, self.origin_ms));
        let mut lines = vec![
            if self.at_now {
                format!("{utc}  now")
            } else {
                format!(
                    "{utc}  now {} s",
                    format_offset(self.offset_from_now.value())
                )
            },
            format!(
                "rate {}x{}{}",
                format_scale(self.rate),
                if self.rewinding { " backwards" } else { "" },
                if self.paused { " (paused)" } else { "" }
            ),
            match self.crosshair {
                Some((frame, seconds)) => {
                    format!("light time frame {frame} {} s", format_light_time(seconds))
                }
                None => "light time -".to_string(),
            },
            format!(
                "camera frame {}  |p| {:.4e} m  speed {:.3e} m/s",
                self.camera_frame, self.camera_distance, self.camera_speed,
            ),
            format!("frames {}", self.frame_count),
            match (self.fps, self.matter.frame_step_p95_ms) {
                (Some(fps), Some(step)) => format!("fps {fps:.1}  matter step p95 {step:.2} ms"),
                (Some(fps), None) => format!("fps {fps:.1}"),
                (None, Some(step)) => format!("fps -  matter step p95 {step:.2} ms"),
                (None, None) => "fps -".to_string(),
            },
        ];
        let t = &self.frame_times;
        if let Some(record) = t.record_p95_ms {
            lines.push(match (t.gpu_timed, t.gpu_p95_ms) {
                (true, Some(gpu)) => format!("gpu p95 {gpu:.2} ms  draw cpu p95 {record:.2} ms"),
                (true, None) => format!("gpu -  draw cpu p95 {record:.2} ms"),
                (false, _) => format!("gpu not timed  draw cpu p95 {record:.2} ms"),
            });
        }
        if let (Some(tick), Some(wait)) = (t.tick_p95_ms, t.display_wait_p95_ms) {
            lines.push(format!(
                "tick cpu p95 {tick:.2} ms  display wait p95 {wait:.2} ms"
            ));
        }
        lines.extend([match self.exposure_fixed {
            Some(stops) => format!("exposure fixed {}", format_stops(stops)),
            None => "exposure auto".to_string(),
        }]);
        let m = &self.matter;
        lines.push(format!(
            "cells selected {}  ready {}  pending {}",
            m.cells_selected, m.cells_ready, m.cells_pending
        ));
        lines.push(format!(
            "meshes {}  triangles {}  lights {}",
            m.meshes_drawn, m.triangles_drawn, m.lights_active
        ));
        lines.push(format!(
            "volumes {}  sprites {}",
            m.volumes_drawn, m.sprites_drawn
        ));
        let rtt = |t: Option<f64>| match t {
            Some(s) => format!("{s:.3} s"),
            None => "-".to_string(),
        };
        lines.push(format!(
            "cells done {}  with sections {}  {} B",
            m.requests, m.cells_fetched, m.bytes_fetched
        ));
        lines.push(format!(
            "rtt first {}  last {}",
            rtt(m.first_round_trip),
            rtt(m.last_round_trip)
        ));
        lines.push(format!(
            "sections streamed {} (cache {})  computed here {}",
            m.sections_streamed + m.sections_cached,
            m.sections_cached,
            m.sections_computed
        ));
        lines.push(format!(
            "uploads queued {}  modules loaded {}",
            m.uploads_queued, m.modules_loaded
        ));
        // Only once a sheet tile has come: a view without sheets shows the
        // same text as before.
        if m.sheets.arrived + m.sheets.failed + m.layers_ended > 0 {
            lines.push(format!(
                "sheet tiles {}  failed {}  ended {}  {:.1} MB",
                m.sheets.arrived,
                m.sheets.failed,
                m.layers_ended,
                m.sheets.bytes as f64 / 1e6
            ));
        }
        // Only once a gas tile has come, likewise.
        if m.gas.arrived + m.gas.failed > 0 {
            lines.push(format!(
                "gas tiles {}  failed {}  {:.1} MB",
                m.gas.arrived,
                m.gas.failed,
                m.gas.bytes as f64 / 1e6
            ));
        }
        #[cfg(feature = "memory-report")]
        if let Some((live, tiles)) = m.memory_bytes {
            lines.push(format!(
                "memory live {:.1} MB  tile geometry {:.1} MB",
                crate::memory::megabytes(live),
                crate::memory::megabytes(tiles)
            ));
        }
        lines
    }

    /// The overlay as one block of text.
    pub fn text(&self) -> String {
        self.lines().join("\n")
    }
}

/// A UTC time in milliseconds since the Unix epoch as
/// `YYYY-MM-DD HH:MM:SS.mmm UTC` on the proleptic Gregorian calendar.
pub fn format_utc(utc_ms: i64) -> String {
    let days = utc_ms.div_euclid(86_400_000);
    let ms = utc_ms.rem_euclid(86_400_000);
    // Days to a civil date (the algorithm of H. Hinnant's date library).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}.{:03} UTC",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// An offset from now, seconds, with its sign and to the millisecond
/// below 1000 s, whole seconds above: `-3600`, `-0.250`.
fn format_offset(seconds: f64) -> String {
    if seconds.abs() < 1000.0 {
        format!("{seconds:+.3}")
    } else {
        format!("{seconds:+.0}")
    }
}

/// A light-travel time, seconds: to the microsecond below 1 s, the
/// millisecond below 1e6 s, and in exponent form above.
fn format_light_time(seconds: f64) -> String {
    if seconds < 1.0 {
        format!("{seconds:.6}")
    } else if seconds < 1.0e6 {
        format!("{seconds:.3}")
    } else {
        format!("{seconds:.4e}")
    }
}

/// Stops with up to two decimals and no trailing zeros: `12.81`, `-3`,
/// `0.5`.
fn format_stops(stops: f64) -> String {
    let s = format!("{stops:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

/// A time scale without trailing noise: integers as integers, fractions with
/// up to six significant digits.
fn format_scale(scale: f64) -> String {
    if scale.fract() == 0.0 && scale.abs() < 1.0e15 {
        format!("{scale:.0}")
    } else {
        let s = format!("{scale:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::clock::universe_seconds;

    /// 2026-11-15 12:34:56.789 UTC.
    const UTC_MS: i64 = 1_794_746_096_789;

    /// A made-up origin, wall-clock milliseconds.
    const ORIGIN_MS: i64 = 1_700_000_000_000;

    fn info() -> OverlayInfo {
        OverlayInfo {
            sim_time: universe_seconds(UTC_MS, ORIGIN_MS),
            origin_ms: ORIGIN_MS,
            offset_from_now: Seconds::new(0.0),
            at_now: true,
            rate: 1.0,
            rewinding: false,
            paused: false,
            crosshair: Some((5, 731.2468)),
            camera_frame: 7,
            camera_distance: 1.5e8,
            camera_speed: 2.5e4,
            frame_count: 6,
            fps: Some(59.94),
            exposure_fixed: None,
            frame_times: Default::default(),
            matter: MatterStats {
                cells_selected: 12,
                cells_ready: 9,
                cells_pending: 3,
                meshes_drawn: 4,
                triangles_drawn: 5120,
                volumes_drawn: 2,
                sprites_drawn: 7,
                lights_active: 1,
                requests: 20,
                cells_fetched: 11,
                bytes_fetched: 1_048_576,
                first_round_trip: Some(0.25),
                last_round_trip: Some(0.0425),
                sections_streamed: 30,
                sections_cached: 6,
                sections_from_storage: 0,
                corrections_applied: 0,
                sections_computed: 4,
                module_runs: 8,
                modules_loaded: 2,
                uploads_queued: 1,
                uploads_offered: 3,
                uploads_sent: 3,
                uploads_queued_bytes: 0,
                uploads_already_stored: 0,
                uploads_refused: 0,
                uploads_dropped_full: 0,
                uploads_dropped_build: 0,
                uploads_retried: 0,
                link_requests: 1,
                upload_link_holds: 0,
                check_tasks_received: 2,
                checks_queued: 2,
                checks_reported: 2,
                checks_run: 2,
                checks_skipped: 0,
                checks_matched: 2,
                checks_disputed: 0,
                checks_failed: 0,
                directions_requests: 5,
                sheets: crate::tiles::SheetCounts::default(),
                gas: crate::tiles::GasCounts::default(),
                layers_ended: 0,
                frame_step_p95_ms: None,
                #[cfg(feature = "memory-report")]
                memory_bytes: None,
            },
        }
    }

    #[test]
    fn the_sheet_line_shows_only_once_a_sheet_tile_has_come() {
        let mut i = info();
        let without = i.lines();
        assert!(!without.iter().any(|l| l.starts_with("sheet tiles")));
        i.matter.sheets = crate::tiles::SheetCounts {
            arrived: 12,
            failed: 1,
            bytes: 2_500_000,
        };
        i.matter.layers_ended = 7;
        let with = i.lines();
        assert_eq!(with.len(), without.len() + 1);
        assert!(with.contains(&"sheet tiles 12  failed 1  ended 7  2.5 MB".to_string()));
    }

    #[test]
    fn the_gas_line_shows_only_once_a_gas_tile_has_come() {
        let mut i = info();
        let without = i.lines();
        assert!(!without.iter().any(|l| l.starts_with("gas tiles")));
        i.matter.gas = crate::tiles::GasCounts {
            arrived: 6,
            failed: 0,
            bytes: 1_200_000,
        };
        let with = i.lines();
        assert_eq!(with.len(), without.len() + 1);
        assert!(with.contains(&"gas tiles 6  failed 0  1.2 MB".to_string()));
    }

    #[cfg(feature = "memory-report")]
    #[test]
    fn the_memory_line_gives_live_and_tile_geometry_megabytes() {
        let mut i = info();
        i.matter.memory_bytes = Some((2_500_000, 1_000_000));
        let l = i.lines();
        assert_eq!(
            l.last().unwrap(),
            "memory live 2.5 MB  tile geometry 1.0 MB"
        );
    }

    #[test]
    fn lines_report_every_value() {
        let l = info().lines();
        assert_eq!(l[0], "2026-11-15 12:34:56.789 UTC  now");
        assert_eq!(l[1], "rate 1x");
        assert_eq!(l[2], "light time frame 5 731.247 s");
        assert_eq!(l[3], "camera frame 7  |p| 1.5000e8 m  speed 2.500e4 m/s");
        assert_eq!(l[4], "frames 6");
        assert_eq!(l[5], "fps 59.9");
        let mut stepped = info();
        stepped.matter.frame_step_p95_ms = Some(1.234);
        assert_eq!(stepped.lines()[5], "fps 59.9  matter step p95 1.23 ms");
        let mut timed = info();
        timed.frame_times.record_p95_ms = Some(0.5);
        assert_eq!(timed.lines()[6], "gpu not timed  draw cpu p95 0.50 ms");
        timed.frame_times.gpu_timed = true;
        assert_eq!(timed.lines()[6], "gpu -  draw cpu p95 0.50 ms");
        timed.frame_times.gpu_p95_ms = Some(7.126);
        assert_eq!(timed.lines()[6], "gpu p95 7.13 ms  draw cpu p95 0.50 ms");
        assert_eq!(timed.lines()[7], "exposure auto");
        timed.frame_times.tick_p95_ms = Some(3.0);
        timed.frame_times.display_wait_p95_ms = Some(12.5);
        assert_eq!(
            timed.lines()[7],
            "tick cpu p95 3.00 ms  display wait p95 12.50 ms"
        );
        assert_eq!(l[6], "exposure auto");
        assert_eq!(l[7], "cells selected 12  ready 9  pending 3");
        assert_eq!(l[8], "meshes 4  triangles 5120  lights 1");
        assert_eq!(l[9], "volumes 2  sprites 7");
        assert_eq!(l[10], "cells done 20  with sections 11  1048576 B");
        assert_eq!(l[11], "rtt first 0.250 s  last 0.043 s");
        assert_eq!(l[12], "sections streamed 36 (cache 6)  computed here 4");
        assert_eq!(l[13], "uploads queued 1  modules loaded 2");
        assert_eq!(l.len(), 14);
    }

    #[test]
    fn past_paused_backwards_and_fractions() {
        let l = OverlayInfo {
            sim_time: universe_seconds(UTC_MS - 3_600_000, ORIGIN_MS),
            origin_ms: ORIGIN_MS,
            offset_from_now: Seconds::new(-3600.0),
            at_now: false,
            rate: 0.25,
            rewinding: true,
            paused: true,
            crosshair: None,
            fps: None,
            exposure_fixed: Some(12.8125),
            matter: MatterStats::default(),
            ..info()
        }
        .lines();
        assert_eq!(l[0], "2026-11-15 11:34:56.789 UTC  now -3600 s");
        assert_eq!(l[1], "rate 0.25x backwards (paused)");
        assert_eq!(l[2], "light time -");
        assert_eq!(l[5], "fps -");
        assert_eq!(l[6], "exposure fixed 12.81");
        assert_eq!(l[10], "cells done 0  with sections 0  0 B");
        assert_eq!(l[11], "rtt first -  last -");
        assert_eq!(l[12], "sections streamed 0 (cache 0)  computed here 0");
        assert_eq!(l[13], "uploads queued 0  modules loaded 0");
        assert_eq!(format_stops(-3.0), "-3");
        assert_eq!(format_stops(0.5), "0.5");
        assert_eq!(format_stops(-0.001), "0");
        assert_eq!(format_offset(-0.25), "-0.250");
        assert_eq!(format_light_time(0.0334), "0.033400");
        assert_eq!(format_light_time(2.5e7), "2.5000e7");
    }

    #[test]
    fn utc_dates() {
        assert_eq!(format_utc(0), "1970-01-01 00:00:00.000 UTC");
        assert_eq!(format_utc(951_782_400_000), "2000-02-29 00:00:00.000 UTC");
        assert_eq!(format_utc(-1), "1969-12-31 23:59:59.999 UTC");
        assert_eq!(format_utc(UTC_MS), "2026-11-15 12:34:56.789 UTC");
    }
}
