//! A monotonic wall clock for measuring and time-slicing the frame thread's
//! matter work (`rendering.md` section 4).
//!
//! Natively it is [`std::time::Instant`]; in the browser it is the page's
//! `performance.now()`. A `wasm32` build without the `web` feature has no
//! clock and reads 0 throughout, which turns every time slice into "do
//! everything now". Nothing that is drawn or sent depends on this clock;
//! it only decides how much work one frame does and what the statistics
//! report.

/// Seconds since an arbitrary fixed moment of this process.
#[cfg(not(target_arch = "wasm32"))]
pub fn now_seconds() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Seconds since the page started (`performance.now()`), or 0 where the
/// page has no performance clock.
#[cfg(all(target_arch = "wasm32", feature = "web"))]
pub fn now_seconds() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0.0, |p| p.now() / 1000.0)
}

/// No clock: always 0.
#[cfg(all(target_arch = "wasm32", not(feature = "web")))]
pub fn now_seconds() -> f64 {
    0.0
}

/// Frame-thread matter work per step, milliseconds: every step's duration
/// since the session started, for the percentiles of `--stats-json` and
/// the overlay (`rendering.md` sections 4 and 5.2).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepTimes {
    samples: Vec<f64>,
    next: usize,
    count: u64,
    max: f64,
}

/// The parts of one step of the frame thread's matter work
/// ([`crate::app::matter_step`], [`crate::world::World::step`]), in the
/// order they run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Taking what the fetcher brought in: surface tiles and their builds.
    Arrivals,
    /// Taking the cells that arrived.
    Cells,
    /// Selecting cells for the view.
    SelectCells,
    /// Selecting surface tiles for the view.
    SelectSurfaces,
    /// Letting go of what is no longer needed.
    Evict,
    /// Taking finished meshes.
    Meshes,
    /// Building the list of what to draw.
    DrawList,
    /// Looking at marked cells until the step's time is up.
    Pump,
    /// Handing the wanted cells, tiles, and builds to the fetcher.
    Requests,
    /// Keeping to the memory budget after the tiles were selected: a
    /// part of [`Phase::SelectSurfaces`], counted in it too.
    Budget,
    /// Walking the tiles' trees for the view: a part of
    /// [`Phase::SelectSurfaces`], counted in it too.
    Walk,
    /// Returning tiles no longer wanted built to compact: a part of
    /// [`Phase::SelectSurfaces`], counted in it too.
    Compact,
}

/// Every [`Phase`] with its name, in order.
pub const PHASES: [(Phase, &str); 12] = [
    (Phase::Arrivals, "arrivals"),
    (Phase::Cells, "cells"),
    (Phase::SelectCells, "select_cells"),
    (Phase::SelectSurfaces, "select_surfaces"),
    (Phase::Evict, "evict"),
    (Phase::Meshes, "meshes"),
    (Phase::DrawList, "draw_list"),
    (Phase::Pump, "pump"),
    (Phase::Requests, "requests"),
    (Phase::Budget, "budget"),
    (Phase::Walk, "walk"),
    (Phase::Compact, "compact"),
];

/// Time spent in each [`Phase`] since the last [`PhaseTimes::take`]:
/// the total and the longest single one, milliseconds.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PhaseTimes {
    /// Total per phase, in [`PHASES`] order.
    pub total_ms: [f64; PHASES.len()],
    /// Longest single run per phase, in [`PHASES`] order.
    pub longest_ms: [f64; PHASES.len()],
}

impl PhaseTimes {
    /// Adds one run of `phase` that took `ms` milliseconds.
    pub fn add(&mut self, phase: Phase, ms: f64) {
        let i = phase as usize;
        self.total_ms[i] += ms;
        self.longest_ms[i] = self.longest_ms[i].max(ms);
    }

    /// The times so far, leaving zeros.
    pub fn take(&mut self) -> PhaseTimes {
        std::mem::take(self)
    }

    /// Adds every phase of `other`.
    pub fn absorb(&mut self, other: PhaseTimes) {
        for i in 0..PHASES.len() {
            self.total_ms[i] += other.total_ms[i];
            self.longest_ms[i] = self.longest_ms[i].max(other.longest_ms[i]);
        }
    }
}

/// A stopwatch for consecutive phases: each [`Laps::lap`] books the time
/// since the last one (or since it was made).
pub struct Laps {
    last: f64,
}

impl Laps {
    /// Starts now.
    pub fn start() -> Laps {
        Laps {
            last: now_seconds(),
        }
    }

    /// Books the time since the last lap to `phase` in `times`.
    pub fn lap(&mut self, times: &mut PhaseTimes, phase: Phase) {
        let now = now_seconds();
        times.add(phase, (now - self.last) * 1e3);
        self.last = now;
    }
}

/// Steps the overlay's frame step percentile covers: the latest few
/// seconds of a window at display rate.
pub const OVERLAY_STEPS: usize = 300;

/// Most step durations kept; past this the oldest are overwritten, so the
/// percentiles describe the latest steps and the maximum covers them all.
pub const STEP_SAMPLES: usize = 1 << 16;

impl StepTimes {
    /// No steps yet.
    pub fn new() -> StepTimes {
        StepTimes::default()
    }

    /// Records one step of `ms` milliseconds.
    pub fn record(&mut self, ms: f64) {
        if self.samples.len() < STEP_SAMPLES {
            self.samples.push(ms);
        } else {
            self.samples[self.next] = ms;
            self.next = (self.next + 1) % STEP_SAMPLES;
        }
        self.count += 1;
        self.max = self.max.max(ms);
    }

    /// Steps recorded.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The `p`-th percentile (0 to 100, nearest rank) of the kept steps,
    /// milliseconds, or `None` before the first step.
    pub fn percentile(&self, p: f64) -> Option<f64> {
        percentile(&self.samples, p)
    }

    /// The longest step, milliseconds, or `None` before the first step.
    pub fn max(&self) -> Option<f64> {
        (self.count > 0).then_some(self.max)
    }

    /// The steps recorded after the first `count`, oldest first (the
    /// latest [`STEP_SAMPLES`] of them at most): what a caller that last
    /// read at [`StepTimes::count`] `count` has not seen yet.
    pub fn since(&self, count: u64) -> Vec<f64> {
        let len = self.samples.len();
        let n = usize::try_from(self.count.saturating_sub(count))
            .unwrap_or(len)
            .min(len);
        if len < STEP_SAMPLES {
            self.samples[len - n..].to_vec()
        } else {
            (0..n)
                .rev()
                .map(|i| self.samples[(self.next + len - 1 - i) % len])
                .collect()
        }
    }

    /// The `p`-th percentile of the latest `n` steps, milliseconds.
    pub fn recent_percentile(&self, n: usize, p: f64) -> Option<f64> {
        let len = self.samples.len();
        if len < STEP_SAMPLES {
            percentile(&self.samples[len.saturating_sub(n)..], p)
        } else {
            let n = n.min(len);
            let recent: Vec<f64> = (0..n)
                .map(|i| self.samples[(self.next + len - 1 - i) % len])
                .collect();
            percentile(&recent, p)
        }
    }
}

/// The `p`-th percentile (0 to 100) of `values` by the nearest rank rule,
/// or `None` for no values.
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * v.len() as f64).ceil() as usize;
    Some(v[rank.clamp(1, v.len()) - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_add_up_and_reset() {
        let mut t = PhaseTimes::default();
        t.add(Phase::Pump, 2.0);
        t.add(Phase::Pump, 3.0);
        t.add(Phase::Arrivals, 1.0);
        let taken = t.take();
        assert_eq!(taken.total_ms[Phase::Pump as usize], 5.0);
        assert_eq!(taken.longest_ms[Phase::Pump as usize], 3.0);
        assert_eq!(taken.total_ms[Phase::Arrivals as usize], 1.0);
        assert_eq!(t, PhaseTimes::default());
        assert_eq!(PHASES[Phase::Requests as usize].1, "requests");
    }

    #[test]
    fn percentiles_by_nearest_rank() {
        let mut t = StepTimes::new();
        assert_eq!(t.percentile(95.0), None);
        for i in 1..=100 {
            t.record(f64::from(i));
        }
        assert_eq!(t.percentile(50.0), Some(50.0));
        assert_eq!(t.percentile(95.0), Some(95.0));
        assert_eq!(t.percentile(100.0), Some(100.0));
        assert_eq!(t.max(), Some(100.0));
        assert_eq!(t.recent_percentile(10, 50.0), Some(95.0));
        assert_eq!(t.count(), 100);
        assert_eq!(t.since(97), vec![98.0, 99.0, 100.0]);
        assert_eq!(t.since(100), Vec::<f64>::new());
        assert_eq!(t.since(0).len(), 100);
    }
}
