//! Running counts of what the worker did, for the overlay
//! (`client-compute.md` section 1: sections computed here, modules
//! loaded; sections 2.5 and 2.8: the upload queue, sections sent, already
//! stored, refused, dropped, and retried, link requests, and holds of
//! the upload lane; section 2.6:
//! check tasks received, checks queued, run, skipped, reported, matched,
//! disputed, and failed).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// What one layer's computed sections cost so far ([`WorkerStats::layer_times`]):
/// running totals a flight report reads (`README.md` of the renderer).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct LayerTime {
    /// Sections computed.
    pub sections: u64,
    /// Seconds getting ready to run: the module (loaded once), the list of
    /// source tiles it asks for, and the manifest.
    pub prepare_seconds: f64,
    /// Seconds getting the source tiles (memory, the cache, or storage).
    pub sources_seconds: f64,
    /// Seconds inside the module's compile call and validating its answer.
    pub run_seconds: f64,
    /// The longest single section, all three parts, seconds.
    pub longest_seconds: f64,
    /// Bytes of the sections computed.
    pub bytes: u64,
    /// Sections that came out as the header alone (no matter, no tile).
    pub empty: u64,
}

/// Counters shared by the worker's threads and whoever reports them.
#[derive(Debug, Default)]
pub struct WorkerStats {
    modules_loaded: AtomicU64,
    module_runs: AtomicU64,
    sections_computed: AtomicU64,
    jobs_failed: AtomicU64,
    uploads_queued: AtomicU64,
    uploads_queued_bytes: AtomicU64,
    uploads_offered: AtomicU64,
    uploads_sent: AtomicU64,
    uploads_already_stored: AtomicU64,
    uploads_refused: AtomicU64,
    uploads_dropped_full: AtomicU64,
    uploads_dropped_build: AtomicU64,
    uploads_retried: AtomicU64,
    link_requests: AtomicU64,
    upload_link_holds: AtomicU64,
    check_tasks_received: AtomicU64,
    checks_queued: AtomicU64,
    checks_reported: AtomicU64,
    checks_run: AtomicU64,
    checks_skipped: AtomicU64,
    checks_matched: AtomicU64,
    checks_disputed: AtomicU64,
    checks_failed: AtomicU64,
    inputs_conflicts: AtomicU64,
    /// Per layer id, what its sections cost ([`LayerTime`]).
    layers: Mutex<BTreeMap<String, LayerTime>>,
}

/// A copy of the counters at one moment.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerSnapshot {
    /// Distinct modules compiled and admitted this session.
    pub modules_loaded: u64,
    /// Module calls made (`gx_sources` and `gx_compile` each count once).
    pub module_runs: u64,
    /// Sections computed here and validated.
    pub sections_computed: u64,
    /// Jobs that failed.
    pub jobs_failed: u64,
    /// Sections in the upload queue now, waiting or being sent.
    pub uploads_queued: u64,
    /// Bytes in the upload queue now.
    pub uploads_queued_bytes: u64,
    /// Sections put into the upload queue.
    pub uploads_offered: u64,
    /// Sections storage took (`200`).
    pub uploads_sent: u64,
    /// Sections the links route answered `stored`: never sent.
    pub uploads_already_stored: u64,
    /// Sections the links route refused (`400`, `403`, `409`): dropped.
    pub uploads_refused: u64,
    /// Sections dropped from a full queue, never sent.
    pub uploads_dropped_full: u64,
    /// Sections dropped because their build is no longer active.
    pub uploads_dropped_build: u64,
    /// Failed tries kept for a later try.
    pub uploads_retried: u64,
    /// Requests to the links route.
    pub link_requests: u64,
    /// Holds of the whole upload lane: links requests answered `429`
    /// (`client-compute.md` section 2.5, [`crate::LinkHold`]).
    pub upload_link_holds: u64,
    /// Check tasks the hub handed this client (`client-compute.md`
    /// section 2.6).
    pub check_tasks_received: u64,
    /// Checks put into the check lane.
    pub checks_queued: u64,
    /// Check reports the hub took: answered `match`, `disputed`, or
    /// `409` (section 10.4).
    pub checks_reported: u64,
    /// Checks whose recompute ran.
    pub checks_run: u64,
    /// Checks not queued because the check lane was full, or not runnable here.
    pub checks_skipped: u64,
    /// Checks the hub answered `match`.
    pub checks_matched: u64,
    /// Checks the hub answered `disputed`.
    pub checks_disputed: u64,
    /// Check tasks finished without a report the hub took: the job could
    /// not be built, the recompute failed, the report failed or was
    /// answered anything but `match`, `disputed`, or `409`, or the task
    /// was not finished within its time ([`WorkerStats::check_failed`]).
    /// Every task received ends counted once here or in
    /// `checks_reported`.
    pub checks_failed: u64,
    /// Uploads and check reports the hub answered `409`: it does not hold
    /// the inputs they were computed from as true (`client-compute.md`
    /// section 10.4). Logged and counted, never retried.
    pub inputs_conflicts: u64,
}

impl WorkerSnapshot {
    /// The sections of the upload queue that reached an end this session:
    /// sent, already stored, refused, or dropped.
    pub fn uploads_done(&self) -> u64 {
        self.uploads_sent
            + self.uploads_already_stored
            + self.uploads_refused
            + self.uploads_dropped_full
            + self.uploads_dropped_build
    }
}

impl WorkerStats {
    /// Fresh counters.
    pub fn new() -> Arc<WorkerStats> {
        Arc::new(WorkerStats::default())
    }

    /// Records a module admitted for the first time.
    pub fn module_loaded(&self) {
        self.modules_loaded.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one module call.
    pub fn module_run(&self) {
        self.module_runs.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one computed section of `layer`: the seconds of its three
    /// parts ([`LayerTime`]), its bytes, and whether it is empty.
    pub fn layer_computed(&self, layer: &str, parts: [f64; 3], bytes: u64, empty: bool) {
        let mut layers = self.layers.lock().unwrap_or_else(|p| p.into_inner());
        let t = match layers.get_mut(layer) {
            Some(t) => t,
            None => layers.entry(layer.to_string()).or_default(),
        };
        t.sections += 1;
        t.prepare_seconds += parts[0];
        t.sources_seconds += parts[1];
        t.run_seconds += parts[2];
        t.longest_seconds = t.longest_seconds.max(parts[0] + parts[1] + parts[2]);
        t.bytes += bytes;
        t.empty += u64::from(empty);
    }

    /// What each layer's sections cost so far, by layer id.
    pub fn layer_times(&self) -> Vec<(String, LayerTime)> {
        let layers = self.layers.lock().unwrap_or_else(|p| p.into_inner());
        layers.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }

    /// Records one finished job.
    pub fn job_finished(&self, ok: bool) {
        if ok {
            self.sections_computed.fetch_add(1, Ordering::Relaxed);
        } else {
            self.jobs_failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records a section put into the upload queue.
    pub fn upload_offered(&self) {
        self.uploads_offered.fetch_add(1, Ordering::Relaxed);
    }

    /// Sets the upload queue's size now: entries and bytes.
    pub fn set_queued(&self, entries: u64, bytes: u64) {
        self.uploads_queued.store(entries, Ordering::Relaxed);
        self.uploads_queued_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Records a section dropped from a full queue.
    pub fn upload_dropped_full(&self) {
        self.uploads_dropped_full.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a section dropped because its build is no longer active.
    pub fn upload_dropped_build(&self) {
        self.uploads_dropped_build.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a section storage took.
    pub fn upload_sent(&self) {
        self.uploads_sent.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a section the links route answered `stored`.
    pub fn upload_already_stored(&self) {
        self.uploads_already_stored.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a section the links route refused with `status`. A `409`
    /// (other inputs held as true, `client-compute.md` section 10.4) also
    /// counts as an inputs conflict.
    pub fn upload_refused(&self, status: u16) {
        self.uploads_refused.fetch_add(1, Ordering::Relaxed);
        if status == 409 {
            tracing::info!("an upload was refused: the hub holds other inputs");
            self.inputs_conflicts.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records a failed try kept for later.
    pub fn upload_retried(&self) {
        self.uploads_retried.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one request to the links route.
    pub fn link_requested(&self) {
        self.link_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a links request answered `429`: the upload lane holds.
    pub fn upload_link_held(&self) {
        self.upload_link_holds.fetch_add(1, Ordering::Relaxed);
    }

    /// Records `n` check tasks the hub handed out.
    pub fn check_tasks_received(&self, n: u64) {
        self.check_tasks_received.fetch_add(n, Ordering::Relaxed);
    }

    /// Records a check report the hub answered with `status`, and how:
    /// `match`, `disputed`, and `409` are reports the hub took; any other
    /// status is a failed task ([`WorkerStats::check_failed`]). Returns
    /// the outcome.
    pub fn check_reported(&self, key: &str, status: u16) -> crate::check::CheckOutcome {
        let outcome = crate::check::CheckOutcome::from_status(status);
        if outcome == crate::check::CheckOutcome::Failed {
            self.check_failed(key, &format!("the report was answered {status}"));
        } else {
            self.checks_reported.fetch_add(1, Ordering::Relaxed);
            self.check_finished(outcome);
        }
        outcome
    }

    /// Records a check task finished without a report the hub took, and
    /// logs why: the task of `key` could not be built, computed, or
    /// reported, or ran out of time.
    pub fn check_failed(&self, key: &str, reason: &str) {
        tracing::info!(key, "check task failed: {reason}");
        self.checks_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a check put into the check lane.
    pub fn check_queued(&self) {
        self.checks_queued.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a check that was not queued or could not run.
    pub fn check_skipped(&self) {
        self.checks_skipped.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a check whose recompute ran.
    pub fn check_run(&self) {
        self.checks_run.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts the hub's answer to a check by its outcome.
    fn check_finished(&self, outcome: crate::check::CheckOutcome) {
        use crate::check::CheckOutcome;
        let counter = match outcome {
            CheckOutcome::Matched => &self.checks_matched,
            CheckOutcome::Disputed => &self.checks_disputed,
            CheckOutcome::Failed => &self.checks_failed,
            CheckOutcome::Conflict => {
                tracing::info!("a check report was refused: the hub holds other inputs");
                &self.inputs_conflicts
            }
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// The counters now.
    pub fn snapshot(&self) -> WorkerSnapshot {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        WorkerSnapshot {
            modules_loaded: l(&self.modules_loaded),
            module_runs: l(&self.module_runs),
            sections_computed: l(&self.sections_computed),
            jobs_failed: l(&self.jobs_failed),
            uploads_queued: l(&self.uploads_queued),
            uploads_queued_bytes: l(&self.uploads_queued_bytes),
            uploads_offered: l(&self.uploads_offered),
            uploads_sent: l(&self.uploads_sent),
            uploads_already_stored: l(&self.uploads_already_stored),
            uploads_refused: l(&self.uploads_refused),
            uploads_dropped_full: l(&self.uploads_dropped_full),
            uploads_dropped_build: l(&self.uploads_dropped_build),
            uploads_retried: l(&self.uploads_retried),
            link_requests: l(&self.link_requests),
            upload_link_holds: l(&self.upload_link_holds),
            check_tasks_received: l(&self.check_tasks_received),
            checks_queued: l(&self.checks_queued),
            checks_reported: l(&self.checks_reported),
            checks_run: l(&self.checks_run),
            checks_skipped: l(&self.checks_skipped),
            checks_matched: l(&self.checks_matched),
            checks_disputed: l(&self.checks_disputed),
            checks_failed: l(&self.checks_failed),
            inputs_conflicts: l(&self.inputs_conflicts),
        }
    }
}
