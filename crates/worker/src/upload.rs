//! The upload queue (`client-compute.md` sections 2.5 and 2.8, uploads):
//! computed sections of shared layers waiting until storage has them,
//! without any network I/O.
//!
//! A section enters the queue after it has been handed to the renderer,
//! with what the links route needs (address, layer, key, span index,
//! SHA-256, inputs hash), the build it was computed for, and its tries and
//! next try time. The queue lives in a [`QueueStore`]: the native client
//! keeps it on disk ([`crate::DiskQueueStore`]) so it survives restarts;
//! [`MemoryStore`] keeps it in memory. The queue holds at most its byte
//! cap; a new section into a full queue drops the oldest waiting one and
//! counts it. Unshared sections never enter it.
//!
//! The sender (the renderer's) asks [`UploadQueue::take_due`] for up to
//! [`LINK_BATCH`] entries due now, asks the hub for links, sends at most
//! [`MAX_UPLOADS_IN_FLIGHT`] at a time, and records each answer with
//! [`UploadQueue::finish`]: sent, already stored, and refused entries
//! leave the queue; anything else is tried again after
//! [`backoff_ms`]. Entries of a build that is no longer active are
//! dropped before sending ([`UploadQueue::drop_other_builds`]).
//!
//! A `429` from the links route is the API key's limit, not any one
//! section's: the sender puts the batch back untried
//! ([`UploadQueue::release`]) and holds the whole lane with a
//! [`LinkHold`], asking for no links until the hold ends.

use crate::job::{parse_hash, ComputeJob};
use crate::stats::WorkerStats;
use gx_core::sha256::{sha256, to_hex};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::{Arc, Mutex};

/// Most uploads a client sends at once (`client-compute.md` section 2.8).
pub const MAX_UPLOADS_IN_FLIGHT: usize = 4;

/// Most sections one links request asks for (`client-compute.md` section
/// 2.5).
pub const LINK_BATCH: usize = 64;

/// The queue's cap on a native client, bytes (`client-compute.md` section
/// 2.5: 1 GB).
pub const NATIVE_QUEUE_BYTES: u64 = 1_000_000_000;

/// The queue's cap in a browser, bytes (`client-compute.md` section 2.5:
/// 256 MB). The browser's queue lives in its upload Web Worker
/// (`web/upload-worker.js`, `QUEUE_BYTES`), which keeps this number.
pub const BROWSER_QUEUE_BYTES: u64 = 256_000_000;

/// The wait after the first failed try, milliseconds.
pub const FIRST_RETRY_MS: i64 = 2_000;

/// The longest wait between tries, milliseconds (5 minutes).
pub const MAX_RETRY_MS: i64 = 300_000;

/// The shortest hold a `Retry-After` header sets, milliseconds
/// ([`LinkHold`]).
pub const MIN_RETRY_AFTER_MS: i64 = 1_000;

/// The wait before the next try after `tries` failed ones: 2, 4, 8 seconds
/// and so on, at most [`MAX_RETRY_MS`].
pub fn backoff_ms(tries: u32) -> i64 {
    let shift = tries.saturating_sub(1).min(20);
    (FIRST_RETRY_MS << shift).min(MAX_RETRY_MS)
}

/// The upload lane's hold after `429` answers from the links route
/// (`client-compute.md` sections 2.5 and 2.8): the limit is the API
/// key's, so no links are asked for, for any entry, until the hold ends.
/// The hold is 2 seconds after the first `429` and doubles with each one
/// in a row up to [`MAX_RETRY_MS`]; the hub's `Retry-After`, when it sends
/// one, sets it instead (at least [`MIN_RETRY_AFTER_MS`], so a hub that
/// says 0 cannot make the lane ask without pause). The first answer that is not `429` clears it.
/// The browser's upload Web Worker (`web/upload-worker.js`) keeps the
/// same rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkHold {
    /// `429` answers in a row.
    in_a_row: u32,
    /// The end of the hold, UTC milliseconds, or `None` when not held.
    until_utc_ms: Option<i64>,
}

impl LinkHold {
    /// Records a `429` at `now_utc_ms`, with the hub's `Retry-After` in
    /// milliseconds when it sent one, and returns the hold's end, UTC
    /// milliseconds.
    pub fn limited(&mut self, now_utc_ms: i64, retry_after_ms: Option<i64>) -> i64 {
        self.in_a_row = self.in_a_row.saturating_add(1);
        let wait = retry_after_ms.map_or_else(
            || backoff_ms(self.in_a_row),
            |ms| ms.max(MIN_RETRY_AFTER_MS),
        );
        let until = now_utc_ms.saturating_add(wait);
        self.until_utc_ms = Some(until);
        until
    }

    /// Clears the hold: the links route answered something other than
    /// `429`.
    pub fn clear(&mut self) {
        *self = LinkHold::default();
    }

    /// The hold's end, UTC milliseconds, when it is later than
    /// `now_utc_ms`; `None` when links may be asked for.
    pub fn held_until(&self, now_utc_ms: i64) -> Option<i64> {
        self.until_utc_ms.filter(|&t| t > now_utc_ms)
    }

    /// `429` answers in a row so far.
    pub fn in_a_row(&self) -> u32 {
        self.in_a_row
    }
}

/// One waiting section's metadata: what the links route needs and the
/// queue's own bookkeeping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryMeta {
    /// The entry's number: entries are oldest first by it.
    pub seq: u64,
    /// The section's address.
    pub address: [u8; 32],
    /// The layer id.
    pub layer: String,
    /// The chunk key, as text.
    pub key: String,
    /// The span index.
    pub span_index: u64,
    /// SHA-256 of the section bytes.
    pub sha256: [u8; 32],
    /// The inputs hash, for a layer with inputs (`client-compute.md`
    /// section 10.4).
    pub inputs_sha256: Option<[u8; 32]>,
    /// The build the section was computed for.
    pub build_id: String,
    /// Failed tries so far.
    pub tries: u32,
    /// The earliest time of the next try, UTC milliseconds.
    pub next_try_utc_ms: i64,
    /// The section's length, bytes.
    pub size: u64,
}

fn hex_text(s: &str) -> String {
    to_hex(s.as_bytes())
}

fn text_hex(s: &str) -> Option<String> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let bytes: Option<Vec<u8>> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect();
    String::from_utf8(bytes?).ok()
}

impl EntryMeta {
    /// The metadata of a section computed for `job` and `build_id`, due
    /// at `now_utc_ms`.
    pub fn of(seq: u64, job: &ComputeJob, bytes: &[u8], build_id: &str, now_utc_ms: i64) -> Self {
        EntryMeta {
            seq,
            address: job.address,
            layer: job.layer.clone(),
            key: job.key().to_string(),
            span_index: job.request.span_index,
            sha256: sha256(bytes),
            inputs_sha256: job.inputs_sha256,
            build_id: build_id.to_string(),
            tries: 0,
            next_try_utc_ms: now_utc_ms,
            size: bytes.len() as u64,
        }
    }

    /// The metadata as text, one `name value` line per field; text fields
    /// are hex so any value fits on its line.
    pub fn encode(&self) -> String {
        format!(
            "seq {}\naddress {}\nlayer {}\nkey {}\nspan {}\nsha256 {}\ninputs {}\nbuild {}\ntries {}\nnext {}\nsize {}\n",
            self.seq,
            to_hex(&self.address),
            hex_text(&self.layer),
            hex_text(&self.key),
            self.span_index,
            to_hex(&self.sha256),
            self.inputs_sha256.map_or_else(|| "-".to_string(), |h| to_hex(&h)),
            hex_text(&self.build_id),
            self.tries,
            self.next_try_utc_ms,
            self.size,
        )
    }

    /// Reads [`EntryMeta::encode`]'s text; `None` when anything is
    /// missing or malformed.
    pub fn decode(text: &str) -> Option<EntryMeta> {
        let fields: BTreeMap<&str, &str> = text.lines().filter_map(|l| l.split_once(' ')).collect();
        let f = |n: &str| fields.get(n).copied();
        Some(EntryMeta {
            seq: f("seq")?.parse().ok()?,
            address: parse_hash(f("address")?)?,
            layer: text_hex(f("layer")?)?,
            key: text_hex(f("key")?)?,
            span_index: f("span")?.parse().ok()?,
            sha256: parse_hash(f("sha256")?)?,
            inputs_sha256: match f("inputs")? {
                "-" => None,
                h => Some(parse_hash(h)?),
            },
            build_id: text_hex(f("build")?)?,
            tries: f("tries")?.parse().ok()?,
            next_try_utc_ms: f("next")?.parse().ok()?,
            size: f("size")?.parse().ok()?,
        })
    }
}

/// Where the queue's entries live. The native client's is a directory
/// ([`crate::DiskQueueStore`]); [`MemoryStore`] keeps them in memory.
pub trait QueueStore: Send + Sync {
    /// Every whole entry stored, in any order. Partial entries are
    /// discarded.
    fn load(&self) -> Vec<EntryMeta>;
    /// Stores a new entry and its bytes.
    fn put(&self, meta: &EntryMeta, bytes: &[u8]) -> io::Result<()>;
    /// Replaces an entry's metadata (its tries and next try time).
    fn update(&self, meta: &EntryMeta);
    /// An entry's bytes, or `None` when they are gone.
    fn bytes(&self, seq: u64) -> Option<Vec<u8>>;
    /// Removes an entry.
    fn remove(&self, seq: u64);
}

/// One entry of a [`MemoryStore`]: its metadata and bytes.
type MemoryEntry = (EntryMeta, Arc<[u8]>);

/// A [`QueueStore`] in memory: nothing survives the process.
#[derive(Debug, Default)]
pub struct MemoryStore {
    entries: Mutex<BTreeMap<u64, MemoryEntry>>,
}

impl QueueStore for MemoryStore {
    fn load(&self) -> Vec<EntryMeta> {
        let e = self.entries.lock().expect("memory store");
        e.values().map(|(m, _)| m.clone()).collect()
    }

    fn put(&self, meta: &EntryMeta, bytes: &[u8]) -> io::Result<()> {
        let mut e = self.entries.lock().expect("memory store");
        e.insert(meta.seq, (meta.clone(), Arc::from(bytes)));
        Ok(())
    }

    fn update(&self, meta: &EntryMeta) {
        if let Some(e) = self
            .entries
            .lock()
            .expect("memory store")
            .get_mut(&meta.seq)
        {
            e.0 = meta.clone();
        }
    }

    fn bytes(&self, seq: u64) -> Option<Vec<u8>> {
        let e = self.entries.lock().expect("memory store");
        e.get(&seq).map(|(_, b)| b.to_vec())
    }

    fn remove(&self, seq: u64) {
        self.entries.lock().expect("memory store").remove(&seq);
    }
}

/// What became of one try (`client-compute.md` section 2.5).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UploadOutcome {
    /// Storage answered `200`: the section is done.
    Sent,
    /// The links route answered `stored`: the section is there already
    /// (a different hash has been reported through the check route).
    AlreadyStored,
    /// The links route answered `refused` with this status (`400`,
    /// `403`, or `409`): a reason that will not change.
    Refused(u16),
    /// A refused link at storage, `429`, a network error, a timeout, or
    /// any other answer: tried again later.
    Retry,
}

#[derive(Debug, Default)]
struct QueueState {
    entries: BTreeMap<u64, EntryMeta>,
    /// Entries handed out by [`UploadQueue::take_due`] and not finished.
    taken: BTreeSet<u64>,
    bytes: u64,
    next_seq: u64,
}

/// The upload queue over a [`QueueStore`], shared by whoever computes
/// sections and whoever sends them.
pub struct UploadQueue {
    store: Box<dyn QueueStore>,
    state: Mutex<QueueState>,
    cap: u64,
    stats: Arc<WorkerStats>,
}

impl std::fmt::Debug for UploadQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadQueue")
            .field("cap", &self.cap)
            .field("len", &self.len())
            .finish()
    }
}

impl UploadQueue {
    /// The queue in `store`, with whatever it already holds, capped at
    /// `cap` bytes, counting into `stats`.
    pub fn open(store: Box<dyn QueueStore>, cap: u64, stats: Arc<WorkerStats>) -> UploadQueue {
        let mut state = QueueState::default();
        for m in store.load() {
            state.bytes += m.size;
            state.next_seq = state.next_seq.max(m.seq + 1);
            state.entries.insert(m.seq, m);
        }
        let q = UploadQueue {
            store,
            state: Mutex::new(state),
            cap,
            stats,
        };
        q.publish(&q.state.lock().expect("upload queue"));
        q
    }

    /// An in-memory queue of `cap` bytes ([`MemoryStore`]).
    pub fn in_memory(cap: u64, stats: Arc<WorkerStats>) -> UploadQueue {
        UploadQueue::open(Box::<MemoryStore>::default(), cap, stats)
    }

    fn publish(&self, s: &QueueState) {
        self.stats.set_queued(s.entries.len() as u64, s.bytes);
    }

    fn forget(&self, s: &mut QueueState, seq: u64) {
        if let Some(m) = s.entries.remove(&seq) {
            s.bytes -= m.size;
            self.store.remove(seq);
        }
        s.taken.remove(&seq);
    }

    /// Queues a computed section of `job` for `build_id`, due at
    /// `now_utc_ms`. A job that must not be shared is ignored. While the
    /// queue would pass its cap the oldest entry not being sent is
    /// dropped and counted.
    pub fn push(&self, job: &ComputeJob, bytes: &[u8], build_id: &str, now_utc_ms: i64) {
        if !job.share {
            return;
        }
        let mut s = self.state.lock().expect("upload queue");
        let size = bytes.len() as u64;
        if size > self.cap {
            self.stats.upload_dropped_full();
            return;
        }
        while s.bytes + size > self.cap {
            let oldest = s.entries.keys().copied().find(|k| !s.taken.contains(k));
            let Some(oldest) = oldest else { break };
            self.forget(&mut s, oldest);
            self.stats.upload_dropped_full();
        }
        if s.bytes + size > self.cap {
            self.stats.upload_dropped_full();
            return;
        }
        let meta = EntryMeta::of(s.next_seq, job, bytes, build_id, now_utc_ms);
        if let Err(e) = self.store.put(&meta, bytes) {
            tracing::warn!("could not queue a section for upload: {e}");
            self.stats.upload_dropped_full();
            return;
        }
        s.next_seq += 1;
        s.bytes += size;
        s.entries.insert(meta.seq, meta);
        self.stats.upload_offered();
        self.publish(&s);
    }

    /// Drops every entry not being sent whose build is not `active`.
    /// Returns how many were dropped.
    pub fn drop_other_builds(&self, active: &str) -> usize {
        let mut s = self.state.lock().expect("upload queue");
        let stale: Vec<u64> = (s.entries.values())
            .filter(|m| m.build_id != active && !s.taken.contains(&m.seq))
            .map(|m| m.seq)
            .collect();
        for seq in &stale {
            self.forget(&mut s, *seq);
            self.stats.upload_dropped_build();
        }
        self.publish(&s);
        stale.len()
    }

    /// Up to `max` entries due at `now_utc_ms` that are not being sent,
    /// oldest first, all of one build (the oldest due entry's). They are
    /// marked as being sent until [`UploadQueue::finish`] or
    /// [`UploadQueue::release`].
    pub fn take_due(&self, now_utc_ms: i64, max: usize) -> Vec<EntryMeta> {
        let mut s = self.state.lock().expect("upload queue");
        let mut out: Vec<EntryMeta> = Vec::new();
        for m in s.entries.values() {
            if out.len() >= max {
                break;
            }
            if s.taken.contains(&m.seq) || m.next_try_utc_ms > now_utc_ms {
                continue;
            }
            if out.first().is_some_and(|f| f.build_id != m.build_id) {
                continue;
            }
            out.push(m.clone());
        }
        for m in &out {
            s.taken.insert(m.seq);
        }
        out
    }

    /// The bytes of entry `seq`; `None` when they are gone, and then the
    /// entry is dropped.
    pub fn bytes(&self, seq: u64) -> Option<Vec<u8>> {
        let b = self.store.bytes(seq);
        if b.is_none() {
            let mut s = self.state.lock().expect("upload queue");
            self.forget(&mut s, seq);
            self.publish(&s);
        }
        b
    }

    /// Records what became of a try of entry `seq` at `now_utc_ms`.
    pub fn finish(&self, seq: u64, outcome: UploadOutcome, now_utc_ms: i64) {
        let mut s = self.state.lock().expect("upload queue");
        match outcome {
            UploadOutcome::Sent => self.stats.upload_sent(),
            UploadOutcome::AlreadyStored => self.stats.upload_already_stored(),
            UploadOutcome::Refused(status) => self.stats.upload_refused(status),
            UploadOutcome::Retry => {
                s.taken.remove(&seq);
                if let Some(m) = s.entries.get_mut(&seq) {
                    m.tries += 1;
                    m.next_try_utc_ms = now_utc_ms + backoff_ms(m.tries);
                    self.store.update(m);
                    self.stats.upload_retried();
                }
                return;
            }
        }
        self.forget(&mut s, seq);
        self.publish(&s);
    }

    /// Puts entry `seq` back unsent, without counting a try (the budget
    /// went to 0 before it was sent).
    pub fn release(&self, seq: u64) {
        self.state.lock().expect("upload queue").taken.remove(&seq);
    }

    /// The earliest next try time of an entry not being sent, UTC
    /// milliseconds, or `None` when none waits.
    pub fn next_due(&self) -> Option<i64> {
        let s = self.state.lock().expect("upload queue");
        (s.entries.values())
            .filter(|m| !s.taken.contains(&m.seq))
            .map(|m| m.next_try_utc_ms)
            .min()
    }

    /// Entries waiting or being sent.
    pub fn len(&self) -> usize {
        self.state.lock().expect("upload queue").entries.len()
    }

    /// `true` when nothing waits.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes waiting or being sent.
    pub fn total_bytes(&self) -> u64 {
        self.state.lock().expect("upload queue").bytes
    }

    /// The cap, bytes.
    pub fn cap(&self) -> u64 {
        self.cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::module_io::ModuleRequest;

    pub(crate) fn job(i: u8, share: bool) -> ComputeJob {
        ComputeJob {
            address: [i; 32],
            layer: "l".into(),
            share,
            module: [0; 32],
            manifest: None,
            request: ModuleRequest {
                origin_utc_ms: 0,
                span_seconds: 0,
                span_index: 0,
                key: "1-0-0-0-0".parse().unwrap(),
            },
            slots: Vec::new(),
            frames: Vec::new(),
            frames_per_slot: Vec::new(),
            inputs_sha256: None,
        }
    }

    #[test]
    fn a_full_queue_drops_its_oldest_and_counts_it() {
        let stats = WorkerStats::new();
        let q = UploadQueue::in_memory(20, Arc::clone(&stats));
        q.push(&job(1, true), &[1; 10], "b", 0);
        q.push(&job(2, true), &[2; 10], "b", 0);
        q.push(&job(3, true), &[3; 10], "b", 0);
        q.push(&job(4, false), &[4; 10], "b", 0);
        let due = q.take_due(0, 64);
        assert_eq!(
            due.iter().map(|m| m.address[0]).collect::<Vec<_>>(),
            vec![2, 3]
        );
        let n = stats.snapshot();
        assert_eq!((n.uploads_queued, n.uploads_queued_bytes), (2, 20));
        assert_eq!((n.uploads_offered, n.uploads_dropped_full), (3, 1));
    }

    #[test]
    fn outcomes_remove_or_back_off() {
        let stats = WorkerStats::new();
        let q = UploadQueue::in_memory(1000, Arc::clone(&stats));
        for i in 0..4 {
            q.push(&job(i, true), &[i; 4], "b", 0);
        }
        let due = q.take_due(0, 64);
        assert_eq!(due.len(), 4);
        assert!(
            q.take_due(0, 64).is_empty(),
            "taken entries are not handed out twice"
        );
        q.finish(due[0].seq, UploadOutcome::Sent, 0);
        q.finish(due[1].seq, UploadOutcome::AlreadyStored, 0);
        q.finish(due[2].seq, UploadOutcome::Refused(409), 0);
        q.finish(due[3].seq, UploadOutcome::Retry, 1000);
        assert_eq!(q.len(), 1);
        assert!(q.take_due(2999, 64).is_empty());
        let again = q.take_due(3000, 64);
        assert_eq!(again[0].tries, 1);
        q.finish(again[0].seq, UploadOutcome::Retry, 3000);
        assert_eq!(q.next_due(), Some(7000));
        let n = stats.snapshot();
        assert_eq!(
            (
                n.uploads_sent,
                n.uploads_already_stored,
                n.uploads_refused,
                n.uploads_retried,
                n.inputs_conflicts
            ),
            (1, 1, 1, 2, 1)
        );
    }

    #[test]
    fn a_batch_is_one_build_and_old_builds_are_dropped() {
        let stats = WorkerStats::new();
        let q = UploadQueue::in_memory(1000, Arc::clone(&stats));
        q.push(&job(1, true), &[1], "old", 0);
        q.push(&job(2, true), &[2], "new", 0);
        assert_eq!(q.take_due(0, 64).len(), 1);
        let q = UploadQueue::in_memory(1000, Arc::clone(&stats));
        q.push(&job(1, true), &[1], "old", 0);
        q.push(&job(2, true), &[2], "new", 0);
        assert_eq!(q.drop_other_builds("new"), 1);
        assert_eq!(q.take_due(0, 64)[0].address, [2; 32]);
    }

    #[test]
    fn backoff_doubles_up_to_five_minutes() {
        let waits: Vec<i64> = (1..=10).map(backoff_ms).collect();
        assert_eq!(&waits[..4], &[2_000, 4_000, 8_000, 16_000]);
        assert_eq!(waits[9], MAX_RETRY_MS);
    }

    #[test]
    fn a_link_hold_doubles_takes_retry_after_and_clears() {
        let mut h = LinkHold::default();
        assert_eq!(h.held_until(0), None);
        assert_eq!(h.limited(1_000, None), 3_000);
        assert_eq!(h.held_until(2_999), Some(3_000));
        assert_eq!(h.held_until(3_000), None);
        assert_eq!(h.limited(3_000, None), 7_000);
        assert_eq!(h.limited(7_000, Some(30_000)), 37_000);
        assert_eq!(h.limited(0, Some(0)), MIN_RETRY_AFTER_MS);
        for _ in 0..20 {
            h.limited(0, None);
        }
        assert_eq!(h.held_until(0), Some(MAX_RETRY_MS));
        h.clear();
        assert_eq!((h.held_until(0), h.in_a_row()), (None, 0));
        assert_eq!(h.limited(0, None), FIRST_RETRY_MS);
    }

    #[test]
    fn metadata_round_trips_as_text() {
        let mut m = EntryMeta::of(7, &job(9, true), b"abc", "build one", 42);
        m.inputs_sha256 = Some([3; 32]);
        m.layer = "a layer\nwith a line".into();
        assert_eq!(EntryMeta::decode(&m.encode()), Some(m));
        assert_eq!(EntryMeta::decode("seq 1\n"), None);
    }
}
