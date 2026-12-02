//! The upload queue end to end against the mock hub and its mock storage
//! (`client-compute.md` sections 2.5 and 2.8): links in batches, uploads
//! straight to storage with the link's headers, retries, and the queue on
//! disk across a restart, and the whole lane held while the links route
//! answers `429`.

mod common;

use gx_core::key::{CellKey, ChunkKey};
use gx_core::matter::{encode, Compression, Section};
use gx_core::units::Meters;
use gx_worker::ComputeJob;
use renderer::config::ApiKey;
use renderer::hub::{HubClient, Kept};
use renderer::mock_hub::{
    example_matter_layer, registry_layer, MockHub, MockHubOptions, MOCK_API_KEY, MOCK_SPACE_ID,
};
use renderer::protocol::Routes;
use renderer::stream::{Fetcher, FetcherOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const EXAMPLE_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module/module.wasm"
));

/// Deep enough for thousands of distinct keys (`8^4` cells per frame).
const DEPTH: u8 = 4;

fn space() -> MockHubOptions {
    let (matter, tiles) = example_matter_layer(
        "matter",
        EXAMPLE_MODULE,
        &[
            (common::ROOT, common::ROOT_EXTENT),
            (common::CHILD, common::CHILD_EXTENT),
        ],
        DEPTH,
        20.0,
        6000.0,
    );
    MockHubOptions::new(
        vec![registry_layer("frames", &common::registry_bytes()), matter],
        tiles,
    )
}

fn cache_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gx-upload-queue-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let mut q = d.as_os_str().to_owned();
    q.push("-uploads");
    let _ = std::fs::remove_dir_all(PathBuf::from(q));
    d
}

fn connect(rt: &tokio::runtime::Runtime, hub: &MockHub, cache: Option<&PathBuf>) -> Fetcher {
    let kept = cache.and_then(|d| Kept::new(d, MOCK_SPACE_ID));
    let client = rt
        .block_on(HubClient::open_kept(
            Routes::new(&hub.url(), None, MOCK_SPACE_ID),
            ApiKey::new(MOCK_API_KEY),
            None,
            kept,
        ))
        .expect("the mock hub answers");
    rt.block_on(client.sync_clock()).expect("clock");
    let cache = cache.map(|d| Arc::new(gx_worker::DiskCache::open(d, 1 << 30).unwrap()));
    Fetcher::new(
        rt.handle().clone(),
        Arc::new(client),
        FetcherOptions {
            cache,
            worker_threads: 1,
            ..FetcherOptions::default()
        },
    )
    .unwrap()
}

/// `n` jobs of the matter layer at distinct keys, with valid (empty)
/// sections.
fn jobs(f: &Fetcher, hub: &MockHub, n: usize) -> Vec<(ComputeJob, Vec<u8>)> {
    let build = f.build();
    let layer = build.layer_by_id("matter").unwrap();
    let origin = hub.origin_utc_ms().unwrap_or(0);
    let side = 1u32 << DEPTH;
    (0..n)
        .map(|i| {
            let i = i as u32;
            let (frame, extent, j) = if i < side * side * side {
                (common::ROOT, common::ROOT_EXTENT, i)
            } else {
                (common::CHILD, common::CHILD_EXTENT, i - side * side * side)
            };
            let key =
                CellKey::new(frame, DEPTH, j % side, (j / side) % side, j / side / side).unwrap();
            let job = build
                .layer_job(layer, ChunkKey::Cell(key), 0, origin, &Default::default())
                .unwrap();
            let g = key.geometry(Meters::new(extent));
            let bytes = encode(
                &Section::empty(key, g.origin, g.edge).unwrap(),
                Compression::None,
            );
            (job, bytes)
        })
        .collect()
}

fn wait_until(what: &str, seconds: u64, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(seconds),
            "timed out: {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_burst_of_2000_sections_all_reach_storage() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 2000);
    let start = Instant::now();
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    wait_until("the burst is sent", 120, || {
        f.stats().worker.uploads_queued == 0
    });
    let elapsed = start.elapsed();
    let s = f.stats().worker;
    let n = hub.counts();
    eprintln!("2000 sections sent in {elapsed:?}: {s:?}");
    assert_eq!((s.uploads_sent, s.uploads_dropped_full), (2000, 0), "{s:?}");
    assert_eq!(n.staging_accepted, 2000, "{n:?}");
    assert_eq!(n.uploads_stored, 2000, "every upload validated: {n:?}");
    assert!(s.link_requests >= 2000 / 64, "{s:?}");
    assert_eq!(
        n.links_signed, 2000,
        "one link each, nothing retried: {n:?}"
    );
    let stored = hub.sections();
    assert!(all
        .iter()
        .all(|(j, _)| stored.contains_key(&j.address_hex())));
}

#[test]
fn a_client_closed_mid_burst_sends_the_rest_when_it_starts_again() {
    let dir = cache_dir("restart");
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let a = connect(&rt, &hub, Some(&dir));
    let all = jobs(&a, &hub, 600);
    for (job, bytes) in &all {
        a.offer_upload(job, bytes);
    }
    wait_until("some are sent", 60, || hub.counts().staging_accepted >= 64);
    drop(a);
    std::thread::sleep(Duration::from_millis(300));
    let sent_before = hub.counts().staging_accepted;
    assert!(sent_before < 600, "closed mid-burst: {sent_before}");
    let b = connect(&rt, &hub, Some(&dir));
    let left = b.stats().worker.uploads_queued;
    assert!(left > 0, "the rest survived on disk");
    wait_until("the rest is sent", 60, || {
        b.stats().worker.uploads_queued == 0
    });
    let stored = hub.sections();
    assert!(
        all.iter()
            .all(|(j, _)| stored.contains_key(&j.address_hex())),
        "every section reached storage"
    );
    eprintln!("sent before the close {sent_before}, after the restart {left} waited");
}

#[test]
fn an_expired_link_is_replaced_and_the_section_sent() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    hub.set_link_ttl_ms(-1_000);
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 3);
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    wait_until("storage refuses the expired links", 30, || {
        hub.counts().staging_refused >= 3
    });
    hub.set_link_ttl_ms(3_600_000);
    wait_until("the sections are sent with new links", 30, || {
        f.stats().worker.uploads_queued == 0
    });
    let s = f.stats().worker;
    assert_eq!((s.uploads_sent, s.uploads_refused), (3, 0), "{s:?}");
    assert!(s.uploads_retried >= 3, "{s:?}");
    assert_eq!(hub.counts().uploads_stored, 3);
}

#[test]
fn stored_sections_are_not_sent_and_a_different_hash_is_reported() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 2);
    hub.replace_section(&all[0].0.address_hex(), all[0].1.clone());
    hub.replace_section(&all[1].0.address_hex(), vec![1, 2, 3]);
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    wait_until("both are done", 30, || f.stats().worker.uploads_queued == 0);
    let s = f.stats().worker;
    let n = hub.counts();
    assert_eq!((s.uploads_already_stored, s.uploads_sent), (2, 0), "{s:?}");
    assert_eq!((n.links_stored, n.staging_accepted), (2, 0), "{n:?}");
    wait_until("the different hash is reported", 30, || {
        hub.counts().checks_disputed == 1
    });
    assert_eq!(hub.counts().checks_matched, 0);
}

#[test]
fn refused_sections_are_dropped() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let mut all = jobs(&f, &hub, 2);
    all[0].0.address = [7; 32];
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    wait_until("both are done", 30, || f.stats().worker.uploads_queued == 0);
    let s = f.stats().worker;
    assert_eq!((s.uploads_refused, s.uploads_sent), (1, 1), "{s:?}");
    assert_eq!(s.uploads_retried, 0, "a refusal is never tried again");
}

#[test]
fn entries_of_another_build_are_dropped() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 3);
    for (job, bytes) in &all[..2] {
        f.upload_queue().push(job, bytes, "an-old-build", 0);
    }
    f.offer_upload(&all[2].0, &all[2].1);
    wait_until("the queue empties", 30, || {
        f.stats().worker.uploads_queued == 0
    });
    let s = f.stats().worker;
    assert_eq!((s.uploads_dropped_build, s.uploads_sent), (2, 1), "{s:?}");
    assert_eq!(hub.counts().links_signed, 1);
}

#[test]
fn nothing_is_sent_at_a_compute_budget_of_0() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut f = connect(&rt, &hub, None);
    f.set_compute_budget(0);
    let all = jobs(&f, &hub, 10);
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    std::thread::sleep(Duration::from_millis(500));
    let n = hub.counts();
    assert_eq!((n.link_requests, n.staging_accepted), (0, 0), "{n:?}");
    assert_eq!(f.stats().worker.uploads_queued, 10);
    f.set_compute_budget(1);
    wait_until("sent once the budget is back", 30, || {
        f.stats().worker.uploads_queued == 0
    });
    assert_eq!(f.stats().worker.uploads_sent, 10);
}

/// The brief's case: the key is over its link limit for 20 s while new
/// sections keep arriving due at once. The lane holds (2, 4, 8, 16 s), so
/// only a handful of links requests reach the hub in those 20 s, none of
/// them counts a try, and everything is sent once links come back.
#[test]
fn a_429_from_the_links_route_holds_the_whole_lane() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 200);
    let limited_ms = 20_000;
    hub.limit_links_for(limited_ms, None);
    let start = Instant::now();
    // A new section every 100 ms for the 20 s, each due at once.
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
        std::thread::sleep(Duration::from_millis(100));
    }
    let left = Duration::from_millis(limited_ms as u64).saturating_sub(start.elapsed());
    std::thread::sleep(left);
    let during = hub.counts().link_requests;
    let s = f.stats().worker;
    eprintln!(
        "links requests during {} s of 429: {during}; {s:?}",
        limited_ms / 1000
    );
    assert!(during <= 6, "at most a handful of links requests: {during}");
    assert!(
        s.upload_link_holds >= 1 && s.upload_link_holds <= during,
        "{s:?}"
    );
    assert_eq!((s.uploads_sent, s.uploads_retried), (0, 0), "{s:?}");
    wait_until("everything is sent once links come back", 60, || {
        f.stats().worker.uploads_queued == 0
    });
    let s = f.stats().worker;
    let n = hub.counts();
    eprintln!(
        "all sent {:?} after the start, {} links requests in all",
        start.elapsed(),
        n.link_requests
    );
    assert_eq!((s.uploads_sent, s.uploads_retried), (200, 0), "{s:?}");
    assert_eq!(n.uploads_stored, 200, "{n:?}");
}

/// The hub's `Retry-After` sets the hold instead of the doubling.
#[test]
fn retry_after_sets_the_hold() {
    assert_eq!(renderer::hub::retry_after_ms(" 7 "), Some(7_000));
    assert_eq!(renderer::hub::retry_after_ms("soon"), None);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let f = connect(&rt, &hub, None);
    let all = jobs(&f, &hub, 3);
    hub.limit_links_for(4_500, Some(3));
    let start = Instant::now();
    for (job, bytes) in &all {
        f.offer_upload(job, bytes);
    }
    wait_until("sent once links come back", 30, || {
        f.stats().worker.uploads_queued == 0
    });
    let elapsed = start.elapsed();
    let n = hub.counts();
    eprintln!(
        "sent after {elapsed:?} with {} links requests",
        n.link_requests
    );
    // Asked at 0 and 3 s (both 429), then at 6 s: the doubling alone
    // would have asked at 0, 2, and 6 s.
    assert_eq!(n.link_requests, 3, "{n:?}");
    assert!(elapsed >= Duration::from_secs(6), "{elapsed:?}");
    assert_eq!(f.stats().worker.upload_link_holds, 2);
}
