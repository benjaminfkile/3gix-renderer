//! The client against the v2 mock hub and its storage, with the core
//! library's example module as the only compiler (`client-compute.md`
//! sections 1 to 8, `space-model.md` section 11's first two acceptance
//! points). The client decides every address from the build and asks the
//! hub no directions:
//!
//! - a first client with an empty cache finds nothing in storage (`404`),
//!   computes, caches, and uploads the registry and every section it needs;
//! - a second client with a fresh cache reads every one of them from
//!   storage and runs the module zero times, ending with the same matter;
//! - a third client reusing that cache, restarted from its kept startup,
//!   reads everything locally: no section read from storage, no compute,
//!   and no hub request but the background startup ones;
//! - a section storage does not have is computed and offered once with
//!   the section 2.5 headers, and stored; an unshared one is computed and
//!   never offered;
//! - a corrupted storage object is refused by the validator and computed
//!   instead;
//! - corrections (section 2.7): a corrected address is read from its
//!   object, a gone one is computed, and a stale cached copy is deleted;
//! - an epoch layer's sections take the manifest of their span (5.4);
//! - with a kept startup and the hub down, a view still completes;
//! - a newer active build is switched to once its description arrives,
//!   also one with a layer more or a layer fewer, without a restart, with
//!   and without a local cache;
//! - a revoked key's offers are counted as failed and never retried;
//! - with a hub that never answers uploads, every wanted compute still
//!   runs on the pool and finishes, and at most four uploads are in
//!   flight at once;
//! - two clients at once both compute what they need; the hub stores the
//!   first copy and matches the second; cells every layer is empty for
//!   need no request at all;
//! - check tasks (section 2.6): the client asks with `max` 4 and the
//!   view's keys as `near`, holds at most 4, recomputes each task once in
//!   the check lane and reports it once (`match`); a section the hub
//!   stores wrongly is reported `disputed` and drawn in the client's own
//!   version; no task is asked while computes for the view wait, nor at
//!   a compute budget of 0;
//! - a headless render against the mock hub, entered at now and at the
//!   origin, produces a non-empty image each time, saved as
//!   `target/tmp/mock-hub-home-now.png` and `target/tmp/mock-hub-home-origin.png`.
//!
//! The space has two layers: `frames`, a registry-only module declaring the
//! two frames of the shared scene (`common`), and `matter`, the example
//! module on every frame up to depth 1 with its source tiles.

mod common;

use gx_core::frames::FrameSystem;
use gx_core::key::{CellKey, ChunkKey};
use gx_core::units::Seconds;
use gx_worker::MAX_UPLOADS_IN_FLIGHT;
use renderer::app::{matter_step, render_headless_view, HeadlessRun};
use renderer::camera::Camera;
use renderer::config::{ApiKey, View};
use renderer::extract::default_threads;
use renderer::hub::{HubClient, Kept};
use renderer::mock_hub::{
    example_matter_layer, registry_layer, MockHub, MockHubOptions, MOCK_API_KEY, MOCK_SPACE_ID,
};
use renderer::protocol::Routes;
use renderer::seen::Seen;
use renderer::sim::{SimClock, Simulation};
use renderer::stream::{CellState, FetchEvent, Fetcher, FetcherOptions, FetcherStats};
use renderer::world::World;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const EXAMPLE_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module/module.wasm"
));

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

/// The deepest cell the matter layer fills.
const MATTER_DEPTH: u8 = 1;

fn space() -> MockHubOptions {
    space_with_registry(common::registry_bytes())
}

fn space_with_registry(registry: Vec<u8>) -> MockHubOptions {
    let (matter, tiles) = example_matter_layer(
        "matter",
        EXAMPLE_MODULE,
        &[
            (common::ROOT, common::ROOT_EXTENT),
            (common::CHILD, common::CHILD_EXTENT),
        ],
        MATTER_DEPTH,
        20.0,
        6000.0,
    );
    MockHubOptions::new(vec![registry_layer("frames", &registry), matter], tiles)
}

fn cache_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gx-renderer-cache-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

struct Client {
    fetcher: Fetcher,
    system: FrameSystem,
}

/// Connects a client to `hub`, with a cache in `cache` (or none), and
/// loads the registry.
fn connect(rt: &tokio::runtime::Runtime, hub: &MockHub, cache: Option<&PathBuf>) -> Client {
    // With a cache, the startup answers are kept under it and a client on
    // the same cache starts from them (`client-compute.md` section 2.3).
    let kept = cache.and_then(|d| Kept::new(d, MOCK_SPACE_ID));
    let client = rt
        .block_on(HubClient::open_kept(
            Routes::new(&hub.url(), None, MOCK_SPACE_ID),
            ApiKey::new(MOCK_API_KEY),
            None,
            kept,
        ))
        .expect("the mock hub answers");
    client.set_read_hint(hub.read_hint());
    let cache = cache.map(|d| Arc::new(gx_worker::DiskCache::open(d, 1 << 30).unwrap()));
    let mut fetcher = Fetcher::new(
        rt.handle().clone(),
        Arc::new(client),
        FetcherOptions {
            cache,
            worker_threads: 2,
            ..FetcherOptions::default()
        },
    )
    .unwrap();
    let system = fetcher.load_registry(Duration::from_secs(60)).unwrap();
    Client { fetcher, system }
}

/// Streams the `Home` view's selection and pinned cells until every one is
/// resolved, then waits for the uploads to finish. Returns the world.
fn stream_home(c: &mut Client) -> World {
    let world = settle_home(c);
    let start = Instant::now();
    while c.fetcher.stats().worker.uploads_queued > 0 {
        assert!(start.elapsed() < Duration::from_secs(30), "uploads hang");
        std::thread::sleep(Duration::from_millis(10));
    }
    world
}

/// Streams the `Home` view's selection and pinned cells until every one is
/// resolved, without waiting for uploads. Returns the world.
fn settle_home(c: &mut Client) -> World {
    let mut camera = Camera::home(&c.system);
    camera.update_parent(&c.system);
    let mut world = World::new(default_threads());
    let start = Instant::now();
    let seen = Seen::instant(&c.system, &camera);
    loop {
        let now = start.elapsed().as_secs_f64();
        matter_step(&mut world, &mut c.fetcher, &seen, (WIDTH, HEIGHT), now);
        if world.settled() {
            break;
        }
        assert!(now < 90.0, "the view did not settle");
        c.fetcher.wait_for_events(Duration::from_millis(20));
    }
    world
}

/// The composited matter of every ready cell, as sample densities, so two
/// runs can be compared.
fn matter(world: &World) -> BTreeMap<CellKey, Vec<f64>> {
    world
        .cache()
        .entries()
        .filter_map(|(k, e)| match &e.state {
            CellState::Ready(cell) => {
                let s = cell.section.samples()?;
                Some((*k, (0..s.len()).map(|i| s.density(i).value()).collect()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn first_run_computes_and_uploads_second_run_streams_with_zero_module_runs() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    assert_eq!(
        hub.origin_utc_ms(),
        None,
        "no origin before the first client"
    );

    // First client: everything is computed here and uploaded.
    let dir_a = cache_dir("a");
    let mut a = connect(&rt, &hub, Some(&dir_a));
    assert!(
        hub.origin_utc_ms().is_some(),
        "the first clock request sets the origin"
    );
    assert_eq!(a.system.tree().frames().len(), 2);
    // The matter layer's config raises both frames to its depth.
    for f in a.system.tree().frames() {
        assert_eq!(f.max_depth, MATTER_DEPTH, "frame {}", f.frame_id);
    }
    let world_a = stream_home(&mut a);
    let sa: FetcherStats = a.fetcher.stats();
    let after_a = hub.counts();
    let cells_a = matter(&world_a);
    assert!(!cells_a.is_empty(), "the view has matter");
    // Every address storage did not have was computed here, uploaded, and
    // stored; nothing was read from storage, and no directions were asked.
    let misses = after_a.section_misses;
    assert!(misses >= 3, "{after_a:?}");
    assert_eq!(after_a.directions_requests, 0);
    assert_eq!(hub.hub_requests().get("directions"), None);
    assert_eq!(sa.directions.directions_requests, 0);
    assert_eq!(after_a.uploads_stored, misses, "{after_a:?}");
    assert_eq!(after_a.uploads_refused, 0);
    assert_eq!(sa.worker.sections_computed, misses);
    assert_eq!(sa.worker.uploads_offered, misses);
    assert_eq!(sa.worker.uploads_sent, misses);
    assert_eq!(
        sa.worker.uploads_retried + sa.worker.uploads_dropped_full,
        0
    );
    assert!(sa.worker.link_requests >= 1, "{sa:?}");
    assert_eq!(
        sa.worker.modules_loaded, 2,
        "the registry module and the example module"
    );
    assert_eq!(sa.worker.module_runs, 2 * misses);
    assert_eq!(
        sa.directions.sections_from_storage + sa.directions.sections_cached,
        0
    );
    assert_eq!(after_a.section_reads, 0);
    // Every tile the module read was fetched once and cached.
    assert!(
        after_a.source_reads >= 1 && after_a.manifest_reads == 1,
        "{after_a:?}"
    );
    let stored = hub.sections();
    assert_eq!(stored.len() as u64, after_a.uploads_stored);
    drop(a);

    // Second client, fresh cache: everything comes from storage, the
    // module never runs.
    let dir_b = cache_dir("b");
    let mut b = connect(&rt, &hub, Some(&dir_b));
    let world_b = stream_home(&mut b);
    let sb = b.fetcher.stats();
    let after_b = hub.counts();
    assert_eq!(sb.worker.module_runs, 0, "{sb:?}");
    assert_eq!(sb.worker.modules_loaded, 0);
    assert_eq!(sb.worker.sections_computed, 0);
    assert_eq!(sb.directions.sections_from_storage, stored.len() as u64);
    assert_eq!(after_b.section_misses, after_a.section_misses);
    assert_eq!(after_b.uploads_stored, after_a.uploads_stored);
    assert_eq!(
        after_b.module_reads, after_a.module_reads,
        "no module fetched"
    );
    assert_eq!(after_b.section_reads, stored.len() as u64);
    assert_eq!(matter(&world_b), cells_a, "the same matter either way");
    drop(b);

    // Third client on the second's cache, restarted from its kept startup:
    // nothing leaves the machine but the background startup requests.
    let requests = hub.hub_requests();
    let started = Instant::now();
    let mut c = connect(&rt, &hub, Some(&dir_b));
    assert!(c.fetcher.client().started_from_kept());
    let world_c = stream_home(&mut c);
    let ready = started.elapsed();
    let sc = c.fetcher.stats();
    assert_eq!(sc.directions.sections_cached, stored.len() as u64);
    assert_eq!(sc.directions.sections_from_storage, 0);
    assert_eq!(sc.worker.sections_computed, 0);
    assert_eq!(hub.counts().section_reads, after_b.section_reads);
    assert_eq!(hub.counts().section_misses, after_b.section_misses);
    assert_eq!(matter(&world_c), cells_a);
    let background = [
        "clock",
        "client-config",
        "build/active",
        "build",
        "check-tasks",
    ];
    let mut sent = BTreeMap::new();
    for (route, n) in hub.hub_requests() {
        let more = n - requests.get(&route).copied().unwrap_or(0);
        if more > 0 {
            assert!(background.contains(&route.as_str()), "{route}: {more}");
            sent.insert(route, more);
        }
    }
    println!(
        "restart over a full cache: ready in {:.3} s, hub requests {sent:?}, computes {}, \
         storage section reads {}",
        ready.as_secs_f64(),
        sc.worker.sections_computed,
        sc.directions.sections_from_storage
    );

    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

#[test]
fn missing_is_computed_and_offered_with_the_section_headers() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut a = connect(&rt, &hub, None);
    let world = stream_home(&mut a);
    assert!(!matter(&world).is_empty());
    let n = hub.counts();
    let s = a.fetcher.stats().worker;
    assert!(n.section_misses > 0);
    // The mock recomputes each address from `X-Layer`, `X-Key`, and
    // `X-Span-Index` and checks the body against `X-Content-Sha256`; any
    // wrong header is a refusal.
    assert_eq!(n.uploads_refused, 0, "{n:?}");
    assert_eq!(n.uploads_stored, n.section_misses, "{n:?}");
    assert_eq!(s.uploads_offered, n.section_misses);
    assert_eq!(
        (s.uploads_sent, s.uploads_retried, s.uploads_queued),
        (n.uploads_stored, 0, 0)
    );
}

#[test]
fn local_is_computed_and_never_offered() {
    let mut options = space();
    for l in &mut options.layers {
        if l.id == "matter" {
            l.shared = false;
        }
    }
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(options)).unwrap();
    let mut a = connect(&rt, &hub, None);
    let world = stream_home(&mut a);
    assert!(!matter(&world).is_empty());
    let n = hub.counts();
    let s = a.fetcher.stats();
    let local = s.directions.local_answers;
    assert!(local > 0, "{s:?}");
    // Only the shared registry layer's section was read from storage,
    // offered, and stored; the unshared layer is never read from storage.
    assert_eq!(n.section_misses, 1, "{n:?}");
    assert_eq!(s.worker.uploads_offered, 1);
    assert_eq!(n.uploads_stored, 1);
    assert_eq!(hub.sections().len(), 1);
    assert_eq!(s.worker.sections_computed, local + n.section_misses);
    drop(a);
    // A second client computes the local layer again.
    let mut b = connect(&rt, &hub, None);
    stream_home(&mut b);
    let sb = b.fetcher.stats();
    assert!(sb.worker.sections_computed > 0);
    assert_eq!(sb.worker.uploads_offered, 0);
}

/// The address of the frames layer's registry section.
fn registry_address() -> String {
    let frames = registry_layer("frames", &common::registry_bytes());
    gx_core::sha256::to_hex(&gx_core::address::section_address(
        &gx_core::sha256::sha256(&frames.module),
        None,
        0,
        0,
        0,
        &gx_core::key::ChunkKey::Registry,
    ))
}

/// A stored cell section of `hub`: its address and bytes.
fn a_stored_cell(hub: &MockHub, cells: &BTreeMap<CellKey, Vec<f64>>) -> (String, Vec<u8>) {
    hub.sections()
        .into_iter()
        .find(|(_, bytes)| {
            cells
                .keys()
                .any(|k| gx_core::matter::decode(k, bytes).is_ok())
        })
        .expect("a stored cell section")
}

#[test]
fn a_corrected_address_reads_its_object_a_gone_one_computes_and_stale_copies_go() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let dir = cache_dir("corrected");
    let cells = matter(&stream_home(&mut connect(&rt, &hub, Some(&dir))));
    // The hub settled two disputes (section 2.7): the frames layer's
    // registry has a later version at `sections/{address}.{sha256}`, and a
    // cell section is gone. Stored bytes are never overwritten.
    let address = registry_address();
    assert!(hub.sections().contains_key(&address));
    let replaced = gx_core::registry::encode(&common::registry_with_child_mass(2.0e3));
    assert_ne!(replaced, common::registry_bytes());
    let h = gx_core::sha256::to_hex(&gx_core::sha256::sha256(&replaced));
    hub.put_object(&format!("sections/{address}.{h}"), replaced.clone());
    let (gone, _) = a_stored_cell(&hub, &cells);
    hub.set_corrections(&format!(
        r#"{{"updatedUtcMs": 1, "sections": [
            {{"address": "{address}", "sha256": "{h}", "object": "sections/{address}.{h}"}},
            {{"address": "{gone}", "sha256": null, "object": null}}]}}"#
    ));
    let mut b = connect(&rt, &hub, Some(&dir));
    let world = stream_home(&mut b);
    let s = b.fetcher.stats();
    // The registry came from its object, the gone cell was computed, and
    // everything else from the cache.
    assert_eq!(s.directions.corrections_applied, 2, "{s:?}");
    assert_eq!(s.directions.sections_from_storage, 1, "{s:?}");
    assert_eq!(s.worker.sections_computed, 1, "{s:?}");
    assert_eq!(matter(&world), cells);
    let cache = gx_worker::DiskCache::open(&dir, 1 << 30).unwrap();
    assert_eq!(
        cache.get(gx_worker::BlobKind::Section, &address).as_deref(),
        Some(&replaced[..]),
        "the stale cached copy was deleted and the later version cached"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupted_storage_object_is_refused_and_computed() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let cells = matter(&stream_home(&mut connect(&rt, &hub, None)));
    let stored = hub.sections().len() as u64;
    let (address, bytes) = a_stored_cell(&hub, &cells);
    let mut broken = bytes.clone();
    let n = broken.len();
    broken.truncate(n / 2);
    hub.replace_section(&address, broken);
    let dir = cache_dir("corrupted");
    let mut b = connect(&rt, &hub, Some(&dir));
    let world = stream_home(&mut b);
    let s = b.fetcher.stats();
    assert_eq!(s.directions.sections_from_storage, stored - 1, "{s:?}");
    assert_eq!(s.worker.sections_computed, 1, "{s:?}");
    assert_eq!(matter(&world), cells, "the computed section is drawn");
    let cache = gx_worker::DiskCache::open(&dir, 1 << 30).unwrap();
    assert_eq!(
        cache.get(gx_worker::BlobKind::Section, &address).as_deref(),
        Some(&bytes[..]),
        "the computed section is cached by address"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn with_a_kept_startup_and_the_hub_down_a_view_completes() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let cells = matter(&stream_home(&mut connect(&rt, &hub, None)));
    // A second client keeps its startup on a cache of its own, then the
    // hub goes down; storage keeps serving.
    let dir = cache_dir("down");
    drop(connect(&rt, &hub, Some(&dir)));
    let _ = std::fs::remove_dir_all(dir.join("section"));
    hub.set_hub_down(true);
    let mut c = connect(&rt, &hub, Some(&dir));
    assert!(c.fetcher.client().started_from_kept());
    let world = stream_home(&mut c);
    assert_eq!(matter(&world), cells);
    let s = c.fetcher.stats();
    assert!(s.directions.sections_from_storage > 0, "{s:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn storage_answering_502_for_every_read_still_completes_the_view_by_computing() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let cells = matter(&stream_home(&mut connect(&rt, &hub, None)));
    // Every section is stored now; storage answers `502` for each read.
    hub.fail_section_reads(true);
    let mut c = connect(&rt, &hub, None);
    let world = stream_home(&mut c);
    assert_eq!(matter(&world), cells);
    let s = c.fetcher.stats();
    assert!(s.directions.reads_failed > 0, "{s:?}");
    assert!(s.directions.sections_computed > 0, "{s:?}");
    assert_eq!(s.directions.sections_from_storage, 0, "{s:?}");
}

#[test]
fn a_newer_active_build_is_switched_to_once_its_description_arrives() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let dir = cache_dir("switch");
    let mut c = connect(&rt, &hub, Some(&dir));
    let mut world = stream_home(&mut c);
    let cells = matter(&world);
    let mut next = hub.build();
    next.build_id = "00000000-0000-0000-0000-0000000000b2".into();
    hub.publish_build(next.clone());
    rt.block_on(c.fetcher.client().check_active_build())
        .expect("the active build is read");
    // Taken at the next pump, and kept for the next start; what is drawn
    // stays drawn.
    let mut camera = Camera::home(&c.system);
    camera.update_parent(&c.system);
    let seen = Seen::instant(&c.system, &camera);
    let start = Instant::now();
    while c.fetcher.build().build_id != next.build_id {
        assert!(start.elapsed() < Duration::from_secs(30), "no switch");
        matter_step(
            &mut world,
            &mut c.fetcher,
            &seen,
            (WIDTH, HEIGHT),
            start.elapsed().as_secs_f64(),
        );
        c.fetcher.wait_for_events(Duration::from_millis(20));
    }
    assert_eq!(matter(&world), cells);
    assert_eq!(c.fetcher.stats().worker.jobs_failed, 0);
    let kept = Kept::new(&dir, MOCK_SPACE_ID).unwrap();
    assert_eq!(kept.active_build().as_deref(), Some(next.build_id.as_str()));
    assert_eq!(kept.build(&next.build_id), Some(next));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The shared space with a third layer, `dust`: the example module again
/// with made-up values of its own, so its sections have their own
/// addresses.
fn space_with_dust() -> MockHubOptions {
    let mut options = space();
    let (dust, tiles) = example_matter_layer(
        "dust",
        EXAMPLE_MODULE,
        &[
            (common::ROOT, common::ROOT_EXTENT),
            (common::CHILD, common::CHILD_EXTENT),
        ],
        MATTER_DEPTH,
        7.0,
        900.0,
    );
    options.layers.push(dust);
    options.sources.extend(tiles);
    options
}

/// The layer indices held by every ready cell of `world`, merged.
fn drawn_layers(world: &World) -> std::collections::BTreeSet<usize> {
    world
        .cache()
        .entries()
        .filter_map(|(_, e)| match &e.state {
            CellState::Ready(cell) => Some(cell.layers.iter().map(|(l, _)| *l)),
            _ => None,
        })
        .flatten()
        .collect()
}

/// A client settles on a build, the hub's active build becomes one with
/// the `dust` layer added (`add`) or removed, and after one active-build
/// poll the client switches without a restart and settles again with the
/// new layer list drawn (`client-compute.md` section 2.3). With `cached`
/// the client reads its local cache before storage; without, memory and
/// storage alone.
fn switch_to_another_number_of_layers(add: bool, cached: bool) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space_with_dust())).unwrap();
    let with_dust = hub.build();
    let mut without_dust = with_dust.clone();
    without_dust.layers.retain(|l| l.layer != "dust");
    let (mut first, mut next) = if add {
        (without_dust, with_dust)
    } else {
        (with_dust, without_dust)
    };
    first.build_id = "00000000-0000-0000-0000-0000000000c1".into();
    next.build_id = "00000000-0000-0000-0000-0000000000c2".into();
    hub.publish_build(first.clone());
    let dir = cache_dir(&format!("layers-{add}"));
    let mut c = connect(&rt, &hub, cached.then_some(&dir));
    assert_eq!(c.fetcher.build().build_id, first.build_id);
    let mut world = settle_home(&mut c);
    // The indices of the layers with matter, in `build`.
    let with_matter = |build: &renderer::protocol::BuildDescription| {
        (build.layers.iter().enumerate())
            .filter(|(_, l)| l.layer != "frames")
            .map(|(i, _)| i)
            .collect::<std::collections::BTreeSet<usize>>()
    };
    assert_eq!(
        first.layers.len() + 1,
        next.layers.len() + 2 * usize::from(!add)
    );
    assert_eq!(drawn_layers(&world), with_matter(&first));
    let cells_before = matter(&world);
    let computed_before = c.fetcher.stats().worker.sections_computed;

    hub.publish_build(next.clone());
    rt.block_on(c.fetcher.client().check_active_build())
        .expect("the active build is read");
    let mut camera = Camera::home(&c.system);
    camera.update_parent(&c.system);
    let seen = Seen::instant(&c.system, &camera);
    let start = Instant::now();
    let mut switched = false;
    loop {
        let now = start.elapsed().as_secs_f64();
        matter_step(&mut world, &mut c.fetcher, &seen, (WIDTH, HEIGHT), now);
        switched |= c.fetcher.build().build_id == next.build_id;
        if switched && world.settled() && world.layer_view().ids.len() == next.layers.len() {
            break;
        }
        assert!(
            now < 90.0,
            "no switch ({switched}), or the view did not settle: {:?} {:?}",
            world.unsettled(),
            world.layer_view().ids
        );
        c.fetcher.wait_for_events(Duration::from_millis(20));
    }
    let ids: Vec<&str> = world.layer_view().ids.iter().map(String::as_str).collect();
    let next_ids: Vec<&str> = next.layers.iter().map(|l| l.layer.as_str()).collect();
    assert_eq!(ids, next_ids);
    // With `add`, the new layer is drawn; without, the gone one is not.
    assert_eq!(drawn_layers(&world), with_matter(&next));
    assert_ne!(
        matter(&world),
        cells_before,
        "the composite follows the layers"
    );
    let s = c.fetcher.stats();
    assert_eq!(s.worker.jobs_failed, 0, "{s:?}");
    assert_eq!(s.directions.keys_failed, 0, "{s:?}");
    let start = Instant::now();
    while c.fetcher.stats().worker.uploads_queued > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "uploads hang: {:?} {:?}",
            c.fetcher.stats().worker,
            hub.counts()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let n = hub.counts();
    assert_eq!(n.uploads_refused, 0, "{n:?}");
    // The matter layer's sections kept their addresses: none was computed
    // again, so only the new layer's sections were.
    let computed = s.worker.sections_computed - computed_before;
    if add {
        assert!(computed > 0, "the new layer is computed: {s:?}");
    } else {
        assert_eq!(computed, 0, "{s:?}");
    }
    drop(c);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_build_with_one_more_layer_is_switched_to_without_a_restart() {
    switch_to_another_number_of_layers(true, false);
}

#[test]
fn a_build_with_one_layer_fewer_is_switched_to_without_a_restart() {
    switch_to_another_number_of_layers(false, false);
}

#[test]
fn a_build_with_one_more_layer_is_switched_to_reading_the_local_cache_first() {
    switch_to_another_number_of_layers(true, true);
}

#[test]
fn a_build_with_one_layer_fewer_is_switched_to_reading_the_local_cache_first() {
    switch_to_another_number_of_layers(false, true);
}

#[test]
fn an_epoch_layer_reads_the_manifest_of_its_span() {
    // The matter layer, 60 s spans, names an epoch index of 600 s epochs:
    // the current epoch lists the layer's manifest, epoch 0 another one
    // no client could compute with. The mock checks each upload's address
    // against the layer's manifest, so a client that took the wrong one
    // would be refused, and could not compute at all.
    let mut options = space();
    let matter_layer = options
        .layers
        .iter_mut()
        .find(|l| l.id == "matter")
        .unwrap();
    matter_layer.span_seconds = 60;
    let manifest = gx_core::sha256::sha256(matter_layer.manifest.as_ref().unwrap());
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let index = gx_core::epochs::EpochIndex::new(
        600,
        vec![
            gx_core::epochs::Entry {
                epoch: 0,
                manifest: [0x5a; 32],
            },
            gx_core::epochs::Entry {
                epoch: now_s / 600,
                manifest,
            },
        ],
    )
    .unwrap();
    options
        .epochs
        .insert("matter".into(), gx_core::epochs::encode(&index));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(options)).unwrap();
    assert!(hub.build().layers[1].source_epochs.is_some());
    let mut c = connect(&rt, &hub, None);
    let world = stream_home(&mut c);
    assert!(!matter(&world).is_empty());
    let n = hub.counts();
    assert!(n.uploads_stored > 1, "{n:?}");
    assert_eq!(n.uploads_refused, 0, "{n:?}");
}

#[test]
fn a_revoked_key_is_refused_and_never_retried() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    hub.revoke();
    let mut a = connect(&rt, &hub, None);
    let world = stream_home(&mut a);
    assert!(!matter(&world).is_empty(), "drawing never waits on uploads");
    let n = hub.counts();
    let s = a.fetcher.stats().worker;
    assert_eq!(s.uploads_offered, n.section_misses);
    assert_eq!(s.uploads_refused, s.uploads_offered, "{s:?}");
    assert_eq!(n.uploads_refused, s.uploads_offered, "one try each");
    assert_eq!((s.uploads_queued, s.uploads_sent), (0, 0), "{s:?}");
    assert!(hub.sections().is_empty());
}

#[test]
fn a_hub_that_never_answers_uploads_holds_no_compute_thread() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    hub.hold_uploads();
    let mut a = connect(&rt, &hub, None);
    // Every missing section is computed on the pool's two threads while
    // the first uploads hang; with uploads on those threads the view
    // would never settle.
    let world = settle_home(&mut a);
    assert!(!matter(&world).is_empty(), "drawing never waits on uploads");
    let n = hub.counts();
    let s = a.fetcher.stats().worker;
    assert!(
        n.section_misses > MAX_UPLOADS_IN_FLIGHT as u64,
        "enough sections to fill the upload slots: {n:?}"
    );
    assert!(s.sections_computed >= n.section_misses, "{s:?}");
    assert_eq!(s.jobs_failed, 0, "{s:?}");
    assert_eq!(s.uploads_offered, n.section_misses, "{s:?}");
    // The first four reach the hub and hang there; the rest wait in the
    // lane.
    let start = Instant::now();
    while hub.counts().uploads_held < MAX_UPLOADS_IN_FLIGHT as u64 {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "uploads never started"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(200));
    let n = hub.counts();
    assert_eq!(n.most_uploads_held, MAX_UPLOADS_IN_FLIGHT as u64, "{n:?}");
    assert_eq!(n.uploads_stored + n.uploads_refused, 0, "{n:?}");
    let s = a.fetcher.stats().worker;
    assert_eq!(
        s.uploads_queued,
        s.uploads_offered - s.uploads_dropped_full,
        "{s:?}"
    );
    assert_eq!(s.uploads_sent + s.uploads_retried, 0, "{s:?}");
}

#[test]
fn two_clients_at_once_both_compute_and_the_hub_keeps_the_first() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = Arc::new(rt.block_on(MockHub::start(space())).unwrap());
    let rt = Arc::new(rt);
    let runs: Vec<_> = (0..2)
        .map(|_| {
            let (rt, hub) = (rt.clone(), hub.clone());
            std::thread::spawn(move || {
                let mut c = connect(&rt, &hub, None);
                let world = stream_home(&mut c);
                (matter(&world), c.fetcher.stats())
            })
        })
        .collect();
    let results: Vec<_> = runs.into_iter().map(|r| r.join().unwrap()).collect();
    let n = hub.counts();
    assert_eq!(results[0].0, results[1].0, "both see the same matter");
    let computed: u64 = results.iter().map(|r| r.1.worker.sections_computed).sum();
    let offered: u64 = results.iter().map(|r| r.1.worker.uploads_offered).sum();
    assert_eq!(computed, n.section_misses, "{n:?}");
    assert_eq!(offered, n.section_misses);
    assert_eq!(n.uploads_stored, hub.sections().len() as u64);
    // Deterministic modules: a second copy always matches the first.
    assert_eq!(
        n.uploads_stored + n.uploads_matched + n.links_stored,
        offered,
        "{n:?}"
    );
    assert_eq!((n.uploads_disputed, n.uploads_refused), (0, 0));
}

#[test]
fn empty_cells_need_no_request() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut c = connect(&rt, &hub, None);
    let before = hub.counts();
    let requests = hub.hub_request_total();
    let reads = hub.storage_reads();
    // 600 cells deeper than any layer fills: every layer is empty there,
    // decided from the build alone.
    let extent = c.system.tree().get(common::ROOT).unwrap().root_extent;
    let keys: Vec<CellKey> = (0..600)
        .map(|i| CellKey::new(common::ROOT, 5, i % 32, (i / 32) % 32, i / 1024).unwrap())
        .collect();
    for k in &keys {
        c.fetcher.request(*k, extent);
    }
    // Asking twice for a key in flight does nothing more.
    c.fetcher.request(keys[0], extent);
    let mut done = 0;
    let start = Instant::now();
    while done < keys.len() {
        for e in c.fetcher.wait(Duration::from_millis(50)) {
            if let FetchEvent::Completed { outcome, .. } = e {
                assert_eq!(outcome, renderer::stream::FetchOutcome::Decoded(None));
                done += 1;
            }
        }
        assert!(start.elapsed() < Duration::from_secs(30));
    }
    assert_eq!(hub.storage_reads(), reads, "no storage read");
    assert_eq!(hub.counts().section_misses, before.section_misses);
    let after = hub.hub_request_total();
    let background = hub.hub_requests();
    // Only background startup requests (the clock, the active build) may
    // have gone out meanwhile, never directions.
    assert_eq!(background.get("directions"), None, "{background:?}");
    assert!(after - requests <= 3, "{background:?}");
    assert_eq!(c.fetcher.stats().directions.directions_requests, 0);
}

#[test]
fn headless_render_at_now_and_at_the_origin() {
    // A space whose origin is 200 000 s ago, with the registry at epoch 0,
    // the origin, as every registry is (`matter-format.md` section 5).
    let origin_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
        - 200_000_000;
    let epoch = Seconds::new(0.0);
    let registry = common::registry_bytes();
    let mut options = space_with_registry(registry);
    options.origin_utc_ms = Some(origin_ms);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(options)).unwrap();
    let dir = cache_dir("render");
    let mut c = connect(&rt, &hub, Some(&dir));
    assert_eq!(c.system.tree().epoch(), epoch);
    assert_eq!(c.fetcher.origin_utc_ms(), Some(origin_ms));
    let run = HeadlessRun {
        overlay: false,
        wait_ready_seconds: Some(90.0),
        view: View::Home,
        ..HeadlessRun::home(WIDTH, HEIGHT)
    };
    for (name, at_origin) in [("now", false), ("origin", true)] {
        let now = gx_core::clock::universe_seconds(c.fetcher.now_utc_ms(), origin_ms);
        let clock = if at_origin {
            SimClock::starting_at(epoch, now, epoch, 1.0)
        } else {
            SimClock::at_now(epoch, now)
        }
        .with_origin_ms(origin_ms);
        let mut sim = Simulation::new(c.system.clone(), clock);
        if at_origin {
            assert_eq!(sim.time(), epoch);
        } else {
            assert!(sim.clock().is_at_now());
            assert!(sim.time() >= epoch + Seconds::new(200_000.0 - 60.0));
        }
        let frame = render_headless_view(&mut sim, Some(&mut c.fetcher), &run)
            .expect("a wgpu adapter, software is fine");
        assert!(frame.stats.ready, "{name}: every selected cell arrived");
        let m = &frame.stats.overlay.matter;
        assert!(m.modules_loaded == 2, "{name}: {m:?}");
        assert!(m.volumes_drawn > 0, "{name}: {m:?}");
        let lit = frame
            .image
            .rgba
            .chunks(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(lit > 100, "{name}: {lit} lit pixels");
        let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("mock-hub-home-{name}.png"));
        frame.image.write_png(&out).unwrap();
        let json = frame.stats.to_json();
        assert_eq!(json["modules_loaded"], 2);
        assert_eq!(json["at_now"], !at_origin);
        assert_eq!(m.directions_requests, 0, "addresses come from the build");
        assert!(json["hub_requests"].get("directions").is_none());
        // The budget statistics (`rendering.md` section 5.3): the view
        // settled, and the frame steps and selections were counted.
        let settle = json["settle_seconds"].as_f64().expect("settled");
        assert!(settle > 0.0 && settle <= json["stream_seconds"].as_f64().unwrap() + 1.0);
        assert!(json["frame_steps"].as_u64().unwrap() > 0);
        let p50 = json["frame_step_ms_p50"].as_f64().unwrap();
        let p95 = json["frame_step_ms_p95"].as_f64().unwrap();
        let max = json["frame_step_ms_max"].as_f64().unwrap();
        assert!(0.0 < p50 && p50 <= p95 && p95 <= max, "{p50} {p95} {max}");
        assert!(json["selection_rounds"].as_u64().unwrap() > 0);
        assert!(json["cells_requested_ahead"].as_u64().is_some());
    }
    assert!(c.fetcher.stats().worker.sections_computed > 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Waits until `n` check reports have been answered.
fn wait_for_reports(c: &mut Client, n: u64) {
    let start = Instant::now();
    loop {
        let w = c.fetcher.stats().worker;
        if w.checks_reported >= n {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "checks hang: {w:?}"
        );
        c.fetcher.wait_for_events(Duration::from_millis(20));
    }
}

/// Requests `cells` of the root frame until each has completed, then
/// waits until their uploads are done.
fn store_cells(c: &mut Client, cells: &[CellKey]) {
    for k in cells {
        c.fetcher
            .request(*k, gx_core::units::Meters::new(common::ROOT_EXTENT));
    }
    let mut left: std::collections::BTreeSet<CellKey> = cells.iter().copied().collect();
    let start = Instant::now();
    while !left.is_empty() {
        assert!(start.elapsed() < Duration::from_secs(120), "cells hang");
        for e in c.fetcher.wait(Duration::from_millis(50)) {
            if let FetchEvent::Completed { key, .. } = e {
                left.remove(&key);
            }
        }
    }
    while c.fetcher.stats().worker.uploads_queued > 0 {
        assert!(start.elapsed() < Duration::from_secs(120), "uploads hang");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A check task of the matter layer for `key` (span 0: the layer never
/// changes).
fn matter_task(key: &CellKey) -> (&'static str, ChunkKey, u64) {
    ("matter", ChunkKey::Cell(*key), 0)
}

#[test]
fn check_tasks_are_asked_held_at_most_four_and_reported_once_each() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut a = connect(&rt, &hub, None);
    let cells = matter(&stream_home(&mut a));
    // The root frame's depth 1 cells too, so there are more stored
    // sections than a client holds tasks.
    let children: Vec<CellKey> = (0..8)
        .map(|i| CellKey::new(common::ROOT, 1, i & 1, (i >> 1) & 1, i >> 2).unwrap())
        .collect();
    store_cells(&mut a, &children);
    let mut keys: Vec<CellKey> = cells.keys().copied().collect();
    keys.extend(children.iter().filter(|k| !cells.contains_key(k)));
    let tasks: Vec<_> = keys.iter().map(matter_task).collect();
    assert!(tasks.len() > 4, "more tasks than a client holds: {tasks:?}");
    drop(a);
    let asked_before = hub.check_task_requests().len();
    let reported_before = hub.check_reports();
    assert!(reported_before.is_empty(), "nothing was handed out yet");
    hub.queue_check_tasks(&tasks);

    let started = Instant::now();
    let mut b = connect(&rt, &hub, None);
    let world = stream_home(&mut b);
    wait_for_reports(&mut b, 4);
    let asks = hub.check_task_requests().split_off(asked_before);
    // The first request asks for all 4, near the view's keys; none asks
    // for more than 4 or names more than 16 keys.
    assert_eq!(asks[0].max, 4, "{asks:?}");
    assert!(!asks[0].near.is_empty(), "{asks:?}");
    assert!(asks.iter().all(|a| a.max <= 4 && a.near.len() <= 16));
    if started.elapsed() < Duration::from_secs(10) {
        // Asked at most once every 10 s: the tasks past the first 4
        // still wait at the hub.
        assert_eq!(asks.len(), 1, "{asks:?}");
        assert_eq!(hub.check_tasks_waiting(), tasks.len() - 4);
        assert_eq!(hub.hub_requests()["check-tasks"] as usize, asked_before + 1);
    }
    // Past 10 s the client may ask again while this reads, so the hub's
    // count and the client's are compared once they hold still.
    let until = Instant::now() + Duration::from_secs(10);
    let (handed, s) = loop {
        let handed = (tasks.len() - hub.check_tasks_waiting()) as u64;
        let s = b.fetcher.stats().worker;
        if s.check_tasks_received == handed || Instant::now() > until {
            break (handed, s);
        }
        b.fetcher.wait_for_events(Duration::from_millis(50));
    };
    assert_eq!(s.check_tasks_received, handed, "{s:?}");
    assert!(
        s.checks_reported >= 4 && s.checks_reported <= handed,
        "{s:?}"
    );
    assert!(s.checks_matched >= 4, "{s:?}");
    assert_eq!(s.checks_disputed, 0, "{s:?}");
    // Each task is reported once.
    let reports = hub.check_reports();
    // The hub counts a report before the client does, and later tasks
    // may still be reporting: every report the client counted is there.
    let n = reports.len() as u64;
    assert!(n >= s.checks_reported && n <= handed, "{reports:?}");
    assert!(reports.values().all(|&n| n == 1), "{reports:?}");
    assert_eq!(matter(&world), cells);
}

#[test]
fn no_check_task_is_asked_at_a_compute_budget_of_zero() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let cells = matter(&stream_home(&mut connect(&rt, &hub, None)));
    hub.queue_check_tasks(&cells.keys().map(matter_task).collect::<Vec<_>>());
    let asked_before = hub.check_task_requests().len();
    let mut b = connect(&rt, &hub, None);
    b.fetcher.set_compute_budget(0);
    stream_home(&mut b);
    for _ in 0..10 {
        b.fetcher.wait_for_events(Duration::from_millis(20));
    }
    assert_eq!(hub.check_task_requests().len(), asked_before);
    assert_eq!(b.fetcher.stats().worker.check_tasks_received, 0);
}

#[test]
fn no_check_task_is_asked_while_the_views_computes_wait() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    // The home view's cells, learned from another hub.
    let first = rt.block_on(MockHub::start(space())).unwrap();
    let cells: Vec<CellKey> = matter(&stream_home(&mut connect(&rt, &first, None)))
        .into_keys()
        .collect();
    drop(first);
    // A fresh hub: every cell is computed here, one compute at a time, and
    // all are wanted at once, so the view's computes wait from the first
    // moment. A client asking then would be seen with nothing computed.
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    hub.queue_check_tasks(&[matter_task(&cells[0])]);
    let mut c = connect(&rt, &hub, None);
    c.fetcher.set_compute_budget(1);
    let extent = gx_core::units::Meters::new(common::ROOT_EXTENT);
    c.fetcher
        .set_wanted_cells(cells.iter().map(|k| (*k, extent, 1.0)).collect());
    // Keys completed when the first request is seen at the hub.
    let mut completed_at_first_ask = None;
    let start = Instant::now();
    while completed_at_first_ask.is_none() {
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "no check tasks asked: {:?}",
            c.fetcher.stats()
        );
        c.fetcher.wait(Duration::from_millis(1));
        if !hub.check_task_requests().is_empty() {
            completed_at_first_ask = Some(c.fetcher.stats().directions.keys_completed);
        }
    }
    while c.fetcher.busy() {
        assert!(start.elapsed() < Duration::from_secs(120), "the view hangs");
        c.fetcher.wait(Duration::from_millis(1));
    }
    let s = c.fetcher.stats();
    assert!(s.worker.sections_computed >= cells.len() as u64, "{s:?}");
    // Every key of the view had completed: none was left to compute.
    assert_eq!(
        completed_at_first_ask,
        Some(s.directions.keys_completed),
        "{s:?}"
    );
}

#[test]
fn a_lying_section_is_disputed_and_drawn_in_the_clients_version() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let truth = matter(&stream_home(&mut connect(&rt, &hub, None)));
    // Replace one stored cell section with valid bytes that differ: the
    // same section with every density doubled.
    let (key, address, lie) = hub
        .sections()
        .into_iter()
        .find_map(|(a, bytes)| {
            let (k, s) = truth
                .keys()
                .find_map(|k| gx_core::matter::decode(k, &bytes).ok().map(|s| (*k, s)))?;
            let mut doubled = s.samples()?.clone();
            for i in 0..doubled.len() {
                let mut x = doubled.get(i)?;
                x.density = gx_core::units::Density::new(x.density.value() * 2.0);
                doubled.set(i, x);
            }
            let lie =
                gx_core::matter::Section::new(k, s.origin(), s.edge(), s.resolution(), doubled)
                    .ok()?;
            let lie = gx_core::matter::encode(&lie, gx_core::matter::Compression::None);
            (lie != bytes).then_some((k, a, lie))
        })
        .expect("a stored cell section");
    hub.replace_section(&address, lie);
    hub.queue_check_tasks(&[matter_task(&key)]);

    let mut b = connect(&rt, &hub, None);
    // One world for the client's whole run, as the renderer has: a fresh
    // world on a fetcher another world used is not supported (known
    // issues: the fetcher keeps a finished key wanted until the next
    // wanted set, so a new world asking for it again waits forever).
    let mut world = stream_home(&mut b);
    wait_for_reports(&mut b, 1);
    let s = b.fetcher.stats();
    assert_eq!(s.worker.checks_disputed, 1, "{s:?}");
    assert_eq!(hub.counts().checks_disputed, 1);
    assert_eq!(hub.check_reports()[&address], 1);
    // The key completes again with the computed section.
    let start = Instant::now();
    while matter(&world) != truth {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "the lie stayed drawn"
        );
        let mut camera = Camera::home(&b.system);
        camera.update_parent(&b.system);
        let seen = Seen::instant(&b.system, &camera);
        matter_step(
            &mut world,
            &mut b.fetcher,
            &seen,
            (WIDTH, HEIGHT),
            start.elapsed().as_secs_f64(),
        );
        b.fetcher.wait_for_events(Duration::from_millis(20));
    }
}

/// The frame record of `frame_id` in the test registry, its mass scaled by
/// `mass_scale` (1 for the record that agrees).
fn record(frame_id: u64, mass_scale: f64) -> Vec<u8> {
    let r = common::registry();
    let f = r
        .frames()
        .iter()
        .find(|f| f.frame_id == frame_id)
        .expect("a frame of the registry");
    let mut rec = gx_core::frame_record::FrameRecord::from_registry_frame(f);
    rec.mass = gx_core::units::Kilograms::new(rec.mass.value() * mass_scale + (mass_scale - 1.0));
    gx_core::frame_record::encode(&rec)
}

/// Loads the registry of `hub` with a cache in `cache`, without unwrapping.
fn load(
    rt: &tokio::runtime::Runtime,
    hub: &MockHub,
    cache: Option<&PathBuf>,
) -> anyhow::Result<FrameSystem> {
    let client = rt
        .block_on(HubClient::open(
            Routes::new(&hub.url(), None, MOCK_SPACE_ID),
            ApiKey::new(MOCK_API_KEY),
            None,
        ))
        .expect("the mock hub answers");
    client.set_read_hint(hub.read_hint());
    let cache = cache.map(|d| Arc::new(gx_worker::DiskCache::open(d, 1 << 30).unwrap()));
    let mut fetcher = Fetcher::new(
        rt.handle().clone(),
        Arc::new(client),
        FetcherOptions {
            cache,
            worker_threads: 1,
            ..FetcherOptions::default()
        },
    )
    .unwrap();
    fetcher.load_registry(Duration::from_secs(60))
}

#[test]
fn frame_records_are_streamed_cached_and_checked_against_the_registry() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut options = space();
    options.frame_records = vec![
        ("frames".into(), common::ROOT, record(common::ROOT, 1.0)),
        ("frames".into(), common::CHILD, record(common::CHILD, 1.0)),
    ];
    let hub = rt.block_on(MockHub::start(options)).unwrap();
    let dir = cache_dir("frame-records");
    load(&rt, &hub, Some(&dir)).expect("records that agree are accepted");
    assert_eq!(hub.counts().frame_record_reads, 2);
    load(&rt, &hub, Some(&dir)).expect("cached records are accepted");
    assert_eq!(hub.counts().frame_record_reads, 2, "read from the cache");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_build_whose_frame_record_disagrees_with_the_registry_is_refused() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut options = space();
    options.frame_records = vec![
        ("frames".into(), common::ROOT, record(common::ROOT, 1.0)),
        ("frames".into(), common::CHILD, record(common::CHILD, 2.0)),
    ];
    let hub = rt.block_on(MockHub::start(options)).unwrap();
    let e = load(&rt, &hub, None).expect_err("the build is refused");
    let e = format!("{e:#}");
    assert!(e.contains("refusing the build"), "{e}");
    assert!(e.contains(&format!("frame {}", common::CHILD)), "{e}");
    assert!(e.contains("mass"), "{e}");
}

/// Keeps stepping the `Home` view of `c` in `world`, as the frame loop
/// does after the view settled, until `n` check tasks have ended
/// (reported or failed), within `limit`.
fn step_until_checks_end(c: &mut Client, world: &mut World, n: u64, limit: Duration) {
    let start = Instant::now();
    loop {
        let w = c.fetcher.stats().worker;
        if w.checks_reported + w.checks_failed >= n {
            return;
        }
        assert!(start.elapsed() < limit, "checks hang: {w:?}");
        step_home(c, world, start);
    }
}

/// One step of the `Home` view of `c` in `world`, then a short wait.
fn step_home(c: &mut Client, world: &mut World, start: Instant) {
    let mut camera = Camera::home(&c.system);
    camera.update_parent(&c.system);
    let seen = Seen::instant(&c.system, &camera);
    let now = start.elapsed().as_secs_f64();
    matter_step(world, &mut c.fetcher, &seen, (WIDTH, HEIGHT), now);
    c.fetcher.wait_for_events(Duration::from_millis(20));
}

/// The live case of U8b (`client-compute.md` sections 2.6 and 2.8): the
/// client's key uploaded nothing (another client stored everything), and
/// the hub answers, only after the view settled, tasks for the registry
/// key and frame keys of layers the view also draws. Every task ends,
/// reported, within a bounded time; and the settled view, whose wanted
/// set is empty, still asks again and runs the next tasks.
#[test]
fn check_tasks_for_registry_and_frame_keys_after_the_view_settled_are_reported() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut a = connect(&rt, &hub, None);
    stream_home(&mut a);
    // Four depth 1 cells of the root frame are stored too, for a second
    // round of tasks.
    let children: Vec<CellKey> = (0..4)
        .map(|i| CellKey::new(common::ROOT, 1, i & 1, (i >> 1) & 1, 0).unwrap())
        .collect();
    store_cells(&mut a, &children);
    drop(a);
    let stored = hub.counts().uploads_stored;
    hub.hold_check_tasks();
    let mut b = connect(&rt, &hub, None);
    let mut world = settle_home(&mut b);
    // The settled view's first request waits at the hub.
    let start = Instant::now();
    while hub.hub_requests().get("check-tasks").copied().unwrap_or(0) == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "no check-tasks request"
        );
        step_home(&mut b, &mut world, start);
    }
    let root = |f: u64| ChunkKey::Cell(CellKey::new(f, 0, 0, 0, 0).unwrap());
    hub.queue_check_tasks(&[
        ("frames", ChunkKey::Registry, 0),
        ("matter", ChunkKey::Registry, 0),
        ("matter", root(common::ROOT), 0),
        ("matter", root(common::CHILD), 0),
    ]);
    hub.release_check_tasks();
    step_until_checks_end(&mut b, &mut world, 4, Duration::from_secs(60));
    let s = b.fetcher.stats().worker;
    assert_eq!(s.check_tasks_received, 4, "{s:?}");
    assert_eq!((s.checks_reported, s.checks_matched), (4, 4), "{s:?}");
    assert_eq!((s.checks_disputed, s.checks_failed), (0, 0), "{s:?}");
    assert_eq!(hub.check_reports().len(), 4);
    // The view is settled and wants nothing more; the client asks again
    // (10 s after its last request) and reports the next tasks too.
    let next: Vec<_> = children.iter().map(matter_task).collect();
    hub.queue_check_tasks(&next);
    let n = 4 + next.len() as u64;
    step_until_checks_end(&mut b, &mut world, n, Duration::from_secs(60));
    let s = b.fetcher.stats().worker;
    assert_eq!((s.check_tasks_received, s.checks_matched), (n, n), "{s:?}");
    assert_eq!(s.checks_failed, 0, "{s:?}");
    assert_eq!(hub.check_reports().len() as u64, n);
    assert!(hub.check_reports().values().all(|&r| r == 1));
    assert_eq!(
        hub.counts().uploads_stored,
        stored,
        "the second key stores nothing"
    );
}

/// `--stay-seconds` (`HeadlessRun::stay_seconds`): the headless run writes
/// its screenshot once the view is ready, then keeps the loop running, so
/// check tasks the hub answers only after the view settled are run and
/// reported, and the statistics are taken at the end of the stay.
#[test]
fn a_headless_stay_runs_check_tasks_answered_after_the_view_is_ready() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let cells = matter(&stream_home(&mut connect(&rt, &hub, None)));
    let tasks: Vec<_> = cells.keys().map(matter_task).collect();
    // Held until the view is ready: no task arrives before the image.
    hub.hold_check_tasks();
    let mut c = connect(&rt, &hub, None);
    let origin_ms = c.fetcher.origin_utc_ms().expect("the origin");
    let now = gx_core::clock::universe_seconds(c.fetcher.now_utc_ms(), origin_ms);
    let epoch = c.system.tree().epoch();
    let clock = SimClock::at_now(epoch, now).with_origin_ms(origin_ms);
    let mut sim = Simulation::new(c.system.clone(), clock);
    let shot = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("mock-hub-stay.png");
    let _ = std::fs::remove_file(&shot);
    let stay = 20.0;
    let run = HeadlessRun {
        overlay: false,
        wait_ready_seconds: Some(90.0),
        screenshot: Some(shot.clone()),
        stay_seconds: stay,
        ..HeadlessRun::home(WIDTH, HEIGHT)
    };
    // Releases the held answers once the screenshot is written.
    let releaser = {
        let (shot, hub_tasks) = (shot.clone(), tasks.clone());
        let hub = &hub;
        move || {
            let start = Instant::now();
            while !shot.exists() {
                assert!(start.elapsed() < Duration::from_secs(120), "no screenshot");
                std::thread::sleep(Duration::from_millis(20));
            }
            hub.queue_check_tasks(&hub_tasks);
            hub.release_check_tasks();
        }
    };
    let started = Instant::now();
    let frame = std::thread::scope(|s| {
        let r = s.spawn(releaser);
        let frame = render_headless_view(&mut sim, Some(&mut c.fetcher), &run)
            .expect("a wgpu adapter, software is fine");
        r.join().unwrap();
        frame
    });
    assert!(started.elapsed().as_secs_f64() >= stay);
    assert!(frame.stats.ready);
    let json = frame.stats.to_json();
    let n = tasks.len().min(4) as u64;
    assert_eq!(json["check_tasks_received"], n, "{json}");
    assert_eq!(json["checks_reported"], n, "{json}");
    assert_eq!(json["checks_matched"], n, "{json}");
    assert_eq!(json["checks_disputed"], 0, "{json}");
    assert_eq!(json["checks_failed"], 0, "{json}");
    assert!(json["hub_requests"]["check-tasks"].as_u64().unwrap() >= 1);
}
