//! A small in-process hub for tests and local runs, speaking the client
//! routes of `client-compute.md` sections 2.3 to 2.5 with the shapes of
//! the real hub's controllers:
//!
//! - `GET /space/{s}/clock`, `GET /space/{s}/build/active`, `GET
//!   /space/{s}/build/{b}` (the layers, ordered by layer id).
//! - `POST /space/{s}/build/{b}/directions` (section 2.4): sets the origin
//!   on the first call, refuses times past now or before the origin (both
//!   with 2 s of tolerance) with `422`, and answers per key and layer
//!   `empty` (attachment, exclusivity, max depth), `local` for an unshared
//!   layer ([`MockLayer::shared`]), `ready` with the stored bytes'
//!   `sha256` (no `checkRate`: checks are tasks now), or `missing`.
//! - `PUT /space/{s}/build/{b}/section/{address}` (section 2.5) with
//!   `X-Layer`, `X-Key`, `X-Span-Index`, and `X-Content-Sha256`: never
//!   answered once [`MockHub::hold_uploads`] was called; `403` for a
//!   revoked key ([`MockHub::revoke`]), `400` for an unknown layer, a bad
//!   key or span index, a key the layer is `empty` for, or an address that
//!   is not the one the headers name, `403` for an unshared layer; for a
//!   stored address `200 {"result":"match"}` or `202
//!   {"result":"disputed"}` by the header's hash; else `400` when the body
//!   does not hash to the header or the library validator rejects it, and
//!   `201` once stored. `Expect: 100-continue` is answered with `100
//!   Continue` before the body is read.
//! - `POST /space/{s}/build/{b}/upload-links` (section 2.5): `429` for
//!   the whole request after [`MockHub::limit_links`] and while
//!   [`MockHub::limit_links_for`] holds (with its `Retry-After`, if
//!   any); per section, in
//!   order, `refused` `403` for a revoked key, `400` for an unknown layer,
//!   a bad key, a key the layer is `empty` for, or an address that is not
//!   the one the fields name, `403` for an unshared layer, `409` while
//!   [`MockHub::refuse_inputs`] holds for a layer with inputs (and `400`
//!   without `inputsSha256`), `stored` with the stored hash, else `link`
//!   to `{url}/storage/staging/{issuedUtcMs}-{permit}` with an expiry
//!   ([`MockHub::set_link_ttl_ms`]) and a signature in its query, and the
//!   header `x-amz-checksum-sha256` (the SHA-256, base64).
//! - `PUT /storage/staging/{name}?expires=..&signature=..` (storage, no
//!   API key): checks the link as storage does: the signature over the
//!   object name, the expiry, and the checksum header; the expiry against
//!   now; and the header against the body's SHA-256. Any failure is `403`
//!   and stores nothing. A good upload is taken in at once, as the hub's
//!   intake would: validated against the permit's key and stored at its
//!   address (counted in `uploads_stored`; a stored address counts a match
//!   or a dispute instead), then `200`. Never answered once
//!   [`MockHub::hold_uploads`] was called.
//! - `POST /space/{s}/build/{b}/check-tasks` (section 2.6) with body
//!   `{"max", "near"}`: `400` for a malformed body, `max` above 4, or
//!   more than 16 `near` keys; else `200 {"tasks": [...]}` with at most
//!   `max` of the tasks queued by [`MockHub::queue_check_tasks`], oldest
//!   first, each handed out once (possibly none). Every request is kept
//!   ([`MockHub::check_task_requests`]). After
//!   [`MockHub::hold_check_tasks`] a request waits for its answer until
//!   [`MockHub::release_check_tasks`].
//! - `POST /space/{s}/build/{b}/section/{address}/check` (section 2.6)
//!   with body `{"sha256"}` and the headers of 2.5 but `X-Content-Sha256`:
//!   `403` for a revoked key or an unshared layer, `400` as for uploads,
//!   `429` past [`MockHub::limit_checks`] reports, `404` when nothing is
//!   stored, else `200 {"result":"match"}` (a confirmation, raising no
//!   more than the stored copy's count) or `202 {"result":"disputed"}`.
//! - `GET /section/{address}` (any `?sha256=` query is ignored, as the
//!   origin ignores it), `/module/{hash}`, `/source/{hash}`,
//!   `/source-manifest/{hash}`: `200` immutable, or `404`.
//!
//! - `GET /space/{s}/client-config` (section 2.3): `storageUrl` is
//!   `{url}/storage/` and `sourceStorageUrl` `{url}/source-storage/`, both
//!   served by the mock as storage through a CDN would serve them (sections
//!   7 and 8): `GET /storage/sections/{address}` (and a later version
//!   `sections/{address}.{sha256}`), `/storage/modules/{hash}`,
//!   `/storage/frame-records/{hash}`, `/storage/corrections.json`
//!   ([`MockHub::set_corrections`]), `/source-storage/sources/{hash}`,
//!   `/source-storage/manifests/{hash}`, and `/source-storage/epochs/{hash}`
//!   ([`MockHubOptions::epochs`]): `200` immutable, or `404`. Storage takes
//!   no API key, and its reads are not hub requests.
//! - `GET /space/{s}/clock` sets the origin on the first request for a
//!   space without one (section 2.3).
//!
//! Every hub request is counted by route ([`MockHub::hub_requests`]).
//! [`MockHub::set_hub_down`] answers every hub route `503` while storage
//! keeps serving, [`MockHub::fail_section_reads`] answers every
//! `storage/sections/` read `502` while the rest of storage serves, and [`MockHub::publish_build`] makes another build active.
//!
//! There is no readiness socket. Every hub request must carry the configured
//! key in `X-API-Key`, or the mock answers `401`. It speaks just enough
//! HTTP/1.1 for one request per connection. Its state outlives client
//! sessions, so a second client sees what the first uploaded.
//!
//! [`registry_module`] builds a module that only ever answers the registry
//! key with fixed bytes, for a layer attached to no frames; with the core's
//! example module ([`example_matter_layer`]) it makes a whole space without
//! any compiler.
//!
//! A layer may also have every cell section stored before any client asks
//! ([`MockLayer::stored`], [`stored_layer`]): directions answer `ready` for
//! each of its cells, and the section bytes are made by the layer's
//! [`SectionMaker`] the first time a directions request names them (their
//! hash is part of the answer). This is how tests serve synthetic worlds
//! of any shape with every section already on the hub, as the budget
//! measures them (`rendering.md` section 5). Such a layer may store its
//! surface tiles the same way ([`MockLayer::stored_surfaces`],
//! [`SurfaceMaker`]). A client that decides addresses from the build never
//! names a key to storage, so such a client tells the mock which key it
//! reads at an address through [`MockHub::read_hint`] (set with
//! [`crate::hub::HubClient::set_read_hint`]); storage then makes and serves
//! the section, or for a surface key of a layer without stored surfaces an
//! empty tile.

use crate::protocol::{
    Attachment, BuildDescription, InputSlot, LayerConfig, RawDirection, API_KEY_HEADER,
    CONTENT_SHA256_HEADER, DEEPEST_DEPTH, INPUTS_SHA256_HEADER, KEY_HEADER, LAYER_HEADER,
    SPAN_INDEX_HEADER,
};
use gx_core::address::{section_address, span_index};
use gx_core::key::ChunkKey;
use gx_core::manifest::{self, Entry, Manifest};
use gx_core::sha256::{sha256, to_hex};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// The space id the mock serves by default.
pub const MOCK_SPACE_ID: &str = "00000000-0000-0000-0000-00000000000a";
/// The build id the mock serves by default.
pub const MOCK_BUILD_ID: &str = "00000000-0000-0000-0000-00000000000b";
/// The API key the mock accepts by default. Not a secret.
pub const MOCK_API_KEY: &str = "mock-key";

/// Clock skew tolerance on directions times, milliseconds.
pub const TOLERANCE_MS: i64 = 2_000;

/// One layer of the mock's build.
#[derive(Clone, Debug)]
pub struct MockLayer {
    /// The layer id.
    pub id: String,
    /// The module's WebAssembly bytes.
    pub module: Vec<u8>,
    /// The source manifest's bytes, if the layer reads sources.
    pub manifest: Option<Vec<u8>>,
    /// Where it is attached.
    pub attachment: Attachment,
    /// Exclusive ownership of its frames.
    pub exclusive: bool,
    /// Max depth per frame id, or `"*"`.
    pub max_depth: BTreeMap<String, u8>,
    /// Span length, seconds.
    pub span_seconds: u64,
    /// The module depends on the origin.
    pub uses_origin: bool,
    /// Every cell section of this layer is stored already: made by this
    /// on its first read. `None` for a layer whose sections are computed
    /// by clients and uploaded.
    pub stored: Option<SectionMaker>,
    /// `false` for an unshared layer: directions answer `local` and
    /// uploads are refused with `403`.
    pub shared: bool,
    /// The layer's input slots (`client-compute.md` section 2.2): its
    /// addresses are version 2, and its uploads and checks must carry
    /// `X-Inputs-Sha256`.
    pub inputs: Vec<InputSlot>,
    /// A surface overlay layer (`client-compute.md` section 2.2): never
    /// made empty by an exclusive layer.
    pub overlay: bool,
    /// A sheet layer (`client-compute.md` section 2.2): never made empty
    /// by an exclusive layer.
    pub sheet: bool,
    /// The id of the sheet layer an overlay layer targets.
    pub target: Option<String>,
    /// Whether clients start with the layer drawn.
    pub shown: bool,
    /// Every surface tile of this layer is stored already: made by this on
    /// its first read. `None` for a layer whose surface tiles are computed
    /// by clients, or, for a [`MockLayer::stored`] layer, empty.
    pub stored_surfaces: Option<SurfaceMaker>,
}

/// A function from a cell key to that cell's section bytes.
pub type MakeSection = dyn Fn(&gx_core::key::CellKey) -> Vec<u8> + Send + Sync;

/// Makes the section bytes of one cell for a [`MockLayer::stored`] layer.
/// Must give the same bytes for the same key every time.
#[derive(Clone)]
pub struct SectionMaker(pub Arc<MakeSection>);

impl std::fmt::Debug for SectionMaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SectionMaker")
    }
}

/// A function from a surface key to that tile's section bytes.
pub type MakeSurface = dyn Fn(&gx_core::key::SurfaceKey) -> Vec<u8> + Send + Sync;

/// Makes the section bytes of one surface tile for a
/// [`MockLayer::stored_surfaces`] layer. Must give the same bytes for the
/// same key every time.
#[derive(Clone)]
pub struct SurfaceMaker(pub Arc<MakeSurface>);

impl std::fmt::Debug for SurfaceMaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SurfaceMaker")
    }
}

impl MockLayer {
    fn config(&self) -> LayerConfig {
        LayerConfig {
            layer: self.id.clone(),
            module: to_hex(&sha256(&self.module)),
            source_manifest: self.manifest.as_ref().map(|m| to_hex(&sha256(m))),
            attachment: self.attachment.clone(),
            exclusive: self.exclusive,
            overlay: self.overlay,
            required: false,
            sheet: self.sheet,
            target: self.target.clone(),
            shown: self.shown,
            max_depth: self.max_depth.clone(),
            span_seconds: self.span_seconds,
            uses_origin: self.uses_origin,
            shared: self.shared,
            source_epochs: None,
            inputs: self.inputs.clone(),
        }
    }

    /// The kind the hub validates the layer's submissions with
    /// (`matter-format.md` sections 12.5 and 13.6).
    fn kind(&self) -> gx_core::LayerKind {
        if self.sheet {
            gx_core::LayerKind::Sheet
        } else if self.overlay {
            gx_core::LayerKind::Overlay
        } else {
            gx_core::LayerKind::Plain
        }
    }

    /// The hub's rule: the frame's own entry, else `"*"`, else no limit.
    fn max_depth_for(&self, frame_id: u64) -> u8 {
        self.max_depth
            .get(&frame_id.to_string())
            .or_else(|| self.max_depth.get("*"))
            .copied()
            .unwrap_or(DEEPEST_DEPTH)
    }
}

/// What the mock serves.
#[derive(Clone, Debug)]
pub struct MockHubOptions {
    /// Space id in the routes.
    pub space_id: String,
    /// Build id in the routes.
    pub build_id: String,
    /// The key every request must carry.
    pub api_key: String,
    /// The build's layers.
    pub layers: Vec<MockLayer>,
    /// Source tiles, served by their SHA-256.
    pub sources: Vec<Vec<u8>>,
    /// The origin, if it was set before the mock started.
    pub origin_utc_ms: Option<i64>,
    /// Frame records the build lists (`client-compute.md` section 10.2):
    /// `(layer id, frame id, bytes)`, served by their SHA-256.
    pub frame_records: Vec<(String, u64, Vec<u8>)>,
    /// Epoch indexes by layer id (`client-compute.md` section 5.4): such a
    /// layer names the index in `sourceEpochs` in place of its manifest.
    /// Served by their SHA-256 under `epochs/`.
    pub epochs: BTreeMap<String, Vec<u8>>,
    /// More source manifests to serve, such as the ones epoch indexes list.
    pub manifests: Vec<Vec<u8>>,
    /// The clock never reports the origin (directions still set it and
    /// carry it): a client then cannot decide addresses from the build and
    /// keeps asking for directions (`crate::stream::Fetcher::load_registry`).
    pub legacy_origin: bool,
}

impl MockHubOptions {
    /// Default ids and key, no origin yet, and these layers and tiles.
    pub fn new(layers: Vec<MockLayer>, sources: Vec<Vec<u8>>) -> MockHubOptions {
        MockHubOptions {
            space_id: MOCK_SPACE_ID.into(),
            build_id: MOCK_BUILD_ID.into(),
            api_key: MOCK_API_KEY.into(),
            layers,
            sources,
            origin_utc_ms: None,
            frame_records: Vec::new(),
            epochs: BTreeMap::new(),
            manifests: Vec::new(),
            legacy_origin: false,
        }
    }
}

/// What the mock has served, for assertions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MockCounts {
    /// Directions requests answered `200`.
    pub directions_requests: u64,
    /// The most keys one directions request carried.
    pub largest_batch: u64,
    /// `missing` answers.
    pub missing_answers: u64,
    /// `local` answers.
    pub local_answers: u64,
    /// `ready` answers.
    pub ready_answers: u64,
    /// Uploads stored (`201`).
    pub uploads_stored: u64,
    /// Uploads matching a stored copy (`200`).
    pub uploads_matched: u64,
    /// Uploads differing from a stored copy (`202`).
    pub uploads_disputed: u64,
    /// Uploads refused (`400` or `403`).
    pub uploads_refused: u64,
    /// Uploads being held now ([`MockHub::hold_uploads`]).
    pub uploads_held: u64,
    /// The most uploads held at once.
    pub most_uploads_held: u64,
    /// Section reads answered `200`: `GET storage/sections/...` and the
    /// old `GET /section/...`.
    pub section_reads: u64,
    /// `GET storage/sections/...` answered `404`.
    pub section_misses: u64,
    /// `GET /module/...` answered `200`.
    pub module_reads: u64,
    /// `GET /source/...` answered `200`.
    pub source_reads: u64,
    /// `GET /source-manifest/...` answered `200`.
    pub manifest_reads: u64,
    /// `GET /frame-record/...` answered `200`.
    pub frame_record_reads: u64,
    /// Checks answered `match` (`200`).
    pub checks_matched: u64,
    /// Checks answered `disputed` (`202`).
    pub checks_disputed: u64,
    /// Checks refused (`400`, `403`, `404`, or `429`).
    pub checks_refused: u64,
    /// Uploads and checks of layers with inputs that carried
    /// `X-Inputs-Sha256` (`client-compute.md` section 10.4).
    pub inputs_headers: u64,
    /// Uploads and checks answered `409` ([`MockHub::refuse_inputs`]).
    pub inputs_refused: u64,
    /// Links requests answered (`429` included).
    pub link_requests: u64,
    /// Links signed.
    pub links_signed: u64,
    /// Sections the links route answered `stored`.
    pub links_stored: u64,
    /// Uploads storage refused: a bad or expired link, or bytes that do
    /// not match it.
    pub staging_refused: u64,
    /// Uploads storage took with a good link.
    pub staging_accepted: u64,
}

#[derive(Default)]
struct Counters {
    directions_requests: AtomicU64,
    largest_batch: AtomicU64,
    missing_answers: AtomicU64,
    local_answers: AtomicU64,
    ready_answers: AtomicU64,
    uploads_stored: AtomicU64,
    uploads_matched: AtomicU64,
    uploads_disputed: AtomicU64,
    uploads_refused: AtomicU64,
    uploads_held: AtomicU64,
    most_uploads_held: AtomicU64,
    section_reads: AtomicU64,
    section_misses: AtomicU64,
    module_reads: AtomicU64,
    source_reads: AtomicU64,
    manifest_reads: AtomicU64,
    frame_record_reads: AtomicU64,
    checks_matched: AtomicU64,
    checks_disputed: AtomicU64,
    checks_refused: AtomicU64,
    inputs_headers: AtomicU64,
    inputs_refused: AtomicU64,
    link_requests: AtomicU64,
    links_signed: AtomicU64,
    links_stored: AtomicU64,
    staging_refused: AtomicU64,
    staging_accepted: AtomicU64,
}

/// One stored section.
struct Stored {
    bytes: Vec<u8>,
    sha256: [u8; 32],
    /// `200` answers to uploads of it.
    matches: u64,
}

impl Stored {
    fn new(bytes: Vec<u8>) -> Stored {
        Stored {
            sha256: sha256(&bytes),
            bytes,
            matches: 0,
        }
    }
}

struct Space {
    origin: Option<i64>,
    sections: BTreeMap<String, Stored>,
    revoked: bool,
    /// Uploads are read and then never answered.
    holding: bool,
    /// Check reports answered so far, and the most allowed.
    reports: u64,
    report_limit: u64,
    /// Check tasks still to hand out, oldest first.
    check_tasks: std::collections::VecDeque<crate::protocol::RawCheckTask>,
    /// Every check-tasks request, in the order received.
    check_task_requests: Vec<crate::protocol::CheckTasksRequest>,
    /// Check reports counted against the limit, by address.
    reports_by_address: BTreeMap<String, u64>,
    /// Uploads and checks of layers with inputs are answered `409`, as
    /// the hub does when it holds other inputs as true (section 10.4).
    refusing_inputs: bool,
    /// How long a link works, milliseconds (negative: already expired).
    link_ttl_ms: i64,
    /// Links requests answered before `429`.
    link_limit: u64,
    /// Links requests are answered `429` until this time, UTC
    /// milliseconds.
    links_limited_until_utc_ms: i64,
    /// The `Retry-After` header, seconds, sent with those `429`s.
    links_retry_after_s: Option<u64>,
    /// Links requests answered so far.
    link_answers: u64,
    /// Permits by id: the section a link may upload.
    permits: BTreeMap<String, Permit>,
    /// The next permit id.
    next_permit: u64,
}

/// What a signed link may upload (`client-compute.md` section 2.5).
#[derive(Clone, Debug)]
struct Permit {
    address: String,
    key: ChunkKey,
    kind: gx_core::LayerKind,
}

/// The mock storage's signing secret: made up, and only ever local.
const LINK_SECRET: &str = "mock-link-secret";

/// The header a link requires (the SHA-256, base64), as the hub's signer.
pub const CHECKSUM_HEADER: &str = "x-amz-checksum-sha256";

/// Standard base64 with padding.
pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn link_signature(name: &str, expires: i64, checksum: &str) -> String {
    to_hex(&sha256(
        format!("{LINK_SECRET}\n{name}\n{expires}\n{checksum}").as_bytes(),
    ))
}

/// Tells the mock which key a client reads at an address
/// ([`MockHub::read_hint`]).
pub type ReadHint = Arc<dyn Fn(&ChunkKey, &[u8; 32]) + Send + Sync>;

struct State {
    options: MockHubOptions,
    /// The base URL, `http://` plus the bound address.
    base_url: String,
    epochs: BTreeMap<String, Vec<u8>>,
    /// Keys clients said they read, by address.
    hints: Mutex<BTreeMap<String, ChunkKey>>,
    /// Objects stored by path under `storage/` besides sections.
    objects: Mutex<BTreeMap<String, Vec<u8>>>,
    /// Requests to the hub's routes, by route.
    hub_requests: Mutex<BTreeMap<String, u64>>,
    /// Storage reads answered `200`, and `404`.
    storage_found: AtomicU64,
    storage_missing: AtomicU64,
    /// Hub routes answer `503`.
    hub_down: std::sync::atomic::AtomicBool,
    /// Section reads from storage answer `502`.
    sections_failing: std::sync::atomic::AtomicBool,
    /// Check-tasks requests wait for their answer
    /// ([`MockHub::hold_check_tasks`]).
    check_tasks_held: std::sync::atomic::AtomicBool,
    /// Wakes the held check-tasks requests.
    check_tasks_released: tokio::sync::Notify,
    /// Builds published after the first, by id, and the active build id.
    builds: Mutex<(BTreeMap<String, BuildDescription>, String)>,
    /// Layers ordered by id, as the hub lists them.
    layers: Vec<MockLayer>,
    modules: BTreeMap<String, Vec<u8>>,
    manifests: BTreeMap<String, Vec<u8>>,
    sources: BTreeMap<String, Vec<u8>>,
    frame_records: BTreeMap<String, Vec<u8>>,
    space: Mutex<Space>,
    counters: Counters,
}

/// A running mock hub. Stops when dropped.
pub struct MockHub {
    addr: SocketAddr,
    state: Arc<State>,
    task: JoinHandle<()>,
}

impl Drop for MockHub {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn now_utc_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

impl MockHub {
    /// Binds a loopback port chosen by the system and starts serving.
    pub async fn start(options: MockHubOptions) -> std::io::Result<MockHub> {
        MockHub::bind(
            options,
            SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)),
        )
        .await
    }

    /// Binds `addr` and starts serving.
    pub async fn bind(options: MockHubOptions, addr: SocketAddr) -> std::io::Result<MockHub> {
        let listener = TcpListener::bind(addr).await?;
        let addr = listener.local_addr()?;
        let mut layers = options.layers.clone();
        layers.sort_by(|a, b| a.id.cmp(&b.id));
        let hex = |b: &[u8]| to_hex(&sha256(b));
        let state = Arc::new(State {
            modules: layers
                .iter()
                .map(|l| (hex(&l.module), l.module.clone()))
                .collect(),
            manifests: layers
                .iter()
                .filter_map(|l| l.manifest.as_ref())
                .chain(options.manifests.iter())
                .map(|m| (hex(m), m.clone()))
                .collect(),
            base_url: format!("http://{addr}"),
            epochs: options
                .epochs
                .values()
                .map(|e| (hex(e), e.clone()))
                .collect(),
            hints: Mutex::new(BTreeMap::new()),
            objects: Mutex::new(BTreeMap::new()),
            hub_requests: Mutex::new(BTreeMap::new()),
            storage_found: AtomicU64::new(0),
            storage_missing: AtomicU64::new(0),
            hub_down: std::sync::atomic::AtomicBool::new(false),
            sections_failing: std::sync::atomic::AtomicBool::new(false),
            check_tasks_held: std::sync::atomic::AtomicBool::new(false),
            check_tasks_released: tokio::sync::Notify::new(),
            builds: Mutex::new((BTreeMap::new(), options.build_id.clone())),
            sources: options
                .sources
                .iter()
                .map(|s| (hex(s), s.clone()))
                .collect(),
            frame_records: options
                .frame_records
                .iter()
                .map(|(_, _, r)| (hex(r), r.clone()))
                .collect(),
            space: Mutex::new(Space {
                origin: options.origin_utc_ms,
                sections: BTreeMap::new(),
                revoked: false,
                holding: false,
                reports: 0,
                report_limit: u64::MAX,
                check_tasks: Default::default(),
                check_task_requests: Vec::new(),
                reports_by_address: BTreeMap::new(),
                refusing_inputs: false,
                link_ttl_ms: 3_600_000,
                link_limit: u64::MAX,
                links_limited_until_utc_ms: i64::MIN,
                links_retry_after_s: None,
                link_answers: 0,
                permits: BTreeMap::new(),
                next_permit: 0,
            }),
            layers,
            options,
            counters: Counters::default(),
        });
        let serving = state.clone();
        let task = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let state = serving.clone();
                tokio::spawn(async move {
                    if let Err(e) = handle(stream, state).await {
                        tracing::debug!("mock hub connection ended: {e}");
                    }
                });
            }
        });
        Ok(MockHub { addr, state, task })
    }

    /// The base URL, `http://` plus the bound address.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The bound address.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The origin, once set.
    pub fn origin_utc_ms(&self) -> Option<i64> {
        self.state.space.lock().expect("space").origin
    }

    /// Every stored section by address.
    pub fn sections(&self) -> BTreeMap<String, Vec<u8>> {
        let space = self.state.space.lock().expect("space");
        space
            .sections
            .iter()
            .map(|(a, s)| (a.clone(), s.bytes.clone()))
            .collect()
    }

    /// Stores `bytes` at `address` in place of whatever was there, as the
    /// hub does after settling a dispute (`client-compute.md` section
    /// 2.7): directions then answer `ready` with the new hash.
    pub fn replace_section(&self, address: &str, bytes: Vec<u8>) {
        let mut space = self.state.space.lock().expect("space");
        space
            .sections
            .insert(address.to_string(), Stored::new(bytes));
    }

    /// Revokes the API key: every later upload is refused with `403`.
    pub fn revoke(&self) {
        self.state.space.lock().expect("space").revoked = true;
    }

    /// Signs every later link to work for `ms` milliseconds (negative:
    /// already expired when signed). One hour by default.
    pub fn set_link_ttl_ms(&self, ms: i64) {
        self.state.space.lock().expect("space").link_ttl_ms = ms;
    }

    /// Answers every links request after the first `requests` with `429`,
    /// as the hub does for a key over its hourly limit.
    pub fn limit_links(&self, requests: u64) {
        self.state.space.lock().expect("space").link_limit = requests;
    }

    /// Answers every links request with `429` for the next `ms`
    /// milliseconds, with `Retry-After: retry_after_s` when given, as the
    /// hub does for a key over its hourly limit; then links again.
    pub fn limit_links_for(&self, ms: i64, retry_after_s: Option<u64>) {
        let mut space = self.state.space.lock().expect("space");
        space.links_limited_until_utc_ms = now_utc_ms() + ms;
        space.links_retry_after_s = retry_after_s;
    }

    /// Holds every later upload to storage: the request is read and the
    /// connection kept open without an answer for as long as the mock
    /// runs.
    pub fn hold_uploads(&self) {
        self.state.space.lock().expect("space").holding = true;
    }

    /// Queues check tasks, each `(layer id, key, span index)`, to hand
    /// out at the check-tasks route, oldest first, each once.
    pub fn queue_check_tasks(&self, tasks: &[(&str, ChunkKey, u64)]) {
        let mut space = self.state.space.lock().expect("space");
        for (layer, key, span_index) in tasks {
            space.check_tasks.push_back(crate::protocol::RawCheckTask {
                layer: layer.to_string(),
                key: key.to_string(),
                span_index: *span_index,
            });
        }
    }

    /// Holds every check-tasks request from now on without an answer
    /// until [`MockHub::release_check_tasks`]: the answer is decided then,
    /// from the tasks queued by that time.
    pub fn hold_check_tasks(&self) {
        self.state.check_tasks_held.store(true, Ordering::SeqCst);
    }

    /// Answers the held check-tasks requests, and every later one at once.
    pub fn release_check_tasks(&self) {
        self.state.check_tasks_held.store(false, Ordering::SeqCst);
        self.state.check_tasks_released.notify_waiters();
    }

    /// Check tasks queued and not handed out yet.
    pub fn check_tasks_waiting(&self) -> usize {
        self.state.space.lock().expect("space").check_tasks.len()
    }

    /// Every check-tasks request so far, in the order received.
    pub fn check_task_requests(&self) -> Vec<crate::protocol::CheckTasksRequest> {
        (self.state.space.lock().expect("space"))
            .check_task_requests
            .clone()
    }

    /// Check reports counted so far, by address (lowercase hex).
    pub fn check_reports(&self) -> BTreeMap<String, u64> {
        (self.state.space.lock().expect("space"))
            .reports_by_address
            .clone()
    }

    /// Answers every check after the first `reports` with `429`, as the
    /// hub does for a key over its report limit.
    pub fn limit_checks(&self, reports: u64) {
        self.state.space.lock().expect("space").report_limit = reports;
    }

    /// Answers every later upload and check of a layer with inputs `409`:
    /// the hub holds other inputs as true (`client-compute.md` section
    /// 10.4).
    pub fn refuse_inputs(&self) {
        self.state.space.lock().expect("space").refusing_inputs = true;
    }

    /// The build's description as served.
    pub fn build(&self) -> BuildDescription {
        build_description(&self.state)
    }

    /// The hint a client gives before reading a section from storage
    /// (module docs): the key it reads at an address.
    pub fn read_hint(&self) -> ReadHint {
        let state = Arc::clone(&self.state);
        Arc::new(move |key, address| {
            state
                .hints
                .lock()
                .expect("hints")
                .insert(to_hex(address), *key);
        })
    }

    /// Every read named through [`MockHub::read_hint`] so far: the key read
    /// at each address (hex), by address.
    pub fn hinted(&self) -> BTreeMap<String, ChunkKey> {
        self.state.hints.lock().expect("hints").clone()
    }

    /// Names every cell and surface tile of `frames` down to `depth` to
    /// storage ahead, as [`MockHub::read_hint`] would one by one: for a
    /// client the test cannot reach to set the hint on (one made by
    /// `crate::api::create`). For small depths only: the count grows by
    /// eight per depth.
    pub fn index_keys(&self, frames: &[u64], depth: u8) {
        let hint = self.read_hint();
        let origin = self.origin_utc_ms().unwrap_or(0);
        let build = build_description(&self.state);
        let mut keys = Vec::new();
        for &f in frames {
            for d in 0..=depth {
                let n = 1u32 << d;
                for x in 0..n {
                    for y in 0..n {
                        for face in 0..6 {
                            if let Ok(k) = gx_core::key::SurfaceKey::new(f, face, d, x, y) {
                                keys.push(ChunkKey::Surface(k));
                            }
                        }
                        for z in 0..n {
                            if let Ok(k) = gx_core::key::CellKey::new(f, d, x, y, z) {
                                keys.push(ChunkKey::Cell(k));
                            }
                        }
                    }
                }
            }
        }
        for l in self.state.layers.iter().filter(|l| l.stored.is_some()) {
            for k in &keys {
                let (.., a) = address_of(&build, l, k, origin, 0);
                hint(k, &a);
            }
        }
    }

    /// Requests to the hub's routes so far, by route: `client-config`,
    /// `clock`, `build/active`, `build`, `directions`, `upload`, `check`,
    /// and `blob` (the old `GET` routes).
    pub fn hub_requests(&self) -> BTreeMap<String, u64> {
        self.state.hub_requests.lock().expect("requests").clone()
    }

    /// Every hub request so far.
    pub fn hub_request_total(&self) -> u64 {
        self.hub_requests().values().sum()
    }

    /// Storage reads answered `200` and `404` so far.
    pub fn storage_reads(&self) -> (u64, u64) {
        (
            self.state.storage_found.load(Ordering::SeqCst),
            self.state.storage_missing.load(Ordering::SeqCst),
        )
    }

    /// Answers every hub route `503` while `down`; storage keeps serving.
    pub fn set_hub_down(&self, down: bool) {
        self.state.hub_down.store(down, Ordering::SeqCst);
    }

    /// Answers every read under `storage/sections/` `502` while `failing`;
    /// the rest of storage keeps serving.
    pub fn fail_section_reads(&self, failing: bool) {
        self.state.sections_failing.store(failing, Ordering::SeqCst);
    }

    /// Serves `bytes` at `storage/{path}`, such as a correction's later
    /// version `sections/{address}.{sha256}`.
    pub fn put_object(&self, path: &str, bytes: Vec<u8>) {
        self.state
            .objects
            .lock()
            .expect("objects")
            .insert(path.to_string(), bytes);
    }

    /// Serves `json` as `storage/corrections.json` (`client-compute.md`
    /// section 2.7).
    pub fn set_corrections(&self, json: &str) {
        self.put_object("corrections.json", json.as_bytes().to_vec());
    }

    /// Makes `build` the active build: `GET build/active` names it and
    /// `GET build/{id}` serves it. Its layers must use modules the mock
    /// serves.
    pub fn publish_build(&self, build: BuildDescription) {
        let mut b = self.state.builds.lock().expect("builds");
        b.1 = build.build_id.clone();
        b.0.insert(build.build_id.clone(), build);
    }

    /// What the mock has served so far.
    pub fn counts(&self) -> MockCounts {
        let c = &self.state.counters;
        let l = |a: &AtomicU64| a.load(Ordering::SeqCst);
        MockCounts {
            directions_requests: l(&c.directions_requests),
            largest_batch: l(&c.largest_batch),
            missing_answers: l(&c.missing_answers),
            local_answers: l(&c.local_answers),
            ready_answers: l(&c.ready_answers),
            uploads_stored: l(&c.uploads_stored),
            uploads_matched: l(&c.uploads_matched),
            uploads_disputed: l(&c.uploads_disputed),
            checks_matched: l(&c.checks_matched),
            checks_disputed: l(&c.checks_disputed),
            checks_refused: l(&c.checks_refused),
            uploads_refused: l(&c.uploads_refused),
            uploads_held: l(&c.uploads_held),
            most_uploads_held: l(&c.most_uploads_held),
            section_reads: l(&c.section_reads),
            section_misses: l(&c.section_misses),
            module_reads: l(&c.module_reads),
            source_reads: l(&c.source_reads),
            manifest_reads: l(&c.manifest_reads),
            frame_record_reads: l(&c.frame_record_reads),
            inputs_headers: l(&c.inputs_headers),
            inputs_refused: l(&c.inputs_refused),
            link_requests: l(&c.link_requests),
            links_signed: l(&c.links_signed),
            links_stored: l(&c.links_stored),
            staging_refused: l(&c.staging_refused),
            staging_accepted: l(&c.staging_accepted),
        }
    }
}

/// Counts a held upload down when its connection ends.
struct Held<'a>(&'a AtomicU64);

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn build_description(state: &State) -> BuildDescription {
    let mut frame_records: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for (layer, frame, bytes) in &state.options.frame_records {
        frame_records
            .entry(layer.clone())
            .or_default()
            .insert(frame.to_string(), to_hex(&sha256(bytes)));
    }
    let layers = (state.layers.iter())
        .map(|l| {
            let mut c = l.config();
            if let Some(e) = state.options.epochs.get(&l.id) {
                c.source_manifest = None;
                c.source_epochs = Some(to_hex(&sha256(e)));
            }
            c
        })
        .collect();
    BuildDescription {
        build_id: state.options.build_id.clone(),
        layers,
        frame_records,
    }
}

/// A parsed request head.
struct Head {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    len: usize,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Peeks at the request head without consuming it.
async fn peek_head(stream: &TcpStream) -> std::io::Result<Option<Head>> {
    let mut buf = vec![0u8; 16 * 1024];
    loop {
        let n = stream.peek(&mut buf).await?;
        if n == 0 {
            return Ok(None);
        }
        if let Some(end) = buf[..n].windows(4).position(|w| w == b"\r\n\r\n") {
            let text = String::from_utf8_lossy(&buf[..end]).into_owned();
            let mut lines = text.split("\r\n");
            let mut first = lines.next().unwrap_or("").split(' ');
            let method = first.next().unwrap_or("").to_string();
            let path = first.next().unwrap_or("").to_string();
            let headers = lines
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect();
            return Ok(Some(Head {
                method,
                path,
                headers,
                len: end + 4,
            }));
        }
        if n == buf.len() {
            return Err(std::io::Error::other("request head too large"));
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn respond(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str("\r\n");
    stream.write_all(out.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await?;
    stream.shutdown().await
}

const IMMUTABLE: (&str, &str) = ("Cache-Control", "public, max-age=31536000, immutable");
const NO_STORE: (&str, &str) = ("Cache-Control", "no-store");
const JSON: (&str, &str) = ("Content-Type", "application/json");

async fn json(
    stream: &mut TcpStream,
    status: &str,
    body: &serde_json::Value,
) -> std::io::Result<()> {
    respond(
        stream,
        status,
        &[JSON, NO_STORE],
        body.to_string().as_bytes(),
    )
    .await
}

async fn handle(mut stream: TcpStream, state: Arc<State>) -> std::io::Result<()> {
    let Some(head) = peek_head(&stream).await? else {
        return Ok(());
    };
    let o = &state.options;
    let authorized = head.header(API_KEY_HEADER) == Some(o.api_key.as_str());
    let build = format!("/space/{}/build/{}", o.space_id, o.build_id);
    let mut sink = vec![0u8; head.len];
    stream.read_exact(&mut sink).await?;
    if head
        .header("Expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
    }
    let len: usize = head
        .header("Content-Length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).await?;
    let path = head.path.split('?').next().unwrap_or("").to_string();
    // The build routes serve every published build too
    // ([`MockHub::publish_build`]), so a client that switched builds
    // still uploads and checks.
    let build = {
        let prefix = format!("/space/{}/build/", o.space_id);
        let id = path.strip_prefix(&prefix).and_then(|r| r.split('/').next());
        match id {
            Some(id) if state.builds.lock().expect("builds").0.contains_key(id) => {
                format!("{prefix}{id}")
            }
            _ => build,
        }
    };
    if head.method == "GET" {
        if path.starts_with("/storage/sections/") && state.sections_failing.load(Ordering::SeqCst) {
            return respond(&mut stream, "502 Bad Gateway", &[NO_STORE], b"").await;
        }
        if let Some(found) = storage(&state, &path) {
            return match found {
                Some(bytes) => {
                    state.storage_found.fetch_add(1, Ordering::SeqCst);
                    let cache = if path.ends_with("corrections.json") {
                        ("Cache-Control", "max-age=60")
                    } else {
                        IMMUTABLE
                    };
                    respond(
                        &mut stream,
                        "200 OK",
                        &[("Content-Type", "application/octet-stream"), cache],
                        &bytes,
                    )
                    .await
                }
                None => {
                    state.storage_missing.fetch_add(1, Ordering::SeqCst);
                    respond(
                        &mut stream,
                        "404 Not Found",
                        &[("Cache-Control", "max-age=5")],
                        b"",
                    )
                    .await
                }
            };
        }
    }
    if head.method == "PUT" {
        if let Some(name) = head.path.strip_prefix("/storage/") {
            if state.space.lock().expect("space").holding {
                let c = &state.counters;
                let _held = Held(&c.uploads_held);
                let now = c.uploads_held.fetch_add(1, Ordering::SeqCst) + 1;
                c.most_uploads_held.fetch_max(now, Ordering::SeqCst);
                std::future::pending::<()>().await;
            }
            let status = staging_put(&state, name, &head, &body);
            return respond(&mut stream, status, &[NO_STORE], b"").await;
        }
    }
    let route = hub_route(&head.method, &path, &format!("/space/{}", o.space_id));
    *state
        .hub_requests
        .lock()
        .expect("requests")
        .entry(route.into())
        .or_default() += 1;
    if state.hub_down.load(Ordering::SeqCst) {
        return respond(&mut stream, "503 Service Unavailable", &[NO_STORE], b"").await;
    }
    if !authorized {
        return respond(&mut stream, "401 Unauthorized", &[NO_STORE], b"").await;
    }
    let space = format!("/space/{}", o.space_id);
    let path = path.as_str();
    match head.method.as_str() {
        "GET" if path == format!("{space}/client-config") => {
            json(
                &mut stream,
                "200 OK",
                &serde_json::json!({
                    "storageUrl": format!("{}/storage/", state.base_url),
                    "sourceStorageUrl": format!("{}/source-storage/", state.base_url),
                }),
            )
            .await
        }
        "GET" if path == format!("{space}/clock") => {
            let origin = {
                let mut space = state.space.lock().expect("space");
                if o.legacy_origin {
                    None
                } else {
                    Some(*space.origin.get_or_insert_with(now_utc_ms))
                }
            };
            json(
                &mut stream,
                "200 OK",
                &serde_json::json!({"originUtcMs": origin, "nowUtcMs": now_utc_ms()}),
            )
            .await
        }
        "GET" if path == format!("{space}/build/active") => {
            let active = state.builds.lock().expect("builds").1.clone();
            json(
                &mut stream,
                "200 OK",
                &serde_json::json!({"buildId": active}),
            )
            .await
        }
        "GET"
            if path
                .strip_prefix(&format!("{space}/build/"))
                .is_some_and(|id| state.builds.lock().expect("builds").0.contains_key(id)) =>
        {
            let id = &path[space.len() + "/build/".len()..];
            let desc = serde_json::to_vec(&state.builds.lock().expect("builds").0[id])
                .expect("serializes");
            respond(&mut stream, "200 OK", &[JSON, IMMUTABLE], &desc).await
        }
        "GET" if path == build => {
            let desc = serde_json::to_vec(&build_description(&state)).expect("serializes");
            respond(&mut stream, "200 OK", &[JSON, IMMUTABLE], &desc).await
        }
        "POST" if path == format!("{build}/directions") => {
            let (status, answer) = directions(&state, &body);
            json(&mut stream, status, &answer).await
        }
        "POST" if path == format!("{build}/check-tasks") => {
            loop {
                let released = state.check_tasks_released.notified();
                if !state.check_tasks_held.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
            let (status, answer) = check_tasks(&state, &body);
            json(&mut stream, status, &answer).await
        }
        "POST" if path == format!("{build}/upload-links") => {
            let (status, answer) = upload_links(&state, &body);
            let retry_after = (status.starts_with("429"))
                .then(|| state.space.lock().expect("space").links_retry_after_s)
                .flatten()
                .map(|s| s.to_string());
            match retry_after {
                Some(s) => {
                    let headers = [JSON, NO_STORE, ("Retry-After", s.as_str())];
                    respond(&mut stream, status, &headers, answer.to_string().as_bytes()).await
                }
                None => json(&mut stream, status, &answer).await,
            }
        }
        "POST" if path.starts_with(&format!("{build}/section/")) && path.ends_with("/check") => {
            let address = &path[build.len() + "/section/".len()..path.len() - "/check".len()];
            let (status, answer) = check(&state, address, &head, &body);
            json(&mut stream, status, &answer).await
        }
        "PUT" if path.starts_with(&format!("{build}/section/")) => {
            if state.space.lock().expect("space").holding {
                let c = &state.counters;
                let _held = Held(&c.uploads_held);
                let now = c.uploads_held.fetch_add(1, Ordering::SeqCst) + 1;
                c.most_uploads_held.fetch_max(now, Ordering::SeqCst);
                std::future::pending::<()>().await;
            }
            let address = &path[build.len() + "/section/".len()..];
            let (status, answer) = upload(&state, address, &head, &body);
            json(&mut stream, status, &answer).await
        }
        "GET" => {
            let found = blob(&state, path);
            match found {
                Some(bytes) => {
                    respond(
                        &mut stream,
                        "200 OK",
                        &[("Content-Type", "application/octet-stream"), IMMUTABLE],
                        &bytes,
                    )
                    .await
                }
                None => respond(&mut stream, "404 Not Found", &[NO_STORE], b"").await,
            }
        }
        _ => respond(&mut stream, "404 Not Found", &[NO_STORE], b"").await,
    }
}

/// The route a hub request counts under ([`MockHub::hub_requests`]).
fn hub_route(method: &str, path: &str, space: &str) -> &'static str {
    let Some(rest) = path.strip_prefix(space) else {
        return "blob";
    };
    match (method, rest) {
        ("GET", "/client-config") => "client-config",
        ("GET", "/clock") => "clock",
        ("GET", "/build/active") => "build/active",
        ("POST", r) if r.ends_with("/directions") => "directions",
        ("POST", r) if r.ends_with("/check-tasks") => "check-tasks",
        ("POST", r) if r.ends_with("/check") => "check",
        ("POST", r) if r.ends_with("/upload-links") => "upload-links",
        ("PUT", _) => "upload",
        ("GET", r) if r.starts_with("/build/") => "build",
        _ => "other",
    }
}

/// A storage read by path (module docs): `None` when `path` is not under
/// storage, else the object or `None` for `404`.
fn storage(state: &State, path: &str) -> Option<Option<Vec<u8>>> {
    let c = &state.counters;
    if let Some(rest) = path.strip_prefix("/storage/") {
        if let Some(bytes) = state.objects.lock().expect("objects").get(rest) {
            return Some(Some(bytes.clone()));
        }
        let found = if let Some(a) = rest.strip_prefix("sections/") {
            let found = stored_section(state, a);
            let counter = if found.is_some() {
                &c.section_reads
            } else {
                &c.section_misses
            };
            counter.fetch_add(1, Ordering::SeqCst);
            found
        } else if let Some(h) = rest.strip_prefix("modules/") {
            state.modules.get(h).cloned().inspect(|_| {
                c.module_reads.fetch_add(1, Ordering::SeqCst);
            })
        } else if let Some(h) = rest.strip_prefix("frame-records/") {
            state.frame_records.get(h).cloned().inspect(|_| {
                c.frame_record_reads.fetch_add(1, Ordering::SeqCst);
            })
        } else {
            None
        };
        return Some(found);
    }
    let rest = path.strip_prefix("/source-storage/")?;
    let found = if let Some(h) = rest.strip_prefix("sources/") {
        state.sources.get(h).cloned().inspect(|_| {
            c.source_reads.fetch_add(1, Ordering::SeqCst);
        })
    } else if let Some(h) = rest.strip_prefix("manifests/") {
        state.manifests.get(h).cloned().inspect(|_| {
            c.manifest_reads.fetch_add(1, Ordering::SeqCst);
        })
    } else if let Some(h) = rest.strip_prefix("epochs/") {
        state.epochs.get(h).cloned()
    } else {
        None
    };
    Some(found)
}

/// The section stored at `address`, or one a stored layer makes for the
/// key a client named at that address ([`MockHub::read_hint`]).
fn stored_section(state: &State, address: &str) -> Option<Vec<u8>> {
    if let Some(s) = state.space.lock().expect("space").sections.get(address) {
        return Some(s.bytes.clone());
    }
    let key = *state.hints.lock().expect("hints").get(address)?;
    let origin = state.space.lock().expect("space").origin.unwrap_or(0);
    let build = build_description(state);
    let exclusive = exclusive_owners(state);
    for l in &state.layers {
        if l.stored.is_none() || is_empty_for_layer(l, &key, &exclusive) {
            continue;
        }
        if l.span_seconds != 0 || !l.inputs.is_empty() {
            continue;
        }
        let (.., a) = address_of(&build, l, &key, origin, 0);
        if to_hex(&a) != address {
            continue;
        }
        let bytes = match key {
            ChunkKey::Cell(cell) => (l.stored.as_ref()?.0)(&cell),
            ChunkKey::Surface(tile) => match &l.stored_surfaces {
                Some(make) => (make.0)(&tile),
                None => gx_core::surface::encode_empty(&tile),
            },
            _ => return None,
        };
        let mut space = state.space.lock().expect("space");
        space
            .sections
            .entry(address.to_string())
            .or_insert_with(|| Stored::new(bytes.clone()));
        return Some(bytes);
    }
    None
}

fn blob(state: &State, path: &str) -> Option<Vec<u8>> {
    let c = &state.counters;
    let (counter, bytes) = if let Some(a) = path.strip_prefix("/section/") {
        let space = state.space.lock().expect("space");
        (
            &c.section_reads,
            space.sections.get(a).map(|s| s.bytes.clone()),
        )
    } else if let Some(h) = path.strip_prefix("/module/") {
        (&c.module_reads, state.modules.get(h).cloned())
    } else if let Some(h) = path.strip_prefix("/frame-record/") {
        (&c.frame_record_reads, state.frame_records.get(h).cloned())
    } else if let Some(h) = path.strip_prefix("/source-manifest/") {
        (&c.manifest_reads, state.manifests.get(h).cloned())
    } else {
        let h = path.strip_prefix("/source/")?;
        (&c.source_reads, state.sources.get(h).cloned())
    };
    if bytes.is_some() {
        counter.fetch_add(1, Ordering::SeqCst);
    }
    bytes
}

fn refusal(reason: &str) -> serde_json::Value {
    serde_json::json!({ "error": reason })
}

/// The frames owned by an exclusive layer, and their owner.
fn exclusive_owners(state: &State) -> BTreeMap<u64, &str> {
    state
        .layers
        .iter()
        .filter(|l| l.exclusive)
        .flat_map(|l| match &l.attachment {
            Attachment::Frames(f) => f.iter().map(|&id| (id, l.id.as_str())).collect(),
            Attachment::All => Vec::new(),
        })
        .collect()
}

/// `true` when layer `l` is `empty` for `key`: attachments, exclusivity,
/// and maximum depths apply to cells and to surface tiles (their level as
/// the depth), as the hub applies them. A layer of stored matter has no
/// surface tiles unless it stores those too. The registry key is never empty.
fn is_empty_for(l: &MockLayer, key: &ChunkKey, exclusive: &BTreeMap<u64, &str>) -> bool {
    is_empty_for_layer(l, key, exclusive)
        || (l.stored.is_some()
            && l.stored_surfaces.is_none()
            && matches!(key, ChunkKey::Surface(_)))
}

/// `true` when layer `l` is `empty` for `key` by the rule of
/// `client-compute.md` section 2.4 alone: a cell key is `empty` for an
/// overlay or a sheet layer.
fn is_empty_for_layer(l: &MockLayer, key: &ChunkKey, exclusive: &BTreeMap<u64, &str>) -> bool {
    let placed = match key {
        ChunkKey::Cell(_) if l.overlay || l.sheet => return true,
        ChunkKey::Cell(cell) => Some((cell.frame_id, cell.depth)),
        ChunkKey::Surface(t) => Some((t.frame_id, t.level)),
        ChunkKey::Registry | ChunkKey::Frame(_) => None,
    };
    let Some((frame_id, depth)) = placed else {
        return false;
    };
    let owned_elsewhere =
        !l.overlay && !l.sheet && exclusive.get(&frame_id).is_some_and(|owner| *owner != l.id);
    !l.attachment.contains(frame_id) || owned_elsewhere || depth > l.max_depth_for(frame_id)
}

/// The inputs of layer `l`'s section for `key` at span `span`: module,
/// manifest, the origin it receives, and the address: version 1, or
/// version 2 over the slots of `build` for a layer with inputs
/// (`client-compute.md` sections 3 and 10.5).
fn address_of(
    build: &BuildDescription,
    l: &MockLayer,
    key: &ChunkKey,
    origin: i64,
    span: u64,
) -> ([u8; 32], Option<[u8; 32]>, i64, [u8; 32]) {
    let address_origin = if l.uses_origin { origin } else { 0 };
    let module = sha256(&l.module);
    let manifest = l.manifest.as_ref().map(|m| sha256(m));
    let address = if l.inputs.is_empty() {
        section_address(
            &module,
            manifest.as_ref(),
            address_origin,
            l.span_seconds,
            span,
            key,
        )
    } else {
        let config = build.layer_by_id(&l.id).expect("the layer is in the build");
        let slots = build
            .slots(config, span, origin)
            .expect("the mock's layer inputs are valid");
        gx_core::address::section_address_v2(
            &module,
            manifest.as_ref(),
            address_origin,
            l.span_seconds,
            span,
            &slots,
            key,
        )
        .expect("a layer with inputs has slots")
    };
    (module, manifest, address_origin, address)
}

/// Checks `X-Inputs-Sha256` of an upload or check of `l`
/// (`client-compute.md` section 10.4): required for a layer with inputs
/// (`400` without), `409` while [`MockHub::refuse_inputs`] holds. `None`
/// to go on.
fn inputs_refusal(
    state: &State,
    space: &Space,
    l: &MockLayer,
    head: &Head,
) -> Option<(&'static str, &'static str)> {
    if l.inputs.is_empty() {
        return None;
    }
    let c = &state.counters;
    match head.header(INPUTS_SHA256_HEADER) {
        Some(h) if gx_worker::job::is_hex_name(h) => {
            c.inputs_headers.fetch_add(1, Ordering::SeqCst);
        }
        _ => return Some(("400 Bad Request", "X-Inputs-Sha256 is missing")),
    }
    if space.refusing_inputs {
        c.inputs_refused.fetch_add(1, Ordering::SeqCst);
        return Some(("409 Conflict", "the inputs are not the ones held as true"));
    }
    None
}

/// Answers a directions request (`client-compute.md` section 2.4).
fn directions(state: &State, body: &[u8]) -> (&'static str, serde_json::Value) {
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Body {
        t_utc_ms: i64,
        keys: Vec<String>,
    }
    let Ok(req) = serde_json::from_slice::<Body>(body) else {
        return (
            "400 Bad Request",
            refusal("the body is not a directions request"),
        );
    };
    if req.keys.len() > crate::protocol::MAX_DIRECTION_KEYS {
        return ("400 Bad Request", refusal("at most 512 keys per request"));
    }
    let mut keys = Vec::with_capacity(req.keys.len());
    for k in &req.keys {
        match k.parse::<ChunkKey>() {
            Ok(key) => keys.push(key),
            Err(_) => return ("400 Bad Request", refusal("not a chunk key")),
        }
    }
    let now = now_utc_ms();
    let origin = {
        let mut space = state.space.lock().expect("space");
        *space.origin.get_or_insert(now)
    };
    if req.t_utc_ms < origin - TOLERANCE_MS {
        return (
            "422 Unprocessable Entity",
            refusal("'tUtcMs' is before the origin"),
        );
    }
    if req.t_utc_ms > now + TOLERANCE_MS {
        return ("422 Unprocessable Entity", refusal("'tUtcMs' is after now"));
    }
    let t = req.t_utc_ms.max(origin);
    let c = &state.counters;
    c.directions_requests.fetch_add(1, Ordering::SeqCst);
    c.largest_batch
        .fetch_max(keys.len() as u64, Ordering::SeqCst);
    let exclusive = exclusive_owners(state);
    let build = build_description(state);
    // Every answer per key and layer: `None` for empty, else the address
    // and its inputs.
    let mut placed = Vec::with_capacity(keys.len());
    let mut unmade = Vec::new();
    {
        let space = state.space.lock().expect("space");
        for key in &keys {
            let mut row = Vec::with_capacity(state.layers.len());
            for (index, l) in state.layers.iter().enumerate() {
                if is_empty_for(l, key, &exclusive) {
                    row.push(None);
                    continue;
                }
                let address_origin = if l.uses_origin { origin } else { 0 };
                let span = span_index(t, address_origin, l.span_seconds).unwrap_or(0);
                let inputs = address_of(&build, l, key, origin, span);
                let hex = to_hex(&inputs.3);
                let stored = match key {
                    ChunkKey::Cell(_) => l.stored.is_some(),
                    ChunkKey::Surface(_) => l.stored_surfaces.is_some(),
                    _ => false,
                };
                if stored && !space.sections.contains_key(&hex) {
                    unmade.push((hex.clone(), index, *key));
                }
                row.push(Some((index, span, inputs, hex)));
            }
            placed.push(row);
        }
    }
    // Stored layers' sections are made outside the lock, so requests run
    // in parallel; their hash is part of the answer.
    let made: Vec<(String, Stored)> = unmade
        .into_iter()
        .filter_map(|(hex, index, key)| {
            let l = &state.layers[index];
            let bytes = match key {
                ChunkKey::Cell(cell) => (l.stored.as_ref()?.0)(&cell),
                ChunkKey::Surface(tile) => (l.stored_surfaces.as_ref()?.0)(&tile),
                _ => return None,
            };
            Some((hex, Stored::new(bytes)))
        })
        .collect();
    let mut space = state.space.lock().expect("space");
    for (hex, s) in made {
        space.sections.entry(hex).or_insert(s);
    }
    let mut results = Vec::with_capacity(keys.len());
    for (row, name) in placed.into_iter().zip(&req.keys) {
        let mut layers = Vec::with_capacity(state.layers.len());
        for (l, answer) in state.layers.iter().zip(row) {
            let mut d = RawDirection {
                layer: l.id.clone(),
                state: "empty".into(),
                ..RawDirection::default()
            };
            let Some((_, span, (module, manifest, address_origin, _), hex)) = answer else {
                layers.push(d);
                continue;
            };
            d.address = Some(hex.clone());
            match space.sections.get(&hex) {
                Some(stored) if l.shared => {
                    d.state = "ready".into();
                    d.sha256 = Some(to_hex(&stored.sha256));
                    c.ready_answers.fetch_add(1, Ordering::SeqCst);
                }
                _ => {
                    d.state = if l.shared { "missing" } else { "local" }.into();
                    d.module = Some(to_hex(&module));
                    d.source_manifest = manifest.as_ref().map(|m| to_hex(m));
                    d.origin_utc_ms = Some(address_origin);
                    d.span_index = Some(span);
                    d.span_seconds = Some(l.span_seconds);
                    let counter = if l.shared {
                        &c.missing_answers
                    } else {
                        &c.local_answers
                    };
                    counter.fetch_add(1, Ordering::SeqCst);
                }
            }
            layers.push(d);
        }
        results.push(serde_json::json!({ "key": name, "layers": layers }));
    }
    (
        "200 OK",
        serde_json::json!({ "originUtcMs": origin, "results": results }),
    )
}

/// Answers a links request (`client-compute.md` section 2.5), in the
/// hub's order of checks.
fn upload_links(state: &State, body: &[u8]) -> (&'static str, serde_json::Value) {
    let c = &state.counters;
    c.link_requests.fetch_add(1, Ordering::SeqCst);
    let Ok(req) = serde_json::from_slice::<crate::protocol::LinksRequest>(body) else {
        return (
            "400 Bad Request",
            refusal("the body is not a links request"),
        );
    };
    if req.sections.len() > gx_worker::LINK_BATCH {
        return ("400 Bad Request", refusal("too many sections"));
    }
    let mut space = state.space.lock().expect("space");
    space.link_answers += 1;
    if space.link_answers > space.link_limit || now_utc_ms() < space.links_limited_until_utc_ms {
        return ("429 Too Many Requests", refusal("over the link limit"));
    }
    let origin = space.origin.unwrap_or(0);
    let build = build_description(state);
    let owners = exclusive_owners(state);
    let now = now_utc_ms();
    let mut results = Vec::with_capacity(req.sections.len());
    for r in &req.sections {
        let refused = |status: u16, reason: &str| {
            c.uploads_refused.fetch_add(1, Ordering::SeqCst);
            crate::protocol::LinkResult {
                address: r.address.clone(),
                result: "refused".into(),
                status: Some(status),
                reason: Some(reason.into()),
                ..Default::default()
            }
        };
        if space.revoked {
            results.push(refused(403, "the key is revoked"));
            continue;
        }
        let Some(l) = state.layers.iter().find(|l| l.id == r.layer) else {
            results.push(refused(400, "unknown layer"));
            continue;
        };
        let Ok(key) = r.key.parse::<ChunkKey>() else {
            results.push(refused(400, "not a chunk key"));
            continue;
        };
        if is_empty_for(l, &key, &owners)
            || to_hex(&address_of(&build, l, &key, origin, r.span_index).3) != r.address
        {
            results.push(refused(400, "the address does not match"));
            continue;
        }
        if !l.shared {
            results.push(refused(403, "the layer is unshared"));
            continue;
        }
        if !l.inputs.is_empty() {
            if !r
                .inputs_sha256
                .as_deref()
                .is_some_and(gx_worker::job::is_hex_name)
            {
                results.push(refused(400, "inputsSha256 is missing"));
                continue;
            }
            c.inputs_headers.fetch_add(1, Ordering::SeqCst);
            if space.refusing_inputs {
                c.inputs_refused.fetch_add(1, Ordering::SeqCst);
                results.push(refused(409, "the inputs are not the ones held as true"));
                continue;
            }
        }
        let Some(hash) = gx_worker::job::parse_hash(&r.sha256) else {
            results.push(refused(400, "sha256 is not a hash"));
            continue;
        };
        if let Some(stored) = space.sections.get(&r.address) {
            c.links_stored.fetch_add(1, Ordering::SeqCst);
            results.push(crate::protocol::LinkResult {
                address: r.address.clone(),
                result: "stored".into(),
                sha256: Some(to_hex(&stored.sha256)),
                ..Default::default()
            });
            continue;
        }
        space.next_permit += 1;
        let id = format!("p{}", space.next_permit);
        let name = format!("staging/{now:013}-{id}");
        let expires = now + space.link_ttl_ms;
        let checksum = base64(&hash);
        let url = format!(
            "{}/storage/{name}?expires={expires}&signature={}",
            state.base_url,
            link_signature(&name, expires, &checksum)
        );
        space.permits.insert(
            id,
            Permit {
                address: r.address.clone(),
                key,
                kind: l.kind(),
            },
        );
        c.links_signed.fetch_add(1, Ordering::SeqCst);
        results.push(crate::protocol::LinkResult {
            address: r.address.clone(),
            result: "link".into(),
            url: Some(url),
            headers: Some(BTreeMap::from([(CHECKSUM_HEADER.to_string(), checksum)])),
            expires_utc_ms: Some(expires),
            ..Default::default()
        });
    }
    (
        "200 OK",
        serde_json::to_value(crate::protocol::LinksResponse { results }).expect("serializes"),
    )
}

/// A `PUT` to storage with a link (module docs): checks the link the way
/// storage does, then takes the upload in. Returns the status line.
fn staging_put(state: &State, target: &str, head: &Head, body: &[u8]) -> &'static str {
    let c = &state.counters;
    let refuse = || {
        c.staging_refused.fetch_add(1, Ordering::SeqCst);
        "403 Forbidden"
    };
    let (name, query) = target.split_once('?').unwrap_or((target, ""));
    let name = name.split('?').next().unwrap_or(name);
    let q: BTreeMap<&str, &str> = query.split('&').filter_map(|p| p.split_once('=')).collect();
    let (Some(expires), Some(signature), Some(checksum)) = (
        q.get("expires").and_then(|e| e.parse::<i64>().ok()),
        q.get("signature"),
        head.header(CHECKSUM_HEADER),
    ) else {
        return refuse();
    };
    if !name.starts_with("staging/")
        || link_signature(name, expires, checksum) != *signature
        || expires < now_utc_ms()
        || base64(&sha256(body)) != checksum
    {
        return refuse();
    }
    let Some(id) = name.rsplit('-').next() else {
        return refuse();
    };
    let mut space = state.space.lock().expect("space");
    let Some(permit) = space.permits.remove(id) else {
        return refuse();
    };
    c.staging_accepted.fetch_add(1, Ordering::SeqCst);
    // Intake (section 2.5), at once.
    if let Some(stored) = space.sections.get_mut(&permit.address) {
        if stored.sha256 == sha256(body) {
            stored.matches += 1;
            c.uploads_matched.fetch_add(1, Ordering::SeqCst);
        } else {
            c.uploads_disputed.fetch_add(1, Ordering::SeqCst);
        }
        return "200 OK";
    }
    if gx_core::validate_for_kind(&permit.key.to_string(), body, permit.kind).is_err() {
        c.uploads_refused.fetch_add(1, Ordering::SeqCst);
        return "200 OK";
    }
    space
        .sections
        .insert(permit.address, Stored::new(body.to_vec()));
    c.uploads_stored.fetch_add(1, Ordering::SeqCst);
    "200 OK"
}

/// Applies an upload (`client-compute.md` section 2.5), in the hub's order
/// of checks.
fn upload(
    state: &State,
    address: &str,
    head: &Head,
    body: &[u8],
) -> (&'static str, serde_json::Value) {
    let c = &state.counters;
    let refuse = |status: &'static str, reason: &str| {
        c.uploads_refused.fetch_add(1, Ordering::SeqCst);
        (status, refusal(reason))
    };
    let mut space = state.space.lock().expect("space");
    if space.revoked {
        return refuse("403 Forbidden", "the key is revoked");
    }
    let Some(l) = head
        .header(LAYER_HEADER)
        .and_then(|id| state.layers.iter().find(|l| l.id == id))
    else {
        return refuse("400 Bad Request", "unknown X-Layer");
    };
    let Some(key) = head
        .header(KEY_HEADER)
        .and_then(|k| k.parse::<ChunkKey>().ok())
    else {
        return refuse("400 Bad Request", "X-Key is not a chunk key");
    };
    let Some(span) = head
        .header(SPAN_INDEX_HEADER)
        .and_then(|s| s.parse::<u64>().ok())
    else {
        return refuse("400 Bad Request", "X-Span-Index is not an integer");
    };
    if is_empty_for(l, &key, &exclusive_owners(state)) {
        return refuse("400 Bad Request", "the layer is empty for this key");
    }
    let origin = space.origin.unwrap_or(0);
    let build = build_description(state);
    if to_hex(&address_of(&build, l, &key, origin, span).3) != address {
        return refuse("400 Bad Request", "the address does not match the headers");
    }
    if !l.shared {
        return refuse("403 Forbidden", "the layer is unshared");
    }
    if let Some((status, reason)) = inputs_refusal(state, &space, l, head) {
        return refuse(status, reason);
    }
    let claimed = head.header(CONTENT_SHA256_HEADER).unwrap_or("");
    if let Some(stored) = space.sections.get_mut(address) {
        return if to_hex(&stored.sha256) == claimed {
            stored.matches += 1;
            c.uploads_matched.fetch_add(1, Ordering::SeqCst);
            ("200 OK", serde_json::json!({ "result": "match" }))
        } else {
            c.uploads_disputed.fetch_add(1, Ordering::SeqCst);
            ("202 Accepted", serde_json::json!({ "result": "disputed" }))
        };
    }
    if to_hex(&sha256(body)) != claimed {
        return refuse(
            "400 Bad Request",
            "the body does not hash to X-Content-Sha256",
        );
    }
    if let Err(e) = gx_core::validate_for_kind(&key.to_string(), body, l.kind()) {
        return refuse("400 Bad Request", &e.to_string());
    }
    space
        .sections
        .insert(address.to_string(), Stored::new(body.to_vec()));
    c.uploads_stored.fetch_add(1, Ordering::SeqCst);
    ("201 Created", serde_json::json!({}))
}

/// `POST .../check-tasks` (module docs).
fn check_tasks(state: &State, body: &[u8]) -> (&'static str, serde_json::Value) {
    use crate::protocol::{CheckTasksRequest, MAX_CHECK_TASKS, MAX_NEAR_KEYS};
    let Ok(req) = serde_json::from_slice::<CheckTasksRequest>(body) else {
        return (
            "400 Bad Request",
            refusal("the body is not {\"max\", \"near\"}"),
        );
    };
    if req.max > MAX_CHECK_TASKS || req.near.len() > MAX_NEAR_KEYS {
        return (
            "400 Bad Request",
            refusal("max above 4 or more than 16 near keys"),
        );
    }
    let mut space = state.space.lock().expect("space");
    let n = req.max.min(space.check_tasks.len());
    let tasks: Vec<_> = space.check_tasks.drain(..n).collect();
    space.check_task_requests.push(req);
    ("200 OK", serde_json::json!({ "tasks": tasks }))
}

/// Applies a check (`client-compute.md` section 2.6).
fn check(
    state: &State,
    address: &str,
    head: &Head,
    body: &[u8],
) -> (&'static str, serde_json::Value) {
    let c = &state.counters;
    let refuse = |status: &'static str, reason: &str| {
        c.checks_refused.fetch_add(1, Ordering::SeqCst);
        (status, refusal(reason))
    };
    let mut space = state.space.lock().expect("space");
    if space.revoked {
        return refuse("403 Forbidden", "the key is revoked");
    }
    let Some(l) = head
        .header(LAYER_HEADER)
        .and_then(|id| state.layers.iter().find(|l| l.id == id))
    else {
        return refuse("400 Bad Request", "unknown X-Layer");
    };
    let Some(key) = head
        .header(KEY_HEADER)
        .and_then(|k| k.parse::<ChunkKey>().ok())
    else {
        return refuse("400 Bad Request", "X-Key is not a chunk key");
    };
    let Some(span) = head
        .header(SPAN_INDEX_HEADER)
        .and_then(|s| s.parse::<u64>().ok())
    else {
        return refuse("400 Bad Request", "X-Span-Index is not an integer");
    };
    if is_empty_for(l, &key, &exclusive_owners(state)) {
        return refuse("400 Bad Request", "the layer is empty for this key");
    }
    let origin = space.origin.unwrap_or(0);
    let build = build_description(state);
    if to_hex(&address_of(&build, l, &key, origin, span).3) != address {
        return refuse("400 Bad Request", "the address does not match the headers");
    }
    if !l.shared {
        return refuse("403 Forbidden", "the layer is unshared");
    }
    if let Some((status, reason)) = inputs_refusal(state, &space, l, head) {
        return refuse(status, reason);
    }
    let Some(reported) = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("sha256")?.as_str().map(str::to_string))
    else {
        return refuse("400 Bad Request", "the body is not {\"sha256\"}");
    };
    if space.reports >= space.report_limit {
        return refuse("429 Too Many Requests", "over the report limit");
    }
    space.reports += 1;
    *space
        .reports_by_address
        .entry(address.to_string())
        .or_default() += 1;
    let Some(stored) = space.sections.get_mut(address) else {
        return refuse("404 Not Found", "nothing is stored at the address");
    };
    if to_hex(&stored.sha256) == reported {
        stored.matches += 1;
        c.checks_matched.fetch_add(1, Ordering::SeqCst);
        ("200 OK", serde_json::json!({ "result": "match" }))
    } else {
        c.checks_disputed.fetch_add(1, Ordering::SeqCst);
        ("202 Accepted", serde_json::json!({ "result": "disputed" }))
    }
}

/// `module` with a custom section (WebAssembly section id 0, ignored when
/// the module runs) named `gx-mock-layer` holding `id`: the same code
/// under another hash, so each layer's sections have their own addresses.
pub fn named_module(mut module: Vec<u8>, id: &str) -> Vec<u8> {
    fn leb(mut n: usize, out: &mut Vec<u8>) {
        loop {
            let byte = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }
    let name = b"gx-mock-layer";
    let mut body = Vec::new();
    leb(name.len(), &mut body);
    body.extend_from_slice(name);
    body.extend_from_slice(id.as_bytes());
    module.push(0);
    leb(body.len(), &mut module);
    module.extend(body);
    module
}

/// A module that answers every request with `section` and reads no
/// sources: for a layer attached to no frames, which is only ever directed
/// for the registry key, `section` is that layer's registry. It has no
/// imports and only the exports of the module ABI (`client-compute.md`
/// section 4).
pub fn registry_module(section: &[u8]) -> Vec<u8> {
    const DATA_AT: usize = 1024;
    let heap = (DATA_AT + section.len()).div_ceil(8) * 8;
    let pages = (heap + (1 << 16)).div_ceil(1 << 16);
    let escaped: String = section.iter().map(|b| format!("\\{b:02x}")).collect();
    let packed = ((DATA_AT as u64) << 32) | section.len() as u64;
    let text = format!(
        r#"(module
  (memory (export "memory") {pages})
  (global $heap (mut i32) (i32.const {heap}))
  (data (i32.const {DATA_AT}) "{escaped}")
  (func (export "gx_abi_version") (result i32) (i32.const 1))
  (func (export "gx_alloc") (param $len i32) (result i32)
    (local $p i32)
    (local.set $p (global.get $heap))
    (global.set $heap
      (i32.and (i32.add (i32.add (local.get $p) (local.get $len)) (i32.const 7)) (i32.const -8)))
    (block $fits
      (br_if $fits (i32.le_u (global.get $heap) (i32.shl (memory.size) (i32.const 16))))
      (drop (memory.grow
        (i32.add
          (i32.shr_u (i32.sub (global.get $heap) (i32.shl (memory.size) (i32.const 16))) (i32.const 16))
          (i32.const 1)))))
    (local.get $p))
  (func (export "gx_free") (param i32 i32))
  (func (export "gx_sources") (param i32 i32) (result i64) (i64.const 0))
  (func (export "gx_compile") (param i32 i32 i32 i32) (result i64) (i64.const {packed}))
  (func (export "gx_last_error") (result i64) (i64.const 0)))"#
    );
    wat::parse_str(text).expect("the registry module assembles")
}

/// The layer that declares the frames: [`registry_module`] over
/// `registry`, attached to no frames.
pub fn registry_layer(id: &str, registry: &[u8]) -> MockLayer {
    MockLayer {
        id: id.into(),
        module: registry_module(registry),
        manifest: None,
        attachment: Attachment::Frames(Vec::new()),
        exclusive: false,
        overlay: false,
        sheet: false,
        target: None,
        shown: true,
        stored_surfaces: None,
        max_depth: BTreeMap::new(),
        span_seconds: 0,
        uses_origin: false,
        stored: None,
        shared: true,
        inputs: Vec::new(),
    }
}

/// A layer on every frame, filled to `max_depth`, whose every cell section
/// is stored already and made by `make` on its first read
/// ([`MockLayer::stored`]). Its module answers only the registry key, with
/// an empty registry, and names the layer ([`named_module`]): a section's
/// address is made from its module, not its layer (`client-compute.md`
/// section 3), so two stored layers with one module would store their
/// different sections at one address.
pub fn stored_layer(id: &str, max_depth: u8, make: SectionMaker) -> MockLayer {
    let empty = gx_core::registry::encode(&gx_core::registry::Registry::empty());
    MockLayer {
        id: id.into(),
        module: named_module(registry_module(&empty), id),
        manifest: None,
        attachment: Attachment::All,
        exclusive: false,
        overlay: false,
        sheet: false,
        target: None,
        shown: true,
        stored_surfaces: None,
        max_depth: [("*".to_string(), max_depth)].into(),
        span_seconds: 0,
        uses_origin: false,
        stored: Some(make),
        shared: true,
        inputs: Vec::new(),
    }
}

/// The parameters of one of the core example module's tiles: the frame's
/// cube edge (meters), a base density (kilograms per cubic meter), and a
/// temperature (kelvin), three `f64` LE values. The tile's id is the frame
/// id shifted left by 5 bits with the depth in the low 5 bits. Both are the
/// example module's own conventions, private to it.
pub fn example_tile(root_extent: f64, base_density: f64, temperature: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    for v in [root_extent, base_density, temperature] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A matter layer running the core example module `module` on every frame
/// in `frames` (id and cube edge, meters), filled to `max_depth`, with one
/// tile per frame and depth. Returns the layer and its tiles.
pub fn example_matter_layer(
    id: &str,
    module: &[u8],
    frames: &[(u64, f64)],
    max_depth: u8,
    base_density: f64,
    temperature: f64,
) -> (MockLayer, Vec<Vec<u8>>) {
    let mut entries = Vec::new();
    let mut tiles = Vec::new();
    for &(frame, extent) in frames {
        let tile = example_tile(extent, base_density, temperature);
        for depth in 0..=max_depth {
            entries.push(Entry {
                id: frame.wrapping_shl(5) | u64::from(depth),
                sha256: sha256(&tile),
                length: tile.len() as u64,
            });
        }
        tiles.push(tile);
    }
    let manifest = manifest::encode(&Manifest::new(entries).expect("tile ids are unique"));
    let layer = MockLayer {
        id: id.into(),
        module: module.to_vec(),
        manifest: Some(manifest),
        attachment: Attachment::All,
        exclusive: false,
        overlay: false,
        sheet: false,
        target: None,
        shown: true,
        stored_surfaces: None,
        max_depth: [("*".to_string(), max_depth)].into(),
        span_seconds: 0,
        uses_origin: false,
        stored: None,
        shared: true,
        inputs: Vec::new(),
    };
    (layer, tiles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::registry::{self, Registry};

    #[test]
    fn registry_module_is_admitted_and_answers_its_bytes() {
        let reg = registry::encode(&Registry::empty());
        let wasm = registry_module(&reg);
        let host = gx_module_host::ModuleHost::new().unwrap();
        let m = host.load(&wasm, &sha256(&wasm)).unwrap();
        let req = gx_core::module_io::ModuleRequest {
            origin_utc_ms: 0,
            span_seconds: 0,
            span_index: 0,
            key: ChunkKey::Registry,
        };
        assert!(m.sources(&req).unwrap().is_empty());
        assert_eq!(m.compile(&req, &[]).unwrap(), reg);
    }
}
