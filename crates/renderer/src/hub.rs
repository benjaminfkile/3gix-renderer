//! The native hub client, version 2: the client config, the clock, the
//! build and its layers, kept on disk so the client starts without the
//! hub; directions (old clients only); content-addressed reads from
//! storage through the CDN; uploads with the section 2.5 headers, and
//! check reports ([`HubClient::check`], section 2.6). There is no
//! readiness socket: nothing waits on another client.
//!
//! Implements the client side of `client-compute.md` sections 2.3 to 2.7
//! and 7 over [`crate::protocol`] and [`crate::plan`]:
//!
//! - [`HubClient::connect`] starts from the kept copy ([`Kept`], section
//!   2.3) of the client config, the clock origin, the active build id, and
//!   its build description when there is one, without asking the hub;
//!   otherwise it reads `GET /space/{s}/client-config` (unless both
//!   storage URLs are overridden), `GET /space/{s}/clock`, `GET
//!   /space/{s}/build/active` (unless a build id is configured), and `GET
//!   /space/{s}/build/{b}`, and keeps each answer.
//! - [`HubClient::keep_up`] asks the hub in the background: the clock
//!   every minute ([`crate::protocol::CLOCK_SYNC_SECONDS`]), the client
//!   config once, and every [`BACKGROUND_SECONDS`] the active build (a new
//!   one's description is read and kept, then offered through
//!   [`HubClient::take_new_build`]) and `{storageUrl}corrections.json`
//!   (section 2.7, kept; a `404` is no corrections). A failure is logged
//!   and tried again on the next round, so a client started from its kept
//!   copy keeps retrying a hub that is down.
//! - [`HubClient::get_blob`] reads modules and frame records from
//!   `{storageUrl}` and source tiles, manifests, and epoch indexes from
//!   `{sourceStorageUrl}` ([`crate::plan::Storage`]); no hub `GET` route
//!   for blobs is used. [`HubClient::read_section`] reads
//!   `{storageUrl}sections/{address}` and [`HubClient::read_object`] a
//!   correction's object. Storage reads carry no API key.
//! - [`HubClient::directions`] posts one batch of at most 512 keys (kept
//!   for the old directions loop; the native fetcher decides from the
//!   build instead and never calls it).
//! - [`HubClient::upload`] offers a computed `missing` section once, with
//!   `X-Layer`, `X-Key`, `X-Span-Index`, `X-Content-Sha256`, and `Expect:
//!   100-continue`, and returns the hub's status (`201` stored, `200`
//!   matched, `202` disputed). Uploads move to storage in a later wave.
//! - [`HubClient::hub_requests`] counts every request sent to the hub, by
//!   route.
//!
//! The batching, retries, and per-layer flow live in
//! [`crate::directions`]; the fetcher that drives them is
//! [`crate::stream::Fetcher`]. Every hub request carries the API key in
//! `X-API-Key`; the key is never logged.

use crate::config::{ApiKey, Config};
use crate::plan::{ClientConfig, Corrections, Storage};
pub use crate::protocol::API_KEY_HEADER;
use crate::protocol::{
    status_problem, ActiveBuild, BuildDescription, Clock, ClockSync, DirectionsRequest,
    DirectionsResponse, Routes, MAX_DIRECTION_KEYS,
};
use anyhow::{anyhow, bail, Context, Result};
use gx_core::key::ChunkKey;
use gx_core::sha256::to_hex;
use gx_worker::{BlobKind, ComputeJob};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How often the active build and the corrections are asked again in the
/// background, seconds (`client-compute.md` sections 2.3 and 2.7).
pub const BACKGROUND_SECONDS: f64 = 300.0;

/// The hub's answer to a links request ([`HubClient::upload_links`]).
#[derive(Clone, Debug)]
pub enum LinksAnswer {
    /// One result per section asked for, in order.
    Links(Vec<crate::protocol::LinkResult>),
    /// `429` for the whole request: the API key is over its link limit,
    /// with the hub's `Retry-After` in milliseconds when it sent one.
    OverLimit {
        /// The `Retry-After` header, milliseconds.
        retry_after_ms: Option<i64>,
    },
}

/// A `Retry-After` header's delay in seconds as milliseconds; `None` for
/// any other form (an HTTP date is not read: the client's own doubling
/// applies).
pub fn retry_after_ms(value: &str) -> Option<i64> {
    let seconds: i64 = value.trim().parse().ok()?;
    (seconds >= 0).then(|| seconds.saturating_mul(1_000))
}

/// How long one upload to storage may take before it counts as failed
/// and is tried again (`client-compute.md` section 2.5).
pub const UPLOAD_TIMEOUT: Duration = Duration::from_secs(120);

/// The startup answers kept on disk (`client-compute.md` sections 2.3 and
/// 6): the client config, the clock origin, the active build id, every
/// build description read, and the corrections. They live in `kept/` under
/// the cache directory, one directory per space, outside the size-evicted
/// cache, and are written whole (a temporary file renamed into place).
#[derive(Clone, Debug)]
pub struct Kept {
    dir: PathBuf,
}

/// The kept clock origin.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct KeptClock {
    origin_utc_ms: i64,
}

impl Kept {
    /// The kept answers of `space_id` under the cache directory
    /// `cache_dir`. `None` for a space id that is not a plain name
    /// (letters, digits, `-`, `_`).
    pub fn new(cache_dir: &Path, space_id: &str) -> Option<Kept> {
        let plain = !space_id.is_empty()
            && space_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        plain.then(|| Kept {
            dir: cache_dir.join("kept").join(space_id),
        })
    }

    fn read(&self, name: &str) -> Option<Vec<u8>> {
        std::fs::read(self.dir.join(name)).ok()
    }

    fn read_json<T: DeserializeOwned>(&self, name: &str) -> Option<T> {
        serde_json::from_slice(&self.read(name)?).ok()
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        let tmp = self.dir.join(format!(".{name}.tmp"));
        let r = std::fs::create_dir_all(&self.dir)
            .and_then(|_| std::fs::write(&tmp, bytes))
            .and_then(|_| std::fs::rename(&tmp, self.dir.join(name)));
        if let Err(e) = r {
            tracing::warn!(name, "could not keep the answer on disk: {e}");
        }
    }

    fn write_json<T: Serialize>(&self, name: &str, value: &T) {
        if let Ok(bytes) = serde_json::to_vec(value) {
            self.write(name, &bytes);
        }
    }

    fn build_name(build_id: &str) -> Option<String> {
        let plain = !build_id.is_empty()
            && build_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        plain.then(|| format!("build-{build_id}.json"))
    }

    /// The kept client config.
    pub fn client_config(&self) -> Option<ClientConfig> {
        self.read_json("client-config.json")
    }

    /// The kept clock origin.
    pub fn origin_utc_ms(&self) -> Option<i64> {
        self.read_json::<KeptClock>("clock.json")
            .map(|c| c.origin_utc_ms)
    }

    /// The kept active build id.
    pub fn active_build(&self) -> Option<String> {
        self.read_json::<ActiveBuild>("active-build.json")
            .map(|a| a.build_id)
    }

    /// The kept description of `build_id`.
    pub fn build(&self, build_id: &str) -> Option<BuildDescription> {
        self.read_json(&Kept::build_name(build_id)?)
    }

    /// The kept corrections, as served.
    pub fn corrections(&self) -> Option<Vec<u8>> {
        self.read("corrections.json")
    }

    fn keep_build(&self, build: &BuildDescription) {
        if let Some(name) = Kept::build_name(&build.build_id) {
            self.write_json(&name, build);
        }
    }
}

/// Every hub request this client sent, by route: `client-config`,
/// `clock`, `build/active`, `build`, `directions`, `upload`, `check`.
pub type HubRequests = BTreeMap<String, u64>;

/// A connection to one build of one space.
pub struct HubClient {
    http: reqwest::Client,
    routes: Routes,
    api_key: ApiKey,
    build: BuildDescription,
    storage: Mutex<Storage>,
    clock: Mutex<ClockSync>,
    /// The local monotonic clock's zero.
    base: Instant,
    kept: Option<Kept>,
    /// `true` when this client started from its kept copy without asking
    /// the hub.
    from_kept: bool,
    requests: Mutex<HubRequests>,
    /// A newer active build whose description has arrived, not yet taken.
    new_build: Mutex<Option<BuildDescription>>,
    /// The id of the newest build seen, the first one included.
    newest_build: Mutex<String>,
    /// The latest corrections and a count of how often they changed.
    corrections: Mutex<(Arc<Corrections>, u64)>,
    /// Told the key of every section read from storage (a test hook).
    read_hint: Mutex<Option<ReadHint>>,
}

/// Told the key and the address of every section the client reads from
/// storage, before it is read ([`HubClient::set_read_hint`]).
pub type ReadHint = Arc<dyn Fn(&ChunkKey, &[u8; 32]) + Send + Sync>;

/// The local wall clock, UTC milliseconds: the estimate of the hub's now
/// until the hub has answered once.
fn wall_utc_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

impl HubClient {
    /// Connects to the configured space and build, keeping the startup
    /// answers under the cache directory when there is one.
    pub async fn connect(config: &Config) -> Result<HubClient> {
        let routes = Routes::new(
            &config.hub_url,
            config.edge_url.as_deref(),
            &config.space_id,
        )
        .with_source_storage(config.source_storage_url.as_deref());
        let kept = (config.cache_dir.as_deref()).and_then(|d| Kept::new(d, &config.space_id));
        HubClient::open_kept(
            routes,
            config.api_key.clone(),
            config.build_id.as_deref(),
            kept,
        )
        .await
    }

    /// Connects through `routes` with `api_key`, keeping nothing on disk:
    /// reads the client config, the clock, the active build when
    /// `build_id` is `None`, and the build's layers.
    pub async fn open(
        routes: Routes,
        api_key: ApiKey,
        build_id: Option<&str>,
    ) -> Result<HubClient> {
        HubClient::open_kept(routes, api_key, build_id, None).await
    }

    /// [`HubClient::open`], starting from the answers kept in `kept` when
    /// it holds every one needed (the client config unless both storage
    /// URLs are overridden, the origin, the build id unless `build_id` is
    /// given, and that build's description), and keeping every answer
    /// read from the hub.
    pub async fn open_kept(
        routes: Routes,
        api_key: ApiKey,
        build_id: Option<&str>,
        kept: Option<Kept>,
    ) -> Result<HubClient> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .context("building the HTTP client")?;
        let (s_over, src_over) = (
            routes.storage_override.clone(),
            routes.source_storage_override.clone(),
        );
        let overridden = |c: Option<ClientConfig>| -> Option<ClientConfig> {
            let s = s_over.clone();
            let src = src_over.clone();
            match (s, src, c) {
                (Some(s), Some(src), _) => Some(ClientConfig {
                    storage_url: s,
                    source_storage_url: src,
                }),
                (s, src, Some(c)) => Some(ClientConfig {
                    storage_url: s.unwrap_or(c.storage_url),
                    source_storage_url: src.unwrap_or(c.source_storage_url),
                }),
                (_, _, None) => None,
            }
        };
        let mut client = HubClient {
            http,
            routes,
            api_key,
            build: BuildDescription {
                build_id: String::new(),
                layers: Vec::new(),
                frame_records: BTreeMap::new(),
            },
            storage: Mutex::new(Storage::new(&ClientConfig {
                storage_url: String::new(),
                source_storage_url: String::new(),
            })),
            clock: Mutex::new(ClockSync::measure(
                Clock {
                    origin_utc_ms: None,
                    now_utc_ms: wall_utc_ms(),
                },
                0.0,
                0.0,
            )),
            base: Instant::now(),
            kept: kept.clone(),
            from_kept: false,
            requests: Mutex::new(HubRequests::new()),
            new_build: Mutex::new(None),
            newest_build: Mutex::new(String::new()),
            corrections: Mutex::new((Arc::default(), 0)),
            read_hint: Mutex::new(None),
        };
        // The kept copy, when it is whole.
        if let Some(k) = &kept {
            let config = overridden(k.client_config());
            let origin = k.origin_utc_ms();
            let build_id = build_id.map(str::to_string).or_else(|| k.active_build());
            let build = build_id.as_deref().and_then(|b| k.build(b));
            if let (Some(config), Some(origin), Some(build)) = (config, origin, build) {
                *client.storage.get_mut().expect("storage") = Storage::new(&config);
                client.clock.get_mut().expect("clock").update(
                    Clock {
                        origin_utc_ms: Some(origin),
                        now_utc_ms: wall_utc_ms(),
                    },
                    0.0,
                    0.0,
                );
                if let Some(c) = k.corrections().and_then(|b| Corrections::parse(&b).ok()) {
                    client.corrections = Mutex::new((Arc::new(c), 1));
                }
                *client.newest_build.get_mut().expect("build") = build.build_id.clone();
                client.build = build;
                client.from_kept = true;
                tracing::info!(build = %client.build.build_id, "starting from the kept startup");
                return Ok(client);
            }
        }
        let config = match overridden(None) {
            Some(c) => c,
            None => {
                let c: ClientConfig = client
                    .get_json(
                        &client.routes.client_config(),
                        "client-config",
                        "reading the client config",
                    )
                    .await?;
                if let Some(k) = &kept {
                    k.write_json("client-config.json", &c);
                }
                overridden(Some(c)).expect("a config was read")
            }
        };
        *client.storage.get_mut().expect("storage") = Storage::new(&config);
        client.sync_clock().await?;
        let build_id = match build_id {
            Some(b) => b.to_string(),
            None => {
                let active: ActiveBuild = client
                    .get_json(
                        &client.routes.active_build(),
                        "build/active",
                        "reading the active build",
                    )
                    .await?;
                if let Some(k) = &kept {
                    k.write_json("active-build.json", &active);
                }
                active.build_id
            }
        };
        client.build = client
            .get_json(
                &client.routes.build(&build_id),
                "build",
                "reading the build",
            )
            .await?;
        if client.build.build_id.is_empty() {
            client.build.build_id = build_id;
        }
        if let Some(k) = &kept {
            k.keep_build(&client.build);
        }
        *client.newest_build.get_mut().expect("build") = client.build.build_id.clone();
        tracing::info!(
            build = %client.build.build_id,
            layers = client.build.layers.len(),
            "using build"
        );
        Ok(client)
    }

    /// Counts one request to the hub's `route`.
    fn count(&self, route: &str) {
        *self
            .requests
            .lock()
            .expect("requests")
            .entry(route.to_string())
            .or_default() += 1;
    }

    /// Every request sent to the hub so far, by route.
    pub fn hub_requests(&self) -> HubRequests {
        self.requests.lock().expect("requests").clone()
    }

    /// `true` when this client started from its kept copy, without asking
    /// the hub.
    pub fn started_from_kept(&self) -> bool {
        self.from_kept
    }

    /// Sets the hook told the key of every section read from storage: a
    /// test hook for a mock storage that makes sections by key
    /// ([`crate::mock_hub::MockHub::read_hint`]). Storage never sees it.
    pub fn set_read_hint(&self, hint: ReadHint) {
        *self.read_hint.lock().expect("hint") = Some(hint);
    }

    /// The storage URLs in use.
    pub fn storage(&self) -> Storage {
        self.storage.lock().expect("storage").clone()
    }

    async fn get_json<T: DeserializeOwned>(&self, url: &str, route: &str, what: &str) -> Result<T> {
        self.count(route);
        let resp = self
            .http
            .get(url)
            .header(API_KEY_HEADER, self.api_key.expose())
            .send()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        if let Some(p) = status_problem(resp.status().as_u16()) {
            bail!("{what}: {p}");
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        serde_json::from_slice(&body).with_context(|| format!("{what}: decoding the answer"))
    }

    /// The routes this client uses.
    pub fn routes(&self) -> &Routes {
        &self.routes
    }

    /// The build this client started with.
    pub fn build_id(&self) -> &str {
        &self.build.build_id
    }

    /// The layers of the build this client started with.
    pub fn build(&self) -> &BuildDescription {
        &self.build
    }

    /// The hub's clock as this client keeps it.
    pub fn clock(&self) -> ClockSync {
        *self.clock.lock().expect("clock")
    }

    /// Seconds on the local monotonic clock since this client was made.
    fn local_seconds(&self) -> f64 {
        self.base.elapsed().as_secs_f64()
    }

    /// The hub's now, UTC milliseconds: the latest measurement of the
    /// hub's clock advanced by the local monotonic clock since
    /// ([`ClockSync`]); the local wall clock until the hub has answered.
    pub fn now_utc_ms(&self) -> i64 {
        self.clock().now_utc_ms(self.local_seconds())
    }

    /// Measures the offset from the hub's clock again with `GET
    /// /space/{s}/clock`, and keeps the origin. Done at connect time and,
    /// by [`HubClient::keep_up`], every
    /// [`crate::protocol::CLOCK_SYNC_SECONDS`].
    pub async fn sync_clock(&self) -> Result<()> {
        let sent = self.local_seconds();
        let clock: Clock = self
            .get_json(&self.routes.clock(), "clock", "reading the clock")
            .await?;
        let received = self.local_seconds();
        self.clock
            .lock()
            .expect("clock")
            .update(clock, sent, received);
        if let (Some(k), Some(origin)) = (&self.kept, clock.origin_utc_ms) {
            if k.origin_utc_ms() != Some(origin) {
                k.write_json(
                    "clock.json",
                    &KeptClock {
                        origin_utc_ms: origin,
                    },
                );
            }
        }
        Ok(())
    }

    /// Reads the client config again and keeps it; the storage URLs not
    /// overridden follow it.
    pub async fn refresh_client_config(&self) -> Result<()> {
        let c: ClientConfig = self
            .get_json(
                &self.routes.client_config(),
                "client-config",
                "reading the client config",
            )
            .await?;
        if let Some(k) = &self.kept {
            k.write_json("client-config.json", &c);
        }
        let config = ClientConfig {
            storage_url: (self.routes.storage_override.clone()).unwrap_or(c.storage_url),
            source_storage_url: (self.routes.source_storage_override.clone())
                .unwrap_or(c.source_storage_url),
        };
        *self.storage.lock().expect("storage") = Storage::new(&config);
        Ok(())
    }

    /// Asks for the active build; a build id other than the newest seen
    /// has its description read and kept, and is offered through
    /// [`HubClient::take_new_build`].
    pub async fn check_active_build(&self) -> Result<()> {
        let active: ActiveBuild = self
            .get_json(
                &self.routes.active_build(),
                "build/active",
                "reading the active build",
            )
            .await?;
        if let Some(k) = &self.kept {
            k.write_json("active-build.json", &active);
        }
        if *self.newest_build.lock().expect("build") == active.build_id {
            return Ok(());
        }
        let mut build: BuildDescription =
            match self.kept.as_ref().and_then(|k| k.build(&active.build_id)) {
                Some(b) => b,
                None => {
                    self.get_json(
                        &self.routes.build(&active.build_id),
                        "build",
                        "reading the build",
                    )
                    .await?
                }
            };
        if build.build_id.is_empty() {
            build.build_id = active.build_id.clone();
        }
        if let Some(k) = &self.kept {
            k.keep_build(&build);
        }
        tracing::info!(build = %build.build_id, "a new build is active");
        *self.newest_build.lock().expect("build") = active.build_id;
        *self.new_build.lock().expect("build") = Some(build);
        Ok(())
    }

    /// A newer active build whose description has arrived, once.
    pub fn take_new_build(&self) -> Option<BuildDescription> {
        self.new_build.lock().expect("build").take()
    }

    /// Reads `{storageUrl}corrections.json` (`client-compute.md` section
    /// 2.7) and keeps it; a `404` is no corrections yet.
    pub async fn refresh_corrections(&self) -> Result<()> {
        let url = self.storage().corrections();
        let bytes = self
            .get_storage(&url, "corrections.json")
            .await?
            .unwrap_or_else(|| b"{}".to_vec());
        let parsed = Corrections::parse(&bytes).context("corrections.json")?;
        let mut c = self.corrections.lock().expect("corrections");
        if *c.0 != parsed {
            if let Some(k) = &self.kept {
                k.write("corrections.json", &bytes);
            }
            c.0 = Arc::new(parsed);
            c.1 += 1;
        }
        Ok(())
    }

    /// The latest corrections, and how often they changed (0 before any
    /// were read or kept).
    pub fn corrections(&self) -> (Arc<Corrections>, u64) {
        let c = self.corrections.lock().expect("corrections");
        (Arc::clone(&c.0), c.1)
    }

    /// Keeps the client current on `handle` (module docs): a task that
    /// measures the clock every [`crate::protocol::CLOCK_SYNC_SECONDS`],
    /// and one that reads the client config once when the client started
    /// from its kept copy, then the corrections and the active build at
    /// once and every [`BACKGROUND_SECONDS`]. Failures are logged and tried
    /// again on the next round; the tasks end with the client.
    pub fn keep_up(self: &Arc<Self>, handle: &tokio::runtime::Handle) {
        let weak = Arc::downgrade(self);
        let from_kept = self.from_kept;
        handle.spawn(async move {
            let period = Duration::from_secs_f64(crate::protocol::CLOCK_SYNC_SECONDS);
            let mut first = from_kept;
            loop {
                if !first {
                    tokio::time::sleep(period).await;
                }
                first = false;
                let Some(client) = weak.upgrade() else {
                    return;
                };
                if let Err(e) = client.sync_clock().await {
                    tracing::warn!("{e:#}");
                }
            }
        });
        let weak = Arc::downgrade(self);
        handle.spawn(async move {
            let period = Duration::from_secs_f64(BACKGROUND_SECONDS);
            let mut config_due = from_kept;
            loop {
                let Some(client) = weak.upgrade() else {
                    return;
                };
                if config_due {
                    match client.refresh_client_config().await {
                        Ok(()) => config_due = false,
                        Err(e) => tracing::warn!("{e:#}"),
                    }
                }
                if let Err(e) = client.refresh_corrections().await {
                    tracing::warn!("{e:#}");
                }
                if let Err(e) = client.check_active_build().await {
                    tracing::warn!("{e:#}");
                }
                drop(client);
                tokio::time::sleep(period).await;
            }
        });
    }

    /// Reads `url` from storage through the CDN, with no API key: `Some`
    /// bytes for `200`, `None` for `404`, an error for anything else.
    async fn get_storage(&self, url: &str, what: &str) -> Result<Option<Vec<u8>>> {
        let resp = self
            .http
            .get(url)
            .send()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        if status == 404 {
            return Ok(None);
        }
        if status != 200 {
            bail!("{what}: storage answered {status}");
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        Ok(Some(body.to_vec()))
    }

    /// Reads the section `key` at `{storageUrl}sections/{address}`
    /// (`client-compute.md` section 2.4): `Some` bytes for `200`, `None` for `404`. The caller
    /// validates the section.
    pub async fn read_section(
        &self,
        key: &ChunkKey,
        address: &[u8; 32],
    ) -> Result<Option<Vec<u8>>> {
        if let Some(hint) = self.read_hint.lock().expect("hint").as_ref() {
            hint(key, address);
        }
        let address = to_hex(address);
        let url = self.storage().section(&address);
        self.get_storage(&url, &format!("section {address}")).await
    }

    /// Reads a correction's object, `{storageUrl}{object}` (section 2.7).
    /// The caller checks the hash.
    pub async fn read_object(&self, object: &str) -> Result<Option<Vec<u8>>> {
        let url = self.storage().object(object);
        self.get_storage(&url, object).await
    }

    /// Asks for directions for at most 512 keys at `t_utc_ms`.
    pub async fn directions(&self, t_utc_ms: i64, keys: &[ChunkKey]) -> Result<DirectionsResponse> {
        if keys.len() > MAX_DIRECTION_KEYS {
            bail!(
                "{} keys; at most {MAX_DIRECTION_KEYS} per request",
                keys.len()
            );
        }
        let body = DirectionsRequest {
            t_utc_ms,
            keys: keys.iter().map(ChunkKey::to_string).collect(),
        };
        self.count("directions");
        let resp = self
            .http
            .post(self.routes.directions(self.build_id()))
            .header(API_KEY_HEADER, self.api_key.expose())
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(&body).context("directions: encoding the request")?)
            .send()
            .await
            .map_err(|e| anyhow!("directions: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("directions: {}", e.without_url()))?;
        if let Some(p) = status_problem(status) {
            let detail = String::from_utf8_lossy(&bytes[..bytes.len().min(300)]).into_owned();
            bail!("directions: {p}: {detail}");
        }
        serde_json::from_slice(&bytes).context("directions: decoding the answer")
    }

    /// Reads `name` of `kind` from storage through the CDN (section 7):
    /// `Some` bytes for `200`, `None` for `404`. The caller checks the hash.
    pub async fn get_blob(&self, kind: BlobKind, name: &str) -> Result<Option<Vec<u8>>> {
        let url = self.storage().blob(kind, name);
        self.get_storage(&url, &format!("{kind} {name}")).await
    }

    /// Reads the section at `address` that a `ready` direction names with
    /// the hash `sha256` (the directions loop): `{storageUrl}sections/{address}`.
    /// `Some` bytes for `200`, `None` for `404`. The caller checks the hash.
    pub async fn get_section(
        &self,
        address: &[u8; 32],
        sha256: &[u8; 32],
    ) -> Result<Option<Vec<u8>>> {
        let _ = sha256;
        let address = to_hex(address);
        let url = self.storage().section(&address);
        self.get_storage(&url, &format!("section {address}")).await
    }

    /// Reports the hash of a recomputed section for `job` once
    /// (`client-compute.md` section 2.6). Returns the status: `200` match,
    /// `202` disputed, or a refusal (`403`, `404`, `429`).
    pub async fn check(&self, job: &ComputeJob, recomputed: &[u8; 32]) -> Result<u16> {
        let address = job.address_hex();
        self.count("check");
        let mut req = self
            .http
            .post(self.routes.check(self.build_id(), &address))
            .header(API_KEY_HEADER, self.api_key.expose())
            .header("Content-Type", "application/json");
        for (name, value) in crate::protocol::check_headers(job) {
            req = req.header(name, value);
        }
        let body = serde_json::to_vec(&crate::protocol::CheckRequest {
            sha256: to_hex(recomputed),
        })?;
        let resp = req
            .body(body)
            .send()
            .await
            .map_err(|e| anyhow!("check {address}: {}", e.without_url()))?;
        Ok(resp.status().as_u16())
    }

    /// Asks for at most `max` check tasks near `near`
    /// (`client-compute.md` section 2.6): `POST .../check-tasks` on the
    /// active build. The answer's tasks with a well formed key, possibly
    /// none; any status but `200` is an error.
    pub async fn check_tasks(
        &self,
        max: usize,
        near: &[ChunkKey],
    ) -> Result<Vec<crate::protocol::CheckTask>> {
        let body = crate::protocol::CheckTasksRequest {
            max,
            near: near.iter().map(|k| k.to_string()).collect(),
        };
        self.count("check-tasks");
        let resp = self
            .http
            .post(self.routes.check_tasks(self.build_id()))
            .header(API_KEY_HEADER, self.api_key.expose())
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(&body).context("check tasks: encoding the request")?)
            .send()
            .await
            .map_err(|e| anyhow!("check tasks: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("check tasks: {}", e.without_url()))?;
        if status != 200 {
            bail!("check tasks: status {status}");
        }
        let answer: crate::protocol::CheckTasksResponse =
            serde_json::from_slice(&bytes).context("check tasks: decoding the answer")?;
        Ok(answer.tasks())
    }

    /// Asks for upload links for at most [`gx_worker::LINK_BATCH`] queued
    /// sections of `build_id` (`client-compute.md` section 2.5).
    /// [`LinksAnswer::OverLimit`] when the hub answered `429` for the
    /// whole request; any other failure is an error.
    pub async fn upload_links(
        &self,
        build_id: &str,
        sections: &[gx_worker::EntryMeta],
    ) -> Result<LinksAnswer> {
        let body = crate::protocol::LinksRequest {
            sections: sections
                .iter()
                .map(crate::protocol::LinkRequest::of)
                .collect(),
        };
        self.count("upload-links");
        let resp = self
            .http
            .post(self.routes.upload_links(build_id))
            .header(API_KEY_HEADER, self.api_key.expose())
            .header("Content-Type", "application/json")
            .body(serde_json::to_vec(&body).context("upload links: encoding the request")?)
            .send()
            .await
            .map_err(|e| anyhow!("upload links: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        if status == 429 {
            let retry_after_ms = (resp.headers().get("Retry-After"))
                .and_then(|v| v.to_str().ok())
                .and_then(retry_after_ms);
            return Ok(LinksAnswer::OverLimit { retry_after_ms });
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("upload links: {}", e.without_url()))?;
        if let Some(p) = status_problem(status) {
            let detail = String::from_utf8_lossy(&bytes[..bytes.len().min(300)]).into_owned();
            bail!("upload links: {p}: {detail}");
        }
        let answer: crate::protocol::LinksResponse =
            serde_json::from_slice(&bytes).context("upload links: decoding the answer")?;
        if answer.results.len() != sections.len() {
            bail!(
                "upload links: {} results for {} sections",
                answer.results.len(),
                sections.len()
            );
        }
        Ok(LinksAnswer::Links(answer.results))
    }

    /// Sends `bytes` with a link: `PUT url` with exactly `headers`
    /// (`client-compute.md` section 2.5). Returns storage's status; `200`
    /// means storage has the section.
    pub async fn put_link(
        &self,
        url: &str,
        headers: &BTreeMap<String, String>,
        bytes: Vec<u8>,
    ) -> Result<u16> {
        let mut req = self.http.put(url).timeout(UPLOAD_TIMEOUT);
        for (name, value) in headers {
            req = req.header(name.as_str(), value.as_str());
        }
        let resp = req
            .body(bytes)
            .send()
            .await
            .map_err(|e| anyhow!("upload: {}", e.without_url()))?;
        Ok(resp.status().as_u16())
    }

    /// Reports `sha256`, the hash of a queued section the links route
    /// answered `stored` with another hash, through the check route of
    /// `build_id` (`client-compute.md` sections 2.5 and 2.6). Returns the
    /// status.
    pub async fn report_queued(&self, build_id: &str, meta: &gx_worker::EntryMeta) -> Result<u16> {
        let address = to_hex(&meta.address);
        self.count("check");
        let mut req = self
            .http
            .post(self.routes.check(build_id, &address))
            .header(API_KEY_HEADER, self.api_key.expose())
            .header("Content-Type", "application/json");
        for (name, value) in crate::protocol::queued_check_headers(meta) {
            req = req.header(name, value);
        }
        let body = serde_json::to_vec(&crate::protocol::CheckRequest {
            sha256: to_hex(&meta.sha256),
        })?;
        let resp = req
            .body(body)
            .send()
            .await
            .map_err(|e| anyhow!("check {address}: {}", e.without_url()))?;
        Ok(resp.status().as_u16())
    }
}
