//! The hub client in the browser, version 2: the client config, the
//! clock, and the build over `fetch`, kept in the Cache API so the page
//! starts without the hub; content-addressed reads from storage through
//! the CDN; directions (old hubs only); uploads with the section 2.5
//! headers. There is no readiness socket.
//!
//! The same routes and rules as the native client ([`crate::hub`], both
//! built on [`crate::protocol`] and [`crate::plan`]; `client-compute.md`
//! sections 2.3 to 2.7 and 7):
//!
//! - [`WebHub::open`] starts from the kept copy ([`WebKept`]) of the
//!   client config, the clock origin, the active build id, and its build
//!   description when it is whole, without asking the hub; otherwise it
//!   reads `GET /space/{s}/client-config` (unless both storage URLs are
//!   overridden), the clock, the active build (unless a build id is
//!   given), and the build, and keeps each answer.
//! - [`WebHub::keep_up`] measures the clock every minute and, every
//!   [`BACKGROUND_SECONDS`], reads `{storageUrl}corrections.json` (kept; a
//!   `404` is no corrections) and the active build (a new one's
//!   description is read, kept, and offered through
//!   [`WebHub::take_new_build`]), and the client config once after a kept
//!   start. Failures are logged and tried again on the next round.
//! - [`WebHub::get_blob`], [`WebHub::read_section`], and
//!   [`WebHub::read_object`] read storage by URL
//!   ([`crate::plan::Storage`]), a cross-origin `fetch` with no API key:
//!   storage must allow the page's origin (CORS).
//!
//! Requests go through `reqwest`'s wasm client (the browser's `fetch`);
//! futures run on the page's event loop through `wasm-bindgen-futures`.
//!
//! Uploads go straight to storage with signed links (`client-compute.md`
//! section 2.5). The hub must allow the page's origin (CORS) for the
//! `X-API-Key`, `X-Layer`, `X-Key`, `X-Span-Index`, and `X-Inputs-Sha256`
//! headers, and the space bucket for `PUT` with the link's headers.

use super::cache::WebKept;
use crate::config::ApiKey;
use crate::plan::{ClientConfig, Corrections, Storage};
use crate::protocol::{
    status_problem, ActiveBuild, BuildDescription, Clock, ClockSync, DirectionsRequest,
    DirectionsResponse, Routes, API_KEY_HEADER, MAX_DIRECTION_KEYS,
};
use anyhow::{anyhow, bail, Context, Result};
use gx_core::key::ChunkKey;
use gx_core::sha256::to_hex;
use gx_worker::{BlobKind, ComputeJob};
use serde::de::DeserializeOwned;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

/// How often the active build and the corrections are asked again,
/// seconds, as natively ([`crate::hub::BACKGROUND_SECONDS`]).
pub const BACKGROUND_SECONDS: f64 = 300.0;

/// The kept clock origin.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct KeptClock {
    origin_utc_ms: i64,
}

/// The kept name of `build_id`'s description, for a plain id.
fn build_name(build_id: &str) -> Option<String> {
    let plain = !build_id.is_empty()
        && build_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    plain.then(|| format!("build-{build_id}.json"))
}

/// Seconds since the page loaded, from `performance.now()`.
pub fn now_seconds() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0.0, |p| p.now() / 1000.0)
}

/// Waits `seconds` on the page's event loop.
pub async fn sleep(seconds: f64) {
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(
                &resolve,
                (seconds * 1000.0).round() as i32,
            );
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// A connection to one build of one space on the hub.
pub struct WebHub {
    http: reqwest::Client,
    routes: Routes,
    api_key: ApiKey,
    build: BuildDescription,
    clock: Cell<ClockSync>,
    storage: RefCell<Storage>,
    kept: Option<WebKept>,
    /// `true` when the page started from its kept copy.
    from_kept: bool,
    /// The latest corrections and a count of how often they changed.
    corrections: RefCell<(Rc<Corrections>, u64)>,
    /// A newer active build whose description has arrived, not yet taken.
    new_build: RefCell<Option<BuildDescription>>,
    /// The id of the newest build seen.
    newest_build: RefCell<String>,
}

impl WebHub {
    /// Connects through `routes`, starting from the answers kept in
    /// `kept` when it holds every one needed (module docs), else asking
    /// the hub: the client config unless both storage URLs are overridden,
    /// the clock, the active build when `build_id` is `None`, and the
    /// build's layers. Every answer read is kept.
    pub async fn open(
        routes: Routes,
        api_key: ApiKey,
        build_id: Option<&str>,
        kept: Option<WebKept>,
    ) -> Result<WebHub> {
        let mut hub = WebHub {
            http: reqwest::Client::new(),
            routes,
            api_key,
            build: BuildDescription {
                build_id: String::new(),
                layers: Vec::new(),
                frame_records: BTreeMap::new(),
            },
            clock: Cell::new(ClockSync::measure(
                Clock {
                    origin_utc_ms: None,
                    now_utc_ms: js_sys::Date::now() as i64,
                },
                now_seconds(),
                now_seconds(),
            )),
            storage: RefCell::new(Storage::new(&ClientConfig {
                storage_url: String::new(),
                source_storage_url: String::new(),
            })),
            kept,
            from_kept: false,
            corrections: RefCell::new((Rc::default(), 0)),
            new_build: RefCell::new(None),
            newest_build: RefCell::new(String::new()),
        };
        if let Some(k) = &hub.kept {
            let config = hub.overridden(read_json::<ClientConfig>(k, "client-config.json").await);
            let origin = read_json::<KeptClock>(k, "clock.json")
                .await
                .map(|c| c.origin_utc_ms);
            let build_id = match build_id {
                Some(b) => Some(b.to_string()),
                None => read_json::<ActiveBuild>(k, "active-build.json")
                    .await
                    .map(|a| a.build_id),
            };
            let build = match build_id.as_deref().and_then(build_name) {
                Some(name) => read_json::<BuildDescription>(k, &name).await,
                None => None,
            };
            if let (Some(config), Some(origin), Some(build)) = (config, origin, build) {
                *hub.storage.get_mut() = Storage::new(&config);
                let mut sync = hub.clock.get();
                sync.update(
                    Clock {
                        origin_utc_ms: Some(origin),
                        now_utc_ms: js_sys::Date::now() as i64,
                    },
                    now_seconds(),
                    now_seconds(),
                );
                hub.clock.set(sync);
                if let Some(c) = k.read("corrections.json").await {
                    if let Ok(c) = Corrections::parse(&c) {
                        *hub.corrections.get_mut() = (Rc::new(c), 1);
                    }
                }
                *hub.newest_build.get_mut() = build.build_id.clone();
                hub.build = build;
                hub.from_kept = true;
                return Ok(hub);
            }
        }
        let config = match hub.overridden(None) {
            Some(c) => c,
            None => {
                let c: ClientConfig = hub
                    .get_json(&hub.routes.client_config(), "reading the client config")
                    .await?;
                hub.keep_json("client-config.json", &c).await;
                hub.overridden(Some(c)).expect("a config was read")
            }
        };
        *hub.storage.get_mut() = Storage::new(&config);
        hub.sync_clock().await?;
        let build_id = match build_id {
            Some(b) => b.to_string(),
            None => {
                let a: ActiveBuild = hub
                    .get_json(&hub.routes.active_build(), "reading the active build")
                    .await?;
                hub.keep_json("active-build.json", &a).await;
                a.build_id
            }
        };
        hub.build = hub
            .get_json(&hub.routes.build(&build_id), "reading the build")
            .await?;
        if hub.build.build_id.is_empty() {
            hub.build.build_id = build_id;
        }
        hub.keep_build(&hub.build).await;
        *hub.newest_build.get_mut() = hub.build.build_id.clone();
        Ok(hub)
    }

    /// `c` with the overridden storage URLs in place; with both
    /// overridden, a config even without `c`.
    fn overridden(&self, c: Option<ClientConfig>) -> Option<ClientConfig> {
        let s = self.routes.storage_override.clone();
        let src = self.routes.source_storage_override.clone();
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
    }

    async fn keep_json<T: serde::Serialize>(&self, name: &str, value: &T) {
        if let (Some(k), Ok(bytes)) = (&self.kept, serde_json::to_vec(value)) {
            k.write(name, &bytes).await;
        }
    }

    async fn keep_build(&self, build: &BuildDescription) {
        if let Some(name) = build_name(&build.build_id) {
            self.keep_json(&name, build).await;
        }
    }

    /// `true` when the page started from its kept copy, without asking
    /// the hub.
    pub fn started_from_kept(&self) -> bool {
        self.from_kept
    }

    /// The storage URLs in use.
    pub fn storage(&self) -> Storage {
        self.storage.borrow().clone()
    }

    /// Reads the client config again and keeps it; the storage URLs not
    /// overridden follow it.
    pub async fn refresh_client_config(&self) -> Result<()> {
        let c: ClientConfig = self
            .get_json(&self.routes.client_config(), "reading the client config")
            .await?;
        self.keep_json("client-config.json", &c).await;
        let config = self.overridden(Some(c)).expect("a config was read");
        *self.storage.borrow_mut() = Storage::new(&config);
        Ok(())
    }

    /// Asks for the active build; a build id other than the newest seen
    /// has its description read and kept, and is offered through
    /// [`WebHub::take_new_build`].
    pub async fn check_active_build(&self) -> Result<()> {
        let active: ActiveBuild = self
            .get_json(&self.routes.active_build(), "reading the active build")
            .await?;
        self.keep_json("active-build.json", &active).await;
        if *self.newest_build.borrow() == active.build_id {
            return Ok(());
        }
        let mut build: BuildDescription = self
            .get_json(&self.routes.build(&active.build_id), "reading the build")
            .await?;
        if build.build_id.is_empty() {
            build.build_id = active.build_id.clone();
        }
        self.keep_build(&build).await;
        *self.newest_build.borrow_mut() = active.build_id;
        *self.new_build.borrow_mut() = Some(build);
        Ok(())
    }

    /// A newer active build whose description has arrived, once.
    pub fn take_new_build(&self) -> Option<BuildDescription> {
        self.new_build.borrow_mut().take()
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
        if *self.corrections.borrow().0 != parsed {
            if let Some(k) = &self.kept {
                k.write("corrections.json", &bytes).await;
            }
            let mut c = self.corrections.borrow_mut();
            c.0 = Rc::new(parsed);
            c.1 += 1;
        }
        Ok(())
    }

    /// The latest corrections, and how often they changed (0 before any
    /// were read or kept).
    pub fn corrections(&self) -> (Rc<Corrections>, u64) {
        let c = self.corrections.borrow();
        (Rc::clone(&c.0), c.1)
    }

    /// Reads `url` from storage through the CDN, with no API key (a
    /// cross-origin `fetch`): `Some` bytes for `200`, `None` for `404`, an
    /// error for anything else.
    pub async fn get_storage(&self, url: &str, what: &str) -> Result<Option<Vec<u8>>> {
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

    /// Reads `{storageUrl}sections/{address}` (`client-compute.md` section
    /// 2.4). The caller validates the section.
    pub async fn read_section(&self, address: &[u8; 32]) -> Result<Option<Vec<u8>>> {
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

    async fn get_json<T: DeserializeOwned>(&self, url: &str, what: &str) -> Result<T> {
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

    /// The build this client reads.
    pub fn build_id(&self) -> &str {
        &self.build.build_id
    }

    /// The build's layers.
    pub fn build(&self) -> &BuildDescription {
        &self.build
    }

    /// The hub's now, UTC milliseconds: the latest measurement of the
    /// hub's clock advanced by `performance.now()` since ([`ClockSync`]).
    pub fn now_utc_ms(&self) -> i64 {
        self.clock.get().now_utc_ms(now_seconds())
    }

    /// The origin, wall-clock milliseconds, once the hub's clock has
    /// reported one ([`ClockSync::origin_utc_ms`]).
    pub fn origin_utc_ms(&self) -> Option<i64> {
        self.clock.get().origin_utc_ms()
    }

    /// Measures the offset from the hub's clock again with `GET
    /// /space/{s}/clock`. Done at connect time and, by
    /// [`WebHub::keep_up`], every
    /// [`crate::protocol::CLOCK_SYNC_SECONDS`].
    pub async fn sync_clock(&self) -> Result<()> {
        let sent = now_seconds();
        let clock: Clock = self
            .get_json(&self.routes.clock(), "reading the clock")
            .await?;
        let mut sync = self.clock.get();
        sync.update(clock, sent, now_seconds());
        self.clock.set(sync);
        if let (Some(k), Some(origin)) = (&self.kept, clock.origin_utc_ms) {
            let kept = read_json::<KeptClock>(k, "clock.json").await;
            if kept.map(|c| c.origin_utc_ms) != Some(origin) {
                self.keep_json(
                    "clock.json",
                    &KeptClock {
                        origin_utc_ms: origin,
                    },
                )
                .await;
            }
        }
        Ok(())
    }

    /// Keeps the hub's answers current (module docs): a task on the
    /// page's event loop that measures the clock every
    /// [`crate::protocol::CLOCK_SYNC_SECONDS`] (at once after a kept
    /// start), and one that reads the client config once after a kept
    /// start, then the corrections and the active build at once and every
    /// [`BACKGROUND_SECONDS`]. A failure is logged and tried again on the
    /// next round; the tasks end with the hub.
    pub fn keep_up(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        let from_kept = self.from_kept;
        wasm_bindgen_futures::spawn_local(async move {
            let mut first = from_kept;
            loop {
                if !first {
                    sleep(crate::protocol::CLOCK_SYNC_SECONDS).await;
                }
                first = false;
                let Some(hub) = weak.upgrade() else {
                    return;
                };
                if let Err(e) = hub.sync_clock().await {
                    warn(&e);
                }
            }
        });
        let weak = Rc::downgrade(self);
        wasm_bindgen_futures::spawn_local(async move {
            let mut config_due = from_kept;
            loop {
                let Some(hub) = weak.upgrade() else {
                    return;
                };
                if config_due {
                    match hub.refresh_client_config().await {
                        Ok(()) => config_due = false,
                        Err(e) => warn(&e),
                    }
                }
                if let Err(e) = hub.refresh_corrections().await {
                    warn(&e);
                }
                if let Err(e) = hub.check_active_build().await {
                    warn(&e);
                }
                drop(hub);
                sleep(BACKGROUND_SECONDS).await;
            }
        });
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

    /// Reads `name` of `kind` from storage (`client-compute.md` section
    /// 7): modules and frame records under `storageUrl`, source tiles,
    /// manifests, and epoch indexes under `sourceStorageUrl`. `Some` bytes
    /// for `200`, `None` for `404`.
    pub async fn get_blob(&self, kind: BlobKind, name: &str) -> Result<Option<Vec<u8>>> {
        let url = self.storage().blob(kind, name);
        self.get_storage(&url, &format!("{kind} {name}")).await
    }

    /// Reads the version of the section at `address` whose bytes hash to
    /// `sha256`: `GET /section/{address}?sha256={hex}` on the hub, for an
    /// old hub's `ready` directions. The caller checks the hash.
    pub async fn get_section(
        &self,
        address: &[u8; 32],
        sha256: &[u8; 32],
    ) -> Result<Option<Vec<u8>>> {
        let address = to_hex(address);
        self.get_url(
            &self.routes.section(&address, &to_hex(sha256)),
            &format!("section {address}"),
        )
        .await
    }

    async fn get_url(&self, url: &str, what: &str) -> Result<Option<Vec<u8>>> {
        let resp = self
            .http
            .get(url)
            .header(API_KEY_HEADER, self.api_key.expose())
            .send()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        if status == 404 {
            return Ok(None);
        }
        if let Some(p) = status_problem(status) {
            bail!("{what}: {p}");
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("{what}: {}", e.without_url()))?;
        Ok(Some(body.to_vec()))
    }

    /// Asks for upload links for at most [`gx_worker::LINK_BATCH`] queued
    /// sections of `build_id` (`client-compute.md` section 2.5), as the
    /// native [`crate::hub::HubClient::upload_links`]. `None` for `429`.
    pub async fn upload_links(
        &self,
        build_id: &str,
        sections: &[gx_worker::EntryMeta],
    ) -> Result<Option<Vec<crate::protocol::LinkResult>>> {
        let body = crate::protocol::LinksRequest {
            sections: sections
                .iter()
                .map(crate::protocol::LinkRequest::of)
                .collect(),
        };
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
            return Ok(None);
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| anyhow!("upload links: {}", e.without_url()))?;
        if let Some(p) = status_problem(status) {
            bail!("upload links: {p}");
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
        Ok(Some(answer.results))
    }

    /// Sends `bytes` with a link: `PUT url` with exactly `headers`
    /// (`client-compute.md` section 2.5). Returns storage's status.
    pub async fn put_link(
        &self,
        url: &str,
        headers: &BTreeMap<String, String>,
        bytes: Vec<u8>,
    ) -> Result<u16> {
        let mut req = self.http.put(url);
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

    /// Reports the hash of a queued section the links route answered
    /// `stored` with another hash (`client-compute.md` sections 2.5 and
    /// 2.6). Returns the status.
    pub async fn report_queued(&self, build_id: &str, meta: &gx_worker::EntryMeta) -> Result<u16> {
        let address = to_hex(&meta.address);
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

    /// Reports the hash of a recomputed section for `job` once
    /// (`client-compute.md` section 2.6). Returns the status: `200` match,
    /// `202` disputed, or a refusal (`403`, `404`, `429`).
    pub async fn check(&self, job: &ComputeJob, recomputed: &[u8; 32]) -> Result<u16> {
        let address = job.address_hex();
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
}

/// Logs a background failure on the console.
fn warn(e: &anyhow::Error) {
    web_sys::console::warn_1(&format!("gx-renderer: {e:#}").into());
}

/// The JSON kept under `name` in `kept`, decoded, or `None`.
async fn read_json<T: DeserializeOwned>(kept: &WebKept, name: &str) -> Option<T> {
    serde_json::from_slice(&kept.read(name).await?).ok()
}
