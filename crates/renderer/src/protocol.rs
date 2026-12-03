//! The hub's client routes, without any I/O: URLs, the clock, builds and
//! layer configs, directions, upload headers, and the frame registry built
//! from every layer's registry section.
//!
//! Implements the wire side of `client-compute.md` sections 2.2 (layer
//! config), 2.3 (client routes), 2.4 (directions: `ready`, `missing`,
//! `local`, `empty`), 2.5 (the upload headers), and 2.6 (check tasks,
//! [`CheckTasksRequest`] and [`CheckTasksResponse`], the check body and
//! headers, and the job that recomputes a task's section from the build,
//! [`check_task_job`]), and section 10 for layers with inputs:
//! the config's input slots ([`InputSlot`]), slot values and identities
//! (10.5, [`BuildDescription::slots`]), the job of an input at the input
//! span (10.3, [`BuildDescription::input_job`]), and `X-Inputs-Sha256` on
//! uploads and checks (10.4). There is no readiness
//! socket: nothing waits on another client. Shared by the native client ([`crate::hub`])
//! and the browser client (`crate::web`), which differ only in how they
//! send requests.
//!
//! The registry is just another key (`matter-format.md` section 5): every
//! layer contributes a registry section, and [`frame_system_from_registries`]
//! validates each, takes their union, and raises every frame's depth to the
//! deepest any layer config declares for it (`space-model.md` section 8).
//! [`check_frame_records`] checks the build's frame records against that
//! union (`client-compute.md` section 10.2, `matter-format.md` section
//! 11.4).

use anyhow::{anyhow, bail, Result};
use gx_core::address::{frames_slot_value, input_span_index, layer_identity, SlotKind, SlotValue};
use gx_core::frame_record;
use gx_core::frames::FrameSystem;
use gx_core::key::{ChunkKey, REGISTRY_KEY};
use gx_core::module_io::ModuleRequest;
use gx_core::registry::{self, FrameTree, Registry};
use gx_core::sha256::{sha256, to_hex};
use gx_worker::job::parse_hash;
use gx_worker::{BlobKind, ComputeJob};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The header that carries the API key.
pub const API_KEY_HEADER: &str = "X-API-Key";

/// Upload header: the layer id (`client-compute.md` section 2.5).
pub const LAYER_HEADER: &str = "X-Layer";

/// Upload header: the chunk key.
pub const KEY_HEADER: &str = "X-Key";

/// Upload header: the span index.
pub const SPAN_INDEX_HEADER: &str = "X-Span-Index";

/// Upload header: SHA-256 of the body, lowercase hex.
pub const CONTENT_SHA256_HEADER: &str = "X-Content-Sha256";

/// Upload and check header of a layer with inputs: SHA-256 over the
/// SHA-256 of every input passed to `gx_compile` (`client-compute.md`
/// section 10.4).
pub const INPUTS_SHA256_HEADER: &str = "X-Inputs-Sha256";

/// The section 2.5 headers of an upload of `bytes` for `job`, in a fixed
/// order: `X-Layer`, `X-Key`, `X-Span-Index`, `X-Content-Sha256`, and for
/// a layer with inputs `X-Inputs-Sha256` (section 10.4). The
/// `Expect: 100-continue` header is added by the native client; the
/// browser's fetch does not let a page set it.
pub fn upload_headers(job: &ComputeJob, bytes: &[u8]) -> Vec<(&'static str, String)> {
    let mut h = vec![
        (LAYER_HEADER, job.layer.clone()),
        (KEY_HEADER, job.key().to_string()),
        (SPAN_INDEX_HEADER, job.request.span_index.to_string()),
        (CONTENT_SHA256_HEADER, to_hex(&sha256(bytes))),
    ];
    if let Some(i) = &job.inputs_sha256 {
        h.push((INPUTS_SHA256_HEADER, to_hex(i)));
    }
    h
}

/// One section of a `POST .../upload-links` body (`client-compute.md`
/// section 2.5).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LinkRequest {
    /// The section's address, lowercase hex.
    pub address: String,
    /// The layer id.
    pub layer: String,
    /// The chunk key.
    pub key: String,
    /// The span index.
    pub span_index: u64,
    /// SHA-256 of the section bytes, lowercase hex.
    pub sha256: String,
    /// The inputs hash, only for a layer with inputs (section 10.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs_sha256: Option<String>,
}

impl LinkRequest {
    /// The request for a queued section.
    pub fn of(meta: &gx_worker::EntryMeta) -> LinkRequest {
        LinkRequest {
            address: to_hex(&meta.address),
            layer: meta.layer.clone(),
            key: meta.key.clone(),
            span_index: meta.span_index,
            sha256: to_hex(&meta.sha256),
            inputs_sha256: meta.inputs_sha256.map(|h| to_hex(&h)),
        }
    }
}

/// `POST .../upload-links` body.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LinksRequest {
    /// At most [`gx_worker::LINK_BATCH`] sections.
    pub sections: Vec<LinkRequest>,
}

/// `POST .../upload-links` answer: one result per section, in order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LinksResponse {
    /// The results.
    pub results: Vec<LinkResult>,
}

/// The hub's answer for one section: `link`, `stored`, or `refused`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LinkResult {
    /// The section's address, lowercase hex.
    pub address: String,
    /// `link`, `stored`, or `refused`.
    pub result: String,
    /// `stored`: the stored section's SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// `refused`: the status (`400`, `403`, `409`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    /// `refused`: why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// `link`: where to `PUT` the bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// `link`: exactly the headers to send.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<BTreeMap<String, String>>,
    /// `link`: when the link stops working, UTC milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_utc_ms: Option<i64>,
}

/// The check headers (`client-compute.md` section 2.6) of a queued
/// section, for reporting a hash that differs from a `stored` answer.
pub fn queued_check_headers(meta: &gx_worker::EntryMeta) -> Vec<(&'static str, String)> {
    let mut h = vec![
        (LAYER_HEADER, meta.layer.clone()),
        (KEY_HEADER, meta.key.clone()),
        (SPAN_INDEX_HEADER, meta.span_index.to_string()),
    ];
    if let Some(i) = &meta.inputs_sha256 {
        h.push((INPUTS_SHA256_HEADER, to_hex(i)));
    }
    h
}

/// Most keys one directions request may carry (`client-compute.md`
/// section 2.3).
pub const MAX_DIRECTION_KEYS: usize = 512;

/// The deepest cell depth a chunk key can have (`matter-format.md`
/// section 2).
pub const DEEPEST_DEPTH: u8 = 31;

/// `GET /space/{spaceId}/clock`.
#[derive(Copy, Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Clock {
    /// The universe's origin, UTC milliseconds, or `None` before the first
    /// directions request.
    pub origin_utc_ms: Option<i64>,
    /// The hub's current time, UTC milliseconds.
    pub now_utc_ms: i64,
}

/// How often the client measures its offset from the hub's clock again,
/// seconds (`space-model.md` section 7: now is the hub's now).
pub const CLOCK_SYNC_SECONDS: f64 = 60.0;

/// The hub's clock as the client keeps it: the offset of the hub's now from
/// the client's own monotonic clock, measured at connect time and again
/// every [`CLOCK_SYNC_SECONDS`].
///
/// A measurement takes the local time just before the clock request was
/// sent and just after the answer arrived, and assumes the hub read its
/// clock halfway between the two. Between measurements "now" advances with
/// the local monotonic clock only, so it never jumps with a change of the
/// local wall clock and drifts from the hub's by at most the local clock's
/// rate error over one interval.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClockSync {
    /// The hub's now minus the local monotonic clock, milliseconds.
    offset_ms: f64,
    /// The local monotonic time of the latest measurement, seconds.
    measured_at: f64,
    /// The origin as the hub last reported it.
    origin_utc_ms: Option<i64>,
}

impl ClockSync {
    /// A clock from one answer, read between the local monotonic times
    /// `sent` and `received`, seconds.
    pub fn measure(clock: Clock, sent: f64, received: f64) -> ClockSync {
        let mut s = ClockSync {
            offset_ms: 0.0,
            measured_at: received,
            origin_utc_ms: None,
        };
        s.update(clock, sent, received);
        s
    }

    /// Takes a new measurement (see [`ClockSync::measure`]).
    pub fn update(&mut self, clock: Clock, sent: f64, received: f64) {
        let mid_ms = 500.0 * (sent + received.max(sent));
        self.offset_ms = clock.now_utc_ms as f64 - mid_ms;
        self.measured_at = received;
        if clock.origin_utc_ms.is_some() {
            self.origin_utc_ms = clock.origin_utc_ms;
        }
    }

    /// The hub's now at the local monotonic time `local`, seconds, in UTC
    /// milliseconds.
    pub fn now_utc_ms(&self, local: f64) -> i64 {
        (local * 1000.0 + self.offset_ms).floor() as i64
    }

    /// The origin, once the hub has reported one.
    pub fn origin_utc_ms(&self) -> Option<i64> {
        self.origin_utc_ms
    }

    /// `true` when the latest measurement is [`CLOCK_SYNC_SECONDS`] or
    /// more before the local monotonic time `local`.
    pub fn due(&self, local: f64) -> bool {
        local - self.measured_at >= CLOCK_SYNC_SECONDS
    }
}

/// `GET /space/{spaceId}/build/active`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveBuild {
    /// The active build id.
    pub build_id: String,
}

/// Where a layer is attached (`space-model.md` section 8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Attachment {
    /// Every frame.
    All,
    /// These frame ids, ascending.
    Frames(Vec<u64>),
}

impl Attachment {
    /// `true` when the layer is directed for matter cells of `frame_id`.
    pub fn contains(&self, frame_id: u64) -> bool {
        match self {
            Attachment::All => true,
            Attachment::Frames(f) => f.binary_search(&frame_id).is_ok(),
        }
    }
}

impl<'de> Deserialize<'de> for Attachment {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Attachment, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Word(String),
            Frames(Vec<u64>),
        }
        match Raw::deserialize(d)? {
            Raw::Word(w) if w == "all" => Ok(Attachment::All),
            Raw::Word(w) => Err(serde::de::Error::custom(format!(
                "attachment {w:?} is neither \"all\" nor a frame list"
            ))),
            Raw::Frames(mut f) => {
                f.sort_unstable();
                f.dedup();
                Ok(Attachment::Frames(f))
            }
        }
    }
}

impl Serialize for Attachment {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Attachment::All => s.serialize_str("all"),
            Attachment::Frames(f) => f.serialize(s),
        }
    }
}

/// One layer of a build (`client-compute.md` section 2.2), as `GET
/// /space/{spaceId}/build/{buildId}` lists it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LayerConfig {
    /// The layer id. An opaque identifier, never shown.
    pub layer: String,
    /// SHA-256 of the module the layer runs, lowercase hex.
    pub module: String,
    /// SHA-256 of the layer's source manifest, or `None`.
    #[serde(default)]
    pub source_manifest: Option<String>,
    /// SHA-256 of the layer's source epoch index, or `None`
    /// (`client-compute.md` section 5.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_epochs: Option<String>,
    /// The frames the layer is directed for.
    pub attachment: Attachment,
    /// The layer owns its frames exclusively.
    #[serde(default)]
    pub exclusive: bool,
    /// Deepest cell per frame id (decimal), or `"*"` for the default of a
    /// layer attached to all frames.
    #[serde(default)]
    pub max_depth: BTreeMap<String, u8>,
    /// Span length in seconds; 0 for matter that never changes.
    #[serde(default)]
    pub span_seconds: u64,
    /// The module's output depends on the origin.
    #[serde(default)]
    pub uses_origin: bool,
    /// `false` for an unshared layer: directions answer `local`, and its
    /// sections are never uploaded (`client-compute.md` section 2.2).
    #[serde(default = "shared_by_default")]
    pub shared: bool,
    /// What the layer's module reads besides its source tiles
    /// (`client-compute.md` sections 2.2 and 10), in slot order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<InputSlot>,
    /// The layer is a surface overlay (`client-compute.md` section 2.2,
    /// `matter-format.md` section 12): it gives the surface's material only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub overlay: bool,
    /// Tiles do not replace their parent until this overlay has arrived
    /// or failed (`client-compute.md` section 2.2, `rendering.md` section
    /// 7 item 6). Overlay layers only; false when absent, so older hubs
    /// work.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    /// The layer is a sheet layer (`client-compute.md` section 2.2,
    /// `matter-format.md` section 13): matter lying over the frame's base
    /// surface. False when absent, so a build written before sheets reads
    /// as before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sheet: bool,
    /// The id of the sheet layer this overlay is composited over instead
    /// of the base surface (`client-compute.md` section 2.2, `rendering.md`
    /// section 7 item 13). Overlay layers only; `None` when absent or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Whether clients start with the layer drawn (`client-compute.md`
    /// section 2.2).
    #[serde(default = "shared_by_default")]
    pub shown: bool,
}

/// What a layer's sections under surface keys are (`client-compute.md`
/// section 2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Neither an overlay nor a sheet layer: surface tiles.
    Plain,
    /// An overlay layer: overlay tiles, composited over the base surface,
    /// or over the sheet layer of index `target` when it has one.
    Overlay {
        /// The index of the sheet layer the overlay targets.
        target: Option<usize>,
    },
    /// A sheet layer: sheet tiles.
    Sheet,
}

impl LayerKind {
    /// The core library's kind, for validation (`matter-format.md`
    /// sections 12.5 and 13.6).
    pub fn core(self) -> gx_core::LayerKind {
        match self {
            LayerKind::Plain => gx_core::LayerKind::Plain,
            LayerKind::Overlay { .. } => gx_core::LayerKind::Overlay,
            LayerKind::Sheet => gx_core::LayerKind::Sheet,
        }
    }
}

/// The kind of each layer of a build, by layer index
/// ([`BuildDescription::layer_kinds`]). A layer index past the list is
/// [`LayerKind::Plain`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerKinds(pub Vec<LayerKind>);

impl LayerKinds {
    /// The kind of layer `i`.
    pub fn kind(&self, i: usize) -> LayerKind {
        self.0.get(i).copied().unwrap_or(LayerKind::Plain)
    }

    /// `true` when layer `i` is an overlay layer.
    pub fn is_overlay(&self, i: usize) -> bool {
        matches!(self.kind(i), LayerKind::Overlay { .. })
    }

    /// `true` when layer `i` is a sheet layer.
    pub fn is_sheet(&self, i: usize) -> bool {
        self.kind(i) == LayerKind::Sheet
    }

    /// The sheet layer overlay `i` targets, `None` for an overlay of the
    /// base surface or a layer that is not an overlay.
    pub fn target(&self, i: usize) -> Option<usize> {
        match self.kind(i) {
            LayerKind::Overlay { target } => target,
            _ => None,
        }
    }

    /// The overlay and sheet layers: a surface key is drawn before their
    /// tiles have arrived (`rendering.md` section 7 items 6 and 9).
    pub fn late_layers(&self) -> BTreeSet<usize> {
        (0..self.0.len())
            .filter(|&i| self.kind(i) != LayerKind::Plain)
            .collect()
    }
}

/// One input slot of a layer config (`client-compute.md` section 2.2).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum InputSlot {
    /// A layer slot: the sections of the layer with this id.
    Layer(String),
    /// A frames slot: the records of these frames, declared by `layer`.
    Frames {
        /// The layer whose module declares the frames.
        layer: String,
        /// The frame ids, in the order their records are passed.
        frames: Vec<u64>,
    },
}

fn shared_by_default() -> bool {
    true
}

impl LayerConfig {
    /// The depth this layer's config declares for `frame_id`: the frame's
    /// own entry, else the `"*"` default, else `None` (the config says
    /// nothing, and the registry's `max_depth` stands).
    pub fn declared_depth(&self, frame_id: u64) -> Option<u8> {
        self.max_depth
            .get(&frame_id.to_string())
            .or_else(|| self.max_depth.get("*"))
            .map(|&d| d.min(DEEPEST_DEPTH))
    }
}

/// `GET /space/{spaceId}/build/{buildId}`: the build's layers, ordered by
/// layer id.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BuildDescription {
    /// The build id.
    pub build_id: String,
    /// The layers.
    pub layers: Vec<LayerConfig>,
    /// The hash of every frame record the build computed
    /// (`client-compute.md` section 10.2), by layer id, then frame id
    /// (decimal), as lowercase hex.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frame_records: BTreeMap<String, BTreeMap<String, String>>,
}

impl BuildDescription {
    /// Where each of this build's layers is in `next`, by layer id
    /// (`client-compute.md` section 2.3, switching to a newer active
    /// build): `map[i]` is layer `i`'s index in `next`, `None` for a layer
    /// `next` does not have.
    pub fn layer_map(&self, next: &BuildDescription) -> Vec<Option<usize>> {
        (self.layers.iter())
            .map(|l| next.layers.iter().position(|n| n.layer == l.layer))
            .collect()
    }

    /// `true` when `next` has the same layer ids in the same order, so
    /// every index into the layer list means the same layer in both.
    pub fn same_layers(&self, next: &BuildDescription) -> bool {
        self.layers.len() == next.layers.len()
            && (self.layers.iter().zip(&next.layers)).all(|(a, b)| a.layer == b.layer)
    }

    /// The indices of the overlay layers, in layer order.
    pub fn overlay_layers(&self) -> BTreeSet<usize> {
        (self.layers.iter().enumerate())
            .filter(|(_, l)| l.overlay)
            .map(|(i, _)| i)
            .collect()
    }

    /// The indices of the sheet layers, in layer order: the order a
    /// frame's sheets are stacked in (`client-compute.md` section 2.2).
    pub fn sheet_layers(&self) -> BTreeSet<usize> {
        (self.layers.iter().enumerate())
            .filter(|(_, l)| l.sheet)
            .map(|(i, _)| i)
            .collect()
    }

    /// The kind of each layer, in layer order (`client-compute.md`
    /// section 2.2): what its sections under surface keys are, and for an
    /// overlay with a `target`, the index of that sheet layer. A target
    /// that names no sheet layer of the build is `None` (the hub refuses
    /// such a config).
    pub fn layer_kinds(&self) -> LayerKinds {
        let kinds = (self.layers.iter())
            .map(|l| {
                if l.sheet {
                    LayerKind::Sheet
                } else if l.overlay {
                    let target = (l.target.as_ref())
                        .and_then(|t| self.layers.iter().position(|o| o.layer == *t && o.sheet));
                    LayerKind::Overlay { target }
                } else {
                    LayerKind::Plain
                }
            })
            .collect();
        LayerKinds(kinds)
    }

    /// The indices of the overlay layers whose `required` is true, in
    /// layer order.
    pub fn required_layers(&self) -> BTreeSet<usize> {
        (self.layers.iter().enumerate())
            .filter(|(_, l)| l.overlay && l.required)
            .map(|(i, _)| i)
            .collect()
    }

    /// The indices of the layers whose `shown` is false.
    pub fn initially_hidden_layers(&self) -> BTreeSet<usize> {
        (self.layers.iter().enumerate())
            .filter(|(_, l)| !l.shown)
            .map(|(i, _)| i)
            .collect()
    }

    /// The ids of the layers whose `shown` is false: the hidden set a
    /// client starts with (`rendering.md` section 7 item 7).
    pub fn initially_hidden(&self) -> BTreeSet<String> {
        (self.layers.iter())
            .filter(|l| !l.shown)
            .map(|l| l.layer.clone())
            .collect()
    }

    /// Every frame record the build lists, as `(frame id, hash)` in layer
    /// id, then frame id order, each hash once. Fails for a frame id that
    /// is not a decimal `u64` or a hash that is not 64 lowercase hex.
    pub fn frame_record_hashes(&self) -> Result<Vec<(u64, [u8; 32])>> {
        let mut out = Vec::new();
        for (layer, frames) in &self.frame_records {
            let mut ordered = Vec::with_capacity(frames.len());
            for (frame, hash) in frames {
                let id: u64 = frame
                    .parse()
                    .map_err(|_| anyhow!("frame record of layer {layer}: frame id {frame:?}"))?;
                let h = parse_hash(hash).ok_or_else(|| {
                    anyhow!("frame record of layer {layer}, frame {id}: hash {hash:?}")
                })?;
                ordered.push((id, h));
            }
            ordered.sort_unstable();
            for r in ordered {
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
        Ok(out)
    }

    /// The index of the layer with id `id`.
    pub fn layer_index(&self, id: &str) -> Result<usize> {
        self.layers
            .iter()
            .position(|l| l.layer == id)
            .ok_or_else(|| anyhow!("the build has no layer {id:?}"))
    }

    /// The layer with id `id`.
    pub fn layer_by_id(&self, id: &str) -> Result<&LayerConfig> {
        self.layers
            .iter()
            .find(|l| l.layer == id)
            .ok_or_else(|| anyhow!("the build has no layer {id:?}"))
    }

    /// The span index of `layer` at `t_utc_ms` (`client-compute.md`
    /// section 2.4).
    pub fn span_index_at(&self, layer: &LayerConfig, t_utc_ms: i64, origin: i64) -> Result<u64> {
        if layer.span_seconds == 0 {
            return Ok(0);
        }
        let start = if layer.uses_origin { origin } else { 0 };
        let span_ms = i64::try_from(layer.span_seconds)?.saturating_mul(1000);
        Ok(u64::try_from((t_utc_ms - start).div_euclid(span_ms))?)
    }

    /// The hashes of the records of `layer`'s frames slot `frames` declared
    /// by `declarer`, in the order the slot lists the frames.
    fn record_hashes(&self, declarer: &str, frames: &[u64]) -> Result<Vec<[u8; 32]>> {
        frames
            .iter()
            .map(|f| {
                let hex = self
                    .frame_records
                    .get(declarer)
                    .and_then(|m| m.get(&f.to_string()))
                    .ok_or_else(|| {
                        anyhow!("the build lists no record of frame {f} by {declarer:?}")
                    })?;
                parse_hash(hex).ok_or_else(|| anyhow!("frame record hash {hex:?}"))
            })
            .collect()
    }

    /// The slot values of `layer` at span `span_index` (`client-compute.md`
    /// section 10.5): each layer slot's identity at the input span (section
    /// 10.3), each frames slot's hash of its records' hashes. Empty for a
    /// layer without inputs. Fails for a missing layer or record, a layer
    /// with source epochs among the read ones, or a cycle.
    pub fn slots(
        &self,
        layer: &LayerConfig,
        span_index: u64,
        origin: i64,
    ) -> Result<Vec<SlotValue>> {
        self.slots_at_depth(layer, span_index, origin, 0)
    }

    fn slots_at_depth(
        &self,
        layer: &LayerConfig,
        span_index: u64,
        origin: i64,
        depth: usize,
    ) -> Result<Vec<SlotValue>> {
        if depth > self.layers.len() {
            bail!("the inputs of layer {:?} form a cycle", layer.layer);
        }
        layer
            .inputs
            .iter()
            .map(|slot| match slot {
                InputSlot::Frames { layer: d, frames } => Ok(SlotValue {
                    kind: SlotKind::Frames,
                    value: frames_slot_value(&self.record_hashes(d, frames)?),
                }),
                InputSlot::Layer(id) => {
                    let input = self.layer_by_id(id)?;
                    let s = input_span_index(span_index, layer.span_seconds, input.span_seconds)
                        .map_err(|e| anyhow!("{e}"))?;
                    let (module, manifest) = module_and_manifest(input)?;
                    let slots = self.slots_at_depth(input, s, origin, depth + 1)?;
                    let value = layer_identity(
                        &module,
                        manifest.as_ref(),
                        if input.uses_origin { origin } else { 0 },
                        input.span_seconds,
                        s,
                        &slots,
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                    Ok(SlotValue {
                        kind: SlotKind::Layer,
                        value,
                    })
                }
            })
            .collect()
    }

    /// The job that computes `layer`'s section of `key` at span
    /// `span_index` in a space of origin `origin`: module, manifest,
    /// request, slots, the frames slots' records from `records`, and the
    /// address (version 1 without inputs, version 2 with,
    /// `client-compute.md` section 3). Its `share` is the layer's.
    pub fn layer_job(
        &self,
        layer: &LayerConfig,
        key: ChunkKey,
        span_index: u64,
        origin: i64,
        records: &FrameRecords,
    ) -> Result<ComputeJob> {
        let (module, manifest) = module_and_manifest(layer)?;
        let request = ModuleRequest {
            origin_utc_ms: if layer.uses_origin { origin } else { 0 },
            span_seconds: layer.span_seconds,
            span_index,
            key,
        };
        let mut job = ComputeJob {
            address: [0; 32],
            layer: layer.layer.clone(),
            share: layer.shared,
            module,
            manifest,
            request,
            slots: Vec::new(),
            frames: Vec::new(),
            frames_per_slot: Vec::new(),
            inputs_sha256: None,
        };
        self.complete_job(&mut job, origin, records)?;
        let r = &job.request;
        job.address = if job.slots.is_empty() {
            gx_core::address::section_address(
                &module,
                manifest.as_ref(),
                r.origin_utc_ms,
                r.span_seconds,
                r.span_index,
                &r.key,
            )
        } else {
            gx_core::address::section_address_v2(
                &module,
                manifest.as_ref(),
                r.origin_utc_ms,
                r.span_seconds,
                r.span_index,
                &job.slots,
                &r.key,
            )
            .map_err(|e| anyhow!("{e}"))?
        };
        Ok(job)
    }

    /// Fills in the slots and the frames slots' records of a job made from
    /// directions (`client-compute.md` section 10): nothing for a layer
    /// without inputs. The worker checks the address against them.
    pub fn complete_job(
        &self,
        job: &mut ComputeJob,
        origin: i64,
        records: &FrameRecords,
    ) -> Result<()> {
        let layer = self.layer_by_id(&job.layer)?;
        if layer.inputs.is_empty() {
            return Ok(());
        }
        job.slots = self.slots(layer, job.request.span_index, origin)?;
        job.frames.clear();
        job.frames_per_slot.clear();
        for slot in &layer.inputs {
            match slot {
                InputSlot::Layer(_) => job.frames_per_slot.push(0),
                InputSlot::Frames { layer: d, frames } => {
                    for h in self.record_hashes(d, frames)? {
                        let bytes = records
                            .get(&h)
                            .ok_or_else(|| anyhow!("frame record {} is not loaded", to_hex(&h)))?;
                        job.frames.push(Arc::clone(bytes));
                    }
                    job.frames_per_slot.push(frames.len());
                }
            }
        }
        Ok(())
    }

    /// The job for input `key` of `reader`'s layer slot `slot`
    /// (`client-compute.md` section 10.3): the slot's layer at the span
    /// containing the reader's span start.
    pub fn input_job(
        &self,
        reader: &ComputeJob,
        slot: u32,
        key: ChunkKey,
        origin: i64,
        records: &FrameRecords,
    ) -> Result<ComputeJob> {
        let config = self.layer_by_id(&reader.layer)?;
        let Some(InputSlot::Layer(id)) = config.inputs.get(slot as usize) else {
            bail!(
                "slot {slot} of layer {:?} is not a layer slot",
                reader.layer
            );
        };
        let input = self.layer_by_id(id)?;
        let s = input_span_index(
            reader.request.span_index,
            reader.request.span_seconds,
            input.span_seconds,
        )
        .map_err(|e| anyhow!("{e}"))?;
        self.layer_job(input, key, s, origin, records)
    }

    /// `true` when `layer` is directed for matter cells of `frame_id`:
    /// attached, and no exclusive layer of another id owns the frame
    /// (`space-model.md` section 8).
    pub fn directs(&self, layer: &LayerConfig, frame_id: u64) -> bool {
        layer.attachment.contains(frame_id)
            && !self.layers.iter().any(|other| {
                other.layer != layer.layer && other.exclusive && other.attachment.contains(frame_id)
            })
    }

    /// The deepest depth any layer directed for `frame_id` declares for it,
    /// or `None` when no config declares one.
    pub fn layer_depth(&self, frame_id: u64) -> Option<u8> {
        self.layers
            .iter()
            .filter(|l| self.directs(l, frame_id))
            .filter_map(|l| l.declared_depth(frame_id))
            .max()
    }
}

/// Frame records by the SHA-256 of their bytes (`client-compute.md`
/// section 10.2).
pub type FrameRecords = BTreeMap<[u8; 32], Arc<[u8]>>;

/// The module hash and the source manifest hash of a layer. Fails for a
/// layer with source epochs, whose manifest depends on the span (section
/// 5.4) and is not resolved here.
fn module_and_manifest(layer: &LayerConfig) -> Result<([u8; 32], Option<[u8; 32]>)> {
    if layer.source_epochs.is_some() {
        bail!(
            "layer {:?} has source epochs, not resolved as an input",
            layer.layer
        );
    }
    let module =
        parse_hash(&layer.module).ok_or_else(|| anyhow!("module hash {:?}", layer.module))?;
    let manifest = match &layer.source_manifest {
        Some(h) => Some(parse_hash(h).ok_or_else(|| anyhow!("manifest hash {h:?}"))?),
        None => None,
    };
    Ok((module, manifest))
}

/// The job that recomputes check task `task` (`client-compute.md`
/// section 2.6, "On the client") in a space of origin `origin_utc_ms`,
/// and its layer's index in `build`: built from the build the normal way
/// ([`BuildDescription::layer_job`], slots and frame records included),
/// so no extra request is needed. Fails for a layer the build lacks, an
/// unshared layer (never checked), a malformed hash, or a layer with
/// source epochs, whose manifest per span needs the epoch index (section
/// 5.4; [`crate::plan::Plan::check_task_job`] resolves it).
pub fn check_task_job(
    build: &BuildDescription,
    task: &CheckTask,
    origin_utc_ms: i64,
    records: &FrameRecords,
) -> Result<(usize, ComputeJob)> {
    let index = build.layer_index(&task.layer)?;
    let config = &build.layers[index];
    if !config.shared {
        bail!("layer {:?} is unshared and never checked", config.layer);
    }
    let job = build.layer_job(config, task.key, task.span_index, origin_utc_ms, records)?;
    Ok((index, job))
}

/// The section 2.6 headers of a check for `job`, in a fixed order:
/// `X-Layer`, `X-Key`, `X-Span-Index`, and for a layer with inputs
/// `X-Inputs-Sha256` (section 10.4).
pub fn check_headers(job: &ComputeJob) -> Vec<(&'static str, String)> {
    let mut h = vec![
        (LAYER_HEADER, job.layer.clone()),
        (KEY_HEADER, job.key().to_string()),
        (SPAN_INDEX_HEADER, job.request.span_index.to_string()),
    ];
    if let Some(i) = &job.inputs_sha256 {
        h.push((INPUTS_SHA256_HEADER, to_hex(i)));
    }
    h
}

/// `POST /space/{spaceId}/build/{buildId}/section/{address}/check` body.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckRequest {
    /// SHA-256 of the recomputed section, lowercase hex.
    pub sha256: String,
}

/// Most check tasks a client holds, and asks for, at once
/// (`client-compute.md` sections 2.6 and 2.8).
pub const MAX_CHECK_TASKS: usize = 4;

/// Most keys a check-tasks request names as near (`client-compute.md`
/// section 2.6).
pub const MAX_NEAR_KEYS: usize = 16;

/// `POST /space/{spaceId}/build/{buildId}/check-tasks` body
/// (`client-compute.md` section 2.6).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckTasksRequest {
    /// Tasks wanted, at most [`MAX_CHECK_TASKS`].
    pub max: usize,
    /// At most [`MAX_NEAR_KEYS`] keys the client is looking at, highest
    /// priority first.
    pub near: Vec<String>,
}

/// One check task as sent: a stored section of a shared layer to
/// recompute and report.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RawCheckTask {
    /// The layer id.
    pub layer: String,
    /// The chunk key.
    pub key: String,
    /// The span index.
    pub span_index: u64,
}

/// `POST /space/{spaceId}/build/{buildId}/check-tasks` answer, possibly
/// empty.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckTasksResponse {
    /// The tasks handed out.
    #[serde(default)]
    pub tasks: Vec<RawCheckTask>,
}

/// One check task, checked: the section of layer `layer` for `key` at
/// span `span_index`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CheckTask {
    /// The layer id.
    pub layer: String,
    /// The chunk key.
    pub key: ChunkKey,
    /// The span index.
    pub span_index: u64,
}

impl CheckTasksResponse {
    /// The tasks with a well formed key, in the order sent; a task whose
    /// key does not parse is left out.
    pub fn tasks(&self) -> Vec<CheckTask> {
        self.tasks
            .iter()
            .filter_map(|t| {
                Some(CheckTask {
                    layer: t.layer.clone(),
                    key: t.key.parse().ok()?,
                    span_index: t.span_index,
                })
            })
            .collect()
    }
}

/// `POST /space/{spaceId}/build/{buildId}/directions` body.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DirectionsRequest {
    /// The moment the cells are drawn at, UTC milliseconds.
    pub t_utc_ms: i64,
    /// Chunk keys, at most [`MAX_DIRECTION_KEYS`].
    pub keys: Vec<String>,
}

/// One layer's answer for one key, as sent. See [`Direction`] for the
/// checked form.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RawDirection {
    /// The layer id.
    pub layer: String,
    /// `ready`, `missing`, `local`, or `empty`.
    pub state: String,
    /// The section's address (all but `empty`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    /// SHA-256 of the stored bytes (`ready`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// The module hash (`missing`, `local`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// The source manifest hash or `null` (`missing`, `local`).
    #[serde(default)]
    pub source_manifest: Option<String>,
    /// The origin the module receives, 0 when the layer does not use it
    /// (`missing`, `local`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_utc_ms: Option<i64>,
    /// The span index (`missing`, `local`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_index: Option<u64>,
    /// The span length, seconds (`missing`, `local`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_seconds: Option<u64>,
}

/// One key's answers.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct KeyDirections {
    /// The chunk key.
    pub key: String,
    /// One answer per layer, in the build's layer order.
    pub layers: Vec<RawDirection>,
}

/// The directions response.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DirectionsResponse {
    /// The universe's origin, UTC milliseconds.
    pub origin_utc_ms: i64,
    /// One entry per key asked.
    pub results: Vec<KeyDirections>,
}

/// One layer's answer for one key, checked.
#[derive(Clone, Debug, PartialEq)]
pub enum Direction {
    /// The layer contributes nothing to this cell.
    Empty,
    /// The section is stored: stream it by its address and check the
    /// bytes against `sha256`.
    Ready {
        /// The section's address.
        address: [u8; 32],
        /// SHA-256 of the stored bytes.
        sha256: [u8; 32],
    },
    /// No section is stored: compute it, then offer it to the hub. The
    /// job's `share` is `true`.
    Missing(ComputeJob),
    /// The layer is unshared: compute it and keep it, never upload it. The
    /// job's `share` is `false`.
    Local(ComputeJob),
    /// Decided from the build (`client-compute.md` section 2.4,
    /// [`crate::plan::Plan`]): read `{storageUrl}sections/{address}` (the
    /// local cache first); on `404` compute the job and offer it to the
    /// hub. The job's `share` is `true`.
    Stored(ComputeJob),
    /// Listed in the corrections with a later version (section 2.7): read
    /// `object` and check its bytes against `sha256`; a cached copy that
    /// differs is deleted.
    Corrected {
        /// The job, should the object be missing.
        job: ComputeJob,
        /// The object's path under `storageUrl`.
        object: String,
        /// SHA-256 of the later version.
        sha256: [u8; 32],
    },
}

impl RawDirection {
    /// Checks the answer for `key` and turns it into a [`Direction`].
    pub fn parse(&self, key: &ChunkKey) -> Result<Direction> {
        let hash = |field: &str, v: &Option<String>| -> Result<[u8; 32]> {
            let s = v
                .as_deref()
                .ok_or_else(|| anyhow!("{} direction without {field}", self.state))?;
            parse_hash(s).ok_or_else(|| anyhow!("{field} {s:?} is not 64 lowercase hex"))
        };
        let job = |share: bool| -> Result<ComputeJob> {
            let manifest = match &self.source_manifest {
                Some(_) => Some(hash("sourceManifest", &self.source_manifest)?),
                None => None,
            };
            Ok(ComputeJob {
                address: hash("address", &self.address)?,
                layer: self.layer.clone(),
                share,
                module: hash("module", &self.module)?,
                manifest,
                request: ModuleRequest {
                    origin_utc_ms: self.origin_utc_ms.unwrap_or(0),
                    span_seconds: self.span_seconds.unwrap_or(0),
                    span_index: self.span_index.unwrap_or(0),
                    key: *key,
                },
                slots: Vec::new(),
                frames: Vec::new(),
                frames_per_slot: Vec::new(),
                inputs_sha256: None,
            })
        };
        Ok(match self.state.as_str() {
            "empty" => Direction::Empty,
            "ready" => Direction::Ready {
                address: hash("address", &self.address)?,
                sha256: hash("sha256", &self.sha256)?,
            },
            "missing" => Direction::Missing(job(true)?),
            "local" => Direction::Local(job(false)?),
            other => bail!("unknown direction state {other:?}"),
        })
    }
}

/// Builds the hub's URLs. Content-addressed reads (sections, modules,
/// sources, manifests) go to the edge, which is the hub itself unless a
/// separate edge URL is configured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Routes {
    /// Hub base URL, no trailing slash.
    pub hub: String,
    /// Edge base URL for immutable reads, no trailing slash.
    pub edge: String,
    /// The space.
    pub space_id: String,
    /// Overrides `storageUrl` of the client config (`--edge-url`,
    /// `GX_EDGE_URL`), or `None`.
    pub storage_override: Option<String>,
    /// Overrides `sourceStorageUrl` of the client config
    /// (`--source-storage-url`), or `None`.
    pub source_storage_override: Option<String>,
}

impl Routes {
    /// Routes for `space_id` on `hub`, reading immutable bytes through
    /// `edge` (or the hub when `None`).
    pub fn new(hub: &str, edge: Option<&str>, space_id: &str) -> Routes {
        let storage_override = edge.map(|e| e.trim().to_string()).filter(|e| !e.is_empty());
        let hub = hub.trim().trim_end_matches('/').to_string();
        let edge = edge
            .map(|e| e.trim().trim_end_matches('/').to_string())
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| hub.clone());
        Routes {
            hub,
            edge,
            space_id: space_id.trim().to_string(),
            storage_override,
            source_storage_override: None,
        }
    }

    /// These routes with `sourceStorageUrl` overridden by `url`.
    pub fn with_source_storage(mut self, url: Option<&str>) -> Routes {
        self.source_storage_override = url.map(|u| u.trim().to_string()).filter(|u| !u.is_empty());
        self
    }

    /// `GET /space/{spaceId}/client-config` (`client-compute.md` section
    /// 2.3).
    pub fn client_config(&self) -> String {
        format!("{}/client-config", self.space())
    }

    fn space(&self) -> String {
        format!("{}/space/{}", self.hub, self.space_id)
    }

    /// `GET /space/{spaceId}/clock`.
    pub fn clock(&self) -> String {
        format!("{}/clock", self.space())
    }

    /// `GET /space/{spaceId}/build/active`.
    pub fn active_build(&self) -> String {
        format!("{}/build/active", self.space())
    }

    /// `GET /space/{spaceId}/build/{buildId}`.
    pub fn build(&self, build_id: &str) -> String {
        format!("{}/build/{build_id}", self.space())
    }

    /// `POST /space/{spaceId}/build/{buildId}/directions`.
    pub fn directions(&self, build_id: &str) -> String {
        format!("{}/build/{build_id}/directions", self.space())
    }

    /// `PUT /space/{spaceId}/build/{buildId}/section/{address}`.
    pub fn upload(&self, build_id: &str, address: &str) -> String {
        format!("{}/build/{build_id}/section/{address}", self.space())
    }

    /// `POST /space/{spaceId}/build/{buildId}/upload-links`
    /// (`client-compute.md` section 2.5).
    pub fn upload_links(&self, build_id: &str) -> String {
        format!("{}/build/{build_id}/upload-links", self.space())
    }

    /// `POST /space/{spaceId}/build/{buildId}/check-tasks`
    /// (`client-compute.md` section 2.6).
    pub fn check_tasks(&self, build_id: &str) -> String {
        format!("{}/build/{build_id}/check-tasks", self.space())
    }

    /// `POST /space/{spaceId}/build/{buildId}/section/{address}/check`
    /// (`client-compute.md` section 2.6).
    pub fn check(&self, build_id: &str, address: &str) -> String {
        format!("{}/check", self.upload(build_id, address))
    }

    /// `GET /section/{address}?sha256={hex}` on the edge: one version of a
    /// stored section's bytes (`client-compute.md` sections 2.4 and 8).
    pub fn section(&self, address: &str, sha256: &str) -> String {
        format!("{}?sha256={sha256}", self.blob(BlobKind::Section, address))
    }

    /// `GET /{kind}/{name}` on the edge: `/section/{address}`,
    /// `/module/{hash}`, `/source/{hash}`, `/source-manifest/{hash}`.
    pub fn blob(&self, kind: BlobKind, name: &str) -> String {
        format!("{}/{}/{name}", self.edge, kind.segment())
    }
}

/// A message for an HTTP status the hub answered with, or `None` for
/// `200` and `201`.
pub fn status_problem(status: u16) -> Option<String> {
    match status {
        200 | 201 => None,
        401 => Some("hub refused the API key (401 Unauthorized)".into()),
        403 => Some("the API key lacks the fetch:chunks capability (403 Forbidden)".into()),
        other => Some(format!("hub answered {other}")),
    }
}

/// Checks every frame record of the build (`matter-format.md` section
/// 11.4): each validates under its frame's key (section 11.3), and each
/// non-empty record of a frame in the union of the registries `sections`
/// (as decoded, before any layer depth is applied) agrees with it bitwise
/// ([`frame_record::agrees`]). `records` are `(frame id, bytes)`. Fails
/// with the first record that does not, naming the frame and the field: the
/// caller refuses the build.
pub fn check_frame_records(sections: &[Arc<[u8]>], records: &[(u64, Arc<[u8]>)]) -> Result<()> {
    let mut frames = BTreeMap::new();
    for bytes in sections {
        let r = registry::decode(bytes)
            .map_err(|e| anyhow!("registry is invalid: code {}: {}", e.code, e.reason))?;
        for f in r.frames() {
            frames.entry(f.frame_id).or_insert(*f);
        }
    }
    for (frame_id, bytes) in records {
        let record = frame_record::validate(*frame_id, bytes)
            .and_then(|()| frame_record::decode(bytes))
            .map_err(|e| {
                anyhow!(
                    "frame record of frame {frame_id} is invalid: code {}: {}",
                    e.code,
                    e.reason
                )
            })?;
        if record.empty {
            continue;
        }
        if let Some(f) = frames.get(frame_id) {
            frame_record::agrees(f, &record).map_err(|field| {
                anyhow!("frame record of frame {frame_id} disagrees with the registry on {field}")
            })?;
        }
    }
    Ok(())
}

/// Builds the frame system from every layer's registry section: validates
/// each with the library validator, takes their union
/// ([`FrameTree::from_registries`]), and raises each frame's `max_depth` to
/// the deepest the layer configs declare for it ([`BuildDescription::layer_depth`]).
/// Fails with the validator's code and reason if any registry or the union
/// is invalid.
pub fn frame_system_from_registries(
    sections: &[Arc<[u8]>],
    build: &BuildDescription,
) -> Result<FrameSystem> {
    let mut registries = Vec::with_capacity(sections.len());
    for bytes in sections {
        gx_core::validate(REGISTRY_KEY, bytes)
            .map_err(|e| anyhow!("registry is invalid: code {}: {}", e.code, e.reason))?;
        let r = registry::decode(bytes)
            .map_err(|e| anyhow!("registry is invalid: code {}: {}", e.code, e.reason))?;
        if r.is_empty() {
            continue;
        }
        let frames = r
            .frames()
            .iter()
            .map(|f| {
                let mut f = *f;
                if let Some(d) = build.layer_depth(f.frame_id) {
                    f.max_depth = f.max_depth.max(d);
                }
                f
            })
            .collect();
        registries.push(
            Registry::new(r.epoch(), frames)
                .map_err(|e| anyhow!("registry is invalid: code {}: {}", e.code, e.reason))?,
        );
    }
    let tree = FrameTree::from_registries(&registries)
        .map_err(|e| anyhow!("registry is invalid: code {}: {}", e.code, e.reason))?;
    Ok(FrameSystem::from_tree(tree))
}

/// When to ask directions for an input `job` (`client-compute.md` section
/// 10.3): a moment inside the input's span, not before the origin and not
/// after now. The reader's span lies inside it (rule 2).
pub fn input_directions_time(job: &ComputeJob, origin: i64, now_utc_ms: i64) -> i64 {
    let r = &job.request;
    let span_ms = r.span_seconds as i64 * 1000;
    let start = if span_ms == 0 {
        now_utc_ms
    } else {
        r.origin_utc_ms + r.span_index as i64 * span_ms
    };
    start.max(origin).min(now_utc_ms)
}

/// What `response` directs for the input `job` (section 10.3), as the
/// shared resolver takes it ([`gx_worker::resolve`]). Fails when the
/// answer lacks the key or layer, or names another address.
pub fn input_direction(
    response: &DirectionsResponse,
    job: &ComputeJob,
) -> Result<gx_worker::InputDirection, gx_worker::WorkerError> {
    use gx_worker::{InputDirection, WorkerError};
    let key = job.key();
    let raw = response
        .results
        .iter()
        .find(|k| k.key == key.to_string())
        .and_then(|k| k.layers.iter().find(|l| l.layer == job.layer))
        .ok_or_else(|| {
            WorkerError::transient(format!("no directions for input {key} of {}", job.layer))
        })?;
    let direction = raw
        .parse(&key)
        .map_err(|e| WorkerError::transient(format!("directions for input {key}: {e:#}")))?;
    let (address, out) = match direction {
        Direction::Empty => return Ok(InputDirection::Empty),
        Direction::Ready {
            address, sha256, ..
        } => (address, InputDirection::Ready { sha256 }),
        Direction::Missing(j) => (j.address, InputDirection::Compute { share: true }),
        Direction::Local(j) => (j.address, InputDirection::Compute { share: false }),
        Direction::Stored(j) => (j.address, InputDirection::Stored),
        Direction::Corrected { job, sha256, .. } => (job.address, InputDirection::Ready { sha256 }),
    };
    if address != job.address {
        return Err(WorkerError::transient(format!(
            "directions name input {key} of {} at {}, the build at {}",
            job.layer,
            to_hex(&address),
            job.address_hex()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> BuildDescription {
        serde_json::from_str(
            r#"{"buildId":"b","layers":[
                {"layer":"a","module":"00","sourceManifest":null,"attachment":"all",
                 "exclusive":false,"maxDepth":{"*":3},"spanSeconds":0,"usesOrigin":true},
                {"layer":"b","module":"00","sourceManifest":null,"attachment":[4],
                 "exclusive":true,"maxDepth":{"4":21},"spanSeconds":0,"usesOrigin":false},
                {"layer":"c","module":"00","sourceManifest":null,"attachment":[5,2],
                 "exclusive":false,"maxDepth":{"2":1,"5":9},"spanSeconds":60,"usesOrigin":false}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn layer_depths_and_exclusivity() {
        let b = build();
        assert_eq!(b.layers[2].attachment, Attachment::Frames(vec![2, 5]));
        // Frame 4: owned by "b", so "a" is not directed there.
        assert!(!b.directs(&b.layers[0], 4));
        assert_eq!(b.layer_depth(4), Some(21));
        assert_eq!(b.layer_depth(5), Some(9));
        assert_eq!(b.layer_depth(2), Some(3));
        assert_eq!(b.layer_depth(7), Some(3));
        let mut none = b.clone();
        none.layers[0].max_depth.clear();
        assert_eq!(none.layer_depth(7), None);
        assert!(serde_json::from_str::<Attachment>(r#""some""#).is_err());
    }

    #[test]
    fn layer_kinds_read_sheet_and_target() {
        // A build written before sheets: no such fields, every layer as
        // before.
        let old = build();
        let kinds = old.layer_kinds();
        assert_eq!(kinds.0, vec![LayerKind::Plain; 3]);
        assert!(old.sheet_layers().is_empty());
        assert!(kinds.late_layers().is_empty());
        let text = serde_json::to_string(&old).unwrap();
        assert!(
            !text.contains("sheet") && !text.contains("target"),
            "{text}"
        );

        let b: BuildDescription = serde_json::from_str(
            r#"{"buildId":"b","layers":[
                {"layer":"a","module":"00","attachment":"all"},
                {"layer":"s","module":"00","attachment":"all","sheet":true},
                {"layer":"o","module":"00","attachment":"all","overlay":true,"target":"s"},
                {"layer":"p","module":"00","attachment":"all","overlay":true,"target":null},
                {"layer":"t","module":"00","attachment":"all","sheet":true}]}"#,
        )
        .unwrap();
        let kinds = b.layer_kinds();
        assert_eq!(
            kinds.0,
            vec![
                LayerKind::Plain,
                LayerKind::Sheet,
                LayerKind::Overlay { target: Some(1) },
                LayerKind::Overlay { target: None },
                LayerKind::Sheet,
            ]
        );
        assert_eq!(b.sheet_layers(), [1, 4].into());
        assert_eq!(b.overlay_layers(), [2, 3].into());
        assert_eq!(kinds.late_layers(), [1, 2, 3, 4].into());
        assert_eq!(kinds.target(2), Some(1));
        assert_eq!(kinds.target(3), None);
        assert_eq!(kinds.kind(9), LayerKind::Plain);
        assert_eq!(kinds.kind(1).core(), gx_core::LayerKind::Sheet);
        let again: BuildDescription =
            serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
        assert_eq!(again, b);
    }

    #[test]
    fn directions_parse_and_check() {
        let key: ChunkKey = "4-12-1024-2048-3071".parse().unwrap();
        let resp: DirectionsResponse = serde_json::from_str(&format!(
            r#"{{"originUtcMs":1763130000000,"results":[{{"key":"4-12-1024-2048-3071","layers":[
                {{"layer":"system","state":"empty"}},
                {{"layer":"matter","state":"missing","address":"{a}",
                  "module":"{m}","sourceManifest":"{s}","originUtcMs":0,"spanIndex":4,"spanSeconds":60}},
                {{"layer":"x","state":"local","address":"{a}","module":"{m}","sourceManifest":null,
                  "originUtcMs":0,"spanIndex":0,"spanSeconds":0}},
                {{"layer":"y","state":"ready","address":"{a}","sha256":"{s}","checkRate":0.5}}]}}]}}"#,
            a = "1".repeat(64),
            m = "2".repeat(64),
            s = "3".repeat(64)
        ))
        .unwrap();
        let l = &resp.results[0].layers;
        assert_eq!(l[0].parse(&key).unwrap(), Direction::Empty);
        match l[1].parse(&key).unwrap() {
            Direction::Missing(job) => {
                assert_eq!(job.layer, "matter");
                assert!(job.share);
                assert_eq!(job.module, [0x22; 32]);
                assert_eq!(job.manifest, Some([0x33; 32]));
                assert_eq!(job.request.key, key);
                let h = upload_headers(&job, b"abc");
                assert_eq!(h[0], (LAYER_HEADER, "matter".to_string()));
                assert_eq!(h[1], (KEY_HEADER, "4-12-1024-2048-3071".to_string()));
                assert_eq!(h[2], (SPAN_INDEX_HEADER, "4".to_string()));
                assert_eq!(
                    h[3],
                    (
                        CONTENT_SHA256_HEADER,
                        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into()
                    )
                );
            }
            other => panic!("{other:?}"),
        }
        match l[2].parse(&key).unwrap() {
            Direction::Local(job) => assert!(!job.share && job.manifest.is_none()),
            other => panic!("{other:?}"),
        }
        assert_eq!(
            l[3].parse(&key).unwrap(),
            Direction::Ready {
                address: [0x11; 32],
                sha256: [0x33; 32],
            }
        );
        let no_hash = RawDirection {
            state: "ready".into(),
            address: Some("1".repeat(64)),
            ..RawDirection::default()
        };
        assert!(no_hash.parse(&key).is_err());
        let bad = RawDirection {
            state: "ready".into(),
            address: Some("XYZ".into()),
            ..RawDirection::default()
        };
        assert!(bad.parse(&key).is_err());
        for removed in ["compute", "pending", "later"] {
            let odd = RawDirection {
                state: removed.into(),
                address: Some("1".repeat(64)),
                ..RawDirection::default()
            };
            assert!(odd.parse(&key).is_err(), "{removed}");
        }
    }

    #[test]
    fn urls() {
        let r = Routes::new("https://hub.invalid/", None, "s");
        assert_eq!(r.clock(), "https://hub.invalid/space/s/clock");
        assert_eq!(
            r.directions("b"),
            "https://hub.invalid/space/s/build/b/directions"
        );
        assert_eq!(
            r.upload("b", "x"),
            "https://hub.invalid/space/s/build/b/section/x"
        );
        assert_eq!(
            r.check("b", "x"),
            "https://hub.invalid/space/s/build/b/section/x/check"
        );
        assert_eq!(
            r.blob(BlobKind::Manifest, "h"),
            "https://hub.invalid/source-manifest/h"
        );
        let r = Routes::new("http://hub.invalid", Some("http://edge.invalid/"), "s");
        assert_eq!(
            r.blob(BlobKind::Section, "a"),
            "http://edge.invalid/section/a"
        );
        assert_eq!(
            r.section("a", "f0"),
            "http://edge.invalid/section/a?sha256=f0"
        );
    }

    #[test]
    fn clock_sync_takes_the_midpoint_and_follows_the_local_clock() {
        let clock = Clock {
            origin_utc_ms: None,
            now_utc_ms: 1_000_000,
        };
        // Sent at 10 s, answered at 10.2 s: the hub read its clock at 10.1 s.
        let mut s = ClockSync::measure(clock, 10.0, 10.2);
        assert_eq!(s.now_utc_ms(10.1), 1_000_000);
        assert_eq!(s.now_utc_ms(12.1), 1_002_000);
        assert_eq!(s.origin_utc_ms(), None);
        assert!(!s.due(10.2 + CLOCK_SYNC_SECONDS - 0.5));
        assert!(s.due(10.2 + CLOCK_SYNC_SECONDS));
        // The hub's clock ran 30 ms ahead of the local one meanwhile.
        s.update(
            Clock {
                origin_utc_ms: Some(5),
                now_utc_ms: 1_060_030,
            },
            70.1,
            70.1,
        );
        assert_eq!(s.now_utc_ms(70.1), 1_060_030);
        assert_eq!(s.origin_utc_ms(), Some(5));
        assert!(!s.due(70.2));
    }

    #[test]
    fn frame_record_hashes_are_read_from_the_build() {
        let h = "ab".repeat(32);
        let b: BuildDescription = serde_json::from_str(&format!(
            r#"{{"buildId":"b","layers":[],"frameRecords":{{"l":{{"9":"{h}","7":"{h}"}}}}}}"#
        ))
        .unwrap();
        let hashes = b.frame_record_hashes().unwrap();
        assert_eq!(
            hashes,
            vec![(7, parse_hash(&h).unwrap()), (9, parse_hash(&h).unwrap())]
        );
        let bad: BuildDescription =
            serde_json::from_str(r#"{"buildId":"b","layers":[],"frameRecords":{"l":{"x":"00"}}}"#)
                .unwrap();
        assert!(bad.frame_record_hashes().is_err());
    }

    #[test]
    fn invalid_registry_is_a_clear_error() {
        let b = BuildDescription {
            build_id: "b".into(),
            layers: Vec::new(),
            frame_records: BTreeMap::new(),
        };
        let e = frame_system_from_registries(&[Arc::from(&[1u8, 2, 3][..])], &b)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("registry is invalid: code"), "{e}");
    }

    /// Every registry's epoch is 0, the origin (`matter-format.md` section
    /// 5): a build whose registry has any other epoch is refused with the
    /// core's code.
    #[test]
    fn a_registry_epoch_other_than_zero_is_refused() {
        let b = BuildDescription {
            build_id: "b".into(),
            layers: Vec::new(),
            frame_records: BTreeMap::new(),
        };
        let root = gx_core::registry::Frame {
            frame_id: 1,
            parent_frame_id: gx_core::registry::ROOT_PARENT,
            root_extent: gx_core::units::Meters::new(1.0e3),
            max_depth: 0,
            mass: gx_core::units::Kilograms::new(0.0),
            position: gx_core::units::Vec3::zero(),
            velocity: gx_core::units::Vec3::zero(),
            orientation: gx_core::units::Quat::identity(),
            angular_velocity: gx_core::units::Vec3::zero(),
            j2: 0.0,
            reference_radius: gx_core::units::Meters::new(0.0),
            principal_moments: gx_core::units::Vec3::zero(),
        };
        let r = Registry::new(gx_core::units::Seconds::new(0.0), vec![root]).unwrap();
        let mut bytes = registry::encode(&r);
        assert!(frame_system_from_registries(&[Arc::from(&bytes[..])], &b).is_ok());
        // The epoch is the f64 at byte 8.
        bytes[8..16].copy_from_slice(&1.0f64.to_le_bytes());
        let e = frame_system_from_registries(&[Arc::from(&bytes[..])], &b)
            .unwrap_err()
            .to_string();
        let code = gx_core::error::codes::REGISTRY_EPOCH_NONZERO;
        assert!(e.contains(&format!("code {code}:")), "{e}");
    }
}
