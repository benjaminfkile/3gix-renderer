//! Reads without directions: the client decides every key and layer from
//! the build (`client-compute.md` sections 1 and 2.4), without I/O.
//!
//! Implements, for the native client:
//!
//! - [`ClientConfig`]: `GET /space/{spaceId}/client-config` (section 2.3),
//!   the storage base URLs, and [`Storage`], the object URLs under them
//!   (section 7): `{storageUrl}sections/{address}`, `modules/`,
//!   `frame-records/`, `corrections.json`, and `{sourceStorageUrl}`
//!   `sources/`, `manifests/`, `epochs/`.
//! - [`Corrections`]: `corrections.json` (section 2.7), parsed and looked
//!   up by address.
//! - [`Plan`]: per key and layer, `empty` by the rule of section 2.4, an
//!   unshared layer computed and kept ([`Direction::Local`]), a listed
//!   correction read from its object ([`Direction::Corrected`]) or
//!   computed when gone ([`Direction::Missing`]), and otherwise the address
//!   from [`BuildDescription::layer_job`], read from storage
//!   ([`Direction::Stored`]). An epoch layer's manifest is the one of its
//!   span by the core's epoch rule (section 5.4) over the epoch index the
//!   fetcher read by hash ([`Plan::epochs`]).
//!
//! [`crate::directions::Coordinator`] asks a [`Plan`] where it used to ask
//! the hub for directions; the fetcher keeps the plan's time, origin,
//! records, epoch indexes, and corrections up to date.

use crate::protocol::{BuildDescription, Direction, FrameRecords, LayerConfig, DEEPEST_DEPTH};
use anyhow::{anyhow, Result};
use gx_core::epochs::EpochIndex;
use gx_core::key::ChunkKey;
use gx_core::sha256::to_hex;
use gx_worker::job::parse_hash;
use gx_worker::{BlobKind, ComputeJob};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `GET /space/{spaceId}/client-config` (`client-compute.md` section 2.3):
/// the CDN base URLs of the space's own objects and of source objects.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ClientConfig {
    /// Base URL of the space's bucket through the CDN.
    pub storage_url: String,
    /// Base URL of the source bucket through the CDN.
    pub source_storage_url: String,
}

/// The two storage base URLs, each ending in `/`, and the URLs of the
/// objects under them (`client-compute.md` section 7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Storage {
    /// `storageUrl`, ending in `/`.
    pub storage_url: String,
    /// `sourceStorageUrl`, ending in `/`.
    pub source_storage_url: String,
}

/// `url` with exactly one trailing `/`.
fn with_slash(url: &str) -> String {
    format!("{}/", url.trim().trim_end_matches('/'))
}

impl Storage {
    /// The storage of `config`.
    pub fn new(config: &ClientConfig) -> Storage {
        Storage {
            storage_url: with_slash(&config.storage_url),
            source_storage_url: with_slash(&config.source_storage_url),
        }
    }

    /// `{storageUrl}{path}`: an object of the space's bucket by its path,
    /// as `corrections.json` names it.
    pub fn object(&self, path: &str) -> String {
        format!("{}{}", self.storage_url, path.trim_start_matches('/'))
    }

    /// `{storageUrl}sections/{address}`.
    pub fn section(&self, address: &str) -> String {
        self.blob(BlobKind::Section, address)
    }

    /// `{storageUrl}corrections.json`.
    pub fn corrections(&self) -> String {
        self.object("corrections.json")
    }

    /// The object of `kind` named `name`: `modules/`, `frame-records/`,
    /// and `sections/` under `storageUrl`; `sources/`, `manifests/`, and
    /// `epochs/` under `sourceStorageUrl`.
    pub fn blob(&self, kind: BlobKind, name: &str) -> String {
        let base = if kind.in_source_bucket() {
            &self.source_storage_url
        } else {
            &self.storage_url
        };
        format!("{base}{}/{name}", kind.storage_dir())
    }
}

/// `corrections.json` as written (`client-compute.md` section 2.7).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CorrectionsFile {
    /// When the list last changed, UTC milliseconds.
    #[serde(default)]
    pub updated_utc_ms: i64,
    /// Every address whose first version no longer holds.
    #[serde(default)]
    pub sections: Vec<CorrectionEntry>,
}

/// One listed address.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct CorrectionEntry {
    /// The address, lowercase hex.
    pub address: String,
    /// SHA-256 of the later version, or `None` when the section is gone.
    #[serde(default)]
    pub sha256: Option<String>,
    /// The later version's object path, or `None` when gone.
    #[serde(default)]
    pub object: Option<String>,
}

/// A listed address's later version: its object path and its hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Correction {
    /// The object path under `storageUrl`.
    pub object: String,
    /// SHA-256 of the object's bytes.
    pub sha256: [u8; 32],
}

/// The corrections by address: `Some` for a later version, `None` for a
/// gone section.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Corrections {
    /// When the list last changed, UTC milliseconds.
    pub updated_utc_ms: i64,
    /// Every listed address.
    pub sections: BTreeMap<[u8; 32], Option<Correction>>,
}

impl Corrections {
    /// Parses `corrections.json`. Fails for malformed JSON or a malformed
    /// address or hash; an entry with only one of `sha256` and `object` is
    /// read as gone.
    pub fn parse(bytes: &[u8]) -> Result<Corrections> {
        let file: CorrectionsFile = serde_json::from_slice(bytes)?;
        let mut sections = BTreeMap::new();
        for e in file.sections {
            let address =
                parse_hash(&e.address).ok_or_else(|| anyhow!("address {:?}", e.address))?;
            let later = match (e.sha256, e.object) {
                (Some(h), Some(object)) => Some(Correction {
                    object,
                    sha256: parse_hash(&h).ok_or_else(|| anyhow!("sha256 {h:?}"))?,
                }),
                _ => None,
            };
            sections.insert(address, later);
        }
        Ok(Corrections {
            updated_utc_ms: file.updated_utc_ms,
            sections,
        })
    }

    /// The entry for `address`: `None` when not listed, `Some(None)` when
    /// gone, `Some(Some(_))` for a later version.
    pub fn get(&self, address: &[u8; 32]) -> Option<Option<&Correction>> {
        self.sections.get(address).map(Option::as_ref)
    }

    /// The number of listed addresses.
    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// `true` when nothing is listed.
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }
}

/// Everything the client decides a key's layers from (`client-compute.md`
/// section 2.4): the build, the origin, the moment drawn, the frame
/// records, the epoch indexes, and the corrections. No I/O.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The build.
    pub build: BuildDescription,
    /// The space's origin, UTC milliseconds.
    pub origin_utc_ms: i64,
    /// The moment drawn, UTC milliseconds, already clamped between the
    /// origin and the hub's now.
    pub t_utc_ms: i64,
    /// The build's frame records, by hash.
    pub records: FrameRecords,
    /// The epoch indexes of the build's epoch layers, by hash.
    pub epochs: BTreeMap<[u8; 32], EpochIndex>,
    /// The corrections.
    pub corrections: Corrections,
}

impl Plan {
    /// A plan for `build` in a space of origin `origin_utc_ms`, at the
    /// origin, with no records, epoch indexes, or corrections.
    pub fn new(build: BuildDescription, origin_utc_ms: i64) -> Plan {
        Plan {
            build,
            origin_utc_ms,
            t_utc_ms: origin_utc_ms,
            records: FrameRecords::new(),
            epochs: BTreeMap::new(),
            corrections: Corrections::default(),
        }
    }

    /// The epoch index hashes the build's layers name, each once, in layer
    /// order. Fails for a malformed hash.
    pub fn epoch_hashes(build: &BuildDescription) -> Result<Vec<[u8; 32]>> {
        let mut out = Vec::new();
        for l in &build.layers {
            if let Some(h) = &l.source_epochs {
                let h = parse_hash(h).ok_or_else(|| anyhow!("epoch index hash {h:?}"))?;
                if !out.contains(&h) {
                    out.push(h);
                }
            }
        }
        Ok(out)
    }

    /// `true` when `layer` is `empty` for `key` (`client-compute.md`
    /// section 2.4): not attached to the key's frame, an exclusive layer
    /// of another id owns the frame and this layer is neither an overlay
    /// nor a sheet layer, the depth (a surface tile's level) exceeds the
    /// layer's max depth for the frame, or the key is a cell key and the
    /// layer is an overlay or a sheet layer (extended 2026-12-03). The
    /// registry key and frame keys are never `empty`.
    pub fn is_empty(&self, layer: &LayerConfig, key: &ChunkKey) -> bool {
        let (frame_id, depth) = match key {
            ChunkKey::Cell(_) if layer.overlay || layer.sheet => return true,
            ChunkKey::Cell(c) => (c.frame_id, c.depth),
            ChunkKey::Surface(t) => (t.frame_id, t.level),
            ChunkKey::Registry | ChunkKey::Frame(_) => return false,
        };
        let owned_elsewhere =
            !layer.overlay
                && !layer.sheet
                && self.build.layers.iter().any(|o| {
                    o.layer != layer.layer && o.exclusive && o.attachment.contains(frame_id)
                });
        let max = layer.declared_depth(frame_id).unwrap_or(DEEPEST_DEPTH);
        !layer.attachment.contains(frame_id) || owned_elsewhere || depth > max
    }

    /// The job that makes `layer`'s section of `key` at the plan's time:
    /// the span by the rule of section 2.4, and for an epoch layer the
    /// manifest of that span (section 5.4).
    pub fn job(&self, layer: &LayerConfig, key: ChunkKey) -> Result<ComputeJob> {
        let span = self
            .build
            .span_index_at(layer, self.t_utc_ms, self.origin_utc_ms)?;
        self.job_at(layer, key, span)
    }

    /// [`Plan::job`] at span `span_index`.
    pub fn job_at(
        &self,
        layer: &LayerConfig,
        key: ChunkKey,
        span_index: u64,
    ) -> Result<ComputeJob> {
        let Some(h) = &layer.source_epochs else {
            return self
                .build
                .layer_job(layer, key, span_index, self.origin_utc_ms, &self.records);
        };
        let hash = parse_hash(h).ok_or_else(|| anyhow!("epoch index hash {h:?}"))?;
        let index = self
            .epochs
            .get(&hash)
            .ok_or_else(|| anyhow!("epoch index {h} is not loaded"))?;
        let manifest = gx_core::epochs::manifest_for_span(index, layer.span_seconds, span_index)
            .map_err(|e| anyhow!("layer {:?}: {e}", layer.layer))?;
        let mut span_layer = layer.clone();
        span_layer.source_epochs = None;
        span_layer.source_manifest = manifest.map(|m| to_hex(&m));
        self.build.layer_job(
            &span_layer,
            key,
            span_index,
            self.origin_utc_ms,
            &self.records,
        )
    }

    /// The job that recomputes check task `task` (`client-compute.md`
    /// section 2.6) and its layer's index: [`Plan::job_at`] at the task's
    /// span, so an epoch layer takes the manifest of that span. Fails for
    /// a layer the build lacks or an unshared layer.
    pub fn check_task_job(&self, task: &crate::protocol::CheckTask) -> Result<(usize, ComputeJob)> {
        let index = self.build.layer_index(&task.layer)?;
        let layer = &self.build.layers[index];
        if !layer.shared {
            anyhow::bail!("layer {:?} is unshared and never checked", layer.layer);
        }
        Ok((index, self.job_at(layer, task.key, task.span_index)?))
    }

    /// The direction of `layer` for `key`.
    pub fn direction(&self, layer: &LayerConfig, key: ChunkKey) -> Result<Direction> {
        if self.is_empty(layer, &key) {
            return Ok(Direction::Empty);
        }
        let job = self.job(layer, key)?;
        if !layer.shared {
            return Ok(Direction::Local(job));
        }
        Ok(match self.corrections.get(&job.address) {
            None => Direction::Stored(job),
            Some(None) => Direction::Missing(job),
            Some(Some(c)) => Direction::Corrected {
                object: c.object.clone(),
                sha256: c.sha256,
                job,
            },
        })
    }

    /// Every layer's direction for `key`, in the build's layer order.
    pub fn directions(&self, key: ChunkKey) -> Result<Vec<Direction>> {
        self.build
            .layers
            .iter()
            .map(|l| self.direction(l, key))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> BuildDescription {
        serde_json::from_str(
            r#"{"buildId":"b","layers":[
                {"layer":"a","module":"0000000000000000000000000000000000000000000000000000000000000001",
                 "sourceManifest":null,"attachment":"all",
                 "exclusive":false,"maxDepth":{"*":3},"spanSeconds":0,"usesOrigin":true},
                {"layer":"b","module":"0000000000000000000000000000000000000000000000000000000000000002",
                 "sourceManifest":null,"attachment":[4],
                 "exclusive":true,"maxDepth":{"4":21},"spanSeconds":0,"usesOrigin":false,
                 "shared":false},
                {"layer":"c","module":"0000000000000000000000000000000000000000000000000000000000000003",
                 "sourceEpochs":"e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0",
                 "attachment":[5],
                 "exclusive":false,"maxDepth":{"5":9},"spanSeconds":60,"usesOrigin":false}]}"#,
        )
        .unwrap()
    }

    fn epochs() -> EpochIndex {
        EpochIndex::new(
            120,
            vec![
                gx_core::epochs::Entry {
                    epoch: 0,
                    manifest: [0xa0; 32],
                },
                gx_core::epochs::Entry {
                    epoch: 1,
                    manifest: [0xa1; 32],
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn empty_by_attachment_exclusivity_and_depth() {
        let p = Plan::new(build(), 1000);
        let cell =
            |f: u64, d: u8| ChunkKey::Cell(gx_core::key::CellKey::new(f, d, 0, 0, 0).unwrap());
        let d = |k| p.directions(k);
        // Frame 4 is owned by "b": "a" is empty there, "b" is local.
        let r = d(cell(4, 2)).unwrap();
        assert_eq!(r[0], Direction::Empty);
        assert!(matches!(&r[1], Direction::Local(j) if !j.share));
        assert_eq!(r[2], Direction::Empty);
        // Deeper than "a"'s max depth.
        assert_eq!(
            p.direction(&p.build.layers[0], cell(7, 4)).unwrap(),
            Direction::Empty
        );
        assert!(matches!(
            p.direction(&p.build.layers[0], cell(7, 3)).unwrap(),
            Direction::Stored(_)
        ));
        // An exclusive layer empties neither an overlay nor a sheet layer
        // (`client-compute.md` section 2.2).
        let surface = ChunkKey::Surface(gx_core::key::SurfaceKey::new(4, 0, 0, 0, 0).unwrap());
        let mut a = p.build.layers[0].clone();
        assert!(p.is_empty(&a, &surface));
        a.sheet = true;
        assert!(!p.is_empty(&a, &surface));
        a.sheet = false;
        a.overlay = true;
        assert!(!p.is_empty(&a, &surface));
        // A cell key is empty for an overlay and a sheet layer, a frame key
        // is not, and a plain layer is unchanged (extended 2026-12-03).
        let frame = ChunkKey::Frame(4);
        assert!(p.is_empty(&a, &cell(7, 3)));
        assert!(!p.is_empty(&a, &frame));
        a.overlay = false;
        a.sheet = true;
        assert!(p.is_empty(&a, &cell(7, 3)));
        assert!(!p.is_empty(&a, &frame));
        assert_eq!(p.direction(&a, cell(7, 3)).unwrap(), Direction::Empty);
        a.sheet = false;
        assert!(!p.is_empty(&a, &cell(7, 3)));
        // The registry key is never empty.
        let r = p
            .build
            .layers
            .iter()
            .map(|l| p.is_empty(l, &ChunkKey::Registry));
        assert!(r.into_iter().all(|e| !e));
    }

    #[test]
    fn epoch_layers_take_the_manifest_of_their_span() {
        let mut p = Plan::new(build(), 0);
        let key = ChunkKey::Cell(gx_core::key::CellKey::new(5, 1, 0, 0, 0).unwrap());
        let layer = p.build.layers[2].clone();
        assert!(p.job(&layer, key).is_err(), "no epoch index loaded");
        p.epochs.insert([0xe0; 32], epochs());
        // Spans 0 and 1 are epoch 0, spans 2 and 3 epoch 1, span 4 none.
        for (span, manifest) in [
            (0, Some([0xa0; 32])),
            (1, Some([0xa0; 32])),
            (2, Some([0xa1; 32])),
            (3, Some([0xa1; 32])),
            (4, None),
        ] {
            let job = p.job_at(&layer, key, span).unwrap();
            assert_eq!(job.manifest, manifest, "span {span}");
            assert_eq!(
                job.address,
                gx_core::address::section_address(
                    &job.module,
                    manifest.as_ref(),
                    0,
                    60,
                    span,
                    &key
                )
            );
        }
        // The plan's time picks the span.
        p.t_utc_ms = 150_000;
        assert_eq!(p.job(&layer, key).unwrap().manifest, Some([0xa1; 32]));
    }

    #[test]
    fn corrections_name_an_object_or_gone() {
        let mut p = Plan::new(build(), 1000);
        let key = ChunkKey::Cell(gx_core::key::CellKey::new(7, 1, 0, 0, 0).unwrap());
        let layer = p.build.layers[0].clone();
        let address = p.job(&layer, key).unwrap().address;
        let a = to_hex(&address);
        let json = format!(
            r#"{{"updatedUtcMs":5,"sections":[
              {{"address":"{a}","sha256":"{h}","object":"sections/{a}.{h}"}}]}}"#,
            h = "ab".repeat(32)
        );
        p.corrections = Corrections::parse(json.as_bytes()).unwrap();
        match p.direction(&layer, key).unwrap() {
            Direction::Corrected { object, sha256, .. } => {
                assert_eq!(object, format!("sections/{a}.{}", "ab".repeat(32)));
                assert_eq!(sha256, [0xab; 32]);
            }
            other => panic!("{other:?}"),
        }
        let gone = format!(r#"{{"sections":[{{"address":"{a}","sha256":null,"object":null}}]}}"#);
        p.corrections = Corrections::parse(gone.as_bytes()).unwrap();
        assert!(matches!(
            p.direction(&layer, key).unwrap(),
            Direction::Missing(_)
        ));
    }

    #[test]
    fn storage_urls() {
        let s = Storage::new(&ClientConfig {
            storage_url: "http://s.invalid/space".into(),
            source_storage_url: "http://s.invalid/src/".into(),
        });
        let h = "00".repeat(32);
        assert_eq!(
            s.section(&h),
            format!("http://s.invalid/space/sections/{h}")
        );
        assert_eq!(
            s.blob(BlobKind::Module, &h),
            format!("http://s.invalid/space/modules/{h}")
        );
        assert_eq!(
            s.blob(BlobKind::Epochs, &h),
            format!("http://s.invalid/src/epochs/{h}")
        );
        assert_eq!(
            s.blob(BlobKind::Manifest, &h),
            format!("http://s.invalid/src/manifests/{h}")
        );
        assert_eq!(s.corrections(), "http://s.invalid/space/corrections.json");
    }
}
