//! Cell streaming: which cells to fetch, the cache of fetched cells, which
//! cells to draw, and the native fetcher that brings sections in.
//!
//! Implements the renderer's steps "asks the hub what exists near the
//! camera, streams finished sections from the CDN, receives freshly
//! computed ones from the worker, composites layers" of `space-model.md`
//! section 2, over the octree cells of section 5, with the compositing rule
//! of section 8 and `matter-format.md` section 3.5, and the selection and
//! streaming rules of `rendering.md` section 3. The hub side is the loop of
//! `client-compute.md` section 1, run by [`crate::directions`].
//!
//! # Selection (`rendering.md` 3.1)
//!
//! Every frame whose `root_extent / 8` region is in the view or within
//! `4 * root_extent` of the camera, except frames drawn as a sprite only,
//! is passed to [`gx_core::lod::select_cells_with`] with a pixel error of
//! [`PIXEL_ERROR`], the viewport height, the vertical field of view, and at
//! most [`MAX_CELLS_PER_FRAME`] cells ([`select_all`]). A cell is refined
//! only inside the view cone ([`VIEW_CONE_MARGIN`] wider than the view's
//! diagonal) and only where it is refinable: a solid or fluid cell whose
//! occupancy crosses 0.5, or a cell holding gas or plasma
//! ([`ReadyCell::refinable`]). Nothing else limits it: there is no
//! occlusion culling and no assumption about the shape of a frame's matter
//! (`rendering.md` 1.1). A frame's depth limit is the deepest of its
//! registry `max_depth` and its layers' configs
//! ([`crate::protocol::frame_system_from_registries`]).
//!
//! Each selection makes two trees of cells per frame:
//!
//! - **The target**: what the frame would be drawn with if every cell had
//!   arrived. A cell that has not arrived counts as refinable when the
//!   occupancy of its nearest arrived ancestor, at most
//!   [`AHEAD_DEPTHS`]` - 1` depths up, says the 0.5 level crosses its region
//!   with one sample of margin ([`ReadyCell::ahead`]). The target is then
//!   balanced 2:1 ([`balance_target`]): it is split until no two cells that
//!   touch across a face, an edge, or a corner differ by more than one
//!   depth.
//! - **The drawn selection**: the target, pruned from the root down, so that
//!   a cell is split only when every child has arrived and every cell
//!   around it at its own depth is split or outside the target
//!   ([`drawn_from_target`]). It is balanced by construction and holds only
//!   arrived cells, and it is the target once everything has arrived.
//!
//! # Asking ahead (`rendering.md` 3.2) and switching depth (3.3)
//!
//! Every cell of the target, leaves and the cells above them, that has not
//! arrived is wanted: on every selection the cache hands the fetcher the
//! wanted set, the largest [`MAX_IN_FLIGHT`] of those cells with each
//! one's projected size as its priority
//! ([`CellCache::take_wanted`], `client-compute.md` section 2.8), and the
//! coordinator asks and streams largest first, dropping cells the view has
//! left. Because the target reaches up to
//! [`AHEAD_DEPTHS`] depths below the arrived cells, refinement takes about
//! one round trip per three depths. The drawn selection switches a region to
//! finer cells only when everything it needs there has arrived; the coarser
//! cells draw until then.
//!
//! # When the selection runs (`rendering.md` 3.4)
//!
//! [`crate::world::World`] selects when results arrive, when a first mesh is
//! extracted, when the camera or the view changes, and otherwise every
//! [`SELECT_INTERVAL_SECONDS`] as the frames move.
//!
//! # The cache
//!
//! [`CellCache`] holds one [`CellEntry`] per cell key, in a hash map keyed
//! by cell ([`CellMap`]): every lookup the selection and the extraction
//! inputs make is constant time. A request stays `Requested` until the
//! fetcher has every layer's section; the fetcher retries on its own. Sections are decoded once on
//! their way in, off the frame thread (`rendering.md` 3.5), and composited
//! with [`gx_core::matter::composite`] into `Ready` or, when the composite
//! holds no matter, `Empty`. Sections that fail validation, or a module
//! that fails, make a cell `Gone`. Cells of no target for 60 s are evicted,
//! and past that the memory budget evicts (`crate::budget`).
//!
//! A frame that is a sprite only in the far field ([`crate::farfield`]) has
//! no cells selected. The depth-0 cell of every frame that may need a sprite
//! is pinned ([`CellCache::pin`]): fetched once like a selected cell and
//! never evicted, so the sprite's brightness is always at hand.
//!
//! # Drawing
//!
//! [`CellCache::draw_set`] draws the drawn selection. A selected cell whose
//! mesh is not extracted yet is covered by its drawable children if all of
//! them are, or else by its nearest drawable ancestor; a drawn ancestor
//! hides every drawn cell below it, so nothing is drawn twice.
//!
//! # The fetcher
//!
//! [`Fetcher`] (native) runs [`crate::directions::Coordinator`] on the
//! frame loop's thread and carries out its actions on a tokio runtime.
//! Once the origin is known ([`Fetcher::load_registry`]: the frame
//! records and epoch indexes are read by hash, and the corrections at
//! startup), the coordinator decides every key from the build
//! ([`crate::plan::Plan`], `client-compute.md` section 2.4), kept current
//! on every pump with the drawn moment, the corrections (a cached copy of a
//! listed address whose hash differs is deleted), and a newer active build
//! ([`Fetcher::switch_build`]); its reads go to the local cache, then
//! storage through the CDN, validated against the key and cached by
//! address, and a `404` is computed, as is any other failed read (the read is
//! tried again while the compute runs, `crate::directions`). Input sections are decided the same
//! way. A hub whose clock reports no origin keeps the directions loop:
//! directions through [`crate::hub::HubClient`]; `ready` sections from the
//! local cache ([`gx_worker::DiskCache`]) or the edge (`GET
//! /section/{address}?sha256={hex}`), checked against the hash the
//! directions carried (a cached copy that differs is discarded and fetched
//! again) and decoded on a blocking task; `missing` and `local` jobs on the
//! worker pool ([`gx_worker::WorkerPool`]), which hands each section over
//! decoded at once. A computed section of a shared layer then enters the
//! upload queue ([`gx_worker::UploadQueue`], `client-compute.md` sections
//! 2.5 and 2.8), kept on disk beside the cache directory
//! ([`gx_worker::queue_dir`]) so it survives restarts, capped at 1 GB with
//! the oldest dropped when full. One task on the runtime sends it: links
//! from `POST .../upload-links` in batches of up to 64 entries due now,
//! then `PUT url` with exactly the link's headers, at most four in flight
//! ([`gx_worker::MAX_UPLOADS_IN_FLIGHT`]), never on a pool thread and never
//! waiting for computes. Storage's `200` and the hub's `stored` and
//! `refused` (`400`, `403`, `409`) end an entry; anything else tries it
//! again after 2, 4, 8 seconds and so on up to 5 minutes. A `429` from the
//! links route holds the whole lane instead ([`gx_worker::LinkHold`]): no
//! links request until the hold ends, the batch back untried. Entries of a
//! build that is no longer active are dropped, and nothing is sent at a
//! compute budget of 0. Compute jobs start highest priority first, and on every new
//! wanted set the waiting ones are reprioritized and those whose key left
//! it dropped before they start. A `local` section is never offered. Uploads never delay a
//! result reaching the renderer. The frame loop hands the fetcher the
//! wanted cells and surface tiles on every selection
//! ([`Fetcher::set_wanted_cells`], [`Fetcher::set_wanted_surfaces`]).
//!
//! A layer with inputs (`client-compute.md` section 10) takes its slots and
//! frame records from the build: the records are fetched by hash before
//! the registry is asked for, and every compute job is completed from the
//! build before it is queued. The pool resolves its input sections through
//! the fetcher's input source (section 10.3, [`gx_worker::InputSource`]):
//! input jobs from the build, directions for one key, and streams, as
//! blocking calls on the runtime from pool threads, never from the frame
//! thread. Checks of such a layer resolve their inputs the same way.
//! Uploads and check reports carry `X-Inputs-Sha256` (section 10.4); a
//! `409` is counted, never retried. The
//! browser has its own fetcher with the same coordinator (`crate::web`);
//! it does not resolve layer inputs yet.

use crate::camera::Camera;
use crate::directions::Arrived;
use crate::farfield::focal_px;
use crate::farfield::{far_frames, matter_radius, mean_albedo, FarFieldCell};
use crate::light::cell_emitter;
use crate::volume::VolumeGrid;
use gx_core::emission::Emitter;
use gx_core::frames::FrameSystem;
use gx_core::key::CellKey;
use gx_core::lod::{select_cells_with, SelectionParams};
use gx_core::matter::{self, composite, Section, State};
use gx_core::registry::Frame;
use gx_core::units::{Meters, Vec3};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Seconds between two selections when nothing else asks for one: the
/// frames move and turn, and the camera with its frame.
pub const SELECT_INTERVAL_SECONDS: f64 = 0.1;

/// Largest projected cell edge, pixels, that is not refined further.
/// Justified by the screen and the budget (`rendering.md` 1.2 and 5.2):
/// at 512 a cell of 32 samples per axis draws its samples at most about 16
/// pixels apart, and a 1280 x 720 view stays within [`MAX_CELLS_PER_FRAME`]
/// cells and 2,000,000 triangles.
pub const PIXEL_ERROR: f64 = 512.0;

/// Factor on the half angle of the view cone inside which cells are
/// refined ([`select_all`]): a little wider than the view
/// (`rendering.md` 3.1), so turning slightly does not show coarse cells.
pub const VIEW_CONE_MARGIN: f64 = 1.15;

/// Most cells selected per frame: the budget's limit (`rendering.md` 5.2).
pub const MAX_CELLS_PER_FRAME: usize = 4096;

/// Percent of [`MAX_CELLS_PER_FRAME`] the balanced target of a frame aims
/// at when [`select_all`] adjusts a frame's cell budget: close to the
/// limit, with room for the target to grow a little between selections
/// without passing it.
pub const BUDGET_AIM: usize = 97;

/// Most cells requested at once: as many as the directions loop asks the
/// hub about at once, [`crate::directions::MAX_DIRECTIONS_IN_FLIGHT`]
/// batches of [`crate::protocol::MAX_DIRECTION_KEYS`] keys. Asking ahead
/// three depths at a time can need more than one batch in one round trip
/// (`rendering.md` 3.2); more than this would only wait in the directions
/// queue, where a moving camera can no longer reorder it.
pub const MAX_IN_FLIGHT: usize =
    crate::directions::MAX_DIRECTIONS_IN_FLIGHT * crate::protocol::MAX_DIRECTION_KEYS;

/// Seconds a cell may be outside every target before it is evicted.
pub const EVICT_AFTER_SECONDS: f64 = 60.0;

/// How far below a cell [`CellCache::known_empty`] and
/// [`CellCache::draw_set`] look for arrived descendants that cover it.
pub const COVER_LEVELS: u8 = 2;

/// How many depths below an arrived cell the selection predicts and asks
/// for (`rendering.md` 3.2).
pub const AHEAD_DEPTHS: u8 = 3;

/// Samples of margin around a descendant's region when predicting whether
/// the 0.5 level crosses it (`rendering.md` 3.2).
pub const AHEAD_MARGIN_SAMPLES: usize = 1;

/// The level of occupancy that is a solid or fluid surface
/// (`matter-format.md` section 3.3).
pub const SURFACE_OCCUPANCY: f64 = 0.5;

/// A fast, deterministic hasher for cell keys: the same keys hash the same
/// on every run and every machine (FxHash's multiply and rotate).
#[derive(Copy, Clone, Debug, Default)]
pub struct CellHasher(u64);

impl CellHasher {
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for CellHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

/// A hash map keyed by cell with [`CellHasher`]. Iteration order is never
/// used for anything that is drawn or sent.
pub type CellMap<V> = HashMap<CellKey, V, BuildHasherDefault<CellHasher>>;

/// A hash set of cells with [`CellHasher`].
pub type CellSet = HashSet<CellKey, BuildHasherDefault<CellHasher>>;

/// One selected cell and its projected size.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SelectedCell {
    /// The cell.
    pub key: CellKey,
    /// Projected edge in pixels, the request priority (largest first).
    pub projected_px: f64,
}

/// Which descendants of a cell, one to [`AHEAD_DEPTHS`] depths down, the
/// cell's occupancy says are refinable: the 0.5 level of its solid and
/// fluid samples crosses the descendant's region of the samples, with
/// [`AHEAD_MARGIN_SAMPLES`] of margin, or gas or plasma is there
/// (`rendering.md` 3.2). One bit per descendant: 8 at one depth down, 64 at
/// two, 512 at three.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AheadBits([u64; 10]);

impl AheadBits {
    /// Bit offset of the descendants `levels` depths down.
    fn base(levels: u8) -> usize {
        match levels {
            1 => 0,
            2 => 8,
            _ => 72,
        }
    }

    /// The bit index of descendant `(x, y, z)` (relative to the cell, each
    /// `0..2^levels`) `levels` depths down.
    fn index(levels: u8, x: u32, y: u32, z: u32) -> usize {
        let side = 1usize << levels;
        Self::base(levels) + x as usize + side * (y as usize + side * z as usize)
    }

    fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn get(&self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }

    /// No descendant is refinable.
    pub fn none() -> AheadBits {
        AheadBits([0; 10])
    }

    /// Computes the bits from a section's samples.
    pub fn of(section: &Section) -> AheadBits {
        let mut bits = AheadBits::none();
        let Some(s) = section.samples() else {
            return bits;
        };
        let n = usize::from(section.resolution());
        let flags: Vec<u8> = (0..s.len()).map(|i| sample_flags(s, n, i)).collect();
        let deepest = AHEAD_DEPTHS;
        let side = 1u32 << deepest;
        // The deepest level box by box; the coarser levels are the union of
        // their children, whose boxes with margin cover the parent's box
        // with margin.
        let mut masks = vec![0u8; (side * side * side) as usize];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let range = |c: u32| {
                        let lo = (n * c as usize) / side as usize;
                        let hi = (n * (c as usize + 1)).div_ceil(side as usize);
                        (
                            lo.saturating_sub(AHEAD_MARGIN_SAMPLES),
                            (hi + AHEAD_MARGIN_SAMPLES).min(n),
                        )
                    };
                    let (x0, x1) = range(x);
                    let (y0, y1) = range(y);
                    let (z0, z1) = range(z);
                    let mut m = 0u8;
                    'scan: for k in z0..z1 {
                        for j in y0..y1 {
                            let row = n * (j + n * k);
                            for i in x0..x1 {
                                m |= flags[row + i];
                                if crossing(m) {
                                    break 'scan;
                                }
                            }
                        }
                    }
                    masks[(x + side * (y + side * z)) as usize] = m;
                }
            }
        }
        for levels in (1..=deepest).rev() {
            let side = 1u32 << levels;
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let m = masks[(x + side * (y + side * z)) as usize];
                        if crossing(m) {
                            bits.set(Self::index(levels, x, y, z));
                        }
                    }
                }
            }
            if levels > 1 {
                let half = side / 2;
                let mut up = vec![0u8; (half * half * half) as usize];
                for z in 0..side {
                    for y in 0..side {
                        for x in 0..side {
                            up[(x / 2 + half * (y / 2 + half * (z / 2))) as usize] |=
                                masks[(x + side * (y + side * z)) as usize];
                        }
                    }
                }
                masks = up;
            }
        }
        bits
    }

    /// Whether `descendant`, 1 to [`AHEAD_DEPTHS`] depths below `cell`, is
    /// predicted refinable. `false` for any other key.
    pub fn predicts(&self, cell: &CellKey, descendant: &CellKey) -> bool {
        let Some(levels) = descendant.depth.checked_sub(cell.depth) else {
            return false;
        };
        if !(1..=AHEAD_DEPTHS).contains(&levels) || descendant.frame_id != cell.frame_id {
            return false;
        }
        let local = |d: u32, c: u32| d.checked_sub(c << levels).filter(|&l| l < (1 << levels));
        match (
            local(descendant.x, cell.x),
            local(descendant.y, cell.y),
            local(descendant.z, cell.z),
        ) {
            (Some(x), Some(y), Some(z)) => self.get(Self::index(levels, x, y, z)),
            _ => false,
        }
    }
}

/// Flag bits of sample `i` of a section of resolution `n` for
/// [`crossing`]: 1 when its surface occupancy is below 0.5, 2 when at or
/// above, 4 for gas or plasma. The surface occupancy of a solid or fluid
/// sample is its occupancy; every other sample has none.
///
/// A partly filled solid or fluid sample on a face of the section counts as
/// both sides of 0.5. Its sub-cube is cut by the boundary of its matter
/// (occupancy is the filled share of the sub-cube, `matter-format.md`
/// section 3.3), and the part of that sub-cube between the sample's center
/// and the face lies past the last sample center: the 0.5 level may cross
/// there, and the sample on the other side of the face that would show it
/// belongs to the neighbor. A fully filled or empty face sample holds no
/// boundary in its sub-cube, so nothing crosses there.
fn sample_flags(s: &gx_core::matter::Samples, n: usize, i: usize) -> u8 {
    match s.state(i) {
        State::Solid | State::Fluid => {
            let occupancy = s.occupancy(i).value();
            let (x, y, z) = (i % n, (i / n) % n, i / (n * n));
            let on_face = [x, y, z].iter().any(|&c| c == 0 || c + 1 == n);
            if on_face && occupancy < 1.0 {
                3
            } else if occupancy >= SURFACE_OCCUPANCY {
                2
            } else {
                1
            }
        }
        State::Gas | State::Plasma => 4 | 1,
        State::Vacuum => 1,
    }
}

/// A region with these [`sample_flags`] is refinable: it holds gas or
/// plasma, or surface occupancy on both sides of 0.5.
fn crossing(m: u8) -> bool {
    m & 4 != 0 || m & 3 == 3
}

/// A fetched and composited cell.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadyCell {
    /// The composite of the shown layers' sections for the cell.
    pub section: Arc<Section>,
    /// Every non-empty layer's decoded section, with its layer index, in
    /// layer order, kept so the cell can be composited again from the shown
    /// layers when the hidden set changes (`rendering.md` section 7 item
    /// 7) without fetching anything. A cell with one layer shares that
    /// section with [`ReadyCell::section`]. Empty for a cell built from a
    /// composite alone ([`ReadyCell::new`]).
    pub layers: Vec<(usize, Arc<Section>)>,
    /// The light escaping the cell's matter as one emitter, if any
    /// ([`crate::light::cell_emitter`]). Computed for depth-0 cells only,
    /// the ones that hold a frame's whole matter and so the only ones
    /// whose boundary is the frame's boundary with space; `None` for every
    /// other cell.
    pub emitter: Option<Emitter>,
    /// The cell's gas and plasma, if any, drawn as a volume
    /// ([`crate::volume`]).
    pub volume: Option<Arc<VolumeGrid>>,
    /// Mass-weighted mean albedo, for the far field
    /// ([`crate::farfield::mean_albedo`]).
    pub mean_albedo: [f64; 3],
    /// Radius of the ball of the volume its matter fills, for the far field
    /// ([`crate::farfield::matter_radius`]).
    pub radius: f64,
    /// Some sample has a density above 0. A composite can hold samples and
    /// still no matter; such a cell counts as empty for
    /// [`CellCache::known_empty`].
    pub has_matter: bool,
    /// The cell's children can show more than it does (`rendering.md`
    /// 3.1): it is a solid or fluid cell whose occupancy crosses 0.5 (some
    /// solid or fluid sample at or above 0.5 and some sample below it, or a
    /// partly filled one on a face of the cell, see [`sample_flags`]), or
    /// it holds gas or plasma. Only such cells are refined ([`select_all`]).
    pub refinable: bool,
    /// Which descendants up to [`AHEAD_DEPTHS`] down are predicted
    /// refinable, for asking ahead.
    pub ahead: AheadBits,
}

impl ReadyCell {
    /// Derives everything the renderer keeps about a composited section:
    /// its emitter, its volume, its mean albedo, whether it and its
    /// descendants are refinable. Runs off the frame thread.
    pub fn new(section: Section) -> ReadyCell {
        ReadyCell::from_section(Arc::new(section))
    }

    /// [`ReadyCell::new`] for a section already shared.
    pub fn from_section(section: Arc<Section>) -> ReadyCell {
        let volume = VolumeGrid::from_section(&section).map(Arc::new);
        let n = usize::from(section.resolution());
        let refinable = section.samples().is_some_and(|s| {
            let mut m = 0u8;
            for i in 0..s.len() {
                m |= sample_flags(s, n, i);
                if crossing(m) {
                    return true;
                }
            }
            false
        });
        ReadyCell {
            emitter: if section.key().depth == 0 {
                cell_emitter(&section)
            } else {
                None
            },
            volume,
            mean_albedo: mean_albedo(&section),
            radius: matter_radius(&section),
            has_matter: section
                .samples()
                .is_some_and(|s| (0..s.len()).any(|i| s.density(i).value() > 0.0)),
            refinable,
            ahead: AheadBits::of(&section),
            layers: Vec::new(),
            section,
        }
    }

    /// The layers this cell's composite is made of under `hidden`: its
    /// layers not in `hidden`, by index.
    pub fn shown_layers(&self, hidden: &BTreeSet<usize>) -> Vec<usize> {
        (self.layers.iter())
            .map(|(l, _)| *l)
            .filter(|l| !hidden.contains(l))
            .collect()
    }

    /// The cell composited again from its layers not in `hidden`
    /// (`rendering.md` section 7 item 7), keeping every layer. With every
    /// layer hidden it holds an empty section and no matter.
    pub fn with_hidden(&self, hidden: &BTreeSet<usize>) -> Result<ReadyCell, String> {
        let shown: Vec<&Section> = (self.layers.iter())
            .filter(|(l, _)| !hidden.contains(l))
            .map(|(_, s)| s.as_ref())
            .collect();
        let section = match shown.as_slice() {
            [] => {
                let s = &self.section;
                Arc::new(
                    Section::empty(s.key(), s.origin(), s.edge())
                        .map_err(|e| format!("code {}: {}", e.code, e.reason))?,
                )
            }
            [_] => (self.layers.iter())
                .find(|(l, _)| !hidden.contains(l))
                .map(|(_, s)| Arc::clone(s))
                .expect("one shown layer"),
            many => {
                Arc::new(composite(many).map_err(|e| format!("code {}: {}", e.code, e.reason))?)
            }
        };
        let mut cell = ReadyCell::from_section(section);
        cell.layers = self.layers.clone();
        Ok(cell)
    }

    /// The cell under a build with another layer list
    /// (`client-compute.md` section 2.3): `map[i]` is layer `i`'s index in
    /// the new build ([`crate::protocol::BuildDescription::layer_map`]).
    /// A gone layer's section is dropped and the rest composited again
    /// with every layer shown. A cell built from a composite alone is
    /// returned as it is.
    pub fn remap_layers(&self, map: &[Option<usize>]) -> Result<ReadyCell, String> {
        if self.layers.is_empty() {
            return Ok(self.clone());
        }
        let kept: Vec<(usize, Arc<Section>)> = (self.layers.iter())
            .filter_map(|(l, s)| Some((map.get(*l).copied().flatten()?, Arc::clone(s))))
            .collect();
        let mut sorted = kept;
        sorted.sort_by_key(|(l, _)| *l);
        let old = ReadyCell {
            layers: sorted,
            ..self.clone()
        };
        old.with_hidden(&BTreeSet::new())
    }

    /// Bytes held by the cell's decoded samples: its composite and every
    /// layer's section not shared with it, at [`SAMPLE_BYTES`] per sample.
    pub fn sample_bytes(&self) -> usize {
        let len = |s: &Section| s.samples().map_or(0, |v| v.len());
        let own = len(&self.section);
        let layers: usize = (self.layers.iter())
            .filter(|(_, s)| !Arc::ptr_eq(s, &self.section))
            .map(|(_, s)| len(s))
            .sum();
        (own + layers) * SAMPLE_BYTES
    }

    /// What the far field needs from the cell.
    pub fn far_field(&self) -> FarFieldCell {
        FarFieldCell {
            emitter: self.emitter,
            mean_albedo: self.mean_albedo,
            radius: self.radius,
        }
    }
}

/// Bytes one decoded sample takes in memory: density, state, temperature,
/// three albedo channels, roughness, attenuation, radiating temperature,
/// and occupancy (eight 4-byte values and one byte).
pub const SAMPLE_BYTES: usize = 37;

/// Where a cell is in its fetch.
#[derive(Clone, Debug, PartialEq)]
pub enum CellState {
    /// Known, not yet requested.
    Missing,
    /// The fetcher is resolving it: directions, streams, or a module run.
    Requested,
    /// Fetched and composited.
    Ready(Arc<ReadyCell>),
    /// No matter: every layer is empty, or the composite holds none. Draws
    /// nothing.
    Empty,
    /// Sections that fail validation, or a module that failed. Never drawn.
    Gone,
}

impl CellState {
    /// The cell has arrived: `Ready` or `Empty`.
    pub fn arrived(&self) -> bool {
        matches!(self, CellState::Ready(_) | CellState::Empty)
    }
}

/// What the cache knows of the matter in a face neighbor
/// ([`CellCache::face_neighbors`]).
#[derive(Clone, Debug, PartialEq)]
pub enum NeighborMatter<'a> {
    /// The neighbor is `Ready`.
    Ready(&'a Arc<ReadyCell>),
    /// The neighbor holds no matter ([`CellCache::known_empty`]).
    Empty,
}

/// The result of one fetch, decoded.
#[derive(Clone, Debug, PartialEq)]
pub enum FetchOutcome {
    /// Every layer's section, decoded and composited; `None` when there is
    /// no matter.
    Decoded(Option<Arc<ReadyCell>>),
    /// A section failed validation or the module failed, with the reason.
    /// Never asked for again in this session.
    Invalid(String),
}

/// Decodes and validates each layer's section for `key` (`matter-format.md`
/// section 4), then composites them ([`cell_from_sections`]). For bytes
/// nobody has decoded yet; sections that arrive through a fetcher come
/// decoded ([`cell_from_arrived`]).
pub fn decode_cell<S: AsRef<[u8]>>(
    key: &CellKey,
    sections: &[S],
    root_extent: Meters,
) -> FetchOutcome {
    let mut decoded = Vec::with_capacity(sections.len());
    for (i, bytes) in sections.iter().enumerate() {
        match timed!(CELL_DECODE, matter::decode(key, bytes.as_ref())) {
            Ok(s) => decoded.push(Arc::new(s)),
            Err(e) => {
                return FetchOutcome::Invalid(format!("section {i}: code {}: {}", e.code, e.reason))
            }
        }
    }
    let layers: Vec<usize> = (0..decoded.len()).collect();
    cell_from_sections(key, &decoded, &layers, root_extent)
}

/// The cell from every layer's arrived section: the decoded section where
/// the stream or the worker decoded it on the way in, else decoded here.
/// Each section is validated once (`rendering.md` 3.5).
/// `layers` gives each section's layer index in the build, parallel to
/// `sections`.
pub fn cell_from_arrived(
    key: &CellKey,
    sections: &[Arrived],
    layers: &[usize],
    root_extent: Meters,
) -> FetchOutcome {
    let mut decoded = Vec::with_capacity(sections.len());
    for (i, a) in sections.iter().enumerate() {
        match &a.decoded {
            Some(s) if s.key() == *key => decoded.push(s.clone()),
            Some(_) => {
                return FetchOutcome::Invalid(format!("section {i}: decoded for another key"))
            }
            None => match timed!(CELL_DECODE, matter::decode(key, &a.bytes)) {
                Ok(s) => decoded.push(Arc::new(s)),
                Err(e) => {
                    return FetchOutcome::Invalid(format!(
                        "section {i}: code {}: {}",
                        e.code, e.reason
                    ))
                }
            },
        }
    }
    cell_from_sections(key, &decoded, layers, root_extent)
}

/// Checks each decoded section's geometry against the registry's
/// `root_extent` (`matter-format.md` section 3.1) and composites them
/// (section 3.5). The sections are the non-empty layers' in the build's
/// layer order, each with its layer index in `layers` (parallel); none at
/// all is a cell without matter. The cell keeps every layer's section
/// ([`ReadyCell::layers`]).
pub fn cell_from_sections(
    key: &CellKey,
    decoded: &[Arc<Section>],
    layers: &[usize],
    root_extent: Meters,
) -> FetchOutcome {
    let g = key.geometry(root_extent);
    if let Some(i) = decoded
        .iter()
        .position(|s| s.origin() != g.origin || s.edge() != g.edge)
    {
        return FetchOutcome::Invalid(format!(
            "section {i}: cell geometry does not match the registry"
        ));
    }
    if decoded.is_empty() {
        return FetchOutcome::Decoded(None);
    }
    let kept: Vec<(usize, Arc<Section>)> = (decoded.iter().enumerate())
        .map(|(i, s)| (layers.get(i).copied().unwrap_or(i), Arc::clone(s)))
        .collect();
    let section = if let [one] = decoded {
        Arc::clone(one)
    } else {
        let refs: Vec<&Section> = decoded.iter().map(|s| s.as_ref()).collect();
        match composite(&refs) {
            Ok(c) => Arc::new(c),
            Err(e) => return FetchOutcome::Invalid(format!("code {}: {}", e.code, e.reason)),
        }
    };
    // A composite with no samples is a cell without matter, unless some
    // layer holds samples a hidden layer could stop covering.
    if section.is_empty() && kept.iter().all(|(_, s)| s.is_empty()) {
        return FetchOutcome::Decoded(None);
    }
    let mut cell = ReadyCell::from_section(section);
    cell.layers = kept;
    FetchOutcome::Decoded(Some(Arc::new(cell)))
}

/// The camera position in `frame_id`'s coordinates (relative to its
/// origin, in its axes).
pub fn camera_in_frame(system: &FrameSystem, camera: &Camera, frame_id: u64) -> Vec3 {
    let v = system.relative(camera.position, camera.frame_id, Vec3::zero(), frame_id);
    system.root_orientation(frame_id).conjugate().rotate(v)
}

/// Returns `true` when the ball around `frame_id`'s cube (all its matter is
/// inside it, [`crate::farfield::unknown_radius`]) is within
/// `4 * root_extent` of the camera or inside the view cone.
pub fn frame_in_range(system: &FrameSystem, camera: &Camera, frame_id: u64, aspect: f64) -> bool {
    let Some(frame) = system.tree().get(frame_id) else {
        return false;
    };
    let extent = frame.root_extent.value();
    // The frame's matter lies inside its cube: the ball around the cube.
    let region = crate::farfield::unknown_radius(frame);
    let rel = camera.relative(system, Vec3::zero(), frame_id);
    let d = rel.length();
    if d - region <= 4.0 * extent {
        return true;
    }
    // Camera axes: looking along -z.
    let c = camera.root_orientation(system).conjugate().rotate(rel);
    let half_y = 0.5 * camera.fov_y;
    let half_x = (half_y.tan() * aspect.max(1.0)).atan();
    let half_diag = (half_x.tan().hypot(half_y.tan())).atan();
    let off_axis = (-c.z / d).clamp(-1.0, 1.0).acos();
    off_axis <= half_diag + (region / d).min(1.0).asin()
}

/// What one selection decided ([`select_all`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    /// The drawn selection: arrived cells, balanced, in `(frame, depth, x,
    /// y, z)` order, with their projected sizes.
    pub drawn: Vec<SelectedCell>,
    /// The cells of [`Selection::drawn`], for lookups.
    pub drawn_cells: CellSet,
    /// The target's leaves, in the same order.
    pub target: Vec<SelectedCell>,
    /// Every cell of the target, leaves and the cells above them.
    pub target_cells: CellSet,
    /// The cells of the target that have not arrived and are not known to
    /// hold no matter, largest projected size first (ties in key order):
    /// what to request.
    pub needed: Vec<SelectedCell>,
}

/// Selects the cells of every frame in range ([`frame_in_range`]) that is
/// not a sprite only in the far field ([`crate::farfield::FarFrame::sprite_only`]):
/// the target and the drawn selection of the module docs. `budgets` is the
/// cell budget per frame for [`gx_core::lod::select_cells_with`]
/// (default [`MAX_CELLS_PER_FRAME`]); when balancing makes a frame's target
/// larger than [`MAX_CELLS_PER_FRAME`] it is scaled toward [`BUDGET_AIM`]
/// and the frame selected again, and while the target stays below the aim
/// it is scaled up for the next selection.
pub fn select_all(
    system: &FrameSystem,
    camera: &Camera,
    (view_width_px, view_height_px): (f64, f64),
    cache: &impl CellStates,
    budgets: &mut BTreeMap<u64, usize>,
    skip_frames: &BTreeSet<u64>,
) -> Selection {
    let aspect = view_width_px / view_height_px.max(1.0);
    let focal = focal_px(view_height_px, camera.fov_y);
    let sprites: BTreeSet<u64> = far_frames(system, camera, view_height_px, |f| {
        depth_zero_radius(cache, f)
    })
    .iter()
    .filter(|f| f.sprite_only())
    .map(|f| f.frame_id)
    .collect();
    let mut out = Selection::default();
    for frame in system.tree().frames() {
        if sprites.contains(&frame.frame_id)
            || skip_frames.contains(&frame.frame_id)
            || !frame_in_range(system, camera, frame.frame_id, aspect)
        {
            continue;
        }
        let cam = camera_in_frame(system, camera, frame.frame_id);
        // The view direction in the frame's axes, and the half angle of a
        // cone holding the whole view (its diagonal), a little wider.
        let forward = system.root_orientation(frame.frame_id).conjugate().rotate(
            camera
                .root_orientation(system)
                .rotate(Vec3::new(0.0, 0.0, -1.0)),
        );
        let half_y = 0.5 * camera.fov_y;
        let half_x = (half_y.tan() * aspect).atan();
        let cone = (half_x.tan().hypot(half_y.tan())).atan() * VIEW_CONE_MARGIN;
        let view = FrameView {
            frame,
            cam,
            forward,
            cone,
            focal,
        };
        let budget = budgets
            .get(&frame.frame_id)
            .copied()
            .unwrap_or(MAX_CELLS_PER_FRAME);
        let params = SelectionParams {
            pixel_error: PIXEL_ERROR,
            view_height_px,
            vertical_fov_rad: camera.fov_y,
            max_cells: budget,
        };
        let mut tree = target_tree(&view, &params, cache);
        let leaves = tree.leaves.len();
        // Balancing adds cells in about a fixed proportion: scale the
        // budget by how far the balanced target is from the limit, aiming
        // a little below it.
        let scaled =
            |n: usize| (budget * MAX_CELLS_PER_FRAME * BUDGET_AIM / (100 * n.max(1))).max(1);
        if leaves > MAX_CELLS_PER_FRAME && budget > 1 {
            // Over the limit: select again with the smaller budget.
            let lower = scaled(leaves).min(budget - 1);
            let params = SelectionParams {
                max_cells: lower,
                ..params
            };
            tree = target_tree(&view, &params, cache);
            budgets.insert(frame.frame_id, lower);
        } else if budget < MAX_CELLS_PER_FRAME
            && leaves * 100 < MAX_CELLS_PER_FRAME * BUDGET_AIM - MAX_CELLS_PER_FRAME
        {
            // More than a point below the aim: raise the budget for next
            // time.
            budgets.insert(
                frame.frame_id,
                scaled(leaves).clamp(budget + 1, MAX_CELLS_PER_FRAME),
            );
        }
        let drawn = drawn_from_target(&tree, cache);
        out.drawn_cells.extend(drawn.iter().copied());
        for key in drawn {
            out.drawn.push(view.selected(key));
        }
        let mut leaves: Vec<CellKey> = tree.leaves.iter().copied().collect();
        leaves.sort_unstable_by_key(|k| (k.depth, k.x, k.y, k.z));
        out.target
            .extend(leaves.into_iter().map(|k| view.selected(k)));
        out.needed.extend(
            needed_cells(&tree, cache)
                .into_iter()
                .map(|k| view.selected(k)),
        );
        out.target_cells.extend(tree.leaves);
        out.target_cells.extend(tree.internal);
    }
    out.needed.sort_by(|a, b| {
        b.projected_px
            .total_cmp(&a.projected_px)
            .then(a.key.cmp(&b.key))
    });
    out
}

/// Whether the selection's geometry asks to refine `key` for this camera
/// and view: its frame is in range and not a sprite only, the cell is
/// inside the view cone, larger on screen than [`PIXEL_ERROR`], and above
/// its frame's depth limit. Together with [`ReadyCell::refinable`] this is
/// the whole of the selection rule (`rendering.md` 3.1); tests use it to
/// show that nothing else holds a cell back.
pub fn wants_refinement(
    system: &FrameSystem,
    camera: &Camera,
    (view_width_px, view_height_px): (f64, f64),
    cache: &impl CellStates,
    key: &CellKey,
) -> bool {
    let aspect = view_width_px / view_height_px.max(1.0);
    let Some(frame) = system.tree().get(key.frame_id) else {
        return false;
    };
    let sprite = far_frames(system, camera, view_height_px, |f| {
        depth_zero_radius(cache, f)
    })
    .iter()
    .any(|f| f.frame_id == key.frame_id && f.sprite_only());
    if sprite || !frame_in_range(system, camera, key.frame_id, aspect) {
        return false;
    }
    let forward = system.root_orientation(frame.frame_id).conjugate().rotate(
        camera
            .root_orientation(system)
            .rotate(Vec3::new(0.0, 0.0, -1.0)),
    );
    let half_y = 0.5 * camera.fov_y;
    let half_x = (half_y.tan() * aspect).atan();
    let view = FrameView {
        frame,
        cam: camera_in_frame(system, camera, frame.frame_id),
        forward,
        cone: (half_x.tan().hypot(half_y.tan())).atan() * VIEW_CONE_MARGIN,
        focal: focal_px(view_height_px, camera.fov_y),
    };
    key.depth < frame.max_depth
        && view.in_view(*key)
        && view.selected(*key).projected_px > PIXEL_ERROR
}

/// One frame as the selection sees it.
struct FrameView<'a> {
    frame: &'a Frame,
    /// The camera in the frame's coordinates.
    cam: Vec3,
    /// The view direction in the frame's axes.
    forward: Vec3,
    /// Half angle of the view cone, radians.
    cone: f64,
    /// Focal length, pixels.
    focal: f64,
}

impl FrameView<'_> {
    /// Inside the view cone, or holding the camera.
    fn in_view(&self, key: CellKey) -> bool {
        let g = key.geometry(self.frame.root_extent);
        let half = 0.5 * g.edge.value();
        let center = g.origin + Vec3::new(half, half, half);
        let to = center - self.cam;
        let d = to.length();
        let radius = half * 3.0f64.sqrt();
        if d <= radius {
            return true;
        }
        let angle = (to.dot(self.forward) / d).clamp(-1.0, 1.0).acos();
        angle <= self.cone + (radius / d).asin()
    }

    /// The cell with its projected edge, pixels.
    fn selected(&self, key: CellKey) -> SelectedCell {
        let g = key.geometry(self.frame.root_extent);
        let e = g.edge.value();
        let gap = |c: f64, o: f64| (o - c).max(c - (o + e)).max(0.0);
        let d = Vec3::new(
            gap(self.cam.x, g.origin.x),
            gap(self.cam.y, g.origin.y),
            gap(self.cam.z, g.origin.z),
        )
        .length();
        SelectedCell {
            key,
            projected_px: e / d.max(e) * self.focal,
        }
    }
}

/// A tree of cells: its leaves and the cells above them (split).
#[derive(Clone, Debug, Default)]
pub struct CellTree {
    /// The leaves.
    pub leaves: CellSet,
    /// Every strict ancestor of a leaf.
    pub internal: CellSet,
}

impl CellTree {
    /// The tree whose leaves are `leaves`.
    pub fn from_leaves(leaves: impl IntoIterator<Item = CellKey>) -> CellTree {
        let leaves: CellSet = leaves.into_iter().collect();
        let mut internal = CellSet::default();
        for k in &leaves {
            let mut up = k.parent();
            while let Some(p) = up {
                if !internal.insert(p) {
                    break;
                }
                up = p.parent();
            }
        }
        CellTree { leaves, internal }
    }

    /// `key` is a leaf or above one.
    pub fn contains(&self, key: &CellKey) -> bool {
        self.leaves.contains(key) || self.internal.contains(key)
    }
}

/// The balanced target of one frame (module docs).
fn target_tree(
    view: &FrameView<'_>,
    params: &SelectionParams,
    cache: &impl CellStates,
) -> CellTree {
    let refine = |key: CellKey| view.in_view(key) && cache.refinable_or_predicted(&key);
    let cells = select_cells_with(view.frame, view.cam, params, refine).cells;
    let mut tree = CellTree::from_leaves(cells);
    balance_target(&mut tree);
    tree
}

/// The offsets of the 26 cells around a cell: every `(dx, dy, dz)` in
/// `{-1, 0, 1}^3` but zero, in ascending order of `dz`, then `dy`, then
/// `dx`.
pub const AROUND: [[i8; 3]; 26] = {
    let mut out = [[0i8; 3]; 26];
    let mut i = 0;
    let mut dz = -1i8;
    while dz <= 1 {
        let mut dy = -1i8;
        while dy <= 1 {
            let mut dx = -1i8;
            while dx <= 1 {
                if !(dx == 0 && dy == 0 && dz == 0) {
                    out[i] = [dx, dy, dz];
                    i += 1;
                }
                dx += 1;
            }
            dy += 1;
        }
        dz += 1;
    }
    out
};

/// The parents of the 26 cells around `key` at its depth, other than its
/// own parent: at most 7 distinct cells, the corner of the 27 cells around
/// the parent that `key` sits in. A cell around `key` across the low side
/// of an axis has the parent's low neighbor as its parent when `key` is the
/// low child along that axis, and the parent itself otherwise; the high
/// side the same way. `None` past the root cube, and for a depth-0 key.
pub fn around_parents(key: &CellKey) -> [Option<CellKey>; 7] {
    let Some(parent) = key.parent() else {
        return [None; 7];
    };
    let step = |c: u32| if c & 1 == 1 { 1i8 } else { -1i8 };
    let s = [step(key.x), step(key.y), step(key.z)];
    core::array::from_fn(|i| {
        let bits = i + 1;
        let o = core::array::from_fn(|a| if bits >> a & 1 == 1 { s[a] } else { 0 });
        offset_key(&parent, o)
    })
}

/// Splits `tree` until it is balanced 2:1: no two leaves that touch across
/// a face, an edge, or a corner differ by more than one depth. A tree is
/// balanced exactly when, for every split cell, the 26 cells around it at
/// its own depth are cells of the tree (their parents are split), or lie
/// where the tree has no cell (outside the root cube, or a child the
/// selection culled by distance).
///
/// One pass over the split cells, deepest first: where a cell around a
/// split cell lies inside a coarser leaf, that leaf is split down to it.
/// What a split adds is shallower than the cell being checked, so it is
/// checked later in the same pass; nothing is checked twice. Splitting
/// never needs anything loaded: the target is what would be drawn if every
/// cell had arrived. The result is the smallest balanced tree holding
/// `tree`, whatever the order of the cells within one depth.
pub fn balance_target(tree: &mut CellTree) {
    let mut buckets: Vec<Vec<CellKey>> = vec![Vec::new(); 32];
    for k in &tree.internal {
        buckets[usize::from(k.depth)].push(*k);
    }
    for depth in (1..32usize).rev() {
        let mut i = 0;
        while i < buckets[depth].len() {
            let n = buckets[depth][i];
            i += 1;
            for p in around_parents(&n).into_iter().flatten() {
                if tree.internal.contains(&p) {
                    continue;
                }
                // The leaf holding `p`, at or above it; none means the
                // region is not in the tree.
                let mut leaf = Some(p);
                while let Some(a) = leaf {
                    if tree.leaves.contains(&a) {
                        break;
                    }
                    if tree.internal.contains(&a) {
                        leaf = None;
                        break;
                    }
                    leaf = a.parent();
                }
                let Some(mut a) = leaf else {
                    continue;
                };
                // Split from that leaf down to `p`.
                loop {
                    tree.leaves.remove(&a);
                    tree.internal.insert(a);
                    buckets[usize::from(a.depth)].push(a);
                    let Some(children) = a.children() else {
                        break;
                    };
                    tree.leaves.extend(children);
                    if a == p {
                        break;
                    }
                    let shift = p.depth - a.depth - 1;
                    match children
                        .into_iter()
                        .find(|c| (p.x >> shift, p.y >> shift, p.z >> shift) == (c.x, c.y, c.z))
                    {
                        Some(c) => a = c,
                        None => break,
                    }
                }
            }
        }
    }
}

/// The drawn selection from a balanced target (module docs): from the root
/// down, a split cell of the target stays split when every child has
/// arrived (or is known to hold no matter) and every cell around it at its
/// depth is split here too, or lies where the target has no cell. Returns
/// the leaves in `(depth, x, y, z)` order.
pub fn drawn_from_target(tree: &CellTree, cache: &impl CellStates) -> Vec<CellKey> {
    // Shallowest first: a cell is decided after its parent and after the
    // parents of the cells around it.
    let internal: Vec<CellKey> = by_depth(tree.internal.iter()).concat();
    // Split cells, with whether they or an ancestor hold no matter.
    let mut split: CellMap<bool> = CellMap::default();
    for n in &internal {
        let parent_empty = match n.parent() {
            Some(p) => match split.get(&p) {
                Some(&e) => e,
                None => continue,
            },
            None => false,
        };
        let empty = parent_empty || cache.holds_no_matter(n);
        let Some(children) = n.children() else {
            continue;
        };
        let arrived = empty
            || children
                .iter()
                .all(|c| !tree.contains(c) || cache.arrived_or_empty(c));
        if !arrived {
            continue;
        }
        let balanced = around_parents(n)
            .into_iter()
            .flatten()
            .all(|p| split.contains_key(&p) || !tree.internal.contains(&p));
        if balanced {
            split.insert(*n, empty);
        }
    }
    let mut out: Vec<CellKey> = Vec::new();
    match internal.first() {
        Some(root) if root.depth == 0 && split.contains_key(root) => {}
        _ => {
            // Nothing split: the root alone, if the target has one.
            out.extend(
                tree.leaves
                    .iter()
                    .chain(tree.internal.iter())
                    .filter(|k| k.depth == 0),
            );
            return out;
        }
    }
    for n in &internal {
        if !split.contains_key(n) {
            continue;
        }
        for c in n.children().into_iter().flatten() {
            if tree.contains(&c) && !split.contains_key(&c) {
                out.push(c);
            }
        }
    }
    out.sort_unstable_by_key(|k| (k.depth, k.x, k.y, k.z));
    out
}

/// The cells of `tree` that have not arrived and are not known to hold no
/// matter, shallowest first. A cell under one that holds no matter is known
/// to hold none. Every cell's parent is in the tree, so one pass from the
/// root down, depth by depth, knows each parent's answer before its
/// children's.
fn needed_cells(tree: &CellTree, cache: &impl CellStates) -> Vec<CellKey> {
    let mut empty: CellSet = CellSet::default();
    let mut out = Vec::new();
    for bucket in by_depth(tree.internal.iter().chain(tree.leaves.iter())) {
        for k in bucket {
            let under_empty = k.parent().is_some_and(|p| empty.contains(&p));
            if under_empty || cache.holds_no_matter(&k) {
                empty.insert(k);
                continue;
            }
            if !matches!(
                cache.cell_state(&k),
                Some(CellState::Ready(_) | CellState::Empty | CellState::Gone)
            ) {
                out.push(k);
            }
        }
    }
    out
}

/// `keys` grouped by depth, shallowest first, each group in no particular
/// order.
fn by_depth<'a>(keys: impl Iterator<Item = &'a CellKey>) -> Vec<Vec<CellKey>> {
    let mut buckets: Vec<Vec<CellKey>> = Vec::new();
    for k in keys {
        let d = usize::from(k.depth);
        if buckets.len() <= d {
            buckets.resize_with(d + 1, Vec::new);
        }
        buckets[d].push(*k);
    }
    buckets
}

/// The matter radius of `frame_id` from its depth-0 cell in `cache`, once
/// it has arrived ([`crate::farfield::matter_radius`]).
pub fn depth_zero_radius(cache: &impl CellStates, frame_id: u64) -> Option<f64> {
    match cache.cell_state(&crate::farfield::depth_zero_key(frame_id)) {
        Some(CellState::Ready(c)) => Some(c.radius),
        _ => None,
    }
}

/// What the selection reads of the cells: their fetch states. The cache
/// ([`CellCache`]) provides it on the frame thread, and the selection's own
/// copy of the states ([`CellMap`] of [`CellState`]) where the selection
/// runs on its own thread ([`crate::world`]).
pub trait CellStates {
    /// The state of `key`, `None` if it is not known.
    fn cell_state(&self, key: &CellKey) -> Option<&CellState>;

    /// Returns `true` when `key` may be refined in the target: it is
    /// `Ready` and refinable ([`ReadyCell::refinable`]), or it has not
    /// arrived and its nearest arrived ancestor, at most
    /// [`AHEAD_DEPTHS`]` - 1` depths up, predicts it refinable
    /// ([`ReadyCell::ahead`]).
    fn refinable_or_predicted(&self, key: &CellKey) -> bool {
        match self.cell_state(key) {
            Some(CellState::Ready(c)) => return c.refinable,
            Some(CellState::Empty | CellState::Gone) => return false,
            _ => {}
        }
        let mut up = *key;
        for _ in 1..AHEAD_DEPTHS {
            let Some(a) = up.parent() else {
                return false;
            };
            match self.cell_state(&a) {
                Some(CellState::Ready(c)) => return c.ahead.predicts(&a, key),
                Some(CellState::Empty | CellState::Gone) => return false,
                _ => up = a,
            }
        }
        false
    }

    /// Returns `true` when `key` has arrived (`Ready` or `Empty`).
    fn arrived_or_empty(&self, key: &CellKey) -> bool {
        self.cell_state(key).is_some_and(CellState::arrived)
    }

    /// `key` itself is fetched and holds no matter.
    fn holds_no_matter(&self, key: &CellKey) -> bool {
        match self.cell_state(key) {
            Some(CellState::Empty) => true,
            Some(CellState::Ready(cell)) => !cell.has_matter,
            _ => false,
        }
    }
}

impl CellStates for CellCache {
    fn cell_state(&self, key: &CellKey) -> Option<&CellState> {
        self.state(key)
    }
}

impl CellStates for CellMap<CellState> {
    fn cell_state(&self, key: &CellKey) -> Option<&CellState> {
        self.get(key)
    }
}

/// One cache entry.
#[derive(Clone, Debug, PartialEq)]
pub struct CellEntry {
    /// Fetch state.
    pub state: CellState,
    /// Kept for the far field: requested like a selected cell, never
    /// evicted.
    pub pinned: bool,
    /// Session time the cell was last in a target or drawn, seconds.
    pub last_used: f64,
    /// Session time of the latest request, seconds.
    pub requested_at: f64,
}

impl CellEntry {
    fn new(now: f64) -> CellEntry {
        CellEntry {
            state: CellState::Missing,
            pinned: false,
            last_used: now,
            requested_at: f64::NEG_INFINITY,
        }
    }
}

/// Counts for the overlay.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheCounts {
    /// Cells in the latest drawn selection.
    pub selected: usize,
    /// Selected cells that are `Ready` or `Empty`.
    pub ready: usize,
    /// Cells of the target not arrived yet: requested, or waiting for room
    /// to be requested.
    pub pending: usize,
    /// Requests in flight.
    pub in_flight: usize,
    /// Pinned cells (see [`CellCache::pin`]).
    pub pinned: usize,
    /// Every cell in the cache.
    pub cached: usize,
}

/// The cell cache: one entry per key, the latest selection, and what it
/// needs.
#[derive(Clone, Debug, Default)]
pub struct CellCache {
    entries: CellMap<CellEntry>,
    selection: Vec<SelectedCell>,
    selection_cells: CellSet,
    target: Vec<SelectedCell>,
    target_cells: CellSet,
    needed: Vec<SelectedCell>,
    in_flight: usize,
    pinned: BTreeSet<CellKey>,
    requested_ahead: u64,
    /// A selection or a pin changed what is wanted since
    /// [`CellCache::take_wanted`] last ran.
    wanted_changed: bool,
    /// Over the memory budget: cells asked ahead (whose parent has not
    /// arrived, [`AHEAD_DEPTHS`]) are not requested (`crate::budget`).
    hold_ahead: bool,
    /// Cells with an answer that are asked for again while they stay
    /// drawn: every one held when the build's layer list changed
    /// ([`CellCache::refresh_all`]).
    refresh: CellSet,
}

impl CellCache {
    /// An empty cache.
    pub fn new() -> CellCache {
        CellCache::default()
    }

    /// The entry for a key.
    pub fn entry(&self, key: &CellKey) -> Option<&CellEntry> {
        self.entries.get(key)
    }

    /// The state of a key, `None` if it is not cached.
    pub fn state(&self, key: &CellKey) -> Option<&CellState> {
        self.entries.get(key).map(|e| &e.state)
    }

    /// Every entry, in no particular order.
    pub fn entries(&self) -> impl Iterator<Item = (&CellKey, &CellEntry)> {
        self.entries.iter()
    }

    /// What the cache knows of the cells across the six faces of `key` at
    /// the same depth, in the order of [`crate::extract::face_index`]
    /// (`-x, +x, -y, +y, -z, +z`): the `Ready` ones and the ones known to
    /// hold no matter ([`CellCache::known_empty`]). A face at the edge of
    /// the root cube, or whose neighbor is neither, is `None`. Extraction
    /// pads with these ([`crate::extract`]).
    pub fn face_neighbors(&self, key: &CellKey) -> [Option<(CellKey, NeighborMatter<'_>)>; 6] {
        face_neighbor_keys(key).map(|k| self.neighbor_at(k?))
    }

    /// The cells across the 12 edges and 8 corners of `key`, in the order
    /// of [`diagonal_offsets`], found the same way as
    /// [`CellCache::face_neighbors`].
    pub fn diagonal_neighbors(&self, key: &CellKey) -> Vec<Option<(CellKey, NeighborMatter<'_>)>> {
        diagonal_offsets()
            .iter()
            .map(|&o| self.neighbor_at(offset_key(key, o)?))
            .collect()
    }

    /// What is known of cell `k` for padding: `Ready`, known empty, or the
    /// nearest `Ready` coarser cell holding it.
    fn neighbor_at(&self, k: CellKey) -> Option<(CellKey, NeighborMatter<'_>)> {
        match self.state(&k) {
            Some(CellState::Ready(cell)) => Some((k, NeighborMatter::Ready(cell))),
            _ if self.known_empty(&k) => Some((k, NeighborMatter::Empty)),
            _ => {
                // The nearest loaded coarser cell holding the region across
                // the face: extraction reads it at the grid points'
                // positions, so a depth transition joins.
                let mut up = k.parent();
                while let Some(a) = up {
                    if let Some(CellState::Ready(cell)) = self.state(&a) {
                        return Some((a, NeighborMatter::Ready(cell)));
                    }
                    up = a.parent();
                }
                None
            }
        }
    }

    /// Returns `true` when `key` is `Ready` and its children can show more
    /// than it does ([`ReadyCell::refinable`]).
    pub fn refinable(&self, key: &CellKey) -> bool {
        matches!(self.state(key), Some(CellState::Ready(c)) if c.refinable)
    }

    /// Returns `true` when `key` has arrived (`Ready` or `Empty`) or is
    /// known to hold no matter: the selection can stand on it.
    pub fn loaded(&self, key: &CellKey) -> bool {
        self.arrived_or_empty(key) || self.empty_above(key)
    }

    /// Returns `true` when the cache knows that `key` holds no matter: it
    /// holds none itself (`Empty`, or `Ready` without a sample of density
    /// above 0), an ancestor holds none, or its descendants down to
    /// [`COVER_LEVELS`] levels below hold none, covering it. The cell itself
    /// need not be cached: the selection may hold its region at another
    /// depth.
    pub fn known_empty(&self, key: &CellKey) -> bool {
        self.empty_above(key) || self.empty_below(key, COVER_LEVELS)
    }

    /// `key` or one of its ancestors is fetched and holds no matter.
    pub fn empty_above(&self, key: &CellKey) -> bool {
        let mut up = Some(*key);
        while let Some(k) = up {
            if self.holds_no_matter(&k) {
                return true;
            }
            up = k.parent();
        }
        false
    }

    /// `key` holds no matter, or every child holds none, recursively within
    /// `levels`.
    fn empty_below(&self, key: &CellKey, levels: u8) -> bool {
        if self.holds_no_matter(key) {
            return true;
        }
        if levels == 0 {
            return false;
        }
        match key.children() {
            Some(children) => children.iter().all(|c| self.empty_below(c, levels - 1)),
            None => false,
        }
    }

    /// The latest drawn selection.
    pub fn selection(&self) -> &[SelectedCell] {
        &self.selection
    }

    /// The latest target's leaves.
    pub fn target(&self) -> &[SelectedCell] {
        &self.target
    }

    /// Every cell of the latest target, leaves and the cells above them.
    pub fn target_cells(&self) -> &CellSet {
        &self.target_cells
    }

    /// The latest drawn selection is the target: every cell the target
    /// needs has arrived and the drawn selection has switched to it.
    pub fn at_target(&self) -> bool {
        self.selection.len() == self.target.len()
            && self
                .selection
                .iter()
                .zip(&self.target)
                .all(|(a, b)| a.key == b.key)
    }

    /// Cells of the target that have not arrived: requested, or waiting
    /// for room.
    pub fn outstanding(&self) -> usize {
        self.needed
            .iter()
            .filter(
                |c| !matches!(self.state(&c.key), Some(s) if s.arrived() || *s == CellState::Gone),
            )
            .count()
    }

    /// Cells requested before their parent had arrived, this session: what
    /// asking ahead requested (`rendering.md` 3.2).
    pub fn requested_ahead(&self) -> u64 {
        self.requested_ahead
    }

    /// Replaces the selection with `selection` (see [`select_all`]).
    pub fn set_selection(&mut self, selection: Selection) {
        self.selection = selection.drawn;
        self.selection_cells = selection.drawn_cells;
        self.target = selection.target;
        self.target_cells = selection.target_cells;
        self.needed = selection.needed;
        self.wanted_changed = true;
    }

    /// Replaces the selection with these cells as both the drawn selection
    /// and the target, all of them needed: for tests and tools that pick
    /// cells by hand.
    pub fn set_cells(&mut self, cells: Vec<SelectedCell>) {
        let mut needed = cells.clone();
        needed.sort_by(|a, b| {
            b.projected_px
                .total_cmp(&a.projected_px)
                .then(a.key.cmp(&b.key))
        });
        let tree = CellTree::from_leaves(cells.iter().map(|c| c.key));
        self.set_selection(Selection {
            drawn_cells: cells.iter().map(|c| c.key).collect(),
            drawn: cells.clone(),
            target: cells,
            target_cells: tree.leaves.into_iter().chain(tree.internal).collect(),
            needed,
        });
    }

    /// Pins a cell: it is requested like a selected cell (if it is not
    /// cached yet) and never evicted. Returns `true` if it was not pinned
    /// before.
    pub fn pin(&mut self, key: CellKey, now: f64) -> bool {
        let e = self
            .entries
            .entry(key)
            .or_insert_with(|| CellEntry::new(now));
        self.pinned.insert(key);
        self.wanted_changed = true;
        !std::mem::replace(&mut e.pinned, true)
    }

    /// The pinned cells, in key order.
    pub fn pinned(&self) -> impl Iterator<Item = &CellKey> {
        self.pinned.iter()
    }

    /// Picks the next requests: the target's cells that have not arrived,
    /// largest projected size first (ties in key order), then pinned cells
    /// not yet fetched, up to [`MAX_IN_FLIGHT`] in flight. Marks them
    /// `Requested`.
    pub fn take_requests(&mut self, now: f64) -> Vec<CellKey> {
        let mut room = MAX_IN_FLIGHT.saturating_sub(self.in_flight);
        let mut out = Vec::new();
        if room == 0 {
            return out;
        }
        let candidates: Vec<CellKey> = self
            .needed
            .iter()
            .map(|c| c.key)
            .chain(self.pinned.iter().copied())
            .collect();
        for k in candidates {
            if room == 0 {
                break;
            }
            let ahead = k
                .parent()
                .is_some_and(|p| !self.state(&p).is_some_and(CellState::arrived));
            if ahead && self.hold_ahead && !self.pinned.contains(&k) {
                continue;
            }
            let e = self.entries.entry(k).or_insert_with(|| CellEntry::new(now));
            if e.state != CellState::Missing {
                continue;
            }
            e.state = CellState::Requested;
            e.requested_at = now;
            e.last_used = now;
            self.in_flight += 1;
            room -= 1;
            if ahead {
                self.requested_ahead += 1;
            }
            out.push(k);
        }
        out
    }

    /// The wanted set (`client-compute.md` section 2.8), once per new
    /// selection or pin: the needed cells of the target that have not
    /// arrived, largest projected size first with it as priority, then
    /// pinned cells not yet fetched at
    /// [`crate::directions::REQUESTED_PRIORITY`], at most [`MAX_IN_FLIGHT`]
    /// of them. The cap keeps a selection from asking for more than one
    /// round trip brings in, which the per-frame budget of [`select_all`]
    /// adapts to (`tests/budget.rs`); the rest is wanted by a later
    /// selection once these have arrived. Marks
    /// them `Requested`; a cell requested before and left out now goes
    /// back to `Missing`, since the fetcher drops it. `None` when nothing
    /// changed since the last call.
    pub fn take_wanted(&mut self, now: f64) -> Option<Vec<(CellKey, f64)>> {
        if !std::mem::take(&mut self.wanted_changed) {
            return None;
        }
        let mut out: Vec<(CellKey, f64)> = Vec::new();
        let mut seen = CellSet::default();
        let refresh = &self.refresh;
        let candidates: Vec<(CellKey, f64)> = self
            .needed
            .iter()
            .chain(self.target.iter().filter(|c| refresh.contains(&c.key)))
            .map(|c| (c.key, c.projected_px))
            .chain(
                self.pinned
                    .iter()
                    .map(|k| (*k, crate::directions::REQUESTED_PRIORITY)),
            )
            .collect();
        for (k, p) in candidates {
            if out.len() >= MAX_IN_FLIGHT {
                break;
            }
            if !seen.insert(k) {
                continue;
            }
            let ahead = k
                .parent()
                .is_some_and(|p| !self.state(&p).is_some_and(CellState::arrived));
            if ahead && self.hold_ahead && !self.pinned.contains(&k) {
                continue;
            }
            let e = self.entries.entry(k).or_insert_with(|| CellEntry::new(now));
            match e.state {
                CellState::Missing => {
                    e.state = CellState::Requested;
                    e.requested_at = now;
                    self.in_flight += 1;
                    if ahead {
                        self.requested_ahead += 1;
                    }
                }
                CellState::Requested => {}
                _ if self.refresh.contains(&k) => {}
                _ => continue,
            }
            e.last_used = now;
            out.push((k, p));
        }
        let mut dropped = 0;
        for (k, e) in self.entries.iter_mut() {
            if e.state == CellState::Requested && !seen.contains(k) {
                e.state = CellState::Missing;
                dropped += 1;
            }
        }
        self.in_flight = self.in_flight.saturating_sub(dropped);
        Some(out)
    }

    /// Asks again for every cell with an answer, each drawn as it is
    /// until its new answer arrives: the build's layer list changed
    /// (`client-compute.md` section 2.3).
    pub fn refresh_all(&mut self) {
        self.refresh = (self.entries.iter())
            .filter(|(_, e)| !matches!(e.state, CellState::Missing | CellState::Requested))
            .map(|(k, _)| *k)
            .collect();
        self.wanted_changed = true;
    }

    /// Cells asked for again and still drawn from the old build
    /// ([`CellCache::refresh_all`]) that the latest target or a pin holds.
    pub fn refreshing(&self) -> usize {
        (self.target.iter().map(|c| &c.key))
            .chain(self.pinned.iter())
            .filter(|k| self.refresh.contains(k))
            .count()
    }

    /// Applies the result of a request for `key`.
    pub fn complete(&mut self, key: CellKey, outcome: FetchOutcome, now: f64) {
        self.refresh.remove(&key);
        let e = self
            .entries
            .entry(key)
            .or_insert_with(|| CellEntry::new(now));
        if e.state == CellState::Requested {
            self.in_flight = self.in_flight.saturating_sub(1);
        }
        e.state = match outcome {
            FetchOutcome::Decoded(Some(cell)) => CellState::Ready(cell),
            FetchOutcome::Decoded(None) => CellState::Empty,
            FetchOutcome::Invalid(reason) => {
                tracing::warn!(key = %key, "cell is invalid: {reason}");
                CellState::Gone
            }
        };
        e.last_used = now;
    }

    /// Puts `cell` in place of `key`'s `Ready` cell, composited again
    /// from its shown layers (`rendering.md` section 7 item 7). Does
    /// nothing when `key` is not `Ready`.
    pub fn replace_ready(&mut self, key: &CellKey, cell: Arc<ReadyCell>) {
        if let Some(e) = self.entries.get_mut(key) {
            if matches!(e.state, CellState::Ready(_)) {
                e.state = CellState::Ready(cell);
            }
        }
    }

    /// The `Ready` cells, in key order.
    pub fn ready_cells(&self) -> impl Iterator<Item = (&CellKey, &Arc<ReadyCell>)> {
        self.entries.iter().filter_map(|(k, e)| match &e.state {
            CellState::Ready(c) => Some((k, c)),
            _ => None,
        })
    }

    /// Bytes held by the cached cells' decoded samples
    /// ([`ReadyCell::sample_bytes`]).
    pub fn sample_bytes(&self) -> usize {
        self.ready_cells().map(|(_, c)| c.sample_bytes()).sum()
    }

    /// Bytes held by the cached cells' composites alone, at
    /// [`SAMPLE_BYTES`] per sample: what the cache held before cells kept
    /// their layers' sections.
    pub fn composite_bytes(&self) -> usize {
        let len = |c: &ReadyCell| c.section.samples().map_or(0, |v| v.len());
        self.ready_cells().map(|(_, c)| len(c)).sum::<usize>() * SAMPLE_BYTES
    }

    /// Marks cells as used now (drawn as stand-ins), so eviction keeps them.
    pub fn touch(&mut self, keys: &[CellKey], now: f64) {
        for k in keys {
            if let Some(e) = self.entries.get_mut(k) {
                e.last_used = now;
            }
        }
    }

    /// Evicts cells not used for [`EVICT_AFTER_SECONDS`]; the memory
    /// budget then evicts more ([`CellCache::eviction_candidates`],
    /// `crate::budget`). Cells of the latest target (which holds the drawn
    /// selection and every ancestor of it), pinned cells, and requests in
    /// flight are never evicted and count as used now. Returns the evicted
    /// keys in key order.
    pub fn evict(&mut self, now: f64) -> Vec<CellKey> {
        self.touch_target(now);
        let mut gone: Vec<CellKey> = self
            .entries
            .iter()
            .filter(|(k, e)| !self.keeps(k, e) && now - e.last_used >= EVICT_AFTER_SECONDS)
            .map(|(k, _)| *k)
            .collect();
        gone.sort();
        for k in &gone {
            self.entries.remove(k);
            self.refresh.remove(k);
        }
        gone
    }

    /// Marks the target's and the selection's cells used at `now`.
    fn touch_target(&mut self, now: f64) {
        for k in self
            .target_cells
            .iter()
            .chain(self.selection.iter().map(|s| &s.key))
        {
            if let Some(e) = self.entries.get_mut(k) {
                e.last_used = now;
            }
        }
    }

    /// Whether eviction never drops `k`: pinned, in flight, or in the
    /// latest target.
    fn keeps(&self, k: &CellKey, e: &CellEntry) -> bool {
        e.pinned || e.state == CellState::Requested || self.target_cells.contains(k)
    }

    /// Whether `k` is in the latest target (the drawn selection and every
    /// ancestor of it).
    pub fn in_target(&self, k: &CellKey) -> bool {
        self.target_cells.contains(k)
    }

    /// Holds asking ahead while `hold` is `true`: the memory budget is
    /// exceeded (`crate::budget`).
    pub fn set_hold_ahead(&mut self, hold: bool) {
        self.hold_ahead = hold;
    }

    /// Bytes the cache counts against the memory budget
    /// (`crate::budget`): each entry, and each ready cell's decoded
    /// sections.
    pub fn held_bytes(&self) -> u64 {
        self.entries.values().map(entry_bytes).sum()
    }

    /// The cells eviction over the budget may drop (`crate::budget`):
    /// every entry not pinned, not in flight, and not in the latest
    /// target, with its last use, depth, and bytes.
    pub fn eviction_candidates(&self) -> Vec<crate::budget::Candidate<CellKey>> {
        self.entries
            .iter()
            .filter(|(k, e)| !self.keeps(k, e))
            .map(|(k, e)| crate::budget::Candidate {
                last_used: e.last_used,
                level: k.depth,
                key: *k,
                bytes: entry_bytes(e),
            })
            .collect()
    }

    /// Drops `keys` from the cache (eviction over the budget).
    pub fn drop_cells(&mut self, keys: &[CellKey]) {
        for k in keys {
            self.entries.remove(k);
        }
    }

    /// Counts for the overlay.
    pub fn counts(&self) -> CacheCounts {
        CacheCounts {
            selected: self.selection.len(),
            ready: self
                .selection
                .iter()
                .filter(|s| self.loaded(&s.key))
                .count(),
            pending: self.outstanding(),
            in_flight: self.in_flight,
            pinned: self.pinned.len(),
            cached: self.entries.len(),
        }
    }

    /// The cells to draw for the latest selection, in key order, applying
    /// the rule of the module docs. `drawable` says whether a cell can be
    /// drawn now (its mesh is ready, or it holds no matter).
    ///
    /// A selected cell that cannot be drawn is drawn by a stand-in: its
    /// drawable descendants within [`COVER_LEVELS`] if they cover it, else
    /// its nearest drawable ancestor. An ancestor drawn as a stand-in hides
    /// every selected cell below it, with their stand-ins, and every
    /// ancestor stand-in below it. Selected cells never hold one another,
    /// so the work beyond one look per selected cell is proportional to
    /// what the ancestor stand-ins hide: the cells below such an ancestor
    /// are found by walking down the target from it, which holds every
    /// cell above a selected one and stops at the selected ones.
    pub fn draw_set(&self, drawable: impl Fn(&CellKey) -> bool) -> Vec<CellKey> {
        let mut out: Vec<CellKey> = Vec::with_capacity(self.selection.len());
        let mut covers: Vec<(CellKey, Vec<CellKey>)> = Vec::new();
        let mut above: CellSet = CellSet::default();
        let mut walked: CellMap<Option<CellKey>> = CellMap::default();
        for s in &self.selection {
            if drawable(&s.key) {
                out.push(s.key);
                continue;
            }
            if let Some(cover) = cover_below(&s.key, COVER_LEVELS, &drawable) {
                covers.push((s.key, cover));
                continue;
            }
            // Siblings share the walk up: remember it per parent.
            let Some(parent) = s.key.parent() else {
                continue;
            };
            let found = *walked.entry(parent).or_insert_with(|| {
                let mut up = Some(parent);
                while let Some(p) = up {
                    if drawable(&p) {
                        return Some(p);
                    }
                    up = p.parent();
                }
                None
            });
            if let Some(p) = found {
                above.insert(p);
            }
        }
        if !above.is_empty() {
            let mut hidden: CellSet = CellSet::default();
            for a in &above {
                let mut up = a.parent();
                while let Some(p) = up {
                    if above.contains(&p) {
                        hidden.insert(*a);
                        break;
                    }
                    up = p.parent();
                }
                let mut stack: Vec<CellKey> = vec![*a];
                while let Some(n) = stack.pop() {
                    for c in n.children().into_iter().flatten() {
                        if self.selection_cells.contains(&c) {
                            hidden.insert(c);
                        } else if self.target_cells.contains(&c) {
                            stack.push(c);
                        }
                    }
                }
            }
            out.retain(|k| !hidden.contains(k));
            covers.retain(|(s, _)| !hidden.contains(s));
            out.extend(above.iter().filter(|k| !hidden.contains(k)));
        }
        out.extend(covers.into_iter().flat_map(|(_, cover)| cover));
        out.sort_unstable();
        out
    }
}

/// The ancestor of `key` at `depth` (at most `key.depth`), or `None` deeper.
pub fn ancestor_at(key: &CellKey, depth: u8) -> Option<CellKey> {
    let shift = key.depth.checked_sub(depth)?;
    CellKey::new(
        key.frame_id,
        depth,
        key.x >> shift,
        key.y >> shift,
        key.z >> shift,
    )
    .ok()
}

/// The offsets of the 12 edge and 8 corner neighbors of a cell: every
/// `(dx, dy, dz)` in `{-1, 0, 1}^3` with two or three nonzero, in
/// ascending order of `dz`, then `dy`, then `dx`.
pub fn diagonal_offsets() -> Vec<[i8; 3]> {
    AROUND
        .into_iter()
        .filter(|o| o.iter().filter(|&&d| d != 0).count() >= 2)
        .collect()
}

/// The cell at offset `o` from `key` at the same depth, or `None` past the
/// root cube.
pub fn offset_key(key: &CellKey, o: [i8; 3]) -> Option<CellKey> {
    let c = [key.x, key.y, key.z];
    let mut n = [0u32; 3];
    for a in 0..3 {
        n[a] = match o[a] {
            0 => c[a],
            d if d > 0 => c[a].checked_add(1)?,
            _ => c[a].checked_sub(1)?,
        };
    }
    CellKey::new(key.frame_id, key.depth, n[0], n[1], n[2]).ok()
}

/// The keys of the cells across the six faces of `key` at the same depth,
/// in the order of [`crate::extract::face_index`] (`-x, +x, -y, +y, -z,
/// +z`); `None` where the face is the boundary of the root cube.
pub fn face_neighbor_keys(key: &CellKey) -> [Option<CellKey>; 6] {
    core::array::from_fn(|face| {
        let (axis, high) = (face / 2, face % 2 == 1);
        let mut c = [key.x, key.y, key.z];
        c[axis] = if high {
            c[axis].checked_add(1)?
        } else {
            c[axis].checked_sub(1)?
        };
        CellKey::new(key.frame_id, key.depth, c[0], c[1], c[2]).ok()
    })
}

/// Drawable descendants within `levels` that cover all of `key`, or `None`.
fn cover_below(
    key: &CellKey,
    levels: u8,
    drawable: &impl Fn(&CellKey) -> bool,
) -> Option<Vec<CellKey>> {
    if levels == 0 {
        return None;
    }
    let mut out = Vec::new();
    for child in key.children()? {
        if drawable(&child) {
            out.push(child);
        } else {
            out.extend(cover_below(&child, levels - 1, drawable)?);
        }
    }
    Some(out)
}

/// Something a fetcher reports back to the frame loop.
#[derive(Clone, Debug, PartialEq)]
pub enum FetchEvent {
    /// A cell request finished.
    Completed {
        /// The cell.
        key: CellKey,
        /// What came back, decoded.
        outcome: FetchOutcome,
        /// Section bytes received, streamed or computed.
        bytes: u64,
        /// Time from the request to having every layer's section.
        round_trip: std::time::Duration,
    },
    /// The registry key finished: every non-empty layer's registry section
    /// in layer order, or why it never can.
    Registry(Result<Vec<Arc<[u8]>>, String>),
    /// A surface tile request finished (`matter-format.md` sections 10
    /// and 12): the base surface ready to draw (`None` when every
    /// non-overlay layer's tile is empty) with the overlays so far, or why
    /// it is invalid.
    Surface {
        /// The tile.
        key: gx_core::key::SurfaceKey,
        /// What came back, decoded into geometry and overlays.
        outcome: Result<crate::tiles::DecodedTile, String>,
        /// `true` while overlay layers are still to come: the tile draws
        /// now and the request finishes again when one arrives.
        partial: bool,
        /// Section bytes received.
        bytes: u64,
    },
    /// A compact surface tile was built again on request
    /// ([`crate::tiles::build_tile`]): the geometry of each base, with its
    /// layer index, or why it is invalid.
    SurfaceBuilt {
        /// The tile.
        key: gx_core::key::SurfaceKey,
        /// The built bases.
        outcome: crate::tiles::BuildOutcome,
    },
    /// A frame's gas was packed on request
    /// ([`crate::gas::GasPack::pack`]).
    GasPacked(crate::gas::GasPacked),
    /// The fetcher switched to a newer active build with another layer
    /// list (`client-compute.md` section 2.3). Every event after this one
    /// gives layer indices in `build`; the driver applies it to its world
    /// ([`crate::world::World::switch_layers`]) before the events after
    /// it.
    Layers {
        /// The build switched to.
        build: Arc<crate::protocol::BuildDescription>,
        /// `map[i]` is the old build's layer `i`'s index in `build`,
        /// `None` for a layer that is gone.
        map: Vec<Option<usize>>,
    },
}

impl FetchEvent {
    /// The event with its layer indices moved by `map`, for an event made
    /// under a build whose layers map to the current one's by `map`
    /// (`client-compute.md` section 2.3): a gone layer's section, tile, or
    /// overlay is dropped.
    pub fn remap_layers(self, map: &[Option<usize>]) -> FetchEvent {
        match self {
            FetchEvent::Completed {
                key,
                outcome: FetchOutcome::Decoded(Some(cell)),
                bytes,
                round_trip,
            } => FetchEvent::Completed {
                key,
                outcome: match cell.remap_layers(map) {
                    Ok(c) => FetchOutcome::Decoded(Some(Arc::new(c))),
                    Err(reason) => FetchOutcome::Invalid(reason),
                },
                bytes,
                round_trip,
            },
            FetchEvent::Surface {
                key,
                outcome,
                partial,
                bytes,
            } => FetchEvent::Surface {
                key,
                outcome: outcome.map(|d| d.remap_layers(map)),
                partial,
                bytes,
            },
            FetchEvent::SurfaceBuilt { key, outcome } => FetchEvent::SurfaceBuilt {
                key,
                outcome: outcome.map(|b| {
                    let moved = |l: usize| map.get(l).copied().flatten();
                    crate::tiles::BuiltTile {
                        bases: (b.bases.into_iter())
                            .filter_map(|(l, g)| Some((moved(l)?, g)))
                            .collect(),
                        hidden: b.hidden.into_iter().filter_map(moved).collect(),
                        // Composited again from the tile's own layers.
                        overlays: usize::MAX,
                        sheets: (b.sheets.into_iter())
                            .filter_map(|(l, t)| Some((moved(l)?, t)))
                            .collect(),
                        drawn: b.drawn,
                        recomposed: b.recomposed,
                    }
                }),
            },
            e => e,
        }
    }
}

/// Running totals over finished cell requests, for the overlay and the
/// headless statistics. Shared by the desktop and the browser fetchers.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FetchTally {
    /// Cell requests finished.
    pub requests: u64,
    /// Cell requests that ended with decoded sections (with or without
    /// matter).
    pub bodies: u64,
    /// Section bytes received for cells.
    pub bytes: u64,
    /// Time to complete the first finished request.
    pub first_round_trip: Option<std::time::Duration>,
    /// Time to complete the latest finished request.
    pub last_round_trip: Option<std::time::Duration>,
}

impl FetchTally {
    /// Adds the finished requests among `events`, in order.
    pub fn record(&mut self, events: &[FetchEvent]) {
        for e in events {
            if let FetchEvent::Completed {
                outcome,
                bytes,
                round_trip,
                ..
            } = e
            {
                self.requests += 1;
                if matches!(outcome, FetchOutcome::Decoded(_)) {
                    self.bodies += 1;
                }
                self.bytes += bytes;
                self.first_round_trip.get_or_insert(*round_trip);
                self.last_round_trip = Some(*round_trip);
            }
            // Surface tiles count toward the bytes received.
            if let FetchEvent::Surface { bytes, .. } = e {
                self.bytes += bytes;
            }
        }
    }
}

/// Everything a fetcher counts: finished cells, the directions loop, and
/// the worker.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FetcherStats {
    /// Finished cell requests.
    pub tally: FetchTally,
    /// The directions loop ([`crate::directions::DirectionStats`]).
    pub directions: crate::directions::DirectionStats,
    /// The worker ([`gx_worker::WorkerSnapshot`]).
    pub worker: gx_worker::WorkerSnapshot,
}

/// The moment to ask for directions at, UTC milliseconds: `wanted` (the
/// drawn moment) clamped to the hub's now and, once known, the origin.
/// Before anything is drawn, the hub's now.
pub fn directions_time(wanted: Option<i64>, origin: Option<i64>, now: i64) -> i64 {
    let t = wanted.unwrap_or(now).min(now);
    match origin {
        Some(o) => t.max(o),
        None => t,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{frame_records, Fetcher, FetcherOptions};

/// Bytes a decoded section holds: the struct and its samples' arrays
/// (the memory report). The core library keeps the arrays private, so
/// they are counted by length: eight arrays, nine `f32` and one state
/// byte per sample. A free function since the type is the core library's.
pub fn section_heap_bytes(s: &Section) -> u64 {
    const PER_SAMPLE: usize = 9 * std::mem::size_of::<f32>() + std::mem::size_of::<State>();
    let samples = s.samples().map_or(0, |v| v.len());
    (std::mem::size_of::<Section>() + samples * PER_SAMPLE) as u64
}

/// Bytes one cache entry counts against the memory budget: the entry,
/// and a ready cell's decoded sections (the composite and each layer's).
fn entry_bytes(e: &CellEntry) -> u64 {
    let mut n = (std::mem::size_of::<(CellKey, CellEntry)>()) as u64;
    if let CellState::Ready(cell) = &e.state {
        n += section_heap_bytes(&cell.section);
        n += cell
            .layers
            .iter()
            .map(|(_, s)| section_heap_bytes(s))
            .sum::<u64>();
    }
    n
}

#[cfg(feature = "memory-report")]
impl CellCache {
    /// What the cell cache holds ([`crate::memory::CellMemory`]): cached,
    /// ready, and selected cells, and the bytes of every distinct decoded
    /// section, each `Arc` counted once.
    pub fn memory(&self) -> crate::memory::CellMemory {
        let ptr = |s: &Arc<Section>| Arc::as_ptr(s) as usize;
        let sections = |cell: &ReadyCell, into: &mut BTreeMap<usize, u64>| {
            for s in std::iter::once(&cell.section).chain(cell.layers.iter().map(|(_, s)| s)) {
                into.insert(ptr(s), section_heap_bytes(s));
            }
        };
        let mut all = BTreeMap::new();
        let mut ready = 0;
        for e in self.entries.values() {
            if let CellState::Ready(cell) = &e.state {
                ready += 1;
                sections(cell, &mut all);
            }
        }
        let mut selected = BTreeMap::new();
        for s in &self.selection {
            if let Some(CellState::Ready(cell)) = self.state(&s.key) {
                sections(cell, &mut selected);
            }
        }
        crate::memory::CellMemory {
            cached: self.entries.len(),
            ready,
            selected: self.selection.len(),
            sample_bytes: all.values().sum(),
            selected_sample_bytes: selected.values().sum(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{
        cell_from_arrived, directions_time, FetchEvent, FetchOutcome, FetchTally, FetcherStats,
    };
    use crate::check_tasks::{CheckTasks, MAX_NEAR_KEYS};
    use crate::directions::{Action, Arrived, Coordinator, Origin, StreamResult};
    use crate::hub::{HubClient, LinksAnswer};
    use crate::protocol::CheckTask;
    use crate::protocol::DirectionsResponse;
    use anyhow::{anyhow, Result};
    use gx_core::frames::FrameSystem;
    use gx_core::key::{CellKey, ChunkKey};
    use gx_core::sha256::sha256;
    use gx_core::sha256::to_hex;
    use gx_core::units::Meters;
    use gx_module_host::HostConfig;
    use gx_worker::job::check_blob;
    use gx_worker::{
        BlobKind, Blobs, CheckJob, CheckLane, CheckOutcome, CheckRunner, ComputeJob, Computed,
        DiskCache, Lane, LaneSource, LinkHold, UploadOutcome, UploadQueue, Uploader, WorkerError,
        WorkerPool, WorkerStats, LINK_BATCH, MAX_UPLOADS_IN_FLIGHT, NATIVE_QUEUE_BYTES,
    };
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// How the fetcher's worker and cache are set up.
    #[derive(Clone, Debug)]
    pub struct FetcherOptions {
        /// The local cache, or `None` to keep nothing on disk.
        pub cache: Option<Arc<DiskCache>>,
        /// Worker threads ([`crate::extract::worker_threads`] by default).
        pub worker_threads: usize,
        /// Memory and time limits of each module call.
        pub host: HostConfig,
    }

    impl Default for FetcherOptions {
        fn default() -> FetcherOptions {
            FetcherOptions {
                cache: None,
                worker_threads: crate::extract::worker_threads(),
                host: HostConfig::default(),
            }
        }
    }

    /// The worker's view of the edge: blocking reads on the runtime.
    struct EdgeBlobs {
        handle: tokio::runtime::Handle,
        client: Arc<HubClient>,
    }

    impl Blobs for EdgeBlobs {
        fn fetch(&self, kind: BlobKind, hash: &[u8; 32]) -> Result<Vec<u8>, WorkerError> {
            let name = to_hex(hash);
            match self.handle.block_on(self.client.get_blob(kind, &name)) {
                Ok(Some(b)) => Ok(b),
                Ok(None) => Err(WorkerError::transient(format!("{kind} {name}: not found"))),
                Err(e) => Err(WorkerError::transient(format!("{e:#}"))),
            }
        }
    }

    /// The worker's view of the hub for input sections (`client-compute.md`
    /// section 10.3): input jobs from the build and the frame records,
    /// directions for one key, and streams, as blocking calls on the
    /// runtime from the pool's threads, never from the frame thread.
    struct HubInputs {
        handle: tokio::runtime::Handle,
        client: Arc<HubClient>,
        /// The frame records the build lists, by hash, once the registry
        /// has loaded.
        records: Mutex<Arc<crate::protocol::FrameRecords>>,
        /// The space's origin, once directions have told it.
        origin: Mutex<Option<i64>>,
        /// The plan inputs are decided from (`client-compute.md` section
        /// 2.4), once set; `None` asks the hub for directions.
        plan: Mutex<Option<Arc<crate::plan::Plan>>>,
    }

    impl HubInputs {
        fn origin(&self) -> Result<i64, WorkerError> {
            self.origin
                .lock()
                .expect("origin")
                .ok_or_else(|| WorkerError::transient("the origin is not known yet"))
        }
    }

    impl gx_worker::InputSource for HubInputs {
        fn input_job(
            &self,
            reader: &ComputeJob,
            slot: u32,
            key: ChunkKey,
        ) -> Result<ComputeJob, WorkerError> {
            let records = Arc::clone(&self.records.lock().expect("records"));
            self.client
                .build()
                .input_job(reader, slot, key, self.origin()?, &records)
                .map_err(|e| WorkerError::permanent(format!("input {key} of slot {slot}: {e:#}")))
        }

        fn direct(&self, job: &ComputeJob) -> Result<gx_worker::InputDirection, WorkerError> {
            use gx_worker::InputDirection;
            let plan = self.plan.lock().expect("plan").clone();
            if let Some(plan) = plan {
                // Decided from the build, with the job's own span.
                let key = job.key();
                let layer = plan
                    .build
                    .layer_by_id(&job.layer)
                    .map_err(|e| WorkerError::permanent(format!("{e:#}")))?;
                if plan.is_empty(layer, &key) {
                    return Ok(InputDirection::Empty);
                }
                if !layer.shared {
                    return Ok(InputDirection::Compute { share: false });
                }
                return Ok(match plan.corrections.get(&job.address) {
                    None => InputDirection::Stored,
                    Some(None) => InputDirection::Compute { share: true },
                    Some(Some(c)) => InputDirection::Ready { sha256: c.sha256 },
                });
            }
            let t = crate::protocol::input_directions_time(
                job,
                self.origin()?,
                self.client.now_utc_ms(),
            );
            let key = job.key();
            let response = self
                .handle
                .block_on(self.client.directions(t, &[key]))
                .map_err(|e| {
                    WorkerError::transient(format!("directions for input {key}: {e:#}"))
                })?;
            crate::protocol::input_direction(&response, job)
        }

        fn stream(&self, address: &[u8; 32], sha256: &[u8; 32]) -> Result<Vec<u8>, WorkerError> {
            // A corrected input is read from its object (section 2.7).
            let object = (self.plan.lock().expect("plan").as_ref())
                .and_then(|p| p.corrections.get(address).flatten().cloned())
                .filter(|c| c.sha256 == *sha256)
                .map(|c| c.object);
            let read = match &object {
                Some(o) => self.handle.block_on(self.client.read_object(o)),
                None => self
                    .handle
                    .block_on(self.client.get_section(address, sha256)),
            };
            match read {
                Ok(Some(b)) => Ok(b),
                Ok(None) => Err(WorkerError::transient(format!(
                    "input section {}: not found",
                    to_hex(address)
                ))),
                Err(e) => Err(WorkerError::transient(format!("{e:#}"))),
            }
        }

        fn read(&self, key: &ChunkKey, address: &[u8; 32]) -> Result<Option<Vec<u8>>, WorkerError> {
            self.handle
                .block_on(self.client.read_section(key, address))
                .map_err(|e| WorkerError::transient(format!("{e:#}")))
        }
    }

    /// Puts computed sections of shared layers into the upload queue and
    /// wakes the sender. Never waits on the network.
    struct HubUploader {
        sender: Arc<UploadSender>,
    }

    impl Uploader for HubUploader {
        fn offer(&self, job: &ComputeJob, section: Arc<[u8]>) {
            if !(self.sender.active_layers.lock().expect("layers")).contains(&job.layer) {
                tracing::debug!(layer = job.layer, "not uploading a section of a gone layer");
                return;
            }
            let build = self.sender.active_build.lock().expect("build").clone();
            (self.sender.queue).push(job, &section, &build, wall_utc_ms());
            self.sender.wake.notify_one();
        }
    }

    /// The local wall clock, UTC milliseconds: the upload queue's next
    /// try times, which outlive the process.
    fn wall_utc_ms() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
    }

    /// Sends the upload queue (`client-compute.md` sections 2.5 and 2.8)
    /// from one task on the async runtime ([`UploadSender::run`]): links
    /// in batches of up to [`LINK_BATCH`] entries due now, then each
    /// section straight to storage, at most [`MAX_UPLOADS_IN_FLIGHT`] at
    /// a time. Never takes a pool thread and never waits for computes.
    struct UploadSender {
        client: Arc<HubClient>,
        queue: Arc<UploadQueue>,
        stats: Arc<WorkerStats>,
        /// `false` at a compute budget of 0: nothing is asked or sent
        /// ([`Fetcher::set_compute_budget`]).
        sending: AtomicBool,
        /// Set when the fetcher is dropped: the task ends.
        stopped: AtomicBool,
        /// The active build: entries of any other are dropped.
        active_build: Mutex<String>,
        /// The active build's layer ids: a section computed for any other
        /// layer (work in flight for a layer a switch removed) is not
        /// queued.
        active_layers: Mutex<std::collections::BTreeSet<String>>,
        /// Wakes the task: a new entry, a finished upload, a budget or
        /// build change, or the end.
        wake: tokio::sync::Notify,
        /// Upload slots, [`MAX_UPLOADS_IN_FLIGHT`].
        slots: Arc<tokio::sync::Semaphore>,
        /// The lane's hold after `429` from the links route: no links are
        /// asked for until it ends.
        hold: Mutex<LinkHold>,
    }

    impl UploadSender {
        fn active(&self) -> bool {
            self.sending.load(Ordering::SeqCst) && !self.stopped.load(Ordering::SeqCst)
        }

        /// The sending loop: waits for work, asks for links, and starts
        /// uploads, until the fetcher is dropped.
        async fn run(self: Arc<Self>) {
            while !self.stopped.load(Ordering::SeqCst) {
                if !self.sending.load(Ordering::SeqCst) {
                    self.wake.notified().await;
                    continue;
                }
                let now = wall_utc_ms();
                let held = self.hold.lock().expect("hold").held_until(now);
                if let Some(until) = held {
                    // The key is over its link limit: nothing asks until
                    // the hold ends, whatever arrives meanwhile.
                    tokio::select! {
                        _ = self.wake.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis((until - now) as u64)) => {}
                    }
                    continue;
                }
                let build = self.active_build.lock().expect("build").clone();
                self.queue.drop_other_builds(&build);
                let batch = self.queue.take_due(now, LINK_BATCH);
                if batch.is_empty() {
                    let wait =
                        (self.queue.next_due()).map_or(60_000, |t| (t - now).clamp(10, 60_000));
                    tokio::select! {
                        _ = self.wake.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(wait as u64)) => {}
                    }
                    continue;
                }
                self.send_batch(&build, batch).await;
            }
        }

        /// Asks for links for `batch` and starts each upload as a slot
        /// frees.
        async fn send_batch(self: &Arc<Self>, build: &str, batch: Vec<gx_worker::EntryMeta>) {
            self.stats.link_requested();
            let results = match self.client.upload_links(build, &batch).await {
                Ok(LinksAnswer::Links(r)) => {
                    self.hold.lock().expect("hold").clear();
                    r
                }
                Ok(LinksAnswer::OverLimit { retry_after_ms }) => {
                    return self.hold_lane(&batch, retry_after_ms);
                }
                Err(e) => {
                    self.hold.lock().expect("hold").clear();
                    tracing::debug!("upload links failed, tried again later: {e:#}");
                    return self.retry_all(&batch);
                }
            };
            for (meta, r) in batch.into_iter().zip(results) {
                match (r.result.as_str(), r.url, r.headers) {
                    ("stored", ..) => {
                        if r.sha256.as_deref() != Some(to_hex(&meta.sha256).as_str()) {
                            // A check of its own bytes (section 2.5).
                            let (client, build) = (self.client.clone(), build.to_string());
                            let report = meta.clone();
                            tokio::spawn(async move {
                                if let Err(e) = client.report_queued(&build, &report).await {
                                    tracing::debug!("reporting a different hash failed: {e:#}");
                                }
                            });
                        }
                        self.queue.finish(meta.seq, UploadOutcome::AlreadyStored, 0);
                    }
                    ("refused", ..) => {
                        let outcome = match r.status {
                            Some(s @ (400 | 403 | 409)) => {
                                tracing::debug!(
                                    key = meta.key,
                                    status = s,
                                    reason = r.reason.as_deref().unwrap_or(""),
                                    "upload refused"
                                );
                                UploadOutcome::Refused(s)
                            }
                            _ => UploadOutcome::Retry,
                        };
                        self.queue.finish(meta.seq, outcome, wall_utc_ms());
                    }
                    ("link", Some(url), Some(headers)) => {
                        let Ok(slot) = Arc::clone(&self.slots).acquire_owned().await else {
                            return;
                        };
                        if !self.active() {
                            self.queue.release(meta.seq);
                            continue;
                        }
                        let Some(bytes) = self.queue.bytes(meta.seq) else {
                            continue;
                        };
                        let sender = Arc::clone(self);
                        tokio::spawn(async move {
                            let _slot = slot;
                            let outcome = match sender.client.put_link(&url, &headers, bytes).await
                            {
                                Ok(200..=299) => UploadOutcome::Sent,
                                Ok(status) => {
                                    tracing::debug!(
                                        key = meta.key,
                                        status,
                                        "storage refused an upload; tried again later"
                                    );
                                    UploadOutcome::Retry
                                }
                                Err(e) => {
                                    tracing::debug!(
                                        key = meta.key,
                                        "upload failed; tried again later: {e:#}"
                                    );
                                    UploadOutcome::Retry
                                }
                            };
                            sender.queue.finish(meta.seq, outcome, wall_utc_ms());
                            sender.wake.notify_one();
                        });
                    }
                    _ => self
                        .queue
                        .finish(meta.seq, UploadOutcome::Retry, wall_utc_ms()),
                }
            }
        }

        /// The links route answered `429`: the limit is the API key's, so
        /// the whole lane holds ([`LinkHold`]) and `batch` goes back
        /// without counting a try (section 2.5).
        fn hold_lane(&self, batch: &[gx_worker::EntryMeta], retry_after_ms: Option<i64>) {
            let now = wall_utc_ms();
            let until = (self.hold.lock().expect("hold")).limited(now, retry_after_ms);
            self.stats.upload_link_held();
            tracing::debug!(
                hold_ms = until - now,
                "upload links: over the limit (429); the upload lane holds"
            );
            for m in batch {
                self.queue.release(m.seq);
            }
        }

        fn retry_all(&self, batch: &[gx_worker::EntryMeta]) {
            let now = wall_utc_ms();
            for m in batch {
                self.queue.finish(m.seq, UploadOutcome::Retry, now);
            }
        }
    }

    /// The pool's check lane (`client-compute.md` sections 2.6 and 2.8):
    /// taken only when no compute and no upload waits. The recompute runs
    /// on the pool thread, the report on the runtime. Each task is
    /// reported once and handed back to the fetcher when done; a
    /// recompute the hub answers `disputed` comes back with it, to take
    /// the stored section's place.
    struct CheckSender {
        handle: tokio::runtime::Handle,
        client: Arc<HubClient>,
        lane: Arc<CheckLane>,
        runner: CheckRunner,
        tx: Mutex<mpsc::Sender<Internal>>,
    }

    impl LaneSource for CheckSender {
        fn next(&self) -> Option<Box<dyn FnOnce() + Send>> {
            let check = self.lane.take()?;
            let (handle, client, runner) = (
                self.handle.clone(),
                self.client.clone(),
                self.runner.clone(),
            );
            let stats = Arc::clone(self.lane.stats());
            let tx = self.tx.lock().expect("check sender").clone();
            Some(Box::new(move || {
                let key = check.job.key();
                let task = CheckTask {
                    layer: check.job.layer.clone(),
                    key,
                    span_index: check.job.request.span_index,
                };
                let computed = match runner.run(&check.job) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(Internal::CheckDone {
                            task,
                            result: Err(format!("the recompute failed: {e}")),
                            replace: None,
                        });
                        return;
                    }
                };
                stats.check_run();
                let hash = sha256(&computed.bytes);
                let mut check = check;
                check.job.inputs_sha256 = computed.inputs_sha256;
                handle.spawn(async move {
                    let result = (client.check(&check.job, &hash).await)
                        .map_err(|e| format!("the report failed: {e:#}"));
                    let disputed = matches!(result, Ok(s) if CheckOutcome::from_status(s) == CheckOutcome::Disputed);
                    let replace = disputed.then(|| {
                        tracing::info!(key = %key, "a checked section differs; drawing the computed one");
                        (check.layer_index, check.job.address, computed)
                    });
                    let _ = tx.send(Internal::CheckDone {
                        task,
                        result,
                        replace,
                    });
                });
            }))
        }
    }

    /// What the fetcher's tasks report back.
    enum Internal {
        /// A check-tasks answer.
        CheckTasks(Result<Vec<CheckTask>, String>),
        /// A check task done: the status the hub answered its report, or
        /// why it was not reported; with the layer, the address, and the
        /// recompute when the hub disputed it.
        CheckDone {
            task: CheckTask,
            result: Result<u16, String>,
            replace: Option<(usize, [u8; 32], Computed)>,
        },
        Directions(Vec<ChunkKey>, Result<DirectionsResponse, String>),
        Stream {
            key: ChunkKey,
            layer: usize,
            address: [u8; 32],
            sha256: [u8; 32],
            result: StreamResult,
        },
        Compute {
            key: ChunkKey,
            layer: usize,
            address: [u8; 32],
            result: Result<Computed, WorkerError>,
        },
        Read {
            key: ChunkKey,
            layer: usize,
            address: [u8; 32],
            result: StreamResult,
        },
        /// An event made under layer generation `.0` (one per switch to
        /// a build with another layer list).
        Event(usize, FetchEvent),
    }

    /// Fetches cells and the registry through the hub on a tokio runtime,
    /// computing what nobody has computed yet, and reports back over a
    /// queue the frame loop drains without blocking.
    pub struct Fetcher {
        handle: tokio::runtime::Handle,
        client: Arc<HubClient>,
        cache: Option<Arc<DiskCache>>,
        pool: WorkerPool,
        uploads: Arc<UploadSender>,
        coordinator: Coordinator,
        checks: Arc<CheckLane>,
        inputs: Arc<HubInputs>,
        /// The check tasks held and when to ask for more
        /// (`client-compute.md` section 2.6).
        check_tasks: CheckTasks,
        /// The edge of each frame cells were wanted in, to draw a cell
        /// again when a check replaces one of its sections.
        frame_extents: BTreeMap<u64, Meters>,
        tx: mpsc::Sender<Internal>,
        rx: mpsc::Receiver<Internal>,
        extents: BTreeMap<CellKey, Meters>,
        out: Vec<FetchEvent>,
        decoding: usize,
        /// One layer map per switch to a build with another layer list
        /// ([`Fetcher::switch_build`]): an event decoded before a switch
        /// is moved through every map after it.
        layer_maps: Vec<Vec<Option<usize>>>,
        started: Instant,
        wanted_utc_ms: Option<i64>,
        tally: FetchTally,
        /// The corrections generation the plan holds.
        corrections_seen: u64,
        /// The build in use ([`Fetcher::build`]).
        build: Arc<crate::protocol::BuildDescription>,
    }

    impl Drop for Fetcher {
        /// Ends the upload task; whatever waits stays in the queue on disk
        /// for the next start.
        fn drop(&mut self) {
            self.uploads.stopped.store(true, Ordering::SeqCst);
            self.uploads.wake.notify_one();
        }
    }

    impl Fetcher {
        /// Starts a fetcher on `handle`: the worker pool, the upload lane
        /// and its task, and the task that keeps the hub's clock measured
        /// ([`HubClient::keep_clock`]).
        pub fn new(
            handle: tokio::runtime::Handle,
            client: Arc<HubClient>,
            options: FetcherOptions,
        ) -> Result<Fetcher> {
            let stats = WorkerStats::new();
            let checks = Arc::new(CheckLane::new(Arc::clone(&stats)));
            let queue = match &options.cache {
                Some(cache) => {
                    let dir = gx_worker::queue_dir(cache.root(), &client.routes().space_id);
                    let store = gx_worker::DiskQueueStore::open(&dir)
                        .map_err(|e| anyhow!("opening the upload queue: {e}"))?;
                    UploadQueue::open(Box::new(store), NATIVE_QUEUE_BYTES, Arc::clone(&stats))
                }
                None => UploadQueue::in_memory(NATIVE_QUEUE_BYTES, Arc::clone(&stats)),
            };
            let uploads = Arc::new(UploadSender {
                client: client.clone(),
                queue: Arc::new(queue),
                stats: Arc::clone(&stats),
                sending: AtomicBool::new(true),
                stopped: AtomicBool::new(false),
                active_build: Mutex::new(client.build_id().to_string()),
                active_layers: Mutex::new(
                    (client.build().layers.iter())
                        .map(|l| l.layer.clone())
                        .collect(),
                ),
                wake: tokio::sync::Notify::new(),
                slots: Arc::new(tokio::sync::Semaphore::new(MAX_UPLOADS_IN_FLIGHT)),
                hold: Mutex::new(LinkHold::default()),
            });
            handle.spawn(Arc::clone(&uploads).run());
            let pool = WorkerPool::with_stats(
                options.worker_threads,
                options.host,
                Arc::new(EdgeBlobs {
                    handle: handle.clone(),
                    client: client.clone(),
                }),
                options.cache.clone(),
                Arc::new(HubUploader {
                    sender: Arc::clone(&uploads),
                }),
                stats,
            )
            .map_err(|e| anyhow!("starting the worker: {e}"))?;
            let (tx, rx) = mpsc::channel();
            let client_build = client.build().clone();
            pool.set_lane(
                Lane::Check,
                Arc::new(CheckSender {
                    handle: handle.clone(),
                    client: client.clone(),
                    lane: Arc::clone(&checks),
                    runner: pool.check_runner(),
                    tx: Mutex::new(tx.clone()),
                }),
            );
            let inputs = Arc::new(HubInputs {
                handle: handle.clone(),
                client: client.clone(),
                records: Mutex::new(Arc::default()),
                origin: Mutex::new(None),
                plan: Mutex::new(None),
            });
            pool.set_inputs(Arc::clone(&inputs) as Arc<dyn gx_worker::InputSource>);
            tracing::info!(threads = pool.size(), "worker started");
            let mut coordinator = Coordinator::new();
            coordinator.set_late_layers(client.build().layer_kinds().late_layers());
            coordinator.set_hidden_layers(client.build().initially_hidden_layers(), 0.0);
            client.keep_up(&handle);
            Ok(Fetcher {
                handle,
                client,
                cache: options.cache,
                pool,
                uploads,
                coordinator,
                checks,
                inputs,
                check_tasks: CheckTasks::new(),
                frame_extents: BTreeMap::new(),
                tx,
                rx,
                extents: BTreeMap::new(),
                out: Vec::new(),
                decoding: 0,
                layer_maps: Vec::new(),
                started: Instant::now(),
                wanted_utc_ms: None,
                tally: FetchTally::default(),
                corrections_seen: 0,
                build: Arc::new(client_build),
            })
        }

        /// The build this fetcher reads: the client's, until a newer active
        /// build is switched to ([`Fetcher::switch_build`]).
        pub fn build(&self) -> &crate::protocol::BuildDescription {
            &self.build
        }

        /// Keeps the plan current before it decides anything: the moment
        /// drawn, the corrections (stale cached copies are deleted), and a
        /// newer active build.
        fn refresh_plan(&mut self) {
            if let Some(build) = self.client.take_new_build() {
                self.switch_build(build);
            }
            let t = directions_time(
                self.wanted_utc_ms,
                self.coordinator.origin_utc_ms(),
                self.client.now_utc_ms(),
            );
            let (corrections, seen) = self.client.corrections();
            let changed = seen != self.corrections_seen;
            let Some(plan) = self.coordinator.plan_mut() else {
                return;
            };
            plan.t_utc_ms = t;
            if !changed {
                return;
            }
            self.corrections_seen = seen;
            plan.corrections = (*corrections).clone();
            let plan = Arc::new(plan.clone());
            *self.inputs.plan.lock().expect("plan") = Some(plan);
            if let Some(cache) = self.cache.clone() {
                // A cached copy of a listed address whose hash differs is
                // deleted (`client-compute.md` section 2.7).
                self.handle.spawn_blocking(move || {
                    gx_worker::lower_this_thread();
                    for (address, later) in &corrections.sections {
                        let name = to_hex(address);
                        let Some(bytes) = cache.get(BlobKind::Section, &name) else {
                            continue;
                        };
                        if later.as_ref().is_none_or(|c| sha256(&bytes) != c.sha256) {
                            tracing::info!(
                                name,
                                "deleting a cached section the corrections replace"
                            );
                            cache.remove(BlobKind::Section, &name);
                        }
                    }
                });
            }
        }

        /// Switches to `build`, a newer active build whose description has
        /// arrived (`client-compute.md` section 2.3): its epoch indexes are
        /// read, then every key is decided from it. Work in flight finishes;
        /// keys answered from then on take the new build's addresses.
        ///
        /// A build with another layer list (more, fewer, or other layers)
        /// is taken the same way: the coordinator keeps each key's layers
        /// that are in both builds under their new indices
        /// ([`Coordinator::switch_layers`]), a gone layer's work in flight
        /// finishes and its result is dropped, computes for a gone layer
        /// are not uploaded, and [`FetchEvent::Layers`] tells the driver,
        /// whose world then asks for every drawn key again.
        pub fn switch_build(&mut self, build: crate::protocol::BuildDescription) {
            let epochs = match self.handle.block_on(epoch_indexes(
                &self.client,
                self.cache.as_deref(),
                &build,
            )) {
                Ok(e) => e,
                Err(e) => {
                    tracing::warn!("cannot switch builds yet: {e:#}");
                    return;
                }
            };
            tracing::info!(build = %build.build_id, "switching builds");
            *self.uploads.active_build.lock().expect("build") = build.build_id.clone();
            *self.uploads.active_layers.lock().expect("layers") =
                build.layers.iter().map(|l| l.layer.clone()).collect();
            self.uploads.wake.notify_one();
            if !self.build.same_layers(&build) {
                let map = self.build.layer_map(&build);
                self.coordinator.switch_layers(
                    &map,
                    build.layers.len(),
                    build.layer_kinds().late_layers(),
                );
                self.layer_maps.push(map.clone());
                self.out.push(FetchEvent::Layers {
                    build: Arc::new(build.clone()),
                    map,
                });
            }
            self.build = Arc::new(build.clone());
            self.coordinator
                .set_late_layers(build.layer_kinds().late_layers());
            if let Some(plan) = self.coordinator.plan_mut() {
                plan.build = build;
                plan.epochs = epochs;
                let plan = Arc::new(plan.clone());
                *self.inputs.plan.lock().expect("plan") = Some(plan);
            }
            self.coordinator.forget_answers();
        }

        /// The hub client.
        pub fn client(&self) -> &Arc<HubClient> {
            &self.client
        }

        fn now(&self) -> f64 {
            self.started.elapsed().as_secs_f64()
        }

        /// Sets the moment being drawn, UTC milliseconds; directions are
        /// asked for it, clamped between the origin and the hub's now.
        pub fn set_time_utc_ms(&mut self, t: i64) {
            self.wanted_utc_ms = Some(t);
        }

        /// The hub's now, UTC milliseconds ([`HubClient::now_utc_ms`]).
        pub fn now_utc_ms(&self) -> i64 {
            self.client.now_utc_ms()
        }

        /// The space's origin, UTC milliseconds, once a directions answer
        /// or the hub's clock has reported it.
        pub fn origin_utc_ms(&self) -> Option<i64> {
            self.coordinator
                .origin_utc_ms()
                .or_else(|| self.client.clock().origin_utc_ms())
        }

        /// Queues a request for `key`, a cell of a frame of edge
        /// `root_extent`. Requests queued before the next
        /// [`Fetcher::flush`], [`Fetcher::drain`], or [`Fetcher::wait`] go
        /// out together, in batches of at most 512 keys. The result arrives
        /// through [`Fetcher::drain`]. A key already in flight is not asked
        /// for twice.
        pub fn request(&mut self, key: CellKey, root_extent: Meters) {
            self.extents.insert(key, root_extent);
            self.frame_extents.insert(key.frame_id, root_extent);
            let now = self.now();
            self.coordinator.request(ChunkKey::Cell(key), now);
        }

        /// Replaces the wanted cells (`client-compute.md` section 2.8) with
        /// `cells`, each a cell of a frame of edge `root_extent` with its
        /// priority (projected size, pixels). Directions and streams follow
        /// the wanted set, highest priority first; a cell left out that has
        /// nothing in flight is dropped.
        pub fn set_wanted_cells(&mut self, cells: Vec<(CellKey, Meters, f64)>) {
            let now = self.now();
            let mut wanted = Vec::with_capacity(cells.len());
            for (key, root_extent, priority) in cells {
                self.extents.insert(key, root_extent);
                self.frame_extents.insert(key.frame_id, root_extent);
                wanted.push((key, priority));
            }
            self.coordinator.set_wanted_cells(wanted, now);
            self.follow_wanted();
        }

        /// `setComputeBudget` (`docs/api.md` section 7): lets `workers`
        /// module workers run, clamped to the pool size, without
        /// restarting. At 0 every waiting job is dropped before it starts,
        /// no new job, check, or upload starts, and `missing` and `local`
        /// layers stay missing while `ready` ones still stream; a running
        /// job finishes and its section is kept, and an upload already
        /// sent completes, whole. Raising it from 0 takes up every held
        /// layer and sends the waiting offers. Returns the budget applied.
        pub fn set_compute_budget(&mut self, workers: usize) -> usize {
            let workers = self.pool.set_budget(workers);
            self.coordinator.set_compute(workers > 0);
            self.uploads.sending.store(workers > 0, Ordering::SeqCst);
            self.uploads.wake.notify_one();
            if workers == 0 {
                self.pool.reprioritize(|_| None);
            }
            self.pump();
            workers
        }

        /// Sets the most section streams in flight at once
        /// ([`crate::settings::Tuning::max_streams`]).
        pub fn set_max_streams(&mut self, most: usize) {
            self.coordinator.set_max_streams(most);
        }

        /// The upload queue (`client-compute.md` section 2.5).
        pub fn upload_queue(&self) -> &Arc<UploadQueue> {
            &self.uploads.queue
        }

        /// Queues a computed section of `job` for upload under the active
        /// build and wakes the sender, as the worker does after a compute.
        pub fn offer_upload(&self, job: &ComputeJob, section: &[u8]) {
            let build = self.uploads.active_build.lock().expect("build").clone();
            (self.uploads.queue).push(job, section, &build, wall_utc_ms());
            self.uploads.wake.notify_one();
        }

        /// The module workers this client may run now
        /// ([`Fetcher::set_compute_budget`]).
        pub fn compute_budget(&self) -> usize {
            self.pool.budget()
        }

        /// The largest compute budget: the worker pool's size.
        pub fn max_compute_budget(&self) -> usize {
            self.pool.size()
        }

        /// Gives the worker's waiting jobs their keys' new priorities and
        /// drops those whose key left the wanted set; each dropped job
        /// reports back through the queue like any other.
        fn follow_wanted(&mut self) {
            let coordinator = &self.coordinator;
            self.pool.reprioritize(|k| coordinator.compute_priority(k));
        }

        /// Replaces the wanted surface tiles with `tiles`, each with its
        /// priority (projected size, pixels), like
        /// [`Self::set_wanted_cells`].
        pub fn set_wanted_surfaces(&mut self, tiles: Vec<(gx_core::key::SurfaceKey, f64)>) {
            let now = self.now();
            self.coordinator.set_wanted_surfaces(tiles, now);
            self.follow_wanted();
        }

        /// The hidden layers, by index (`rendering.md` section 7 item 7):
        /// a hidden overlay is not fetched for drawing, and one shown again
        /// is wanted at once for every wanted surface tile
        /// ([`Coordinator::set_hidden_layers`]).
        pub fn set_hidden_layers(&mut self, hidden: std::collections::BTreeSet<usize>) {
            let now = self.now();
            self.coordinator.set_hidden_layers(hidden, now);
            self.pump();
        }

        /// Builds compact surface tiles again (`rendering.md` sections 3.5
        /// and 4): each on a decode thread, never this one, in the order
        /// given (largest projected size first,
        /// [`crate::tiles::Surfaces::take_builds`]); each result arrives
        /// as [`FetchEvent::SurfaceBuilt`] through [`Fetcher::drain`].
        pub fn build_surfaces(&mut self, builds: Vec<crate::tiles::BuildRequest>) {
            for req in builds {
                let tx = self.tx.clone();
                let generation = self.layer_maps.len();
                self.decoding += 1;
                self.handle.spawn_blocking(move || {
                    gx_worker::lower_this_thread();
                    let outcome = crate::tiles::build_tile(&req);
                    let _ = tx.send(Internal::Event(
                        generation,
                        FetchEvent::SurfaceBuilt {
                            key: req.key,
                            outcome,
                        },
                    ));
                });
            }
        }

        /// Packs frames' gas (`rendering.md` section 4): each on a decode
        /// thread, never this one; each result arrives as
        /// [`FetchEvent::GasPacked`] through [`Fetcher::drain`].
        pub fn pack_gas(&mut self, packs: Vec<crate::gas::GasPack>) {
            for pack in packs {
                let tx = self.tx.clone();
                let generation = self.layer_maps.len();
                self.decoding += 1;
                self.handle.spawn_blocking(move || {
                    gx_worker::lower_this_thread();
                    let _ = tx.send(Internal::Event(
                        generation,
                        FetchEvent::GasPacked(pack.pack()),
                    ));
                });
            }
        }

        /// Queues a request for a surface tile; the result arrives as
        /// [`FetchEvent::Surface`] through [`Fetcher::drain`].
        pub fn request_surface(&mut self, key: gx_core::key::SurfaceKey) {
            let now = self.now();
            self.coordinator.request(ChunkKey::Surface(key), now);
        }

        /// Sends what is queued and applies what has arrived, without
        /// waiting.
        pub fn flush(&mut self) {
            self.pump();
        }

        /// Starts a request for the registry key. The result arrives as
        /// [`FetchEvent::Registry`].
        pub fn request_registry(&mut self) {
            let now = self.now();
            self.coordinator.request(ChunkKey::Registry, now);
            self.pump();
        }

        fn apply(&mut self, msg: Internal) -> Vec<Action> {
            let now = self.now();
            match msg {
                Internal::CheckTasks(answer) => {
                    if let Ok(tasks) = &answer {
                        self.pool
                            .stats_handle()
                            .check_tasks_received(tasks.len() as u64);
                    }
                    for task in self.check_tasks.answered(now, answer) {
                        self.queue_check(task);
                    }
                    Vec::new()
                }
                Internal::CheckDone {
                    task,
                    result,
                    replace,
                } => {
                    // A task dropped for its time was counted then.
                    if self.check_tasks.finished(&task) {
                        let stats = self.pool.stats_handle();
                        let key = task.key.to_string();
                        match result {
                            Ok(status) => {
                                stats.check_reported(&key, status);
                            }
                            Err(reason) => stats.check_failed(&key, &reason),
                        }
                    }
                    let Some((layer, address, computed)) = replace else {
                        return Vec::new();
                    };
                    let key = task.key;
                    if let ChunkKey::Cell(cell) = key {
                        if let Some(e) = self.frame_extents.get(&cell.frame_id) {
                            self.extents.entry(cell).or_insert(*e);
                        }
                    }
                    self.coordinator
                        .replace(key, layer, address, computed.into(), now)
                }
                Internal::Directions(keys, r) => self.coordinator.directions_done(&keys, r, now),
                Internal::Stream {
                    key,
                    layer,
                    address,
                    sha256,
                    result,
                } => self
                    .coordinator
                    .stream_done(&key, layer, address, sha256, result, now),
                Internal::Compute {
                    key,
                    layer,
                    address,
                    result,
                } => self
                    .coordinator
                    .compute_done(&key, layer, address, result, now),
                Internal::Read {
                    key,
                    layer,
                    address,
                    result,
                } => self
                    .coordinator
                    .read_done(&key, layer, address, result, now),
                Internal::Event(generation, mut e) => {
                    self.decoding = self.decoding.saturating_sub(1);
                    for map in self.layer_maps.iter().skip(generation) {
                        e = e.remap_layers(map);
                    }
                    self.out.push(e);
                    Vec::new()
                }
            }
        }

        /// Asks the hub for check tasks when [`CheckTasks::ask`] allows:
        /// the view wanting a key, the origin known, computing on, no
        /// compute waiting, and no key of the view in flight
        /// (`client-compute.md` sections 2.6 and 2.8).
        fn ask_check_tasks(&mut self) {
            // Tasks are near what the view looks at: nothing is asked before
            // it wants a cell or a tile.
            if !self.coordinator.view_started() {
                return;
            }
            let computing =
                self.coordinator.computes() && self.coordinator.origin_utc_ms().is_some();
            // A key in flight may still turn into a compute: its read can miss.
            let waiting = self.pool.waiting() > 0 || self.coordinator.in_flight() > 0;
            let Some(max) = self.check_tasks.ask(self.now(), waiting, computing) else {
                return;
            };
            let near = self.coordinator.near_keys(MAX_NEAR_KEYS);
            let (client, tx) = (self.client.clone(), self.tx.clone());
            self.handle.spawn(async move {
                let r = client
                    .check_tasks(max, &near)
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(Internal::CheckTasks(r));
            });
        }

        /// Builds `task`'s job from the build (the plan's, else the
        /// client's) and queues it in the check lane; a task that cannot
        /// be built or queued is finished at once.
        fn queue_check(&mut self, task: CheckTask) {
            let origin = self.coordinator.origin_utc_ms().unwrap_or(0);
            let records = Arc::clone(&self.inputs.records.lock().expect("records"));
            let job = match self.coordinator.plan() {
                Some(plan) => plan.check_task_job(&task),
                None => crate::protocol::check_task_job(&self.build, &task, origin, &records),
            };
            let queued = match job {
                Ok((layer_index, job)) => {
                    if self.checks.push(CheckJob { job, layer_index }) {
                        Ok(())
                    } else {
                        Err("the check lane is full or the layer is unshared".to_string())
                    }
                }
                Err(e) => Err(format!("the job cannot be built: {e:#}")),
            };
            match queued {
                Ok(()) => self.pool.wake(),
                Err(reason) => {
                    self.check_tasks.finished(&task);
                    (self.pool.stats_handle()).check_failed(&task.key.to_string(), &reason);
                }
            }
        }

        /// Drops every task held past [`crate::check_tasks::TASK_TIMEOUT_SECONDS`]
        /// (`client-compute.md` section 2.6): out of the check lane if it
        /// waits there, finished, and counted as failed.
        fn expire_check_tasks(&mut self) {
            for task in self.check_tasks.expire(self.now()) {
                self.checks.remove(&task.layer, &task.key, task.span_index);
                (self.pool.stats_handle()).check_failed(
                    &task.key.to_string(),
                    &format!(
                        "not finished within {} s of being received",
                        crate::check_tasks::TASK_TIMEOUT_SECONDS
                    ),
                );
            }
        }

        /// Applies every report so far and carries out what is due.
        fn pump(&mut self) {
            let mut actions = Vec::new();
            while let Ok(msg) = self.rx.try_recv() {
                actions.extend(self.apply(msg));
            }
            self.refresh_plan();
            let now = self.now();
            actions.extend(self.coordinator.poll(now));
            while !actions.is_empty() {
                for a in std::mem::take(&mut actions) {
                    self.execute(a);
                }
                actions = self.coordinator.poll(self.now());
            }
            self.expire_check_tasks();
            self.ask_check_tasks();
        }

        fn execute(&mut self, action: Action) {
            // Input work on the pool needs the origin (section 10.3).
            if let Some(origin) = self.coordinator.origin_utc_ms() {
                *self.inputs.origin.lock().expect("origin") = Some(origin);
            }
            // A partial completion draws the tile: its waiting jobs go before
            // every job with nothing drawn (`rendering.md` section 7 item 6).
            if matches!(&action, Action::Complete(c) if c.partial) {
                self.follow_wanted();
            }
            match action {
                Action::Directions(keys) => {
                    let t = directions_time(
                        self.wanted_utc_ms,
                        self.coordinator.origin_utc_ms(),
                        self.client.now_utc_ms(),
                    );
                    let client = self.client.clone();
                    let tx = self.tx.clone();
                    self.handle.spawn(async move {
                        let r = client
                            .directions(t, &keys)
                            .await
                            .map_err(|e| format!("{e:#}"));
                        let _ = tx.send(Internal::Directions(keys, r));
                    });
                }
                Action::Stream {
                    key,
                    layer,
                    address,
                    sha256,
                } => {
                    let client = self.client.clone();
                    let cache = self.cache.clone();
                    let tx = self.tx.clone();
                    let resolver = self.pool.input_resolver();
                    self.handle.spawn(async move {
                        let result =
                            shared_stream(&resolver, &client, cache, key, address, sha256).await;
                        let _ = tx.send(Internal::Stream {
                            key,
                            layer,
                            address,
                            sha256,
                            result,
                        });
                    });
                }
                Action::Read {
                    key,
                    layer,
                    address,
                    correction,
                } => {
                    let client = self.client.clone();
                    let cache = self.cache.clone();
                    let tx = self.tx.clone();
                    let resolver = self.pool.input_resolver();
                    self.handle.spawn(async move {
                        let result =
                            shared_read(&resolver, &client, cache, key, address, correction).await;
                        let _ = tx.send(Internal::Read {
                            key,
                            layer,
                            address,
                            result,
                        });
                    });
                }
                Action::Compute {
                    key,
                    layer,
                    job,
                    priority,
                } => {
                    let mut job = *job;
                    let tx = self.tx.clone();
                    let address = job.address;
                    // A layer with inputs takes its slots and frame records
                    // from the build (section 10).
                    let records = Arc::clone(&self.inputs.records.lock().expect("records"));
                    let origin = self.coordinator.origin_utc_ms().unwrap_or(0);
                    if let Err(e) = self.build.complete_job(&mut job, origin, &records) {
                        let _ = tx.send(Internal::Compute {
                            key,
                            layer,
                            address,
                            result: Err(WorkerError::permanent(format!("{e:#}"))),
                        });
                        return;
                    }
                    self.pool.submit(job, priority, move |result| {
                        let _ = tx.send(Internal::Compute {
                            key,
                            layer,
                            address,
                            result,
                        });
                    });
                }
                Action::Complete(done) => match done.key {
                    ChunkKey::Registry => self.out.push(FetchEvent::Registry(Ok(done
                        .sections
                        .into_iter()
                        .map(|a| a.bytes)
                        .collect()))),
                    ChunkKey::Cell(key) => {
                        let Some(extent) = self.extents.remove(&key) else {
                            return;
                        };
                        let round_trip =
                            Duration::from_secs_f64((self.now() - done.requested_at).max(0.0));
                        let bytes = done.sections.iter().map(|s| s.len() as u64).sum();
                        let tx = self.tx.clone();
                        let generation = self.layer_maps.len();
                        self.decoding += 1;
                        self.handle.spawn_blocking(move || {
                            gx_worker::lower_this_thread();
                            let outcome =
                                cell_from_arrived(&key, &done.sections, &done.layers, extent);
                            let _ = tx.send(Internal::Event(
                                generation,
                                FetchEvent::Completed {
                                    key,
                                    outcome,
                                    bytes,
                                    round_trip,
                                },
                            ));
                        });
                    }
                    ChunkKey::Surface(key) => {
                        let bytes = done.sections.iter().map(|s| s.len() as u64).sum();
                        let tx = self.tx.clone();
                        let generation = self.layer_maps.len();
                        let kinds = self.build.layer_kinds();
                        self.decoding += 1;
                        self.handle.spawn_blocking(move || {
                            gx_worker::lower_this_thread();
                            let sections: Vec<Arc<[u8]>> =
                                done.sections.iter().map(|a| a.bytes.clone()).collect();
                            let outcome = crate::tiles::decode_tile_timed(
                                &key,
                                &sections,
                                &done.layers,
                                &kinds,
                            )
                            .map(|d| d.waiting_on(done.waiting));
                            let _ = tx.send(Internal::Event(
                                generation,
                                FetchEvent::Surface {
                                    key,
                                    outcome,
                                    partial: done.partial,
                                    bytes,
                                },
                            ));
                        });
                    }

                    ChunkKey::Frame(_) => {}
                },
                Action::Failed { key, reason } => match key {
                    ChunkKey::Registry => self.out.push(FetchEvent::Registry(Err(reason))),
                    ChunkKey::Cell(key) => {
                        self.extents.remove(&key);
                        self.out.push(FetchEvent::Completed {
                            key,
                            outcome: FetchOutcome::Invalid(reason),
                            bytes: 0,
                            round_trip: Duration::ZERO,
                        });
                    }
                    ChunkKey::Surface(key) => self.out.push(FetchEvent::Surface {
                        key,
                        outcome: Err(reason),
                        partial: false,
                        bytes: 0,
                    }),
                    // The renderer never asks for a frame key: frame
                    // records come from the build (section 10.2).
                    ChunkKey::Frame(_) => {}
                },
            }
        }

        fn take_events(&mut self) -> Vec<FetchEvent> {
            let events = std::mem::take(&mut self.out);
            self.tally.record(&events);
            events
        }

        /// Every event so far, without waiting.
        pub fn drain(&mut self) -> Vec<FetchEvent> {
            self.pump();
            self.take_events()
        }

        /// Waits up to `timeout` for at least one event, then drains.
        pub fn wait(&mut self, timeout: Duration) -> Vec<FetchEvent> {
            let deadline = Instant::now() + timeout;
            loop {
                self.pump();
                if !self.out.is_empty() {
                    return self.take_events();
                }
                let now = Instant::now();
                if now >= deadline {
                    return Vec::new();
                }
                let mut wait = deadline - now;
                if let Some(t) = self.coordinator.next_wake() {
                    let due = Duration::from_secs_f64((t - self.now()).max(0.0));
                    wait = wait.min(due.max(Duration::from_millis(1)));
                }
                if let Ok(msg) = self.rx.recv_timeout(wait) {
                    let actions = self.apply(msg);
                    for a in actions {
                        self.execute(a);
                    }
                }
            }
        }

        /// Waits up to `timeout` until at least one event can be drained,
        /// without taking it: the next [`Fetcher::drain`] gets it.
        pub fn wait_for_events(&mut self, timeout: Duration) {
            let deadline = Instant::now() + timeout;
            loop {
                self.pump();
                let now = Instant::now();
                if !self.out.is_empty() || now >= deadline {
                    return;
                }
                let mut wait = deadline - now;
                if let Some(t) = self.coordinator.next_wake() {
                    let due = Duration::from_secs_f64((t - self.now()).max(0.0));
                    wait = wait.min(due.max(Duration::from_millis(1)));
                }
                if let Ok(msg) = self.rx.recv_timeout(wait) {
                    let actions = self.apply(msg);
                    for a in actions {
                        self.execute(a);
                    }
                }
            }
        }

        /// `true` while any key is in flight or being decoded.
        pub fn busy(&self) -> bool {
            self.coordinator.in_flight() > 0 || self.decoding > 0
        }

        /// The totals over every finished request this session, the
        /// directions loop, and the worker.
        pub fn stats(&self) -> FetcherStats {
            FetcherStats {
                tally: self.tally,
                directions: self.coordinator.stats(),
                worker: self.pool.stats(),
            }
        }

        /// Compute jobs waiting for a worker thread now.
        pub fn compute_waiting(&self) -> usize {
            self.pool.waiting()
        }

        /// The worker's counters, shared: what a flight report reads off
        /// the frame thread.
        pub fn worker_stats(&self) -> Arc<WorkerStats> {
            self.pool.stats_handle()
        }

        /// The totals over every finished cell request this session.
        pub fn tally(&self) -> FetchTally {
            self.tally
        }

        /// Section bytes received for cells this session.
        pub fn bytes_fetched(&self) -> u64 {
            self.tally.bytes
        }

        /// Time to complete the latest finished cell request.
        pub fn last_round_trip(&self) -> Option<Duration> {
            self.tally.last_round_trip
        }

        /// Loads the frame registry (`client-compute.md`, the registry is
        /// just another key): asks for it like any key, waits up to
        /// `deadline` for every layer's registry section, and builds the
        /// frame system from their union with the build's layer depths. The
        /// integrator starts only after this.
        pub fn load_registry(&mut self, deadline: Duration) -> Result<FrameSystem> {
            // Frame records come from the build by hash, before anything
            // runs: a layer with a frames slot passes them to its module,
            // for the registry key too (section 10.2).
            let records = self
                .handle
                .block_on(frame_records(&self.client, self.cache.as_deref()))?;
            let by_hash: crate::protocol::FrameRecords = records
                .iter()
                .map(|(_, b)| (sha256(b), Arc::clone(b)))
                .collect();
            *self.inputs.records.lock().expect("records") = Arc::new(by_hash.clone());
            // With the origin known, every key is decided from the build
            // (`client-compute.md` section 2.4): the epoch indexes are read
            // by hash first. A hub that sets the origin only on the first
            // directions request keeps the directions loop.
            if let Some(origin) = self.client.clock().origin_utc_ms() {
                // The corrections at startup: the kept copy, else read
                // once now (`client-compute.md` section 2.7); a failure is
                // logged and read again in the background.
                if self.client.corrections().1 == 0 {
                    if let Err(e) = self.handle.block_on(self.client.refresh_corrections()) {
                        tracing::warn!("{e:#}");
                    }
                }
                let epochs = self.handle.block_on(epoch_indexes(
                    &self.client,
                    self.cache.as_deref(),
                    &self.build,
                ))?;
                let mut plan = crate::plan::Plan::new((*self.build).clone(), origin);
                plan.records = by_hash;
                plan.epochs = epochs;
                *self.inputs.origin.lock().expect("origin") = Some(origin);
                self.coordinator.set_plan(plan);
                self.corrections_seen = u64::MAX;
                self.refresh_plan();
            }
            self.request_registry();
            let start = Instant::now();
            loop {
                let left = deadline.saturating_sub(start.elapsed());
                if left.is_zero() {
                    return Err(anyhow!(
                        "the registry did not arrive within {} s",
                        deadline.as_secs_f64()
                    ));
                }
                for e in self.wait(left.min(Duration::from_millis(200))) {
                    if let FetchEvent::Registry(r) = e {
                        let sections = r.map_err(|e| anyhow!("registry: {e}"))?;
                        crate::protocol::check_frame_records(&sections, &records).map_err(|e| {
                            tracing::error!("refusing the build: {e}");
                            anyhow!("refusing the build: {e}")
                        })?;
                        let system =
                            crate::protocol::frame_system_from_registries(&sections, &self.build)?;
                        tracing::info!(frames = system.tree().frames().len(), "registry loaded");
                        return Ok(system);
                    }
                }
            }
        }
    }

    /// Every frame record the build lists (`client-compute.md` section
    /// 10.2), as `(frame id, bytes)`: the local cache if it holds bytes
    /// with the right hash, else `GET /frame-record/{hash}` from the edge,
    /// checked against the hash and cached like any content-addressed
    /// bytes. Fails for a record that is missing or does not hash to its
    /// name.
    pub async fn frame_records(
        client: &HubClient,
        cache: Option<&DiskCache>,
    ) -> Result<Vec<(u64, Arc<[u8]>)>> {
        let mut out = Vec::new();
        for (frame_id, hash) in client.build().frame_record_hashes()? {
            let name = to_hex(&hash);
            let kind = BlobKind::FrameRecord;
            let cached = cache
                .and_then(|c| c.get(kind, &name))
                .filter(|b| check_blob(kind, &hash, b).is_ok());
            let bytes = match cached {
                Some(b) => b,
                None => {
                    let b = client
                        .get_blob(kind, &name)
                        .await?
                        .ok_or_else(|| anyhow!("frame record {name} is not stored"))?;
                    check_blob(kind, &hash, &b).map_err(|e| anyhow!("frame record {name}: {e}"))?;
                    if let Some(c) = cache {
                        if let Err(e) = c.put(kind, &name, &b) {
                            tracing::warn!(name, "could not cache the frame record: {e}");
                        }
                    }
                    b
                }
            };
            out.push((frame_id, Arc::from(bytes)));
        }
        Ok(out)
    }

    /// The epoch index of every epoch layer of `build` (`client-compute.md`
    /// section 5.4), by hash: the local cache if it holds bytes with the
    /// right hash, else `{sourceStorageUrl}epochs/{hash}`, checked against
    /// the hash, decoded by the core library, and cached. Fails for an
    /// index that is missing or malformed.
    pub async fn epoch_indexes(
        client: &HubClient,
        cache: Option<&DiskCache>,
        build: &crate::protocol::BuildDescription,
    ) -> Result<BTreeMap<[u8; 32], gx_core::epochs::EpochIndex>> {
        let mut out = BTreeMap::new();
        for hash in crate::plan::Plan::epoch_hashes(build)? {
            let name = to_hex(&hash);
            let kind = BlobKind::Epochs;
            let cached = cache
                .and_then(|c| c.get(kind, &name))
                .filter(|b| check_blob(kind, &hash, b).is_ok());
            let bytes = match cached {
                Some(b) => b,
                None => {
                    let b = client
                        .get_blob(kind, &name)
                        .await?
                        .ok_or_else(|| anyhow!("epoch index {name} is not stored"))?;
                    check_blob(kind, &hash, &b).map_err(|e| anyhow!("epoch index {name}: {e}"))?;
                    if let Some(c) = cache {
                        if let Err(e) = c.put(kind, &name, &b) {
                            tracing::warn!(name, "could not cache the epoch index: {e}");
                        }
                    }
                    b
                }
            };
            let index =
                gx_core::epochs::decode(&bytes).map_err(|e| anyhow!("epoch index {name}: {e}"))?;
            out.insert(hash, index);
        }
        Ok(out)
    }

    /// [`read_section`] under the address's flight in the worker's shared
    /// input resolver, as [`shared_stream`] does for streams.
    async fn shared_read(
        resolver: &gx_worker::InputResolver,
        client: &HubClient,
        cache: Option<Arc<DiskCache>>,
        key: ChunkKey,
        address: [u8; 32],
        correction: Option<(String, [u8; 32])>,
    ) -> StreamResult {
        let _flight = resolver.flights().acquire(&address, 0.0, |_| {}).await;
        if let Some(bytes) = resolver.remembered(&address) {
            let current = correction
                .as_ref()
                .is_none_or(|(_, h)| sha256(&bytes) == *h);
            if current {
                if let Ok(a) = decode_checked(key, bytes.to_vec()).await {
                    return StreamResult::Bytes(a, Origin::Cache);
                }
            }
        }
        let result = read_section(client, cache, key, address, correction).await;
        if let StreamResult::Bytes(a, _) = &result {
            resolver.remember(&address, a.bytes.clone());
        }
        result
    }

    /// [`decode_arrived`], and for the registry key the library validator
    /// too: a section from storage passes the validator against its key
    /// before it is drawn or cached (`client-compute.md` section 2.4).
    async fn decode_checked(key: ChunkKey, bytes: Vec<u8>) -> Result<Arrived, String> {
        if matches!(key, ChunkKey::Cell(_)) {
            return decode_arrived(key, bytes).await;
        }
        let bytes: Arc<[u8]> = Arc::from(bytes);
        let raw = bytes.clone();
        tokio::task::spawn_blocking(move || {
            gx_worker::lower_this_thread();
            gx_worker::job::check_section(&key, &raw).map_err(|e| e.message)
        })
        .await
        .map_err(|e| format!("validating task: {e}"))??;
        Ok(Arrived::raw(bytes))
    }

    /// Reads a section decided from the build (`client-compute.md` section
    /// 2.4): the local cache by address, else `{storageUrl}sections/{address}`
    /// through the CDN, or for a correction its object, checked against
    /// its hash (a cached copy that differs is deleted). Bytes from
    /// storage pass the library validator against `key`, then are cached by
    /// address. `404` is [`StreamResult::NotFound`]: the coordinator
    /// computes the section.
    async fn read_section(
        client: &HubClient,
        cache: Option<Arc<DiskCache>>,
        key: ChunkKey,
        address: [u8; 32],
        correction: Option<(String, [u8; 32])>,
    ) -> StreamResult {
        let name = to_hex(&address);
        if let Some(c) = &cache {
            let (c2, n2) = (c.clone(), name.clone());
            let cached = tokio::task::spawn_blocking(move || {
                gx_worker::lower_this_thread();
                c2.get(BlobKind::Section, &n2)
            })
            .await
            .ok()
            .flatten();
            if let Some(bytes) = cached {
                let stale = correction
                    .as_ref()
                    .is_some_and(|(_, h)| sha256(&bytes) != *h);
                if stale {
                    tracing::debug!(name, "deleting a cached section the corrections replace");
                    c.remove(BlobKind::Section, &name);
                } else {
                    match decode_checked(key, bytes).await {
                        Ok(a) => return StreamResult::Bytes(a, Origin::Cache),
                        Err(e) => {
                            tracing::warn!(name, "dropping a damaged cached section: {e}");
                            c.remove(BlobKind::Section, &name);
                        }
                    }
                }
            }
        }
        let read = match &correction {
            Some((object, _)) => client.read_object(object).await,
            None => client.read_section(&key, &address).await,
        };
        let bytes = match read {
            Ok(Some(b)) => b,
            Ok(None) => return StreamResult::NotFound,
            Err(e) => return StreamResult::Failed(format!("{e:#}")),
        };
        if let Some((object, h)) = &correction {
            if sha256(&bytes) != *h {
                return StreamResult::Failed(format!("{object} does not hash to {}", to_hex(h)));
            }
        }
        match decode_checked(key, bytes).await {
            Ok(a) => {
                if let Some(c) = cache {
                    let (n2, b2) = (name.clone(), a.bytes.clone());
                    let _ = tokio::task::spawn_blocking(move || {
                        gx_worker::lower_this_thread();
                        if let Err(e) = c.put(BlobKind::Section, &n2, &b2) {
                            tracing::warn!(name = n2, "could not cache the section: {e}");
                        }
                    })
                    .await;
                }
                StreamResult::Bytes(a, Origin::Edge)
            }
            // Refused by the validator: computed instead, as if storage had
            // none (`client-compute.md` section 2.4).
            Err(e) => {
                tracing::warn!(name, "a section from storage is invalid, computing it: {e}");
                StreamResult::NotFound
            }
        }
    }

    /// Decodes a cell's section on a blocking task: the one validation it
    /// gets (`rendering.md` 3.5). The registry key is passed through as
    /// bytes; [`crate::protocol::frame_system_from_registries`] decodes it.
    async fn decode_arrived(key: ChunkKey, bytes: Vec<u8>) -> Result<Arrived, String> {
        let bytes: Arc<[u8]> = Arc::from(bytes);
        let ChunkKey::Cell(cell) = key else {
            return Ok(Arrived::raw(bytes));
        };
        let raw = bytes.clone();
        tokio::task::spawn_blocking(move || {
            gx_worker::lower_this_thread();
            timed!(CELL_DECODE, gx_core::matter::decode(&cell, &raw))
                .map(|s| Arrived {
                    bytes: raw.clone(),
                    decoded: Some(Arc::new(s)),
                })
                .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("decoding task: {e}"))?
    }

    /// [`stream_section`] under the address's flight in the worker's
    /// shared input resolver (`client-compute.md` section 10.3): a `ready`
    /// section being streamed as an input is waited for and taken from
    /// memory, not downloaded a second time, and one streamed here is
    /// remembered for input work.
    async fn shared_stream(
        resolver: &gx_worker::InputResolver,
        client: &HubClient,
        cache: Option<Arc<DiskCache>>,
        key: ChunkKey,
        address: [u8; 32],
        expected: [u8; 32],
    ) -> StreamResult {
        let _flight = resolver.flights().acquire(&address, 0.0, |_| {}).await;
        if let Some(bytes) = resolver.remembered(&address) {
            if sha256(&bytes) == expected {
                if let Ok(a) = decode_arrived(key, bytes.to_vec()).await {
                    return StreamResult::Bytes(a, Origin::Cache);
                }
            }
        }
        let result = stream_section(client, cache, key, address, expected).await;
        if let StreamResult::Bytes(a, _) = &result {
            resolver.remember(&address, a.bytes.clone());
        }
        result
    }

    /// Gets a stored section: the local cache if it holds a valid copy,
    /// else the edge, caching what comes back once it has decoded. Each
    /// section is decoded, and so validated, once on its way in, off the
    /// frame thread.
    async fn stream_section(
        client: &HubClient,
        cache: Option<Arc<DiskCache>>,
        key: ChunkKey,
        address: [u8; 32],
        expected: [u8; 32],
    ) -> StreamResult {
        let name = to_hex(&address);
        if let Some(c) = &cache {
            let (c2, n2) = (c.clone(), name.clone());
            let cached = tokio::task::spawn_blocking(move || {
                gx_worker::lower_this_thread();
                c2.get(BlobKind::Section, &n2)
            })
            .await
            .ok()
            .flatten();
            if let Some(bytes) = cached {
                if sha256(&bytes) != expected {
                    // Another version: computed here, or replaced by the
                    // hub after a dispute. The stored one wins.
                    tracing::debug!(name, "discarding a cached section of another version");
                    c.remove(BlobKind::Section, &name);
                } else {
                    match decode_arrived(key, bytes).await {
                        Ok(a) => return StreamResult::Bytes(a, Origin::Cache),
                        Err(e) => {
                            tracing::warn!(name, "dropping a damaged cached section: {e}");
                            c.remove(BlobKind::Section, &name);
                        }
                    }
                }
            }
        }
        match client.get_section(&address, &expected).await {
            Ok(Some(bytes)) if sha256(&bytes) != expected => StreamResult::Failed(format!(
                "section {name} from the edge does not hash to {}",
                to_hex(&expected)
            )),
            Ok(Some(bytes)) => match decode_arrived(key, bytes).await {
                Ok(a) => {
                    if let Some(c) = cache {
                        let (n2, b2) = (name.clone(), a.bytes.clone());
                        let _ = tokio::task::spawn_blocking(move || {
                            gx_worker::lower_this_thread();
                            if let Err(e) = c.put(BlobKind::Section, &n2, &b2) {
                                tracing::warn!(name = n2, "could not cache the section: {e}");
                            }
                        })
                        .await;
                    }
                    StreamResult::Bytes(a, Origin::Edge)
                }
                Err(e) => {
                    StreamResult::Failed(format!("section {name} from the edge is invalid: {e}"))
                }
            },
            Ok(None) => StreamResult::NotFound,
            Err(e) => StreamResult::Failed(format!("{e:#}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(d: u8, x: u32, y: u32, z: u32) -> CellKey {
        CellKey::new(5, d, x, y, z).unwrap()
    }

    fn sel(keys: &[CellKey]) -> Vec<SelectedCell> {
        keys.iter()
            .enumerate()
            .map(|(i, &key)| SelectedCell {
                key,
                projected_px: i as f64,
            })
            .collect()
    }

    fn ready() -> FetchOutcome {
        use gx_core::matter::{Sample, Samples, State};
        use gx_core::units::{Attenuation, Density, Kelvin, Ratio};
        let s = Section::new(
            key(0, 0, 0, 0),
            Vec3::zero(),
            Meters::new(1.0),
            1,
            Samples::filled(
                1,
                Sample {
                    density: Density::new(1.0),
                    state: State::Solid,
                    temperature: Kelvin::new(1.0),
                    albedo: [Ratio::new(0.0); 3],
                    roughness: Ratio::new(0.0),
                    attenuation: Attenuation::new(0.0),
                    radiating_temperature: Kelvin::new(1.0),
                    occupancy: Ratio::new(1.0),
                },
            ),
        )
        .unwrap();
        FetchOutcome::Decoded(Some(Arc::new(ReadyCell::new(s))))
    }

    #[test]
    fn requests_are_capped_and_prioritized() {
        let mut c = CellCache::new();
        let n = MAX_IN_FLIGHT as u32 + 8;
        let keys: Vec<CellKey> = (0..n).map(|i| key(12, i, 0, 0)).collect();
        c.set_cells(sel(&keys));
        let first = c.take_requests(0.0);
        assert_eq!(first.len(), MAX_IN_FLIGHT);
        // Largest projected size first: the last keys had the largest.
        assert_eq!(first[0], keys[n as usize - 1]);
        assert!(c.take_requests(0.0).is_empty());
        c.complete(first[0], FetchOutcome::Decoded(None), 0.1);
        assert_eq!(c.take_requests(0.1).len(), 1);
        assert_eq!(c.counts().in_flight, MAX_IN_FLIGHT);
    }

    #[test]
    fn ancestors_of_selected_cells_are_kept() {
        let mut c = CellCache::new();
        let parent = key(3, 1, 1, 1);
        let child = key(4, 2, 2, 2);
        let other = key(3, 5, 5, 5);
        c.set_cells(sel(&[parent, other]));
        c.complete(parent, ready(), 0.0);
        c.complete(other, ready(), 0.0);
        // The parent is refined: its child is selected instead.
        c.set_cells(sel(&[child]));
        let gone = c.evict(1000.0);
        assert!(!gone.contains(&parent), "the parent was evicted");
        assert!(gone.contains(&other));
        assert!(c.entry(&parent).is_some());
    }

    #[test]
    fn invalid_cells_are_gone_and_not_asked_again() {
        let mut c = CellCache::new();
        let (a, b) = (key(1, 0, 0, 0), key(1, 1, 0, 0));
        c.set_cells(sel(&[a, b]));
        assert_eq!(c.take_requests(0.0).len(), 2);
        c.complete(a, FetchOutcome::Invalid("x".into()), 0.0);
        c.complete(b, FetchOutcome::Decoded(None), 0.0);
        assert!(c.take_requests(5.0).is_empty());
        assert_eq!(c.state(&a), Some(&CellState::Gone));
        assert_eq!(c.state(&b), Some(&CellState::Empty));
        assert_eq!(c.counts().ready, 1);
    }

    #[test]
    fn tally_counts_requests_bodies_and_round_trips() {
        use std::time::Duration;
        let done = |outcome: FetchOutcome, bytes: u64, ms: u64| FetchEvent::Completed {
            key: key(1, 0, 0, 0),
            outcome,
            bytes,
            round_trip: Duration::from_millis(ms),
        };
        let mut t = FetchTally::default();
        t.record(&[
            done(FetchOutcome::Invalid("x".into()), 0, 30),
            FetchEvent::Registry(Ok(Vec::new())),
            done(ready(), 100, 5),
        ]);
        t.record(&[done(FetchOutcome::Decoded(None), 72, 2)]);
        assert_eq!(t.requests, 3);
        assert_eq!(t.bodies, 2);
        assert_eq!(t.bytes, 172);
        assert_eq!(t.first_round_trip, Some(Duration::from_millis(30)));
        assert_eq!(t.last_round_trip, Some(Duration::from_millis(2)));
    }

    #[test]
    fn directions_time_is_clamped_to_origin_and_now() {
        assert_eq!(directions_time(None, None, 50), 50);
        assert_eq!(directions_time(Some(80), Some(10), 50), 50);
        assert_eq!(directions_time(Some(5), Some(10), 50), 10);
        assert_eq!(directions_time(Some(20), Some(10), 50), 20);
    }

    #[test]
    fn decode_rejects_geometry_that_disagrees_with_the_registry() {
        use gx_core::matter::{encode, Compression};
        let k = key(1, 1, 0, 0);
        let g = k.geometry(Meters::new(8.0));
        let empty = Section::empty(k, g.origin, g.edge).unwrap();
        let bytes = encode(&empty, Compression::None);
        assert_eq!(
            decode_cell(&k, &[&bytes], Meters::new(8.0)),
            FetchOutcome::Decoded(None)
        );
        assert!(matches!(
            decode_cell(&k, &[&bytes], Meters::new(16.0)),
            FetchOutcome::Invalid(_)
        ));
        assert!(matches!(
            decode_cell(&k, &[&[1u8, 2][..]], Meters::new(8.0)),
            FetchOutcome::Invalid(_)
        ));
        let none: [&[u8]; 0] = [];
        assert_eq!(
            decode_cell(&k, &none, Meters::new(8.0)),
            FetchOutcome::Decoded(None)
        );
    }

    #[test]
    fn a_section_with_a_wrong_cell_edge_is_refused() {
        use gx_core::matter::{encode, Compression};
        let k = key(1, 1, 0, 0);
        let g = k.geometry(Meters::new(8.0));
        let wrong = Meters::new(g.edge.value() * (1.0 + f64::EPSILON));
        let section = Section::empty(k, g.origin, wrong).unwrap();
        let bytes = encode(&section, Compression::None);
        match decode_cell(&k, &[&bytes], Meters::new(8.0)) {
            FetchOutcome::Invalid(reason) => {
                assert!(reason.contains("geometry"), "{reason}")
            }
            other => panic!("drawn: {other:?}"),
        }
    }

    #[test]
    fn eviction_by_age() {
        let mut c = CellCache::new();
        let a = key(1, 0, 0, 0);
        c.set_cells(sel(&[a]));
        c.take_requests(0.0);
        c.complete(a, ready(), 0.0);
        c.set_cells(Vec::new());
        assert!(c.evict(59.0).is_empty());
        assert_eq!(c.evict(60.0), vec![a]);
    }

    #[test]
    fn eviction_over_the_budget_keeps_the_target() {
        // Far more cells than fit: dropping the candidates least recently
        // used first brings the held bytes to the budget, and the target's
        // and pinned cells stay.
        let mut c = CellCache::new();
        let drawn = key(1, 0, 0, 0);
        let pinned = key(0, 0, 0, 0);
        c.pin(pinned, 0.0);
        c.set_cells(sel(&[drawn]));
        c.take_requests(0.0);
        c.complete(drawn, ready(), 0.0);
        c.complete(pinned, ready(), 0.0);
        for i in 0..200u32 {
            let k = CellKey::new(5, 13, i, 0, 0).unwrap();
            c.complete(k, ready(), f64::from(i) * 1e-3);
        }
        let full = c.held_bytes();
        let budget = full / 4;
        let mut items = c.eviction_candidates();
        crate::budget::sort_candidates(&mut items);
        for it in items {
            if c.held_bytes() <= budget {
                break;
            }
            c.drop_cells(&[it.key]);
        }
        assert!(c.held_bytes() <= budget, "{} over {budget}", c.held_bytes());
        assert!(c.loaded(&drawn) && c.loaded(&pinned));
    }

    #[test]
    fn asking_ahead_is_held_over_the_budget() {
        let mut c = CellCache::new();
        let child = key(2, 0, 0, 0);
        c.set_cells(sel(&[child]));
        c.set_hold_ahead(true);
        assert!(
            !c.take_requests(0.0).contains(&child),
            "a cell asked ahead was requested"
        );
        c.set_hold_ahead(false);
        assert!(c.take_requests(0.0).contains(&child));
    }

    #[test]
    fn pinned_cells_are_requested_and_kept() {
        let mut c = CellCache::new();
        let k = key(0, 0, 0, 0);
        assert!(c.pin(k, 0.0));
        assert!(!c.pin(k, 0.0));
        // Not selected, still requested.
        c.set_cells(Vec::new());
        assert_eq!(c.take_requests(0.0), vec![k]);
        c.complete(k, ready(), 0.1);
        c.set_cells(Vec::new());
        assert!(c.evict(1000.0).is_empty());
        assert!(matches!(c.state(&k), Some(CellState::Ready(_))));
        assert_eq!(c.pinned().copied().collect::<Vec<_>>(), vec![k]);
    }

    #[test]
    fn parent_draws_until_every_child_is_ready() {
        let mut c = CellCache::new();
        let parent = key(1, 0, 0, 0);
        let mut kids = parent.children().unwrap();
        kids.sort();
        c.set_cells(sel(&kids));
        // Only the parent is drawable: it stands in for all children.
        let mut drawable: BTreeSet<CellKey> = [parent].into();
        let d = |c: &CellCache, s: &BTreeSet<CellKey>| c.draw_set(|k| s.contains(k));
        assert_eq!(d(&c, &drawable), vec![parent]);
        // Seven of eight children ready: still the parent alone.
        drawable.extend(kids[..7].iter().copied());
        assert_eq!(d(&c, &drawable), vec![parent]);
        // All eight: the children, without the parent.
        drawable.insert(kids[7]);
        assert_eq!(d(&c, &drawable), kids.to_vec());

        // Moving away: the parent is selected but not ready, its children
        // cover it.
        c.set_cells(sel(&[parent]));
        drawable.remove(&parent);
        assert_eq!(d(&c, &drawable), kids.to_vec());
        // Nothing drawable anywhere: nothing drawn.
        assert!(d(&c, &BTreeSet::new()).is_empty());
    }

    #[test]
    fn face_neighbors_at_the_same_depth() {
        let k = key(2, 0, 1, 3);
        assert_eq!(
            face_neighbor_keys(&k),
            [
                None,
                Some(key(2, 1, 1, 3)),
                Some(key(2, 0, 0, 3)),
                Some(key(2, 0, 2, 3)),
                Some(key(2, 0, 1, 2)),
                None,
            ]
        );
        assert_eq!(face_neighbor_keys(&key(0, 0, 0, 0)), [None; 6]);

        let mut c = CellCache::new();
        c.set_cells(sel(&[k, key(2, 1, 1, 3), key(2, 0, 0, 3)]));
        c.complete(key(2, 1, 1, 3), ready(), 0.0);
        c.complete(key(2, 0, 0, 3), FetchOutcome::Decoded(None), 0.0);
        // A Ready cell one depth down touching the +y face is not a neighbor.
        c.complete(key(3, 1, 4, 6), ready(), 0.0);
        let n = c.face_neighbors(&k);
        assert!(matches!(n[1], Some((_, NeighborMatter::Ready(_)))));
        assert_eq!(n[2], Some((key(2, 0, 0, 3), NeighborMatter::Empty)));
        assert!(n[0].is_none() && n[3].is_none() && n[4].is_none() && n[5].is_none());

        // The -z neighbor (2, 0, 1, 2) is not cached, but every child of it
        // is fetched and empty: known empty. One child unknown: not.
        let below = key(2, 0, 1, 2).children().unwrap();
        for child in &below[1..] {
            c.complete(*child, FetchOutcome::Decoded(None), 0.0);
        }
        assert!(c.face_neighbors(&k)[4].is_none());
        c.complete(below[0], FetchOutcome::Decoded(None), 0.0);
        assert_eq!(
            c.face_neighbors(&k)[4],
            Some((key(2, 0, 1, 2), NeighborMatter::Empty))
        );
        // An empty ancestor covers everything under it.
        c.complete(key(1, 0, 0, 1), FetchOutcome::Decoded(None), 0.0);
        assert!(c.known_empty(&key(3, 1, 2, 5)));
        assert!(!c.known_empty(&key(3, 1, 2, 3)));
    }

    #[test]
    fn a_composite_of_vacuum_holds_no_matter() {
        use gx_core::matter::{Sample, Samples};
        let k = key(2, 1, 1, 1);
        let zero = Sample::VACUUM;
        let s = Section::new(
            k,
            Vec3::zero(),
            Meters::new(1.0),
            2,
            Samples::filled(2, zero),
        );
        let cell = ReadyCell::new(s.unwrap());
        assert!(!cell.has_matter);
        let mut c = CellCache::new();
        c.complete(k, FetchOutcome::Decoded(Some(Arc::new(cell))), 0.0);
        assert!(c.known_empty(&k));
        assert!(c.known_empty(&key(3, 2, 3, 2)));
        if let FetchOutcome::Decoded(Some(full)) = ready() {
            assert!(full.has_matter);
        }
    }

    /// A solid cell `key` of a 1 m root at resolution 4 with `occupancy`
    /// per sample `(x, y, z)`, vacuum where it is 0.
    fn solid_cell(key: CellKey, occupancy: impl Fn(u32, u32, u32) -> f64) -> ReadyCell {
        use gx_core::matter::{Sample, Samples};
        use gx_core::units::{Attenuation, Density, Kelvin, Ratio};
        let g = key.geometry(Meters::new(1.0));
        let samples = Samples::from_fn(4, |x, y, z| {
            let o = occupancy(x, y, z);
            if o <= 0.0 {
                Sample::VACUUM
            } else {
                Sample {
                    density: Density::new(1000.0 * o),
                    state: State::Solid,
                    temperature: Kelvin::new(300.0),
                    albedo: [Ratio::new(0.5); 3],
                    roughness: Ratio::new(0.5),
                    attenuation: Attenuation::new(0.0),
                    radiating_temperature: Kelvin::new(300.0),
                    occupancy: Ratio::new(o),
                }
            }
        });
        ReadyCell::new(Section::new(key, g.origin, g.edge, 4, samples).unwrap())
    }

    #[test]
    fn refinable_and_asking_ahead_follow_occupancy() {
        let k = key(0, 0, 0, 0);
        // Full everywhere: no surface, nothing below is refinable.
        let full = solid_cell(k, |_, _, _| 1.0);
        assert!(!full.refinable);
        assert_eq!(full.ahead, AheadBits::none());

        // A boundary at x = 2.5 samples: matter below, vacuum above.
        let half = solid_cell(k, |x, _, _| match x {
            0 | 1 => 1.0,
            2 => 0.5,
            _ => 0.0,
        });
        assert!(half.refinable);
        let child = |x, y, z| CellKey::new(5, 1, x, y, z).unwrap();
        // The children on either side of x = 0.5 of the cell hold the
        // crossing within one sample; the predictions are by region, the
        // same for every y and z.
        for (y, z) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert!(half.ahead.predicts(&k, &child(0, y, z)));
            assert!(half.ahead.predicts(&k, &child(1, y, z)));
        }
        // Three depths down: the descendants in the first sample are more
        // than one sample from the crossing.
        let deep = |x| CellKey::new(5, 3, x, 0, 0).unwrap();
        assert!(!half.ahead.predicts(&k, &deep(0)));
        assert!(half.ahead.predicts(&k, &deep(4)));
        assert!(!half.ahead.predicts(&k, &key(4, 0, 0, 0)));

        // Full but for a partly filled sample on the +x face: the boundary
        // lies in that sample's sub-cube, maybe past its center, so the
        // cell and the descendants at that face count as crossing, and
        // those away from it do not.
        let face = solid_cell(k, |x, y, z| if (x, y, z) == (3, 1, 1) { 0.7 } else { 1.0 });
        assert!(face.refinable);
        assert!(face.ahead.predicts(&k, &deep(7)));
        assert!(!face.ahead.predicts(&k, &deep(0)));
        // The same partly filled sample inside the cell holds no crossing.
        let inside = solid_cell(k, |x, y, z| if (x, y, z) == (2, 1, 1) { 0.7 } else { 1.0 });
        assert!(!inside.refinable);
    }

    #[test]
    fn around_parents_are_the_parents_of_the_cells_around() {
        for k in [
            key(3, 0, 0, 0),
            key(3, 5, 2, 7),
            key(3, 4, 3, 3),
            key(1, 1, 0, 1),
        ] {
            let mut brute: Vec<CellKey> = AROUND
                .iter()
                .filter_map(|&o| offset_key(&k, o)?.parent())
                .filter(|p| Some(*p) != k.parent())
                .collect();
            brute.sort();
            brute.dedup();
            let mut fast: Vec<CellKey> = around_parents(&k).into_iter().flatten().collect();
            fast.sort();
            assert_eq!(fast, brute, "{k}");
        }
        assert_eq!(around_parents(&key(0, 0, 0, 0)), [None; 7]);
    }

    /// Every split cell has the 26 cells around it split above too, or
    /// outside the tree: no two leaves that touch differ by more than one
    /// depth.
    fn assert_balanced(tree: &CellTree) {
        for n in &tree.internal {
            for o in AROUND {
                let Some(p) = offset_key(n, o).and_then(|a| a.parent()) else {
                    continue;
                };
                assert!(
                    tree.internal.contains(&p)
                        || !tree.contains(&p) && {
                            // Not in the tree at all: no ancestor is a leaf.
                            let mut up = p.parent();
                            let mut leaf = false;
                            while let Some(a) = up {
                                leaf |= tree.leaves.contains(&a);
                                up = a.parent();
                            }
                            !leaf
                        },
                    "{n} is split next to the leaf holding {p}"
                );
            }
        }
    }

    #[test]
    fn balance_splits_only_what_the_rule_needs() {
        // Two chains of splits toward two points, each to depth 7: as
        // unbalanced as a tree can be.
        let mut leaves: CellSet = CellSet::default();
        let mut cells = vec![key(0, 0, 0, 0)];
        for target in [[5u32, 100, 77], [126, 3, 64]] {
            let mut n = key(0, 0, 0, 0);
            for d in 1..=7u8 {
                let shift = 7 - d;
                for c in n.children().unwrap() {
                    cells.push(c);
                }
                n = key(
                    d,
                    target[0] >> shift,
                    target[1] >> shift,
                    target[2] >> shift,
                );
            }
        }
        let tree0 = CellTree::from_leaves(cells.iter().copied());
        for k in &cells {
            if !tree0.internal.contains(k) {
                leaves.insert(*k);
            }
        }
        let mut tree = CellTree::from_leaves(leaves.iter().copied());
        let before = tree.leaves.len();
        balance_target(&mut tree);
        assert_balanced(&tree);
        assert!(tree.leaves.len() > before);
        // Balancing again changes nothing.
        let again = tree.clone();
        balance_target(&mut tree);
        assert_eq!(tree.leaves, again.leaves);
        // Every leaf of the balanced tree lies in a leaf of the original or
        // is one of its leaves: balancing only splits.
        for l in &tree.leaves {
            let mut up = Some(*l);
            let mut found = false;
            while let Some(a) = up {
                found |= leaves.contains(&a);
                up = a.parent();
            }
            assert!(found, "{l}");
        }
    }

    #[test]
    fn an_ancestor_stand_in_hides_the_cells_below_it() {
        let mut c = CellCache::new();
        let parent = key(1, 0, 0, 0);
        let mut kids = parent.children().unwrap();
        kids.sort();
        // One child is split further: its children are selected too.
        let mut grand = kids[0].children().unwrap();
        grand.sort();
        let lone = grand[0];
        let mut selected: Vec<CellKey> = kids[1..].to_vec();
        selected.extend(grand);
        selected.sort();
        c.set_cells(sel(&selected));
        let d = |c: &CellCache, s: &BTreeSet<CellKey>| c.draw_set(|k| s.contains(k));
        // Everything but one grandchild drawable, and the parent: the
        // grandchild's nearest drawable ancestor is the parent, which
        // hides every selected cell.
        let mut drawable: BTreeSet<CellKey> =
            selected.iter().copied().filter(|k| *k != lone).collect();
        drawable.insert(parent);
        assert_eq!(d(&c, &drawable), vec![parent]);
        // With the split child drawable too, it stands in for its own
        // children alone.
        drawable.insert(kids[0]);
        assert_eq!(d(&c, &drawable), kids.to_vec());
        // A grandchild that is not drawable but whose children all are is
        // covered by them.
        drawable.remove(&kids[0]);
        drawable.extend(lone.children().unwrap());
        let drawn = d(&c, &drawable);
        assert!(!drawn.contains(&parent));
        assert!(!drawn.contains(&lone));
        assert_eq!(drawn.len(), selected.len() - 1 + 8);
    }
}
