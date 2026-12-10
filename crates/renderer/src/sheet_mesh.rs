//! Sheet meshes: a frame's shown sheets drawn over its surface tiles
//! (`rendering.md` section 7 items 3, 4, 9, and 11; `matter-format.md`
//! sections 13.1 and 13.3).
//!
//! A sheet tile belongs to the surface tile of the same key. Each shown,
//! non-empty sheet of a built tile becomes its own mesh on the tile's
//! vertex grid ([`with_sheets`]): positions from the sheet's top by the
//! core library's geometry over the base tile's reference ellipsoid, in
//! `f64` (so shared vertices have equal bits), normals from the top's
//! border ring, and morph targets from the parent's top, exactly as the
//! base surface's ([`crate::tiles::TileGeometry::new`]). A sheet mesh is
//! drawn with the base's index list and index ranges, so it follows its
//! tile through every fallback the base takes.
//!
//! Per vertex a mesh also carries its presence and the parent's, its
//! thickness and the parent's (`gx_core::sheet::below` and `thickness`:
//! what is below a sheet is the highest of the base height and the tops
//! of the earlier shown sheets present there), and its material: albedo,
//! extinction per band from its clarity, roughness, and radiating
//! temperature. The parent's presence and thickness at an odd vertex are
//! the mean of the two even vertices the parent's triangle edge or
//! diagonal joins there, as the morph takes the parent's position.
//!
//! Where a sheet is present at every vertex, own and parent, and hides
//! what is below it (`gx_core::sheet::hides`) at every vertex at the
//! thinner of its own and its parent's thickness, the base and every
//! lower sheet are left out ([`crate::tiles::TileGeometry::base_hidden`],
//! [`SheetMesh::hidden_below`]). Nothing here knows what a sheet is.
//!
//! For seeing through a sheet (`rendering.md` section 7 item 10), each
//! sheet mesh carries its mirror reflectance at normal incidence, and the
//! base and each sheet carry per vertex the optical depth along the normal
//! of the shown sheets above them ([`SheetMesh::depth_above`],
//! [`crate::tiles::TileGeometry::depth_above`]): the shader divides it by
//! `max(n . l, c)` for each light to get `k s_l`.
//!
//! Overlays on a sheet (`rendering.md` section 7 item 13,
//! `matter-format.md` section 12): the shown overlays whose layer targets a
//! sheet layer are composited over that sheet's albedo and roughness per
//! vertex by `gx_core::overlay::composite_material`, in layer order (an
//! AGITATION_ONLY tile leaves them alone). On a fluid sheet the same
//! overlays give per vertex the agitation by
//! `gx_core::overlay::composite_agitation` ([`SheetMesh::agitation`]), its
//! direction reduced to its part along the top (about the reference
//! ellipsoid's normal at the vertex), normalized, or none; a
//! solid sheet ignores agitation. The top is moved by the bands of the
//! pattern (`crate::agitation`) whose cells are at least four of the
//! tile's quads long ([`SheetMesh::displaced_from`], in `vs_sheet`); the
//! roughness used for the mirror reflection grows by the slope of the
//! finer bands' share of the height ([`SheetMesh::mirror_roughness`],
//! [`mirror_roughness`], [`SLOPE_TO_ALPHA`]).

use crate::tiles::{build_grid, parent_corners, TileGeometry};
use gx_core::key::SurfaceKey;
use gx_core::overlay::{self, Agitation, OverlayTile};
use gx_core::sheet::{self, Sheet, SheetTile, State};
use gx_core::surface::{vertex_position, TILE_QUADS, TILE_VERTICES, VERTEX_COUNT};
use std::collections::BTreeSet;
use std::sync::Arc;

/// The floor `c` of the cosines in `s_v = d / max(n . v, c)` and
/// `s_l = d / max(n . l, c)` (`rendering.md` section 7 item 10): a line
/// stays inside a sheet for at most `1 / c`, 20, times its thickness.
/// `COSINE_FLOOR` in `shaders/surface.wgsl` holds the same value.
pub const COSINE_FLOOR: f32 = 0.05;

/// The constant `q` that turns an agitation of root mean square height
/// `h` and length `L` into the GGX `alpha` the shading model uses
/// (`shaders/surface.wgsl`: `alpha = roughness^2`), `alpha = q h / L`
/// (`rendering.md` section 7 item 13: where the shape cannot show, the
/// roughness of the mirror reflection grows by the slope the pattern
/// would have).
///
/// Derivation. The pattern is isotropic with root mean square height `h`
/// and features one length `L` long: a height field `h sqrt 2 cos(k . x)`
/// with `|k| = 2 pi / L` has mean square gradient `|k|^2 h^2`, so its
/// root mean square slope is `s = 2 pi h / L` (a spread of lengths about
/// `L` changes this by a factor of order one). For the Beckmann
/// distribution of microfacet slopes, `alpha^2` is the mean square slope
/// over both axes, so the pattern alone is a surface of `alpha = s`; GGX
/// is used with the Beckmann `alpha` (Walter et al. 2007, which match the
/// two at their peak). Slopes of the pattern and of the stored roughness
/// are independent, so their mean squares add: `alpha'^2 = alpha^2 + s^2`.
/// Hence `q = 2 pi`.
pub const SLOPE_TO_ALPHA: f32 = 2.0 * std::f32::consts::PI;

/// The roughness used for the mirror reflection of a top with roughness
/// `r` agitated by `g` (module docs, [`SLOPE_TO_ALPHA`]): with
/// `alpha = r^2` and `s = q h / L`, `alpha' = min(1, sqrt(alpha^2 + s^2))`
/// and the result `sqrt(alpha')`. `r` itself without agitation (height or
/// length 0).
pub fn mirror_roughness(r: f32, g: &Agitation) -> f32 {
    if g.height <= 0.0 || g.length <= 0.0 {
        return r;
    }
    let alpha = r * r;
    let s = SLOPE_TO_ALPHA * g.height / g.length;
    (alpha * alpha + s * s).sqrt().min(1.0).sqrt()
}

/// A sheet's signed thickness at a vertex, meters
/// ([`SheetMesh::thickness`]): its top less what is below it where it is
/// present, 0 where it is not. `gx_core::sheet::thickness` is this with
/// values below 0 taken as 0.
pub fn signed_thickness(top: f32, below: f32, present: bool) -> f32 {
    if present {
        top - below
    } else {
        0.0
    }
}

/// A box in frame coordinates: its smallest and largest corner, meters.
pub type Bounds = ([f64; 3], [f64; 3]);

/// Even vertices per side of a tile's parent grid, `k` in `0 ..= 32`.
const PARENT_SIDE: usize = TILE_VERTICES / 2 + 1;

/// One shown sheet of a built tile, ready to draw (module docs). Vertex
/// lists are row major, `j` outer, on the tile's grid.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetMesh {
    /// The sheet layer's index.
    pub layer: usize,
    /// The top's vertex positions, frame coordinates, meters.
    pub positions: Vec<[f64; 3]>,
    /// The parent's top at each vertex, as the base's morph targets.
    pub targets: Vec<[f64; 3]>,
    /// Unit normals of the top, frame axes.
    pub normals: Vec<[f32; 3]>,
    /// Unit normals of the parent's top at each vertex.
    pub target_normals: Vec<[f32; 3]>,
    /// Presence per vertex, own and the parent's, 0 to 1: drawn where the
    /// morphed, interpolated value is at least one half.
    pub presence: Vec<[f32; 2]>,
    /// Thickness per vertex, own and the parent's, meters
    /// (`matter-format.md` 13.1), signed ([`signed_thickness`]): the
    /// stored top less what is below it where the sheet is present,
    /// below 0 where the top is under what is below, and 0 where the
    /// sheet is not present. Kept signed so that a top its rhythms lift
    /// above what is below gets its thickness, and so that the thickness
    /// between two vertices crosses 0 where the top meets what is below;
    /// a value below 0 is no thickness ([`SheetMesh::thickness_at`]).
    pub thickness: Vec<[f32; 2]>,
    /// Albedo per vertex, three bands.
    pub albedo: Vec<[f32; 3]>,
    /// Extinction inside the matter per vertex, per band, per meter.
    pub extinction: Vec<[f32; 3]>,
    /// Roughness of the top per vertex, after the shown overlays that
    /// target the sheet (module docs).
    pub roughness: Vec<f32>,
    /// Agitation of the top per vertex after the shown overlays that
    /// target the sheet (`rendering.md` section 7 item 13), its direction
    /// the part along the top, normalized, or zero for none. Empty for a
    /// solid sheet and where no overlay gives any agitation height.
    pub agitation: Vec<Agitation>,
    /// The finest band of the agitation pattern this tile's quads carry,
    /// own and the parent's (`crate::agitation::displaced_from` of the
    /// level's nominal quad length): bands from it up move the top, finer
    /// ones only widen the roughness (`rendering.md` section 7 item 13).
    pub displaced_from: [i32; 2],
    /// The largest agitation height and length over the vertices, meters,
    /// zero without agitation (for the redraw rule).
    pub agitation_peak: [f32; 2],
    /// Radiating temperature of the top per vertex, kelvin.
    pub temperature: Vec<f32>,
    /// Mirror reflectance of the top at normal incidence, from the tile's
    /// refractive index (`gx_core::sheet::mirror_reflectance`).
    pub mirror: f32,
    /// Per vertex, the optical depth along the normal of the shown sheets
    /// above this one, own and the parent's, per band: the sum of their
    /// extinction times thickness, zero where nothing is above
    /// (`rendering.md` section 7 item 10, light below a sheet).
    pub depth_above: Vec<[[f32; 3]; 2]>,
    /// The index, in the tile's sheet meshes, of the earlier shown sheet
    /// with rhythms whose top is what is below this one at some vertex
    /// (the latest such sheet), or `None`: this sheet lies on it there,
    /// so its thickness moves with its own top less that sheet's
    /// (`rendering.md` section 7 item 12: thickness uses the moving
    /// top; what is below moves too).
    pub rides_on: Option<usize>,
    /// Per vertex, how much of what is below it is the top of
    /// [`SheetMesh::rides_on`], own and the parent's, in halves (0, 1,
    /// or 2: the parent's value at an odd vertex is the mean of two even
    /// vertices). Empty when [`SheetMesh::rides_on`] is `None`.
    pub rides: Vec<[u8; 2]>,
    /// Whether this sheet is left out because a sheet above it hides it
    /// over the whole tile (`rendering.md` section 7 item 11).
    pub hidden_below: bool,
    /// Whether the sheet can show anywhere in the tile ([`can_show`],
    /// `rendering.md` section 7 item 9). A mesh that cannot is held but
    /// not drawn: no draw call, no GPU copy, no triangles, nothing in
    /// the tile's drawn bounds.
    pub can_show: bool,
    /// The box holding every position and target ([`top_bounds`]).
    pub bounds: Bounds,
    /// [`SheetMesh::bounds`] of each block of the grid alone
    /// ([`crate::tiles::block_bounds`]); empty for a mesh that cannot
    /// show.
    pub block_bounds: Vec<Bounds>,
    /// The sheet tile's rhythms, `None` when it has none
    /// ([`crate::rhythm`], `rendering.md` section 7 item 12).
    pub rhythms: Option<Arc<crate::rhythm::SheetRhythms>>,
    /// The sheet tile's state (`matter-format.md` 13.1), for `sheetTop`
    /// (`docs/api.md` section 6).
    pub state: State,
}

impl SheetMesh {
    /// Bytes this mesh holds: the struct and each array's capacity.
    pub fn heap_bytes(&self) -> u64 {
        fn cap<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        (std::mem::size_of::<SheetMesh>()
            + cap(&self.positions)
            + cap(&self.targets)
            + cap(&self.normals)
            + cap(&self.target_normals)
            + cap(&self.presence)
            + cap(&self.thickness)
            + cap(&self.albedo)
            + cap(&self.extinction)
            + cap(&self.roughness)
            + cap(&self.agitation)
            + cap(&self.temperature)
            + cap(&self.depth_above)
            + cap(&self.rides)) as u64
    }

    /// The roughness the mirror reflection uses at vertex `v`: the top's
    /// roughness widened by the share of its agitation in the bands the
    /// quads cannot carry ([`mirror_roughness`],
    /// `crate::agitation::undisplaced_height`).
    pub fn mirror_roughness(&self, v: usize) -> f32 {
        match self.agitation.get(v) {
            Some(g) => {
                let fine = crate::agitation::undisplaced_height(
                    f64::from(g.height),
                    f64::from(g.length),
                    self.displaced_from[0],
                );
                let g = Agitation {
                    height: fine as f32,
                    ..*g
                };
                mirror_roughness(self.roughness[v], &g)
            }
            None => self.roughness[v],
        }
    }

    /// The thickness at vertex `v`, own and the parent's, meters: the
    /// signed values, none below 0.
    pub fn thickness_at(&self, v: usize) -> [f32; 2] {
        self.thickness[v].map(|t| t.max(0.0))
    }

    /// How much of what is below vertex `v` moves with
    /// [`SheetMesh::rides_on`], own and the parent's, 0 to 1.
    pub fn rides_at(&self, v: usize) -> [f32; 2] {
        (self.rides.get(v)).map_or([0.0; 2], |r| r.map(|h| f32::from(h) / 2.0))
    }

    /// Whether any band of this mesh's agitation moves its top, own or
    /// the parent's.
    pub fn displaces(&self) -> bool {
        let [h, l] = self.agitation_peak;
        if h <= 0.0 || l <= 0.0 {
            return false;
        }
        let top = crate::agitation::band_weights(f64::from(l))[2].0;
        top >= self.displaced_from[0].min(self.displaced_from[1])
    }
}

/// Whether sheet meshes that cannot show are skipped ([`can_show`]):
/// on unless [`set_skipping`] switched it off.
static SKIPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Switches the skipping of sheet meshes that cannot show on or off for
/// the whole process, for tests that compare the picture with and without
/// it: while off, [`can_show`] answers `true` for every sheet, so every
/// mesh is built and drawn as before the skipping. Applies to meshes
/// built after the call.
pub fn set_skipping(on: bool) {
    SKIPPING.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a sheet can show anywhere in its tile (`rendering.md` section
/// 7 item 9: a sheet is drawn only where it is present and its top is
/// above what is below it). `t` is the sheet tile, `base` the base
/// heights at the tile's vertices (row major, `j` outer) and
/// `parent_base` the parent's at its even vertices, and `lift` the most
/// the top can rise above its stored height anywhere in the tile, meters:
/// [`crate::rhythm::largest_offset`] plus, on a fluid sheet,
/// [`crate::agitation::peak_height`] of the largest agitation height.
///
/// Derivation. A vertex is drawn morphed between its own value and the
/// parent's there (the mean of the parent's two even vertices its edge
/// or diagonal joins), with a factor from its own distance: the sheet's
/// vertex and the base's sit at different heights, so their factors may
/// differ. The drawn top at a vertex is then at most the larger of its own
/// and its parent's stored top plus `lift`, the drawn base at least the
/// smaller of its own and its parent's height, and the drawn presence at
/// most the larger of its own and its parent's. Across a triangle both
/// are interpolated linearly from the vertices, and a linear
/// interpolation never exceeds its vertex values, so vertex checks cover
/// the whole tile. The sheet cannot show when its presence is below one
/// half at every vertex, own and parent, or when the highest possible top
/// is not above the lowest possible base at every vertex. Whatever lies
/// below a sheet is at least the base, so the base alone suffices, and
/// presence and top are checked apart (not vertex by vertex) because a
/// vertex where the sheet is absent with a high top and one where it is
/// present with a low top can still show between them. Always `true`
/// while [`set_skipping`] has the skipping off.
pub fn can_show(t: &SheetTile, base: &[f32], parent_base: &[f32], lift: f64) -> bool {
    if !SKIPPING.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    let q = TILE_QUADS as i64;
    let parent = |f: &dyn Fn(i64, i64) -> f32, i: i64, j: i64| -> f32 {
        let [(k0, m0), (k1, m1)] = parent_corners(i, j);
        0.5 * (f(k0, m0) + f(k1, m1))
    };
    let presence =
        |k: i64, m: i64| f32::from(t.parent_presence[k as usize + PARENT_SIDE * m as usize]);
    let parent_base_at = |k: i64, m: i64| parent_base[k as usize + PARENT_SIDE * m as usize];
    let parent_top = |k: i64, m: i64| t.parent_top(k, m);
    let mut present = false;
    let mut above = false;
    for j in 0..=q {
        for i in 0..=q {
            let v = i as usize + TILE_VERTICES * j as usize;
            let p = f32::from(t.presence[v]).max(parent(&presence, i, j));
            present |= 2.0 * p >= 255.0;
            let top = f64::from(t.top(i, j).max(parent(&parent_top, i, j))) + lift;
            let low = base[v].min(parent(&parent_base_at, i, j));
            above |= top > f64::from(low);
            if present && above {
                return true;
            }
        }
    }
    false
}

/// The base heights of `g` at its vertices and at its parent's even
/// vertices, the frame's lowest height where it has none (a tile decoded
/// without its base heights).
fn base_heights(g: &TileGeometry) -> (Vec<f32>, Vec<f32>) {
    let shape = &g.tile_shape;
    let floor = shape.shape.height_floor as f32;
    let mut base = shape.heights.clone();
    base.resize(VERTEX_COUNT, floor);
    let mut parent = shape.parent_heights.clone();
    parent.resize(PARENT_SIDE * PARENT_SIDE, floor);
    (base, parent)
}

/// Whether sheet `t` of layer `layer` can show anywhere over base `g`
/// with every overlay of `targeted` that targets it shown: [`can_show`]
/// with its rhythm and agitation bound. Hiding an overlay only lowers the
/// bound, so `false` here holds for every hidden set: what a compact
/// tile's bounds leave out (`crate::tiles`).
pub fn can_show_over(g: &TileGeometry, layer: usize, t: &SheetTile, targeted: &Targeted) -> bool {
    let (base, parent) = base_heights(g);
    let lift = crate::rhythm::largest_offset(t)
        + crate::agitation::peak_height(f64::from(agitation_height(layer, t, targeted)));
    can_show(t, &base, &parent, lift)
}

/// The shown overlays of a tile that target a sheet: the targeted sheet
/// layer's index and the overlay tile, in layer order.
pub type Targeted<'a> = [(usize, &'a OverlayTile)];

/// The albedo and roughness of `t` after the overlays of `targeted` that
/// target `layer`, in order, and, for a fluid sheet, its agitation
/// (module docs), with `normals` the unit normals of the reference
/// ellipsoid at the top's vertices.
fn material(
    layer: usize,
    t: &SheetTile,
    normals: &[[f32; 3]],
    targeted: &Targeted,
) -> (Vec<[f32; 3]>, Vec<f32>, Vec<Agitation>) {
    let mine: Vec<&OverlayTile> = (targeted.iter())
        .filter(|(l, _)| *l == layer)
        .map(|(_, o)| *o)
        .collect();
    // The one place sheet albedo becomes `f32`: the core's ratio,
    // `value / 65535` (a version 1 or 2 value `v` is held as `257 v`, so
    // it draws as `v / 255` exactly).
    let mut albedo: Vec<[f32; 3]> = (0..t.albedo.len()).map(|v| t.albedo_at(v)).collect();
    let mut roughness: Vec<f32> = t.roughness.iter().map(|&v| f32::from(v) / 255.0).collect();
    if mine.is_empty() {
        return (albedo, roughness, Vec::new());
    }
    let mut samples = Vec::with_capacity(mine.len());
    for v in 0..albedo.len() {
        samples.clear();
        samples.extend(mine.iter().map(|o| (o.sample(v), o.composites_material())));
        (albedo[v], roughness[v]) = overlay::composite_material(albedo[v], roughness[v], &samples);
    }
    let carries = mine.iter().any(|o| o.agitation.is_some());
    if t.state != State::Fluid || !carries {
        return (albedo, roughness, Vec::new());
    }
    let mut agitation = Vec::with_capacity(albedo.len());
    let mut any = false;
    let mut g_samples = Vec::with_capacity(mine.len());
    for (v, n) in normals.iter().enumerate() {
        g_samples.clear();
        g_samples.extend(mine.iter().map(|o| o.agitation_sample(v)));
        let mut g = overlay::composite_agitation(&g_samples);
        g.direction = along_top(g.direction, *n);
        any |= g.height > 0.0;
        agitation.push(g);
    }
    if !any {
        agitation = Vec::new();
    }
    (albedo, roughness, agitation)
}

/// The largest composited agitation height over the vertices of sheet
/// `t` (layer `layer`) under the overlays of `targeted` that target it,
/// meters, as [`material`] composites it: zero for a solid sheet or
/// without agitation. Cheap: no material is composited.
fn agitation_height(layer: usize, t: &SheetTile, targeted: &Targeted) -> f32 {
    let mine: Vec<&OverlayTile> = (targeted.iter())
        .filter(|(l, _)| *l == layer)
        .map(|(_, o)| *o)
        .collect();
    if t.state != State::Fluid || !mine.iter().any(|o| o.agitation.is_some()) {
        return 0.0;
    }
    let mut samples = Vec::with_capacity(mine.len());
    (0..t.albedo.len()).fold(0.0f32, |h, v| {
        samples.clear();
        samples.extend(mine.iter().map(|o| o.agitation_sample(v)));
        h.max(overlay::composite_agitation(&samples).height)
    })
}

/// The part of `d` along a top with unit normal `n`, normalized, or zero
/// when `d` has none (`matter-format.md` section 12.3).
fn along_top(d: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let dn = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
    let t = [d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]];
    let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let whole = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if whole == 0.0 || len <= 1e-6 * whole {
        return [0.0; 3];
    }
    t.map(|x| x / len)
}

/// The non-empty sheets of `sheets` not in `hidden`, in layer order.
fn shown<'a>(
    sheets: &'a [(usize, Arc<Sheet>)],
    hidden: &BTreeSet<usize>,
) -> Vec<(usize, &'a SheetTile)> {
    (sheets.iter())
        .filter(|(l, _)| !hidden.contains(l))
        .filter_map(|(l, s)| match s.as_ref() {
            Sheet::Tile(t) => Some((*l, t.as_ref())),
            Sheet::Empty(_) => None,
        })
        .collect()
}

/// `g` with a mesh for each sheet of `sheets` (with their layer indices,
/// in layer order) not in `hidden` (module docs), each with the overlays
/// of `targeted` (shown, in layer order) that target it composited over
/// its material. `g` itself when no
/// sheet is shown, so a tile without sheets is drawn as before. Off the
/// frame thread when built ([`crate::tiles::build_tile`]); on it only
/// when the hidden layers change or a sheet arrives.
pub fn with_sheets(
    g: Arc<TileGeometry>,
    sheets: &[(usize, Arc<Sheet>)],
    targeted: &Targeted,
    hidden: &BTreeSet<usize>,
) -> Arc<TileGeometry> {
    let shown = shown(sheets, hidden);
    if shown.is_empty() {
        return g;
    }
    let shape = &g.tile_shape;
    let key = shape.key;
    let (a, c) = (shape.shape.radius_xy, shape.shape.radius_z);
    let q = TILE_QUADS as i64;
    // What is below the next sheet, at the vertices and at the parent's
    // even vertices.
    // A tile decoded without its base heights (no sheet then) has the
    // frame's lowest height below its sheets.
    let (base, parent_base) = base_heights(&g);
    let (mut below, mut parent_below) = (base.clone(), parent_base.clone());
    // Which sheet mesh's top that is (`None`: the base).
    let mut below_from: Vec<Option<usize>> = vec![None; VERTEX_COUNT];
    let mut parent_below_from: Vec<Option<usize>> = vec![None; PARENT_SIDE * PARENT_SIDE];
    let mut meshes: Vec<SheetMesh> = Vec::with_capacity(shown.len());
    let mut hides = Vec::with_capacity(shown.len());
    for (layer, t) in shown {
        let quad = crate::agitation::quad_length(a, key.level);
        let from = crate::agitation::displaced_from(quad);
        let rhythms = crate::rhythm::rhythms_of(t);
        let lift = rhythms
            .as_deref()
            .map_or(0.0, crate::rhythm::largest_offset)
            + crate::agitation::peak_height(f64::from(agitation_height(layer, t, targeted)));
        if !can_show(t, &base, &parent_base, lift) {
            // No mesh data at all: what is below is unchanged (the top is
            // nowhere above the base where present), the sheet adds no
            // thickness and hides nothing.
            hides.push(false);
            meshes.push(SheetMesh {
                layer,
                positions: Vec::new(),
                targets: Vec::new(),
                normals: Vec::new(),
                target_normals: Vec::new(),
                presence: Vec::new(),
                thickness: Vec::new(),
                albedo: Vec::new(),
                extinction: Vec::new(),
                roughness: Vec::new(),
                agitation: Vec::new(),
                displaced_from: [from, from + 1],
                agitation_peak: [0.0; 2],
                temperature: Vec::new(),
                mirror: sheet::mirror_reflectance(t.refractive_index),
                depth_above: Vec::new(),
                rides_on: None,
                rides: Vec::new(),
                hidden_below: false,
                can_show: false,
                bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
                block_bounds: Vec::new(),
                rhythms,
                state: t.state,
            });
            continue;
        }
        let grid = build_grid(&key, a, c, &|i, j| f64::from(t.top(i, j)), &|k, m| {
            f64::from(t.parent_top(k, m))
        });
        let parent_present: Vec<bool> = t
            .parent_presence
            .iter()
            .map(|&p| sheet::present(p))
            .collect();
        let parent_thickness: Vec<f32> = (0..PARENT_SIDE * PARENT_SIDE)
            .map(|p| {
                let (k, m) = ((p % PARENT_SIDE) as i64, (p / PARENT_SIDE) as i64);
                signed_thickness(t.parent_top(k, m), parent_below[p], parent_present[p])
            })
            .collect();
        let mean = |f: &dyn Fn(usize) -> f32, i: i64, j: i64| -> f32 {
            let [(k0, m0), (k1, m1)] = parent_corners(i, j);
            let at = |k: i64, m: i64| k as usize + PARENT_SIDE * m as usize;
            0.5 * (f(at(k0, m0)) + f(at(k1, m1)))
        };
        // The sheet this one lies on (`SheetMesh::rides_on`), from what
        // is below it before its own top is added.
        let moving = |n: &Option<usize>| n.filter(|&n| meshes[n].rhythms.is_some());
        let rides_on = (below_from.iter())
            .chain(&parent_below_from)
            .filter_map(moving)
            .max();
        let rides: Vec<[u8; 2]> = match rides_on {
            None => Vec::new(),
            Some(r) => (0..VERTEX_COUNT)
                .map(|v| {
                    let (i, j) = ((v % TILE_VERTICES) as i64, (v / TILE_VERTICES) as i64);
                    let [(k0, m0), (k1, m1)] = parent_corners(i, j);
                    let at = |k: i64, m: i64| {
                        u8::from(
                            parent_below_from[k as usize + PARENT_SIDE * m as usize] == Some(r),
                        )
                    };
                    [
                        2 * u8::from(below_from[v] == Some(r)),
                        at(k0, m0) + at(k1, m1),
                    ]
                })
                .collect(),
        };
        let index = meshes.len();
        let mut presence = Vec::with_capacity(VERTEX_COUNT);
        let mut thickness = Vec::with_capacity(VERTEX_COUNT);
        let mut extinction = Vec::with_capacity(VERTEX_COUNT);
        let mut hiding = parent_present.iter().all(|&p| p);
        for j in 0..=q {
            for i in 0..=q {
                let v = i as usize + TILE_VERTICES * j as usize;
                let present = sheet::present(t.presence[v]);
                let own = signed_thickness(t.top(i, j), below[v], present);
                let parent = mean(&|p| parent_thickness[p], i, j);
                let parent_presence = mean(&|p| f32::from(t.parent_presence[p]) / 255.0, i, j);
                let k = t.clarity[v].map(sheet::extinction);
                hiding = hiding && present && sheet::hides(k, own.min(parent).max(0.0));
                presence.push([f32::from(t.presence[v]) / 255.0, parent_presence]);
                thickness.push([own, parent]);
                extinction.push(k);
                if own > 0.0 {
                    below_from[v] = Some(index);
                }
                below[v] = sheet::below(below[v], &[(present, t.top(i, j))]);
            }
        }
        for (p, b) in parent_below.iter_mut().enumerate() {
            let (k, m) = ((p % PARENT_SIDE) as i64, (p / PARENT_SIDE) as i64);
            if parent_thickness[p] > 0.0 {
                parent_below_from[p] = Some(index);
            }
            *b = sheet::below(*b, &[(parent_present[p], t.parent_top(k, m))]);
        }
        hides.push(hiding);
        // The direction's part along the top, taken about the reference
        // ellipsoid's normal at the vertex: a function of the position
        // only, so a vertex shared by two tiles of any levels travels
        // alike in both.
        let ups: Vec<[f32; 3]> = (grid.positions.iter())
            .map(|&p| crate::rhythm::up(p, a, c).map(|x| x as f32))
            .collect();
        let (albedo, roughness, agitation) = material(layer, t, &ups, targeted);
        let peak = agitation
            .iter()
            .fold([0.0f32; 2], |m, g| [m[0].max(g.height), m[1].max(g.length)]);
        let block_bounds = crate::tiles::block_bounds(&grid.positions, &grid.targets).to_vec();
        meshes.push(SheetMesh {
            layer,
            positions: grid.positions,
            targets: grid.targets,
            normals: grid.normals,
            target_normals: grid.target_normals,
            presence,
            thickness,
            albedo,
            extinction,
            roughness,
            agitation,
            displaced_from: [from, from + 1],
            agitation_peak: peak,
            temperature: t.temperature.clone(),
            mirror: sheet::mirror_reflectance(t.refractive_index),
            depth_above: Vec::new(),
            rides_on,
            rides,
            hidden_below: false,
            can_show: true,
            block_bounds,
            bounds: grid.bounds,
            rhythms,
            state: t.state,
        });
    }
    for (n, m) in meshes.iter_mut().enumerate() {
        m.hidden_below = hides[n + 1..].iter().any(|&h| h);
    }
    // Optical depth of the sheets above, from the top down: zero above
    // the highest, then each sheet's own added for what is below it.
    let mut depth = vec![[[0.0f32; 3]; 2]; VERTEX_COUNT];
    for m in meshes.iter_mut().rev() {
        // A mesh that cannot show has no thickness and no data.
        if !m.can_show {
            continue;
        }
        m.depth_above = depth.clone();
        for (v, d) in depth.iter_mut().enumerate() {
            let (k, s) = (m.extinction[v], m.thickness_at(v));
            for (side, own) in d.iter_mut().zip(s) {
                for (b, x) in side.iter_mut().zip(k) {
                    *b += x * own;
                }
            }
        }
    }
    Arc::new(TileGeometry {
        tile_shape: Arc::clone(&g.tile_shape),
        albedo: g.albedo.clone(),
        roughness: g.roughness.clone(),
        base_hidden: hides.iter().any(|&h| h),
        depth_above: depth,
        sheets: meshes.into_iter().map(Arc::new).collect(),
    })
}

/// The box holding the top of `t`, own and the parent's, over the
/// reference ellipsoid `(a, c)` of the tile `key`, frame coordinates: what
/// a shown sheet adds to its tile's bounds (`rendering.md` section 7 item
/// 9: a tile's extent for selection, distance, the view cone, and the
/// occluder test includes the tops of its shown sheets). Equal to the
/// bounds of the sheet's mesh ([`SheetMesh::bounds`]), so a compact tile
/// is selected as its built geometry is.
pub fn top_bounds(key: &SurfaceKey, a: f64, c: f64, t: &SheetTile) -> Bounds {
    let mut b = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let q = TILE_QUADS as i64;
    for j in 0..=q {
        for i in 0..=q {
            add(
                &mut b,
                vertex_position(key, i, j, f64::from(t.top(i, j)), a, c),
            );
        }
    }
    for m in 0..=q / 2 {
        for k in 0..=q / 2 {
            let h = f64::from(t.parent_top(k, m));
            add(&mut b, vertex_position(key, 2 * k, 2 * m, h, a, c));
        }
    }
    b
}

/// Widens `b` to hold `p`.
fn add(b: &mut Bounds, p: [f64; 3]) {
    for ((lo, hi), x) in b.0.iter_mut().zip(b.1.iter_mut()).zip(p) {
        *lo = lo.min(x);
        *hi = hi.max(x);
    }
}

/// `b` widened to hold `o`.
pub fn union(mut b: Bounds, o: &Bounds) -> Bounds {
    add(&mut b, o.0);
    add(&mut b, o.1);
    b
}
