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

use crate::tiles::{build_grid, parent_corners, TileGeometry};
use gx_core::key::SurfaceKey;
use gx_core::sheet::{self, Sheet, SheetTile};
use gx_core::surface::{vertex_position, TILE_QUADS, TILE_VERTICES, VERTEX_COUNT};
use std::collections::BTreeSet;
use std::sync::Arc;

/// The floor `c` of the cosines in `s_v = d / max(n . v, c)` and
/// `s_l = d / max(n . l, c)` (`rendering.md` section 7 item 10): a line
/// stays inside a sheet for at most `1 / c`, 20, times its thickness.
/// `COSINE_FLOOR` in `shaders/surface.wgsl` holds the same value.
pub const COSINE_FLOOR: f32 = 0.05;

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
    /// (`matter-format.md` 13.1).
    pub thickness: Vec<[f32; 2]>,
    /// Albedo per vertex, three bands.
    pub albedo: Vec<[f32; 3]>,
    /// Extinction inside the matter per vertex, per band, per meter.
    pub extinction: Vec<[f32; 3]>,
    /// Roughness of the top per vertex.
    pub roughness: Vec<f32>,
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
    /// Whether this sheet is left out because a sheet above it hides it
    /// over the whole tile (`rendering.md` section 7 item 11).
    pub hidden_below: bool,
    /// The box holding every position and target ([`top_bounds`]).
    pub bounds: Bounds,
    /// The sheet tile's rhythms, `None` when it has none
    /// ([`crate::rhythm`], `rendering.md` section 7 item 12).
    pub rhythms: Option<Arc<crate::rhythm::SheetRhythms>>,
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
            + cap(&self.temperature)
            + cap(&self.depth_above)) as u64
    }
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
/// in layer order) not in `hidden` (module docs). `g` itself when no
/// sheet is shown, so a tile without sheets is drawn as before. Off the
/// frame thread when built ([`crate::tiles::build_tile`]); on it only
/// when the hidden layers change or a sheet arrives.
pub fn with_sheets(
    g: Arc<TileGeometry>,
    sheets: &[(usize, Arc<Sheet>)],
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
    let floor = shape.shape.height_floor as f32;
    let mut below = shape.heights.clone();
    below.resize(VERTEX_COUNT, floor);
    let mut parent_below = shape.parent_heights.clone();
    parent_below.resize(PARENT_SIDE * PARENT_SIDE, floor);
    let mut meshes: Vec<SheetMesh> = Vec::with_capacity(shown.len());
    let mut hides = Vec::with_capacity(shown.len());
    for (layer, t) in shown {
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
                sheet::thickness(t.parent_top(k, m), parent_below[p], parent_present[p])
            })
            .collect();
        let mean = |f: &dyn Fn(usize) -> f32, i: i64, j: i64| -> f32 {
            let [(k0, m0), (k1, m1)] = parent_corners(i, j);
            let at = |k: i64, m: i64| k as usize + PARENT_SIDE * m as usize;
            0.5 * (f(at(k0, m0)) + f(at(k1, m1)))
        };
        let mut presence = Vec::with_capacity(VERTEX_COUNT);
        let mut thickness = Vec::with_capacity(VERTEX_COUNT);
        let mut extinction = Vec::with_capacity(VERTEX_COUNT);
        let mut hiding = parent_present.iter().all(|&p| p);
        for j in 0..=q {
            for i in 0..=q {
                let v = i as usize + TILE_VERTICES * j as usize;
                let present = sheet::present(t.presence[v]);
                let own = sheet::thickness(t.top(i, j), below[v], present);
                let parent = mean(&|p| parent_thickness[p], i, j);
                let parent_presence = mean(&|p| f32::from(t.parent_presence[p]) / 255.0, i, j);
                let k = t.clarity[v].map(sheet::extinction);
                hiding = hiding && present && sheet::hides(k, own.min(parent));
                presence.push([f32::from(t.presence[v]) / 255.0, parent_presence]);
                thickness.push([own, parent]);
                extinction.push(k);
                below[v] = sheet::below(below[v], &[(present, t.top(i, j))]);
            }
        }
        for (p, b) in parent_below.iter_mut().enumerate() {
            let (k, m) = ((p % PARENT_SIDE) as i64, (p / PARENT_SIDE) as i64);
            *b = sheet::below(*b, &[(parent_present[p], t.parent_top(k, m))]);
        }
        hides.push(hiding);
        meshes.push(SheetMesh {
            layer,
            positions: grid.positions,
            targets: grid.targets,
            normals: grid.normals,
            target_normals: grid.target_normals,
            presence,
            thickness,
            albedo: (t.albedo.iter())
                .map(|b| b.map(|v| f32::from(v) / 255.0))
                .collect(),
            extinction,
            roughness: t.roughness.iter().map(|&v| f32::from(v) / 255.0).collect(),
            temperature: t.temperature.clone(),
            mirror: sheet::mirror_reflectance(t.refractive_index),
            depth_above: Vec::new(),
            hidden_below: false,
            bounds: grid.bounds,
            rhythms: crate::rhythm::rhythms_of(t),
        });
    }
    for (n, m) in meshes.iter_mut().enumerate() {
        m.hidden_below = hides[n + 1..].iter().any(|&h| h);
    }
    // Optical depth of the sheets above, from the top down: zero above
    // the highest, then each sheet's own added for what is below it.
    let mut depth = vec![[[0.0f32; 3]; 2]; VERTEX_COUNT];
    for m in meshes.iter_mut().rev() {
        m.depth_above = depth.clone();
        for (v, d) in depth.iter_mut().enumerate() {
            let (k, s) = (m.extinction[v], m.thickness[v]);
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
