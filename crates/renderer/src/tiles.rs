//! Surface tiles: drawing a frame's surface from heights over a reference
//! shape (`matter-format.md` section 10, `rendering.md` section 7).
//!
//! A frame has a surface when any of its six level-0 tiles is not empty.
//! For such a frame the tiles are selected by distance from a quadtree per
//! cube face, the way continuous level of detail selects a height field: a tile
//! of level `l` is split while the camera is within [`range`]`(l)` of it,
//! so every drawn tile's quads are about [`PIXELS_PER_QUAD`] pixels or
//! smaller, or finer where the seamless morph needs a longer range
//! ([`range`]). It is split by quarter: a child is drawn only while the
//! camera is within that same range of the child's own box, and the tile
//! draws its own quarter ([`quarter_indices`]) for each child beyond it,
//! a quarter of the triangles for a surface that is too far to show the
//! difference. Each vertex moves continuously
//! from its own position to its parent level's position (the morph) as
//! its distance from the camera goes from [`MORPH_START`] of its parent's
//! range to the whole range, so a tile meets a coarser neighbor with that
//! neighbor's exact shape and nothing changes when a tile is split or
//! joined. Nothing here knows what the frame is.
//!
//! A tile replaces its parent only when each child has its surface tile
//! and the overlays and sheets it waits for (`rendering.md` section 7
//! items 6 and 9): every shown overlay layer has arrived, failed, or is
//! not `required` and [`OVERLAY_WAIT_SECONDS`] have passed since the
//! child's surface tile arrived, and every shown sheet layer's tile has
//! arrived or failed. Level-0 tiles are drawn without waiting.
//!
//! Sections are decoded by their layer's kind (`client-compute.md`
//! section 2.2, [`decode_tile`]): plain layers give the base, overlay
//! layers overlays, sheet layers sheet tiles (`matter-format.md` section
//! 13). Each tile holds its sheet layers' decoded tiles in layer order
//! beside its overlays ([`Surfaces::sheets`]); a built tile's drawn
//! geometry carries a mesh per shown sheet ([`crate::sheet_mesh`]), and
//! its drawn bounds hold the shown sheets' tops ([`TileGeometry::drawn_bounds`]). An overlay with a `target` is held, marked with that sheet layer
//! ([`DecodedTile::targets`]), and not composited over the base.
//!
//! Positions are computed once per tile in `f64` frame coordinates
//! ([`TileGeometry`]) by the core library's geometry, so a vertex shared by
//! two tiles has the same bits in both; they reach the GPU relative to one
//! anchor per frame ([`Anchor`]), so shared vertices stay identical there.
//! A tile's shape ([`TileShape`]) is held once, behind an `Arc`, by its
//! base and every composite of it; a composite owns only its material
//! (`rendering.md` section 7 items 6 and 7).
//!
//! An arrived tile is held in one of two forms (`rendering.md` sections
//! 3.5 and 4): built, with its geometry, or compact, with only its
//! surface section bytes, its overlays, its sheet sections, and a
//! [`TileSummary`]. The
//! selection walks on summaries: visibility, distance, splitting, and
//! asking ahead read each arrived tile's summary, built or compact, and
//! only a tile pushed to be drawn needs its geometry. A tile is wanted
//! built while it is drawn; while it is a child, in the view cone and
//! not below the horizon, of a drawn tile within its [`range`] (the
//! children that tile's split will draw); while it is split, beyond
//! its [`range`], and not built (it is about to be drawn again); and
//! while it is the parent of a drawn tile (its fallback). Level-0
//! tiles stay built; every other arrived tile, the split ancestors the
//! walk only passes through among them, goes back to compact
//! [`BUILT_GRACE_SECONDS`] after it was last wanted built, or, while the
//! camera moves ([`Surfaces::set_keep_built`]), once it is still again or
//! eviction over the budget compacts it, so a view coming back finds the
//! tiles it just left built. A compact tile
//! wanted built is handed to the fetcher ([`Surfaces::take_builds`]),
//! which builds it off the frame thread ([`build_tile`]) and hands the
//! geometry back ([`Surfaces::complete_build`]).
//!
//! The view is never open (`rendering.md` 3.3, 3.5): a tile falls back
//! per quarter. Its children that can cover their parts with built tiles
//! draw them, and for each child that cannot, the tile draws the matching
//! quarter of itself ([`quarter_indices`], [`TileDrawInfo::indices`]); a
//! tile that is not built leaves that part to its nearest built ancestor,
//! which draws the part of itself holding it ([`part_indices`]). Every
//! ancestor of a drawn tile stays built (about a third more tiles than
//! are drawn), so a missing child falls back to its nearest built
//! ancestor, usually its parent, and only for its own part: a tile that
//! turns into the view under split ancestors never takes a large area
//! back to level 0. A split tile beyond its
//! [`range`] that is not built keeps drawing its built children until it
//! is, then joins, so the view is briefly finer than needed.
//!
//! Over the memory budget (`rendering.md` 8 item 7, `crate::budget`)
//! every [`range`] is scaled by the detail factor
//! ([`crate::budget::Detail`], [`Surfaces::set_detail_step`]): the view
//! draws fewer, coarser tiles, joining as above, and eviction never drops
//! or compacts a tile the selection wants. Under the budget the factor is
//! 1 and nothing changes.

use crate::camera::Camera;
use crate::farfield::focal_px;
use crate::protocol::{LayerKind, LayerKinds};
use crate::sheet_mesh::SheetMesh;
use gx_core::frames::FrameSystem;
use gx_core::gas::{self, Gas, GasTile};
use gx_core::key::{SurfaceKey, SURFACE_FACES};
use gx_core::overlay::{self, Overlay, OverlayTile};
use gx_core::sheet::{self, Sheet};
use gx_core::surface::{
    vertex_position, SurfaceTile, Tile, TILE_QUADS, TILE_VERTICES, VERTEX_COUNT,
};
use gx_core::units::Vec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// Largest projected quad edge, pixels, at the distance a tile is split
/// (unless the morph needs the split farther out, [`range`]). Measured
/// (2026-12-05, `crate::triangle_sizes`): at 8 pixels a view from just above
/// the surface drew five triangles per pixel of the picture, three in four of
/// them outside the picture or facing away and nearly all the rest
/// smaller than a pixel; a surface seen from just above it is edge on, so a
/// quad this wide is a few pixels deep at most.
pub const PIXELS_PER_QUAD: f64 = 16.0;

/// Fraction of a tile's parent range where its morph toward the parent
/// begins. A tile meets a coarser neighbor only where the neighbor is out
/// of the tile's parent range, so the tile is fully morphed there; the
/// neighbor must not have started its own morph there, which holds while
/// `(2 MORPH_START - 1) range(l)` exceeds [`SEAM_PART`] of a tile's
/// diagonal ([`range`] keeps it so; tested).
pub const MORPH_START: f64 = 0.9;

/// Margin on the tile diagonal in the morph condition ([`range`]).
pub const SEAM_MARGIN: f64 = 1.05;

/// The part of a tile's diagonal the morph condition has to cover
/// ([`range`]). A tile's children are drawn one by one, each only within
/// the tile's range of its own box (splitting by quarter), so what lies
/// between a drawn child's nearest and farthest point is the child's
/// extent, half the tile's diagonal. The distance is measured to the
/// child's box, which is up to `sqrt 2` times longer than the child when
/// the child lies diagonally in it: `sqrt 2 / 2`, rounded up.
pub const SEAM_PART: f64 = 0.75;

/// Children are asked for while the camera is within this multiple of a
/// tile's range, so they have usually arrived when they are needed.
pub const PREFETCH: f64 = 1.6;

/// Distance the camera may move from a frame's anchor before the anchor is
/// moved, meters: positions near the camera stay within millimeters in
/// `f32`.
pub const ANCHOR_REACH: f64 = 50_000.0;

/// The distance to the nearest drawn tile up to which [`ANCHOR_REACH`]
/// holds as it is, meters. Farther from everything drawn, the same
/// rounding is that much smaller on the screen, so the reach grows in
/// proportion: [`ANCHOR_REACH`] times the nearest distance over this.
/// Moving the anchor makes every drawn tile's GPU copy again in one
/// frame (measured 2026-12-05: 30 to 150 ms once or twice a second in a
/// fast flight tens of kilometers up, where millimeters cannot show).
pub const ANCHOR_NEAR: f64 = 100.0;

/// Grid the anchor snaps to, meters.
pub const ANCHOR_GRID: f64 = 4096.0;

/// One tile ready to draw (`rendering.md` section 7 items 3 and 6): its
/// shape, shared through an `Arc` by the base and every composite of it,
/// and its own material per vertex (row major, `j` outer). The shape's
/// fields read through the geometry ([`std::ops::Deref`]), so
/// `geometry.positions` is the shape's.
#[derive(Clone, Debug, PartialEq)]
pub struct TileGeometry {
    /// Everything compositing leaves alone, built once per tile.
    pub tile_shape: Arc<TileShape>,
    /// Albedo per vertex, three bands: the base's, or the composite's.
    pub albedo: Vec<[f32; 3]>,
    /// Roughness per vertex: the base's, or the composite's.
    pub roughness: Vec<f32>,
    /// The shown sheets' meshes, in layer order (`rendering.md` section 7
    /// item 9, [`crate::sheet_mesh::with_sheets`]); empty for a tile without shown sheets.
    pub sheets: Vec<Arc<SheetMesh>>,
    /// Whether the base is left out because a sheet above it hides it
    /// over the whole tile (`rendering.md` section 7 item 11).
    pub base_hidden: bool,
    /// Per vertex, the optical depth along the normal of the shown sheets
    /// above the base, own and the parent's, per band: the sum of
    /// extinction times thickness (`rendering.md` section 7 item 10, light
    /// below a sheet). Empty for a tile without shown sheets.
    pub depth_above: Vec<[[f32; 3]; 2]>,
}

/// A tile's shape: positions and their morph targets in `f64` frame
/// coordinates, normals, temperature, and what the selection reads, per
/// vertex (row major, `j` outer). Held once per tile however many
/// composites of it there are.
#[derive(Clone, Debug, PartialEq)]
pub struct TileShape {
    /// The tile.
    pub key: SurfaceKey,
    /// Vertex positions, frame coordinates, meters.
    pub positions: Vec<[f64; 3]>,
    /// Where each vertex is one level coarser: the parent tile's surface at
    /// it (a parent vertex, or the middle of the parent's edge or diagonal).
    pub targets: Vec<[f64; 3]>,
    /// Unit normals of the tile's surface, frame axes.
    pub normals: Vec<[f32; 3]>,
    /// Unit normals of the parent's surface at each vertex.
    pub target_normals: Vec<[f32; 3]>,
    /// Radiating temperature per vertex, kelvin.
    pub temperature: Vec<f32>,
    /// The base surface's height above the reference ellipsoid per vertex,
    /// meters: what is below the first sheet (`matter-format.md` 13.1).
    /// Kept only by a tile with sheets ([`TileGeometry::under_sheets`])
    /// and by a tile of level [`crate::reference::LIGHT_LEVEL`] or coarser,
    /// whose tops hide light ([`Surfaces::coarse_tops`]); empty otherwise.
    pub heights: Vec<f32>,
    /// The parent's height at the even vertices `(2k, 2m)`, `k, m` in
    /// `0 ..= 32`, row major with `m` outer, meters.
    pub parent_heights: Vec<f32>,
    /// Smallest and largest corner of the box holding every position and
    /// target of the base, frame coordinates; with the shown sheets'
    /// tops, [`TileGeometry::drawn_bounds`].
    pub bounds: ([f64; 3], [f64; 3]),
    /// [`TileShape::bounds`] of each block of the grid alone
    /// ([`block_bounds`]): the blocks outside the picture are not drawn.
    pub block_bounds: [([f64; 3], [f64; 3]); BLOCKS_PER_SIDE * BLOCKS_PER_SIDE],
    /// Length of the tile's edge along the reference shape, meters
    /// (approximately: a quarter of the x-y plane's circumference over `2^level`).
    pub edge: f64,
    /// The longest a tile edge of this level can be, meters: at a face's
    /// center, where the cube's face coordinate is stretched least, on the
    /// larger radius: `2 max(a, c) / 2^level`. A function of the level and
    /// the frame only, so neighbors agree.
    pub max_edge: f64,
    /// Radius of a ball about the frame origin that the frame's surface
    /// never dips into: the reference shape's smaller radius plus the
    /// tile's `height_floor` (`matter-format.md` 10.3), the lowest height
    /// its compiler declares for the frame's whole surface.
    pub occluder: f64,
    /// The reference ellipsoid's radii `radius_xy` and `radius_z` and the
    /// frame's `height_floor`, meters (`matter-format.md` section 10), as
    /// the tile declares them.
    pub shape: SurfaceShape,
}

impl std::ops::Deref for TileGeometry {
    type Target = TileShape;

    /// The tile's shared shape.
    fn deref(&self) -> &TileShape {
        &self.tile_shape
    }
}

/// A frame's surface as its tiles declare it (`matter-format.md` section
/// 10): the reference ellipsoid and the lowest height above it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SurfaceShape {
    /// Radius of the reference ellipsoid in the frame's x-y plane, meters.
    pub radius_xy: f64,
    /// Radius of the reference ellipsoid along the frame's z axis, meters.
    pub radius_z: f64,
    /// The lowest height above the ellipsoid the compiler declares for
    /// the whole surface, meters.
    pub height_floor: f64,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn unit_cross(a: [f64; 3], b: [f64; 3]) -> [f32; 3] {
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    if l > 0.0 {
        c.map(|v| (v / l) as f32)
    } else {
        [0.0; 3]
    }
}

fn mean_unit(ns: &[[f32; 3]]) -> [f32; 3] {
    let mut s = [0.0f32; 3];
    for n in ns {
        for a in 0..3 {
            s[a] += n[a];
        }
    }
    let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    if l > 0.0 {
        s.map(|v| v / l)
    } else {
        ns[0]
    }
}

/// Positions, morph targets, normals, and bounds of one grid of heights
/// over a tile's vertices (`rendering.md` section 7 items 3 and 9): the
/// base surface's or a sheet's top, by the same rule.
pub(crate) struct Grid {
    pub(crate) positions: Vec<[f64; 3]>,
    pub(crate) targets: Vec<[f64; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) target_normals: Vec<[f32; 3]>,
    pub(crate) bounds: ([f64; 3], [f64; 3]),
}

/// The position on the parent level's surface of vertex `(i, j)`, `(i, j)`
/// in `0 ..= 64`, from `f` at the even vertices: the parent's triangles
/// split each 2 x 2 block of quads along the same diagonal as the tile's,
/// from `(2k, 2m)` to `(2k + 2, 2m + 2)`, so an odd vertex takes the
/// middle of a parent edge or diagonal. Returns the one or two even
/// vertices `(k, m)` whose mean it is.
pub(crate) fn parent_corners(i: i64, j: i64) -> [(i64, i64); 2] {
    let (k0, m0) = (i.div_euclid(2), j.div_euclid(2));
    match (i % 2 == 1, j % 2 == 1) {
        (false, false) => [(k0, m0), (k0, m0)],
        (true, false) => [(k0, m0), (k0 + 1, m0)],
        (false, true) => [(k0, m0), (k0, m0 + 1)],
        (true, true) => [(k0, m0), (k0 + 1, m0 + 1)],
    }
}

/// Builds a [`Grid`] for `key` over the reference ellipsoid `(a, c)`:
/// `height(i, j)` meters above it at the vertices `-1 ..= 65` (the border
/// ring gives the normals), `parent(k, m)` the parent's height at the
/// even vertices `(2k, 2m)`, `k, m` in `-1 ..= 33`. Positions are the core
/// library's, in `f64`, so a vertex shared by two grids from equal heights
/// has the same bits in both (`rendering.md` section 7 item 4).
pub(crate) fn build_grid(
    key: &SurfaceKey,
    a: f64,
    c: f64,
    height: &dyn Fn(i64, i64) -> f64,
    parent: &dyn Fn(i64, i64) -> f64,
) -> Grid {
    let q = TILE_QUADS as i64;
    // Every height's position, border included.
    let side = (q + 3) as usize;
    let mut grid = Vec::with_capacity(side * side);
    for j in -1..=(q + 1) {
        for i in -1..=(q + 1) {
            grid.push(vertex_position(key, i, j, height(i, j), a, c));
        }
    }
    let g = |i: i64, j: i64| grid[(i + 1) as usize + side * (j + 1) as usize];
    // The parent's surface at the even vertices, border included.
    let half = q / 2;
    let pside = (half + 3) as usize;
    let mut pgrid = Vec::with_capacity(pside * pside);
    for m in -1..=(half + 1) {
        for k in -1..=(half + 1) {
            pgrid.push(vertex_position(key, 2 * k, 2 * m, parent(k, m), a, c));
        }
    }
    let pg = |k: i64, m: i64| pgrid[(k + 1) as usize + pside * (m + 1) as usize];
    let parent_normal = |k: i64, m: i64| {
        unit_cross(
            sub(pg(k + 1, m), pg(k - 1, m)),
            sub(pg(k, m + 1), pg(k, m - 1)),
        )
    };
    let mut out = Grid {
        positions: Vec::with_capacity(VERTEX_COUNT),
        targets: Vec::with_capacity(VERTEX_COUNT),
        normals: Vec::with_capacity(VERTEX_COUNT),
        target_normals: Vec::with_capacity(VERTEX_COUNT),
        bounds: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
    };
    for j in 0..=q {
        for i in 0..=q {
            let p = g(i, j);
            out.positions.push(p);
            out.normals.push(unit_cross(
                sub(g(i + 1, j), g(i - 1, j)),
                sub(g(i, j + 1), g(i, j - 1)),
            ));
            let [(k0, m0), (k1, m1)] = parent_corners(i, j);
            let (target, tn) = if (k0, m0) == (k1, m1) {
                (pg(k0, m0), parent_normal(k0, m0))
            } else {
                let (x, y) = (pg(k0, m0), pg(k1, m1));
                (
                    core::array::from_fn(|n| 0.5 * (x[n] + y[n])),
                    mean_unit(&[parent_normal(k0, m0), parent_normal(k1, m1)]),
                )
            };
            out.targets.push(target);
            out.target_normals.push(tn);
            for v in [p, target] {
                let (lo, hi) = &mut out.bounds;
                for ((l, h), x) in lo.iter_mut().zip(hi.iter_mut()).zip(v) {
                    *l = l.min(x);
                    *h = h.max(x);
                }
            }
        }
    }
    out
}

impl TileGeometry {
    /// The box holding what is drawn of the tile: its base's
    /// [`TileShape::bounds`] and the tops of its shown sheets
    /// ([`SheetMesh::bounds`]): the tile's extent for selection,
    /// distance, the view cone, and the occluder test (`rendering.md`
    /// section 7 item 9). A hidden sheet, or one that cannot show
    /// ([`SheetMesh::can_show`]), is not drawn and does not count.
    pub fn drawn_bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.sheets.iter())
            .filter(|m| m.can_show)
            .fold(self.bounds, |b, m| crate::sheet_mesh::union(b, &m.bounds))
    }

    /// Builds a tile's geometry (off the frame thread: about `5 * 67^2`
    /// square roots), without its base heights: a tile of a frame no sheet
    /// layer lies over holds what it held before sheets.
    pub fn new(t: &SurfaceTile) -> TileGeometry {
        TileGeometry::build(t, false)
    }

    /// [`TileGeometry::new`] keeping the base heights
    /// ([`TileShape::heights`]): a tile with sheets, whose meshes need
    /// what is below them ([`crate::sheet_mesh::with_sheets`]).
    pub fn under_sheets(t: &SurfaceTile) -> TileGeometry {
        TileGeometry::build(t, true)
    }

    fn build(t: &SurfaceTile, keep_heights: bool) -> TileGeometry {
        let (a, c) = (t.radius_xy, t.radius_z);
        let key = t.key;
        let grid = build_grid(&key, a, c, &|i, j| f64::from(t.height(i, j)), &|k, m| {
            f64::from(t.parent_height(k, m))
        });
        let q = TILE_QUADS as i64;
        let keep_heights = keep_heights || crate::reference::coarse_level(key.level);
        let (heights, parent_heights) = if keep_heights {
            // Exact capacities: a flattened iterator's collect would grow
            // by doubling.
            let mut heights = Vec::with_capacity(VERTEX_COUNT);
            for j in 0..=q {
                heights.extend((0..=q).map(|i| t.height(i, j)));
            }
            let half = q / 2;
            let mut parent_heights = Vec::with_capacity(((half + 1) * (half + 1)) as usize);
            for m in 0..=half {
                parent_heights.extend((0..=half).map(|k| t.parent_height(k, m)));
            }
            (heights, parent_heights)
        } else {
            (Vec::new(), Vec::new())
        };
        let albedo = t
            .albedo
            .iter()
            .map(|b| b.map(|v| f32::from(v) / 255.0))
            .collect();
        let roughness = t.roughness.iter().map(|&v| f32::from(v) / 255.0).collect();
        let block_bounds = block_bounds(&grid.positions, &grid.targets);
        let tile_shape = Arc::new(TileShape {
            key,
            block_bounds,
            positions: grid.positions,
            targets: grid.targets,
            normals: grid.normals,
            target_normals: grid.target_normals,
            temperature: t.temperature.clone(),
            heights,
            parent_heights,
            bounds: grid.bounds,
            edge: std::f64::consts::FRAC_PI_2 * a / (1u64 << key.level) as f64,
            max_edge: 2.0 * a.max(c) / (1u64 << key.level) as f64,
            occluder: a.min(c) + t.height_floor,
            shape: SurfaceShape {
                radius_xy: a,
                radius_z: c,
                height_floor: t.height_floor,
            },
        });
        TileGeometry {
            tile_shape,
            albedo,
            roughness,
            sheets: Vec::new(),
            base_hidden: false,
            depth_above: Vec::new(),
        }
    }

    /// The index list shared by every tile: two triangles per quad, split
    /// from `(i, j)` to `(i + 1, j + 1)`, counterclockwise seen from outside,
    /// ordered by quarter, and within each quarter by its quarters, down to
    /// single quads (Z order, [`part_indices`]): the quads of quarter `q`
    /// (the area of child `q` of [`SurfaceKey::children`]) are one
    /// contiguous range ([`quarter_indices`]), the four ranges in order are
    /// the whole list, and so for the area of any descendant.
    pub fn indices() -> Vec<u32> {
        let n = TILE_VERTICES as u32;
        let mut out = Vec::with_capacity(TILE_QUADS * TILE_QUADS * 6);
        for z in 0..(TILE_QUADS * TILE_QUADS) as u32 {
            let (i, j) = unzip(z);
            let v = |di: u32, dj: u32| (i + di) + n * (j + dj);
            out.extend_from_slice(&[v(0, 0), v(1, 0), v(1, 1), v(0, 0), v(1, 1), v(0, 1)]);
        }
        out
    }
}

/// The quad `(i, j)` at Z order position `z`: bit `2b` of `z` is bit `b`
/// of `i`, bit `2b + 1` bit `b` of `j`.
fn unzip(z: u32) -> (u32, u32) {
    let (mut i, mut j) = (0, 0);
    for b in 0..16 {
        i |= ((z >> (2 * b)) & 1) << b;
        j |= ((z >> (2 * b + 1)) & 1) << b;
    }
    (i, j)
}

/// The Z order position of block `(i, j)` ([`unzip`]).
fn zip(i: u32, j: u32) -> u32 {
    (0..16).fold(0, |z, b| {
        z | ((i >> b) & 1) << (2 * b) | ((j >> b) & 1) << (2 * b + 1)
    })
}

/// The blocks along a tile's side that are drawn or left out one by one
/// where the tile reaches out of the picture ([`block_bounds`]).
pub const BLOCKS_PER_SIDE: usize = 4;

/// The box holding every position and target of each block of a tile's
/// grid, [`BLOCKS_PER_SIDE`] a side, in the order of the index list
/// ([`TileGeometry::indices`]): block `b`'s quads are the `b`-th
/// sixteenth of the list, a quarter of quarter `b / 4`
/// ([`quarter_indices`]). The vertices on the lines between blocks are in
/// both.
pub fn block_bounds(
    positions: &[[f64; 3]],
    targets: &[[f64; 3]],
) -> [([f64; 3], [f64; 3]); BLOCKS_PER_SIDE * BLOCKS_PER_SIDE] {
    let side = TILE_QUADS / BLOCKS_PER_SIDE;
    core::array::from_fn(|b| {
        let (q, part) = (b / 4, b % 4);
        let i0 = ((q & 1) * 2 + (part & 1)) * side;
        let j0 = ((q >> 1) * 2 + (part >> 1)) * side;
        let mut bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for j in j0..=j0 + side {
            for i in i0..=i0 + side {
                let v = j * TILE_VERTICES + i;
                for p in [positions[v], targets[v]] {
                    for (k, x) in p.into_iter().enumerate() {
                        bounds.0[k] = bounds.0[k].min(x);
                        bounds.1[k] = bounds.1[k].max(x);
                    }
                }
            }
        }
        bounds
    })
}

/// The whole of [`TileGeometry::indices`]: a tile drawn whole.
pub const WHOLE_INDICES: std::ops::Range<u32> = 0..(TILE_QUADS * TILE_QUADS * 6) as u32;

/// The levels below a tile whose areas are whole blocks of its quads:
/// down to single quads.
pub const PART_LEVELS: u8 = TILE_QUADS.trailing_zeros() as u8;

/// The range of [`TileGeometry::indices`] holding quarter `q` (0 to 3) of
/// a tile: the 32 by 32 quads child `q` of [`SurfaceKey::children`]
/// covers (`rendering.md` 3.3, a tile falling back for one child).
pub fn quarter_indices(q: usize) -> std::ops::Range<u32> {
    let len = WHOLE_INDICES.end / 4;
    (q as u32 * len)..((q as u32 + 1) * len)
}

/// The range of `tile`'s [`TileGeometry::indices`] holding the area of
/// its descendant `part` (the area of `part`'s ancestor [`PART_LEVELS`]
/// below `tile` when `part` is deeper): one quarter for a child, a
/// quarter of a quarter for a grandchild, and so on. `None` when `part`
/// is not `tile` or below it.
pub fn part_indices(tile: SurfaceKey, part: SurfaceKey) -> Option<std::ops::Range<u32>> {
    if part.frame_id != tile.frame_id || part.face != tile.face || part.level < tile.level {
        return None;
    }
    let m = (part.level - tile.level).min(PART_LEVELS);
    let shift = part.level - tile.level - m;
    let (x, y) = (part.x >> shift, part.y >> shift);
    if (x >> m) != tile.x || (y >> m) != tile.y {
        return None;
    }
    let mask = (1u32 << m) - 1;
    let len = WHOLE_INDICES.end >> (2 * u32::from(m));
    let z = zip(x & mask, y & mask);
    Some(z * len..(z + 1) * len)
}

/// What the selection needs of a tile without its geometry: taken from
/// the geometry the first time the tile is built and kept while the tile
/// is compact (module docs). A tile with a summary has a surface.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TileSummary {
    /// The geometry's [`TileGeometry::drawn_bounds`]: the base's and its
    /// shown sheets' tops.
    pub bounds: ([f64; 3], [f64; 3]),
    /// The geometry's [`TileShape::edge`].
    pub edge: f64,
    /// The geometry's [`TileShape::max_edge`].
    pub max_edge: f64,
    /// The geometry's [`TileShape::occluder`].
    pub occluder: f64,
    /// The frame's surface as the tile declares it.
    pub shape: SurfaceShape,
}

impl TileSummary {
    /// The summary of `g`.
    pub fn of(g: &TileGeometry) -> TileSummary {
        TileSummary {
            bounds: g.drawn_bounds(),
            edge: g.edge,
            max_edge: g.max_edge,
            occluder: g.occluder,
            shape: g.shape,
        }
    }
}

/// A surface key's sections decoded (`rendering.md` section 7 items 6 and
/// 9): the base surface and the overlays and sheets that have arrived.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedTile {
    /// The non-overlay layers' non-empty surface tiles, each with its
    /// layer index, in layer order: the first shown one is the base
    /// (`rendering.md` section 7 item 7).
    pub bases: Vec<(usize, Arc<TileGeometry>)>,
    /// The section bytes of each of [`DecodedTile::bases`], in the same
    /// order: what a compact tile keeps to be built again.
    pub sections: Vec<Arc<[u8]>>,
    /// The overlay layers' non-empty overlay tiles, each with its layer
    /// index, in layer order.
    pub overlays: Vec<(usize, Arc<OverlayTile>)>,
    /// The overlays of [`DecodedTile::overlays`] that target a sheet
    /// (`rendering.md` section 7 item 13): the overlay's layer index and
    /// the targeted sheet layer's, in layer order. These are not
    /// composited over the base surface.
    pub targets: Vec<(usize, usize)>,
    /// The sheet layers' decoded sheet tiles, empty or not, each with its
    /// layer index, in layer order (`matter-format.md` section 13,
    /// `rendering.md` section 7 item 9): the order the sheets stack in.
    pub sheets: Vec<(usize, Arc<Sheet>)>,
    /// The section bytes of each non-empty sheet of
    /// [`DecodedTile::sheets`], with its layer index, in layer order: what
    /// a compact tile keeps to decode the sheet again.
    pub sheet_sections: Vec<(usize, Arc<[u8]>)>,
    /// The box holding the top of each non-empty sheet of
    /// [`DecodedTile::sheets`], with its layer index, in layer order
    /// ([`crate::sheet_mesh::top_bounds`]): what the sheet adds to the
    /// tile's bounds while shown.
    pub sheet_bounds: Vec<(usize, crate::sheet_mesh::Bounds)>,
    /// The gas tiles of the sheet layers that answered with one
    /// (`matter-format.md` section 14, [`crate::gas`]), each with its
    /// layer index, in layer order: `None` for an empty tile or one finer
    /// than [`crate::gas::GAS_LEVEL`], which is taken as empty. No part
    /// of [`DecodedTile::sheets`]: a gas layer is not in the stack.
    pub gas: Vec<(usize, Option<Arc<GasTile>>)>,
    /// The overlay and sheet layers whose section is invalid, with why,
    /// in layer order: they contribute nothing and are not waited for
    /// (`rendering.md` section 7 items 6 and 9).
    pub failed: Vec<(usize, String)>,
    /// The overlay and sheet layers still to come
    /// ([`crate::directions::Completion`]), in layer order; set by the
    /// driver with [`DecodedTile::waiting_on`].
    pub waiting: Vec<usize>,
}

/// Decodes a surface key's sections, `layers[n]` the layer index of
/// `sections[n]`, in layer order, each by its layer's kind in `kinds`
/// (`client-compute.md` section 2.2): the base from the plain layers
/// (surface tiles only), the overlays from the overlay layers (overlay
/// tiles only), and the sheets from the sheet layers (sheet tiles only).
/// An invalid overlay or sheet fails alone ([`DecodedTile::failed`]); an
/// invalid base fails the tile.
pub fn decode_tile(
    key: &SurfaceKey,
    sections: &[impl AsRef<[u8]>],
    layers: &[usize],
    kinds: &LayerKinds,
) -> Result<DecodedTile, String> {
    decode_sections(key, sections, layers, kinds, None, |b| {
        Arc::from(b.as_ref())
    })
}

/// [`decode_tile`] over sections already shared: a compact tile keeps the
/// fetcher's own `Arc` of each base section.
pub fn decode_shared_tile(
    key: &SurfaceKey,
    sections: &[Arc<[u8]>],
    layers: &[usize],
    kinds: &LayerKinds,
) -> Result<DecodedTile, String> {
    decode_sections(key, sections, layers, kinds, None, Arc::clone)
}

fn decode_sections<S: AsRef<[u8]>>(
    key: &SurfaceKey,
    sections: &[S],
    layers: &[usize],
    kinds: &LayerKinds,
    under_sheets: Option<bool>,
    share: impl Fn(&S) -> Arc<[u8]>,
) -> Result<DecodedTile, String> {
    let mut out = DecodedTile::default();
    // The base heights are kept only under sheets (`TileGeometry::under_sheets`):
    // when one of the sections is a sheet layer's, unless told.
    let under_sheets = under_sheets.unwrap_or_else(|| layers.iter().any(|&l| kinds.is_sheet(l)));
    let why = |e: gx_core::error::ValidationError| format!("code {}: {}", e.code, e.reason);
    for (n, section) in sections.iter().enumerate() {
        let layer = layers.get(n).copied().unwrap_or(n);
        let bytes = section.as_ref();
        match kinds.kind(layer) {
            LayerKind::Overlay { target } => {
                match overlay::decode(key, bytes) {
                    Ok(Overlay::Tile(t)) => {
                        out.overlays.push((layer, Arc::new(t)));
                        if let Some(t) = target {
                            out.targets.push((layer, t));
                        }
                    }
                    Ok(Overlay::Empty(_)) => {}
                    // An invalid overlay fails alone: the tile is drawn
                    // without it (logged once by [`Surfaces`]).
                    Err(e) => out.failed.push((layer, why(e))),
                }
                continue;
            }
            LayerKind::Sheet => {
                // A sheet layer may answer with a gas tile
                // (`client-compute.md` section 2.2); an invalid one fails
                // alone. Finer than the gas level it is taken as empty.
                if gas::is_gas(bytes) {
                    match gas::decode(key, bytes) {
                        Ok(Gas::Tile(t)) if crate::gas::fetched_level(key.level) => {
                            out.gas.push((layer, Some(Arc::from(t))))
                        }
                        Ok(_) => out.gas.push((layer, None)),
                        Err(e) => out.failed.push((layer, why(e))),
                    }
                    continue;
                }
                // Otherwise only a sheet tile is valid under a sheet layer
                // (`matter-format.md` section 13.6); an invalid one fails
                // alone, as an overlay does.
                let decoded = if sheet::is_sheet(bytes) {
                    sheet::decode(key, bytes).map_err(why)
                } else {
                    Err("not a sheet tile under a sheet layer".to_string())
                };
                match decoded {
                    Ok(t) => {
                        if matches!(t, Sheet::Tile(_)) {
                            out.sheet_sections.push((layer, share(section)));
                        }
                        out.sheets.push((layer, Arc::new(t)));
                    }
                    Err(reason) => out.failed.push((layer, reason)),
                }
                continue;
            }
            LayerKind::Plain => {}
        }
        match gx_core::surface::decode(key, bytes) {
            Ok(Tile::Surface(t)) => {
                out.bases
                    .push((layer, Arc::new(geometry(&t, under_sheets))));
                out.sections.push(share(section));
            }
            Ok(Tile::Empty(_)) => {}
            Err(e) => return Err(format!("code {}: {}", e.code, e.reason)),
        }
    }
    // What each sheet adds to its tile's bounds when shown, worked out
    // here off the frame thread.
    if let Some((_, g)) = out.bases.first() {
        let (a, c) = (g.shape.radius_xy, g.shape.radius_z);
        let targeted: Vec<(usize, &OverlayTile)> = (out.targets.iter())
            .filter_map(|(o, t)| {
                let (_, tile) = out.overlays.iter().find(|(l, _)| l == o)?;
                Some((*t, tile.as_ref()))
            })
            .collect();
        // A sheet that cannot show adds nothing (`rendering.md` section 7
        // item 9, [`crate::sheet_mesh::can_show`]), as when built.
        out.sheet_bounds = (out.sheets.iter())
            .filter_map(|(l, t)| match t.as_ref() {
                Sheet::Tile(t) if crate::sheet_mesh::can_show_over(g, *l, t, &targeted) => {
                    Some((*l, crate::sheet_mesh::top_bounds(key, a, c, t)))
                }
                _ => None,
            })
            .collect();
    }
    Ok(out)
}

impl DecodedTile {
    /// The first non-empty surface tile among the non-overlay layers, with
    /// every layer shown.
    pub fn base(&self) -> Option<&Arc<TileGeometry>> {
        self.bases.first().map(|(_, b)| b)
    }

    /// The tile under a build with another layer list
    /// (`client-compute.md` section 2.3): `map[i]` is layer `i`'s index in
    /// the new build. A gone layer's base, overlay, sheet, failure, or
    /// wait is dropped, and so is an overlay whose target sheet layer is
    /// gone (it has nothing to be composited over).
    pub fn remap_layers(self, map: &[Option<usize>]) -> DecodedTile {
        let moved = |l: usize| map.get(l).copied().flatten();
        let mut sections = self.sections.into_iter();
        let mut kept_sections = Vec::new();
        let mut bases = Vec::new();
        for (l, g) in self.bases {
            let section = sections.next();
            if let Some(n) = moved(l) {
                bases.push((n, g));
                kept_sections.extend(section);
            }
        }
        let orphans: BTreeSet<usize> = (self.targets.iter())
            .filter(|(_, t)| moved(*t).is_none())
            .map(|(l, _)| *l)
            .collect();
        DecodedTile {
            bases,
            sections: kept_sections,
            overlays: (self.overlays.into_iter())
                .filter(|(l, _)| !orphans.contains(l))
                .filter_map(|(l, o)| Some((moved(l)?, o)))
                .collect(),
            targets: (self.targets.into_iter())
                .filter_map(|(l, t)| Some((moved(l)?, moved(t)?)))
                .collect(),
            sheets: (self.sheets.into_iter())
                .filter_map(|(l, t)| Some((moved(l)?, t)))
                .collect(),
            sheet_sections: (self.sheet_sections.into_iter())
                .filter_map(|(l, t)| Some((moved(l)?, t)))
                .collect(),
            sheet_bounds: (self.sheet_bounds.into_iter())
                .filter_map(|(l, b)| Some((moved(l)?, b)))
                .collect(),
            gas: (self.gas.into_iter())
                .filter_map(|(l, t)| Some((moved(l)?, t)))
                .collect(),
            failed: (self.failed.into_iter())
                .filter_map(|(l, r)| Some((moved(l)?, r)))
                .collect(),
            waiting: self.waiting.into_iter().filter_map(moved).collect(),
        }
    }

    /// The tile with `waiting` as the overlay and sheet layers still to
    /// come.
    pub fn waiting_on(mut self, waiting: Vec<usize>) -> DecodedTile {
        self.waiting = waiting;
        self
    }
}

/// The base tile's geometry with its material composited with
/// `overlays`, in order, per vertex by [`overlay::composite`]
/// (`rendering.md` section 7 item 6). The parent values of each overlay
/// are composited the same way over the base at the tile's even vertices
/// ([`composite_parent`]). The shape is the base's own `Arc`: only the
/// material arrays are new.
pub fn composite_tile(base: &TileGeometry, overlays: &[&OverlayTile]) -> TileGeometry {
    if overlays.is_empty() {
        return base.clone();
    }
    let n = base.albedo.len();
    let mut albedo = Vec::with_capacity(n);
    let mut roughness = Vec::with_capacity(n);
    let mut samples = Vec::with_capacity(overlays.len());
    for v in 0..n {
        samples.clear();
        samples.extend(overlays.iter().map(|o| sample(o, v)));
        let (a, r) = overlay::composite(base.albedo[v], base.roughness[v], &samples);
        albedo.push(a);
        roughness.push(r);
    }
    TileGeometry {
        tile_shape: Arc::clone(&base.tile_shape),
        albedo,
        roughness,
        sheets: Vec::new(),
        base_hidden: false,
        depth_above: Vec::new(),
    }
}

fn sample(o: &OverlayTile, v: usize) -> overlay::OverlaySample {
    (
        overlay::unit(o.coverage[v]),
        o.albedo[v].map(overlay::unit),
        overlay::unit(o.roughness[v]),
    )
}

/// The material at the parent's values (`rendering.md` section 7 item 6):
/// per even vertex `(2k, 2m)`, row major with `m` outer, the base's
/// albedo and roughness there composited with each overlay's parent
/// values, in order.
pub fn composite_parent(base: &TileGeometry, overlays: &[&OverlayTile]) -> Vec<([f32; 3], f32)> {
    let mut out = Vec::with_capacity(overlay::PARENT_COUNT);
    for m in 0..overlay::PARENT_VERTICES {
        for k in 0..overlay::PARENT_VERTICES {
            let v = 2 * k + TILE_VERTICES * 2 * m;
            let p = k + overlay::PARENT_VERTICES * m;
            let samples: Vec<overlay::OverlaySample> = overlays
                .iter()
                .map(|o| {
                    (
                        overlay::unit(o.parent_coverage[p]),
                        o.parent_albedo[p].map(overlay::unit),
                        overlay::unit(o.parent_roughness[p]),
                    )
                })
                .collect();
            out.push(overlay::composite(
                base.albedo[v],
                base.roughness[v],
                &samples,
            ));
        }
    }
    out
}

/// The area, square meters, each vertex of a tile stands for
/// (`rendering.md` section 7 item 15): a quarter of each quad it is a
/// corner of, a quad's area the sum of its two triangles' (split along
/// the `(i, j)` to `(i + 1, j + 1)` diagonal) from the core library's
/// vertex positions. Row major, `j` outer; sums run in vertex order.
pub fn vertex_areas(positions: &[[f64; 3]]) -> Vec<f64> {
    let n = TILE_VERTICES;
    let mut areas = vec![0.0; positions.len()];
    if positions.len() != VERTEX_COUNT {
        return areas;
    }
    let triangle = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        let (u, w) = (sub(b, a), sub(c, a));
        let x = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
    };
    for j in 0..TILE_QUADS {
        for i in 0..TILE_QUADS {
            let corners = [
                i + n * j,
                i + 1 + n * j,
                i + n * (j + 1),
                i + 1 + n * (j + 1),
            ];
            let [p00, p10, p01, p11] = corners.map(|v| positions[v]);
            let quarter = 0.25 * (triangle(p00, p10, p11) + triangle(p00, p11, p01));
            for v in corners {
                areas[v] += quarter;
            }
        }
    }
    areas
}

/// What vertex `v` of a drawn tile shows looking along the normal, per
/// band (`rendering.md` section 7 item 15): the base's albedo after the
/// shown overlays, then each shown sheet from the lowest up by item 10
/// with `n . v = 1` and its stored top, `(1 - T(d)) albedo + T(d) below`,
/// `d` the sheet's own thickness there (0 where it is not present, so it
/// changes nothing). The mirror terms are left out.
pub fn shown_along_normal(g: &TileGeometry, v: usize) -> [f64; 3] {
    let mut out = g.albedo[v].map(f64::from);
    // A sheet that cannot show has no thickness anywhere.
    for s in g.sheets.iter().filter(|s| s.can_show) {
        let d = s.thickness_at(v)[0];
        for (b, o) in out.iter_mut().enumerate() {
            let t = f64::from(sheet::transmittance(s.extinction[v][b], d));
            *o = (1.0 - t) * f64::from(s.albedo[v][b]) + t * *o;
        }
    }
    out
}

/// The area-weighted sum over a drawn tile's vertices of what each shows
/// looking along the normal ([`shown_along_normal`], [`vertex_areas`]),
/// per band, and the tile's whole area, in vertex order.
pub fn shown_area_sums(g: &TileGeometry) -> ([f64; 3], f64) {
    let areas = vertex_areas(&g.positions);
    let mut sum = [0.0; 3];
    let mut area = 0.0;
    for (v, w) in areas.iter().enumerate() {
        let a = shown_along_normal(g, v);
        for b in 0..3 {
            sum[b] += w * a[b];
        }
        area += w;
    }
    (sum, area)
}

/// The distance within which a tile is split: where its quads
/// (`edge / TILE_QUADS`) project to [`PIXELS_PER_QUAD`] pixels, but at
/// least far enough out that `(2 MORPH_START - 1)` of it exceeds
/// [`SEAM_PART`] of the longest tile diagonal of the level
/// (`sqrt 2 max_edge`, times [`SEAM_MARGIN`]), so tiles still meet
/// without gaps. In small views the
/// second bound decides and quads end up finer than [`PIXELS_PER_QUAD`].
pub fn range(edge: f64, max_edge: f64, focal: f64) -> f64 {
    let pixels = edge / TILE_QUADS as f64 * focal / PIXELS_PER_QUAD;
    let seams =
        std::f64::consts::SQRT_2 * SEAM_PART * max_edge * SEAM_MARGIN / (2.0 * MORPH_START - 1.0);
    pixels.max(seams)
}

/// Where a tile is in its fetch.
#[derive(Clone, Debug)]
enum State {
    Requested,
    /// Built: the geometry drawn.
    Ready(Arc<TileGeometry>),
    /// Arrived with a surface and not built (module docs).
    Compact(TileSummary),
    Empty,
    Gone,
}

/// The most built tiles one selection returns to compact
/// ([`Surfaces::compact_unwanted`]). A camera that stops after a long
/// flight has thousands of them due at once; a pass that took them all
/// held the frame thread for seconds (measured 2026-12-05). At a pass per
/// frame they are all compact within a few seconds instead.
pub const COMPACT_PER_PASS: usize = 64;

/// How long, seconds, a built tile that is neither drawn nor wanted built
/// stays built before it goes back to compact (module docs, the
/// selection's clock). Without it a camera resting near a split distance
/// would drop and rebuild the same tiles every frame.
pub const BUILT_GRACE_SECONDS: f64 = 2.0;

/// A compact tile to build ([`Surfaces::take_builds`]): its base and sheet
/// sections and their layer indices, in layer order, and its projected
/// size, pixels, as priority (largest first).
#[derive(Clone, Debug)]
pub struct BuildRequest {
    /// The tile.
    pub key: SurfaceKey,
    /// The base layers' section bytes.
    pub sections: Vec<Arc<[u8]>>,
    /// The layer index of each section.
    pub layers: Vec<usize>,
    /// Projected size, pixels.
    pub priority: f64,
    /// The overlays that had arrived for the tile, with their layer
    /// indices, in layer order.
    pub overlays: Vec<(usize, Arc<OverlayTile>)>,
    /// The overlays that target a sheet, as [`DecodedTile::targets`]: not
    /// composited over the base.
    pub targets: Vec<(usize, usize)>,
    /// The section bytes of the tile's non-empty sheets, each with its
    /// layer index, in layer order: decoded again by [`build_tile`].
    pub sheet_sections: Vec<(usize, Arc<[u8]>)>,
    /// The hidden layers when the request was made: the drawn geometry is
    /// composited for these.
    pub hidden: BTreeSet<usize>,
    /// For a built tile whose sheet meshes must be built again (a sheet
    /// or an overlay arrived, a layer was shown or hidden): its first
    /// shown base and its decoded sheets, composited again off the frame
    /// thread (`rendering.md` section 4) instead of decoded; `None` for a
    /// compact tile.
    pub held: Option<HeldParts>,
}

/// What a built tile holds for a [`BuildRequest`] that only composites
/// it again: no section is decoded.
#[derive(Clone, Debug)]
pub struct HeldParts {
    /// The first shown base, with its layer index.
    pub base: (usize, Arc<TileGeometry>),
    /// The decoded sheets, each with its layer index, in layer order.
    pub sheets: Vec<(usize, Arc<Sheet>)>,
}

/// A finished [`build_tile`]: the geometry of each base with its layer
/// index, and the geometry to draw composited for the hidden set the
/// request was made with.
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltTile {
    /// The built bases.
    pub bases: Vec<(usize, Arc<TileGeometry>)>,
    /// The hidden layers [`BuiltTile::drawn`] was composited for.
    pub hidden: BTreeSet<usize>,
    /// How many overlays the tile held when the request was made.
    pub overlays: usize,
    /// The request's sheets decoded again, each with its layer index, in
    /// layer order; a sheet that no longer decodes is left out (logged).
    pub sheets: Vec<(usize, Arc<Sheet>)>,
    /// The first shown base with the shown overlays composited; `None`
    /// when every base is hidden.
    pub drawn: Option<Arc<TileGeometry>>,
    /// For a request that only composited a built tile again
    /// ([`BuildRequest::held`]): the base it was composited over.
    pub recomposed: Option<Arc<TileGeometry>>,
}

/// What [`build_tile`] returns: the built tile, or why it is invalid.
pub type BuildOutcome = Result<BuiltTile, String>;

/// Builds a [`BuildRequest`] off the frame thread (what the fetchers
/// run): each base's geometry, and the geometry to draw composited with
/// the overlays shown under the request's hidden set, so the frame thread
/// only stores the result ([`Surfaces::complete_build`]).
pub fn build_tile(req: &BuildRequest) -> BuildOutcome {
    if let Some(held) = &req.held {
        let bases = [(held.base.0, Arc::clone(&held.base.1))];
        let drawn = composite_shown(
            &bases,
            &req.overlays,
            &req.targets,
            &held.sheets,
            &req.hidden,
        );
        return Ok(BuiltTile {
            bases: Vec::new(),
            hidden: req.hidden.clone(),
            overlays: req.overlays.len(),
            sheets: held.sheets.clone(),
            drawn,
            recomposed: Some(Arc::clone(&held.base.1)),
        });
    }
    let bases = decode_sections(
        &req.key,
        &req.sections,
        &req.layers,
        &LayerKinds::default(),
        Some(!req.sheet_sections.is_empty()),
        Arc::clone,
    )?
    .bases;
    let sheets: Vec<(usize, Arc<Sheet>)> = (req.sheet_sections.iter())
        .filter_map(|(layer, bytes)| match sheet::decode(&req.key, bytes) {
            Ok(t) => Some((*layer, Arc::new(t))),
            Err(e) => {
                tracing::warn!(key = %req.key, layer, "sheet tile is invalid: {e}");
                None
            }
        })
        .collect();
    let drawn = composite_shown(&bases, &req.overlays, &req.targets, &sheets, &req.hidden);
    Ok(BuiltTile {
        bases,
        hidden: req.hidden.clone(),
        overlays: req.overlays.len(),
        sheets,
        drawn,
        recomposed: None,
    })
}

/// The first base not in `hidden` with the overlays not in `hidden`
/// composited over it, or that base itself when no overlay is shown;
/// `None` when every base is hidden. An overlay in `targets` targets a
/// sheet and is not composited over the base (`rendering.md` section 7
/// item 13): when shown it is composited over that sheet's material. The
/// sheets not in `hidden` get their meshes
/// ([`crate::sheet_mesh::with_sheets`]).
fn composite_shown(
    bases: &[(usize, Arc<TileGeometry>)],
    overlays: &[(usize, Arc<OverlayTile>)],
    targets: &[(usize, usize)],
    sheets: &[(usize, Arc<Sheet>)],
    hidden: &BTreeSet<usize>,
) -> Option<Arc<TileGeometry>> {
    let (_, g) = bases.iter().find(|(l, _)| !hidden.contains(l))?;
    let shown: Vec<&OverlayTile> = (overlays.iter())
        .filter(|(l, _)| !hidden.contains(l) && !targets.iter().any(|(o, _)| o == l))
        .map(|(_, o)| o.as_ref())
        .collect();
    let g = if shown.is_empty() {
        Arc::clone(g)
    } else {
        Arc::new(composite_tile(g, &shown))
    };
    // The shown overlays that target a shown sheet, with that sheet's
    // layer, in layer order (`rendering.md` section 7 item 13).
    let targeted: Vec<(usize, &OverlayTile)> = (overlays.iter())
        .filter(|(l, _)| !hidden.contains(l))
        .filter_map(|(l, o)| {
            let (_, t) = targets.iter().find(|(x, _)| x == l)?;
            Some((*t, o.as_ref()))
        })
        .collect();
    Some(crate::sheet_mesh::with_sheets(g, sheets, &targeted, hidden))
}

/// Sorts `builds` largest projected size first, ties by key, so the
/// order is the same on every run.
pub fn sort_builds(builds: &mut [BuildRequest]) {
    builds.sort_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| a.key.cmp(&b.key))
    });
}

/// The point a frame's tiles are drawn relative to.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Anchor {
    /// Frame coordinates, meters.
    pub position: [f64; 3],
    /// Counts the anchor's moves, so GPU copies made for an older anchor
    /// are replaced.
    pub generation: u64,
}

/// One tile to draw: its geometry, the frame's anchor, and the distances
/// over which its vertices morph toward the parent level.
#[derive(Clone, Debug, PartialEq)]
pub struct TileDrawInfo {
    /// The tile.
    pub geometry: Arc<TileGeometry>,
    /// The anchor the GPU copy is made relative to.
    pub anchor: Anchor,
    /// Camera distances, meters, where the morph begins and where it is
    /// complete; both infinite at level 0.
    pub morph: [f32; 2],
    /// The range of [`TileGeometry::indices`] to draw: [`WHOLE_INDICES`],
    /// or one quarter's range ([`quarter_indices`]) where the tile falls
    /// back for a child that cannot cover its part (module docs).
    pub indices: std::ops::Range<u32>,
    /// The offsets of each sheet mesh's top at the time the view shows,
    /// one entry per [`TileGeometry::sheets`], `None` for a sheet without
    /// rhythms; empty for a tile without rhythms (`crate::rhythm`,
    /// [`crate::rhythm::Rhythms::evaluate`] fills it each tick).
    pub rhythms: Vec<Option<Arc<crate::rhythm::RhythmGrids>>>,
    /// The agitation pattern's uniforms for the tile's frame at the time
    /// the view shows (`crate::agitation::Bands`), `None` when no sheet
    /// mesh of the tile is agitated (`rendering.md` section 7 item 13;
    /// filled each tick with the rhythms).
    pub agitation: Option<Arc<crate::agitation::Bands>>,
}

impl TileDrawInfo {
    /// The quarter drawn (0 to 3, as [`SurfaceKey::children`]), or `None`
    /// when the tile is drawn whole or a smaller part of it.
    pub fn quarter(&self) -> Option<usize> {
        (0..4).find(|&q| quarter_indices(q) == self.indices)
    }

    /// Triangles drawn for the tile: its base unless a sheet hides it,
    /// and each shown sheet that can show and is not hidden by one above
    /// it (`crate::sheet_mesh`), over the same index range.
    pub fn triangles(&self) -> usize {
        let g = &self.geometry;
        let meshes = usize::from(!g.base_hidden)
            + (g.sheets.iter())
                .filter(|m| m.can_show && !m.hidden_below)
                .count();
        meshes * self.indices.len() / 3
    }

    /// Whether only a part of the tile is drawn (a quarter or smaller).
    pub fn is_part(&self) -> bool {
        self.indices != WHOLE_INDICES
    }

    /// The quads drawn, `(i, j)` ranges over the tile's grid: the whole
    /// grid, or the drawn part's block ([`part_indices`]).
    pub fn quads(&self) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let quads = (self.indices.len() / 6).max(1);
        let side = (quads as f64).sqrt().round() as u32;
        let (bi, bj) = unzip(self.indices.start / 6 / quads as u32);
        let (i0, j0) = ((bi * side) as usize, (bj * side) as usize);
        (i0..i0 + side as usize, j0..j0 + side as usize)
    }
}

/// How long, seconds, a tile waits on an overlay that is not `required`
/// before it replaces its parent without it (`rendering.md` section 7 item
/// 6), counted from the arrival of the tile's surface tile on the clock
/// the selection runs on ([`Surfaces::select`]). The selection runs every
/// frame, so a still camera still splits once this has passed.
pub const OVERLAY_WAIT_SECONDS: f64 = 2.0;

/// Surface tiles of every frame: the cache, which frames have a surface,
/// the anchors, and the latest selection.
#[derive(Default)]
pub struct Surfaces {
    tiles: HashMap<SurfaceKey, State>,
    /// Per frame: `Some(true)` with a surface, `Some(false)` without one,
    /// absent until its six roots have arrived.
    has_surface: BTreeMap<u64, bool>,
    anchors: BTreeMap<u64, Anchor>,
    /// The distance from the camera to the nearest tile the latest
    /// selection drew, per frame ([`ANCHOR_NEAR`]).
    nearest: BTreeMap<u64, f64>,
    /// Where the selections' time went ([`Surfaces::take_phases`]).
    phases: crate::clock::PhaseTimes,
    requests: Vec<SurfaceKey>,
    /// The latest selection's wanted set (`client-compute.md` section
    /// 2.8): every tile it asked for that has not arrived, with its
    /// priority, in the order asked. `None` once taken.
    wanted: Option<Vec<(SurfaceKey, f64)>>,
    drawn: Vec<TileDrawInfo>,
    /// Every tile the latest selection looked at: the tiles it walked and
    /// the children it checked or asked for. Eviction keeps them.
    used: std::collections::HashSet<SurfaceKey>,
    /// Every ready tile's base, overlays, and sheets (`rendering.md`
    /// section 7 items 6 and 9).
    layers: HashMap<SurfaceKey, TileLayers>,
    /// Ready tiles whose overlay or sheet layers are still to come: kept
    /// in the wanted set so they arrive.
    pending: std::collections::HashSet<SurfaceKey>,
    /// The hidden layers, by index (`rendering.md` section 7 item 7).
    hidden: BTreeSet<usize>,
    /// The `required` overlay layers, by index (`client-compute.md`
    /// section 2.2).
    required: BTreeSet<usize>,
    /// The sheet layers, by index (`client-compute.md` section 2.2): a
    /// tile waits on each shown one until it arrives or fails.
    sheet_layers: BTreeSet<usize>,
    /// Sheet tiles arrived (empty or not) and sheet tiles that failed, so
    /// far ([`SheetCounts`]).
    sheet_counts: SheetCounts,
    /// The sheet layers a gas tile has arrived from ([`crate::gas`]).
    gas_layers: BTreeSet<usize>,
    /// The sheet layers a sheet tile has arrived from: a gas tile of one
    /// of them fails, as a sheet tile of a gas layer does.
    sheet_kind_layers: BTreeSet<usize>,
    /// Gas tiles arrived (empty or not) and gas tiles that failed, so far
    /// ([`GasCounts`]).
    gas_counts: GasCounts,
    /// The bytes of every held tile's layers and of every held sheet, as
    /// last counted tile by tile ([`Surfaces::recount`]): kept as running
    /// totals, so the budget's count costs no walk over every tile.
    held: HeldTotals,
    /// The time, seconds, of the latest selection: the clock tiles'
    /// arrivals and [`OVERLAY_WAIT_SECONDS`] are measured on.
    now: f64,
    /// The tiles the latest selection wants built, each with why
    /// (module docs).
    want_built: HashMap<SurfaceKey, BuiltReason>,
    /// Compact tiles wanted built and not yet handed to the fetcher, with
    /// their projected size, pixels.
    builds: Vec<(SurfaceKey, f64)>,
    /// Compact tiles wanted built whose build has not come back.
    building: std::collections::HashSet<SurfaceKey>,
    /// Built tiles to composite again off the frame thread, not yet
    /// handed to the fetcher ([`restate`]).
    recompose: Vec<SurfaceKey>,
    /// Built tiles being composited again off the frame thread
    /// ([`BuildRequest::held`]), with how many of their requests have not
    /// come back.
    recomposing: HashMap<SurfaceKey, usize>,
    /// Over the memory budget: children are asked for only within the
    /// split distance, not out to [`PREFETCH`] times it (`crate::budget`).
    hold_ahead: bool,
    /// While the camera moves (`crate::budget::Detail::moving`): built
    /// tiles stay built after [`BUILT_GRACE_SECONDS`], so the view finds
    /// them built when it comes back; eviction compacts them over the
    /// budget.
    keep_built: bool,
    /// Steps of the detail factor below full detail
    /// ([`crate::budget::Detail`]): every split distance is scaled by
    /// [`crate::budget::DETAIL_STEP`] to this power.
    detail_step: u8,
    /// The setting's factor on every split distance when set
    /// ([`crate::settings::Tuning::detail_scale`]).
    detail_scale: Option<f64>,
    /// The most built tiles a selection returns to compact when set, in
    /// place of [`COMPACT_PER_PASS`].
    compact_limit: Option<usize>,
    /// Every tile the latest selection asked for (arrived or not):
    /// eviction keeps them.
    asked: std::collections::HashSet<SurfaceKey>,
    /// Tiles with an answer that are asked for again while they stay
    /// drawn: every one held when the build's layer list changed
    /// ([`Surfaces::switch_layers`]).
    refresh: std::collections::HashSet<SurfaceKey>,
    /// Per frame, the mean albedo its level-0 tiles show
    /// ([`Surfaces::far_albedo`]) and the drawn geometries it was worked
    /// out from.
    far_albedo: BTreeMap<u64, FarAlbedo>,
}

/// A level-0 tile's face, its geometry, and its shown sheets
/// ([`Surfaces::coarse_tops`]).
type CoarsePart<'a> = (u8, &'a Arc<TileGeometry>, Vec<Arc<Sheet>>);

/// A frame's mean albedo as its level-0 tiles show it
/// ([`Surfaces::far_albedo`]), kept with the drawn geometry of each face
/// it came from (`None` for a face with nothing drawn), so it is worked
/// out again only when one of them changes.
#[derive(Clone, Debug)]
struct FarAlbedo {
    faces: Vec<Option<Arc<TileGeometry>>>,
    mean: Option<[f64; 3]>,
}

impl Surfaces {
    /// No tiles.
    pub fn new() -> Surfaces {
        Surfaces::default()
    }

    /// The frames known to have a surface.
    pub fn frames_with_surface(&self) -> impl Iterator<Item = u64> + '_ {
        self.has_surface.iter().filter(|(_, &s)| s).map(|(&f, _)| f)
    }

    /// Whether `frame_id` is known to have a surface.
    pub fn has_surface(&self, frame_id: u64) -> bool {
        self.has_surface.get(&frame_id) == Some(&true)
    }

    /// The albedo behind `frame_id`'s far-field sprite and the light it
    /// reflects (`rendering.md` section 7 item 15): the mean per band,
    /// weighted by the area each vertex stands for, of what its six
    /// level-0 tiles show looking along the normal ([`shown_area_sums`]).
    /// `None` until the frame is known to have a surface and each level-0
    /// tile has arrived with every shown overlay and sheet it waits for;
    /// the depth-0 cell's albedo stands in then. Worked out again only
    /// when a level-0 tile's drawn geometry changes (a tile, overlay, or
    /// sheet arrives, or a layer is shown or hidden); otherwise a look-up.
    pub fn far_albedo(&mut self, frame_id: u64) -> Option<[f64; 3]> {
        if !self.has_surface(frame_id) {
            self.far_albedo.remove(&frame_id);
            return None;
        }
        let mut faces = Vec::with_capacity(usize::from(SURFACE_FACES));
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey {
                frame_id,
                face,
                level: 0,
                x: 0,
                y: 0,
            };
            match self.tiles.get(&key) {
                Some(State::Ready(g)) if !self.pending.contains(&key) => {
                    faces.push(Some(Arc::clone(g)))
                }
                Some(State::Empty | State::Gone) => faces.push(None),
                _ => {
                    self.far_albedo.remove(&frame_id);
                    return None;
                }
            }
        }
        let same = |held: &FarAlbedo| {
            (held.faces.iter().zip(&faces)).all(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            })
        };
        if let Some(held) = self.far_albedo.get(&frame_id) {
            if same(held) {
                return held.mean;
            }
        }
        let mut sum = [0.0; 3];
        let mut area = 0.0;
        for g in faces.iter().flatten() {
            let (s, a) = shown_area_sums(g);
            for b in 0..3 {
                sum[b] += s[b];
            }
            area += a;
        }
        let mean = (area > 0.0).then(|| sum.map(|v| v / area));
        self.far_albedo.insert(frame_id, FarAlbedo { faces, mean });
        mean
    }

    /// The level-0 tiles of `frame_id` that are built ([`CoarsePart`]),
    /// each with its shown
    /// sheets, by face.
    fn coarse_parts(&self, frame_id: u64) -> Vec<CoarsePart<'_>> {
        let mut parts = Vec::new();
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey {
                frame_id,
                face,
                level: 0,
                x: 0,
                y: 0,
            };
            if let Some(State::Ready(g)) = self.tiles.get(&key) {
                let sheets = (self.sheets(&key).into_iter())
                    .filter(|(layer, _)| !self.hidden.contains(layer))
                    .map(|(_, s)| s)
                    .collect();
                parts.push((face, g, sheets));
            }
        }
        parts
    }

    /// What [`Surfaces::coarse_tops`] of `frame_id` is made of, as the
    /// addresses of its level-0 tiles' geometries and shown sheets: the
    /// same list while the tops are the same.
    pub fn coarse_signature(&self, frame_id: u64) -> Vec<usize> {
        let mut out = Vec::new();
        for (face, g, sheets) in self.coarse_parts(frame_id) {
            out.push(usize::from(face));
            out.push(Arc::as_ptr(g) as usize);
            out.extend(sheets.iter().map(|s| Arc::as_ptr(s) as usize));
        }
        out
    }

    /// The tops of `frame_id`'s level-0 tiles that hide light
    /// (`rendering.md` section 9 item 3, [`crate::blockers`]): per face,
    /// at each vertex, the highest of the base's height and the top of
    /// every shown solid and fluid sheet present there; `None` for a face
    /// whose tile is not built.
    pub fn coarse_tops(&self, frame_id: u64) -> [Option<Vec<f32>>; 6] {
        let mut out: [Option<Vec<f32>>; 6] = Default::default();
        for (face, g, sheets) in self.coarse_parts(frame_id) {
            if g.heights.len() != VERTEX_COUNT {
                continue;
            }
            let tiles: Vec<&sheet::SheetTile> = (sheets.iter())
                .filter_map(|s| match s.as_ref() {
                    Sheet::Tile(t) => Some(t.as_ref()),
                    Sheet::Empty(_) => None,
                })
                .collect();
            let top = (0..VERTEX_COUNT)
                .map(|n| {
                    let (i, j) = ((n % TILE_VERTICES) as i64, (n / TILE_VERTICES) as i64);
                    let present: Vec<(bool, f32)> = (tiles.iter())
                        .map(|t| (sheet::present(t.presence[n]), t.top(i, j)))
                        .collect();
                    sheet::below(g.heights[n], &present)
                })
                .collect();
            out[usize::from(face)] = Some(top);
        }
        out
    }

    /// The surface of `frame_id` as its level-0 tiles declare it, once one
    /// of them has arrived drawn; `None` before.
    pub fn shape(&self, frame_id: u64) -> Option<SurfaceShape> {
        (0..SURFACE_FACES).find_map(|face| {
            let key = SurfaceKey {
                frame_id,
                face,
                level: 0,
                x: 0,
                y: 0,
            };
            match self.tiles.get(&key) {
                Some(State::Ready(g)) => Some(g.shape),
                Some(State::Compact(s)) => Some(s.shape),
                _ => None,
            }
        })
    }

    /// Asks for `key` unless it is cached or asked for already, and adds
    /// it to the wanted set with `priority` (projected size, pixels)
    /// unless it has arrived.
    fn want(&mut self, key: SurfaceKey, priority: f64) {
        self.asked.insert(key);
        match self.tiles.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(State::Requested);
                self.requests.push(key);
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                if !matches!(e.get(), State::Requested)
                    && !self.pending.contains(&key)
                    && !self.refresh.contains(&key)
                {
                    return;
                }
            }
        }
        self.wanted
            .get_or_insert_with(Vec::new)
            .push((key, priority));
    }

    /// The hidden layers, by index (`rendering.md` section 7 item 7).
    pub fn hidden_layers(&self) -> &BTreeSet<usize> {
        &self.hidden
    }

    /// Hides the layers in `hidden` (indices) and shows every other one
    /// (`rendering.md` section 7 item 7): every arrived tile is drawn again
    /// from its first shown base, or not at all when every base is hidden,
    /// and its material composited again from its shown overlays, so no
    /// stale material is drawn. A frame whose level-0 tiles all lose their
    /// base has no surface while they are hidden, and its cells are drawn.
    pub fn set_hidden_layers(&mut self, hidden: BTreeSet<usize>) {
        if hidden == self.hidden {
            return;
        }
        self.hidden = hidden;
        let mut frames = BTreeSet::new();
        for (key, layers) in &self.layers {
            let state = restate(*key, layers, &self.hidden, &self.tiles, &mut self.recompose);
            self.tiles.insert(*key, state);
            frames.insert(key.frame_id);
        }
        self.recount_all();
        for frame in frames {
            self.update_has_surface(frame);
        }
    }

    /// Takes up a build with another layer list (`client-compute.md`
    /// section 2.3): `map[i]` is layer `i`'s index in the new build
    /// ([`crate::protocol::BuildDescription::layer_map`]), `hidden` and
    /// `required` are the new build's hidden and required layers (the
    /// sheet layers are set apart, [`Surfaces::set_sheet_layers`]). Every
    /// held tile drops a gone layer's base, overlay, and sheet, takes its layers'
    /// new indices, and is drawn again from what is left; then every tile
    /// with an answer is asked for again while it stays drawn, so a new
    /// layer arrives.
    pub fn switch_layers(
        &mut self,
        map: &[Option<usize>],
        hidden: BTreeSet<usize>,
        required: BTreeSet<usize>,
    ) {
        let moved = |l: usize| map.get(l).copied().flatten();
        self.hidden = hidden;
        self.required = required;
        let mut frames = BTreeSet::new();
        for (key, l) in &mut self.layers {
            l.bases = (std::mem::take(&mut l.bases).into_iter())
                .filter_map(|b| {
                    Some(Base {
                        layer: moved(b.layer)?,
                        ..b
                    })
                })
                .collect();
            let orphans: BTreeSet<usize> = (l.targets.iter())
                .filter(|(_, t)| moved(*t).is_none())
                .map(|(o, _)| *o)
                .collect();
            l.overlays = (std::mem::take(&mut l.overlays).into_iter())
                .filter(|(i, _)| !orphans.contains(i))
                .filter_map(|(i, o)| Some((moved(i)?, o)))
                .collect();
            l.targets = (std::mem::take(&mut l.targets).into_iter())
                .filter_map(|(o, t)| Some((moved(o)?, moved(t)?)))
                .collect();
            l.sheets = (std::mem::take(&mut l.sheets).into_iter())
                .filter_map(|h| {
                    Some(HeldSheet {
                        layer: moved(h.layer)?,
                        ..h
                    })
                })
                .collect();
            l.sheets.sort_by_key(|h| h.layer);
            l.gas = (std::mem::take(&mut l.gas).into_iter())
                .filter_map(|(i, t)| Some((moved(i)?, t)))
                .collect();
            l.gas.sort_by_key(|(i, _)| *i);
            l.gas_arrived = l.gas_arrived.iter().filter_map(|&i| moved(i)).collect();
            l.failed = l.failed.iter().filter_map(|&i| moved(i)).collect();
            l.waiting = l.waiting.iter().filter_map(|&i| moved(i)).collect();
            l.bases.sort_by_key(|b| b.layer);
            l.overlays.sort_by_key(|(i, _)| *i);
            frames.insert(key.frame_id);
        }
        self.gas_layers = self.gas_layers.iter().filter_map(|&i| moved(i)).collect();
        self.sheet_kind_layers = (self.sheet_kind_layers.iter())
            .filter_map(|&i| moved(i))
            .collect();
        self.builds.clear();
        self.building.clear();
        self.recompose.clear();
        self.recomposing.clear();
        for (key, l) in &self.layers {
            // Not kept: drawn from the old layer list.
            self.tiles.remove(key);
            let state = restate(*key, l, &self.hidden, &self.tiles, &mut self.recompose);
            self.tiles.insert(*key, state);
        }
        self.recount_all();
        for frame in frames {
            self.update_has_surface(frame);
        }
        self.refresh = (self.tiles.iter())
            .filter(|(_, s)| !matches!(s, State::Requested))
            .map(|(k, _)| *k)
            .collect();
    }

    /// The `required` overlay layers, by index (`client-compute.md`
    /// section 2.2, [`crate::protocol::BuildDescription::required_layers`]):
    /// a tile waits on these until they arrive or fail before it replaces
    /// its parent.
    pub fn set_required_layers(&mut self, required: BTreeSet<usize>) {
        self.required = required;
    }

    /// The sheet layers, by index (`client-compute.md` section 2.2,
    /// [`crate::protocol::BuildDescription::sheet_layers`]): a tile waits
    /// on each shown one until its tile arrives or fails before it
    /// replaces its parent (`rendering.md` section 7 item 9).
    pub fn set_sheet_layers(&mut self, sheets: BTreeSet<usize>) {
        self.sheet_layers = sheets;
    }

    /// The decoded sheets `key` holds, each with its layer index, in layer
    /// order (`rendering.md` section 7 item 9): every sheet layer's tile
    /// that has arrived, empty or not. A compact tile holds only its empty
    /// sheets; the others are decoded again when it is built.
    pub fn sheets(&self, key: &SurfaceKey) -> Vec<(usize, Arc<Sheet>)> {
        (self.layers.get(key).into_iter())
            .flat_map(|l| l.sheets.iter())
            .filter_map(|h| Some((h.layer, Arc::clone(h.sheet.as_ref()?))))
            .collect()
    }

    /// The overlays of `key` that target a sheet, as
    /// [`DecodedTile::targets`]: held, and not composited over the base.
    pub fn overlay_targets(&self, key: &SurfaceKey) -> Vec<(usize, usize)> {
        self.layers
            .get(key)
            .map_or_else(Vec::new, |l| l.targets.clone())
    }

    /// The sheet tiles arrived and failed so far, and the bytes of the
    /// sheets held now (`crate::budget`, the overlay text).
    pub fn sheet_counts(&self) -> SheetCounts {
        SheetCounts {
            bytes: self.held.sheets,
            ..self.sheet_counts
        }
    }

    /// The gas tiles arrived and failed so far, and the bytes of the gas
    /// tiles held now ([`crate::gas`]).
    pub fn gas_counts(&self) -> GasCounts {
        GasCounts {
            bytes: self.held.gas,
            ..self.gas_counts
        }
    }

    /// The gas layers: the sheet layers a gas tile has arrived from
    /// (`client-compute.md` section 2.2). A gas layer is no part of the
    /// stack of sheets (`matter-format.md` 14.5).
    pub fn gas_layers(&self) -> &BTreeSet<usize> {
        &self.gas_layers
    }

    /// The non-empty gas tiles `key` holds, each with its layer index, in
    /// layer order, hidden layers included.
    pub fn gas(&self, key: &SurfaceKey) -> Vec<(usize, Arc<GasTile>)> {
        self.layers
            .get(key)
            .map_or_else(Vec::new, |l| l.gas.clone())
    }

    /// The gas field of `frame_id` ([`crate::gas::GasField`]): its shown
    /// gas layers' tiles at levels 0 to [`crate::gas::GAS_LEVEL`], over
    /// the reference ellipsoid of its level-0 tiles. `None` for a frame
    /// without surface tiles: its gas tiles are ignored (`rendering.md`
    /// section 9 item 2).
    pub fn gas_field(&self, frame_id: u64) -> Option<crate::gas::GasField> {
        if !self.has_surface(frame_id) {
            return None;
        }
        let shape = (0..SURFACE_FACES).find_map(|face| {
            let key = SurfaceKey {
                frame_id,
                face,
                level: 0,
                x: 0,
                y: 0,
            };
            let l = self.layers.get(&key)?;
            l.bases.first().map(|b| b.summary.shape)
        })?;
        let mut field = crate::gas::GasField::new(frame_id, shape.radius_xy, shape.radius_z);
        for (key, l) in &self.layers {
            if key.frame_id != frame_id || !crate::gas::fetched_level(key.level) {
                continue;
            }
            for (layer, t) in &l.gas {
                if !self.hidden.contains(layer) {
                    field.insert(*layer, Arc::clone(t));
                }
            }
        }
        Some(field)
    }

    /// The compact tiles wanted built since the last call, largest
    /// projected size first: the fetcher builds each off the frame thread
    /// ([`build_tile`]) and hands it back to [`Surfaces::complete_build`].
    pub fn take_builds(&mut self) -> Vec<BuildRequest> {
        let mut out: Vec<BuildRequest> = std::mem::take(&mut self.builds)
            .into_iter()
            .filter_map(|(key, priority)| {
                let l = self.layers.get(&key)?;
                let (layers, sections) = l
                    .bases
                    .iter()
                    .filter_map(|b| Some((b.layer, Arc::clone(b.section.as_ref()?))))
                    .unzip();
                Some(BuildRequest {
                    key,
                    sections,
                    layers,
                    priority,
                    overlays: l.overlays.clone(),
                    targets: l.targets.clone(),
                    sheet_sections: (l.sheets.iter())
                        .filter(|h| h.sheet.is_none())
                        .filter_map(|h| Some((h.layer, Arc::clone(h.section.as_ref()?))))
                        .collect(),
                    hidden: self.hidden.clone(),
                    held: None,
                })
            })
            .collect();
        for key in std::mem::take(&mut self.recompose) {
            // A tile compacted or dropped since is built again, if wanted,
            // as any compact tile is.
            let l = self.layers.get(&key);
            if let Some(req) = l.and_then(|l| l.recompose_request(key, &self.hidden)) {
                *self.recomposing.entry(key).or_default() += 1;
                out.push(req);
            }
        }
        sort_builds(&mut out);
        out
    }

    /// Applies a finished build ([`build_tile`]): the tile is built again
    /// and drawn from the next selection with the geometry the build
    /// composited. Only when the hidden set or the tile's overlays changed
    /// since the request is it composited again here, as a layer toggle
    /// does. A build for a tile no longer held, or already built again by
    /// a later arrival, is dropped.
    pub fn complete_build(&mut self, key: SurfaceKey, outcome: BuildOutcome) {
        if let Ok(
            built @ BuiltTile {
                recomposed: Some(over),
                ..
            },
        ) = &outcome
        {
            if let Some(n) = self.recomposing.get_mut(&key) {
                *n -= 1;
                if *n == 0 {
                    self.recomposing.remove(&key);
                }
            }
            let Some(l) = self.layers.get_mut(&key) else {
                return;
            };
            // Kept only when the tile still holds what it was composited
            // from; else composited again.
            let held = l
                .drawn_base(&self.hidden)
                .is_some_and(|g| Arc::ptr_eq(g, over));
            let same = held
                && built.hidden == self.hidden
                && l.overlays.len() == built.overlays
                && l.decoded_sheets() == built.sheets.len();
            let state = if same {
                built.drawn.clone().map_or(State::Empty, State::Ready)
            } else {
                restate(key, l, &self.hidden, &self.tiles, &mut self.recompose)
            };
            self.tiles.insert(key, state);
            self.recount(key);
            return;
        }
        self.building.remove(&key);
        let Some(l) = self.layers.get_mut(&key) else {
            return;
        };
        if l.built() {
            return;
        }
        match outcome {
            Ok(built) => {
                for b in &mut l.bases {
                    if let Some((_, g)) = built.bases.iter().find(|(layer, _)| *layer == b.layer) {
                        b.geometry = Some(Arc::clone(g));
                    }
                }
                for h in &mut l.sheets {
                    if let Some((_, t)) = built.sheets.iter().find(|(layer, _)| *layer == h.layer) {
                        h.sheet.get_or_insert_with(|| Arc::clone(t));
                    }
                }
                let same = built.hidden == self.hidden && l.overlays.len() == built.overlays;
                let state = match (same, built.drawn) {
                    (true, Some(g)) => State::Ready(g),
                    (true, None) => State::Empty,
                    (false, _) => restate(key, l, &self.hidden, &self.tiles, &mut self.recompose),
                };
                self.tiles.insert(key, state);
                self.recount(key);
            }
            Err(reason) => {
                tracing::warn!(key = %key, "surface tile is invalid: {reason}");
                self.forget_layers(key);
                self.pending.remove(&key);
                self.tiles.insert(key, State::Gone);
            }
        }
    }

    /// Builds every compact tile wanted built on this thread: for tests
    /// and tools that run the selection without a fetcher.
    pub fn build_now(&mut self) {
        for req in self.take_builds() {
            let outcome = build_tile(&req);
            self.complete_build(req.key, outcome);
        }
    }

    /// Marks `key` wanted built by this selection and asks for its build
    /// when it is compact (module docs).
    fn want_built(&mut self, key: SurfaceKey, priority: f64, reason: BuiltReason) {
        // A drawn tile counts as drawn whatever else it is wanted for.
        if reason == BuiltReason::Drawn {
            self.want_built.insert(key, reason);
        } else {
            self.want_built.entry(key).or_insert(reason);
        }
        if let Some(l) = self.layers.get_mut(&key) {
            l.wanted_at = self.now;
        }
        if matches!(self.tiles.get(&key), Some(State::Compact(_))) && self.building.insert(key) {
            self.builds.push((key, priority));
        }
    }

    /// Returns every built tile that is not a level-0 tile and has not
    /// been wanted built for [`BUILT_GRACE_SECONDS`] to compact, unless
    /// built tiles are kept while the camera moves.
    fn compact_unwanted(&mut self) {
        if self.keep_built {
            return;
        }
        let now = self.now;
        let mut left = self.compact_limit.unwrap_or(COMPACT_PER_PASS);
        for (key, l) in &mut self.layers {
            if key.level == 0 || !l.built() || !l.can_compact() {
                continue;
            }
            if now - l.wanted_at >= BUILT_GRACE_SECONDS {
                l.compact();
                let state = l.state(&self.hidden);
                self.held.recount(l, Some(&state));
                if let Some(State::Ready(g)) = self.tiles.insert(*key, state) {
                    crate::discard::later(g);
                }
                left -= 1;
                if left == 0 {
                    // The rest go in the passes that follow.
                    break;
                }
            }
        }
    }

    /// The geometry drawn for `key`, if it is ready.
    pub fn drawn_geometry(&self, key: &SurfaceKey) -> Option<&Arc<TileGeometry>> {
        self.ready(key)
    }

    /// The keys to request now.
    pub fn take_requests(&mut self) -> Vec<SurfaceKey> {
        std::mem::take(&mut self.requests)
    }

    /// The latest selection's wanted set, once per selection: every tile
    /// it wants that has not arrived, each with its projected size,
    /// pixels, as priority (level-0 roots at
    /// [`crate::directions::REQUESTED_PRIORITY`]). A tile asked for before
    /// and left out of this set is forgotten, since the fetcher drops it.
    pub fn take_wanted(&mut self) -> Option<Vec<(SurfaceKey, f64)>> {
        self.requests.clear();
        let wanted = self.wanted.take()?;
        let keep: std::collections::HashSet<SurfaceKey> = wanted.iter().map(|(k, _)| *k).collect();
        self.tiles
            .retain(|k, s| !matches!(s, State::Requested) || keep.contains(k));
        Some(wanted)
    }

    /// Applies a finished request without overlays.
    pub fn complete(
        &mut self,
        key: SurfaceKey,
        outcome: Result<Option<Arc<TileGeometry>>, String>,
    ) {
        self.complete_layers(
            key,
            outcome.map(|base| DecodedTile {
                bases: base.into_iter().map(|b| (0, b)).collect(),
                ..DecodedTile::default()
            }),
            false,
        );
    }

    /// Applies a finished or partly finished request
    /// (`rendering.md` section 7 items 6 and 9): the tile is drawn with the
    /// overlays it has, and a later completion with more overlays replaces
    /// its material (a new geometry, so its GPU copy is rebuilt); the
    /// sheets that have arrived are held beside them, in layer order.
    /// `partial` is `true` while overlays or sheets are still to come. An
    /// invalid overlay or sheet is logged once and the tile is drawn
    /// without it.
    ///
    /// Completions of one request may arrive out of order (the native
    /// fetcher decodes each on its own thread): a partial completion is
    /// ignored when the tile already holds the request's final one, or as
    /// many overlays and sheets (arrived or failed), so a stale partial
    /// never replaces a fuller tile.
    pub fn complete_layers(
        &mut self,
        key: SurfaceKey,
        outcome: Result<DecodedTile, String>,
        partial: bool,
    ) {
        if partial {
            if let (Some(held), Ok(d)) = (self.layers.get(&key), &outcome) {
                // Overlays and sheets that failed count as arrived: a later
                // completion holds them too.
                let had = held.overlays.len()
                    + held.sheets.len()
                    + held.gas_arrived.len()
                    + held.failed.len();
                let has = d.overlays.len() + d.sheets.len() + d.gas.len() + d.failed.len();
                if !self.pending.contains(&key) || had >= has {
                    return;
                }
            }
        }
        if partial {
            self.pending.insert(key);
        } else {
            self.pending.remove(&key);
            self.refresh.remove(&key);
        }
        let held = self.forget_layers(key);
        let state = match outcome {
            Ok(DecodedTile {
                bases,
                sections,
                overlays,
                targets,
                sheets,
                sheet_sections,
                sheet_bounds,
                gas,
                mut failed,
                waiting,
            }) if !bases.is_empty() => {
                let arrived_at = held.as_ref().map_or(self.now, |h| h.arrived_at);
                // Kept built only when wanted built now or within the
                // grace time (module docs); level-0 tiles always are.
                let wanted_at = if key.level == 0 || self.want_built.contains_key(&key) {
                    self.now
                } else {
                    held.as_ref().map_or(f64::NEG_INFINITY, |h| h.wanted_at)
                };
                let keep = self.now - wanted_at < BUILT_GRACE_SECONDS;
                let mut sections = sections.into_iter();
                let bases = bases
                    .into_iter()
                    .map(|(layer, g)| Base {
                        layer,
                        section: sections.next(),
                        summary: TileSummary::of(&g),
                        geometry: Some(g),
                    })
                    .collect();
                let had: BTreeSet<usize> = (held.iter())
                    .flat_map(|h| h.sheets.iter().map(|s| s.layer))
                    .collect();
                // A layer is a gas layer once a tile of it is a gas tile,
                // a layer of sheets once one is a sheet tile; a tile of
                // the other kind fails (`client-compute.md` section 2.2).
                let mut sheets = sheets;
                sheets.retain(|(l, _)| {
                    let mixed = self.gas_layers.contains(l);
                    if mixed {
                        failed.push((*l, "a sheet tile under a gas layer".to_string()));
                    } else {
                        self.sheet_kind_layers.insert(*l);
                    }
                    !mixed
                });
                let mut gas = gas;
                gas.retain(|(l, _)| {
                    let mixed = self.sheet_kind_layers.contains(l);
                    if mixed {
                        failed.push((*l, "a gas tile under a layer of sheets".to_string()));
                    } else {
                        self.gas_layers.insert(*l);
                    }
                    !mixed
                });
                failed.sort_by_key(|(l, _)| *l);
                let had_gas: BTreeSet<usize> = (held.iter())
                    .flat_map(|h| h.gas_arrived.iter().copied())
                    .collect();
                self.gas_counts.arrived +=
                    gas.iter().filter(|(l, _)| !had_gas.contains(l)).count() as u64;
                let gas_arrived: BTreeSet<usize> = gas.iter().map(|(l, _)| *l).collect();
                let gas: Vec<(usize, Arc<GasTile>)> = (gas.into_iter())
                    .filter_map(|(l, t)| Some((l, t?)))
                    .collect();
                let mut known = held.map(|h| h.failed).unwrap_or_default();
                for (layer, reason) in failed {
                    if known.insert(layer) {
                        let what = if self.gas_layers.contains(&layer) {
                            self.gas_counts.failed += 1;
                            "gas"
                        } else if self.sheet_layers.contains(&layer) {
                            self.sheet_counts.failed += 1;
                            "sheet"
                        } else {
                            "overlay"
                        };
                        tracing::warn!(key = %key, layer, "{what} tile is invalid: {reason}");
                    }
                }
                self.sheet_counts.arrived +=
                    sheets.iter().filter(|(l, _)| !had.contains(l)).count() as u64;
                let sheets = (sheets.into_iter())
                    .map(|(layer, t)| HeldSheet {
                        layer,
                        section: (sheet_sections.iter())
                            .find(|(l, _)| *l == layer)
                            .map(|(_, b)| Arc::clone(b)),
                        sheet: Some(t),
                        bounds: (sheet_bounds.iter())
                            .find(|(l, _)| *l == layer)
                            .map(|(_, b)| *b),
                    })
                    .collect();
                let waiting = if partial { waiting } else { Vec::new() };
                let mut layers = TileLayers {
                    bases,
                    overlays,
                    targets,
                    sheets,
                    gas,
                    gas_arrived,
                    failed: known,
                    waiting,
                    arrived_at,
                    wanted_at,
                    used_at: self.now,
                    counted: (0, 0, 0),
                };
                if !keep && layers.can_compact() {
                    layers.compact();
                }
                let state = restate(key, &layers, &self.hidden, &self.tiles, &mut self.recompose);
                self.layers.insert(key, layers);
                state
            }
            Ok(_) => State::Empty,
            Err(reason) => {
                tracing::warn!(key = %key, "surface tile is invalid: {reason}");
                self.pending.remove(&key);
                State::Gone
            }
        };
        self.tiles.insert(key, state);
        self.recount(key);
        if key.level == 0 {
            self.update_has_surface(key.frame_id);
        }
    }

    /// Records whether `frame_id` has a surface once all six of its
    /// level-0 tiles have an answer: whether any of them is drawn.
    fn update_has_surface(&mut self, frame_id: u64) {
        {
            let roots: Vec<Option<&State>> = (0..SURFACE_FACES)
                .map(|f| {
                    self.tiles.get(&SurfaceKey {
                        frame_id,
                        face: f,
                        level: 0,
                        x: 0,
                        y: 0,
                    })
                })
                .collect();
            if roots
                .iter()
                .all(|s| !matches!(s, None | Some(State::Requested)))
            {
                let any = roots
                    .iter()
                    .any(|s| matches!(s, Some(State::Ready(_) | State::Compact(_))));
                self.has_surface.insert(frame_id, any);
            }
        }
    }

    fn ready(&self, key: &SurfaceKey) -> Option<&Arc<TileGeometry>> {
        match self.tiles.get(key) {
            Some(State::Ready(g)) => Some(g),
            _ => None,
        }
    }

    /// Selects the tiles to draw for `camera` and asks for missing ones
    /// (module docs). `frames` are the frames worth looking at (in range,
    /// with mass); each gets its six roots asked for once. `now`, seconds,
    /// is the selection's clock ([`OVERLAY_WAIT_SECONDS`]).
    pub fn select(
        &mut self,
        system: &FrameSystem,
        camera: &Camera,
        view_px: (u32, u32),
        frames: &[u64],
        now: f64,
    ) {
        self.now = now;
        let mut laps = crate::clock::Laps::start();
        let focal = focal_px(f64::from(view_px.1.max(1)), camera.fov_y);
        let aspect = f64::from(view_px.0.max(1)) / f64::from(view_px.1.max(1));
        let half_y = 0.5 * camera.fov_y;
        let half_x = (half_y.tan() * aspect).atan();
        let cone = (half_x.tan().hypot(half_y.tan())).atan() * VIEW_MARGIN;
        let mut drawn = Vec::new();
        self.used.clear();
        self.asked.clear();
        self.want_built.clear();
        self.wanted = Some(Vec::new());
        for &frame in frames {
            for face in 0..SURFACE_FACES {
                self.want(
                    SurfaceKey {
                        frame_id: frame,
                        face,
                        level: 0,
                        x: 0,
                        y: 0,
                    },
                    crate::directions::REQUESTED_PRIORITY,
                );
            }
            if !self.has_surface(frame) {
                continue;
            }
            let cam = crate::stream::camera_in_frame(system, camera, frame);
            let cam = [cam.x, cam.y, cam.z];
            let forward = system.root_orientation(frame).conjugate().rotate(
                camera
                    .root_orientation(system)
                    .rotate(Vec3::new(0.0, 0.0, -1.0)),
            );
            let up = system.root_orientation(frame).conjugate().rotate(
                camera
                    .root_orientation(system)
                    .rotate(Vec3::new(0.0, 1.0, 0.0)),
            );
            let forward = [forward.x, forward.y, forward.z];
            let sides = view_sides(
                forward,
                [up.x, up.y, up.z],
                half_x * VIEW_MARGIN,
                half_y * VIEW_MARGIN,
            );
            let picture = view_sides(
                forward,
                [up.x, up.y, up.z],
                half_x * PICTURE_MARGIN,
                half_y * PICTURE_MARGIN,
            );
            let first = drawn.len();
            self.select_in_view(
                frame,
                cam,
                forward,
                focal,
                (cone, sides, picture),
                &mut drawn,
            );
            let nearest = (drawn[first..].iter())
                .map(|t| box_distance(cam, t.geometry.drawn_bounds()))
                .fold(f64::INFINITY, f64::min);
            if nearest.is_finite() {
                self.nearest.insert(frame, nearest);
            } else {
                self.nearest.remove(&frame);
            }
        }
        self.drawn = drawn;
        for k in &self.used {
            if let Some(l) = self.layers.get_mut(k) {
                l.used_at = now;
            }
        }
        laps.lap(&mut self.phases, crate::clock::Phase::Walk);
        self.compact_unwanted();
        laps.lap(&mut self.phases, crate::clock::Phase::Compact);
    }

    /// Where the selections' time went since the last call
    /// ([`crate::clock::Phase::Walk`], [`crate::clock::Phase::Compact`]).
    pub fn take_phases(&mut self) -> crate::clock::PhaseTimes {
        self.phases.take()
    }

    /// The selection of one frame with a surface (module docs): `cam` and
    /// the unit `forward` in frame coordinates, the view's focal length in
    /// pixels and the half angle of a cone holding the view.
    pub fn select_in_frame(
        &mut self,
        frame: u64,
        cam: [f64; 3],
        forward: [f64; 3],
        focal: f64,
        cone: f64,
        drawn: &mut Vec<TileDrawInfo>,
    ) {
        self.select_in_view(
            frame,
            cam,
            forward,
            focal,
            (cone, [[0.0; 3]; 4], [[0.0; 3]; 4]),
            drawn,
        );
    }

    /// [`Surfaces::select_in_frame`] for a view with sides: `view` is the
    /// cone's half angle and the four sides ([`view_sides`]).
    fn select_in_view(
        &mut self,
        frame: u64,
        cam: [f64; 3],
        forward: [f64; 3],
        focal: f64,
        (cone, sides, picture): (f64, [[f64; 3]; 4], [[f64; 3]; 4]),
        drawn: &mut Vec<TileDrawInfo>,
    ) {
        let anchor = self.anchor(frame, cam);
        let roots: Vec<SurfaceKey> = (0..SURFACE_FACES)
            .map(|face| SurfaceKey {
                frame_id: frame,
                face,
                level: 0,
                x: 0,
                y: 0,
            })
            .collect();
        // What hides the far side (`rendering.md` 7.2); none, no hiding.
        // The reference shape shrunk to the lowest height a level-0 tile
        // declares: the frame's surface never dips into it.
        let occluder = roots
            .iter()
            .filter_map(|k| self.ready(k).map(|g| g.shape))
            .map(occluder_radii)
            .reduce(|m, r| core::array::from_fn(|n| m[n].min(r[n])))
            .unwrap_or([0.0; 3]);
        let walk = Walk {
            cam,
            forward,
            focal,
            cone,
            sides,
            picture,
            occluder,
            anchor,
        };
        for key in roots.into_iter().rev() {
            self.cover(key, None, &walk, drawn);
        }
    }

    /// What the selection holds of `key` without its geometry: its
    /// summary, built or compact (`rendering.md` 3.5).
    fn summary(&self, key: &SurfaceKey) -> Option<TileSummary> {
        match self.tiles.get(key) {
            Some(State::Ready(g)) => Some(TileSummary::of(g)),
            Some(State::Compact(s)) => Some(*s),
            _ => None,
        }
    }

    /// Whether a tile with `summary` is in the view (the cone around it
    /// and its four sides, both widened by [`VIEW_MARGIN`]) and not below
    /// the horizon, or lies under the camera: otherwise nothing of it is
    /// drawn or refined. The surface under the camera is always drawn, so
    /// the height of the drawn surface there can be asked whatever the
    /// camera looks at (`surfaceHeight`).
    fn visible(walk: &Walk, summary: &TileSummary) -> bool {
        under(walk.cam, summary.bounds)
            || (in_cone(walk.cam, walk.forward, summary.bounds, walk.cone)
                && in_sides(walk.cam, &walk.sides, summary.bounds)
                && !below_shape(walk.cam, summary.bounds, walk.occluder))
    }

    /// Whether `key` may take its part in its parent's split before its
    /// geometry is needed: it is empty, or it has arrived with a surface
    /// and the overlays and sheets it waits for (`rendering.md` section 7
    /// items 6 and 9): every shown overlay layer has arrived for it,
    /// failed for it, or is not `required` and [`OVERLAY_WAIT_SECONDS`]
    /// have passed since its surface tile arrived, and every shown sheet
    /// layer has arrived or failed for it. A hidden layer is never waited
    /// for.
    fn arrived_for_split(&self, key: &SurfaceKey) -> bool {
        match self.tiles.get(key) {
            Some(State::Empty) => true,
            Some(State::Ready(_) | State::Compact(_)) => self.layers.get(key).is_none_or(|l| {
                let waited = self.now - l.arrived_at >= OVERLAY_WAIT_SECONDS;
                l.waiting.iter().all(|layer| {
                    self.hidden.contains(layer)
                        || l.failed.contains(layer)
                        || (waited
                            && !self.required.contains(layer)
                            && !self.sheet_layers.contains(layer))
                })
            }),
            _ => false,
        }
    }

    /// Covers the part of the view `key` holds (module docs), pushing
    /// what it draws onto `drawn` in walk order. The walk reads only
    /// summaries; geometry is needed only for a tile drawn. A tile within
    /// its split distance splits where its children cover their parts; a
    /// tile beyond it is drawn when built, and covered by its children
    /// until it is (it is about to join). Where a child cannot cover its
    /// part, the tile draws its own quarter for it when built, and
    /// otherwise `up`, the nearest built ancestor, draws that part of
    /// itself ([`part_indices`]), so one missing tile changes only its own
    /// part (falling back per quarter). Returns `false`, pushing nothing,
    /// when the part cannot be covered yet with built tiles and there is
    /// no `up`, so the view is never open (`rendering.md` 3.3).
    fn cover(
        &mut self,
        key: SurfaceKey,
        up: Option<SurfaceKey>,
        walk: &Walk,
        drawn: &mut Vec<TileDrawInfo>,
    ) -> bool {
        self.used.insert(key);
        let Some(s) = self.summary(&key) else {
            // Empty: nothing to draw. Not arrived: nothing to draw with.
            return matches!(self.tiles.get(&key), Some(State::Empty));
        };
        if !Self::visible(walk, &s) {
            return true;
        }
        let d = box_distance(walk.cam, s.bounds);
        let r = range(s.edge, s.max_edge, walk.focal) * self.detail_factor();
        let children = key.children();
        // A child's projected edge: half the parent's.
        let px = 0.5 * s.edge * walk.focal / d.max(f64::MIN_POSITIVE);
        if let Some(ch) = children {
            self.used.extend(ch);
            if d < r * if self.hold_ahead { 1.0 } else { PREFETCH } {
                for c in ch {
                    self.want(c, px);
                }
            }
        }
        let built = matches!(self.tiles.get(&key), Some(State::Ready(_)));
        // At least one child has a surface: deeper keys a module leaves
        // empty end the refinement at this tile.
        let split =
            d < r && children.is_some_and(|ch| ch.iter().any(|c| self.summary(c).is_some()));
        if !split && d < r || d >= r && built {
            if !built {
                return false;
            }
            self.draw(key, WHOLE_INDICES, walk, drawn);
            return true;
        }
        if !built {
            if d >= r {
                // Beyond its split distance and not built: its built
                // children keep drawing until it is, then it joins.
                self.want_built(key, 2.0 * px, BuiltReason::Join);
            }
            if children.is_none() {
                return false;
            }
        }
        let Some(ch) = children else {
            return false;
        };
        // Each child that arrived with the overlays it waits for
        // (`rendering.md` 7.6) covers its part if it can.
        let below = if built { Some(key) } else { up };
        // A child beyond this tile's split distance stays this tile's
        // quarter (module docs, splitting by quarter): only within it
        // does the child's finer grid show anything.
        let far: [bool; 4] = core::array::from_fn(|q| {
            d < r
                && self
                    .summary(&ch[q])
                    .is_some_and(|cs| box_distance(walk.cam, cs.bounds) >= r)
        });
        if !built && far.contains(&true) {
            // It draws those quarters itself, so it is needed built.
            self.want_built(key, 2.0 * px, BuiltReason::Fallback);
        }
        let mut parts: [Option<Vec<TileDrawInfo>>; 4] = Default::default();
        for q in (0..4).rev() {
            let mut part = Vec::new();
            if !far[q]
                && self.arrived_for_split(&ch[q])
                && self.cover(ch[q], below, walk, &mut part)
            {
                parts[q] = Some(part);
            }
        }
        if d < r {
            // The children that cannot cover their parts yet are wanted
            // built (module docs).
            for q in 0..4 {
                let c = ch[q];
                if parts[q].is_none()
                    && !far[q]
                    && self.summary(&c).is_some_and(|cs| Self::visible(walk, &cs))
                {
                    self.want_built(c, px, BuiltReason::Split);
                }
            }
        }
        if parts.iter().all(Option::is_some) {
            for part in parts.into_iter().rev().flatten() {
                drawn.extend(part);
            }
            return true;
        }
        let Some(from) = below else {
            return false;
        };
        // A part deeper than single quads of `from` cannot be drawn
        // alone: a coarser part holding this tile is drawn instead.
        if ch[0].level - from.level > PART_LEVELS {
            return false;
        }
        if from == key && parts.iter().all(Option::is_none) {
            self.draw(key, WHOLE_INDICES, walk, drawn);
            return true;
        }
        for q in (0..4).rev() {
            match parts[q].take() {
                Some(part) => drawn.extend(part),
                None => {
                    let indices = part_indices(from, ch[q]).unwrap_or(WHOLE_INDICES);
                    self.draw(from, indices, walk, drawn);
                }
            }
        }
        true
    }

    /// Pushes the `indices` range of the built `key` onto `drawn`, and
    /// wants its ancestors kept built as the fallback for it (module docs).
    fn draw(
        &mut self,
        key: SurfaceKey,
        indices: std::ops::Range<u32>,
        walk: &Walk,
        drawn: &mut Vec<TileDrawInfo>,
    ) {
        let Some(State::Ready(geo)) = self.tiles.get(&key) else {
            return;
        };
        let geo = Arc::clone(geo);
        let d = box_distance(walk.cam, geo.drawn_bounds()).max(f64::MIN_POSITIVE);
        let morph = if key.level == 0 {
            [f32::INFINITY; 2]
        } else {
            let r = range(geo.edge, geo.max_edge, walk.focal) * self.detail_factor();
            let parent_range = r * 2.0;
            [(MORPH_START * parent_range) as f32, parent_range as f32]
        };
        self.want_built(key, f64::INFINITY, BuiltReason::Drawn);
        let mut up = key.parent();
        while let Some(p) = up {
            self.want_built(p, geo.edge * walk.focal / d, BuiltReason::Fallback);
            up = p.parent();
        }
        // Outside the picture: wanted built as above, so it is ready for a
        // turn, and not drawn. The tile under the camera is always drawn
        // (`surfaceHeight` answers from it).
        let whole = geo.drawn_bounds();
        let entry = |indices: std::ops::Range<u32>| TileDrawInfo {
            geometry: Arc::clone(&geo),
            anchor: walk.anchor,
            morph,
            indices,
            rhythms: Vec::new(),
            agitation: None,
        };
        let block = WHOLE_INDICES.end / (BLOCKS_PER_SIDE * BLOCKS_PER_SIDE) as u32;
        let aligned = indices.start.is_multiple_of(block) && indices.len() as u32 >= block;
        if walk.picture == [[0.0; 3]; 4] {
            // A view without a picture's sides: nothing is left out.
            drawn.push(entry(indices));
            return;
        }
        if under(walk.cam, whole) || !aligned {
            // Not taken apart: under the camera, or a part smaller than a
            // block.
            if under(walk.cam, whole) || in_sides(walk.cam, &walk.picture, whole) {
                drawn.push(entry(indices));
            }
            return;
        }
        // Block by block: a whole tile or a whole quarter in the picture
        // stays one entry; otherwise each of its blocks in the picture is
        // drawn alone.
        // A block is tested like a tile (`Self::visible`), with its own
        // smaller box: in the picture and not below the horizon. A large
        // tile's box reaches over the horizon long after most of the tile
        // is under it.
        let inside = |b: u32| {
            // The base's block and its shown sheets' tops over it.
            let bounds = (geo.sheets.iter())
                .filter(|m| m.can_show)
                .filter_map(|m| m.block_bounds.get(b as usize))
                .fold(geo.block_bounds[b as usize], crate::sheet_mesh::union);
            in_sides(walk.cam, &walk.picture, bounds)
                && !below_shape(walk.cam, bounds, walk.occluder)
        };
        let blocks = (indices.start / block)..(indices.end / block);
        if blocks.clone().all(inside) {
            drawn.push(entry(indices));
            return;
        }
        let mut b = blocks.start;
        while b < blocks.end {
            if b % 4 == 0 && b + 4 <= blocks.end && (b..b + 4).all(inside) {
                drawn.push(entry(b * block..(b + 4) * block));
                b += 4;
                continue;
            }
            if inside(b) {
                drawn.push(entry(b * block..(b + 1) * block));
            }
            b += 1;
        }
    }

    /// The tiles of the latest selection.
    pub fn drawn(&self) -> &[TileDrawInfo] {
        &self.drawn
    }

    /// The drawn tiles a finer tile is on its way for: a child asked for
    /// and not yet arrived (`surfaceHeight`'s `finer`, `docs/api.md`
    /// section 6).
    pub fn coarse_drawn(&self) -> Vec<SurfaceKey> {
        self.drawn
            .iter()
            .map(|t| t.geometry.key)
            .filter(|k| {
                k.children().is_some_and(|ch| {
                    ch.iter().any(|c| {
                        matches!(self.tiles.get(c), Some(State::Requested))
                            || self.requests.contains(c)
                            || self.building.contains(c)
                    })
                })
            })
            .collect()
    }

    /// Whether every root and every tile the latest selection would split
    /// toward has arrived and is built: nothing requested or wanted built
    /// is outstanding, and no tile the selection wants still waits on an
    /// overlay or sheet layer's tile (`rendering.md` section 7 items 6 and
    /// 9; a hidden layer's is not fetched and not waited for).
    pub fn settled(&self) -> bool {
        !self.pending.iter().any(|k| self.want_built.contains_key(k))
            && self.requests.is_empty()
            && self.builds.is_empty()
            && self.building.is_empty()
            && self.recompose.is_empty()
            && self.recomposing.is_empty()
            && !self.tiles.values().any(|s| matches!(s, State::Requested))
            && !self.refresh.iter().any(|k| self.asked.contains(k))
    }

    /// Cached tiles, for the overlay.
    pub fn cached(&self) -> usize {
        self.tiles.len()
    }

    /// The frame's anchor, moved (snapped to [`ANCHOR_GRID`]) when the
    /// camera is more than [`ANCHOR_REACH`] from it, or proportionally
    /// more while nothing drawn is near ([`ANCHOR_NEAR`]).
    fn anchor(&mut self, frame: u64, cam: [f64; 3]) -> Anchor {
        let snap = |v: f64| (v / ANCHOR_GRID).round() * ANCHOR_GRID;
        let next = |generation| Anchor {
            position: cam.map(snap),
            generation,
        };
        let a = *self.anchors.entry(frame).or_insert_with(|| next(0));
        let nearest = self.nearest.get(&frame).copied().unwrap_or(0.0);
        let reach = ANCHOR_REACH * (nearest / ANCHOR_NEAR).max(1.0);
        let far = (0..3).any(|n| (cam[n] - a.position[n]).abs() > reach);
        if far {
            let moved = next(a.generation + 1);
            self.anchors.insert(frame, moved);
            moved
        } else {
            a
        }
    }

    /// Keeps built tiles built past [`BUILT_GRACE_SECONDS`] while `keep`
    /// is `true`: the camera moves, and the room the budget leaves holds
    /// what the view just left (`crate::budget::SETTLE_FRACTION`).
    pub fn set_keep_built(&mut self, keep: bool) {
        self.keep_built = keep;
    }

    /// Holds asking ahead ([`PREFETCH`]) while `hold` is `true`: the
    /// memory budget is exceeded (`crate::budget`).
    pub fn set_hold_ahead(&mut self, hold: bool) {
        self.hold_ahead = hold;
    }

    /// Sets the detail factor's step ([`crate::budget::Detail`]): from
    /// the next selection every split distance is scaled by
    /// [`crate::budget::DETAIL_STEP`] to the power `step`, so the view
    /// draws fewer, coarser tiles; 0 is full detail. Joining waits for
    /// the parent to be built, as for any join, so the view is never open
    /// (`rendering.md` 3.3).
    pub fn set_detail_step(&mut self, step: u8) {
        self.detail_step = step;
    }

    /// The detail factor the selection scales split distances by.
    pub fn detail_factor(&self) -> f64 {
        crate::budget::DETAIL_STEP.powi(i32::from(self.detail_step))
            * self.detail_scale.unwrap_or(1.0)
    }

    /// Sets the setting's factor on every split distance
    /// ([`crate::settings::Tuning::detail_scale`]), on top of the detail
    /// factor's steps.
    pub fn set_detail_scale(&mut self, scale: f64) {
        self.detail_scale = Some(scale);
    }

    /// Sets the most built tiles one selection returns to compact, at
    /// least 1.
    pub fn set_compact_per_pass(&mut self, most: usize) {
        self.compact_limit = Some(most.max(1));
    }

    /// Bytes every held tile counts against the memory budget
    /// (`crate::budget`): each entry's key and state, and each arrived
    /// tile's sections, overlays, and geometry.
    ///
    /// Read from the running totals: every change to a tile counts it
    /// again ([`Surfaces::recount`]), so this costs no walk over the tiles.
    pub fn held_bytes(&self) -> u64 {
        debug_assert_eq!(self.held, self.count_held(), "running totals drifted");
        let entry = std::mem::size_of::<(SurfaceKey, State)>() as u64;
        self.tiles.len() as u64 * entry + self.held.layers
    }

    /// The totals counted afresh by walking every tile: what the running
    /// totals must equal.
    fn count_held(&self) -> HeldTotals {
        let mut n = HeldTotals::default();
        for (k, l) in &self.layers {
            if let Some(s) = self.tiles.get(k) {
                n.layers += l.bytes(s);
            }
            n.sheets += l.sheet_bytes();
            n.gas += l.gas_bytes();
        }
        n
    }

    /// Counts `key` again after its layers or its state changed.
    fn recount(&mut self, key: SurfaceKey) {
        if let Some(l) = self.layers.get_mut(&key) {
            self.held.recount(l, self.tiles.get(&key));
        }
    }

    /// Counts every tile again, after a change to all of them.
    fn recount_all(&mut self) {
        for (k, l) in &mut self.layers {
            self.held.recount(l, self.tiles.get(k));
        }
    }

    /// Drops `key`'s layers, taking them off the running totals.
    fn forget_layers(&mut self, key: SurfaceKey) -> Option<TileLayers> {
        let l = self.layers.remove(&key)?;
        self.held.forget(&l);
        Some(l)
    }

    /// The drawn tiles and every ancestor the selection walks to reach
    /// them: never evicted, even over the budget.
    fn drawn_and_ancestors(&self) -> std::collections::HashSet<SurfaceKey> {
        let mut out = std::collections::HashSet::new();
        for t in &self.drawn {
            let mut k = Some(t.geometry.key);
            while let Some(key) = k {
                if !out.insert(key) {
                    break;
                }
                k = key.parent();
            }
        }
        out
    }

    /// The built tiles eviction over the budget may take back to compact
    /// (`crate::budget`): those that are not level-0 and not wanted built
    /// (drawn ones are), with their last use. The ancestors the walk
    /// passes through need only their summaries. The bytes are left at 0:
    /// what going compact frees is known once it is done
    /// ([`Surfaces::compact_tile`]).
    pub fn compaction_candidates(&self) -> Vec<crate::budget::Candidate<SurfaceKey>> {
        let mut items = Vec::new();
        for (k, l) in &self.layers {
            if k.level == 0 || !l.built() || !l.can_compact() || self.want_built.contains_key(k) {
                continue;
            }
            items.push(crate::budget::Candidate {
                last_used: l.used_at,
                level: k.level,
                key: *k,
                bytes: 0,
            });
        }
        items
    }

    /// Takes the built tile `key` back to compact (eviction over the
    /// budget) and returns the bytes that freed.
    pub fn compact_tile(&mut self, key: SurfaceKey) -> u64 {
        let Some(l) = self.layers.get_mut(&key) else {
            return 0;
        };
        let before = self.tiles.get(&key).map_or(0, |s| l.bytes(s));
        l.compact();
        let state = l.state(&self.hidden);
        let after = l.bytes(&state);
        self.held.recount(l, Some(&state));
        if let Some(State::Ready(g)) = self.tiles.insert(key, state) {
            crate::discard::later(g);
        }
        before.saturating_sub(after)
    }

    /// Takes built tiles back to compact while `over` bytes remain, least
    /// recently used first, the deepest on a tie
    /// ([`Surfaces::compaction_candidates`]). Takes the bytes freed off
    /// `over` and returns how many tiles went compact.
    #[cfg(test)]
    pub fn compact_over(&mut self, over: &mut u64) -> usize {
        let mut items = self.compaction_candidates();
        crate::budget::sort_candidates(&mut items);
        let mut done = 0;
        for c in items {
            if *over == 0 {
                break;
            }
            *over = over.saturating_sub(self.compact_tile(c.key));
            done += 1;
        }
        done
    }

    /// The tiles eviction over the budget may drop (`crate::budget`):
    /// every entry that is not built, not level-0, not asked for by the latest
    /// selection (arrived or not), not drawn or walked to, and not wanted
    /// built (drawn, a child a split waits on, or about to join), with
    /// its last use and bytes. What the selection wants is never dropped:
    /// when it does not fit, the detail factor goes down instead
    /// ([`crate::budget::Detail`]).
    pub fn eviction_candidates(&self) -> Vec<crate::budget::Candidate<SurfaceKey>> {
        let keep = self.drawn_and_ancestors();
        let entry = std::mem::size_of::<(SurfaceKey, State)>() as u64;
        let mut out = Vec::new();
        for (k, s) in &self.tiles {
            if k.level == 0 || matches!(s, State::Requested) || keep.contains(k) {
                continue;
            }
            if self.want_built.contains_key(k) || self.asked.contains(k) {
                continue;
            }
            let l = self.layers.get(k);
            // A built tile goes compact first
            // ([`Surfaces::compaction_candidates`]) and is dropped by a
            // later pass, if it is still the least recently used.
            if l.is_some_and(|l| l.built() && l.can_compact()) {
                continue;
            }
            out.push(crate::budget::Candidate {
                last_used: l.map_or(f64::NEG_INFINITY, |l| l.used_at),
                level: k.level,
                key: *k,
                bytes: entry + l.map_or(0, |l| l.bytes(s)),
            });
        }
        out
    }

    /// Drops `keys` from the cache (eviction over the budget).
    pub fn drop_tiles(&mut self, keys: &[SurfaceKey]) {
        for k in keys {
            if let Some(state) = self.tiles.remove(k) {
                crate::discard::later(state);
            }
            if let Some(layers) = self.forget_layers(*k) {
                crate::discard::later(layers);
            }
            self.pending.remove(k);
            self.building.remove(k);
        }
        let tiles = &self.tiles;
        self.builds.retain(|(k, _)| tiles.contains_key(k));
    }
}

/// Why the selection wants a tile built (module docs).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BuiltReason {
    /// It is drawn.
    Drawn,
    /// It is a child its drawn parent's split will draw.
    Split,
    /// It is split, beyond its split distance, and about to be drawn
    /// again.
    Join,
    /// It is an ancestor of a drawn tile: kept built so a child that
    /// cannot cover its part falls back to its nearest built ancestor,
    /// for its own part only.
    Fallback,
}

/// What one frame's selection walks with ([`Surfaces::select_in_frame`]).
struct Walk {
    cam: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    cone: f64,
    /// The view's four sides ([`view_sides`]).
    sides: [[f64; 3]; 4],
    /// The picture's four sides, widened by [`PICTURE_MARGIN`]: what is
    /// outside them is selected, kept ready, and not drawn.
    picture: [[f64; 3]; 4],
    /// The radii along the frame's axes of the shape the surface never
    /// dips into ([`occluder_radii`]); zeros hide nothing.
    occluder: [f64; 3],
    anchor: Anchor,
}

/// One non-empty base surface of a tile: its section, kept to build it
/// again, its summary, and its geometry while the tile is built.
#[derive(Clone, Debug)]
struct Base {
    layer: usize,
    /// The section bytes; `None` when the tile came without them, and
    /// then it is never made compact.
    section: Option<Arc<[u8]>>,
    summary: TileSummary,
    geometry: Option<Arc<TileGeometry>>,
}

/// One sheet layer's tile held by a tile (`rendering.md` section 7 item
/// 9): its section, kept to decode it again, and the decoded sheet while
/// the tile is built. An empty sheet keeps no section and stays decoded.
#[derive(Clone, Debug)]
struct HeldSheet {
    layer: usize,
    section: Option<Arc<[u8]>>,
    sheet: Option<Arc<Sheet>>,
    /// The box holding its top ([`DecodedTile::sheet_bounds`]), kept while
    /// compact; `None` for an empty sheet.
    bounds: Option<crate::sheet_mesh::Bounds>,
}

impl HeldSheet {
    /// Bytes held: the section and the decoded sheet.
    fn bytes(&self) -> u64 {
        std::mem::size_of::<HeldSheet>() as u64
            + self.section.as_ref().map_or(0, |s| s.len() as u64)
            + self.sheet.as_deref().map_or(0, sheet_heap_bytes)
    }
}

/// Counts of sheet tiles (`rendering.md` section 7 item 9), for the
/// overlay text and the memory budget.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SheetCounts {
    /// Sheet tiles arrived so far, empty or not.
    pub arrived: u64,
    /// Sheet tiles that failed so far (invalid; drawn without).
    pub failed: u64,
    /// Bytes of the sheet sections and decoded sheets held now.
    pub bytes: u64,
}

/// Counts of gas tiles ([`crate::gas`]), for the overlay text, the
/// flight report, and the memory budget.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GasCounts {
    /// Gas tiles arrived so far, empty or not.
    pub arrived: u64,
    /// Gas tiles that failed so far (invalid, or under a layer of sheets).
    pub failed: u64,
    /// Bytes of the decoded gas tiles held now.
    pub bytes: u64,
}

/// A tile's base surfaces and the overlays and sheets that have arrived
/// for it.
#[derive(Clone, Debug)]
struct TileLayers {
    /// Every non-empty base, in layer order.
    bases: Vec<Base>,
    overlays: Vec<(usize, Arc<OverlayTile>)>,
    /// The overlays that target a sheet, as [`DecodedTile::targets`].
    targets: Vec<(usize, usize)>,
    /// Every sheet layer's tile that has arrived, in layer order.
    sheets: Vec<HeldSheet>,
    /// The non-empty gas tiles at levels 0 to [`crate::gas::GAS_LEVEL`],
    /// in layer order: never compacted, held like the level-0 tiles.
    gas: Vec<(usize, Arc<GasTile>)>,
    /// The gas layers whose tile has arrived, empty or not.
    gas_arrived: BTreeSet<usize>,
    /// Overlay and sheet layers whose section was invalid, already logged.
    failed: BTreeSet<usize>,
    /// Overlay and sheet layers still to come while the tile is pending.
    waiting: Vec<usize>,
    /// When the tile's surface tile arrived, on the selection's clock.
    arrived_at: f64,
    /// When the tile was last wanted built, on the selection's clock.
    wanted_at: f64,
    /// When a selection last looked at the tile, on the selection's
    /// clock: what eviction over the budget orders by.
    used_at: f64,
    /// The bytes this tile adds to the running totals
    /// ([`HeldTotals`]): its layers and, of them, its sheets and its gas.
    counted: (u64, u64, u64),
}

/// Running totals of the bytes held tiles count against the memory
/// budget: each tile's share is taken off and added again whenever the
/// tile changes ([`HeldTotals::recount`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct HeldTotals {
    /// Every tile's [`TileLayers::bytes`], for tiles with a state.
    layers: u64,
    /// Every tile's [`TileLayers::sheet_bytes`].
    sheets: u64,
    /// Every tile's [`TileLayers::gas_bytes`].
    gas: u64,
}

impl HeldTotals {
    /// Counts `l` again, drawn as `state` (`None`: the tile has no entry).
    fn recount(&mut self, l: &mut TileLayers, state: Option<&State>) {
        let now = (
            state.map_or(0, |s| l.bytes(s)),
            l.sheet_bytes(),
            l.gas_bytes(),
        );
        self.layers = self.layers - l.counted.0 + now.0;
        self.sheets = self.sheets - l.counted.1 + now.1;
        self.gas = self.gas - l.counted.2 + now.2;
        l.counted = now;
    }

    /// Takes `l`, which is no longer held, off the totals.
    fn forget(&mut self, l: &TileLayers) {
        self.layers -= l.counted.0;
        self.sheets -= l.counted.1;
        self.gas -= l.counted.2;
    }
}

impl TileLayers {
    /// Bytes the tile holds (`crate::budget`): each base's section,
    /// summary, and geometry while built (material and shape), each
    /// overlay, each sheet's section and decoded tile, and the drawn
    /// geometry's material when it is a composite.
    fn bytes(&self, state: &State) -> u64 {
        let mut n =
            std::mem::size_of::<TileLayers>() as u64 + self.sheet_bytes() + self.gas_bytes();
        for b in &self.bases {
            n += std::mem::size_of::<Base>() as u64;
            n += b.section.as_ref().map_or(0, |s| s.len() as u64);
            if let Some(g) = &b.geometry {
                n += g.heap_bytes() + g.tile_shape.heap_bytes();
            }
        }
        n += self
            .overlays
            .iter()
            .map(|(_, o)| overlay_heap_bytes(o))
            .sum::<u64>();
        if let State::Ready(g) = state {
            let base = self
                .bases
                .iter()
                .any(|b| b.geometry.as_ref().is_some_and(|bg| Arc::ptr_eq(bg, g)));
            if !base {
                n += g.heap_bytes();
            }
        }
        n
    }

    /// Bytes of the tile's sheets.
    fn sheet_bytes(&self) -> u64 {
        self.sheets.iter().map(HeldSheet::bytes).sum()
    }

    /// Bytes of the tile's gas tiles.
    fn gas_bytes(&self) -> u64 {
        (self.gas.iter())
            .map(|(_, t)| crate::gas::gas_heap_bytes(t))
            .sum::<u64>()
            + (self.gas_arrived.len() * std::mem::size_of::<usize>()) as u64
    }

    /// The geometry to draw: the first shown base with the shown overlays
    /// of the base composited, or that base itself when no such overlay is
    /// shown; `None` when every base is hidden.
    fn state(&self, hidden: &BTreeSet<usize>) -> State {
        let Some(base) = self.bases.iter().find(|b| !hidden.contains(&b.layer)) else {
            return State::Empty;
        };
        let Some(g) = &base.geometry else {
            // The summary holds the tops of the shown sheets, as the
            // built geometry's bounds do.
            return self.compact_state(hidden);
        };
        let bases = [(base.layer, Arc::clone(g))];
        let sheets: Vec<(usize, Arc<Sheet>)> = (self.sheets.iter())
            .filter_map(|h| Some((h.layer, Arc::clone(h.sheet.as_ref()?))))
            .collect();
        match composite_shown(&bases, &self.overlays, &self.targets, &sheets, hidden) {
            Some(g) => State::Ready(g),
            None => State::Empty,
        }
    }

    /// The geometry of the first base not in `hidden`, while built.
    fn drawn_base(&self, hidden: &BTreeSet<usize>) -> Option<&Arc<TileGeometry>> {
        let base = self.bases.iter().find(|b| !hidden.contains(&b.layer))?;
        base.geometry.as_ref()
    }

    /// How many sheets are held decoded.
    fn decoded_sheets(&self) -> usize {
        self.sheets.iter().filter(|h| h.sheet.is_some()).count()
    }

    /// Whether [`TileLayers::state`] would build sheet meshes: the tile is
    /// built and a sheet not in `hidden` is not empty.
    fn needs_meshes(&self, hidden: &BTreeSet<usize>) -> bool {
        self.drawn_base(hidden).is_some()
            && (self.sheets.iter())
                .filter(|h| !hidden.contains(&h.layer))
                .any(|h| matches!(h.sheet.as_deref(), Some(Sheet::Tile(_))))
    }

    /// A [`BuildRequest`] that composites this built tile again for
    /// `hidden` off the frame thread; `None` when it is not built.
    fn recompose_request(&self, key: SurfaceKey, hidden: &BTreeSet<usize>) -> Option<BuildRequest> {
        let base = self.bases.iter().find(|b| !hidden.contains(&b.layer))?;
        let g = base.geometry.as_ref()?;
        Some(BuildRequest {
            key,
            sections: Vec::new(),
            layers: Vec::new(),
            // Drawn already: ahead of every compact tile.
            priority: f64::INFINITY,
            overlays: self.overlays.clone(),
            targets: self.targets.clone(),
            sheet_sections: Vec::new(),
            hidden: hidden.clone(),
            held: Some(HeldParts {
                base: (base.layer, Arc::clone(g)),
                sheets: (self.sheets.iter())
                    .filter_map(|h| Some((h.layer, Arc::clone(h.sheet.as_ref()?))))
                    .collect(),
            }),
        })
    }

    /// The summary state of the first base not in `hidden`, with the
    /// tops of the shown sheets that can show in its bounds.
    fn compact_state(&self, hidden: &BTreeSet<usize>) -> State {
        let Some(base) = self.bases.iter().find(|b| !hidden.contains(&b.layer)) else {
            return State::Empty;
        };
        let mut summary = base.summary;
        for h in self.sheets.iter().filter(|h| !hidden.contains(&h.layer)) {
            if let Some(b) = &h.bounds {
                summary.bounds = crate::sheet_mesh::union(summary.bounds, b);
            }
        }
        State::Compact(summary)
    }

    /// Whether any base holds its geometry.
    fn built(&self) -> bool {
        self.bases.iter().any(|b| b.geometry.is_some())
    }

    /// Whether every base and every non-empty sheet keeps its section, so
    /// the tile can be built again.
    fn can_compact(&self) -> bool {
        self.bases.iter().all(|b| b.section.is_some())
            && (self.sheets.iter())
                .all(|h| h.section.is_some() || matches!(h.sheet.as_deref(), Some(Sheet::Empty(_))))
    }

    /// Drops every base's geometry and every non-empty sheet's decoded
    /// tile; their sections stay.
    fn compact(&mut self) {
        // What is let go is freed off the frame thread (`crate::discard`).
        for b in &mut self.bases {
            if let Some(g) = b.geometry.take() {
                crate::discard::later(g);
            }
        }
        for h in &mut self.sheets {
            if h.section.is_some() {
                if let Some(sheet) = h.sheet.take() {
                    crate::discard::later(sheet);
                }
            }
        }
    }
}

/// The state of the tile `key` held as `l` for `hidden`
/// ([`TileLayers::state`]), without building sheet meshes on the frame
/// thread (`rendering.md` section 4): a built tile with a shown sheet is
/// queued in `recompose` to be composited again off it
/// ([`Surfaces::take_builds`], [`BuildRequest::held`]) and meanwhile
/// keeps what it draws in `tiles`, or is compact (drawn by its parent, as
/// a tile being built is) when it draws nothing yet; a level-0 tile that
/// draws nothing yet is composited at once instead.
fn restate(
    key: SurfaceKey,
    l: &TileLayers,
    hidden: &BTreeSet<usize>,
    tiles: &HashMap<SurfaceKey, State>,
    recompose: &mut Vec<SurfaceKey>,
) -> State {
    if !l.needs_meshes(hidden) {
        return l.state(hidden);
    }
    let drawn = match tiles.get(&key) {
        Some(State::Ready(g)) => Some(Arc::clone(g)),
        _ => None,
    };
    // A level-0 tile has no parent to draw in its place and is drawn
    // without waiting (`rendering.md` section 7 items 6 and 9), so one
    // that draws nothing yet is composited here: at most six per frame
    // with a surface, once.
    if drawn.is_none() && key.level == 0 {
        return l.state(hidden);
    }
    if !recompose.contains(&key) {
        recompose.push(key);
    }
    match drawn {
        Some(g) => State::Ready(g),
        None => l.compact_state(hidden),
    }
}

/// [`TileGeometry::new`], timed for the memory report with the
/// `memory-report` feature.
fn geometry(t: &SurfaceTile, under_sheets: bool) -> TileGeometry {
    timed!(TILE_GEOMETRY, TileGeometry::build(t, under_sheets))
}

/// [`decode_tile`], timed for the memory report with the `memory-report`
/// feature: what both fetchers call.
pub(crate) fn decode_tile_timed(
    key: &SurfaceKey,
    sections: &[Arc<[u8]>],
    layers: &[usize],
    kinds: &LayerKinds,
) -> Result<DecodedTile, String> {
    timed!(
        DECODE_TILE,
        decode_shared_tile(key, sections, layers, kinds)
    )
}

impl TileGeometry {
    /// Bytes this geometry's own material holds: the struct and each
    /// material array's capacity (the memory report,
    /// `docs/architecture.md`). The shape is counted apart
    /// ([`TileShape::heap_bytes`]), once however many geometries share it.
    pub fn heap_bytes(&self) -> u64 {
        (std::mem::size_of::<TileGeometry>()
            + cap(&self.albedo)
            + cap(&self.roughness)
            + cap(&self.sheets)
            + cap(&self.depth_above)) as u64
            + self.sheets.iter().map(|m| m.heap_bytes()).sum::<u64>()
    }
}

impl TileShape {
    /// Bytes this shape holds: the struct and each array's capacity (the
    /// memory report).
    pub fn heap_bytes(&self) -> u64 {
        (std::mem::size_of::<TileShape>()
            + cap(&self.positions)
            + cap(&self.targets)
            + cap(&self.normals)
            + cap(&self.target_normals)
            + cap(&self.temperature)
            + cap(&self.heights)
            + cap(&self.parent_heights)) as u64
    }
}

fn cap<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

/// Bytes a decoded sheet tile holds: the enum, and for a sheet its struct
/// and each array's capacity (the memory budget). A free function since
/// the type is the core library's.
pub fn sheet_heap_bytes(s: &Sheet) -> u64 {
    let Sheet::Tile(t) = s else {
        return std::mem::size_of::<Sheet>() as u64;
    };
    let terms = |r: &[sheet::RhythmTerms]| -> usize {
        (r.iter())
            .map(|t| std::mem::size_of::<sheet::RhythmTerms>() + cap(&t.cos) + cap(&t.sin))
            .sum()
    };
    (std::mem::size_of::<Sheet>()
        + std::mem::size_of::<sheet::SheetTile>()
        + cap(&t.rhythm_rates)
        + cap(&t.top)
        + cap(&t.parent_top)
        + cap(&t.presence)
        + cap(&t.parent_presence)
        + cap(&t.albedo)
        + cap(&t.clarity)
        + cap(&t.roughness)
        + cap(&t.temperature)
        + terms(&t.rhythm_terms)
        + terms(&t.parent_rhythm_terms)) as u64
}

/// Bytes an overlay tile holds: the struct and each array's capacity (the
/// memory report). A free function since the type is the core library's.
pub fn overlay_heap_bytes(o: &OverlayTile) -> u64 {
    (std::mem::size_of::<OverlayTile>()
        + o.coverage.capacity()
        + o.albedo.capacity() * 3
        + o.roughness.capacity()
        + o.parent_coverage.capacity()
        + o.parent_albedo.capacity() * 3
        + o.parent_roughness.capacity()
        + o.agitation.as_ref().map_or(0, |a| {
            std::mem::size_of::<overlay::AgitationChannels>()
                + a.height.capacity()
                + a.length.capacity()
                + a.direction.capacity() * 3
        })) as u64
}

#[cfg(feature = "memory-report")]
impl Surfaces {
    /// What the surface tiles hold ([`crate::memory::SurfaceMemory`]):
    /// entries by state, the selection's sizes, and the bytes of every
    /// distinct geometry's material, shape, and overlay tile, each `Arc`
    /// counted once: a base and its composites share one shape.
    pub fn memory(&self) -> crate::memory::SurfaceMemory {
        use std::collections::BTreeMap as Distinct;
        let mut m = crate::memory::SurfaceMemory {
            used: self.used.len(),
            drawn: self.drawn.len(),
            drawn_quarters: self.drawn.iter().filter(|t| t.is_part()).count(),
            ..Default::default()
        };
        let ptr = |g: &Arc<TileGeometry>| Arc::as_ptr(g) as usize;
        let shape_ptr = |g: &TileGeometry| Arc::as_ptr(&g.tile_shape) as usize;
        let mut geometries: Distinct<usize, u64> = Distinct::new();
        let mut shapes: Distinct<usize, u64> = Distinct::new();
        let mut bases: BTreeSet<usize> = BTreeSet::new();
        let mut overlays: Distinct<usize, u64> = Distinct::new();
        let hold = |g: &Arc<TileGeometry>,
                    geometries: &mut Distinct<usize, u64>,
                    shapes: &mut Distinct<usize, u64>| {
            geometries.insert(ptr(g), g.heap_bytes());
            shapes.insert(shape_ptr(g), g.tile_shape.heap_bytes());
        };
        for state in self.tiles.values() {
            match state {
                State::Requested => m.requested += 1,
                State::Ready(g) => {
                    m.ready += 1;
                    hold(g, &mut geometries, &mut shapes);
                }
                State::Compact(_) => m.ready += 1,
                State::Empty => m.empty += 1,
                State::Gone => m.gone += 1,
            }
        }
        for (key, l) in &self.layers {
            for b in &l.bases {
                if let Some(g) = &b.geometry {
                    bases.insert(ptr(g));
                    hold(g, &mut geometries, &mut shapes);
                }
            }
            for (_, o) in &l.overlays {
                overlays.insert(Arc::as_ptr(o) as usize, overlay_heap_bytes(o));
            }
            // The tile's own bytes in its form: its sections, summaries,
            // overlays, and sheets, and when built its geometries.
            let mut bytes: u64 = l
                .bases
                .iter()
                .map(|b| {
                    (b.section.as_ref().map_or(0, |s| s.len()) + std::mem::size_of::<TileSummary>())
                        as u64
                })
                .sum::<u64>()
                + l.overlays
                    .iter()
                    .map(|(_, o)| overlay_heap_bytes(o))
                    .sum::<u64>()
                + l.sheet_bytes();
            m.sheet_bytes += l.sheet_bytes();
            if l.built() {
                let mut own: Distinct<usize, u64> = Distinct::new();
                let mut own_shapes: Distinct<usize, u64> = Distinct::new();
                for g in l.bases.iter().filter_map(|b| b.geometry.as_ref()) {
                    hold(g, &mut own, &mut own_shapes);
                }
                if let Some(State::Ready(g)) = self.tiles.get(key) {
                    hold(g, &mut own, &mut own_shapes);
                }
                bytes += own.values().sum::<u64>() + own_shapes.values().sum::<u64>();
                m.built += 1;
                m.built_bytes += bytes;
                match (key.level, self.want_built.get(key)) {
                    (_, Some(BuiltReason::Drawn)) => m.built_drawn += 1,
                    (_, Some(BuiltReason::Split)) => m.built_for_split += 1,
                    (_, Some(BuiltReason::Join)) => m.built_for_join += 1,
                    (_, Some(BuiltReason::Fallback)) => m.built_fallback += 1,
                    (0, None) => m.built_level_0 += 1,
                    (_, None) => m.built_in_grace += 1,
                }
            } else {
                m.compact += 1;
                m.compact_bytes += bytes;
            }
        }
        let mut drawn: Distinct<usize, u64> = Distinct::new();
        let mut drawn_shapes: Distinct<usize, u64> = Distinct::new();
        let mut drawn_overlays: Distinct<usize, u64> = Distinct::new();
        for t in &self.drawn {
            let g = &t.geometry;
            hold(g, &mut geometries, &mut shapes);
            hold(g, &mut drawn, &mut drawn_shapes);
            if let Some(l) = self.layers.get(&g.key) {
                for b in l.bases.iter().filter_map(|b| b.geometry.as_ref()) {
                    hold(b, &mut drawn, &mut drawn_shapes);
                }
                for (_, o) in &l.overlays {
                    drawn_overlays.insert(Arc::as_ptr(o) as usize, overlay_heap_bytes(o));
                }
            }
        }
        m.geometries = geometries.len();
        m.shapes = shapes.len();
        m.shape_bytes = shapes.values().sum();
        m.geometry_bytes = geometries.values().sum::<u64>() + m.shape_bytes;
        for (p, bytes) in &geometries {
            if !bases.contains(p) {
                m.composited += 1;
                m.composited_bytes += bytes;
            }
        }
        m.drawn_geometry_bytes = drawn.values().sum::<u64>() + drawn_shapes.values().sum::<u64>();
        m.overlay_bytes = overlays.values().sum();
        m.drawn_overlay_bytes = drawn_overlays.values().sum();
        m
    }

    /// Bytes of every distinct tile geometry held, for the overlay line.
    pub fn geometry_bytes(&self) -> u64 {
        self.memory().geometry_bytes
    }
}

/// The radii along the frame's axes of a shape the surface of `shape`
/// never dips into: its reference ellipsoid with both radii shortened to
/// the declared floor. Lowering a surface along its normals does not keep
/// it an ellipsoid; the two differ by less than the lowering times the
/// flattening, which is taken off as well (and a meter for rounding), so
/// the shape stays inside. Zeros (hiding nothing) when nothing is left.
pub fn occluder_radii(shape: SurfaceShape) -> [f64; 3] {
    let (a, c) = (shape.radius_xy, shape.radius_z);
    let flattening = (a - c).abs() / a.max(c);
    let down = shape.height_floor - shape.height_floor.abs() * flattening - 1.0;
    let (ra, rc) = (a + down, c + down);
    if ra > 0.0 && rc > 0.0 && ra.is_finite() && rc.is_finite() {
        [ra, ra, rc]
    } else {
        [0.0; 3]
    }
}

/// Whether every point of the box is hidden from `cam` behind the shape
/// with `radii` along the frame's axes about its origin
/// ([`occluder_radii`]). Scaling each axis by its radius turns the shape
/// into the unit ball and keeps straight lines straight and boxes boxes,
/// so what is hidden is the same there ([`below_horizon`]).
fn below_shape(cam: [f64; 3], (lo, hi): ([f64; 3], [f64; 3]), radii: [f64; 3]) -> bool {
    if radii.iter().any(|&r| r <= 0.0) {
        return false;
    }
    let scale = |p: [f64; 3]| -> [f64; 3] { core::array::from_fn(|n| p[n] / radii[n]) };
    below_horizon(scale(cam), (scale(lo), scale(hi)), 1.0)
}

/// Whether every point of the box is hidden from `cam` behind the ball of
/// radius `r` about the frame origin: farther from the camera than the
/// camera's horizon on the ball plus the horizon of the box's highest
/// point.
fn below_horizon(cam: [f64; 3], (lo, hi): ([f64; 3], [f64; 3]), r: f64) -> bool {
    let len = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let rc = len(cam);
    if r <= 0.0 || rc <= r {
        return false;
    }
    // The farthest a point of the box is from the frame origin: at the
    // corner farthest out along each axis.
    let top = len(core::array::from_fn(|n| lo[n].abs().max(hi[n].abs())));
    if top <= r {
        return true;
    }
    let near = box_distance(cam, (lo, hi));
    near > (rc * rc - r * r).sqrt() + (top * top - r * r).sqrt()
}

/// The distance from `p` to the box `(lo, hi)`, 0 inside it.
pub fn box_distance(p: [f64; 3], (lo, hi): ([f64; 3], [f64; 3])) -> f64 {
    let gap = |c: f64, l: f64, h: f64| (l - c).max(c - h).max(0.0);
    let d = [
        gap(p[0], lo[0], hi[0]),
        gap(p[1], lo[1], hi[1]),
        gap(p[2], lo[2], hi[2]),
    ];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// How much wider than the view, in angle, the selection looks
/// ([`Surfaces::select`]): tiles just outside the view are held ready for
/// a turn.
pub const VIEW_MARGIN: f64 = 1.2;

/// How much wider than the picture, each way, the sides are that decide
/// what is drawn. Tiles between these and the view's sides
/// ([`VIEW_MARGIN`]) are selected and kept built, so they are ready for
/// a turn, but drawing them shows nothing (measured 2026-12-05: about a
/// third of the triangles of a view from just above a surface). The
/// margin covers what a tile's box does not: a sheet's top moved by its
/// rhythms and its agitation, and `f32` rounding on the GPU.
pub const PICTURE_MARGIN: f64 = 1.05;

/// The four sides of a view from the camera looking along `forward` with
/// `up` up (unit, frame axes) and half angles `half_x` and `half_y`,
/// radians: the inward normal of each side's plane through the camera,
/// right, left, top, bottom. Half angles are cut below a quarter turn.
pub fn view_sides(forward: [f64; 3], up: [f64; 3], half_x: f64, half_y: f64) -> [[f64; 3]; 4] {
    let right = [
        forward[1] * up[2] - forward[2] * up[1],
        forward[2] * up[0] - forward[0] * up[2],
        forward[0] * up[1] - forward[1] * up[0],
    ];
    let limit = 0.49 * std::f64::consts::PI;
    let side = |axis: [f64; 3], half: f64, sign: f64| -> [f64; 3] {
        let (sin, cos) = half.min(limit).sin_cos();
        core::array::from_fn(|n| forward[n] * sin + sign * axis[n] * cos)
    };
    [
        side(right, half_x, -1.0),
        side(right, half_x, 1.0),
        side(up, half_y, -1.0),
        side(up, half_y, 1.0),
    ]
}

/// Whether the box can be inside all of `sides` ([`view_sides`]) of a
/// view from `cam`: for each side, the corner of the box farthest inward
/// is not outside it. A side of all zeros cuts nothing.
fn in_sides(cam: [f64; 3], sides: &[[f64; 3]; 4], (lo, hi): ([f64; 3], [f64; 3])) -> bool {
    sides.iter().all(|n| {
        let d: f64 = (0..3)
            .map(|k| n[k] * (if n[k] > 0.0 { hi[k] } else { lo[k] } - cam[k]))
            .sum();
        d >= 0.0
    })
}

/// Whether the box holds a point of the line from the frame origin
/// through `cam`: the tile lies under (or over) the camera.
fn under(cam: [f64; 3], (lo, hi): ([f64; 3], [f64; 3])) -> bool {
    // The part `t cam`, `t >= 0`, inside each pair of faces.
    let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
    for k in 0..3 {
        if cam[k] == 0.0 {
            if lo[k] > 0.0 || hi[k] < 0.0 {
                return false;
            }
            continue;
        }
        let (a, b) = (lo[k] / cam[k], hi[k] / cam[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    t0 <= t1
}

/// Whether the box can be inside a cone of half angle `cone` around
/// `forward` from `cam`.
fn in_cone(cam: [f64; 3], forward: [f64; 3], (lo, hi): ([f64; 3], [f64; 3]), cone: f64) -> bool {
    let center: [f64; 3] = core::array::from_fn(|n| 0.5 * (lo[n] + hi[n]));
    let radius =
        0.5 * ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    let to = sub(center, cam);
    let d = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
    if d <= radius {
        return true;
    }
    let cos = (to[0] * forward[0] + to[1] * forward[1] + to[2] * forward[2]) / d;
    cos.clamp(-1.0, 1.0).acos() <= cone + (radius / d).min(1.0).asin()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::camera::FIELD_OF_VIEW_Y;
    use gx_core::surface::{HEIGHT_SIDE, PARENT_SIDE};

    /// The frame the synthetic surface tiles live on: an id no other
    /// fixture uses.
    pub(crate) const FRAME: u64 = 61;

    /// The x-y radius of the synthetic tiles' reference ellipsoid, meters:
    /// a made-up body.
    pub(crate) const RADIUS_XY: f64 = 4_183_000.0;

    /// The z radius of the synthetic tiles' reference ellipsoid, meters.
    pub(crate) const RADIUS_Z: f64 = 4_169_500.0;

    /// The synthetic tiles' surface temperature, kelvin: a made-up value.
    const SURFACE_KELVIN: f32 = 305.0;

    fn overlay_tile(key: SurfaceKey, coverage: u8, albedo: u8, roughness: u8) -> OverlayTile {
        let mut c = vec![coverage; VERTEX_COUNT];
        // Partial coverage: the first row is not covered.
        for v in c.iter_mut().take(TILE_VERTICES) {
            *v = 0;
        }
        OverlayTile {
            key,
            coverage: c,
            albedo: vec![[albedo; 3]; VERTEX_COUNT],
            roughness: vec![roughness; VERTEX_COUNT],
            parent_coverage: vec![coverage; overlay::PARENT_COUNT],
            parent_albedo: vec![[albedo; 3]; overlay::PARENT_COUNT],
            parent_roughness: vec![roughness; overlay::PARENT_COUNT],
            agitation: None,
        }
    }

    #[cfg(feature = "memory-report")]
    #[test]
    fn the_memory_report_counts_each_shape_once_and_each_material_apart() {
        let key = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        let g = Arc::new(TileGeometry::new(&tile(key)));
        // Material: one f32 triple and one f32 per vertex. Shape: two f64
        // triples, two f32 triples, and one f32 per vertex; a level-0 tile
        // also keeps its heights and parent heights, for the tops that
        // hide light (`Surfaces::coarse_tops`).
        let material = (std::mem::size_of::<TileGeometry>() + VERTEX_COUNT * (12 + 4)) as u64;
        let kept = 4 * (g.tile_shape.heights.len() + g.tile_shape.parent_heights.len());
        assert_eq!(g.tile_shape.heights.len(), VERTEX_COUNT);
        let shape =
            (std::mem::size_of::<TileShape>() + VERTEX_COUNT * (2 * 24 + 2 * 12 + 4) + kept) as u64;
        assert_eq!(
            (g.heap_bytes(), g.tile_shape.heap_bytes()),
            (material, shape)
        );

        // One geometry as a tile's state and its base, and as a second
        // tile's: counted once.
        let mut s = Surfaces::new();
        s.complete(key, Ok(Some(Arc::clone(&g))));
        let other = SurfaceKey::new(FRAME, 1, 0, 0, 0).unwrap();
        s.complete(other, Ok(Some(Arc::clone(&g))));
        let m = s.memory();
        assert_eq!(
            (m.ready, m.geometries, m.shapes, m.composited),
            (2, 1, 1, 0)
        );
        assert_eq!((m.geometry_bytes, m.shape_bytes), (material + shape, shape));

        // A shown overlay adds the composited material, sharing the base's
        // shape, and the overlay tile.
        let third = SurfaceKey::new(FRAME, 2, 0, 0, 0).unwrap();
        let o = overlay_tile(third, 255, 128, 64);
        let o_bytes = (std::mem::size_of::<OverlayTile>()
            + VERTEX_COUNT * 5
            + overlay::PARENT_COUNT * 5) as u64;
        assert_eq!(overlay_heap_bytes(&o), o_bytes);
        let base = Arc::new(TileGeometry::new(&tile(third)));
        s.complete_layers(
            third,
            Ok(DecodedTile {
                bases: vec![(0, Arc::clone(&base))],
                overlays: vec![(1, Arc::new(o))],
                ..DecodedTile::default()
            }),
            false,
        );
        let drawn = Arc::clone(s.drawn_geometry(&third).unwrap());
        assert!(Arc::ptr_eq(&drawn.tile_shape, &base.tile_shape));
        let m = s.memory();
        assert_eq!((m.geometries, m.shapes, m.composited), (3, 2, 1));
        assert_eq!(
            (m.geometry_bytes, m.composited_bytes),
            (3 * material + 2 * shape, material)
        );
        assert_eq!(m.overlay_bytes, o_bytes);
        assert_eq!(
            (m.drawn, m.drawn_geometry_bytes, m.drawn_overlay_bytes),
            (0, 0, 0)
        );
        // Before the split every geometry held its own whole copy: the
        // shape's struct and arrays and two material arrays.
        let whole = shape + material - (std::mem::size_of::<TileGeometry>() - 2 * 24) as u64;
        let before = 3 * whole;
        println!(
            "tile geometry bytes, these three geometries: before {before}, after {}",
            m.geometry_bytes
        );
        assert!(m.geometry_bytes < before);
    }

    /// Layer kinds with the overlay layers `overlays`, every other plain.
    fn overlay_kinds(overlays: &[usize]) -> LayerKinds {
        let n = overlays.iter().max().map_or(0, |m| m + 1);
        LayerKinds(
            (0..n)
                .map(|i| {
                    if overlays.contains(&i) {
                        LayerKind::Overlay { target: None }
                    } else {
                        LayerKind::Plain
                    }
                })
                .collect(),
        )
    }

    fn overlay_bytes(o: &OverlayTile) -> Vec<u8> {
        overlay::encode(o, gx_core::matter::Compression::None)
    }

    #[test]
    fn overlays_composite_in_layer_order_and_hide() {
        let key = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let first = overlay_tile(key, 255, 255, 255);
        let second = overlay_tile(key, 128, 0, 0);
        let overlays = overlay_kinds(&[1, 2]);
        let decode = |sections: &[Vec<u8>], layers: &[usize]| {
            decode_tile(&key, sections, layers, &overlays).unwrap()
        };
        let mut s = Surfaces::new();
        // No overlay: the base material.
        let d = decode(std::slice::from_ref(&base), &[0]);
        let plain = d.base().cloned().unwrap();
        s.complete_layers(key, Ok(d), true);
        let drawn = Arc::clone(s.drawn_geometry(&key).unwrap());
        assert!(Arc::ptr_eq(&drawn, &plain));
        // The second overlay arrives first: drawn with it alone.
        let d = decode(&[base.clone(), overlay_bytes(&second)], &[0, 2]);
        s.complete_layers(key, Ok(d), true);
        let one = Arc::clone(s.drawn_geometry(&key).unwrap());
        assert!(!Arc::ptr_eq(&one, &drawn), "a new material is a new copy");
        assert_eq!(one.positions, plain.positions);
        let v = TILE_VERTICES + 1;
        let c = overlay::unit(128);
        let want = (1.0 - c) * plain.albedo[v][0];
        assert_eq!(one.albedo[v][0], want);
        // Partial coverage: the uncovered row keeps the base.
        assert_eq!(one.albedo[1], plain.albedo[1]);
        assert_eq!(one.roughness[1], plain.roughness[1]);
        // Both, in layer order: the first replaces, the second blends.
        let d = decode(
            &[base.clone(), overlay_bytes(&first), overlay_bytes(&second)],
            &[0, 1, 2],
        );
        s.complete_layers(key, Ok(d), false);
        let two = Arc::clone(s.drawn_geometry(&key).unwrap());
        assert_eq!(two.albedo[v], [1.0 - c; 3]);
        assert_eq!(two.roughness[v], 1.0 - c);
        let parent = composite_parent(&plain, &[&first, &second]);
        assert_eq!(parent[1], ([1.0 - c; 3], 1.0 - c));
        // Hiding the second leaves the first; hiding both restores the base.
        s.set_hidden_layers([2].into());
        let hidden = Arc::clone(s.drawn_geometry(&key).unwrap());
        assert_eq!(hidden.albedo[v], [1.0; 3]);
        s.set_hidden_layers([1, 2].into());
        let restored = s.drawn_geometry(&key).unwrap();
        assert_eq!(restored.albedo, plain.albedo);
        assert_eq!(restored.roughness, plain.roughness);
    }

    #[test]
    fn a_stale_partial_completion_never_replaces_a_fuller_tile() {
        let key = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let first = overlay_tile(key, 255, 255, 255);
        let second = overlay_tile(key, 128, 0, 0);
        let overlays = overlay_kinds(&[1, 2]);
        let decode = |sections: &[Vec<u8>], layers: &[usize]| {
            decode_tile(&key, sections, layers, &overlays).unwrap()
        };
        let v = TILE_VERTICES + 1;
        let mut s = Surfaces::new();
        // The final completion lands before the partial one sent earlier.
        let full = decode(
            &[base.clone(), overlay_bytes(&first), overlay_bytes(&second)],
            &[0, 1, 2],
        );
        s.complete_layers(key, Ok(full), false);
        let done = Arc::clone(s.drawn_geometry(&key).unwrap());
        s.complete_layers(key, Ok(decode(std::slice::from_ref(&base), &[0])), true);
        assert!(Arc::ptr_eq(s.drawn_geometry(&key).unwrap(), &done));
        assert!(!s.pending.contains(&key));
        // Two partials out of order: the one with fewer overlays is
        // ignored, and the final completion still applies.
        let mut s = Surfaces::new();
        let one = decode(&[base.clone(), overlay_bytes(&second)], &[0, 2]);
        s.complete_layers(key, Ok(one), true);
        let with_one = Arc::clone(s.drawn_geometry(&key).unwrap());
        s.complete_layers(key, Ok(decode(std::slice::from_ref(&base), &[0])), true);
        assert!(Arc::ptr_eq(s.drawn_geometry(&key).unwrap(), &with_one));
        let full = decode(
            &[base.clone(), overlay_bytes(&first), overlay_bytes(&second)],
            &[0, 1, 2],
        );
        s.complete_layers(key, Ok(full), false);
        assert_eq!(s.drawn_geometry(&key).unwrap().albedo[v], done.albedo[v]);
    }

    /// A frame whose six roots have arrived plainly and whose face-0 root
    /// is split from a camera at its box center as soon as its children
    /// allow; every child arrives at `t = 0` with its surface tile and
    /// overlay layer 1 still to come.
    fn waiting_children(required: BTreeSet<usize>, hidden: BTreeSet<usize>) -> Surfaces {
        let mut s = Surfaces::new();
        s.set_required_layers(required);
        s.set_hidden_layers(hidden);
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap();
            s.complete(key, Ok(Some(Arc::new(TileGeometry::new(&tile(key))))));
        }
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            s.complete_layers(c, Ok(waiting_child(c, None)), true);
        }
        s
    }

    /// Child `c` with its surface tile, overlay layer 1 still to come
    /// (`None`) or failed with an invalid section (`Some(reason)`).
    fn waiting_child(c: SurfaceKey, failed: Option<&str>) -> DecodedTile {
        DecodedTile {
            bases: vec![(0, Arc::new(TileGeometry::new(&tile(c))))],
            failed: failed.into_iter().map(|r| (1, r.to_string())).collect(),
            waiting: if failed.is_some() { vec![2] } else { vec![1] },
            ..DecodedTile::default()
        }
    }

    /// The levels drawn from the face-0 root's box center at time `now`.
    fn levels_at(s: &mut Surfaces, now: f64) -> BTreeSet<u8> {
        s.now = now;
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        let (lo, hi) = s.drawn_geometry(&root).unwrap().bounds;
        let cam: [f64; 3] = core::array::from_fn(|n| 0.5 * (lo[n] + hi[n]));
        let len = (cam[0] * cam[0] + cam[1] * cam[1] + cam[2] * cam[2]).sqrt();
        let forward = cam.map(|v| v / len);
        let mut drawn = Vec::new();
        s.select_in_frame(
            FRAME,
            cam,
            forward,
            focal_px(720.0, FIELD_OF_VIEW_Y),
            0.9,
            &mut drawn,
        );
        (drawn.iter())
            .filter(|t| t.geometry.key.face == 0)
            .map(|t| t.geometry.key.level)
            .collect()
    }

    #[test]
    fn a_required_overlay_keeps_the_parent_until_it_arrives() {
        let mut s = waiting_children([1].into(), BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
        assert_eq!(
            levels_at(&mut s, 60.0),
            [0].into(),
            "required: no time limit"
        );
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            let d = DecodedTile {
                bases: vec![(0, Arc::new(TileGeometry::new(&tile(c))))],
                ..DecodedTile::default()
            };
            s.complete_layers(c, Ok(d), false);
        }
        assert_eq!(levels_at(&mut s, 60.0), [1].into());
    }

    #[test]
    fn an_overlay_not_required_holds_the_split_at_most_the_wait() {
        let mut s = waiting_children(BTreeSet::new(), BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
        assert_eq!(levels_at(&mut s, OVERLAY_WAIT_SECONDS * 0.99), [0].into());
        // A still camera: the selection runs again and splits.
        assert_eq!(levels_at(&mut s, OVERLAY_WAIT_SECONDS), [1].into());
    }

    #[test]
    fn a_failed_required_overlay_releases_the_split() {
        let mut s = waiting_children([1].into(), BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            // Layer 1's section is invalid; layer 2, not required, is
            // still to come and has waited long enough.
            s.complete_layers(c, Ok(waiting_child(c, Some("code 1: bad"))), true);
        }
        assert_eq!(levels_at(&mut s, OVERLAY_WAIT_SECONDS), [1].into());
        let c = root.children().unwrap()[0];
        assert!(s.layers[&c].failed.contains(&1));
    }

    #[test]
    fn a_hidden_required_overlay_is_not_waited_for() {
        let mut s = waiting_children([1].into(), [1].into());
        assert_eq!(levels_at(&mut s, 0.0), [1].into());
    }

    #[test]
    fn level_zero_tiles_draw_with_no_overlay_yet() {
        let mut s = Surfaces::new();
        s.set_required_layers([1].into());
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap();
            let d = DecodedTile {
                bases: vec![(0, Arc::new(TileGeometry::new(&tile(key))))],
                waiting: vec![1],
                ..DecodedTile::default()
            };
            s.complete_layers(key, Ok(d), true);
        }
        assert!(s.has_surface(FRAME));
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
    }

    /// The shapes of the synthetic sheets: made up, none shaped like any
    /// body's matter.
    #[derive(Copy, Clone)]
    pub(crate) enum SheetShape {
        /// A level top at this height, present everywhere.
        Level(f32),
        /// A level top at this height with no presence in the middle of
        /// the tile.
        Hole(f32),
        /// A top rising across the tile from this height, with one rhythm.
        Slope(f32),
    }

    /// One edge of a placed tile: its vertices in order and the box
    /// holding them.
    struct Edge {
        points: Vec<[f64; 3]>,
        lo: [f64; 3],
        hi: [f64; 3],
    }

    impl Edge {
        fn new(points: Vec<[f64; 3]>) -> Edge {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in &points {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            Edge { points, lo, hi }
        }

        /// Whether `p` lies within `tol` of one of the edge's segments.
        /// Only segments whose box, widened by `tol`, holds `p` are
        /// measured: the same answer as measuring every one.
        fn holds(&self, p: [f64; 3], tol: f64) -> bool {
            let near = |lo: [f64; 3], hi: [f64; 3]| {
                (0..3).all(|k| p[k] >= lo[k] - tol && p[k] <= hi[k] + tol)
            };
            if !near(self.lo, self.hi) {
                return false;
            }
            self.points.windows(2).any(|w| {
                let (x, y) = (w[0], w[1]);
                let lo = core::array::from_fn(|k| x[k].min(y[k]));
                let hi = core::array::from_fn(|k| x[k].max(y[k]));
                if !near(lo, hi) {
                    return false;
                }
                let e = sub(y, x);
                let w = sub(p, x);
                let ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                let tt = ((w[0] * e[0] + w[1] * e[1] + w[2] * e[2]) / ee).clamp(0.0, 1.0);
                let r = sub(w, e.map(|x| x * tt));
                (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() < tol
            })
        }
    }

    /// The four edges of a placed tile's vertices (`TILE_VERTICES` per
    /// side, row major).
    /// The four edges of the block of quads `(i, j)` of a placed tile's
    /// vertices: what an entry drawing that part of the tile ends at.
    fn part_edges(
        v: &[[f64; 3]],
        (qi, qj): (std::ops::Range<usize>, std::ops::Range<usize>),
    ) -> [Edge; 4] {
        let n = TILE_VERTICES;
        let along_i = |j: usize| Edge::new((qi.start..=qi.end).map(|i| v[i + n * j]).collect());
        let along_j = |i: usize| Edge::new((qj.start..=qj.end).map(|j| v[i + n * j]).collect());
        [
            along_i(qj.start),
            along_i(qj.end),
            along_j(qi.start),
            along_j(qi.end),
        ]
    }

    /// A synthetic sheet tile of `key` with `shape`, made-up material.
    pub(crate) fn sheet_tile(key: SurfaceKey, shape: SheetShape) -> sheet::SheetTile {
        let (base, slope, hole) = match shape {
            SheetShape::Level(h) => (h, 0.0, false),
            SheetShape::Hole(h) => (h, 0.0, true),
            SheetShape::Slope(h) => (h, 3.5, false),
        };
        let top = |i: usize| base + slope * i as f32;
        let side = TILE_VERTICES;
        let presence = (0..VERTEX_COUNT)
            .map(|v| {
                let (i, j) = (v % side, v / side);
                let middle = (20..45).contains(&i) && (20..45).contains(&j);
                if hole && middle {
                    0
                } else {
                    255
                }
            })
            .collect();
        let rhythms = usize::from(slope != 0.0);
        let terms = |n: usize| sheet::RhythmTerms {
            cos: vec![0.25; n],
            sin: vec![-0.5; n],
        };
        sheet::SheetTile {
            key,
            state: if hole {
                sheet::State::Solid
            } else {
                sheet::State::Fluid
            },
            density: 1234.0,
            refractive_index: 1.21,
            rhythm_rates: vec![0.0031; rhythms],
            top: (0..sheet::TOP_COUNT)
                .map(|n| top(n % sheet::TOP_SIDE))
                .collect(),
            parent_top: (0..sheet::PARENT_TOP_COUNT)
                .map(|n| top(2 * (n % sheet::PARENT_TOP_SIDE)))
                .collect(),
            presence,
            parent_presence: vec![255; overlay::PARENT_COUNT],
            albedo: vec![[30, 120, 210].map(sheet::albedo_from_u8); VERTEX_COUNT],
            clarity: vec![[150, 140, 130]; VERTEX_COUNT],
            roughness: vec![17; VERTEX_COUNT],
            temperature: vec![SURFACE_KELVIN - 9.0; VERTEX_COUNT],
            rhythm_terms: (0..rhythms).map(|_| terms(sheet::RHYTHM_COUNT)).collect(),
            parent_rhythm_terms: (0..rhythms)
                .map(|_| terms(sheet::PARENT_RHYTHM_COUNT))
                .collect(),
        }
    }

    fn sheet_bytes(key: SurfaceKey, shape: SheetShape) -> Vec<u8> {
        sheet::encode(&sheet_tile(key, shape), gx_core::matter::Compression::None)
    }

    /// Plain base 0, sheet 1, an overlay targeting sheet 1, sheet 3, and
    /// an overlay of the base.
    fn sheet_kinds() -> LayerKinds {
        LayerKinds(vec![
            LayerKind::Plain,
            LayerKind::Sheet,
            LayerKind::Overlay { target: Some(1) },
            LayerKind::Sheet,
            LayerKind::Overlay { target: None },
        ])
    }

    #[test]
    fn sections_decode_by_their_layers_kind() {
        let key = SurfaceKey::new(FRAME, 4, 1, 1, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let targeted = overlay_tile(key, 255, 255, 255);
        let plain = overlay_tile(key, 128, 0, 0);
        let sections = [
            base.clone(),
            sheet_bytes(key, SheetShape::Hole(-50.0)),
            overlay_bytes(&targeted),
            sheet::encode_empty(&key),
            overlay_bytes(&plain),
        ];
        let d = decode_tile(&key, &sections, &[0, 1, 2, 3, 4], &sheet_kinds()).unwrap();
        assert_eq!(d.bases.len(), 1);
        // Both sheets in layer order, the empty one too; only the
        // non-empty one keeps its section.
        let layers: Vec<usize> = d.sheets.iter().map(|(l, _)| *l).collect();
        assert_eq!(layers, vec![1, 3]);
        let want = sheet_tile(key, SheetShape::Hole(-50.0));
        assert_eq!(*d.sheets[0].1, Sheet::Tile(Box::new(want)));
        assert_eq!(*d.sheets[1].1, Sheet::Empty(key));
        assert_eq!(
            d.sheet_sections.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![1]
        );
        // Both overlays held, the targeted one marked.
        assert_eq!(
            d.overlays.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert_eq!(d.targets, vec![(2, 1)]);
        assert!(d.failed.is_empty());

        // A surface tile under a sheet layer fails alone; a sheet tile
        // under a plain layer fails the tile, as any invalid base does.
        let d = decode_tile(&key, &[base.clone(), base.clone()], &[0, 1], &sheet_kinds()).unwrap();
        assert!(d.sheets.is_empty());
        assert_eq!(
            d.failed.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![1]
        );
        let level = sheet_bytes(key, SheetShape::Level(10.0));
        assert!(decode_tile(&key, std::slice::from_ref(&level), &[0], &sheet_kinds()).is_err());
        // A sheet tile under an overlay layer fails alone.
        let d = decode_tile(&key, &[base, level], &[0, 2], &sheet_kinds()).unwrap();
        assert_eq!(
            d.failed.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![2]
        );
    }

    #[test]
    fn a_tile_without_sheets_holds_what_it_held_before_sheets() {
        // `rendering.md` section 1 and 7 item 9: the base heights are kept
        // only under sheets, so a build without sheet layers holds the
        // bytes per tile it held before sheets were drawn.
        let key = SurfaceKey::new(FRAME, 4, 1, 1, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let before_sheets =
            (std::mem::size_of::<TileShape>() + VERTEX_COUNT * (2 * 24 + 2 * 12 + 4)) as u64;
        let held = |sections: &[Vec<u8>], layers: &[usize], kinds: &LayerKinds| {
            let mut s = Surfaces::new();
            s.set_sheet_layers((1..layers.len()).collect());
            let d = decode_tile(&key, sections, layers, kinds).unwrap();
            s.complete_layers(key, Ok(d), false);
            s.want_built(key, 1.0, BuiltReason::Drawn);
            s.build_now();
            let g = Arc::clone(s.drawn_geometry(&key).unwrap());
            (s, g)
        };
        // Arrived built, and built again from its section once compact.
        let (mut bare, g) = held(std::slice::from_ref(&base), &[0], &LayerKinds::default());
        assert_eq!(g.tile_shape.heap_bytes(), before_sheets);
        assert!(g.heights.is_empty() && g.parent_heights.is_empty());
        let bytes = bare.held_bytes();
        bare.layers.get_mut(&key).unwrap().compact();
        bare.tiles.insert(key, State::Compact(TileSummary::of(&g)));
        bare.want_built(key, 1.0, BuiltReason::Drawn);
        bare.build_now();
        let rebuilt = bare.drawn_geometry(&key).unwrap();
        assert_eq!(rebuilt.tile_shape.heap_bytes(), before_sheets);
        assert_eq!(bare.held_bytes(), bytes);
        // Under a sheet: the heights are kept, and only then.
        let sheet = sheet_bytes(key, SheetShape::Level(40.0));
        let (with, g) = held(&[base.clone(), sheet.clone()], &[0, 1], &sheet_kinds());
        let parents = (TILE_VERTICES / 2 + 1) * (TILE_VERTICES / 2 + 1);
        let heights = (VERTEX_COUNT + parents) * 4;
        assert_eq!(g.tile_shape.heap_bytes(), before_sheets + heights as u64);
        assert!(with.held_bytes() > bytes);
        // Built again from its sections, the heights come back.
        let req = BuildRequest {
            key,
            sections: vec![Arc::from(base.as_slice())],
            layers: vec![0],
            priority: 1.0,
            overlays: Vec::new(),
            targets: Vec::new(),
            sheet_sections: vec![(1, Arc::from(sheet.as_slice()))],
            hidden: BTreeSet::new(),
            held: None,
        };
        let built = build_tile(&req).unwrap();
        assert_eq!(built.bases[0].1.heights.len(), VERTEX_COUNT);
        assert!(!built.drawn.unwrap().sheets.is_empty());
    }

    #[test]
    fn a_hidden_sheet_leaves_the_bounds_alone() {
        // `rendering.md` section 7 items 7 and 9: a tile's extent holds the
        // tops of its shown sheets only.
        let key = SurfaceKey::new(FRAME, 4, 1, 1, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let high = sheet_bytes(key, SheetShape::Level(5000.0));
        let mut s = Surfaces::new();
        s.set_sheet_layers([1].into());
        let d = decode_tile(&key, &[base, high], &[0, 1], &sheet_kinds()).unwrap();
        s.complete_layers(key, Ok(d), false);
        s.want_built(key, 1.0, BuiltReason::Drawn);
        s.build_now();
        let bare = Arc::new(TileGeometry::new(&tile(key))).bounds;
        let shown = s.summary(&key).unwrap().bounds;
        assert_ne!(shown, bare, "a shown sheet widens the bounds");
        s.set_hidden_layers([1].into());
        assert_eq!(s.summary(&key).unwrap().bounds, bare);
        // Compact: the same, hidden or shown.
        s.layers.get_mut(&key).unwrap().compact();
        let state = s.layers[&key].state(&s.hidden);
        s.tiles.insert(key, state);
        assert_eq!(s.summary(&key).unwrap().bounds, bare);
        s.set_hidden_layers(BTreeSet::new());
        assert_eq!(s.summary(&key).unwrap().bounds, shown);
    }

    #[test]
    fn tiles_hold_their_sheets_and_a_targeted_overlay_leaves_the_base_alone() {
        let key = SurfaceKey::new(FRAME, 4, 1, 1, 0).unwrap();
        let base = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
        let targeted = overlay_tile(key, 255, 255, 255);
        let plain = overlay_tile(key, 128, 0, 0);
        let sections = [
            base.clone(),
            sheet_bytes(key, SheetShape::Slope(-80.0)),
            overlay_bytes(&targeted),
            sheet_bytes(key, SheetShape::Level(40.0)),
            overlay_bytes(&plain),
        ];
        let kinds = sheet_kinds();
        let mut s = Surfaces::new();
        s.set_sheet_layers([1, 3].into());
        let d = decode_tile(&key, &sections, &[0, 1, 2, 3, 4], &kinds).unwrap();
        s.complete_layers(key, Ok(d.clone()), false);
        // Not wanted built: held compact at once, its sheet sections kept.
        assert!(s.drawn_geometry(&key).is_none());
        assert!(s.sheets(&key).is_empty());
        let compact = s.sheet_counts();
        assert_eq!((compact.arrived, compact.failed), (2, 0));
        assert_eq!(
            compact.bytes,
            (2 * std::mem::size_of::<HeldSheet>() + sections[1].len() + sections[3].len()) as u64
        );
        // Built again: the same sheets, in layer order.
        s.want_built(key, 1.0, BuiltReason::Drawn);
        s.build_now();
        let held = s.sheets(&key);
        assert_eq!(held, d.sheets);
        assert!(s.sheet_counts().bytes > compact.bytes);
        assert_eq!(s.overlay_targets(&key), vec![(2, 1)]);
        // The material is the base with the base's overlay alone.
        let geometry = Arc::new(TileGeometry::new(&tile(key)));
        let want = composite_tile(&geometry, &[&plain]);
        let drawn = s.drawn_geometry(&key).unwrap();
        assert_eq!(drawn.albedo, want.albedo);
        assert_eq!(drawn.roughness, want.roughness);
        // Without the base's overlay the targeted one changes nothing
        // (composited again off the frame thread).
        s.set_hidden_layers([4].into());
        s.build_now();
        let drawn = s.drawn_geometry(&key).unwrap();
        assert_eq!(drawn.albedo, geometry.albedo);
        assert_eq!(drawn.roughness, geometry.roughness);
        // Held bytes count the sheets.
        let mut without = Surfaces::new();
        let bare = decode_tile(&key, &[base], &[0], &kinds).unwrap();
        without.complete_layers(key, Ok(bare), false);
        without.want_built(key, 1.0, BuiltReason::Drawn);
        without.build_now();
        without.set_hidden_layers([4].into());
        assert!(s.held_bytes() >= without.held_bytes() + s.sheet_counts().bytes);
        // A build that drops a sheet layer drops its tiles and the overlay
        // that targets it.
        s.switch_layers(
            &[Some(0), None, Some(1), Some(2), Some(3)],
            [3].into(),
            BTreeSet::new(),
        );
        s.set_sheet_layers([2].into());
        assert_eq!(
            s.sheets(&key).iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![2]
        );
        assert!(s.overlay_targets(&key).is_empty());
        assert_eq!(s.layers[&key].overlays.len(), 1);
    }

    /// [`waiting_children`] with sheet layer 1 still to come.
    fn waiting_for_sheets(hidden: BTreeSet<usize>) -> Surfaces {
        let mut s = Surfaces::new();
        s.set_sheet_layers([1].into());
        s.set_hidden_layers(hidden);
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap();
            s.complete(key, Ok(Some(Arc::new(TileGeometry::new(&tile(key))))));
        }
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            s.complete_layers(c, Ok(waiting_child(c, None)), true);
        }
        s
    }

    #[test]
    fn a_late_sheet_keeps_the_parent_until_it_arrives() {
        let mut s = waiting_for_sheets(BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
        assert_eq!(levels_at(&mut s, 60.0), [0].into(), "no time limit");
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            let d = DecodedTile {
                bases: vec![(0, Arc::new(TileGeometry::new(&tile(c))))],
                sheets: vec![(
                    1,
                    Arc::new(Sheet::Tile(Box::new(sheet_tile(c, SheetShape::Level(5.0))))),
                )],
                ..DecodedTile::default()
            };
            s.complete_layers(c, Ok(d), false);
        }
        assert_eq!(levels_at(&mut s, 60.0), [1].into());
        assert_eq!(s.sheet_counts().arrived, 4);
    }

    #[test]
    fn a_failed_sheet_releases_the_split() {
        let mut s = waiting_for_sheets(BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
        let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
        for c in root.children().unwrap() {
            let d = DecodedTile {
                bases: vec![(0, Arc::new(TileGeometry::new(&tile(c))))],
                failed: vec![(1, "code 1: bad".to_string())],
                ..DecodedTile::default()
            };
            s.complete_layers(c, Ok(d), false);
        }
        assert_eq!(levels_at(&mut s, 0.0), [1].into());
        let counts = s.sheet_counts();
        assert_eq!((counts.arrived, counts.failed), (0, 4));
    }

    #[test]
    fn a_hidden_sheet_is_not_waited_for() {
        let mut s = waiting_for_sheets([1].into());
        assert_eq!(levels_at(&mut s, 0.0), [1].into());
        // Shown again while still to come: waited for again.
        s.set_hidden_layers(BTreeSet::new());
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
    }

    #[test]
    fn level_zero_tiles_draw_with_no_sheet_yet() {
        let mut s = Surfaces::new();
        s.set_sheet_layers([1].into());
        for face in 0..SURFACE_FACES {
            let key = SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap();
            let d = DecodedTile {
                bases: vec![(0, Arc::new(TileGeometry::new(&tile(key))))],
                waiting: vec![1],
                ..DecodedTile::default()
            };
            s.complete_layers(key, Ok(d), true);
        }
        assert!(s.has_surface(FRAME));
        assert_eq!(levels_at(&mut s, 0.0), [0].into());
    }

    /// A tile whose heights are a smooth function of the vertex direction,
    /// with parent heights the same function at the parent's level (the
    /// same direction, so the same values at shared vertices).
    /// A rough tile of `key` over the reference ellipsoid.
    pub(crate) fn tile(key: SurfaceKey) -> SurfaceTile {
        tile_with_floor(key, -400.0)
    }

    /// [`tile`] declaring `floor` as the frame's lowest height.
    fn tile_with_floor(key: SurfaceKey, floor: f64) -> SurfaceTile {
        let h = |k: &SurfaceKey, i: i64, j: i64| {
            let d = gx_core::surface::vertex_direction(k, i, j);
            (300.0 * (7.0 * d[0]).sin() * (5.0 * d[1]).cos() + 80.0 * (23.0 * d[2]).sin()) as f32
        };
        let q = TILE_QUADS as i64;
        let mut heights = Vec::with_capacity(HEIGHT_SIDE * HEIGHT_SIDE);
        for j in -1..=q + 1 {
            for i in -1..=q + 1 {
                heights.push(h(&key, i, j));
            }
        }
        let mut parent_heights = Vec::with_capacity(PARENT_SIDE * PARENT_SIDE);
        for m in -1..=q / 2 + 1 {
            for k in -1..=q / 2 + 1 {
                parent_heights.push(h(&key, 2 * k, 2 * m));
            }
        }
        SurfaceTile {
            key,
            radius_xy: RADIUS_XY,
            radius_z: RADIUS_Z,
            height_floor: floor,
            heights,
            parent_heights,
            albedo: vec![[76, 71, 64]; VERTEX_COUNT],
            roughness: vec![230; VERTEX_COUNT],
            temperature: vec![SURFACE_KELVIN; VERTEX_COUNT],
        }
    }

    #[test]
    fn eviction_over_the_budget_keeps_what_is_drawn() {
        // Low camera looking level, looking at far more tiles than fit:
        // after each eviction pass the held bytes are at or under the
        // budget, or only what is drawn, walked to, and level-0 remains,
        // and every drawn tile stays.
        let (a, c) = (RADIUS_XY, RADIUS_Z);
        let d = gx_core::surface::vertex_direction(
            &SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap(),
            32,
            32,
        );
        let (p, nrm) = gx_core::surface::ellipsoid_point(d, a, c);
        let cam: [f64; 3] = core::array::from_fn(|k| p[k] + 2000.0 * nrm[k]);
        let up_tangent =
            unit_cross(nrm, unit_cross([0.0, 0.0, 1.0], nrm).map(f64::from)).map(f64::from);
        let mut s = Surfaces::new();
        let first = settle(&mut s, cam, up_tangent, 11);
        let keys =
            |d: &[TileDrawInfo]| -> Vec<SurfaceKey> { d.iter().map(|t| t.geometry.key).collect() };
        let want = keys(&first);
        // Over the budget asking ahead is held: the children asked for
        // only ahead are no longer wanted and may go.
        s.set_hold_ahead(true);
        s.asked.clear();
        s.want_built.clear();
        let mut again = Vec::new();
        s.select_in_frame(
            FRAME,
            cam,
            up_tangent,
            focal_px(720.0, FIELD_OF_VIEW_Y),
            0.9,
            &mut again,
        );
        assert_eq!(keys(&again), want);
        let full = s.held_bytes();
        let budget = full / 2;
        let mut over = full - budget;
        s.compact_over(&mut over);
        let mut items = s.eviction_candidates();
        crate::budget::sort_candidates(&mut items);
        let mut gone = Vec::new();
        for c in items {
            if s.held_bytes() <= budget {
                break;
            }
            gone.push(c.key);
            s.drop_tiles(&[c.key]);
        }
        assert!(!gone.is_empty(), "nothing was evicted from {full} bytes");
        let held = s.held_bytes();
        assert!(
            held <= budget || s.eviction_candidates().is_empty(),
            "{held} bytes held over a budget of {budget}"
        );
        for k in &want {
            assert!(
                s.ready(k).is_some() || matches!(s.tiles.get(k), Some(State::Compact(_))),
                "drawn tile {k} was evicted"
            );
            let mut up = k.parent();
            while let Some(p) = up {
                assert!(s.tiles.contains_key(&p), "ancestor {p} of {k} was evicted");
                up = p.parent();
            }
        }
    }

    #[test]
    fn asking_ahead_is_held_over_the_budget() {
        let (a, c) = (RADIUS_XY, RADIUS_Z);
        let d = gx_core::surface::vertex_direction(
            &SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap(),
            32,
            32,
        );
        let (p, nrm) = gx_core::surface::ellipsoid_point(d, a, c);
        let cam: [f64; 3] = core::array::from_fn(|k| p[k] + 2000.0 * nrm[k]);
        let up_tangent =
            unit_cross(nrm, unit_cross([0.0, 0.0, 1.0], nrm).map(f64::from)).map(f64::from);
        let asked = |hold: bool| {
            let mut s = Surfaces::new();
            s.set_hold_ahead(hold);
            settle(&mut s, cam, up_tangent, 11);
            s.cached()
        };
        let (ahead, held) = (asked(false), asked(true));
        assert!(held < ahead, "{held} tiles held back, {ahead} asking ahead");
    }

    #[test]
    fn hiding_follows_the_declared_floor() {
        // The same heights, low camera looking level: with the floor the
        // compiler declares (just under the heights) tiles past the horizon
        // are hidden; declared far deeper, the occluding ball shrinks and
        // they are not. Nothing but the declared value differs.
        let (a, c) = (RADIUS_XY, RADIUS_Z);
        let d = gx_core::surface::vertex_direction(
            &SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap(),
            32,
            32,
        );
        let (p, nrm) = gx_core::surface::ellipsoid_point(d, a, c);
        let cam: [f64; 3] = core::array::from_fn(|k| p[k] + 2000.0 * nrm[k]);
        let up_tangent =
            unit_cross(nrm, unit_cross([0.0, 0.0, 1.0], nrm).map(f64::from)).map(f64::from);
        let shallow = settle_with_floor(&mut Surfaces::new(), cam, up_tangent, 9, -400.0);
        let deep = settle_with_floor(&mut Surfaces::new(), cam, up_tangent, 9, -3.0e6);
        assert!(
            deep.len() > shallow.len(),
            "{} tiles with a deep floor, {} with the declared one",
            deep.len(),
            shallow.len()
        );
    }

    #[test]
    fn neighbors_share_edge_positions_and_targets() {
        let l = TileGeometry::new(&tile(SurfaceKey::new(FRAME, 2, 7, 40, 90).unwrap()));
        let r = TileGeometry::new(&tile(SurfaceKey::new(FRAME, 2, 7, 41, 90).unwrap()));
        let n = TILE_VERTICES;
        for j in 0..n {
            assert_eq!(l.positions[(n - 1) + n * j], r.positions[n * j]);
            assert_eq!(l.targets[(n - 1) + n * j], r.targets[n * j]);
        }
    }

    #[test]
    fn a_fully_morphed_edge_is_the_parents_edge() {
        // A child's edge, morphed completely, lies on its parent's edge:
        // even vertices are the parent's vertices, odd ones the middle of
        // the parent's edge between them.
        let parent_key = SurfaceKey::new(FRAME, 2, 7, 40, 90).unwrap();
        let child_key = parent_key.children().unwrap()[0];
        let p = TileGeometry::new(&tile(parent_key));
        let c = TileGeometry::new(&tile(child_key));
        let n = TILE_VERTICES;
        // Child edge j = 0 (bottom), parent vertices (0..=32, 0).
        for i in 0..n {
            let t = c.targets[i];
            let expect = if i % 2 == 0 {
                p.positions[i / 2]
            } else {
                let (a, b) = (p.positions[i / 2], p.positions[i / 2 + 1]);
                core::array::from_fn(|k| 0.5 * (a[k] + b[k]))
            };
            assert_eq!(t, expect, "vertex {i}");
        }
    }

    /// Fills `s` with synthetic tiles (the [`tile`] surface, frame [`FRAME`], levels
    /// up to `max_level`) until a selection from `cam` looking along
    /// `forward` asks for nothing more.
    fn settle(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
    ) -> Vec<TileDrawInfo> {
        settle_with_floor(s, cam, forward, max_level, -400.0)
    }

    fn settle_with_floor(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        floor: f64,
    ) -> Vec<TileDrawInfo> {
        settle_full(
            s,
            cam,
            forward,
            max_level,
            floor,
            focal_px(720.0, FIELD_OF_VIEW_Y),
        )
    }

    fn settle_full(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        floor: f64,
        focal: f64,
    ) -> Vec<TileDrawInfo> {
        settle_with_sheets(s, cam, forward, max_level, floor, focal, &|_| Vec::new())
    }

    /// [`settle_full`] with the sheets `sheets` gives each tile, shown.
    fn settle_with_sheets(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        floor: f64,
        focal: f64,
        sheets: &dyn Fn(SurfaceKey) -> Vec<(usize, Arc<Sheet>)>,
    ) -> Vec<TileDrawInfo> {
        let mut built = HashMap::new();
        settle_cached(s, cam, forward, max_level, floor, focal, sheets, &mut built)
    }

    /// [`settle_with_sheets`] taking each tile's geometry from `built`,
    /// and building it there when missing: cameras over the same tiles
    /// build each once.
    #[allow(clippy::too_many_arguments)]
    fn settle_cached(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        floor: f64,
        focal: f64,
        sheets: &dyn Fn(SurfaceKey) -> Vec<(usize, Arc<Sheet>)>,
        built: &mut HashMap<SurfaceKey, Arc<TileGeometry>>,
    ) -> Vec<TileDrawInfo> {
        let cone = 0.9;
        for face in 0..SURFACE_FACES {
            s.want(SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap(), 1.0);
        }
        for _ in 0..64 {
            for key in s.take_requests() {
                let outcome = if key.level <= max_level {
                    let g = built.entry(key).or_insert_with(|| {
                        let sheets = sheets(key);
                        let t = tile_with_floor(key, floor);
                        let base = Arc::new(if sheets.is_empty() {
                            TileGeometry::new(&t)
                        } else {
                            TileGeometry::under_sheets(&t)
                        });
                        crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new())
                    });
                    Ok(Some(Arc::clone(g)))
                } else {
                    Ok(None)
                };
                s.complete(key, outcome);
            }
            let mut drawn = Vec::new();
            s.select_in_frame(FRAME, cam, forward, focal, cone, &mut drawn);
            if s.requests.is_empty() {
                return drawn;
            }
        }
        panic!("the selection never settled");
    }

    /// One selection at `now` over tiles that arrive with their sections
    /// (so they may be compact), answering every request and every build
    /// at once, as [`Surfaces::select`] runs it.
    fn compact_round(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        now: f64,
    ) -> Vec<TileDrawInfo> {
        s.now = now;
        for key in s.take_requests() {
            let outcome = if key.level <= max_level {
                let bytes =
                    gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
                decode_tile(&key, &[bytes], &[0], &LayerKinds::default())
            } else {
                Ok(DecodedTile::default())
            };
            s.complete_layers(key, outcome, false);
        }
        s.build_now();
        s.want_built.clear();
        let mut drawn = Vec::new();
        s.select_in_frame(
            FRAME,
            cam,
            forward,
            focal_px(720.0, FIELD_OF_VIEW_Y),
            0.9,
            &mut drawn,
        );
        s.compact_unwanted();
        drawn
    }

    /// [`compact_round`] until nothing is asked for or wanted built.
    fn settle_compact(
        s: &mut Surfaces,
        cam: [f64; 3],
        forward: [f64; 3],
        max_level: u8,
        now: f64,
    ) -> Vec<TileDrawInfo> {
        for face in 0..SURFACE_FACES {
            s.want(SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap(), 1.0);
        }
        for _ in 0..64 {
            let drawn = compact_round(s, cam, forward, max_level, now);
            if s.requests.is_empty() && s.builds.is_empty() {
                return drawn;
            }
        }
        panic!("the selection never settled");
    }

    /// The camera `height` meters over a fixed point of face 4, looking
    /// down 25 degrees.
    fn low_camera(height: f64) -> ([f64; 3], [f64; 3]) {
        let d =
            gx_core::surface::vertex_direction(&SurfaceKey::new(FRAME, 4, 0, 0, 0).unwrap(), 20, 9);
        let (p, nrm) = gx_core::surface::ellipsoid_point(d, RADIUS_XY, RADIUS_Z);
        let cam: [f64; 3] = core::array::from_fn(|k| p[k] + height * nrm[k]);
        let tangent = unit_cross([0.0, 0.0, 1.0], nrm).map(f64::from);
        let forward: [f64; 3] = core::array::from_fn(|k| 0.9 * tangent[k] - 0.42 * nrm[k]);
        (cam, forward)
    }

    fn by_key(drawn: &[TileDrawInfo]) -> BTreeMap<SurfaceKey, TileDrawInfo> {
        drawn.iter().map(|t| (t.geometry.key, t.clone())).collect()
    }

    fn built_keys(s: &Surfaces) -> BTreeSet<SurfaceKey> {
        (s.layers.iter())
            .filter(|(_, l)| l.built())
            .map(|(k, _)| *k)
            .collect()
    }

    #[test]
    fn a_descending_camera_draws_what_it_drew_when_every_tile_was_built() {
        // The same tiles, the same vertex data, with tiles built only when
        // about to be drawn as with every arrived tile built.
        let mut s = Surfaces::new();
        let mut levels = BTreeSet::new();
        for (step, height) in [2.0e6, 4.0e5, 6.0e4, 1.0e4, 3000.0].into_iter().enumerate() {
            let (cam, forward) = low_camera(height);
            let now = 10.0 * step as f64;
            let drawn = settle_compact(&mut s, cam, forward, 11, now);
            let mut all_built = Surfaces::new();
            let expected = settle(&mut all_built, cam, forward, 11);
            let (got, want) = (by_key(&drawn), by_key(&expected));
            assert_eq!(
                got.keys().collect::<Vec<_>>(),
                want.keys().collect::<Vec<_>>(),
                "{height} m"
            );
            for (k, t) in &got {
                assert_eq!(t.geometry, want[k].geometry, "{k} at {height} m");
                assert_eq!(t.morph, want[k].morph);
            }
            levels.extend(got.keys().map(|k| k.level));
            // Built: the roots, the tiles wanted built (drawn, waiting for
            // a split, about to join), and ancestors the walk just split
            // through, within the grace time.
            let built = built_keys(&s);
            for k in &built {
                let in_grace = now - s.layers[k].wanted_at < BUILT_GRACE_SECONDS;
                assert!(
                    k.level == 0 || s.want_built.contains_key(k) || in_grace,
                    "{k} built"
                );
            }
            // Far more arrived than are built.
            if height < 1.0e5 {
                let compact = s.layers.values().filter(|l| !l.built()).count();
                assert!(compact > 0, "nothing compact at {height} m");
            }
        }
        assert!(levels.len() >= 4, "levels {levels:?}");
    }

    #[test]
    fn the_view_sides_cut_what_the_cone_alone_keeps() {
        // Looking along -z with +y up, 40 degrees to each side and 25 up
        // and down.
        let (forward, up) = ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let sides = view_sides(forward, up, 40f64.to_radians(), 25f64.to_radians());
        let cam = [10.0, 20.0, 30.0];
        let at = |x: f64, y: f64, z: f64| {
            let p = [cam[0] + x, cam[1] + y, cam[2] + z];
            (p.map(|c| c - 0.5), p.map(|c| c + 0.5))
        };
        let tan = |deg: f64| deg.to_radians().tan();
        // Ahead, and just inside each side.
        assert!(in_sides(cam, &sides, at(0.0, 0.0, -100.0)));
        assert!(in_sides(cam, &sides, at(100.0 * tan(39.0), 0.0, -100.0)));
        assert!(in_sides(cam, &sides, at(-100.0 * tan(39.0), 0.0, -100.0)));
        assert!(in_sides(cam, &sides, at(0.0, 100.0 * tan(24.0), -100.0)));
        assert!(in_sides(cam, &sides, at(0.0, -100.0 * tan(24.0), -100.0)));
        // Outside each side, and behind.
        assert!(!in_sides(cam, &sides, at(100.0 * tan(42.0), 0.0, -100.0)));
        assert!(!in_sides(cam, &sides, at(-100.0 * tan(42.0), 0.0, -100.0)));
        assert!(!in_sides(cam, &sides, at(0.0, 100.0 * tan(27.0), -100.0)));
        assert!(!in_sides(cam, &sides, at(0.0, -100.0 * tan(27.0), -100.0)));
        assert!(!in_sides(cam, &sides, at(0.0, 0.0, 100.0)));
        // Above the top side but inside the cone around the corners: the
        // cone alone would keep it.
        let cone = tan(40.0).hypot(tan(25.0)).atan();
        let above = at(0.0, 100.0 * tan(35.0), -100.0);
        assert!(in_cone(cam, forward, above, cone) && !in_sides(cam, &sides, above));
        // A box around the camera, and one a side passes through, are in.
        assert!(in_sides(cam, &sides, ([0.0; 3], [100.0; 3])));
        let through = at(100.0 * tan(40.0), 0.0, -100.0);
        assert!(in_sides(cam, &sides, through));
        // No sides cut nothing.
        assert!(in_sides(cam, &[[0.0; 3]; 4], at(0.0, 0.0, 100.0)));
    }

    #[test]
    fn a_flattened_shape_hides_what_its_inner_ball_does_not() {
        // A made-up shape, much flatter along z, and a camera 3 km above
        // it on the x axis.
        let shape = SurfaceShape {
            radius_xy: 5.0e6,
            radius_z: 4.0e6,
            height_floor: -1000.0,
        };
        let radii = occluder_radii(shape);
        assert!(radii[0] < 5.0e6 - 1000.0 && radii[0] > 5.0e6 - 1300.0);
        assert!(radii[2] < 4.0e6 - 1000.0 && radii[2] > 4.0e6 - 1300.0);
        assert_eq!(radii[0], radii[1]);
        let cam = [5.003e6, 0.0, 0.0];
        // A point on the shape a tenth of the way round in the x-y plane,
        // far past the camera's horizon there (about 200 km).
        let turn = 0.2f64 * std::f64::consts::PI;
        let p = [5.0e6 * turn.cos(), 5.0e6 * turn.sin(), 0.0];
        assert!(below_shape(cam, (p, p), radii));
        // The ball inside the whole shape does not hide it.
        assert!(!below_horizon(cam, (p, p), 4.0e6 - 1000.0));
        // Near the camera, and high above the far point, nothing is hidden.
        let near = [5.0e6 * 0.01f64.cos(), 5.0e6 * 0.01f64.sin(), 0.0];
        assert!(!below_shape(cam, (near, near), radii));
        let high = p.map(|c| c * 1.5);
        assert!(!below_shape(cam, (high, high), radii));
        // No shape hides nothing; a camera inside sees everything.
        assert!(!below_shape(cam, (p, p), [0.0; 3]));
        assert!(!below_shape([1.0e6, 0.0, 0.0], (p, p), radii));
        // A box is hidden only when all of it is.
        let reach = (
            [p[0] - 10.0, p[1] - 10.0, -10.0],
            [p[0] + 10.0, p[1] + 10.0, 10.0],
        );
        assert!(below_shape(cam, reach, radii));
        assert!(!below_shape(cam, (reach.0, cam), radii));
    }

    #[test]
    fn a_box_on_the_line_through_the_camera_is_under_it() {
        let cam = [300.0, 400.0, 0.0];
        // On the line from the origin through the camera, below and above it.
        assert!(under(cam, ([140.0, 190.0, -5.0], [160.0, 210.0, 5.0])));
        assert!(under(cam, ([590.0, 790.0, -5.0], [610.0, 810.0, 5.0])));
        // Beside the line, and on the far side of the origin.
        assert!(!under(cam, ([140.0, 230.0, -5.0], [160.0, 250.0, 5.0])));
        assert!(!under(cam, ([-160.0, -210.0, -5.0], [-140.0, -190.0, 5.0])));
        assert!(!under(cam, ([140.0, 190.0, 5.0], [160.0, 210.0, 15.0])));
    }

    #[test]
    fn a_compact_limit_of_one_returns_one_tile_a_pass() {
        let mut s = Surfaces::new();
        s.set_compact_per_pass(1);
        let (cam, forward) = low_camera(1.0e4);
        settle_compact(&mut s, cam, forward, 11, 0.0);
        let away = forward.map(|v| -v);
        // Looking away builds tiles too, over several rounds, and one of
        // those may stop being wanted once its neighbours are built: let
        // that view settle before counting, so that every tile that can go
        // back to compact afterwards is one counted here. (Counting after
        // one round left such a tile out, and whether it was the one
        // returned first depended on the map's order: the test failed now
        // and then.)
        settle_compact(&mut s, cam, away, 11, 1.0);
        let built = built_keys(&s);
        let gone = |s: &Surfaces| built.difference(&built_keys(s)).count();
        compact_round(&mut s, cam, away, 11, 1.0 + BUILT_GRACE_SECONDS);
        assert_eq!(gone(&s), 1);
        compact_round(&mut s, cam, away, 11, 1.1 + BUILT_GRACE_SECONDS);
        assert_eq!(gone(&s), 2);
    }

    #[test]
    fn a_smaller_detail_scale_draws_fewer_tiles() {
        let drawn = |scale: Option<f64>| {
            let mut s = Surfaces::new();
            if let Some(x) = scale {
                s.set_detail_scale(x);
            }
            let (cam, forward) = low_camera(1.0e4);
            settle_compact(&mut s, cam, forward, 11, 0.0).len()
        };
        let (half, full, double) = (drawn(Some(0.5)), drawn(None), drawn(Some(2.0)));
        assert_eq!(drawn(Some(1.0)), full);
        assert!(half < full && full < double, "{half} {full} {double}");
    }

    #[test]
    fn a_tile_out_of_view_goes_compact_and_is_rebuilt_the_same() {
        let mut s = Surfaces::new();
        let (cam, forward) = low_camera(1.0e4);
        let before = by_key(&settle_compact(&mut s, cam, forward, 11, 0.0));
        // The tiles under the camera are drawn whatever it looks at.
        let deep: Vec<SurfaceKey> = (before.iter())
            .filter(|(k, t)| k.level > 1 && !under(cam, t.geometry.drawn_bounds()))
            .map(|(k, _)| *k)
            .collect();
        assert!(!deep.is_empty());
        assert!(before
            .values()
            .any(|t| under(cam, t.geometry.drawn_bounds())));
        // Away from the surface: the other deep tiles are neither drawn
        // nor wanted built, and stay built only for the grace time.
        let away = forward.map(|v| -v);
        compact_round(&mut s, cam, away, 11, 1.0);
        assert!(deep.iter().all(|k| built_keys(&s).contains(k)));
        // A pass returns at most [`COMPACT_PER_PASS`] tiles to compact.
        for pass in 0..=built_keys(&s).len() / COMPACT_PER_PASS {
            let now = 1.0 + BUILT_GRACE_SECONDS + pass as f64 / 60.0;
            compact_round(&mut s, cam, away, 11, now);
        }
        for k in &deep {
            assert!(matches!(s.tiles.get(k), Some(State::Compact(_))), "{k}");
        }
        let after = by_key(&settle_compact(
            &mut s,
            cam,
            forward,
            11,
            2.0 + BUILT_GRACE_SECONDS,
        ));
        assert_eq!(
            before.keys().collect::<Vec<_>>(),
            after.keys().collect::<Vec<_>>()
        );
        for (k, t) in &before {
            assert_eq!(t.geometry, after[k].geometry, "{k}");
        }
    }

    /// [`compact_round`] with builds that take time: requests are answered
    /// at once, but only `per_round` builds of `queue` finish each round,
    /// largest first, the rest waiting in `queue` as a fetcher holds them.
    fn slow_round(
        s: &mut Surfaces,
        queue: &mut Vec<BuildRequest>,
        cam: [f64; 3],
        forward: [f64; 3],
        now: f64,
        per_round: usize,
    ) -> Vec<TileDrawInfo> {
        s.now = now;
        for key in s.take_requests() {
            let bytes = gx_core::surface::encode(&tile(key), gx_core::matter::Compression::None);
            let outcome = if key.level <= 11 {
                decode_tile(&key, &[bytes], &[0], &LayerKinds::default())
            } else {
                Ok(DecodedTile::default())
            };
            s.complete_layers(key, outcome, false);
        }
        queue.extend(s.take_builds());
        sort_builds(queue);
        for req in queue.drain(..per_round.min(queue.len())) {
            let outcome = build_tile(&req);
            s.complete_build(req.key, outcome);
        }
        s.want_built.clear();
        let mut drawn = Vec::new();
        s.select_in_frame(
            FRAME,
            cam,
            forward,
            focal_px(720.0, FIELD_OF_VIEW_Y),
            0.9,
            &mut drawn,
        );
        s.compact_unwanted();
        drawn
    }

    /// Every vertex of every tile in `reference` that is well inside the
    /// view (a narrower cone than the selection's) and above the horizon
    /// lies in a tile of `drawn`: no point of the view is open.
    pub(crate) fn covered(
        drawn: &[TileDrawInfo],
        reference: &[TileDrawInfo],
        cam: [f64; 3],
        fwd: [f64; 3],
    ) {
        let occluder = reference
            .iter()
            .map(|t| t.geometry.occluder)
            .fold(f64::INFINITY, f64::min);
        for t in reference {
            for (v, p) in t.geometry.positions.iter().enumerate() {
                if v % 7 != 0
                    || !in_cone(cam, fwd, (*p, *p), 0.5)
                    || below_horizon(cam, (*p, *p), occluder)
                {
                    continue;
                }
                assert!(
                    locate_drawn(drawn, *p, usize::MAX).is_some(),
                    "vertex {v} of {} is open",
                    t.geometry.key
                );
            }
        }
    }

    /// Every direction of a grid over the middle of the view from `cam`
    /// looking along `fwd` that reaches radius `r` from the center (below the
    /// surface) lies in a tile of `drawn`: no point of the view is open,
    /// with no reference selection needed (for a moving camera).
    pub(crate) fn view_covered(drawn: &[TileDrawInfo], cam: [f64; 3], fwd: [f64; 3], r: f64) {
        let norm = |a: [f64; 3]| {
            let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            [a[0] / l, a[1] / l, a[2] / l]
        };
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let u = norm(cross(fwd, norm(cam)));
        let v = cross(u, fwd);
        let n = 8;
        for i in 0..=n {
            for j in 0..=n {
                let (a, b) = (
                    0.4 * (2.0 * f64::from(i) / f64::from(n) - 1.0),
                    0.3 * (2.0 * f64::from(j) / f64::from(n) - 1.0),
                );
                let d = norm(std::array::from_fn(|k| fwd[k] + a * u[k] + b * v[k]));
                // The nearer point of cam + t d at radius r.
                let (bh, c) = (dot(cam, d), dot(cam, cam) - r * r);
                let disc = bh * bh - c;
                if disc < 0.0 {
                    continue;
                }
                let t = -bh - disc.sqrt();
                if t <= 0.0 {
                    continue;
                }
                let p: [f64; 3] = std::array::from_fn(|k| cam[k] + t * d[k]);
                assert!(
                    locate_drawn(drawn, norm(p), usize::MAX).is_some(),
                    "the view is open at ({a}, {b})"
                );
            }
        }
    }

    #[test]
    fn an_ascending_camera_never_opens_the_view() {
        // Zooming out across several levels faster than tiles are built:
        // every round covers the view, and the end is what a camera that
        // started there draws.
        let mut s = Surfaces::new();
        let (cam, forward) = low_camera(3000.0);
        settle_compact(&mut s, cam, forward, 11, 0.0);
        let mut queue = Vec::new();
        let mut now = 10.0;
        let mut joined = 0;
        for height in [1.0e4, 6.0e4, 4.0e5, 2.0e6] {
            let (cam, forward) = low_camera(height);
            let mut reference = Surfaces::new();
            let expected = settle(&mut reference, cam, forward, 11);
            for _ in 0..3 {
                now += 0.1;
                let drawn = slow_round(&mut s, &mut queue, cam, forward, now, 1);
                covered(&drawn, &expected, cam, forward);
                joined += s
                    .want_built
                    .values()
                    .filter(|r| **r == BuiltReason::Join)
                    .count();
            }
        }
        assert!(joined > 0, "no split tile waited to join");
        let (cam, forward) = low_camera(2.0e6);
        let mut drawn = Vec::new();
        for _ in 0..64 {
            now += 0.1;
            drawn = slow_round(&mut s, &mut queue, cam, forward, now, 4);
            covered(&drawn, &drawn.clone(), cam, forward);
            if s.requests.is_empty() && s.builds.is_empty() && queue.is_empty() {
                break;
            }
        }
        let mut fresh = Surfaces::new();
        let want = by_key(&settle_compact(&mut fresh, cam, forward, 11, 0.0));
        let got = by_key(&drawn);
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>()
        );
        for (k, t) in &got {
            assert_eq!(t.geometry, want[k].geometry, "{k}");
            assert_eq!(t.morph, want[k].morph, "{k}");
        }
    }

    #[test]
    fn a_still_camera_holds_built_only_what_it_draws_or_will_split_to() {
        let focal = focal_px(720.0, FIELD_OF_VIEW_Y);
        for height in [1.8e4, 3000.0] {
            let mut s = Surfaces::new();
            let (cam, forward) = low_camera(height);
            settle_compact(&mut s, cam, forward, 11, 0.0);
            let drawn = compact_round(&mut s, cam, forward, 11, 1.0 + BUILT_GRACE_SECONDS);
            let drawn = by_key(&drawn);
            let splitting = |k: &SurfaceKey| {
                drawn.get(k).is_some_and(|t| {
                    let g = &t.geometry;
                    box_distance(cam, g.bounds) < range(g.edge, g.max_edge, focal)
                })
            };
            let built = built_keys(&s);
            for k in &built {
                assert!(
                    k.level == 0
                        || drawn.contains_key(k)
                        || drawn.keys().any(|d| d.level > k.level && {
                            let mut a = d.parent();
                            while let Some(p) = a.filter(|p| p.level > k.level) {
                                a = p.parent();
                            }
                            a == Some(*k)
                        })
                        || k.parent().is_some_and(|p| splitting(&p)),
                    "{k} built at {height} m"
                );
            }
            // The memory report counts each built tile under one reason.
            #[cfg(feature = "memory-report")]
            {
                let m = s.memory();
                assert_eq!(m.built, built.len());
                assert_eq!(
                    m.built_drawn
                        + m.built_for_split
                        + m.built_for_join
                        + m.built_fallback
                        + m.built_level_0
                        + m.built_in_grace,
                    m.built
                );
                assert_eq!(m.built_drawn, drawn.len());
                assert_eq!(m.built_in_grace, 0, "{height} m");
            }
            let arrived = s.layers.len();
            println!(
                "{height} m: {} built, {} drawn, {arrived} arrived",
                built.len(),
                drawn.len()
            );
            assert!(built.len() < arrived);
        }
    }

    /// A drawn tile's vertices where the GPU puts them (`vs_tile`): moved
    /// toward the parent level by the morph factor of their distance.
    /// The vertices of mesh `mesh` of `t` (0 the base, `n` its sheet
    /// `n - 1`), morphed as the GPU morphs them.
    fn morphed_mesh(t: &TileDrawInfo, mesh: usize, cam: [f64; 3]) -> Vec<[f64; 3]> {
        let g = &t.geometry;
        let (mut positions, mut targets) = match mesh {
            0 => (g.positions.clone(), g.targets.clone()),
            n => (
                g.sheets[n - 1].positions.clone(),
                g.sheets[n - 1].targets.clone(),
            ),
        };
        // A sheet's rhythms move its top as `vs_sheet` does.
        if let Some(Some(r)) = mesh.checked_sub(1).and_then(|n| t.rhythms.get(n)) {
            let m = &g.sheets[mesh - 1];
            let shape = &g.tile_shape.shape;
            for v in 0..positions.len() {
                let [p, q] = crate::rhythm::displaced(m, r, v, shape.radius_xy, shape.radius_z);
                positions[v] = p;
                targets[v] = q;
            }
        }
        // The agitation pattern moves it as `vs_sheet` does, from the
        // stored top.
        if let (Some(n), Some(b)) = (mesh.checked_sub(1), &t.agitation) {
            let m = &g.sheets[n];
            let shape = &g.tile_shape.shape;
            let (a, c) = (shape.radius_xy, shape.radius_z);
            for v in 0..positions.len() {
                let [p, q] = crate::agitation::moved(m, v, b.time, b.gravity, a, c);
                for k in 0..3 {
                    positions[v][k] += p[k] - m.positions[v][k];
                    targets[v][k] += q[k] - m.targets[v][k];
                }
            }
        }
        let [m0, m1] = t.morph.map(f64::from);
        positions
            .iter()
            .zip(&targets)
            .map(|(p, q)| {
                let d = sub(*p, cam);
                let d = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let k = if m0.is_finite() {
                    ((d - m0) / (m1 - m0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                core::array::from_fn(|n| p[n] + k * (q[n] - p[n]))
            })
            .collect()
    }

    /// The drawn tile other than `skip` whose face region holds the
    /// direction `dir`.
    fn locate_drawn(drawn: &[TileDrawInfo], dir: [f64; 3], skip: usize) -> Option<usize> {
        let ax = (0..3)
            .max_by(|&a, &b| dir[a].abs().total_cmp(&dir[b].abs()))
            .unwrap();
        let face = (2 * ax + usize::from(dir[ax] < 0.0)) as u8;
        let (n, u, v) = gx_core::surface::face_axes(face);
        let dn = dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2];
        let sc = (dir[0] * u[0] + dir[1] * u[1] + dir[2] * u[2]) / dn;
        let tc = (dir[0] * v[0] + dir[1] * v[1] + dir[2] * v[2]) / dn;
        drawn.iter().enumerate().position(|(i, t)| {
            let k = t.geometry.key;
            if i == skip || k.face != face {
                return false;
            }
            let side = (1u64 << k.level) as f64;
            let x = ((sc + 1.0) / 2.0 * side).floor();
            let y = ((tc + 1.0) / 2.0 * side).floor();
            // A drawn part holds only its block of quads.
            let (qi, qj) = t.quads();
            let fi = ((sc + 1.0) / 2.0 * side - x) * TILE_QUADS as f64;
            let fj = ((tc + 1.0) / 2.0 * side - y) * TILE_QUADS as f64;
            let in_quarter = (qi.start as f64..qi.end as f64).contains(&fi)
                && (qj.start as f64..qj.end as f64).contains(&fj);
            x == f64::from(k.x) && y == f64::from(k.y) && in_quarter
        })
    }

    /// The seam proof for surface tiles (`rendering.md` 7): from cameras
    /// along a low flight over rough synthetic heights, every boundary
    /// vertex of every drawn tile, morphed as the GPU morphs it, lies on the
    /// boundary of another drawn tile (within a tenth of a millimeter), so
    /// tiles meet with no gap, whatever their levels. A 720 px view (the
    /// morph bound sets the ranges) along a face edge and over a face
    /// center, where tiles are largest; the proof is split into tests by
    /// view and by sheet shape so they run side by side.
    #[test]
    fn drawn_tiles_meet_without_gaps() {
        meet_in_view(focal_px(720.0, FIELD_OF_VIEW_Y));
    }

    /// [`drawn_tiles_meet_without_gaps`] in a 1620 px view (the pixel
    /// bound sets the ranges).
    #[test]
    fn drawn_tiles_meet_without_gaps_in_a_larger_view() {
        meet_in_view(focal_px(1620.0, FIELD_OF_VIEW_Y));
    }

    fn meet_in_view(focal: f64) {
        for (face, i0, j) in [(4u8, 20i64, 9i64), (0, 26, 32)] {
            meet_without_gaps(focal, face, i0, j, 4, &|_| Vec::new());
        }
    }

    /// [`drawn_tiles_meet_without_gaps`] for the meshes of a level sheet
    /// (`rendering.md` 7.9) over the same rough heights.
    #[test]
    fn a_level_sheet_meets_without_gaps() {
        let level = |k: SurfaceKey| vec![(1, synthetic_sheet(k, &|_| 40.0, &|_| true))];
        meet_without_gaps(focal_px(720.0, FIELD_OF_VIEW_Y), 4, 20, 9, 2, &level);
    }

    /// [`drawn_tiles_meet_without_gaps`] for a level sheet low in the
    /// rough heights, so that many tiles are entirely above it and their
    /// sheet meshes cannot show (`crate::sheet_mesh::can_show`): drawn
    /// sheet meshes meet each other, and beside a skipped one they lie
    /// under the base.
    #[test]
    fn a_low_sheet_skipped_in_places_meets_without_gaps() {
        let low = |k: SurfaceKey| vec![(1, synthetic_sheet(k, &|_| -150.0, &|_| true))];
        let beside = meet_without_gaps(focal_px(720.0, FIELD_OF_VIEW_Y), 4, 20, 9, 2, &low);
        println!("{beside} sheet vertices beside a skipped sheet mesh");
        assert!(beside > 0, "no drawn sheet mesh beside a skipped one");
    }

    /// [`drawn_tiles_meet_without_gaps`] for a sheet with a varying top
    /// and holes.
    #[test]
    fn a_sheet_with_holes_meets_without_gaps() {
        let hole = |k: SurfaceKey| {
            vec![(
                1,
                synthetic_sheet(
                    k,
                    &|d| (120.0 + 60.0 * (11.0 * d[0]).sin() * (13.0 * d[2]).cos()) as f32,
                    &|d| (17.0 * d[0]).sin() * (19.0 * d[1]).sin() < 0.4,
                ),
            )]
        };
        meet_without_gaps(focal_px(720.0, FIELD_OF_VIEW_Y), 4, 20, 9, 2, &hole);
    }

    /// [`drawn_tiles_meet_without_gaps`] for a sheet whose top moves on
    /// two rhythms (`rendering.md` 7.12), own and parent grids, at
    /// several times: every level change still closes.
    #[test]
    fn a_sheet_with_rhythms_meets_without_gaps() {
        let moving = |k: SurfaceKey| {
            vec![(
                1,
                rhythmic_sheet(
                    k,
                    &|d| (60.0 + 90.0 * (7.0 * d[2]).sin()) as f32,
                    &|d| (5.0 * d[0]).cos() > -0.6,
                    &[0.0137, 0.29],
                    &|d, k| {
                        let a = 3.0 + 2.0 * (13.0 * d[0] + k as f64).sin();
                        let b = 1.5 * (11.0 * d[1] - 2.0 * k as f64).cos();
                        (a as f32, b as f32)
                    },
                ),
            )]
        };
        let times = [0.0, 37.25, 1.0e5 + 3.5, 1.79e9];
        meet_without_gaps_at(
            focal_px(720.0, FIELD_OF_VIEW_Y),
            4,
            20,
            9,
            2,
            &moving,
            &times,
            None,
        );
    }

    /// [`drawn_tiles_meet_without_gaps`] for an agitated fluid sheet
    /// (`rendering.md` 7.13) whose top the pattern moves, at several
    /// times: the agitation is one made-up function of position, as a
    /// compiler's overlays of every level would give it, long enough for
    /// several levels to displace bands and short enough for others not
    /// to: every level change still closes.
    #[test]
    fn an_agitated_sheet_meets_without_gaps() {
        let level = |k: SurfaceKey| {
            vec![(
                1,
                // High enough to show where the tiles are deep enough to
                // be displaced (a mesh that cannot show is not agitated).
                synthetic_sheet(k, &|d| (300.0 + 30.0 * (9.0 * d[0]).sin()) as f32, &|_| {
                    true
                }),
            )]
        };
        let agitate = |p: [f64; 3]| {
            let d = crate::rhythm::up(p, RADIUS_XY, RADIUS_Z);
            let along = [0.3 - d[0] * 0.0, 0.5, 0.8];
            overlay::Agitation {
                height: (6.0 + 3.0 * (7.0 * d[1]).sin()) as f32,
                length: (300.0 + 200.0 * (5.0 * d[2]).cos()) as f32,
                direction: along.map(|x| x as f32),
            }
        };
        let times = [0.0, 41.5, 3.0e7 + 0.25];
        meet_without_gaps_at(
            focal_px(720.0, FIELD_OF_VIEW_Y),
            4,
            20,
            9,
            2,
            &level,
            &times,
            Some(&agitate),
        );
    }

    /// [`drawn_tiles_meet_without_gaps`] for two stacked sheets.
    #[test]
    fn stacked_sheets_meet_without_gaps() {
        let stacked = |k: SurfaceKey| {
            vec![
                (1, synthetic_sheet(k, &|_| -20.0, &|_| true)),
                (
                    2,
                    synthetic_sheet(k, &|d| (90.0 + 200.0 * (9.0 * d[1]).sin()) as f32, &|d| {
                        (7.0 * d[2]).cos() > -0.3
                    }),
                ),
            ]
        };
        meet_without_gaps(focal_px(720.0, FIELD_OF_VIEW_Y), 4, 20, 9, 2, &stacked);
    }

    /// A synthetic sheet tile of `key`: its top `top` and its presence
    /// `present` of the unit direction of each vertex, so neighbors and
    /// parents agree; made-up material.
    fn synthetic_sheet(
        key: SurfaceKey,
        top: &dyn Fn([f64; 3]) -> f32,
        present: &dyn Fn([f64; 3]) -> bool,
    ) -> Arc<Sheet> {
        rhythmic_sheet(key, top, present, &[], &|_, _| (0.0, 0.0))
    }

    /// [`synthetic_sheet`] with rhythms of rates `rates`, rhythm `k`'s
    /// cosine and sine coefficients at a direction `d` being
    /// `terms(d, k)`: one function of position, so tiles of every level
    /// agree as a compiler's would.
    fn rhythmic_sheet(
        key: SurfaceKey,
        top: &dyn Fn([f64; 3]) -> f32,
        present: &dyn Fn([f64; 3]) -> bool,
        rates: &[f64],
        terms: &dyn Fn([f64; 3], usize) -> (f32, f32),
    ) -> Arc<Sheet> {
        let dir = |i: i64, j: i64| gx_core::surface::vertex_direction(&key, i, j);
        let grid = |side: i64, step: i64, k: usize| {
            let points: Vec<[f64; 3]> = (0..side)
                .flat_map(|q| (0..side).map(move |p| (p, q)))
                .map(|(p, q)| dir(step * p, step * q))
                .collect();
            sheet::RhythmTerms {
                cos: points.iter().map(|&d| terms(d, k).0).collect(),
                sin: points.iter().map(|&d| terms(d, k).1).collect(),
            }
        };
        let mut s = plain_sheet(key, top, present);
        if let Sheet::Tile(t) = &mut s {
            t.rhythm_rates = rates.to_vec();
            t.rhythm_terms = (0..rates.len()).map(|k| grid(9, 8, k)).collect();
            t.parent_rhythm_terms = (0..rates.len()).map(|k| grid(5, 16, k)).collect();
        }
        Arc::new(s)
    }

    /// The sheet of [`synthetic_sheet`], without rhythms, not yet shared.
    fn plain_sheet(
        key: SurfaceKey,
        top: &dyn Fn([f64; 3]) -> f32,
        present: &dyn Fn([f64; 3]) -> bool,
    ) -> Sheet {
        let dir = |i: i64, j: i64| gx_core::surface::vertex_direction(&key, i, j);
        let q = TILE_QUADS as i64;
        let byte = |b: bool| if b { 255u8 } else { 0 };
        let tops = (-1..=q + 1).flat_map(|j| (-1..=q + 1).map(move |i| (i, j)));
        let parents = (-1..=q / 2 + 1).flat_map(|m| (-1..=q / 2 + 1).map(move |k| (k, m)));
        let inner = (0..=q).flat_map(|j| (0..=q).map(move |i| (i, j)));
        let inner_parents = (0..=q / 2).flat_map(|m| (0..=q / 2).map(move |k| (k, m)));
        Sheet::Tile(Box::new(sheet::SheetTile {
            key,
            state: sheet::State::Fluid,
            density: 777.0,
            refractive_index: 1.21,
            rhythm_rates: Vec::new(),
            top: tops.map(|(i, j)| top(dir(i, j))).collect(),
            parent_top: parents.map(|(k, m)| top(dir(2 * k, 2 * m))).collect(),
            presence: inner.map(|(i, j)| byte(present(dir(i, j)))).collect(),
            parent_presence: (inner_parents)
                .map(|(k, m)| byte(present(dir(2 * k, 2 * m))))
                .collect(),
            albedo: vec![[30, 90, 170].map(sheet::albedo_from_u8); VERTEX_COUNT],
            clarity: vec![[150, 140, 130]; VERTEX_COUNT],
            roughness: vec![20; VERTEX_COUNT],
            temperature: vec![SURFACE_KELVIN; VERTEX_COUNT],
            rhythm_terms: Vec::new(),
            parent_rhythm_terms: Vec::new(),
        }))
    }

    /// The seam check of [`drawn_tiles_meet_without_gaps`] over `steps`
    /// cameras, for the base and every sheet mesh `sheets` gives.
    fn meet_without_gaps(
        focal: f64,
        face: u8,
        i0: i64,
        j0: i64,
        steps: i64,
        sheets: &dyn Fn(SurfaceKey) -> Vec<(usize, Arc<Sheet>)>,
    ) -> usize {
        meet_without_gaps_at(focal, face, i0, j0, steps, sheets, &[0.0], None)
    }

    /// [`meet_without_gaps`] with the sheets' rhythms at each span time
    /// of `times`, seconds, and, given `agitate`, the sheets agitated by
    /// it at each vertex position (its direction taken along the top as
    /// `crate::sheet_mesh` takes it) and moved by the pattern at those
    /// times under a made-up gravity.
    ///
    /// A sheet mesh that cannot show is not drawn
    /// ([`crate::sheet_mesh::can_show`]): its own boundary is not
    /// checked, and where a drawn sheet mesh's neighbor is such a mesh, the
    /// drawn one's boundary vertex must be absent or lie no higher than
    /// its own base there (so no gap can show). Returns the number of such vertices.
    #[allow(clippy::too_many_arguments)]
    fn meet_without_gaps_at(
        focal: f64,
        face: u8,
        i0: i64,
        j0: i64,
        steps: i64,
        sheets: &dyn Fn(SurfaceKey) -> Vec<(usize, Arc<Sheet>)>,
        times: &[f64],
        agitate: Option<&dyn Fn([f64; 3]) -> overlay::Agitation>,
    ) -> usize {
        let (a, c) = (RADIUS_XY, RADIUS_Z);
        let mut beside_skipped = 0usize;
        let n = TILE_VERTICES;
        // The vertices around the block of quads an entry draws (the
        // whole tile, or the part it draws for children that stay its
        // quarters).
        let boundary_of = |t: &TileDrawInfo| -> Vec<usize> {
            let (qi, qj) = t.quads();
            (qi.start..=qi.end)
                .flat_map(|i| [i + n * qj.start, i + n * qj.end])
                .chain((qj.start..=qj.end).flat_map(|j| [qi.start + n * j, qi.end + n * j]))
                .collect()
        };
        let mut checked = 0usize;
        let (mut displaced, mut undisplaced) = (0usize, 0usize);
        let mut levels = std::collections::BTreeSet::new();
        // Each tile is built once for every camera.
        let mut built = HashMap::new();
        for step in 0..steps {
            let mut s = Surfaces::new();
            // 3 km up, moving along the surface, looking down 25 degrees.
            let d = gx_core::surface::vertex_direction(
                &SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap(),
                i0 + step,
                j0,
            );
            let (p, nrm) = gx_core::surface::ellipsoid_point(d, a, c);
            let cam: [f64; 3] = core::array::from_fn(|k| p[k] + 3000.0 * nrm[k]);
            let tangent = unit_cross([0.0, 0.0, 1.0], nrm).map(f64::from);
            let forward: [f64; 3] = core::array::from_fn(|k| 0.9 * tangent[k] - 0.42 * nrm[k]);
            let drawn = settle_cached(&mut s, cam, forward, 11, -400.0, focal, sheets, &mut built);
            assert!(drawn.len() > 20, "{} tiles drawn", drawn.len());
            let meshes = 1 + drawn[0].geometry.sheets.len();
            assert!(drawn.iter().all(|t| t.geometry.sheets.len() + 1 == meshes));
            // Each boundary vertex's neighbor, found once for every mesh:
            // the drawn tile just outside the tile's edge (or corner) in
            // face coordinates, crossing onto the next face if needed;
            // `None` at the edge of the drawn region.
            let out = |c: i64, block: &std::ops::Range<usize>| {
                if c == block.start as i64 {
                    -1.0
                } else if c == block.end as i64 {
                    1.0
                } else {
                    0.0
                }
            };
            let boundaries: Vec<Vec<usize>> = drawn.iter().map(boundary_of).collect();
            let neighbors: Vec<Vec<Option<usize>>> = (drawn.iter().enumerate())
                .map(|(ti, t)| {
                    let key = t.geometry.key;
                    levels.insert(key.level);
                    let (qi, qj) = t.quads();
                    (boundaries[ti].iter())
                        .map(|&v| {
                            let (vi, vj) = ((v % n) as i64, (v / n) as i64);
                            let eps = 1e-7;
                            let sc = gx_core::surface::face_coord(key.level, key.x, vi)
                                + out(vi, &qi) * eps;
                            let tc = gx_core::surface::face_coord(key.level, key.y, vj)
                                + out(vj, &qj) * eps;
                            let (fnm, fu, fv) = gx_core::surface::face_axes(key.face);
                            let dir: [f64; 3] =
                                core::array::from_fn(|k| fnm[k] + sc * fu[k] + tc * fv[k]);
                            locate_drawn(&drawn, dir, ti)
                        })
                        .collect()
                })
                .collect();
            for (&time, mesh) in times.iter().flat_map(|t| (0..meshes).map(move |m| (t, m))) {
                let mut drawn = drawn.clone();
                crate::rhythm::Rhythms::new().evaluate(&mut drawn, &|_, _| time, &|_| 0.0);
                if let Some(agitate) = agitate {
                    for t in drawn.iter_mut() {
                        let mut geo = (*t.geometry).clone();
                        for m in geo.sheets.iter_mut() {
                            // Agitation given after the build: a mesh the
                            // build left out without it stays out.
                            if !m.can_show {
                                continue;
                            }
                            let mut sm = (**m).clone();
                            sm.agitation = (sm.positions.iter())
                                .map(|&p| {
                                    let mut g = agitate(p);
                                    let u = crate::rhythm::up(p, a, c);
                                    let d = g.direction.map(f64::from);
                                    let dn = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
                                    let along: [f64; 3] =
                                        core::array::from_fn(|k| d[k] - dn * u[k]);
                                    let l = (along[0] * along[0]
                                        + along[1] * along[1]
                                        + along[2] * along[2])
                                        .sqrt();
                                    g.direction = along.map(|x| (x / l) as f32);
                                    g
                                })
                                .collect();
                            sm.agitation_peak = sm
                                .agitation
                                .iter()
                                .fold([0.0f32; 2], |m, g| [m[0].max(g.height), m[1].max(g.length)]);
                            *m = Arc::new(sm);
                        }
                        t.geometry = Arc::new(geo);
                        let b = crate::agitation::Bands::new(t.anchor.position, time, 6.1);
                        t.agitation = Some(Arc::new(b));
                    }
                    displaced += drawn
                        .iter()
                        .filter(|t| t.geometry.sheets.iter().any(|m| m.displaces()))
                        .count();
                    undisplaced += drawn
                        .iter()
                        .filter(|t| t.geometry.sheets.iter().any(|m| !m.displaces()))
                        .count();
                }
                let placed: Vec<Vec<[f64; 3]>> =
                    drawn.iter().map(|t| morphed_mesh(t, mesh, cam)).collect();
                // A mesh that cannot show has no vertices and no edges.
                let edges: Vec<Option<[Edge; 4]>> = (placed.iter().zip(&drawn))
                    .map(|(v, t)| (!v.is_empty()).then(|| part_edges(v, t.quads())))
                    .collect();
                let shows = |t: &TileDrawInfo| mesh == 0 || t.geometry.sheets[mesh - 1].can_show;
                let bases: Vec<Vec<[f64; 3]>> = if mesh == 0 {
                    Vec::new()
                } else {
                    drawn.iter().map(|t| morphed_mesh(t, 0, cam)).collect()
                };
                for (ti, t) in drawn.iter().enumerate() {
                    let key = t.geometry.key;
                    if !shows(t) {
                        continue;
                    }
                    for (b, &v) in boundaries[ti].iter().enumerate() {
                        let Some(ui) = neighbors[ti][b] else {
                            continue;
                        };
                        let p = placed[ti][v];
                        let (vi, vj) = ((v % n) as i64, (v / n) as i64);
                        if !shows(&drawn[ui]) {
                            let norm =
                                |x: [f64; 3]| (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                            let base = bases[ti][v];
                            // Absent there (as along the whole edge of a
                            // neighbor that is absent everywhere), or under
                            // the base.
                            let [p0, p1] = t.geometry.sheets[mesh - 1].presence[v];
                            assert!(
                                p0.max(p1) < 0.5 || norm(p) <= norm(base) + 0.05,
                                "step {step}: sheet vertex ({vi}, {vj}) of {key} beside the skipped sheet of {} is {} m above its base",
                                drawn[ui].geometry.key,
                                norm(p) - norm(base)
                            );
                            beside_skipped += 1;
                            continue;
                        }
                        assert!(
                            edges[ui].iter().flatten().any(|e| e.holds(p, 1e-4)),
                            "step {step}: vertex ({vi}, {vj}) of {key} (level {}) at {p:?} is not on the edge of its neighbor {} (level {})",
                            key.level,
                            drawn[ui].geometry.key,
                            drawn[ui].geometry.key.level
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked > 3_000 * steps as usize * times.len(),
            "{checked} boundary vertices checked"
        );
        assert!(levels.len() >= 5, "levels {levels:?}");
        if agitate.is_some() {
            println!("{displaced} tiles displaced, {undisplaced} not");
            assert!(
                displaced > 0 && undisplaced > 0,
                "{displaced} tiles displaced, {undisplaced} not"
            );
        }
        beside_skipped
    }

    #[test]
    fn a_still_camera_holds_built_only_what_it_draws_their_ancestors_and_level_0() {
        for height in [1.8e4, 3000.0] {
            let mut s = Surfaces::new();
            let (cam, forward) = low_camera(height);
            settle_compact(&mut s, cam, forward, 11, 0.0);
            let drawn = compact_round(&mut s, cam, forward, 11, 1.0 + BUILT_GRACE_SECONDS);
            // A part is drawn only for a child that has arrived and stays
            // its parent's quarter (beyond the parent's range): nothing
            // is falling back for a missing tile.
            for t in drawn.iter().filter(|t| t.indices != WHOLE_INDICES) {
                let q = t.quarter().expect("a part drawn at rest is a quarter");
                let child = t.geometry.key.children().unwrap()[q];
                assert!(s.summary(&child).is_some(), "{child} has not arrived");
            }
            let drawn = by_key(&drawn);
            let mut parents: BTreeSet<SurfaceKey> = BTreeSet::new();
            for k in drawn.keys() {
                let mut a = k.parent();
                while let Some(p) = a {
                    parents.insert(p);
                    a = p.parent();
                }
            }
            let built = built_keys(&s);
            let mut fallback = 0;
            for k in &built {
                let parent = parents.contains(k) && !drawn.contains_key(k); // an ancestor
                fallback += usize::from(parent && k.level > 0);
                assert!(
                    k.level == 0 || drawn.contains_key(k) || parent,
                    "{k} built at {height} m"
                );
            }
            let bytes: u64 = (s.layers.iter())
                .filter(|(_, l)| l.built())
                .map(|(k, l)| l.bytes(&s.tiles[k]))
                .sum();
            println!(
                "still at {height} m: {} built ({fallback} as fallback ancestors), {} drawn, {bytes} built bytes, {} held",
                built.len(),
                drawn.len(),
                s.held_bytes()
            );
        }
    }

    #[test]
    fn quarter_ranges_split_the_index_list_by_child() {
        let idx = TileGeometry::indices();
        let n = TILE_VERTICES;
        let half = TILE_QUADS / 2;
        let mut whole = Vec::new();
        for q in 0..4 {
            let r = quarter_indices(q);
            let tri = &idx[r.start as usize..r.end as usize];
            whole.extend_from_slice(tri);
            // Exactly the quads of child q's area, each once.
            let (i0, j0) = ((q & 1) * half, (q >> 1) * half);
            let mut quads = BTreeSet::new();
            for t in tri.chunks(6) {
                let first = t[0] as usize;
                let (i, j) = (first % n, first / n);
                assert!((i0..i0 + half).contains(&i) && (j0..j0 + half).contains(&j));
                for &v in t {
                    let (vi, vj) = (v as usize % n, v as usize / n);
                    assert!((i0..=i0 + half).contains(&vi) && (j0..=j0 + half).contains(&vj));
                }
                assert!(quads.insert((i, j)), "quad ({i}, {j}) twice");
            }
            assert_eq!(quads.len(), half * half);
            // The child's own grid covers the same part of the face.
            let parent = SurfaceKey::new(FRAME, 4, 3, 5, 2).unwrap();
            let child = parent.children().unwrap()[q];
            for (ci, pi) in [(0, i0), (TILE_QUADS, i0 + half)] {
                let a = gx_core::surface::face_coord(child.level, child.x, ci as i64);
                let b = gx_core::surface::face_coord(parent.level, parent.x, pi as i64);
                assert!((a - b).abs() < 1e-12);
            }
            for (cj, pj) in [(0, j0), (TILE_QUADS, j0 + half)] {
                let a = gx_core::surface::face_coord(child.level, child.y, cj as i64);
                let b = gx_core::surface::face_coord(parent.level, parent.y, pj as i64);
                assert!((a - b).abs() < 1e-12);
            }
        }
        assert_eq!(whole, idx);
        assert_eq!(quarter_indices(3).end, WHOLE_INDICES.end);
    }

    /// The drawn entries whose area holds the direction `dir`.
    pub(crate) fn drawn_at(drawn: &[TileDrawInfo], dir: [f64; 3]) -> Vec<usize> {
        (0..drawn.len())
            .filter(|&i| locate_drawn(&drawn[i..=i], dir, usize::MAX).is_some())
            .collect()
    }

    #[test]
    fn a_drawn_quarter_meets_its_finer_neighbors_without_a_gap() {
        let (cam, forward) = low_camera(3000.0);
        let mut s = Surfaces::new();
        let first = settle(&mut s, cam, forward, 11);
        // What is drawn: each tile with the part of it drawn.
        let entries = |d: &[TileDrawInfo]| -> BTreeSet<(SurfaceKey, u32, u32)> {
            d.iter()
                .map(|t| (t.geometry.key, t.indices.start, t.indices.end))
                .collect()
        };
        let keys: BTreeSet<SurfaceKey> = (first.iter())
            .filter(|t| t.indices == WHOLE_INDICES)
            .map(|t| t.geometry.key)
            .collect();
        // A tile drawn whole whose three siblings are drawn whole too: its
        // parent is built (the fallback parent), and the tile goes missing.
        let gone = *keys
            .iter()
            .rev()
            .find(|k| {
                k.level > 2
                    && k.parent()
                        .and_then(|p| p.children())
                        .is_some_and(|ch| ch.iter().all(|c| keys.contains(c)))
            })
            .expect("a drawn tile with drawn siblings");
        let parent = gone.parent().unwrap();
        assert!(s.ready(&parent).is_some(), "the fallback parent is built");
        s.tiles.insert(gone, State::Requested);
        let mut drawn = Vec::new();
        s.select_in_frame(
            FRAME,
            cam,
            forward,
            focal_px(720.0, FIELD_OF_VIEW_Y),
            0.9,
            &mut drawn,
        );
        let q = parent
            .children()
            .unwrap()
            .iter()
            .position(|c| *c == gone)
            .unwrap();
        // The parent draws its quarter for the missing tile; everything
        // else is drawn as before.
        let mut want = entries(&first);
        want.remove(&(gone, WHOLE_INDICES.start, WHOLE_INDICES.end));
        let part = quarter_indices(q);
        want.insert((parent, part.start, part.end));
        assert_eq!(entries(&drawn), want);
        // Every point of the quarter's edges and just outside them is
        // drawn by exactly one entry: no gap and no overlap in coverage.
        let half = (TILE_QUADS / 2) as i64;
        let (i0, j0) = ((q & 1) as i64 * half, (q >> 1) as i64 * half);
        let (fnm, fu, fv) = gx_core::surface::face_axes(parent.face);
        let mut checked = 0;
        for t in 0..=half {
            for (vi, vj, di, dj) in [
                (i0 + t, j0, 0.0, -1.0),
                (i0 + t, j0 + half, 0.0, 1.0),
                (i0, j0 + t, -1.0, 0.0),
                (i0 + half, j0 + t, 1.0, 0.0),
            ] {
                for side in [-1.0, 1.0] {
                    let eps = 1e-7 * side;
                    let sc = gx_core::surface::face_coord(parent.level, parent.x, vi) + di * eps;
                    let tc = gx_core::surface::face_coord(parent.level, parent.y, vj) + dj * eps;
                    if sc.abs() >= 1.0 || tc.abs() >= 1.0 {
                        continue;
                    }
                    let dir: [f64; 3] = core::array::from_fn(|k| fnm[k] + sc * fu[k] + tc * fv[k]);
                    let at = drawn_at(&drawn, dir);
                    assert!(at.len() <= 1, "({vi}, {vj}) drawn {} times", at.len());
                    if at.is_empty() {
                        // Outside the drawn region (out of the view).
                        continue;
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 4 * half as usize, "{checked} points checked");
        view_covered(&drawn, cam, forward, RADIUS_Z - 1_000.0);
    }

    /// With a picture's sides, the blocks of the selected tiles that are
    /// outside the picture or below the horizon are not drawn, and every
    /// other block is drawn exactly once, as without the sides.
    #[test]
    fn blocks_outside_the_picture_are_not_drawn() {
        let (cam, forward) = low_camera(3000.0);
        let mut s = Surfaces::new();
        settle(&mut s, cam, forward, 11);
        let focal = focal_px(720.0, FIELD_OF_VIEW_Y);
        let mut all = Vec::new();
        s.select_in_frame(FRAME, cam, forward, focal, 0.9, &mut all);
        // A picture narrower than the cone the tiles were selected in.
        let n = (0..3).map(|k| cam[k] * cam[k]).sum::<f64>().sqrt();
        let up = cam.map(|x| x / n);
        let picture = view_sides(forward, up, 0.5, 0.3);
        let mut cut = Vec::new();
        s.select_in_view(
            FRAME,
            cam,
            forward,
            focal,
            (0.9, [[0.0; 3]; 4], picture),
            &mut cut,
        );
        let occluder = (0..SURFACE_FACES)
            .filter_map(|face| s.ready(&SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap()))
            .map(|g| occluder_radii(g.shape))
            .reduce(|m, r| core::array::from_fn(|k| m[k].min(r[k])))
            .unwrap();
        let block = WHOLE_INDICES.end / (BLOCKS_PER_SIDE * BLOCKS_PER_SIDE) as u32;
        // Every block drawn, with how often.
        let blocks = |d: &[TileDrawInfo]| {
            let mut out: BTreeMap<(SurfaceKey, u32), usize> = BTreeMap::new();
            for t in d {
                assert!(t.indices.start % block == 0 && t.indices.end % block == 0);
                for b in t.indices.start / block..t.indices.end / block {
                    *out.entry((t.geometry.key, b)).or_default() += 1;
                }
            }
            out
        };
        let (all_blocks, cut_blocks) = (blocks(&all), blocks(&cut));
        let by_key = by_key(&all);
        let (mut kept, mut left_out) = (0, 0);
        for (&(key, b), &times) in &all_blocks {
            assert_eq!(times, 1, "block {b} of {key} drawn {times} times");
            let g = &by_key[&key].geometry;
            let bounds = g.block_bounds[b as usize];
            let shows = under(cam, g.drawn_bounds())
                || (in_sides(cam, &picture, bounds) && !below_shape(cam, bounds, occluder));
            assert_eq!(
                cut_blocks.get(&(key, b)).copied().unwrap_or(0),
                usize::from(shows),
                "block {b} of {key}"
            );
            kept += usize::from(shows);
            left_out += usize::from(!shows);
        }
        assert!(cut_blocks.keys().all(|k| all_blocks.contains_key(k)));
        assert!(
            kept > 100 && left_out > 100,
            "{kept} drawn, {left_out} left out"
        );
        let triangles = |d: &[TileDrawInfo]| d.iter().map(TileDrawInfo::triangles).sum::<usize>();
        assert!(triangles(&cut) < triangles(&all));
    }

    #[test]
    fn indices_cover_the_grid() {
        let idx = TileGeometry::indices();
        assert_eq!(idx.len(), TILE_QUADS * TILE_QUADS * 6);
        assert_eq!(*idx.iter().max().unwrap() as usize, VERTEX_COUNT - 1);
    }

    /// The optical depth above the base and each sheet is the sum of the
    /// extinction times the thickness of the sheets above, per band, own
    /// and the parent's; zero above the highest (`rendering.md` section 7
    /// item 10, light below a sheet).
    #[test]
    fn optical_depth_above_sums_the_sheets_above() {
        let key = SurfaceKey::new(FRAME, 2, 3, 1, 4).unwrap();
        let t = tile(key);
        let lower = sheet_tile(key, SheetShape::Level(350.0));
        let mut upper = sheet_tile(key, SheetShape::Level(420.0));
        upper.clarity = vec![[120, 0, 90]; VERTEX_COUNT];
        let sheets = vec![
            (1, Arc::new(Sheet::Tile(Box::new(lower)))),
            (3, Arc::new(Sheet::Tile(Box::new(upper)))),
        ];
        let base = Arc::new(TileGeometry::under_sheets(&t));
        let g = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        let (lo, hi) = (&g.sheets[0], &g.sheets[1]);
        assert_eq!(g.depth_above.len(), VERTEX_COUNT);
        let mut thick = 0;
        for v in 0..VERTEX_COUNT {
            assert_eq!(hi.depth_above[v], [[0.0; 3]; 2]);
            for side in 0..2 {
                for b in 0..3 {
                    let up = hi.extinction[v][b] * hi.thickness[v][side];
                    let down = lo.extinction[v][b] * lo.thickness[v][side];
                    assert_eq!(lo.depth_above[v][side][b], up);
                    assert_eq!(g.depth_above[v][side][b], up + down);
                }
            }
            thick += usize::from(hi.thickness[v][0] > 0.0 && lo.thickness[v][0] > 0.0);
        }
        assert!(thick > 0, "both sheets have thickness somewhere");
        assert_eq!(hi.mirror, sheet::mirror_reflectance(1.21));
        // Without sheets: nothing above.
        let bare = crate::sheet_mesh::with_sheets(
            Arc::new(TileGeometry::new(&t)),
            &[],
            &[],
            &BTreeSet::new(),
        );
        assert!(bare.depth_above.is_empty());
    }

    /// An agitation-carrying copy of `o`: height and length codes, a
    /// direction, and AGITATION_ONLY when `only`.
    fn agitated(
        mut o: OverlayTile,
        height: u8,
        length: u8,
        dir: [i8; 3],
        only: bool,
    ) -> OverlayTile {
        o.agitation = Some(Box::new(overlay::AgitationChannels {
            only,
            height: vec![height; VERTEX_COUNT],
            length: vec![length; VERTEX_COUNT],
            direction: vec![dir; VERTEX_COUNT],
        }));
        o
    }

    /// The drawn geometry of one base (layer 0), one sheet (layer 1), and
    /// `overlays` with `targets`, under `hidden`.
    fn drawn_with(
        sheet: sheet::SheetTile,
        overlays: &[(usize, OverlayTile)],
        targets: &[(usize, usize)],
        hidden: &[usize],
    ) -> (Arc<TileGeometry>, Arc<TileGeometry>) {
        let key = sheet.key;
        let base = Arc::new(TileGeometry::under_sheets(&tile(key)));
        let overlays: Vec<(usize, Arc<OverlayTile>)> = (overlays.iter())
            .map(|(l, o)| (*l, Arc::new(o.clone())))
            .collect();
        let sheets = vec![(1, Arc::new(Sheet::Tile(Box::new(sheet))))];
        let hidden: BTreeSet<usize> = hidden.iter().copied().collect();
        let g = composite_shown(
            &[(0, Arc::clone(&base))],
            &overlays,
            targets,
            &sheets,
            &hidden,
        );
        (base, g.expect("a shown base"))
    }

    /// A version 3 sheet tile keeps albedo steps finer than `1 / 255`
    /// (`matter-format.md` section 13.3): two tiles alike but for made-up
    /// albedo values, none a multiple of 257 and all less than one 8 bit
    /// step apart, mesh that far apart. Read in 8 bits they would be
    /// equal. A version 1 or 2 value `v`, held as `257 v`, draws as
    /// `v / 255` exactly, as before.
    #[test]
    fn sixteen_bit_sheet_albedo_keeps_its_steps() {
        let key = calm_key();
        let v3 = |albedo: [u16; 3]| {
            let mut t = sheet_tile(key, SheetShape::Level(10.0));
            t.albedo = vec![albedo; VERTEX_COUNT];
            let bytes = sheet::encode_v3(&t, gx_core::matter::Compression::None);
            let Ok(Sheet::Tile(t)) = sheet::decode(&key, &bytes) else {
                panic!("a valid version 3 tile");
            };
            *t
        };
        let (a, b): ([u16; 3], [u16; 3]) = ([1000, 2001, 30_003], [1100, 2050, 30_100]);
        assert_eq!(a.map(sheet::albedo_to_u8), b.map(sheet::albedo_to_u8));
        let (_, ga) = drawn_with(v3(a), &[], &[], &[]);
        let (_, gb) = drawn_with(v3(b), &[], &[], &[]);
        for v in [0, VERTEX_COUNT / 2, VERTEX_COUNT - 1] {
            for band in 0..3 {
                let (x, y) = (ga.sheets[0].albedo[v][band], gb.sheets[0].albedo[v][band]);
                assert_eq!(x, f32::from(a[band]) / 65535.0);
                assert_eq!(y, f32::from(b[band]) / 65535.0);
                assert_eq!(
                    y - x,
                    f32::from(b[band]) / 65535.0 - f32::from(a[band]) / 65535.0
                );
                assert!(y > x, "{v} {band}");
            }
        }
        for v in 0..=255u8 {
            assert_eq!(
                sheet::albedo_ratio(sheet::albedo_from_u8(v)),
                f32::from(v) / 255.0
            );
        }
    }

    fn calm_key() -> SurfaceKey {
        SurfaceKey::new(FRAME, 2, 3, 1, 4).unwrap()
    }

    /// A sheet mesh can show only where its highest possible top (stored
    /// top, rhythm bound, agitation bound) is above the base
    /// (`crate::sheet_mesh::can_show`, `rendering.md` section 7 item 9);
    /// one that cannot has no thickness, gives the base no optical depth,
    /// hides nothing, adds nothing to the drawn bounds, and draws no
    /// triangles.
    #[test]
    fn a_sheet_shows_only_where_its_highest_top_is_above_the_base() {
        let key = calm_key();
        let base = TileGeometry::under_sheets(&tile(key));
        let shape = &base.tile_shape;
        let lowest = (shape.heights.iter())
            .chain(&shape.parent_heights)
            .fold(f32::INFINITY, |m, &h| m.min(h));
        let level = |top: f32| sheet_tile(key, SheetShape::Level(top));
        let draw = |g: &Arc<TileGeometry>| TileDrawInfo {
            geometry: Arc::clone(g),
            anchor: Anchor {
                position: [0.0; 3],
                generation: 0,
            },
            morph: [1.0, 2.0],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        };
        let base_triangles = WHOLE_INDICES.len() / 3;

        // Under the base at every vertex, own and parent: not drawn.
        let (_, g) = drawn_with(level(lowest - 5.0), &[], &[], &[]);
        let m = &g.sheets[0];
        assert!(!m.can_show);
        assert!(m.thickness.iter().all(|t| *t == [0.0; 2]));
        assert!(g.depth_above.iter().all(|d| *d == [[0.0; 3]; 2]));
        assert!(!g.base_hidden && !m.hidden_below);
        assert_eq!(g.drawn_bounds(), g.bounds);
        assert_eq!(draw(&g).triangles(), base_triangles);

        // Above the lowest base vertex: drawn, and counted.
        let (_, g) = drawn_with(level(lowest + 0.5), &[], &[], &[]);
        assert!(g.sheets[0].can_show);
        assert_eq!(draw(&g).triangles(), 2 * base_triangles);
        assert_ne!(g.drawn_bounds(), g.bounds);

        // Under the base by less than its rhythms can lift it: drawn. One
        // rhythm of coefficients (3, 4) lifts it by up to 5 m.
        let rhythmic = |top: f32| {
            let mut t = level(top);
            t.rhythm_rates = vec![0.0071];
            let terms = |n: usize| sheet::RhythmTerms {
                cos: vec![3.0; n],
                sin: vec![4.0; n],
            };
            t.rhythm_terms = vec![terms(sheet::RHYTHM_COUNT)];
            t.parent_rhythm_terms = vec![terms(sheet::PARENT_RHYTHM_COUNT)];
            t
        };
        assert!((crate::rhythm::largest_offset(&rhythmic(0.0)) - 5.0).abs() < 1e-6);
        let (_, g) = drawn_with(rhythmic(lowest - 4.0), &[], &[], &[]);
        assert!(g.sheets[0].can_show, "the rhythm lifts it above the base");
        // At some moment the rhythm lifts it above the lowest base vertex.
        let lifted = (0..64).any(|n| {
            let t = 100.0 * f64::from(n);
            let r = &rhythmic(lowest - 4.0);
            let phases = sheet::rhythm_phases(&r.rhythm_rates, t);
            sheet::rhythm_grid(r, &phases).iter().any(|&o| o > 4.0)
        });
        assert!(lifted);
        let (_, g) = drawn_with(rhythmic(lowest - 5.5), &[], &[], &[]);
        assert!(!g.sheets[0].can_show, "beyond its rhythm bound");

        // The same with agitation arriving later: a tile not drawn
        // without it is drawn once an overlay agitates it, and not when
        // that overlay is hidden.
        let o = agitated(
            overlay_tile(key, 255, 10, 200),
            190,
            60,
            [90, -40, 7],
            false,
        );
        let (_, g) = drawn_with(level(lowest - 1.0), &[], &[], &[]);
        assert!(!g.sheets[0].can_show);
        let (_, g) = drawn_with(level(lowest - 1.0), &[(2, o.clone())], &[(2, 1)], &[]);
        let peak = crate::agitation::peak_height(f64::from(g.sheets[0].agitation_peak[0]));
        assert!(peak > 1.0, "agitation bound {peak} m");
        assert!(g.sheets[0].can_show);
        let (_, g) = drawn_with(level(lowest - 1.0), &[(2, o)], &[(2, 1)], &[2]);
        assert!(!g.sheets[0].can_show);

        // Not present anywhere: not drawn, however high.
        let mut absent = level(lowest + 100.0);
        absent.presence = vec![0; VERTEX_COUNT];
        absent.parent_presence = vec![0; overlay::PARENT_COUNT];
        let (_, g) = drawn_with(absent, &[], &[], &[]);
        assert!(!g.sheets[0].can_show);
    }

    /// A targeted overlay changes its sheet's material and not the
    /// base's; an untargeted one changes only the base's; hiding the
    /// overlay restores the calm sheet (`rendering.md` section 7 item 13).
    #[test]
    fn a_targeted_overlay_changes_its_sheet_and_not_the_base() {
        let key = calm_key();
        let level = || sheet_tile(key, SheetShape::Level(350.0));
        let o = overlay_tile(key, 200, 240, 90);
        let (base, calm) = drawn_with(level(), &[], &[], &[]);
        let own = &calm.sheets[0];
        let (_, on_sheet) = drawn_with(level(), &[(2, o.clone())], &[(2, 1)], &[]);
        assert_eq!(on_sheet.albedo, base.albedo);
        assert_eq!(on_sheet.roughness, base.roughness);
        let m = &on_sheet.sheets[0];
        let mut changed = 0;
        for v in 0..VERTEX_COUNT {
            let (a, r) = overlay::composite(own.albedo[v], own.roughness[v], &[o.sample(v)]);
            assert_eq!((m.albedo[v], m.roughness[v]), (a, r));
            changed += usize::from(m.albedo[v] != own.albedo[v]);
        }
        assert!(changed > 0);
        assert!(m.agitation.is_empty(), "no overlay carries agitation");
        // The same overlay without a target: the base only.
        let (_, on_base) = drawn_with(level(), &[(2, o.clone())], &[], &[]);
        assert_eq!(on_base.sheets[0].albedo, own.albedo);
        assert_eq!(on_base.sheets[0].roughness, own.roughness);
        assert_eq!(on_base.albedo, composite_tile(&base, &[&o]).albedo);
        // Hidden: the calm sheet again.
        let (_, hidden) = drawn_with(level(), &[(2, o)], &[(2, 1)], &[2]);
        assert_eq!(hidden.sheets[0].as_ref(), own.as_ref());
    }

    /// Two overlays on one sheet composite in layer order; an
    /// AGITATION_ONLY overlay leaves the material alone and gives
    /// agitation (`rendering.md` section 7 item 13).
    #[test]
    fn overlays_on_a_sheet_composite_in_order_and_agitation_only_leaves_the_material() {
        let key = calm_key();
        let level = || sheet_tile(key, SheetShape::Level(350.0));
        let (first, second) = (
            overlay_tile(key, 255, 10, 200),
            overlay_tile(key, 128, 250, 30),
        );
        let (_, calm) = drawn_with(level(), &[], &[], &[]);
        let own = &calm.sheets[0];
        let both = [(2, first.clone()), (3, second.clone())];
        let (_, g) = drawn_with(level(), &both, &[(2, 1), (3, 1)], &[]);
        let m = &g.sheets[0];
        for v in 0..VERTEX_COUNT {
            let want = overlay::composite(
                own.albedo[v],
                own.roughness[v],
                &[first.sample(v), second.sample(v)],
            );
            assert_eq!((m.albedo[v], m.roughness[v]), want);
        }
        let v = 3 * TILE_VERTICES + 5;
        let swapped = overlay::composite(
            own.albedo[v],
            own.roughness[v],
            &[second.sample(v), first.sample(v)],
        );
        assert_ne!((m.albedo[v], m.roughness[v]), swapped, "order matters");
        // AGITATION_ONLY: material untouched, agitation given.
        let only = agitated(overlay_tile(key, 255, 10, 200), 180, 75, [100, 0, 0], true);
        let (_, g) = drawn_with(level(), &[(2, only)], &[(2, 1)], &[]);
        let m = &g.sheets[0];
        assert_eq!((&m.albedo, &m.roughness), (&own.albedo, &own.roughness));
        assert_eq!(m.agitation.len(), VERTEX_COUNT);
        let want_h = overlay::agitation_height(180);
        assert_eq!(m.agitation[v].height, want_h);
        assert_eq!(m.agitation[v].length, overlay::agitation_length(75));
        assert!(m.mirror_roughness(v) > m.roughness[v]);
        // The first row is not covered: no agitation there.
        assert_eq!(m.agitation[1].height, 0.0);
        assert_eq!(m.mirror_roughness(1), m.roughness[1]);
    }

    /// Agitation composites by `gx_core::overlay::composite_agitation`,
    /// its direction is the part along the top, normalized; a solid sheet
    /// and an overlay without a target ignore it.
    #[test]
    fn agitation_acts_on_fluid_sheets_only() {
        let key = calm_key();
        let a = agitated(
            overlay_tile(key, 255, 10, 200),
            190,
            60,
            [90, -40, 7],
            false,
        );
        let b = agitated(overlay_tile(key, 100, 10, 200), 210, 80, [0, 0, 0], false);
        let level = || sheet_tile(key, SheetShape::Level(350.0));
        let (_, g) = drawn_with(
            level(),
            &[(2, a.clone()), (3, b.clone())],
            &[(2, 1), (3, 1)],
            &[],
        );
        let m = &g.sheets[0];
        for v in [TILE_VERTICES + 1, 40 * TILE_VERTICES + 33] {
            let want =
                overlay::composite_agitation(&[a.agitation_sample(v), b.agitation_sample(v)]);
            let got = m.agitation[v];
            assert_eq!((got.height, got.length), (want.height, want.length));
            // The last overlay with coverage gives a zero direction.
            assert_eq!(got.direction, [0.0; 3]);
        }
        let (_, g) = drawn_with(level(), &[(2, a.clone())], &[(2, 1)], &[]);
        let m = &g.sheets[0];
        let v = 40 * TILE_VERTICES + 33;
        let (d, n) = (m.agitation[v].direction, m.normals[v]);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "{len}");
        assert!((d[0] * n[0] + d[1] * n[1] + d[2] * n[2]).abs() < 1e-5);
        // A direction along the normal has no part along the top.
        let normal: [i8; 3] = n.map(|x| (x * 100.0).round() as i8);
        let up = agitated(overlay_tile(key, 255, 10, 200), 190, 60, normal, false);
        let (_, g) = drawn_with(level(), &[(2, up)], &[(2, 1)], &[]);
        let along = g.sheets[0].agitation[v].direction;
        let small = along == [0.0; 3] || {
            // The rounded normal keeps a sliver along the top: still a
            // unit vector then, as any other direction.
            (along.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5
        };
        assert!(small);
        // Solid: no agitation, the mirror roughness is the top's.
        let (_, g) = drawn_with(
            sheet_tile(key, SheetShape::Hole(350.0)),
            &[(2, a.clone())],
            &[(2, 1)],
            &[],
        );
        let m = &g.sheets[0];
        assert!(m.agitation.is_empty());
        assert!((0..VERTEX_COUNT).all(|v| m.mirror_roughness(v) == m.roughness[v]));
        // Untargeted: nothing on the sheet.
        let (_, g) = drawn_with(level(), &[(2, a)], &[], &[]);
        assert!(g.sheets[0].agitation.is_empty());
    }

    /// Agitation changes neither the presence, the thickness, nor the
    /// stored top of a sheet mesh (`rendering.md` section 7 item 13): the
    /// pattern moves the top only in `vs_sheet` and the reference
    /// (`crate::agitation::moved`), and over a tile many times its length
    /// those moves average to nothing, so the mean top stays where it was.
    /// The roughness widens only by the share of the bands not displaced.
    #[test]
    fn agitation_leaves_presence_and_the_mean_top() {
        let key = calm_key();
        let a = agitated(
            overlay_tile(key, 255, 10, 200),
            190,
            60,
            [90, -40, 7],
            false,
        );
        let level = || sheet_tile(key, SheetShape::Level(350.0));
        let (_, calm) = drawn_with(level(), &[], &[], &[]);
        let (_, stirred) = drawn_with(level(), &[(2, a)], &[(2, 1)], &[]);
        let (c, m) = (&calm.sheets[0], &stirred.sheets[0]);
        assert!(!m.agitation.is_empty() && c.agitation.is_empty());
        assert_eq!(c.presence, m.presence);
        assert_eq!(c.thickness, m.thickness);
        assert_eq!(c.positions, m.positions);
        assert_eq!(c.targets, m.targets);
        assert_eq!(c.normals, m.normals);
        // The mean move over a tile of level 14 (quads of about 6 m),
        // agitated with bands displaced, at several times.
        let level = 14;
        let side = 1u32 << level;
        let key = SurfaceKey::new(FRAME, 4, level, side / 3, side / 5).unwrap();
        // Above the base everywhere, so drawn.
        let (_, g) = drawn_with(sheet_tile(key, SheetShape::Level(400.0)), &[], &[], &[]);
        let mut m = (*g.sheets[0]).clone();
        let h = 0.7;
        m.agitation = vec![
            overlay::Agitation {
                height: h,
                length: 50.0,
                direction: [0.0, 1.0, 0.0],
            };
            m.positions.len()
        ];
        m.agitation_peak = [h, 50.0];
        assert!(m.displaces());
        let (ra, rc) = (RADIUS_XY, RADIUS_Z);
        for t in [0.0, 17.25, 4.0e6 + 0.5] {
            let (mut sum, mut sq) = (0.0, 0.0);
            for v in 0..m.positions.len() {
                let [p, _] = crate::agitation::moved(&m, v, t, 7.3, ra, rc);
                let up = crate::rhythm::up(m.positions[v], ra, rc);
                let d: f64 = (0..3).map(|k| (p[k] - m.positions[v][k]) * up[k]).sum();
                sum += d;
                sq += d * d;
            }
            let n = m.positions.len() as f64;
            let (mean, rms) = (sum / n, (sq / n).sqrt());
            assert!(rms > 0.1 * f64::from(h), "the top moves: rms {rms}");
            assert!(mean.abs() < 0.1 * f64::from(h), "mean move {mean} at {t}");
        }
        // The roughness widens by the bands the quads cannot carry only.
        let g = m.agitation[0];
        let fine = crate::agitation::undisplaced_height(
            f64::from(g.height),
            f64::from(g.length),
            m.displaced_from[0],
        );
        assert!(fine < f64::from(h));
        let want = crate::sheet_mesh::mirror_roughness(
            m.roughness[0],
            &overlay::Agitation {
                height: fine as f32,
                ..g
            },
        );
        assert_eq!(m.mirror_roughness(0), want);
        assert!(want < crate::sheet_mesh::mirror_roughness(m.roughness[0], &g));
    }

    /// The mirror roughness: `alpha' = min(1, sqrt(alpha^2 + (q h / L)^2))`
    /// with `alpha = r^2` and `q = 2 pi` (`crate::sheet_mesh::SLOPE_TO_ALPHA`).
    #[test]
    fn mirror_roughness_grows_by_the_pattern_slope() {
        use crate::sheet_mesh::{mirror_roughness, SLOPE_TO_ALPHA};
        let g = |height: f32, length: f32| overlay::Agitation {
            height,
            length,
            direction: [0.0; 3],
        };
        assert_eq!(SLOPE_TO_ALPHA, 2.0 * std::f32::consts::PI);
        assert_eq!(mirror_roughness(0.3, &g(0.0, 5.0)), 0.3);
        assert_eq!(mirror_roughness(0.3, &overlay::Agitation::NONE), 0.3);
        // A calm mirror: alpha is the pattern's slope.
        let r = mirror_roughness(0.0, &g(0.1, 20.0));
        assert!((r * r - SLOPE_TO_ALPHA * 0.1 / 20.0).abs() < 1e-6);
        // Quadrature in alpha.
        let r = mirror_roughness(0.5, &g(0.2, 10.0));
        let want = (0.0625f32 + (SLOPE_TO_ALPHA * 0.02).powi(2)).sqrt().sqrt();
        assert!((r - want).abs() < 1e-6);
        assert_eq!(mirror_roughness(0.2, &g(5.0, 1.0)), 1.0);
    }
}

/// The far view and light (`rendering.md` section 7 item 15): the mean
/// albedo a frame's level-0 tiles show, on synthetic tiles.
#[cfg(test)]
pub(crate) mod far_albedo_tests {
    use super::tests::{sheet_tile, SheetShape};
    use super::*;
    use gx_core::surface::{HEIGHT_SIDE, PARENT_SIDE};

    /// The frame of these tiles: an id no other fixture uses.
    pub(crate) const FRAME: u64 = 67;

    /// The radius of the made-up ball the tiles lie on, meters.
    const RADIUS: f64 = 2_345_000.0;

    /// The base layer, an overlay layer, and a sheet layer.
    pub(crate) const BASE: usize = 0;
    pub(crate) const PAINT: usize = 1;
    pub(crate) const SHEET: usize = 2;

    /// The dark base's albedo code, the bright overlay's, and the bright
    /// sheet's: made-up values.
    pub(crate) const DARK: u8 = 20;
    pub(crate) const BRIGHT: u8 = 230;
    pub(crate) const SHEET_BRIGHT: [u8; 3] = [250, 200, 150];

    fn root(face: u8) -> SurfaceKey {
        SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap()
    }

    /// A level-0 tile of a ball, height 0 everywhere, albedo [`DARK`]: the
    /// six faces are congruent, so each holds a sixth of the area.
    fn flat_tile(key: SurfaceKey) -> SurfaceTile {
        SurfaceTile {
            key,
            radius_xy: RADIUS,
            radius_z: RADIUS,
            height_floor: -10.0,
            heights: vec![0.0; HEIGHT_SIDE * HEIGHT_SIDE],
            parent_heights: vec![0.0; PARENT_SIDE * PARENT_SIDE],
            albedo: vec![[DARK; 3]; VERTEX_COUNT],
            roughness: vec![100; VERTEX_COUNT],
            temperature: vec![290.0; VERTEX_COUNT],
        }
    }

    /// An overlay covering the whole tile with albedo [`BRIGHT`].
    fn paint(key: SurfaceKey) -> OverlayTile {
        OverlayTile {
            key,
            coverage: vec![255; VERTEX_COUNT],
            albedo: vec![[BRIGHT; 3]; VERTEX_COUNT],
            roughness: vec![40; VERTEX_COUNT],
            parent_coverage: vec![255; overlay::PARENT_COUNT],
            parent_albedo: vec![[BRIGHT; 3]; overlay::PARENT_COUNT],
            parent_roughness: vec![40; overlay::PARENT_COUNT],
            agitation: None,
        }
    }

    /// A sheet 10 m thick over the whole tile, albedo [`SHEET_BRIGHT`],
    /// clarity `clarity` in every band, present where `present(i, j)`.
    pub(crate) fn level_sheet(
        key: SurfaceKey,
        clarity: u8,
        present: impl Fn(usize, usize) -> bool,
    ) -> sheet::SheetTile {
        let mut t = sheet_tile(key, SheetShape::Level(10.0));
        t.albedo = vec![SHEET_BRIGHT.map(sheet::albedo_from_u8); VERTEX_COUNT];
        t.clarity = vec![[clarity; 3]; VERTEX_COUNT];
        t.presence = (0..VERTEX_COUNT)
            .map(|v| {
                if present(v % TILE_VERTICES, v / TILE_VERTICES) {
                    255
                } else {
                    0
                }
            })
            .collect();
        t
    }

    /// The six level-0 tiles of [`FRAME`] arrived, face `f` with the
    /// overlay where `painted(f)` and the sheet `sheet(f)`.
    pub(crate) fn frame_surfaces(
        s: &mut Surfaces,
        painted: impl Fn(u8) -> bool,
        sheet: impl Fn(SurfaceKey) -> Sheet,
    ) {
        for face in 0..SURFACE_FACES {
            let key = root(face);
            let d = DecodedTile {
                bases: vec![(BASE, Arc::new(TileGeometry::under_sheets(&flat_tile(key))))],
                overlays: if painted(face) {
                    vec![(PAINT, Arc::new(paint(key)))]
                } else {
                    Vec::new()
                },
                sheets: vec![(SHEET, Arc::new(sheet(key)))],
                ..DecodedTile::default()
            };
            s.complete_layers(key, Ok(d), false);
        }
        // The sheet meshes are built off the frame thread.
        s.build_now();
    }

    /// The dark base, the bright overlay over half of it (faces 0 to 2),
    /// and a bright opaque sheet over a quarter: face 3 and the half of
    /// face 4 with `i < 32`.
    pub(crate) fn half_and_quarter(s: &mut Surfaces) {
        frame_surfaces(
            s,
            |f| f < 3,
            |key| match key.face {
                3 => Sheet::Tile(Box::new(level_sheet(key, 255, |_, _| true))),
                4 => Sheet::Tile(Box::new(level_sheet(key, 255, |i, _| i < 32))),
                _ => Sheet::Empty(key),
            },
        );
    }

    /// What [`half_and_quarter`] shows: a quarter dark, a half the
    /// overlay, a quarter the sheet, per band. Half of the area of face
    /// 4's middle column `i = 32` is in that quarter, but the column is not
    /// under the sheet, so the mean is this within [`COLUMN`].
    pub(crate) fn half_and_quarter_mean() -> [f64; 3] {
        let u = |c: u8| f64::from(c) / 255.0;
        std::array::from_fn(|b| 0.25 * u(DARK) + 0.5 * u(BRIGHT) + 0.25 * u(SHEET_BRIGHT[b]))
    }

    /// How far [`half_and_quarter`]'s mean may be from
    /// [`half_and_quarter_mean`]: half of a face's middle column (about 2
    /// percent of a face, [`vertex_areas_cover_the_tile`]) times the whole
    /// albedo range.
    pub(crate) const COLUMN: f64 = 0.5 * 0.025 / 6.0;

    #[test]
    fn the_mean_follows_overlays_and_sheets_and_hiding_returns_the_base() {
        let mut s = Surfaces::new();
        assert_eq!(s.far_albedo(FRAME), None, "nothing has arrived");
        half_and_quarter(&mut s);
        let mean = s.far_albedo(FRAME).expect("every level-0 tile arrived");
        let want = half_and_quarter_mean();
        for b in 0..3 {
            assert!((mean[b] - want[b]).abs() < COLUMN, "{mean:?} {want:?}");
        }
        // The bands differ as the sheet's do.
        assert!(mean[0] > mean[1] && mean[1] > mean[2], "{mean:?}");
        // A look-up while nothing changes.
        assert_eq!(s.far_albedo(FRAME), Some(mean));
        // Hiding the overlay and the sheet returns the base's mean.
        s.set_hidden_layers([PAINT, SHEET].into());
        let base = s.far_albedo(FRAME).unwrap();
        for b in base {
            assert!((b - f64::from(DARK) / 255.0).abs() < 1e-6, "{base:?}");
        }
        // Showing them again gives the mean back, once the sheet meshes
        // are built off the frame thread.
        s.set_hidden_layers(BTreeSet::new());
        s.build_now();
        assert_eq!(s.far_albedo(FRAME), Some(mean));
        // Hiding the base too leaves nothing drawn: the cell stands in.
        s.set_hidden_layers([BASE].into());
        assert_eq!(s.far_albedo(FRAME), None);
    }

    #[test]
    fn a_see_through_sheet_gives_the_formula() {
        // Clarity 100 over 10 m: `T = exp(-k 10)`, `k = 10^(-60 / 32)`,
        // so `T` is about 0.875 and the base shows through.
        let mut s = Surfaces::new();
        frame_surfaces(
            &mut s,
            |_| false,
            |key| Sheet::Tile(Box::new(level_sheet(key, 100, |_, _| true))),
        );
        let mean = s.far_albedo(FRAME).unwrap();
        let t = f64::from(sheet::transmittance(sheet::extinction(100), 10.0));
        assert!(t > 0.1 && t < 0.99, "{t}");
        for b in 0..3 {
            let a = f64::from(SHEET_BRIGHT[b]) / 255.0;
            let want = (1.0 - t) * a + t * f64::from(DARK) / 255.0;
            assert!((mean[b] - want).abs() < 1e-5, "{b}: {} {want}", mean[b]);
        }
    }

    #[test]
    fn the_mean_waits_for_every_level_0_tile_and_its_layers() {
        let mut s = Surfaces::new();
        for face in 0..SURFACE_FACES - 1 {
            let key = root(face);
            let d = DecodedTile {
                bases: vec![(BASE, Arc::new(TileGeometry::new(&flat_tile(key))))],
                ..DecodedTile::default()
            };
            s.complete_layers(key, Ok(d), false);
        }
        assert_eq!(s.far_albedo(FRAME), None, "five of six");
        // The sixth arrives with its sheet still to come.
        let key = root(SURFACE_FACES - 1);
        let d = DecodedTile {
            bases: vec![(BASE, Arc::new(TileGeometry::new(&flat_tile(key))))],
            ..DecodedTile::default()
        }
        .waiting_on(vec![SHEET]);
        s.complete_layers(key, Ok(d), true);
        assert_eq!(s.far_albedo(FRAME), None, "a sheet still to come");
        let d = DecodedTile {
            bases: vec![(BASE, Arc::new(TileGeometry::new(&flat_tile(key))))],
            sheets: vec![(SHEET, Arc::new(Sheet::Empty(key)))],
            ..DecodedTile::default()
        };
        s.complete_layers(key, Ok(d), false);
        let mean = s.far_albedo(FRAME).unwrap();
        for b in mean {
            assert!((b - f64::from(DARK) / 255.0).abs() < 1e-6, "{mean:?}");
        }
    }

    #[test]
    fn vertex_areas_cover_the_tile() {
        // The areas of the six faces of a ball add up to the ball's
        // surface, short only by the flat quads' chords.
        let total: f64 = (0..SURFACE_FACES)
            .map(|f| {
                let g = TileGeometry::new(&flat_tile(root(f)));
                vertex_areas(&g.positions).iter().sum::<f64>()
            })
            .sum();
        // Each face's middle column holds under 2.5 percent of the face
        // ([`COLUMN`]), and the halves beside it are equal.
        let g = TileGeometry::new(&flat_tile(root(4)));
        let a = vertex_areas(&g.positions);
        let face: f64 = a.iter().sum();
        let part = |f: &dyn Fn(usize) -> bool| -> f64 {
            (0..VERTEX_COUNT)
                .filter(|&v| f(v % TILE_VERTICES))
                .map(|v| a[v])
                .sum()
        };
        let (low, middle, high) = (part(&|i| i < 32), part(&|i| i == 32), part(&|i| i > 32));
        assert!(middle < 0.025 * face, "{middle} {face}");
        assert!((low - high).abs() < 1e-9 * face, "{low} {high}");
        let ball = 4.0 * std::f64::consts::PI * RADIUS * RADIUS;
        assert!(total < ball && total > 0.999 * ball, "{total} {ball}");
    }
}
