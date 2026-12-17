//! The queries of the renderer API: `docs/api.md` section 6
//! (`surfaceHeight`, `sheetTop`, `raycast`, `project`).
//!
//! A [`Picture`] holds what one tick drew: the surface tiles with their
//! morph distances and sheet meshes (with the rhythms' offsets at the
//! moment drawn), the cell meshes, the build's layer ids, and where each
//! of their frames is relative to the camera. The queries run on the CPU against it, in `f64`
//! frame coordinates, with no GPU readback and no fetch. A tile vertex is
//! placed as `vs_tile` in `shaders/surface.wgsl` places it: moved from its
//! position toward its parent level's by the camera distance through the
//! tile's morph range, so every answer matches the picture. A sheet
//! vertex is placed as `vs_sheet` places it: moved by its rhythms' offsets
//! along the reference ellipsoid's normal (`crate::rhythm::displaced`),
//! then morphed the same way, with its presence and thickness morphed
//! alongside (`rendering.md` section 7 items 9 and 12). Agitation is left
//! out: it never moves the mean top (item 13).

use crate::camera::Camera;
use crate::extract::SurfaceMesh;
pub use crate::gas::{ellipsoid_height, ellipsoid_normal};
use crate::tiles::TileDrawInfo;
use crate::world::DrawList;
use gx_core::frames::FrameSystem;
use gx_core::sheet::State;
use gx_core::surface::TILE_QUADS;
use gx_core::units::Vec3;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Relative tolerance on distance below which a point counts as on the
/// nearest drawn thing rather than behind it ([`Picture::project`]).
pub const OCCLUSION_TOLERANCE: f64 = 1e-5;

/// What was drawn where: a `raycast` hit (`docs/api.md` section 6).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HitKind {
    /// A surface tile.
    Surface,
    /// A cell mesh.
    Cells,
    /// The top of a drawn sheet, whatever its clarity.
    Sheet,
}

/// A `raycast` result.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// The frame of the tile or mesh hit.
    pub frame_id: u64,
    /// The point hit, frame axes, meters from the frame origin.
    pub position: [f64; 3],
    /// Meters from the camera.
    pub distance: f64,
    /// A surface tile, a cell mesh, or a sheet.
    pub kind: HitKind,
    /// The sheet layer's id for [`HitKind::Sheet`], `None` otherwise.
    pub layer: Option<String>,
}

/// A `surfaceHeight` result.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SurfaceHeight {
    /// Height of the drawn surface above the reference ellipsoid, meters,
    /// along the ellipsoid's normal.
    pub height: f64,
    /// The level of the tile the height came from.
    pub level: u8,
    /// A finer tile there is still on its way.
    pub finer: bool,
}

/// A `sheetTop` result.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetTop {
    /// Height of the sheet's top above the reference ellipsoid, meters,
    /// along the ellipsoid's normal, at the moment drawn: rhythms and the
    /// morph included, agitation not.
    pub height: f64,
    /// The sheet's thickness there, meters, as drawn.
    pub thickness: f64,
    /// The sheet tile's state.
    pub state: State,
    /// The level of the tile the top came from.
    pub level: u8,
    /// A finer tile there is still on its way.
    pub finer: bool,
}

/// A `project` result.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Projected {
    /// Pixels from the left edge.
    pub x: f64,
    /// Pixels from the top edge.
    pub y: f64,
    /// Meters in front of the camera along its view axis.
    pub depth: f64,
}

/// Where a frame is for the camera at the tick drawn.
#[derive(Copy, Clone, Debug, PartialEq)]
struct Placement {
    /// The frame origin relative to the camera, root axes, meters.
    origin: [f64; 3],
    /// Columns of the rotation from frame axes into root axes.
    rotation: [[f64; 3]; 3],
}

impl Placement {
    /// A point in frame axes, relative to the camera in root axes.
    fn to_root(self, p: [f64; 3]) -> [f64; 3] {
        let r = &self.rotation;
        std::array::from_fn(|a| self.origin[a] + r[0][a] * p[0] + r[1][a] * p[1] + r[2][a] * p[2])
    }

    /// A direction in root axes, into frame axes.
    fn dir_to_frame(&self, d: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|c| dot(self.rotation[c], d))
    }

    /// A camera-relative point in root axes, into frame coordinates.
    fn point_to_frame(&self, p: [f64; 3]) -> [f64; 3] {
        self.dir_to_frame(sub(p, self.origin))
    }
}

/// What one tick drew, for the queries.
#[derive(Clone, Debug, Default)]
pub struct Picture {
    tiles: Vec<TileDrawInfo>,
    meshes: Vec<Arc<SurfaceMesh>>,
    frames: BTreeMap<u64, Placement>,
    /// Rows of the rotation from root axes into camera axes.
    view: [[f64; 3]; 3],
    fov_y: f64,
    size: (u32, u32),
    /// Tiles whose finer tiles the selection wants and has not drawn.
    coarse: Vec<gx_core::key::SurfaceKey>,
    /// The build's layer ids, by layer index.
    layers: Vec<String>,
}

/// Where a ray meets a drawn grid: the ray parameter, the triangle's
/// vertices, and their weights at the point.
#[derive(Copy, Clone, Debug)]
struct GridHit {
    t: f64,
    v: [usize; 3],
    w: [f64; 3],
}

impl GridHit {
    /// A per-vertex value interpolated at the point, as the rasterizer
    /// interpolates it.
    fn mix(&self, f: impl Fn(usize) -> f64) -> f64 {
        self.w[0] * f(self.v[0]) + self.w[1] * f(self.v[1]) + self.w[2] * f(self.v[2])
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn v3(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// Möller and Trumbore: the ray parameter where `o + t d` meets the
/// triangle, both sides.
fn ray_triangle(o: [f64; 3], d: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<f64> {
    ray_triangle_uv(o, d, a, b, c).map(|(t, _, _)| t)
}

/// [`ray_triangle`] with the weights `u` of `b` and `v` of `c` at the
/// point.
fn ray_triangle_uv(
    o: [f64; 3],
    d: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Option<(f64, f64, f64)> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    // A small allowance so a ray through a shared edge or vertex hits.
    const EDGE: f64 = 1e-9;
    if !(-EDGE..=1.0 + EDGE).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < -EDGE || u + v > 1.0 + EDGE {
        return None;
    }
    Some((dot(e2, q) * inv, u, v))
}

/// The ray parameters where `o + t d` is inside the box, if any.
fn ray_box(o: [f64; 3], d: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
    for a in 0..3 {
        if d[a] == 0.0 {
            if o[a] < lo[a] || o[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (x, y) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        t0 = t0.max(x.min(y));
        t1 = t1.min(x.max(y));
    }
    // A little slack: the box is exact, the test is not.
    let slack = 1e-9 * (t0.abs().max(t1.abs()) + 1.0);
    (t0 <= t1 + slack).then_some((t0 - slack, t1 + slack))
}

/// The drawn position of tile vertex `n`: `vs_tile`'s morph by the camera
/// distance `|p - camera|` through the tile's morph range.
pub fn morphed_vertex(tile: &TileDrawInfo, n: usize, camera: [f64; 3]) -> [f64; 3] {
    let g = &tile.geometry;
    let (p, q) = (g.positions[n], g.targets[n]);
    let k = morph_factor(tile, p, camera);
    std::array::from_fn(|a| p[a] + (q[a] - p[a]) * k)
}

/// How far a vertex at `p` has moved toward its parent level's position:
/// 0 to 1 by the camera distance through the tile's morph range.
fn morph_factor(tile: &TileDrawInfo, p: [f64; 3], camera: [f64; 3]) -> f64 {
    let [m0, m1] = tile.morph.map(f64::from);
    if !m0.is_finite() {
        return 0.0;
    }
    let d = length(sub(p, camera));
    ((d - m0) / (m1 - m0).max(1e-6)).clamp(0.0, 1.0)
}

/// A sheet vertex as `vs_sheet` draws it (module docs).
#[derive(Copy, Clone, Debug)]
struct SheetVertex {
    /// Position, frame coordinates.
    p: [f64; 3],
    /// Presence, 0 to 1: drawn where at least one half.
    presence: f64,
    /// Thickness, meters.
    thickness: f64,
}

/// Vertex `v` of sheet mesh `n` of `tile` as drawn, with `camera` the
/// camera in frame coordinates for the morph.
fn sheet_vertex(tile: &TileDrawInfo, n: usize, v: usize, camera: [f64; 3]) -> SheetVertex {
    let m = &tile.geometry.sheets[n];
    let s = tile.geometry.shape;
    let (p, q, own, parent) = match tile.rhythms.get(n).and_then(Option::as_ref) {
        Some(g) => {
            let [p, q] = crate::rhythm::displaced(m, g, v, s.radius_xy, s.radius_z);
            let (own, parent) = crate::rhythm::offsets_at(g, v);
            (p, q, own, parent)
        }
        None => (m.positions[v], m.targets[v], 0.0, 0.0),
    };
    let k = morph_factor(tile, p, camera);
    let [t0, t1] = m.thickness[v];
    // Less the moves of what is below, where the mesh lies on a moving
    // sheet (`vs_sheet`).
    let (below_own, below_parent) = crate::rhythm::below_offsets_at(tile, n, v);
    let (own, parent) = (own - below_own, parent - below_parent);
    // Signed (`SheetMesh::thickness`): 0 marks a vertex without the
    // sheet, which no move gives a thickness.
    let moved = |t: f32, o: f32| f64::from(if t != 0.0 { t + o } else { t });
    let [p0, p1] = m.presence[v].map(f64::from);
    SheetVertex {
        p: std::array::from_fn(|a| p[a] + (q[a] - p[a]) * k),
        presence: p0 + (p1 - p0) * k,
        thickness: moved(t0, own) + (moved(t1, parent) - moved(t0, own)) * k,
    }
}

/// The most a rhythm moves sheet mesh `n` of `tile` at the moment drawn,
/// meters: the slack its boxes need.
fn rhythm_reach(tile: &TileDrawInfo, n: usize) -> f64 {
    match tile.rhythms.get(n).and_then(Option::as_ref) {
        Some(g) => {
            (g.own.iter().chain(g.parent.iter())).fold(0.0f64, |r, &x| r.max(f64::from(x).abs()))
        }
        None => 0.0,
    }
}

/// Every ray parameter where `o + t d` (frame coordinates) meets the drawn
/// tile, with `camera` the camera in the same coordinates for the morph.
fn tile_hits(tile: &TileDrawInfo, o: [f64; 3], d: [f64; 3], camera: [f64; 3], out: &mut Vec<f64>) {
    let g = &tile.geometry;
    let mut hits = Vec::new();
    grid_hits(
        tile,
        g.bounds,
        &|n| [g.positions[n], g.targets[n]],
        0.0,
        &|n| morphed_vertex(tile, n, camera),
        o,
        d,
        &mut hits,
    );
    out.extend(hits.iter().map(|h| h.t));
}

/// Every hit of `o + t d` (frame coordinates) on sheet mesh `n` of the
/// drawn tile, wherever the top is drawn, present or not.
fn sheet_hits(
    tile: &TileDrawInfo,
    n: usize,
    o: [f64; 3],
    d: [f64; 3],
    camera: [f64; 3],
    out: &mut Vec<GridHit>,
) {
    let m = &tile.geometry.sheets[n];
    // A mesh that cannot show holds no vertices and lies nowhere above
    // what is below it (`crate::sheet_mesh::can_show`): never hit.
    if !m.can_show {
        return;
    }
    grid_hits(
        tile,
        m.bounds,
        &|v| [m.positions[v], m.targets[v]],
        rhythm_reach(tile, n),
        &|v| sheet_vertex(tile, n, v, camera).p,
        o,
        d,
        out,
    );
}

/// Every hit of `o + t d` on the quads `tile` draws of a grid whose vertex
/// `n` is drawn at `at(n)`; `bounds` holds every vertex's own and parent
/// position `ends(n)`, and no vertex is drawn farther than `slack` from
/// the box of those two.
#[allow(clippy::too_many_arguments)]
fn grid_hits(
    tile: &TileDrawInfo,
    bounds: ([f64; 3], [f64; 3]),
    ends: &dyn Fn(usize) -> [[f64; 3]; 2],
    slack: f64,
    at: &dyn Fn(usize) -> [f64; 3],
    o: [f64; 3],
    d: [f64; 3],
    out: &mut Vec<GridHit>,
) {
    let widen = |(lo, hi): ([f64; 3], [f64; 3])| (lo.map(|x| x - slack), hi.map(|x| x + slack));
    let (blo, bhi) = widen(bounds);
    if ray_box(o, d, blo, bhi).is_none() {
        return;
    }
    let side = TILE_QUADS + 1;
    // The quads drawn: the whole grid, or one quarter's.
    let (qi, qj) = tile.quads();
    // Blocks of 8 x 8 quads, each tested against the box of its positions
    // and targets first.
    const BLOCK: usize = 8;
    // A drawn part may be smaller than a block: no block reaches past it.
    let (iend, jend) = (qi.end, qj.end);
    for bj in qj.step_by(BLOCK) {
        for bi in qi.clone().step_by(BLOCK) {
            let (bie, bje) = ((bi + BLOCK).min(iend), (bj + BLOCK).min(jend));
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for j in bj..=bje {
                for i in bi..=bie {
                    for v in ends(i + side * j) {
                        for a in 0..3 {
                            lo[a] = lo[a].min(v[a]);
                            hi[a] = hi[a].max(v[a]);
                        }
                    }
                }
            }
            let (lo, hi) = widen((lo, hi));
            if ray_box(o, d, lo, hi).is_none() {
                continue;
            }
            for j in bj..bje {
                for i in bi..bie {
                    // Split from (i, j) to (i + 1, j + 1), as the index list.
                    let n = [
                        i + side * j,
                        i + 1 + side * j,
                        i + 1 + side * (j + 1),
                        i + side * (j + 1),
                    ];
                    let p = n.map(at);
                    for [x, y, z] in [[0, 1, 2], [0, 2, 3]] {
                        if let Some((t, u, v)) = ray_triangle_uv(o, d, p[x], p[y], p[z]) {
                            out.push(GridHit {
                                t,
                                v: [n[x], n[y], n[z]],
                                w: [1.0 - u - v, u, v],
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Every ray parameter where `o + t d` (frame coordinates) meets the mesh.
fn mesh_hits(mesh: &SurfaceMesh, o: [f64; 3], d: [f64; 3], out: &mut Vec<f64>) {
    if ray_box(o, d, mesh.bounds_min, mesh.bounds_max).is_none() {
        return;
    }
    for t in mesh.indices.as_chunks::<3>().0 {
        let p = |k: usize| mesh.positions[t[k] as usize];
        out.extend(ray_triangle(o, d, p(0), p(1), p(2)));
    }
}

/// How a point stands over the drawn base surface of its frame
/// ([`Picture::over_surface`]).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OverSurface {
    /// The point's height above the frame's reference shape, along the
    /// shape's normal through it, meters.
    pub height: f64,
    /// That unit normal, frame axes.
    pub normal: [f64; 3],
    /// The drawn base surface's height above the reference shape where
    /// that normal meets the shape ([`Picture::surface_height`] along the
    /// direction to that point), meters; with solid sheets counted, the
    /// top of the highest solid sheet drawn there when it is higher.
    pub surface: f64,
}

impl Picture {
    /// The height of `position` (frame coordinates) above the reference
    /// shape of `frame_id` along the shape's normal through it, and that
    /// unit normal: `None` when no surface tile of the frame is drawn.
    pub fn over_shape(&self, frame_id: u64, position: [f64; 3]) -> Option<(f64, [f64; 3])> {
        let shape = (self.tiles.iter())
            .find(|t| t.geometry.key.frame_id == frame_id)?
            .geometry
            .shape;
        let (a, c) = (shape.radius_xy, shape.radius_z);
        Some((
            ellipsoid_height(position, a, c),
            ellipsoid_normal(position, a, c)?,
        ))
    }

    /// How `position` (frame coordinates) stands over the drawn base
    /// surface of `frame_id`: `None` when the frame has no surface tile
    /// drawn under it. With `solid_sheets` the surface is the top of the
    /// highest shown sheet in the solid state drawn there
    /// ([`Picture::sheet_top`]) where one lies over the base; a sheet in
    /// the fluid state never counts.
    pub fn over_surface(
        &self,
        frame_id: u64,
        position: [f64; 3],
        solid_sheets: bool,
    ) -> Option<OverSurface> {
        let (height, normal) = self.over_shape(frame_id, position)?;
        let foot: [f64; 3] = std::array::from_fn(|k| position[k] - height * normal[k]);
        let mut surface = self.surface_height(frame_id, foot)?.height;
        if solid_sheets {
            for layer in &self.layers {
                if let Some(top) = self.sheet_top(frame_id, layer, foot) {
                    if top.state == State::Solid {
                        surface = surface.max(top.height);
                    }
                }
            }
        }
        Some(OverSurface {
            height,
            normal,
            surface,
        })
    }

    /// The picture of a tick: the tiles and meshes of `draw` as `camera`
    /// saw them in `system`, in a view of `size` pixels.
    pub fn new(
        system: &FrameSystem,
        camera: &Camera,
        draw: &DrawList,
        size: (u32, u32),
    ) -> Picture {
        let mut frames = BTreeMap::new();
        let ids = draw
            .tiles
            .iter()
            .map(|t| t.geometry.key.frame_id)
            .chain(draw.meshes.iter().map(|m| m.key.frame_id));
        for id in ids {
            frames.entry(id).or_insert_with(|| {
                let q = system.root_orientation(id);
                Placement {
                    origin: v3(camera.relative(system, Vec3::zero(), id)),
                    rotation: [
                        v3(q.rotate(Vec3::new(1.0, 0.0, 0.0))),
                        v3(q.rotate(Vec3::new(0.0, 1.0, 0.0))),
                        v3(q.rotate(Vec3::new(0.0, 0.0, 1.0))),
                    ],
                }
            });
        }
        let to_camera = camera.root_orientation(system).conjugate();
        let row = |v: Vec3| v3(to_camera.rotate(v));
        // Columns of the root-to-camera rotation, transposed below to rows.
        let cols = [
            row(Vec3::new(1.0, 0.0, 0.0)),
            row(Vec3::new(0.0, 1.0, 0.0)),
            row(Vec3::new(0.0, 0.0, 1.0)),
        ];
        let view = std::array::from_fn(|r| [cols[0][r], cols[1][r], cols[2][r]]);
        Picture {
            tiles: draw.tiles.clone(),
            meshes: draw.meshes.clone(),
            frames,
            view,
            fov_y: camera.fov_y,
            size: (size.0.max(1), size.1.max(1)),
            coarse: Vec::new(),
            layers: Vec::new(),
        }
    }

    /// The picture with `layers` as the build's layer ids, by layer
    /// index: what `sheetTop` takes and a sheet hit names.
    pub fn with_layers(mut self, layers: Vec<String>) -> Picture {
        self.layers = layers;
        self
    }

    /// The picture with `coarse` marked as tiles a finer tile is on its
    /// way for.
    pub fn with_coarse(mut self, coarse: Vec<gx_core::key::SurfaceKey>) -> Picture {
        self.coarse = coarse;
        self
    }

    /// The view size, pixels.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The camera-relative ray direction, root axes, through pixel
    /// `(x, y)` (top left origin).
    pub fn pixel_ray(&self, x: f64, y: f64) -> [f64; 3] {
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        let f = (0.5 * self.fov_y).tan();
        let cam = [
            (2.0 * x / w - 1.0) * f * w / h,
            (1.0 - 2.0 * y / h) * f,
            -1.0,
        ];
        // Camera axes into root axes: the transpose of `view`.
        let v = &self.view;
        let d: [f64; 3] =
            std::array::from_fn(|a| v[0][a] * cam[0] + v[1][a] * cam[1] + v[2][a] * cam[2]);
        let l = length(d);
        d.map(|c| c / l)
    }

    /// The nearest drawn thing along the camera-relative ray `d` (unit,
    /// root axes), as the depth buffer decides: the base where drawn, the
    /// top of each drawn sheet where present, whatever its clarity, and
    /// the cell meshes.
    pub fn cast(&self, d: [f64; 3]) -> Option<Hit> {
        self.cast_where(d, false)
    }

    /// [`Picture::cast`], counting a sheet only where it hides what is
    /// below it when `hiding` (`gx_core::sheet::hides` at the point's
    /// thickness, `rendering.md` section 7 item 11).
    fn cast_where(&self, d: [f64; 3], hiding: bool) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut hits = Vec::new();
        let mut consider = |frame: u64,
                            kind: HitKind,
                            layer: Option<usize>,
                            place: &Placement,
                            hits: &mut Vec<f64>| {
            for &t in hits.iter() {
                if t > 0.0 && best.as_ref().is_none_or(|b| t < b.distance) {
                    let o = place.point_to_frame([0.0; 3]);
                    let df = place.dir_to_frame(d);
                    best = Some(Hit {
                        frame_id: frame,
                        position: std::array::from_fn(|a| o[a] + t * df[a]),
                        distance: t,
                        kind,
                        layer: layer.map(|l| self.layers.get(l).cloned().unwrap_or_default()),
                    });
                }
            }
            hits.clear();
        };
        let mut on_sheet = Vec::new();
        for tile in &self.tiles {
            let frame = tile.geometry.key.frame_id;
            let Some(place) = self.frames.get(&frame) else {
                continue;
            };
            let o = place.point_to_frame([0.0; 3]);
            let df = place.dir_to_frame(d);
            if !tile.geometry.base_hidden {
                tile_hits(tile, o, df, o, &mut hits);
                consider(frame, HitKind::Surface, None, place, &mut hits);
            }
            for (n, m) in tile.geometry.sheets.iter().enumerate() {
                // A sheet that cannot show is not drawn, so not hit.
                if m.hidden_below || !m.can_show {
                    continue;
                }
                sheet_hits(tile, n, o, df, o, &mut on_sheet);
                for h in on_sheet.drain(..) {
                    let at = |v: usize| sheet_vertex(tile, n, v, o);
                    if h.mix(|v| at(v).presence) < 0.5 {
                        continue;
                    }
                    if hiding {
                        let k = std::array::from_fn(|b| {
                            h.mix(|v| f64::from(m.extinction[v][b])) as f32
                        });
                        if !gx_core::sheet::hides(k, h.mix(|v| at(v).thickness) as f32) {
                            continue;
                        }
                    }
                    hits.push(h.t);
                }
                consider(frame, HitKind::Sheet, Some(m.layer), place, &mut hits);
            }
        }
        for mesh in &self.meshes {
            let frame = mesh.key.frame_id;
            let Some(place) = self.frames.get(&frame) else {
                continue;
            };
            let o = place.point_to_frame([0.0; 3]);
            mesh_hits(mesh, o, place.dir_to_frame(d), &mut hits);
            consider(frame, HitKind::Cells, None, place, &mut hits);
        }
        best
    }

    /// `raycast`: the nearest drawn surface tile, sheet, or cell mesh
    /// along the ray through pixel `(x, y)`.
    pub fn raycast(&self, x: f64, y: f64) -> Option<Hit> {
        self.cast(self.pixel_ray(x, y))
    }

    /// `surfaceHeight`: the drawn base surface of `frame_id` along
    /// `direction` (frame axes, from the frame origin), from its drawn
    /// tiles; a sheet over it changes nothing (decided 2026-12-02).
    pub fn surface_height(&self, frame_id: u64, direction: [f64; 3]) -> Option<SurfaceHeight> {
        let l = length(direction);
        if !(l.is_finite() && l > 0.0) {
            return None;
        }
        let d = direction.map(|c| c / l);
        let place = self.frames.get(&frame_id)?;
        let camera = place.point_to_frame([0.0; 3]);
        let mut hits = Vec::new();
        let mut best: Option<(f64, &TileDrawInfo)> = None;
        for tile in self
            .tiles
            .iter()
            .filter(|t| t.geometry.key.frame_id == frame_id)
        {
            tile_hits(tile, [0.0; 3], d, camera, &mut hits);
            // The outermost crossing: the surface seen from outside.
            for &t in &hits {
                if t > 0.0 && best.is_none_or(|(b, _)| t > b) {
                    best = Some((t, tile));
                }
            }
            hits.clear();
        }
        let (t, tile) = best?;
        let s = tile.geometry.shape;
        let p = d.map(|c| c * t);
        let key = tile.geometry.key;
        Some(SurfaceHeight {
            height: ellipsoid_height(p, s.radius_xy, s.radius_z),
            level: key.level,
            finer: self.coarse.contains(&key),
        })
    }

    /// `sheetTop`: the top of the sheet layer `layer_id` of `frame_id`
    /// along `direction` (frame axes, from the frame origin) as drawn,
    /// from the drawn tile there: `None` when the layer is not a drawn
    /// sheet layer there, or the sheet is not present or not above what
    /// is below it (the base, and the earlier shown sheets present).
    pub fn sheet_top(
        &self,
        frame_id: u64,
        layer_id: &str,
        direction: [f64; 3],
    ) -> Option<SheetTop> {
        let l = length(direction);
        if !(l.is_finite() && l > 0.0) {
            return None;
        }
        let d = direction.map(|c| c / l);
        let layer = self.layers.iter().position(|id| id == layer_id)?;
        let place = self.frames.get(&frame_id)?;
        let camera = place.point_to_frame([0.0; 3]);
        // The outermost crossing of the top, over the drawn tiles with a
        // mesh of the layer.
        let mut best: Option<(GridHit, &TileDrawInfo, usize)> = None;
        let mut hits = Vec::new();
        for tile in (self.tiles.iter()).filter(|t| t.geometry.key.frame_id == frame_id) {
            // A mesh that cannot show lies nowhere above the base, so its
            // top is never the answer (`crate::sheet_mesh::can_show`).
            let Some(n) =
                (tile.geometry.sheets.iter()).position(|m| m.layer == layer && m.can_show)
            else {
                continue;
            };
            sheet_hits(tile, n, [0.0; 3], d, camera, &mut hits);
            for h in hits.drain(..) {
                if h.t > 0.0 && best.as_ref().is_none_or(|(b, _, _)| h.t > b.t) {
                    best = Some((h, tile, n));
                }
            }
        }
        let (top, tile, n) = best?;
        let at = |n: usize, v: usize| sheet_vertex(tile, n, v, camera);
        if top.mix(|v| at(n, v).presence) < 0.5 {
            return None;
        }
        // What is below: the base and the earlier sheets present, in the
        // same tile.
        let mut below = Vec::new();
        tile_hits(tile, [0.0; 3], d, camera, &mut below);
        for k in 0..n {
            sheet_hits(tile, k, [0.0; 3], d, camera, &mut hits);
            below.extend(
                (hits.drain(..))
                    .filter(|h| h.mix(|v| at(k, v).presence) >= 0.5)
                    .map(|h| h.t),
            );
        }
        if below.iter().any(|&t| t >= top.t) {
            return None;
        }
        let s = tile.geometry.shape;
        let key = tile.geometry.key;
        Some(SheetTop {
            height: ellipsoid_height(d.map(|c| c * top.t), s.radius_xy, s.radius_z),
            thickness: top.mix(|v| at(n, v).thickness).max(0.0),
            state: tile.geometry.sheets[n].state,
            level: key.level,
            finer: self.coarse.contains(&key),
        })
    }

    /// `project`: `point` (frame axes of `frame_id`) in pixels, or `None`
    /// behind the camera, outside the view, or behind the nearest drawn
    /// thing along its ray; a sheet counts only where it hides what is
    /// below it (`rendering.md` section 7 item 11). A frame that drew
    /// nothing is placed with `system` and `camera`.
    pub fn project(
        &self,
        system: &FrameSystem,
        camera: &Camera,
        frame_id: u64,
        point: [f64; 3],
    ) -> Option<Projected> {
        let rel = match self.frames.get(&frame_id) {
            Some(place) => place.to_root(point),
            None => v3(camera.relative(system, Vec3::new(point[0], point[1], point[2]), frame_id)),
        };
        let v = &self.view;
        let c = [dot(v[0], rel), dot(v[1], rel), dot(v[2], rel)];
        if c[2] >= 0.0 || c[2].is_nan() {
            return None;
        }
        let depth = -c[2];
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        let f = (0.5 * self.fov_y).tan();
        let (nx, ny) = (c[0] / (depth * f * w / h), c[1] / (depth * f));
        let (x, y) = ((nx + 1.0) * 0.5 * w, (1.0 - ny) * 0.5 * h);
        if !(0.0..=w).contains(&x) || !(0.0..=h).contains(&y) {
            return None;
        }
        let distance = length(rel);
        if let Some(hit) = self.cast_where(rel.map(|a| a / distance), true) {
            if hit.distance < distance * (1.0 - OCCLUSION_TOLERANCE) {
                return None;
            }
        }
        Some(Projected { x, y, depth })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhythm::{offsets_at, Rhythms};
    use crate::tiles::tests::{sheet_tile, tile, SheetShape, FRAME};
    use crate::tiles::{Anchor, TileGeometry, WHOLE_INDICES};
    use gx_core::key::SurfaceKey;
    use gx_core::sheet::{self, Sheet};
    use gx_core::surface::{ellipsoid_point, vertex_direction, TILE_VERTICES};
    use std::collections::BTreeSet;

    const LAYERS: [&str; 3] = ["made-up-base", "made-up-sheet", "made-up-upper"];

    fn key() -> SurfaceKey {
        let level = 9;
        let side = 1u32 << level;
        SurfaceKey::new(FRAME, 4, level, side / 3, side / 5).unwrap()
    }

    /// A drawn tile of [`key`] whose base is level at 0 m, stepping up to
    /// `step` m from vertex column `from` on, under one sheet `st` of layer
    /// 1.
    fn draw(st: sheet::SheetTile, from: i64, step: f32) -> TileDrawInfo {
        let mut base = tile(key());
        let side = (base.heights.len() as f64).sqrt() as i64;
        for (n, h) in base.heights.iter_mut().enumerate() {
            *h = if n as i64 % side > from { step } else { 0.0 };
        }
        let side = (base.parent_heights.len() as f64).sqrt() as i64;
        for (n, h) in base.parent_heights.iter_mut().enumerate() {
            *h = if 2 * (n as i64 % side - 1) >= from {
                step
            } else {
                0.0
            };
        }
        let base = Arc::new(TileGeometry::under_sheets(&base));
        let sheets = [(1, Arc::new(Sheet::Tile(Box::new(st))))];
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }
    }

    /// The picture of `tiles` from a camera at `camera`, frame
    /// coordinates, with frame axes as root axes.
    fn picture(tiles: Vec<TileDrawInfo>, camera: [f64; 3]) -> Picture {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut frames = BTreeMap::new();
        frames.insert(
            FRAME,
            Placement {
                origin: camera.map(|x| -x),
                rotation: identity,
            },
        );
        Picture {
            tiles,
            frames,
            view: identity,
            fov_y: 1.0,
            size: (64, 64),
            ..Picture::default()
        }
        .with_layers(LAYERS.iter().map(|s| s.to_string()).collect())
    }

    /// The direction of vertex `(i, j)` of [`key`], and the camera 1 km
    /// over the reference ellipsoid there.
    fn over(t: &TileDrawInfo, i: i64, j: i64) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let d = vertex_direction(&key(), i, j);
        let s = t.geometry.shape;
        let (p, n) = ellipsoid_point(d, s.radius_xy, s.radius_z);
        (d, n, std::array::from_fn(|k| p[k] + 1000.0 * n[k]))
    }

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!((got - want).abs() < tol, "{what}: {got}, expected {want}");
    }

    #[test]
    fn a_level_sheet_top_moves_with_its_rhythms() {
        let mut st = sheet_tile(key(), SheetShape::Level(40.0));
        let (amplitude, rate) = (0.25f32, 0.0031);
        st.rhythm_rates = vec![rate];
        let terms = |n| sheet::RhythmTerms {
            cos: vec![amplitude; n],
            sin: vec![0.0; n],
        };
        st.rhythm_terms = vec![terms(sheet::RHYTHM_COUNT)];
        st.parent_rhythm_terms = vec![terms(sheet::PARENT_RHYTHM_COUNT)];
        let mut tiles = vec![draw(st, i64::MAX, 0.0)];
        let (d, _, camera) = over(&tiles[0], 32, 32);
        let half_period = std::f64::consts::PI / rate;
        let mut r = Rhythms::new();
        let mut tops = Vec::new();
        for t in [4.0 * half_period, 5.0 * half_period] {
            r.evaluate(&mut tiles, &|_, _| t, &|_| 0.0);
            let (own, _) = offsets_at(
                tiles[0].rhythms[0].as_ref().unwrap(),
                32 + TILE_VERTICES * 32,
            );
            close(own.abs().into(), amplitude.into(), 1e-4, "offset");
            let p = picture(tiles.clone(), camera);
            let top = p
                .sheet_top(FRAME, LAYERS[1], d)
                .expect("a top over the vertex");
            close(top.height, 40.0 + f64::from(own), 1e-3, "height");
            close(top.thickness, 40.0 + f64::from(own), 1e-3, "thickness");
            assert_eq!(top.state, State::Fluid);
            assert_eq!((top.level, top.finer), (9, false));
            // The base layer is no sheet layer, and an unknown one is none.
            assert_eq!(p.sheet_top(FRAME, LAYERS[0], d), None);
            assert_eq!(p.sheet_top(FRAME, "no-such-layer", d), None);
            tops.push(top.height);
        }
        close(
            (tops[0] - tops[1]).abs(),
            2.0 * f64::from(amplitude),
            1e-3,
            "rise and fall",
        );
    }

    /// The top of a sheet over an earlier sheet layer that cannot show in
    /// the tile (its top nowhere above the base, so its mesh holds no
    /// vertices): the earlier one counts for nothing below it.
    #[test]
    fn a_sheet_top_over_an_earlier_sheet_that_cannot_show() {
        let base = Arc::new(TileGeometry::under_sheets(&tile(key())));
        let heights = &base.tile_shape.heights;
        let lowest = heights.iter().fold(f32::MAX, |a, &b| a.min(b));
        let highest = heights.iter().fold(f32::MIN, |a, &b| a.max(b));
        let level = |top: f32, state: State| {
            let mut st = sheet_tile(key(), SheetShape::Level(top));
            st.state = state;
            Arc::new(Sheet::Tile(Box::new(st)))
        };
        let sheets = [
            (1, level(lowest - 40.0, State::Fluid)),
            (2, level(highest + 40.0, State::Solid)),
        ];
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        assert!(!geometry.sheets[0].can_show && geometry.sheets[0].positions.is_empty());
        assert!(geometry.sheets[1].can_show);
        let tiles = vec![TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }];
        let (d, _, camera) = over(&tiles[0], 32, 32);
        let p = picture(tiles, camera);
        let top = p
            .sheet_top(FRAME, LAYERS[2], d)
            .expect("the later sheet's top");
        close(top.height, f64::from(highest) + 40.0, 1e-2, "height");
        assert_eq!(top.state, State::Solid);
        assert!(top.thickness > 0.0);
        assert_eq!(p.sheet_top(FRAME, LAYERS[1], d), None);
    }

    /// A sheet lying on a sheet that moves keeps its thickness: its top
    /// and what is below it rise and fall together (`rendering.md`
    /// section 7 item 12, `SheetMesh::rides_on`).
    #[test]
    fn a_sheet_on_a_moving_sheet_keeps_its_thickness() {
        let (amplitude, rate) = (0.25f32, 0.0031);
        let moving = |top: f32, state: State| {
            let mut st = sheet_tile(key(), SheetShape::Level(top));
            st.state = state;
            st.rhythm_rates = vec![rate];
            let terms = |n| sheet::RhythmTerms {
                cos: vec![amplitude; n],
                sin: vec![0.0; n],
            };
            st.rhythm_terms = vec![terms(sheet::RHYTHM_COUNT)];
            st.parent_rhythm_terms = vec![terms(sheet::PARENT_RHYTHM_COUNT)];
            st
        };
        let base = Arc::new(TileGeometry::under_sheets(&tile(key())));
        let lowest = base
            .tile_shape
            .heights
            .iter()
            .fold(f32::MAX, |a, &b| a.min(b));
        let highest = base
            .tile_shape
            .heights
            .iter()
            .fold(f32::MIN, |a, &b| a.max(b));
        // Both above the base everywhere; the upper 0.1 m thick, less
        // than the lower one moves.
        let (low, high) = (highest + 40.0, highest + 40.1);
        assert!(lowest <= highest);
        let sheets = [
            (
                1,
                Arc::new(Sheet::Tile(Box::new(moving(low, State::Fluid)))),
            ),
            (
                2,
                Arc::new(Sheet::Tile(Box::new(moving(high, State::Solid)))),
            ),
        ];
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        let (lower, upper) = (&geometry.sheets[0], &geometry.sheets[1]);
        assert_eq!((lower.rides_on, upper.rides_on), (None, Some(0)));
        assert!(lower.rides.is_empty());
        assert!(upper.rides.iter().all(|r| *r == [2, 2]));
        assert!(upper.thickness.iter().all(|t| (t[0] - 0.1).abs() < 1e-3));
        let mut tiles = vec![TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }];
        let (d, _, camera) = over(&tiles[0], 32, 32);
        let half_period = std::f64::consts::PI / rate;
        let mut r = Rhythms::new();
        let mut heights = Vec::new();
        // The top at its highest and at its lowest: 0.25 m up and down,
        // more than the upper sheet is thick.
        for t in [4.0 * half_period, 5.0 * half_period] {
            r.evaluate(&mut tiles, &|_, _| t, &|_| 0.0);
            let p = picture(tiles.clone(), camera);
            let top = p
                .sheet_top(FRAME, LAYERS[2], d)
                .expect("the upper sheet's top");
            close(top.thickness, 0.1, 1e-3, "thickness");
            assert_eq!(top.state, State::Solid);
            heights.push(top.height);
        }
        close(
            (heights[0] - heights[1]).abs(),
            2.0 * f64::from(amplitude),
            1e-3,
            "rise and fall",
        );
    }

    #[test]
    fn no_top_in_a_hole_or_where_the_top_is_under_the_base() {
        let holed = draw(sheet_tile(key(), SheetShape::Hole(40.0)), i64::MAX, 0.0);
        let (d, _, camera) = over(&holed, 32, 32);
        let p = picture(vec![holed.clone()], camera);
        assert_eq!(p.sheet_top(FRAME, LAYERS[1], d), None, "in the hole");
        let (d, _, _) = over(&holed, 5, 5);
        let top = p
            .sheet_top(FRAME, LAYERS[1], d)
            .expect("present at the edge");
        close(top.height, 40.0, 1e-3, "height beside the hole");
        assert_eq!(top.state, State::Solid);

        let under = draw(sheet_tile(key(), SheetShape::Level(-50.0)), i64::MAX, 0.0);
        let p = picture(vec![under], camera);
        let (d, _, _) = over(&holed, 32, 32);
        assert_eq!(p.sheet_top(FRAME, LAYERS[1], d), None, "under the base");
    }

    #[test]
    fn a_ray_hits_the_sheet_over_a_lower_base_and_the_base_where_it_is_higher() {
        // The base steps from 0 m to 100 m at column 40, the sheet's top is
        // at 40 m.
        let t = draw(sheet_tile(key(), SheetShape::Level(40.0)), 40, 100.0);
        let s = t.geometry.shape;
        let height = |h: &Hit| ellipsoid_height(h.position, s.radius_xy, s.radius_z);
        for (i, kind, layer, want) in [
            (20, HitKind::Sheet, Some(LAYERS[1].to_string()), 40.0),
            (55, HitKind::Surface, None, 100.0),
        ] {
            let (d, n, camera) = over(&t, i, 32);
            let p = picture(vec![t.clone()], camera);
            let hit = p.cast(n.map(|x| -x)).expect("a hit below the camera");
            assert_eq!((hit.kind, hit.layer.clone()), (kind, layer), "column {i}");
            close(height(&hit), want, 1e-3, "hit height");
            close(hit.distance, 1000.0 - want, 1e-3, "distance");
            // The base under the sheet, or the base where it is higher.
            let base = p.surface_height(FRAME, d).expect("a base");
            close(
                base.height,
                if i < 40 { 0.0 } else { 100.0 },
                1e-3,
                "surface height",
            );
        }
    }

    #[test]
    fn a_point_is_placed_over_the_drawn_base_along_the_shape_normal() {
        // The base steps from 0 m to 100 m at column 40, under a sheet
        // whose top is at 40 m.
        let under = |state: State| {
            let mut st = sheet_tile(key(), SheetShape::Level(40.0));
            st.state = state;
            draw(st, 40, 100.0)
        };
        let t = under(State::Solid);
        for (i, base) in [(20, 0.0), (55, 100.0)] {
            let (_, n, camera) = over(&t, i, 32);
            let p = picture(vec![t.clone()], camera);
            let o = p
                .over_surface(FRAME, camera, false)
                .expect("a tile under it");
            close(o.height, 1000.0, 1e-6, "height over the shape");
            close(o.surface, base, 1e-3, "the base, not the sheet");
            for (got, want) in o.normal.iter().zip(n) {
                close(*got, want, 1e-9, "normal");
            }
            // With solid sheets counted: the sheet's top where it lies
            // over the base, in the solid state only.
            let o = p.over_surface(FRAME, camera, true).unwrap();
            close(o.surface, base.max(40.0), 1e-3, "the solid sheet's top");
            let fluid = picture(vec![under(State::Fluid)], camera);
            let o = fluid.over_surface(FRAME, camera, true).unwrap();
            close(o.surface, base, 1e-3, "a fluid sheet never counts");
        }
        let (_, _, camera) = over(&t, 20, 32);
        let p = picture(vec![t], camera);
        assert_eq!(p.over_surface(FRAME, camera.map(|x| -x), false), None);
        assert_eq!(p.over_surface(FRAME + 1, camera, true), None);
    }

    /// `setSurfaceClearance`: a camera lower than the clearance over the
    /// drawn base is lifted to it along the shape's normal; a higher one
    /// is left alone, or brought down with `hold`; and for a while the
    /// height last read stands in where no tile is drawn under it.
    #[test]
    fn the_clearance_stops_the_camera_and_holds_it_when_asked() {
        use crate::api::{Api, SurfaceClearance};
        use crate::camera::Camera;
        use gx_core::units::{Seconds, Vec3};
        let t = draw(sheet_tile(key(), SheetShape::Level(40.0)), 40, 100.0);
        let s = t.geometry.shape;
        let (_, n, at_1000) = over(&t, 55, 32);
        let sim = crate::sim::Simulation::at_now(
            crate::sim::tests::system(),
            Seconds::new(crate::sim::tests::EPOCH + 1.0e6),
        );
        let mut camera = Camera::home(sim.system());
        camera.frame_id = FRAME;
        let mut api = Api::new(sim.system().tree(), &camera);
        api.set_picture(picture(vec![t], at_1000));
        // The camera `h` over the reference shape on the normal at column 55.
        let place = |camera: &mut Camera, h: f64| {
            let p: [f64; 3] = std::array::from_fn(|k| at_1000[k] + (h - 1000.0) * n[k]);
            camera.position = Vec3::new(p[0], p[1], p[2]);
        };
        let height = |camera: &Camera| {
            let p = camera.position;
            ellipsoid_height([p.x, p.y, p.z], s.radius_xy, s.radius_z)
        };
        // None set: nothing moves.
        place(&mut camera, 50.0);
        api.keep_clearance(&mut camera);
        close(height(&camera), 50.0, 1e-6, "no clearance set");
        // A stop 2 m over the base (100 m here): lifted from below, left above.
        let stop = SurfaceClearance {
            meters: 2.0,
            hold: false,
            solid_sheets: false,
        };
        api.set_surface_clearance(Some(stop)).unwrap();
        for (from, to) in [
            (50.0, 102.0),
            (101.5, 102.0),
            (102.0, 102.0),
            (500.0, 500.0),
        ] {
            place(&mut camera, from);
            api.keep_clearance(&mut camera);
            close(height(&camera), to, 1e-3, "stopped");
        }
        // Held: brought down too.
        let hold = SurfaceClearance { hold: true, ..stop };
        api.set_surface_clearance(Some(hold)).unwrap();
        for from in [50.0, 500.0, 102.0] {
            place(&mut camera, from);
            api.keep_clearance(&mut camera);
            close(height(&camera), 102.0, 1e-3, "held");
        }
        // No tile drawn under the camera any more: the height last read
        // stands in for a while, then the camera is left alone.
        api.set_picture(Picture::default());
        place(&mut camera, 50.0);
        api.keep_clearance(&mut camera);
        close(height(&camera), 50.0, 1e-6, "nothing drawn in the frame");
        let (_, _, elsewhere) = over(
            &draw(sheet_tile(key(), SheetShape::Level(40.0)), 40, 100.0),
            55,
            32,
        );
        let far = draw(sheet_tile(key(), SheetShape::Level(40.0)), 40, 100.0);
        let mut part = far.clone();
        // Only the tile's first block is drawn: nothing under column 55.
        part.indices = 0..(crate::tiles::WHOLE_INDICES.end / 64);
        api.set_surface_clearance(Some(hold)).unwrap();
        api.set_picture(picture(vec![far], elsewhere));
        place(&mut camera, 500.0);
        api.keep_clearance(&mut camera);
        close(height(&camera), 102.0, 1e-3, "read");
        api.set_picture(picture(vec![part], elsewhere));
        for _ in 0..30 {
            place(&mut camera, 500.0);
            api.keep_clearance(&mut camera);
            close(height(&camera), 102.0, 1e-3, "remembered");
        }
        place(&mut camera, 500.0);
        api.keep_clearance(&mut camera);
        close(height(&camera), 500.0, 1e-6, "forgotten");
        // Not a height.
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let c = SurfaceClearance {
                meters: bad,
                ..stop
            };
            assert!(api.set_surface_clearance(Some(c)).is_err());
        }
        api.set_surface_clearance(None).unwrap();
        assert_eq!(api.surface_clearance(), None);
    }

    #[test]
    fn a_ray_hits_a_tile_drawn_as_a_part_smaller_than_a_block() {
        // The tile draws only the area of a descendant three and four
        // levels down: 8 by 8 and 4 by 4 quads in its last corner.
        for (levels, i) in [(3u8, 60), (4, 62)] {
            let mut t = draw(sheet_tile(key(), SheetShape::Level(40.0)), 100, 0.0);
            let k = key();
            let last = (1u32 << levels) - 1;
            let part = SurfaceKey::new(
                FRAME,
                k.face,
                k.level + levels,
                (k.x << levels) | last,
                (k.y << levels) | last,
            )
            .unwrap();
            t.indices = crate::tiles::part_indices(k, part).expect("a part of the tile");
            let (d, n, camera) = over(&t, i, i);
            let p = picture(vec![t.clone()], camera);
            let hit = p.cast(n.map(|x| -x)).expect("a hit below the camera");
            assert_eq!(hit.kind, HitKind::Sheet, "{levels} levels down");
            close(hit.distance, 960.0, 1e-3, "distance");
            let base = p.surface_height(FRAME, d).expect("a base");
            close(base.height, 0.0, 1e-3, "surface height");
        }
    }

    #[test]
    fn a_point_under_a_clear_sheet_projects_and_under_an_opaque_one_does_not() {
        let point = |t: &TileDrawInfo| {
            let d = vertex_direction(&key(), 20, 32);
            let s = t.geometry.shape;
            let (p, n) = ellipsoid_point(d, s.radius_xy, s.radius_z);
            std::array::from_fn(|k| p[k] + 1.0 * n[k])
        };
        for (clarity, seen) in [([0, 0, 0], true), ([255, 255, 255], false)] {
            let mut st = sheet_tile(key(), SheetShape::Level(40.0));
            st.clarity = vec![clarity; gx_core::surface::VERTEX_COUNT];
            let t = draw(st, i64::MAX, 0.0);
            let (_, n, camera) = over(&t, 20, 32);
            let target: [f64; 3] = point(&t);
            // Looking down the normal: the view's -z along -n.
            let mut p = picture(vec![t], camera);
            let x = if n[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let right = unit(cross(x, n));
            let upv = cross(n, right);
            p.view = [right, upv, n];
            // Both are read only for a frame that drew nothing.
            let system = crate::sim::tests::system();
            let cam = Camera {
                frame_id: FRAME,
                position: Vec3::zero(),
                orientation: gx_core::units::Quat::new(0.0, 0.0, 0.0, 1.0),
                speed: 1.0,
                cruise: 1.0,
                fov_y: 1.0,
            };
            let got = p.project(&system, &cam, FRAME, target);
            assert_eq!(got.is_some(), seen, "clarity {clarity:?}");
        }
    }

    fn unit(a: [f64; 3]) -> [f64; 3] {
        let l = length(a);
        a.map(|x| x / l)
    }
}
