//! Camera-relative scene data: the only place world positions become `f32`.
//!
//! Implements the last sentence of the floating origin device in
//! `space-model.md` section 5: "The GPU only ever sees camera-relative
//! single-precision coordinates." Every position here is computed in `f64`
//! with [`FrameSystem::relative`] from the camera position in its frame, and
//! only the resulting small vector is cast to `f32`.
//!
//! What is placed is what the observer sees ([`crate::seen`],
//! `space-model.md` section 6.4): [`matter_scene`] takes the frame system
//! of retarded states and the camera in it, and each surface draw carries
//! the light positions its own frame is lit from.
//!
//! Positions are in root axes, relative to the camera. The rotation from
//! root axes into camera axes is handed over separately as
//! [`Scene::view_rotation`], so later passes can rotate larger vertex sets on
//! the GPU.
//!
//! # Depth
//!
//! The projection is reversed-z with an infinite far plane in `f32` depth:
//! depth is `near / distance`, 1 at the near plane falling toward 0 at
//! infinity, the depth buffer clears to 0, and the depth test keeps the
//! greater value. With the infinite far plane the only plane to choose is the
//! near one, which is set per frame from the nearest visible marker (see
//! [`near_plane`]) and pulled in to the nearest drawn mesh (see
//! [`add_matter`]), so precision is spent where the nearest matter is.
//!
//! # Draw order
//!
//! Opaque meshes first, writing depth; then volumes sorted back to front by
//! the camera distance to the center of their gas box, tested against the
//! mesh depth and writing none; then point sprites of far frames, added on
//! top and tested against the mesh depth (`docs/shading.md`).

use crate::camera::Camera;
use crate::extract::SurfaceMesh;
use crate::farfield::Sprite;
use crate::light::{PointLight, MAX_LIGHTS};
use crate::seen::Seen;
use crate::volume::VolumeGrid;
use crate::world::{DrawList, World};
use gx_core::frames::FrameSystem;
use gx_core::units::Vec3;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The near plane never moves closer than this, meters.
pub const MIN_NEAR: f64 = 1.0e-3;

/// The near plane used when no marker is in front of the camera, meters.
pub const DEFAULT_NEAR: f64 = 1.0;

/// Fraction of the nearest visible marker distance used as the near plane.
pub const NEAR_FRACTION: f64 = 0.5;

/// One frame origin marker, ready for the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Marker {
    /// The frame this marker sits at.
    pub frame_id: u64,
    /// Frame origin relative to the camera, root axes, meters.
    pub position: [f32; 3],
    /// Billboard diameter in pixels.
    pub size_px: f32,
    /// Linear RGBA color.
    pub color: [f32; 4],
}

/// One end of a line, ready for the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LineVertex {
    /// Point relative to the camera, root axes, meters.
    pub position: [f32; 3],
    /// Linear RGBA color.
    pub color: [f32; 4],
}

/// One cell's surface mesh placed for drawing.
///
/// The mesh is uploaded once with positions relative to its cell origin
/// (`f32`, cell-sized values). Each frame the cell origin is made relative
/// to the camera in `f64` with [`FrameSystem::relative`] and only that
/// offset is cast to `f32`: the model transform of the draw.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceDraw {
    /// The mesh, positions in its frame's coordinates.
    pub mesh: Arc<SurfaceMesh>,
    /// Cell origin relative to the camera, root axes, meters.
    pub offset: [f32; 3],
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [[f32; 3]; 3],
    /// Weight of the cell's radiance, 0 to 1: below 1 while its frame fades
    /// in from the far field ([`crate::farfield`]).
    pub weight: f32,
    /// Where each of the scene's [`Scene::lights`] is for this cell's
    /// frame, relative to the camera, root axes, meters: the light as the
    /// frame receives it, from where its emitter was one light-travel time
    /// before the frame is seen ([`crate::light::lights_for`]). Entries past
    /// the scene's light count are 0.
    pub lights: [[f32; 3]; MAX_LIGHTS],
}

/// One surface tile placed for drawing (`crate::tiles`): its geometry goes
/// to the GPU relative to its frame's anchor, and each frame the anchor is
/// made relative to the camera in `f64` and only that offset is cast to
/// `f32`, the same for every tile of the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct TileDraw {
    /// The tile, its anchor, and its morph distances.
    pub tile: crate::tiles::TileDrawInfo,
    /// Anchor relative to the camera, root axes, meters.
    pub offset: [f32; 3],
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [[f32; 3]; 3],
    /// Weight of the tile's radiance, as [`SurfaceDraw::weight`].
    pub weight: f32,
    /// The lights as the tile's frame receives them, as
    /// [`SurfaceDraw::lights`].
    pub lights: [[f32; 3]; MAX_LIGHTS],
}

/// One frame's gas placed for drawing (`rendering.md` section 9 items 1
/// and 2, `render::gas_pass`).
#[derive(Clone, Debug, PartialEq)]
pub struct GasDraw {
    /// The frame's gas, packed.
    pub gas: Arc<crate::gas::GasGpu>,
    /// The frame's origin relative to the camera, root axes, meters.
    pub origin: [f64; 3],
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [[f64; 3]; 3],
    /// The lights as the frame receives them, camera-relative, as
    /// [`SurfaceDraw::lights`].
    pub lights: [[f32; 3]; MAX_LIGHTS],
    /// The lowest coarse top of the frame, meters above its ellipsoid (0
    /// when none is held): the bottom of the gas pass's light grid.
    pub low: f64,
}

impl Scene {
    /// The share of each of [`Scene::lights`]' intensity `frame` receives
    /// ([`Scene::light_shares`]).
    pub fn shares_of(&self, frame: u64) -> [f32; MAX_LIGHTS] {
        self.light_shares
            .get(&frame)
            .copied()
            .unwrap_or([1.0; MAX_LIGHTS])
    }
}

impl GasDraw {
    /// The distance from the camera to the frame's origin, meters.
    pub fn distance(&self) -> f64 {
        let o = self.origin;
        (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt()
    }
}

/// One cell's volume placed for drawing, the same way as [`SurfaceDraw`].
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeDraw {
    /// The gas and plasma of the cell.
    pub grid: Arc<VolumeGrid>,
    /// Cell origin relative to the camera, root axes, meters.
    pub offset: [f32; 3],
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [[f32; 3]; 3],
    /// Weight of the volume's glow and opacity, 0 to 1.
    pub weight: f32,
    /// Distance from the camera to the center of the gas box, meters: the
    /// sort key, farthest first.
    pub distance: f64,
    /// The lights as the cell's frame receives them, as
    /// [`SurfaceDraw::lights`]; the scene's [`Scene::lights`] give their
    /// count and intensities.
    pub lights: [[f32; 3]; MAX_LIGHTS],
    /// The frame's depth-0 cell, whose gas dims the light the cell
    /// scatters (`crate::volume`, "Light scattered once"); `None` when the
    /// draw list holds none for the frame, and the cell then draws without
    /// the scattered term.
    pub light_cell: Option<LightCell>,
}

/// A frame's depth-0 cell placed for the shares of its lights
/// (`render::volume_light`).
#[derive(Clone, Debug, PartialEq)]
pub struct LightCell {
    /// The depth-0 cell's gas and plasma.
    pub grid: Arc<VolumeGrid>,
    /// The depth-0 cell's origin relative to the camera, root axes,
    /// meters.
    pub offset: [f32; 3],
    /// The drawn cell's origin minus the depth-0 cell's origin, frame
    /// axes, meters (worked out in `f64`).
    pub local: [f32; 3],
}

/// Everything one render pass draws, in camera-relative `f32`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    /// How the surface meshes are drawn: as surfaces, or for debugging as
    /// their vertices or their triangle edges (`X`).
    pub mesh_mode: MeshMode,
    /// A marker at every frame origin, in ascending frame id order.
    pub markers: Vec<Marker>,
    /// Pairs of vertices: each frame origin to its parent origin.
    pub lines: Vec<LineVertex>,
    /// Surfaces of the drawn cells, in key order.
    pub surfaces: Vec<SurfaceDraw>,
    /// Surface tiles (`crate::tiles`).
    pub tiles: Vec<TileDraw>,
    /// Volumes of the drawn cells, farthest first (ties in key order).
    pub volumes: Vec<VolumeDraw>,
    /// Point sprites of far frames.
    pub sprites: Vec<Sprite>,
    /// The scene's light slots, emitted and reflected
    /// ([`crate::world::DrawList::lights`]).
    pub lights: Vec<PointLight>,
    /// Rotation from root axes into camera axes, column major.
    pub view_rotation: [[f32; 4]; 4],
    /// Near plane distance, meters.
    pub near: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    /// The sheet the camera is inside and what its matter adds, `None`
    /// outside every sheet ([`crate::inside`], `rendering.md` section 7
    /// item 14).
    pub inside: Option<crate::inside::InsideView>,
    /// Per frame, the share of each of [`Scene::lights`]' intensity the
    /// frame receives ([`crate::light::slot_share`]): 0 for a light it does
    /// not receive, below 1 for a reflected light that sends it less than
    /// the most it sends any frame. A frame not listed receives every light
    /// whole.
    pub light_shares: BTreeMap<u64, [f32; MAX_LIGHTS]>,
    /// What blocks light: the frames placed, the lights' disc radii, and
    /// what each lit frame's points test ([`crate::blockers`]).
    pub shade: crate::blockers::SceneShade,
    /// The gas of the frames with shown gas, the farthest first
    /// ([`GasDraw`]).
    pub gas: Vec<GasDraw>,
}

/// How surface meshes are drawn. The debug modes show the meshes the
/// renderer extracted, unlit, so their resolution can be seen.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MeshMode {
    /// Lit surfaces.
    #[default]
    Surfaces,
    /// Every mesh vertex as a one-pixel point.
    Vertices,
    /// Every triangle edge as a one-pixel line.
    Edges,
}

impl MeshMode {
    /// The next mode in the cycle surfaces, vertices, edges.
    pub fn next(self) -> MeshMode {
        match self {
            MeshMode::Surfaces => MeshMode::Vertices,
            MeshMode::Vertices => MeshMode::Edges,
            MeshMode::Edges => MeshMode::Surfaces,
        }
    }

    /// The overlay name of a debug mode, `None` for surfaces.
    pub fn label(self) -> Option<&'static str> {
        match self {
            MeshMode::Surfaces => None,
            MeshMode::Vertices => Some("draw mesh vertices (X)"),
            MeshMode::Edges => Some("draw mesh edges (X)"),
        }
    }
}

/// Marker diameter in pixels for a frame of edge `root_extent` meters: one
/// and a half pixels per decade above a megameter, from 3 to 18 pixels.
pub fn marker_size_px(root_extent: f64) -> f32 {
    let decades = root_extent.max(1.0).log10() - 6.0;
    (3.0 + 1.5 * decades).clamp(3.0, 18.0) as f32
}

/// Marker color by depth in the frame tree. Purely a visual aid: the color
/// says how far down the tree a frame hangs, nothing about what it holds.
pub fn marker_color(tree_depth: usize) -> [f32; 4] {
    const COLORS: [[f32; 4]; 4] = [
        [1.0, 0.85, 0.6, 1.0],
        [0.55, 0.75, 1.0, 1.0],
        [0.6, 1.0, 0.65, 1.0],
        [1.0, 0.6, 0.9, 1.0],
    ];
    COLORS[tree_depth % COLORS.len()]
}

/// Color of the line from a frame to its parent.
pub const LINE_COLOR: [f32; 4] = [0.22, 0.28, 0.4, 1.0];

/// The near plane for a set of camera-axes positions: [`NEAR_FRACTION`] of
/// the distance to the nearest point in front of the camera and inside a
/// cone a little wider than the vertical field of view `fov_y` (radians), at least [`MIN_NEAR`], or
/// [`DEFAULT_NEAR`] when nothing is in front.
pub fn near_plane(
    points_in_camera_axes: impl IntoIterator<Item = Vec3>,
    aspect: f64,
    fov_y: f64,
) -> f64 {
    let half_y = 0.5 * fov_y;
    let half_x = (half_y.tan() * aspect.max(1.0)).atan();
    let cone = half_x.max(half_y) * 1.5;
    let cos_cone = cone.min(std::f64::consts::FRAC_PI_2).cos();
    let mut nearest = f64::INFINITY;
    for p in points_in_camera_axes {
        let d = p.length();
        if d > 0.0 && -p.z / d >= cos_cone && -p.z > 0.0 {
            nearest = nearest.min(d);
        }
    }
    if nearest.is_finite() {
        (nearest * NEAR_FRACTION).max(MIN_NEAR)
    } else {
        DEFAULT_NEAR
    }
}

fn to_f32(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// Builds the scene for the camera: a marker at every frame origin and a
/// line from each frame to its parent, all relative to the camera.
pub fn build_scene(system: &FrameSystem, camera: &Camera, aspect: f64) -> Scene {
    let tree = system.tree();
    let to_camera = camera.root_orientation(system).conjugate();
    let mut markers = Vec::with_capacity(tree.frames().len());
    let mut in_camera_axes = Vec::with_capacity(tree.frames().len());
    for f in tree.frames() {
        let rel = camera.relative(system, Vec3::zero(), f.frame_id);
        in_camera_axes.push(to_camera.rotate(rel));
        markers.push(Marker {
            frame_id: f.frame_id,
            position: to_f32(rel),
            size_px: marker_size_px(f.root_extent.value()),
            color: marker_color(tree.depth(f.frame_id)),
        });
    }
    let mut lines = Vec::new();
    for (i, f) in tree.frames().iter().enumerate() {
        if let Some(parent) = tree.parent(f.frame_id) {
            let p = tree
                .frames()
                .binary_search_by_key(&parent.frame_id, |g| g.frame_id)
                .expect("a parent is in the tree");
            for idx in [i, p] {
                lines.push(LineVertex {
                    position: markers[idx].position,
                    color: LINE_COLOR,
                });
            }
        }
    }
    // Column major rotation matrix from the camera conjugate quaternion.
    let c = |v: Vec3| to_camera.rotate(v);
    let (x, y, z) = (
        c(Vec3::new(1.0, 0.0, 0.0)),
        c(Vec3::new(0.0, 1.0, 0.0)),
        c(Vec3::new(0.0, 0.0, 1.0)),
    );
    let view_rotation = [
        [x.x as f32, x.y as f32, x.z as f32, 0.0],
        [y.x as f32, y.y as f32, y.z as f32, 0.0],
        [z.x as f32, z.y as f32, z.z as f32, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    Scene {
        mesh_mode: MeshMode::Surfaces,
        markers,
        lines,
        surfaces: Vec::new(),
        tiles: Vec::new(),
        volumes: Vec::new(),
        sprites: Vec::new(),
        lights: Vec::new(),
        view_rotation,
        near: near_plane(in_camera_axes, aspect, camera.fov_y) as f32,
        fov_y: camera.fov_y as f32,
        inside: None,
        light_shares: BTreeMap::new(),
        shade: crate::blockers::SceneShade::default(),
        gas: Vec::new(),
    }
}

/// Distance from a point to an axis aligned box, 0 inside.
fn box_distance(p: Vec3, lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let gap = |c: f64, l: f64, h: f64| (l - c).max(c - h).max(0.0);
    Vec3::new(
        gap(p.x, lo[0], hi[0]),
        gap(p.y, lo[1], hi[1]),
        gap(p.z, lo[2], hi[2]),
    )
    .length()
}

/// Columns of the rotation from `frame`'s axes into root axes.
fn frame_rotation(system: &FrameSystem, frame: u64) -> [[f32; 3]; 3] {
    let q = system.root_orientation(frame);
    let col = |v: Vec3| {
        let r = q.rotate(v);
        [r.x as f32, r.y as f32, r.z as f32]
    };
    [
        col(Vec3::new(1.0, 0.0, 0.0)),
        col(Vec3::new(0.0, 1.0, 0.0)),
        col(Vec3::new(0.0, 0.0, 1.0)),
    ]
}

/// The camera position in `frame`'s coordinates.
fn camera_in(system: &FrameSystem, camera: &Camera, frame: u64) -> Vec3 {
    system
        .root_orientation(frame)
        .conjugate()
        .rotate(system.relative(camera.position, camera.frame_id, Vec3::zero(), frame))
}

/// Adds the matter of a [`DrawList`] to a scene built by [`build_scene`]:
/// every mesh and volume placed relative to the camera, volumes sorted
/// farthest first, the lights, the sprites, and a near plane pulled in to
/// [`NEAR_FRACTION`] of the distance to the nearest mesh bounds or gas box
/// (at least [`MIN_NEAR`]) when that is closer than the markers.
pub fn add_matter(scene: &mut Scene, system: &FrameSystem, camera: &Camera, draw: &DrawList) {
    let mut nearest = f64::INFINITY;
    for mesh in &draw.meshes {
        let frame = mesh.key.frame_id;
        let offset = camera.relative(system, mesh.origin, frame);
        let cam = camera_in(system, camera, frame);
        nearest = nearest.min(box_distance(cam, mesh.bounds_min, mesh.bounds_max));
        let mut lights = [[0.0; 3]; MAX_LIGHTS];
        for (slot, l) in lights.iter_mut().zip(draw.lights_of(frame)) {
            *slot = l.position;
        }
        scene.surfaces.push(SurfaceDraw {
            mesh: mesh.clone(),
            offset: to_f32(offset),
            rotation: frame_rotation(system, frame),
            weight: draw.cell_weight(frame),
            lights,
        });
    }
    for tile in &draw.tiles {
        let g = &tile.geometry;
        let frame = g.key.frame_id;
        let a = tile.anchor.position;
        let offset = camera.relative(system, Vec3::new(a[0], a[1], a[2]), frame);
        let cam = camera_in(system, camera, frame);
        let (lo, hi) = g.drawn_bounds();
        nearest = nearest.min(box_distance(cam, lo, hi));
        let mut lights = [[0.0; 3]; MAX_LIGHTS];
        for (slot, l) in lights.iter_mut().zip(draw.lights_of(frame)) {
            *slot = l.position;
        }
        scene.tiles.push(TileDraw {
            tile: tile.clone(),
            offset: to_f32(offset),
            rotation: frame_rotation(system, frame),
            weight: draw.tile_weight(frame),
            lights,
        });
    }
    for grid in &draw.volumes {
        let frame = grid.key.frame_id;
        let offset = camera.relative(system, grid.origin, frame);
        let cam = camera_in(system, camera, frame);
        nearest = nearest.min(grid.distance_to(cam));
        let center = Vec3::new(
            0.5 * (grid.bounds_min[0] + grid.bounds_max[0]),
            0.5 * (grid.bounds_min[1] + grid.bounds_max[1]),
            0.5 * (grid.bounds_min[2] + grid.bounds_max[2]),
        );
        let mut lights = [[0.0; 3]; MAX_LIGHTS];
        for (slot, l) in lights.iter_mut().zip(draw.lights_of(frame)) {
            *slot = l.position;
        }
        let light_cell = draw.coarse.cells.get(&frame).map(|cell| LightCell {
            grid: Arc::clone(cell),
            offset: to_f32(camera.relative(system, cell.origin, frame)),
            local: to_f32(grid.origin - cell.origin),
        });
        scene.volumes.push(VolumeDraw {
            grid: grid.clone(),
            offset: to_f32(offset),
            rotation: frame_rotation(system, frame),
            weight: draw.cell_weight(frame),
            distance: (center - cam).length(),
            lights,
            light_cell,
        });
    }
    scene.volumes.sort_by(|a, b| {
        b.distance
            .total_cmp(&a.distance)
            .then(a.grid.key.cmp(&b.grid.key))
    });
    scene.sprites = draw.sprites.clone();
    scene.lights = draw.lights.clone();
    scene.light_shares = (draw.frame_lights.iter())
        .map(|(&frame, row)| {
            let mut shares = [0.0; MAX_LIGHTS];
            for ((s, slot), l) in shares.iter_mut().zip(&draw.lights).zip(row) {
                *s = crate::light::slot_share(slot, l);
            }
            (frame, shares)
        })
        .collect();
    scene.shade = place_shade(system, camera, draw, scene);
    scene.gas = place_gas(system, camera, draw);
    scene.inside = crate::inside::view(&scene.tiles, &scene.lights, &scene.light_shares, |frame| {
        let c = camera_in(system, camera, frame);
        [c.x, c.y, c.z]
    });
    if nearest.is_finite() {
        let near = (nearest * NEAR_FRACTION).max(MIN_NEAR) as f32;
        scene.near = scene.near.min(near);
    }
}

/// The gas of the draw list's frames placed relative to the camera, the
/// farthest first. A frame whose tiles are not drawn has no gas drawn.
fn place_gas(system: &FrameSystem, camera: &Camera, draw: &DrawList) -> Vec<GasDraw> {
    let mut out: Vec<GasDraw> = (draw.gas.iter())
        .filter(|g| {
            draw.tiles
                .iter()
                .any(|t| t.geometry.key.frame_id == g.frame_id)
        })
        .map(|g| {
            let frame = g.frame_id;
            let o = camera.relative(system, Vec3::zero(), frame);
            let mut lights = [[0.0; 3]; MAX_LIGHTS];
            for (slot, l) in lights.iter_mut().zip(draw.lights_of(frame)) {
                *slot = l.position;
            }
            let low = (draw.coarse.matter.iter())
                .find(|m| m.frame_id == frame)
                .and_then(|m| {
                    (m.data.iter())
                        .filter(|&&v| v > crate::blockers::NO_TOP)
                        .map(|&v| f64::from(v))
                        .reduce(f64::min)
                })
                .unwrap_or(0.0);
            GasDraw {
                gas: Arc::clone(g),
                origin: [o.x, o.y, o.z],
                rotation: frame_rotation(system, frame).map(|c| c.map(f64::from)),
                lights,
                low,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        (b.distance().total_cmp(&a.distance())).then(a.gas.frame_id.cmp(&b.gas.frame_id))
    });
    out
}

/// What blocks light in the scene ([`crate::blockers::choose`]): every
/// frame's coarse matter placed relative to the camera, and the frames
/// with surfaces, surface tiles, or volumes lit by the draw list's lights.
fn place_shade(
    system: &FrameSystem,
    camera: &Camera,
    draw: &DrawList,
    scene: &Scene,
) -> crate::blockers::SceneShade {
    use crate::blockers::{choose, LitFrame, Placed};
    let coarse = &draw.coarse;
    if scene.lights.is_empty() || coarse.matter.is_empty() {
        return crate::blockers::SceneShade {
            radii: core::array::from_fn(|i| coarse.radii.get(i).copied().unwrap_or(0.0)),
            ..Default::default()
        };
    }
    let place = |frame: u64| {
        let o = camera.relative(system, Vec3::zero(), frame);
        let r = frame_rotation(system, frame).map(|c| c.map(f64::from));
        ([o.x, o.y, o.z], r)
    };
    let matter: Vec<Placed> = (coarse.matter.iter())
        .map(|m| {
            let (origin, rotation) = place(m.frame_id);
            Placed {
                matter: Arc::clone(m),
                origin,
                rotation,
            }
        })
        .collect();
    let mut frames: Vec<u64> = (scene.surfaces.iter().map(|d| d.mesh.key.frame_id))
        .chain(scene.tiles.iter().map(|d| d.tile.geometry.key.frame_id))
        .chain(scene.volumes.iter().map(|d| d.grid.key.frame_id))
        .collect();
    frames.sort_unstable();
    frames.dedup();
    let lit: Vec<LitFrame> = frames
        .into_iter()
        .map(|frame| {
            let (origin, rotation) = place(frame);
            let (c, radius) = coarse.balls.get(&frame).copied().unwrap_or(([0.0; 3], 0.0));
            let center = core::array::from_fn(|k| {
                origin[k] + c[0] * rotation[0][k] + c[1] * rotation[1][k] + c[2] * rotation[2][k]
            });
            LitFrame {
                frame_id: frame,
                center,
                radius,
                rotation,
                lights: (draw.lights_of(frame).iter())
                    .map(|l| l.position.map(f64::from))
                    .collect(),
            }
        })
        .collect();
    let light_frames: Vec<u64> = draw.lights.iter().map(|l| l.frame_id).collect();
    choose(&matter, &lit, &light_frames, &coarse.radii)
}

/// The scene as `seen` sees it: frame markers plus the world's drawn
/// cells, lights, and far field sprites, every frame at its retarded state
/// and every lit frame lit from its emitters' retarded positions
/// ([`crate::seen`], `space-model.md` section 6.4).
pub fn matter_scene(world: &mut World, seen: &Seen, size: (u32, u32), now: f64) -> Scene {
    let draw = world.draw_list(seen, size, now);
    scene_with(&draw, seen, size)
}

/// The scene as `seen` sees it with a draw list already built (by
/// [`World::step`]): frame markers plus the list's cells, lights, and
/// sprites.
pub fn scene_with(draw: &DrawList, seen: &Seen, size: (u32, u32)) -> Scene {
    let aspect = f64::from(size.0.max(1)) / f64::from(size.1.max(1));
    let (system, camera) = (seen.system(), seen.camera());
    let mut scene = build_scene(system, camera, aspect);
    add_matter(&mut scene, system, camera, draw);
    scene
}

/// The right handed reversed-z perspective projection with an infinite far
/// plane, column major, for clip depth from 0 to 1: a point at view depth
/// `-z` gets clip `z = near` and `w = z`, so its depth is `near / z`.
pub fn reversed_infinite_projection(fov_y: f32, aspect: f32, near: f32) -> glam::Mat4 {
    let f = 1.0 / (0.5 * fov_y).tan();
    glam::Mat4::from_cols(
        glam::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, f, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 0.0, -1.0),
        glam::Vec4::new(0.0, 0.0, near, 0.0),
    )
}

impl Scene {
    /// The reversed-z infinite projection times the view rotation, column
    /// major: what the shaders multiply camera-relative positions by.
    pub fn view_projection(&self, aspect: f32) -> glam::Mat4 {
        reversed_infinite_projection(self.fov_y, aspect, self.near)
            * glam::Mat4::from_cols_array_2d(&self.view_rotation)
    }

    /// Projects a camera-relative position to pixel coordinates (origin top
    /// left), or `None` when it is behind the camera.
    pub fn project(&self, position: [f32; 3], width: u32, height: u32) -> Option<(f32, f32)> {
        let clip = self.view_projection(width as f32 / height as f32)
            * glam::Vec4::new(position[0], position[1], position[2], 1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some((
            (ndc.x * 0.5 + 0.5) * width as f32,
            (0.5 - ndc.y * 0.5) * height as f32,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::FIELD_OF_VIEW_Y;

    #[test]
    fn marker_sizes_are_logarithmic_and_bounded() {
        assert_eq!(marker_size_px(1.0e6), 3.0);
        assert_eq!(marker_size_px(1.0e8), 6.0);
        assert_eq!(marker_size_px(1.0e2), 3.0);
        assert_eq!(marker_size_px(1.0e30), 18.0);
    }

    #[test]
    fn projection_is_reversed_and_infinite() {
        let p = reversed_infinite_projection(1.0, 2.0, 0.5);
        let depth = |z: f32| {
            let c = p * glam::Vec4::new(0.0, 0.0, -z, 1.0);
            c.z / c.w
        };
        assert_eq!(depth(0.5), 1.0);
        assert_eq!(depth(1.0), 0.5);
        assert!(depth(1.0e30) > 0.0 && depth(1.0e30) < 1.0e-29);
    }

    #[test]
    fn near_plane_from_nearest_visible_point() {
        let pts = [
            Vec3::new(0.0, 0.0, -100.0),
            Vec3::new(0.0, 0.0, 10.0), // behind
            Vec3::new(0.0, 0.0, -40.0),
        ];
        assert_eq!(near_plane(pts, 16.0 / 9.0, FIELD_OF_VIEW_Y), 20.0);
        assert_eq!(
            near_plane([Vec3::new(0.0, 0.0, 5.0)], 1.0, FIELD_OF_VIEW_Y),
            DEFAULT_NEAR
        );
        assert_eq!(
            near_plane([Vec3::new(0.0, 0.0, -1.0e-9)], 1.0, FIELD_OF_VIEW_Y),
            MIN_NEAR
        );
    }
}
