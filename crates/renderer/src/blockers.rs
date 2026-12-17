//! What blocks light, ready for the shaders (`rendering.md` section 9
//! item 3 and the first sentence of item 4, `space-model.md` 6.4 "Matter
//! between"). The reference is [`crate::reference::visibility`].
//!
//! # The coarse matter
//!
//! Each frame's matter at coarse precision is one [`CoarseMatter`]: for a
//! frame with surface tiles, the tops of its six tiles of level
//! [`LIGHT_LEVEL`] (`6 * 65^2` heights, meters above the reference
//! ellipsoid, the highest of the base and of every shown solid and fluid
//! sheet present, [`NO_TOP`] for a face whose tile is not held); for any
//! other frame, the signed distance, meters, to the level set
//! `occupancy = 0.5` of the solid and fluid samples of its depth-0 cell,
//! negative inside, at the sample centers of the cell padded by one
//! sample of zero occupancy each way and at the points halfway between
//! them (`(2n + 3)^3` values, x fastest; the occupancy there trilinear
//! between the centers, as the reference reads it). The
//! distance is found from the points where the occupancy crosses one half
//! along the lines between neighbouring sample centers, carried to every
//! sample by two sweeps each way over its 26 neighbours (a vector distance
//! transform); a shader reads it trilinear and adds the distance to the
//! padded grid for a point beyond it.
//!
//! All the frames' values lie one after another in one storage buffer
//! (`render::gpu`), uploaded again only when the set of [`CoarseMatter`]
//! of a scene changes: a frame's is built again when a level-0 tile, one
//! of its sheets, the hidden layers, or its depth-0 cell changes
//! (`crate::world`).
//!
//! # The share of the disc on the GPU
//!
//! The shader does not test lines to many points of the disc. It follows
//! the one line from the point to the light's center, through the ball
//! around the frame's matter widened by the cone's radius at its far side
//! (a line that passes just outside the matter but within one cone radius
//! of it still has part of the disc behind the matter), and at each point
//! along it at distance `s` takes the clearance `c` (the height above the
//! top for a frame with surface tiles, the signed distance for a cell)
//! over the radius `r = R' s / d` of the cone of lines from the point to
//! the disc (`R' = R d / sqrt(d^2 - R^2)`, as the reference's disc). With
//! `x = c / r` held to `-1 ..= 1`, the share of the disc on the open side
//! of a straight edge at that offset is
//! `A(x) = 1/2 + (x sqrt(1 - x^2) + asin x) / pi`. The points are spaced
//! as the reference's (a quarter of a quad of level [`LIGHT_LEVEL`], half
//! a sample edge) or by half the clearance where it is larger, at most
//! [`MAX_STEPS`] per frame and line. At the point with the least `x`, the
//! clearance is read again one cone radius (or the coarse matter's
//! resolution, [`CoarseMatter::resolution`], if longer) before and after
//! it, and its second difference `c''` gives the edge's
//! radius of curvature across the line, `rho = 1 / c'' - c` (exact for a
//! ball and for the horizon of a ball). The frame's share is then the
//! part of the disc outside a circle of radius `rho` whose center is
//! `c + rho` from the line, or `A(x)` where `c''` is not above 0 or `rho`
//! is over [`STRAIGHT`] cone radii. `V` is the least share over every
//! candidate frame, taken as 0 or 1 within [`SHARE_SNAP`] of them. For a
//! straight edge or a ball this is the reference's share; the tests
//! measure the rest. [`visibility`] is the same computation in `f64` on
//! the CPU, for the tests.
//!
//! The rules of the reference for a point in matter hold: a point below a
//! frame's coarse top is lifted along the normal onto it first; the first
//! stretch of the line inside a cell frame's matter, up to one sample edge
//! long, is not counted.
//!
//! # Which frames are tested
//!
//! [`choose`] picks on the CPU, per lit frame and light, the frames whose
//! bounding ball comes within the lit frame's own ball of the segment from
//! the lit frame's center to the light (as the frame receives it), and
//! always the lit frame itself. A light's own frame is never tested
//! against its own light: its matter is the light. A point whose frame has
//! no candidate for a light pays for no test. At most [`MAX_BLOCKERS`]
//! frames are placed in a scene, the nearest the camera.

use crate::reference::{self, CellMatter, Matter, Placement, Tops, LIGHT_LEVEL};
use gx_core::key::SurfaceKey;
use gx_core::matter::{Section, State};
use gx_core::surface::{TILE_QUADS, TILE_VERTICES, VERTEX_COUNT};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The most frames whose matter a scene tests lines against.
pub const MAX_BLOCKERS: usize = 8;

/// The most points tested along one line against one frame.
pub const MAX_STEPS: u32 = 96;

/// The value of a face with no tile held: nothing hides there.
pub const NO_TOP: f32 = -3.0e38;

/// A share of the disc within this of 0 or 1 is taken as 0 or 1: one of
/// the reference's 256 points over the disc, the finest share it tells.
pub const SHARE_SNAP: f64 = 1.0 / 256.0;

/// The number of lights a scene draws with (`crate::light::MAX_LIGHTS`).
const LIGHTS: usize = crate::light::MAX_LIGHTS;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add_scaled(a: V3, b: V3, s: f64) -> V3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// What one frame's coarse matter is.
#[derive(Clone, Debug)]
pub enum CoarseShape {
    /// A frame with surface tiles: its tops at [`LIGHT_LEVEL`].
    Tops {
        /// The reference ellipsoid's radius in frame x and y, meters.
        radius_xy: f64,
        /// The reference ellipsoid's radius along frame z, meters.
        radius_z: f64,
        /// The highest top held, meters above the ellipsoid.
        highest: f64,
    },
    /// Any other frame: its depth-0 cell.
    Cell {
        /// The cell, for the reference.
        section: Arc<Section>,
        /// The cell's lowest corner, frame coordinates, meters.
        origin: V3,
        /// The cell's edge, meters.
        edge: f64,
        /// Samples per edge.
        n: usize,
    },
}

/// One frame's matter at coarse precision as the shaders read it (module
/// docs).
#[derive(Clone, Debug)]
pub struct CoarseMatter {
    /// The frame.
    pub frame_id: u64,
    /// What it is.
    pub shape: CoarseShape,
    /// The values the shader reads (module docs).
    pub data: Vec<f32>,
}

impl CoarseMatter {
    /// Bytes of the values' heap (a cell's section is the cell cache's and
    /// not counted here).
    pub fn heap_bytes(&self) -> u64 {
        4 * self.data.len() as u64
    }

    /// The tops of a frame with surface tiles: per face, its level-0
    /// tile's `65^2` tops in the order of `matter-format.md` 10.3, or
    /// `None` where the tile is not held. `None` when no face is held.
    pub fn tops(
        frame_id: u64,
        radius_xy: f64,
        radius_z: f64,
        faces: &[Option<Vec<f32>>; 6],
    ) -> Option<CoarseMatter> {
        let mut data = Vec::with_capacity(6 * VERTEX_COUNT);
        let mut highest: Option<f64> = None;
        for face in faces {
            match face {
                Some(top) if top.len() == VERTEX_COUNT => {
                    for &h in top {
                        highest = Some(highest.map_or(f64::from(h), |m| m.max(f64::from(h))));
                    }
                    data.extend_from_slice(top);
                }
                _ => data.extend(std::iter::repeat_n(NO_TOP, VERTEX_COUNT)),
            }
        }
        Some(CoarseMatter {
            frame_id,
            shape: CoarseShape::Tops {
                radius_xy,
                radius_z,
                highest: highest?,
            },
            data,
        })
    }

    /// The level set of a frame's depth-0 cell `section`: `None` when no
    /// sample is solid or fluid.
    pub fn cell(frame_id: u64, section: Arc<Section>) -> Option<CoarseMatter> {
        let samples = section.samples()?;
        let n = usize::from(section.resolution());
        let m = n + 2;
        let mut occ = vec![0.0f64; m * m * m];
        let mut any = false;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = x + n * (y + n * z);
                    let o = match samples.state(i) {
                        State::Solid | State::Fluid => samples.occupancy(i).value(),
                        _ => 0.0,
                    };
                    any |= o > 0.5;
                    occ[(x + 1) + m * ((y + 1) + m * (z + 1))] = o;
                }
            }
        }
        if !any {
            return None;
        }
        let o = section.origin();
        let edge = section.edge().value();
        let step = edge / n as f64;
        // The trilinear occupancy at half a sample's spacing.
        let fine = 2 * m - 1;
        let mut fine_occ = vec![0.0f64; fine * fine * fine];
        for z in 0..fine {
            for y in 0..fine {
                for x in 0..fine {
                    let mut sum = 0.0;
                    for (dx, dy, dz) in [
                        (0, 0, 0),
                        (1, 0, 0),
                        (0, 1, 0),
                        (1, 1, 0),
                        (0, 0, 1),
                        (1, 0, 1),
                        (0, 1, 1),
                        (1, 1, 1),
                    ] {
                        let at = |k: usize, d: usize| ((k + d) / 2).min(m - 1);
                        let weight = |k: usize, d: usize| {
                            if k.is_multiple_of(2) {
                                if d == 0 {
                                    1.0
                                } else {
                                    0.0
                                }
                            } else {
                                0.5
                            }
                        };
                        let w = weight(x, dx) * weight(y, dy) * weight(z, dz);
                        if w > 0.0 {
                            sum += w * occ[at(x, dx) + m * (at(y, dy) + m * at(z, dz))];
                        }
                    }
                    fine_occ[x + fine * (y + fine * z)] = sum;
                }
            }
        }
        let data = distance_field(&fine_occ, fine)
            .into_iter()
            .map(|d| (d * 0.5 * step) as f32)
            .collect();
        Some(CoarseMatter {
            frame_id,
            shape: CoarseShape::Cell {
                section,
                origin: [o.x, o.y, o.z],
                edge,
                n,
            },
            data,
        })
    }

    /// The ball holding all of the matter, frame coordinates: center and
    /// radius (as the reference bounds it).
    pub fn bound(&self) -> (V3, f64) {
        match &self.shape {
            CoarseShape::Tops {
                radius_xy,
                radius_z,
                highest,
            } => ([0.0; 3], radius_xy.max(*radius_z) + highest.max(0.0)),
            CoarseShape::Cell { origin, edge, .. } => {
                let half = 0.5 * edge;
                (origin.map(|o| o + half), half * 3f64.sqrt())
            }
        }
    }

    /// The spacing of the points a line is tested at, meters (as the
    /// reference's).
    pub fn spacing(&self) -> f64 {
        match &self.shape {
            CoarseShape::Tops {
                radius_xy,
                radius_z,
                ..
            } => {
                let quad = 2.0 * radius_xy.min(*radius_z)
                    / ((TILE_QUADS as f64) * (1u64 << LIGHT_LEVEL) as f64)
                    / 3.0;
                quad / 4.0
            }
            CoarseShape::Cell { edge, n, .. } => edge / *n as f64 / 2.0,
        }
    }

    /// The finest shape the coarse matter holds, meters: a sample edge
    /// of a cell, the shortest quad edge of a frame with surface tiles
    /// (four times [`CoarseMatter::spacing`] or two times, as the
    /// reference spaces its points). Shapes finer than that cast no
    /// shadow (`rendering.md` section 9 item 3), so the curvature of an
    /// edge is not measured over less.
    pub fn resolution(&self) -> f64 {
        match &self.shape {
            CoarseShape::Tops { .. } => 4.0 * self.spacing(),
            CoarseShape::Cell { .. } => 2.0 * self.spacing(),
        }
    }

    /// The same matter for the reference.
    pub fn matter(&self) -> Matter {
        match &self.shape {
            CoarseShape::Tops {
                radius_xy,
                radius_z,
                ..
            } => {
                let mut tops = Tops::new(self.frame_id, *radius_xy, *radius_z);
                for face in 0..6u8 {
                    let grid = &self.data[usize::from(face) * VERTEX_COUNT..][..VERTEX_COUNT];
                    if grid[0] == NO_TOP {
                        continue;
                    }
                    let key = SurfaceKey {
                        frame_id: self.frame_id,
                        face,
                        level: 0,
                        x: 0,
                        y: 0,
                    };
                    tops.insert_grid(key, grid.to_vec());
                }
                Matter::Surface(Arc::new(tops))
            }
            CoarseShape::Cell { section, .. } => {
                Matter::Cell(CellMatter::new(section).expect("a cell with matter has samples"))
            }
        }
    }

    /// The clearance at `q` (frame coordinates), meters: the height above
    /// the top (a frame with surface tiles) or the signed distance (a
    /// cell); negative in the matter. With it, for a frame with surface
    /// tiles, the normal of the ellipsoid there. `None` where nothing is
    /// held. The shader's `clearance` in `f64`.
    pub fn clearance(&self, q: V3) -> Option<(f64, V3)> {
        match &self.shape {
            CoarseShape::Tops {
                radius_xy,
                radius_z,
                ..
            } => {
                let (a, c) = (*radius_xy, *radius_z);
                let r = length(q);
                if r <= 0.0 {
                    return None;
                }
                let u = q.map(|v| v / r);
                let rho =
                    1.0 / ((u[0] * u[0] + u[1] * u[1]) / (a * a) + u[2] * u[2] / (c * c)).sqrt();
                let g = [q[0] / (a * a), q[1] / (a * a), q[2] / (c * c)];
                let nrm = g.map(|v| v / length(g));
                let h = (r - rho) * dot(u, nrm);
                let foot = add_scaled(q, nrm, -h);
                let mut best = (0u8, f64::MIN);
                for face in 0..6u8 {
                    let dn = dot(foot, gx_core::surface::face_axes(face).0);
                    if dn > best.1 {
                        best = (face, dn);
                    }
                }
                let (face, dn) = best;
                if dn <= 0.0 {
                    return None;
                }
                let (_, fu, fv) = gx_core::surface::face_axes(face);
                let s = (dot(foot, fu) / dn).clamp(-1.0, 1.0);
                let t = (dot(foot, fv) / dn).clamp(-1.0, 1.0);
                let quads = TILE_QUADS as f64;
                let (gi, gj) = (0.5 * (s + 1.0) * quads, 0.5 * (t + 1.0) * quads);
                let (i0, j0) = (
                    gi.floor().clamp(0.0, quads - 1.0),
                    gj.floor().clamp(0.0, quads - 1.0),
                );
                let (fi, fj) = (gi - i0, gj - j0);
                let base = usize::from(face) * VERTEX_COUNT;
                let at = |i: f64, j: f64| self.data[base + i as usize + TILE_VERTICES * j as usize];
                let corners = [
                    at(i0, j0),
                    at(i0 + 1.0, j0),
                    at(i0, j0 + 1.0),
                    at(i0 + 1.0, j0 + 1.0),
                ];
                if corners[0] == NO_TOP {
                    return None;
                }
                let c = corners.map(f64::from);
                let low = c[0] + (c[1] - c[0]) * fi;
                let high = c[2] + (c[3] - c[2]) * fi;
                let top = low + (high - low) * fj;
                Some((h - top, nrm))
            }
            CoarseShape::Cell {
                origin, edge, n, ..
            } => {
                let m = 2 * n + 3;
                let step = 0.5 * edge / *n as f64;
                let last = (m - 1) as f64;
                let g: V3 = core::array::from_fn(|k| (q[k] - origin[k]) / step + 1.0);
                let held = g.map(|x| x.clamp(0.0, last));
                let beyond = length(sub(g, held)) * step;
                let base = held.map(|x| x.floor().min(last - 1.0));
                let f: V3 = core::array::from_fn(|k| held[k] - base[k]);
                let at = |x: f64, y: f64, z: f64| {
                    f64::from(self.data[x as usize + m * (y as usize + m * z as usize)])
                };
                let mut sum = 0.0;
                for corner in 0..8 {
                    let d = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
                    let mut w = 1.0;
                    for k in 0..3 {
                        w *= if d[k] == 1 { f[k] } else { 1.0 - f[k] };
                    }
                    sum += w * at(
                        base[0] + d[0] as f64,
                        base[1] + d[1] as f64,
                        base[2] + d[2] as f64,
                    );
                }
                Some((sum + beyond, [0.0; 3]))
            }
        }
    }

    /// True for a cell frame.
    fn is_cell(&self) -> bool {
        matches!(self.shape, CoarseShape::Cell { .. })
    }

    /// The sample edge of a cell frame, meters; 0 for a frame with
    /// surface tiles.
    fn sample_edge(&self) -> f64 {
        match &self.shape {
            CoarseShape::Cell { edge, n, .. } => edge / *n as f64,
            CoarseShape::Tops { .. } => 0.0,
        }
    }
}

/// The signed distance, in sample edges, from each center of the padded
/// grid `occ` (`m^3`, x fastest) to the level set `occupancy = 0.5`,
/// negative inside (module docs).
fn distance_field(occ: &[f64], m: usize) -> Vec<f64> {
    let idx = |x: usize, y: usize, z: usize| x + m * (y + m * z);
    let mut near: Vec<Option<V3>> = vec![None; m * m * m];
    let pos = |x: usize, y: usize, z: usize| [x as f64, y as f64, z as f64];
    let offer = |near: &mut Vec<Option<V3>>, i: usize, p: V3, at: V3| {
        let d = length(sub(p, at));
        if near[i].is_none_or(|q| length(sub(q, at)) > d) {
            near[i] = Some(p);
        }
    };
    for z in 0..m {
        for y in 0..m {
            for x in 0..m {
                let a = idx(x, y, z);
                for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                    let (bx, by, bz) = (x + dx, y + dy, z + dz);
                    if bx >= m || by >= m || bz >= m {
                        continue;
                    }
                    let b = idx(bx, by, bz);
                    let (oa, ob) = (occ[a] - 0.5, occ[b] - 0.5);
                    if (oa > 0.0) == (ob > 0.0) {
                        continue;
                    }
                    let t = oa / (oa - ob);
                    let (pa, pb) = (pos(x, y, z), pos(bx, by, bz));
                    let p = add_scaled(pa, sub(pb, pa), t);
                    offer(&mut near, a, p, pa);
                    offer(&mut near, b, p, pb);
                }
            }
        }
    }
    let mut offsets = Vec::new();
    for dz in -1i64..=1 {
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                if (dz, dy, dx) < (0, 0, 0) {
                    offsets.push((dx, dy, dz));
                }
            }
        }
    }
    let mi = m as i64;
    for _ in 0..2 {
        for sign in [1i64, -1] {
            let range: Vec<i64> = if sign == 1 {
                (0..mi).collect()
            } else {
                (0..mi).rev().collect()
            };
            for &z in &range {
                for &y in &range {
                    for &x in &range {
                        let at = [x as f64, y as f64, z as f64];
                        let i = idx(x as usize, y as usize, z as usize);
                        for &(dx, dy, dz) in &offsets {
                            let (nx, ny, nz) = (x + sign * dx, y + sign * dy, z + sign * dz);
                            if nx < 0 || ny < 0 || nz < 0 || nx >= mi || ny >= mi || nz >= mi {
                                continue;
                            }
                            if let Some(p) = near[idx(nx as usize, ny as usize, nz as usize)] {
                                offer(&mut near, i, p, at);
                            }
                        }
                    }
                }
            }
        }
    }
    (0..m * m * m)
        .map(|i| {
            let (x, y, z) = (i % m, (i / m) % m, i / (m * m));
            let d = near[i].map_or(m as f64, |p| length(sub(p, pos(x, y, z))));
            if occ[i] > 0.5 {
                -d
            } else {
                d
            }
        })
        .collect()
}

/// One frame's coarse matter placed in the camera's coordinates.
#[derive(Clone, Debug)]
pub struct Placed {
    /// The matter.
    pub matter: Arc<CoarseMatter>,
    /// The frame's origin relative to the camera, root axes, meters.
    pub origin: V3,
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [V3; 3],
}

impl PartialEq for Placed {
    /// The same matter (the same allocation) in the same place.
    fn eq(&self, other: &Placed) -> bool {
        Arc::ptr_eq(&self.matter, &other.matter)
            && self.origin == other.origin
            && self.rotation == other.rotation
    }
}

impl Placed {
    /// `p` (camera coordinates) in frame coordinates.
    pub fn to_frame(&self, p: V3) -> V3 {
        let d = sub(p, self.origin);
        self.rotation.map(|a| dot(a, d))
    }

    /// The direction `v` (frame axes) in root axes.
    pub fn to_root(&self, v: V3) -> V3 {
        core::array::from_fn(|k| {
            v[0] * self.rotation[0][k] + v[1] * self.rotation[1][k] + v[2] * self.rotation[2][k]
        })
    }

    /// The bounding ball in camera coordinates: center and radius.
    pub fn ball(&self) -> (V3, f64) {
        let (c, r) = self.matter.bound();
        (add_scaled(self.origin, self.to_root(c), 1.0), r)
    }

    /// The same frame for the reference.
    pub fn blocker(&self) -> reference::Blocker {
        reference::Blocker {
            placement: Placement {
                origin: self.origin,
                axes: self.rotation,
            },
            matter: self.matter.matter(),
        }
    }
}

/// A frame lit by the scene's lights, as [`choose`] reads it.
#[derive(Clone, Debug)]
pub struct LitFrame {
    /// The frame.
    pub frame_id: u64,
    /// Center of a ball holding its matter, camera coordinates, meters.
    pub center: V3,
    /// That ball's radius, meters.
    pub radius: f64,
    /// Columns of the rotation from the frame axes into root axes.
    pub rotation: [V3; 3],
    /// Where each of the scene's lights is as the frame receives it,
    /// camera coordinates, meters.
    pub lights: Vec<V3>,
}

/// What one lit frame's points test against (module docs), and what the
/// redraw rule compares.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameShade {
    /// Per light, the bits of the scene's blockers to test.
    pub masks: [u32; LIGHTS],
    /// Per light, the unit direction from the frame's center to the light
    /// in the frame's own axes.
    pub own: [V3; LIGHTS],
    /// Per light and blocker, the angle, radians, at the frame's center
    /// between the light and the blocker's center (0 for its own and for
    /// blockers not tested).
    pub between: [[f64; MAX_BLOCKERS]; LIGHTS],
    /// Per light, the angular radius, radians, of its disc from the
    /// frame's center.
    pub alpha: [f64; LIGHTS],
}

/// What blocks light in one scene: the placed frames, the lights' disc
/// radii, and what each lit frame tests (module docs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneShade {
    /// At most [`MAX_BLOCKERS`] frames, in frame id order.
    pub blockers: Vec<Placed>,
    /// Per light of the scene, the disc radius, meters
    /// ([`crate::farfield::matter_radius`] of its frame's depth-0 cell).
    pub radii: [f64; LIGHTS],
    /// Per lit frame.
    pub frames: BTreeMap<u64, FrameShade>,
}

impl SceneShade {
    /// The reference's scene of the same blockers.
    pub fn reference_blockers(&self) -> Vec<reference::Blocker> {
        self.blockers.iter().map(Placed::blocker).collect()
    }
}

/// True when the segment from `a` to `b` comes within `r` of `c`.
fn segment_near(a: V3, b: V3, c: V3, r: f64) -> bool {
    let d = sub(b, a);
    let dd = dot(d, d);
    let t = if dd > 0.0 {
        (dot(sub(c, a), d) / dd).clamp(0.0, 1.0)
    } else {
        0.0
    };
    length(sub(add_scaled(a, d, t), c)) <= r
}

fn angle(a: V3, b: V3) -> f64 {
    let (la, lb) = (length(a), length(b));
    if la <= 0.0 || lb <= 0.0 {
        return 0.0;
    }
    (dot(a, b) / (la * lb)).clamp(-1.0, 1.0).acos()
}

/// Picks the blockers each lit frame's points test, per light (module
/// docs): `matter` every frame's coarse matter placed, `lit` the lit
/// frames, `light_frames` and `radii` each light's frame and disc radius.
pub fn choose(
    matter: &[Placed],
    lit: &[LitFrame],
    light_frames: &[u64],
    radii: &[f64],
) -> SceneShade {
    let balls: Vec<(V3, f64)> = matter.iter().map(Placed::ball).collect();
    let candidate = |f: &LitFrame, l: usize, b: usize| {
        let id = matter[b].matter.frame_id;
        if id == f.frame_id {
            return true;
        }
        if light_frames.get(l) == Some(&id) {
            return false;
        }
        let Some(&to) = f.lights.get(l) else {
            return false;
        };
        segment_near(f.center, to, balls[b].0, balls[b].1 + f.radius)
    };
    let mut wanted: Vec<usize> = (0..matter.len())
        .filter(|&b| {
            lit.iter()
                .any(|f| (0..f.lights.len().min(LIGHTS)).any(|l| candidate(f, l, b)))
        })
        .collect();
    if wanted.len() > MAX_BLOCKERS {
        wanted.sort_by(|&a, &b| {
            length(balls[a].0)
                .total_cmp(&length(balls[b].0))
                .then(matter[a].matter.frame_id.cmp(&matter[b].matter.frame_id))
        });
        wanted.truncate(MAX_BLOCKERS);
    }
    wanted.sort_by_key(|&b| matter[b].matter.frame_id);
    let mut shade = SceneShade {
        blockers: wanted.iter().map(|&b| matter[b].clone()).collect(),
        ..SceneShade::default()
    };
    for (slot, r) in shade.radii.iter_mut().zip(radii) {
        *slot = *r;
    }
    for f in lit {
        let mut fs = FrameShade::default();
        for l in 0..f.lights.len().min(LIGHTS) {
            let to = sub(f.lights[l], f.center);
            let d = length(to);
            for (slot, &b) in wanted.iter().enumerate() {
                if !candidate(f, l, b) {
                    continue;
                }
                fs.masks[l] |= 1 << slot;
                if matter[b].matter.frame_id != f.frame_id {
                    fs.between[l][slot] = angle(to, sub(balls[b].0, f.center));
                }
            }
            if d > 0.0 {
                let u = to.map(|v| v / d);
                fs.own[l] = f.rotation.map(|a| dot(a, u));
                fs.alpha[l] = (radii.get(l).copied().unwrap_or(0.0) / d).min(1.0).asin();
            }
        }
        shade.frames.insert(f.frame_id, fs);
    }
    shade
}

/// The share of a disc on the open side of a straight edge at offset `x`
/// (in disc radii, positive toward the open side), `x` held to `-1 ..= 1`.
pub fn segment_share(x: f64) -> f64 {
    let x = x.clamp(-1.0, 1.0);
    0.5 + (x * (1.0 - x * x).sqrt() + x.asin()) / std::f64::consts::PI
}

/// The share `V` of the disc of a light at `light` (camera coordinates)
/// of radius `radius` that the blockers of `mask` leave seen from `p`, as
/// the shader computes it (module docs), in `f64`.
pub fn visibility(blockers: &[Placed], mask: u32, p: V3, light: V3, radius: f64) -> f64 {
    let in_mask = |b: usize| mask & (1 << b) != 0;
    // A point below a frame's coarse top is lifted onto it.
    let mut p = p;
    for (b, placed) in blockers.iter().enumerate() {
        if !in_mask(b) || placed.matter.is_cell() {
            continue;
        }
        if let Some((c, n)) = placed.matter.clearance(placed.to_frame(p)) {
            if c < 0.0 {
                p = add_scaled(p, placed.to_root(n), -c);
            }
        }
    }
    let to = sub(light, p);
    let d = length(to);
    if d <= radius {
        return 1.0;
    }
    let u = to.map(|v| v / d);
    let disc = radius * d / (d * d - radius * radius).sqrt();
    let mut v: f64 = 1.0;
    for (b, placed) in blockers.iter().enumerate() {
        if !in_mask(b) {
            continue;
        }
        let (center, r) = placed.ball();
        // The ball around the frame's matter widened by the cone's radius
        // at its far side: a line that passes just outside the matter but
        // within one cone radius of it still has part of the disc behind
        // the matter (without this a frame whose cone at the matter is
        // wider than the ball's margin lost its outer penumbra).
        let reach = r + disc * (length(sub(p, center)) + r).min(d) / d;
        let Some((s0, s1)) = clip_ball(p, u, d, center, reach) else {
            continue;
        };
        let spacing = placed.matter.spacing();
        let skip = placed.matter.sample_edge();
        let spread = ((s1 - s0) / f64::from(MAX_STEPS)).max(spacing);
        let mut s = s0.max(0.5 * spacing);
        let mut leading = true;
        let mut steps = 0;
        // The point with the least clearance over cone radius: distance
        // along the line, clearance, and their ratio.
        let mut critical: Option<(f64, f64, f64)> = None;
        while s <= s1 && steps < MAX_STEPS {
            steps += 1;
            let q = add_scaled(p, u, s);
            let Some((c, _)) = placed.matter.clearance(placed.to_frame(q)) else {
                s += spread;
                continue;
            };
            if leading && c < 0.0 && s <= skip {
                s += spread;
                continue;
            }
            leading = false;
            let x = c / (disc * s / d).max(1e-30);
            if critical.is_none_or(|k| x < k.2) {
                critical = Some((s, c, x));
            }
            s += spread.max(0.5 * c);
        }
        let Some((sc, c, x)) = critical else {
            continue;
        };
        // The edge's curvature over one cone radius either side.
        let cone = (disc * sc / d).max(1e-30);
        let h = cone.max(placed.matter.resolution());
        let around = |t: f64| {
            (placed
                .matter
                .clearance(placed.to_frame(add_scaled(p, u, t))))
            .map(|(c, _)| c)
        };
        let share = match (around(sc - h), around(sc + h)) {
            (Some(a), Some(b)) if sc > h => curved_share((sc - h, a), (sc, c), (sc + h, b), cone),
            _ => segment_share(x),
        };
        v = v.min(share);
    }
    snap(v)
}

/// The share of a disc of radius `cone` around the point `m` of a line
/// (distance along it, clearance) left open by matter whose edge is a
/// circle: its radius of curvature from the second difference of the
/// clearance over the points `a`, `m`, and `b` one cone radius (or the
/// matter's resolution, if longer) either side (module docs), a straight
/// edge where the clearance does not curve up or the circle is over
/// [`STRAIGHT`] times the disc.
fn curved_share(a: (f64, f64), m: (f64, f64), b: (f64, f64), cone: f64) -> f64 {
    let (ha, hb) = (m.0 - a.0, b.0 - m.0);
    let curve = 2.0 * ((b.1 - m.1) / hb - (m.1 - a.1) / ha) / (ha + hb);
    let c = m.1;
    if curve.is_nan() || curve <= 0.0 {
        return segment_share(c / cone);
    }
    let rho = 1.0 / curve - c;
    if rho.is_nan() || rho <= 0.0 || rho > STRAIGHT * cone {
        return segment_share(c / cone);
    }
    let e = (c + rho).max(0.0);
    1.0 - circle_overlap(cone, rho, e) / (std::f64::consts::PI * cone * cone)
}

/// A circle of matter over this many disc radii is taken as a straight
/// edge.
pub const STRAIGHT: f64 = 50.0;

/// The area common to circles of radii `r` and `rho` whose centers are `e`
/// apart.
fn circle_overlap(r: f64, rho: f64, e: f64) -> f64 {
    if e >= r + rho {
        return 0.0;
    }
    if e <= (rho - r).abs() {
        let small = r.min(rho);
        return std::f64::consts::PI * small * small;
    }
    let ca = ((e * e + r * r - rho * rho) / (2.0 * e * r)).clamp(-1.0, 1.0);
    let cb = ((e * e + rho * rho - r * r) / (2.0 * e * rho)).clamp(-1.0, 1.0);
    let k = (-e + r + rho) * (e + r - rho) * (e - r + rho) * (e + r + rho);
    r * r * ca.acos() + rho * rho * cb.acos() - 0.5 * k.max(0.0).sqrt()
}

/// `v` with a share within [`SHARE_SNAP`] of 0 or 1 taken as that.
fn snap(v: f64) -> f64 {
    if v <= SHARE_SNAP {
        0.0
    } else if v >= 1.0 - SHARE_SNAP {
        1.0
    } else {
        v
    }
}

/// The distances `s0 <= s1` along the line `p + s u`, `s` in `0 ..= len`,
/// inside the ball of `center` and `radius`, or `None`.
fn clip_ball(p: V3, u: V3, len: f64, center: V3, radius: f64) -> Option<(f64, f64)> {
    let m = sub(p, center);
    let b = dot(m, u);
    let c = dot(m, m) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let s0 = (-b - root).max(0.0);
    let s1 = (-b + root).min(len);
    (s0 < s1).then_some((s0, s1))
}

/// Every frame's coarse matter and what [`choose`] needs of the frames
/// and lights, in frame coordinates: what a draw list carries
/// (`crate::world::DrawList::coarse`).
#[derive(Clone, Debug, Default)]
pub struct Coarse {
    /// Each frame's coarse matter, in frame id order.
    pub matter: Vec<Arc<CoarseMatter>>,
    /// Per frame with a depth-0 cell, the ball around its cube, frame
    /// coordinates: center and radius, meters.
    pub balls: BTreeMap<u64, (V3, f64)>,
    /// Per light of the draw list, the disc radius, meters.
    pub radii: Vec<f64>,
    /// Per frame whose depth-0 cell is held and holds gas or plasma, that
    /// cell's gas: the coarse matter that dims the light its cells
    /// scatter (`crate::volume`, "Light scattered once").
    pub cells: BTreeMap<u64, Arc<crate::volume::VolumeGrid>>,
}

impl PartialEq for Coarse {
    /// The same matter (the same allocations), balls, radii, and cells.
    fn eq(&self, other: &Coarse) -> bool {
        self.matter.len() == other.matter.len()
            && (self.matter.iter().zip(&other.matter)).all(|(a, b)| Arc::ptr_eq(a, b))
            && self.balls == other.balls
            && self.radii == other.radii
            && self.cells.len() == other.cells.len()
            && (self.cells.iter().zip(&other.cells))
                .all(|(a, b)| a.0 == b.0 && Arc::ptr_eq(a.1, b.1))
    }
}
