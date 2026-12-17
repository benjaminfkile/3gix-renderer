//! The reference computation of gas and light (`rendering.md` section 9,
//! items 1, 3, 4, and 8): on the CPU, in `f64`, as
//! [`crate::volume::VolumeGrid::march`] is the reference for volumes.
//! Nothing here is drawn; every faster way the renderer reaches these
//! results is checked against it.
//!
//! # The scene
//!
//! A [`Scene`] holds, in one set of coordinates (meters), the matter that
//! can hide a light ([`Blocker`]), the gas of the frames with gas tiles
//! ([`GasFrame`], the field of [`crate::gas::GasField`]), and the lights
//! ([`Light`]). Each frame is placed by a [`Placement`]: its origin and
//! its axes in the scene's coordinates.
//!
//! # What hides a light (item 3)
//!
//! Each frame's matter at coarse precision ([`Matter`]):
//!
//! - a frame with surface tiles: the tops its tiles of level
//!   [`LIGHT_LEVEL`] show ([`Tops`]): at each vertex the highest of the
//!   base surface's height and the stored top of every solid and fluid
//!   sheet present there, bilinear between vertices. A point is in the
//!   matter when its height above the reference ellipsoid is below the top
//!   at its place. Where no tile is held, nothing hides.
//! - any other frame: the level set `occupancy = 0.5` of the solid and
//!   fluid samples of its depth-0 cell ([`CellMatter`]), read with
//!   trilinear interpolation between sample centers; outside the cell the
//!   occupancy is 0. A point is in the matter where the occupancy is above
//!   one half.
//!
//! No ball is assumed for any frame, so light passes through a hole in a
//! body.
//!
//! **The share of the disc** ([`visibility`]). The light's disc is the
//! ball of its emitting matter (radius [`Light::radius`]) as seen from the
//! point: the cut of the cone of lines from the point tangent to the ball
//! with the plane through the light's center across the line of sight, a
//! disc of radius `R d / sqrt(d^2 - R^2)`. `V` is the share of
//! [`Quality::disc_points`] points over that disc whose straight line to
//! the point meets no matter. The points lie at equal area on a sunflower
//! spiral: point `i` of `N` at radius `R' sqrt((i + 1/2) / N)` and angle
//! `i` times the golden angle. The points stand for equal areas of the
//! disc, so a disc whose light is spread evenly over its area is
//! weighted rightly. Error: 0 for a disc wholly seen or wholly hidden; for
//! a straight edge across the disc, at most [`DISC_ERROR`] with the
//! default 256 points (measured over edge offsets in the tests against the
//! area of the circular segment). A light of radius 0 is one point.
//!
//! A line is tested against a frame by points along the part of it inside
//! the frame's bounding ball, spaced by a quarter of the shortest edge of
//! a quad at [`LIGHT_LEVEL`] (a frame with surface tiles) or half a sample
//! edge (a cell), times [`Quality::step_scale`]. A point below a frame's
//! coarse top is taken as lying on it: it is lifted along the normal to
//! the top first. A point in a cell frame's matter is taken as lying on
//! it: the line's first stretch inside that matter, up to one sample edge
//! long, is not counted.
//!
//! # Along a line through gas (item 1)
//!
//! [`march_line`] integrates, for the three bands,
//! `integral of T_v [ k_s sum_l p(theta_l) E_l + k_a B ] ds`, with
//! `E_l = (I_l / d^2) V_l T_l` ([`light_irradiance`]), `p` the law of
//! `matter-format.md` 14.4 per layer with its own `g`
//! ([`gx_core::gas::phase`]), `B` the band radiance of each layer's
//! temperature ([`gx_core::radiance::band_radiance`]), and `M = 0`. It
//! returns the radiance added and `T_v` at the end, so the caller adds
//! `T_v L_behind`. [`march_line_with`] is the same integral with `M`
//! (item 6) from the estimate's tables ([`crate::multiple::Table`]), so
//! the GPU's `M` has a CPU result to match.
//!
//! # Light scattered more than once (item 6)
//!
//! [`scattered_more`] is the reference for `M`: the light reaching a point
//! of the gas after two or more scatterings, as `M` stands in item 1 (it
//! is multiplied by `k_s` there), by a random walk with a fixed seed.
//! Each walk leaves the point in a direction drawn evenly over all
//! directions; along it a place where the light was last scattered is
//! drawn with probability `(1/3) sum_b k_b T_b(t)` (one band drawn evenly,
//! then a free path in it; the walk ends when the path leaves the gas or
//! meets matter); there the light of every light is added as item 3 gives
//! it ([`light_irradiance`], every frame's matter hiding it, the law of
//! each layer at the angle the light turns), weighted per band by
//! `T_b k_s,b / ((1/3) sum k T)`; then the walk turns into a new direction
//! drawn evenly, weighted by `4 pi` times the law at the turn, and goes on.
//! A walk whose largest weight falls below 0.05 goes on with probability
//! one half and twice the weight, so the estimate has no bias from
//! stopping; no walk turns more than 64 times. Its error is statistical:
//! [`ScatteredMore::error`] is the standard error of the mean over walks.
//! With `toward` given, the first direction is weighted by the law at the
//! point toward the camera; without it, `M` is the mean over every
//! direction toward the camera (the law integrates to 1).
//!
//! **The step rule.** Within a gas frame's shell (the ball of the
//! ellipsoid's larger radius plus the highest stored height), a step is
//! the least of: a quarter of the smallest gap between stored heights
//! divided by how fast the line climbs (`|dir . r|`, `r` the unit vector
//! from the frame's origin); half the shortest edge of a quad at
//! [`crate::gas::GAS_LEVEL`]; and `0.1 / k` with `k` the largest
//! extinction met at the last sample. All three are multiplied by
//! [`Quality::step_scale`]. Over a step the gas is read at the middle and
//! taken as constant, and the step is integrated exactly for constant gas:
//! it adds `T_v S (1 - e^(-k ds)) / k` and multiplies `T_v` by
//! `e^(-k ds)`. Where the gas starts or ends inside a step (the tops, the
//! last stored height), the edge is found by bisection and the step is
//! split there. Halving the step changes the result by less than one part
//! in a thousand on the test cases. `T_l` is integrated the same way along
//! the line toward the light ([`transmittance`]).
//!
//! # Surfaces (item 4)
//!
//! A light's irradiance at a surface point with unit normal `n` is
//! `E_l max(0, n . l)` ([`surface_irradiance`]). The light the gas sends
//! toward it is `E_g = integral over the directions above it of
//! L_g(w) (n . w) dw` ([`gas_irradiance`]), by a product rule over
//! directions weighted by `n . w`: `u = (a + 1/2) / N_u` (with
//! `n . w = sqrt(u)`) and `phi = 2 pi (b + 1/2) / N_phi`, each direction
//! weighing `pi / (N_u N_phi)`. Each `L_g(w)` is [`march_line`] up to the
//! first matter met along `w`; [`gas_irradiance_with`] is the same with
//! `M` from the estimate's tables.

use crate::gas::{finest, place, GasField, LayerGas, GAS_LEVEL};
use gx_core::gas::{phase, BANDS};
use gx_core::key::SurfaceKey;
use gx_core::matter::{Section, State};
use gx_core::radiance::band_radiance;
use gx_core::sheet::{self, SheetTile};
use gx_core::surface::{SurfaceTile, TILE_QUADS, TILE_VERTICES, VERTEX_COUNT};
use gx_core::units::Kelvin;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// The level `L` of `rendering.md` section 9 item 3: a frame with surface
/// tiles hides light by the tops its tiles of this level show (or coarser,
/// where it holds none so fine).
///
/// Fixed at 0 by measurement against `rendering.md` section 5: level-0
/// tiles are always held (every selection asks for them over the whole
/// frame), the gas pass that reads the tops is already above its GPU
/// target of section 5.2 at level 0, and finer tops are not built for
/// light. Shapes finer than a level-0 quad cast no shadow. The measured
/// numbers at level 0 are in `plan.md` of the build,
/// `docs/build/gas-light/plan.md` in the hub.
pub const LIGHT_LEVEL: u8 = 0;

/// The most the share of a disc ([`visibility`]) is off with the default
/// [`Quality::disc_points`] for a straight edge across the disc: measured
/// at 0.0105 in the tests over six directions of the edge and 37 offsets
/// against the area of the circular segment, with room above that. (With
/// 64 points it was 0.030.)
pub const DISC_ERROR: f64 = 0.015;

/// True when a tile at `level` shows what hides light: [`LIGHT_LEVEL`] or
/// coarser.
#[allow(clippy::absurd_extreme_comparisons)]
pub(crate) fn coarse_level(level: u8) -> bool {
    level <= LIGHT_LEVEL
}

/// How the golden angle turns the sunflower's points: `pi (3 - sqrt 5)`.
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add_scaled(a: V3, b: V3, s: f64) -> V3 {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: V3) -> V3 {
    let l = length(a);
    a.map(|x| x / l)
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Two unit vectors across the unit vector `d`, and across each other.
fn across(d: V3) -> (V3, V3) {
    let helper = if d[0].abs() < 0.6 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = unit(cross(d, helper));
    (e1, cross(d, e1))
}

/// The surface tiles' tops of one frame (module docs): per tile, at each
/// vertex, the highest of the base surface's height and the stored top of
/// every solid and fluid sheet present there.
#[derive(Clone, Debug, Default)]
pub struct Tops {
    /// The frame.
    pub frame_id: u64,
    /// The reference ellipsoid's radius in frame x and y, meters.
    pub radius_xy: f64,
    /// The reference ellipsoid's radius along frame z, meters.
    pub radius_z: f64,
    tiles: BTreeMap<SurfaceKey, Vec<f32>>,
    finest_level: u8,
    highest_coarse: Option<f64>,
}

impl Tops {
    /// No tops yet, over the ellipsoid of radii `radius_xy` and `radius_z`.
    pub fn new(frame_id: u64, radius_xy: f64, radius_z: f64) -> Tops {
        Tops {
            frame_id,
            radius_xy,
            radius_z,
            ..Tops::default()
        }
    }

    /// Adds the tops of `base`'s tile: at each vertex, the highest of its
    /// height and the top of each of `sheets` present there
    /// (`gx_core::sheet::below` over all of them). Sheets of another key
    /// and a base of another frame are ignored.
    pub fn insert(&mut self, base: &SurfaceTile, sheets: &[&SheetTile]) {
        let key = base.key;
        let sheets: Vec<&&SheetTile> = sheets.iter().filter(|s| s.key == key).collect();
        let mut top = Vec::with_capacity(VERTEX_COUNT);
        for j in 0..TILE_VERTICES as i64 {
            for i in 0..TILE_VERTICES as i64 {
                let n = i as usize + TILE_VERTICES * j as usize;
                let present: Vec<(bool, f32)> = sheets
                    .iter()
                    .map(|s| (sheet::present(s.presence[n]), s.top(i, j)))
                    .collect();
                top.push(sheet::below(base.height(i, j), &present));
            }
        }
        self.insert_grid(key, top);
    }

    /// Adds the tops of tile `key` as they are: `65^2` heights, meters
    /// above the reference ellipsoid, at the vertices in the order of
    /// `matter-format.md` 10.3. Another frame's key, or a grid of another
    /// length, is ignored.
    pub fn insert_grid(&mut self, key: SurfaceKey, top: Vec<f32>) {
        if key.frame_id != self.frame_id || top.len() != VERTEX_COUNT {
            return;
        }
        if coarse_level(key.level) {
            let high = top.iter().map(|&h| f64::from(h)).fold(f64::MIN, f64::max);
            self.highest_coarse = Some(self.highest_coarse.map_or(high, |h| h.max(high)));
        }
        self.finest_level = self.finest_level.max(key.level);
        self.tiles.insert(key, top);
    }

    /// The top, meters above the reference ellipsoid, at face coordinates
    /// `(s, t)` of `face`, from the finest tile held at `finest_level` or
    /// coarser, bilinear between its vertices. `None` where none is held.
    pub fn top(&self, face: u8, s: f64, t: f64, finest_level: u8) -> Option<f64> {
        let (grid, i, j) = finest(&self.tiles, self.frame_id, face, s, t, finest_level)?;
        let last = (TILE_QUADS - 1) as f64;
        let (i0, j0) = (i.floor().clamp(0.0, last), j.floor().clamp(0.0, last));
        let (fi, fj) = (i - i0, j - j0);
        let (i0, j0) = (i0 as usize, j0 as usize);
        let at = |a: usize, b: usize| f64::from(grid[a + TILE_VERTICES * b]);
        let low = at(i0, j0) + (at(i0 + 1, j0) - at(i0, j0)) * fi;
        let high = at(i0, j0 + 1) + (at(i0 + 1, j0 + 1) - at(i0, j0 + 1)) * fi;
        Some(low + (high - low) * fj)
    }

    /// The top at a place from the finest tile held there at any level:
    /// what is below the gas (`matter-format.md` 14.3).
    pub fn finest_top(&self, face: u8, s: f64, t: f64) -> Option<f64> {
        self.top(face, s, t, self.finest_level)
    }

    /// The top at a place at coarse precision: from the finest tile held
    /// at [`LIGHT_LEVEL`] or coarser (item 3).
    pub fn coarse_top(&self, face: u8, s: f64, t: f64) -> Option<f64> {
        self.top(face, s, t, LIGHT_LEVEL)
    }
}

/// A frame's depth-0 cell at coarse precision (module docs): the
/// occupancy of its solid and fluid samples, 0 for every other sample.
#[derive(Clone, Debug)]
pub struct CellMatter {
    origin: V3,
    edge: f64,
    n: usize,
    occupancy: Vec<f64>,
}

impl CellMatter {
    /// The solid and fluid occupancy of `section`; `None` for an empty
    /// section.
    pub fn new(section: &Section) -> Option<CellMatter> {
        let samples = section.samples()?;
        let occupancy = (0..samples.len())
            .map(|i| match samples.state(i) {
                State::Solid | State::Fluid => samples.occupancy(i).value(),
                _ => 0.0,
            })
            .collect();
        let o = section.origin();
        Some(CellMatter {
            origin: [o.x, o.y, o.z],
            edge: section.edge().value(),
            n: usize::from(section.resolution()),
            occupancy,
        })
    }

    /// The edge of one sample's sub-cube, meters.
    pub fn sample_edge(&self) -> f64 {
        self.edge / self.n as f64
    }

    /// The solid and fluid occupancy at `p` (frame coordinates), trilinear
    /// between sample centers, with 0 beyond the cell's samples.
    pub fn occupancy_at(&self, p: V3) -> f64 {
        let n = self.n as i64;
        let step = self.sample_edge();
        let g: [f64; 3] = core::array::from_fn(|k| (p[k] - self.origin[k]) / step - 0.5);
        if g.iter().any(|&x| !(x > -1.0 && x < n as f64)) {
            return 0.0;
        }
        let base = g.map(|x| x.floor() as i64);
        let f: [f64; 3] = core::array::from_fn(|k| g[k] - base[k] as f64);
        let at = |x: i64, y: i64, z: i64| {
            if x < 0 || y < 0 || z < 0 || x >= n || y >= n || z >= n {
                0.0
            } else {
                self.occupancy[(x + n * (y + n * z)) as usize]
            }
        };
        let mut sum = 0.0;
        for corner in 0..8 {
            let (dx, dy, dz) = (corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
            let w = [dx, dy, dz]
                .iter()
                .zip(f)
                .map(|(&d, f)| if d == 1 { f } else { 1.0 - f })
                .product::<f64>();
            if w > 0.0 {
                sum += w * at(base[0] + dx, base[1] + dy, base[2] + dz);
            }
        }
        sum
    }
}

/// What hides light in one frame (module docs).
#[derive(Clone, Debug)]
pub enum Matter {
    /// A frame with surface tiles: its tops at [`LIGHT_LEVEL`].
    Surface(Arc<Tops>),
    /// Any other frame: its depth-0 cell's level set `occupancy = 0.5`.
    Cell(CellMatter),
}

/// Where a frame lies in the scene's coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Placement {
    /// The frame's origin, meters, in the scene's coordinates.
    pub origin: V3,
    /// The frame's x, y, and z axes as unit vectors in the scene's
    /// coordinates (each other's normals).
    pub axes: [V3; 3],
}

impl Placement {
    /// A frame at `origin` with its axes along the scene's.
    pub fn at(origin: V3) -> Placement {
        Placement {
            origin,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// `p` (scene coordinates) in frame coordinates.
    pub fn to_frame(&self, p: V3) -> V3 {
        let d = sub(p, self.origin);
        self.axes.map(|a| dot(a, d))
    }

    /// `p` (frame coordinates) in scene coordinates.
    pub fn to_scene(&self, p: V3) -> V3 {
        core::array::from_fn(|k| {
            self.origin[k]
                + p[0] * self.axes[0][k]
                + p[1] * self.axes[1][k]
                + p[2] * self.axes[2][k]
        })
    }
}

/// One frame's matter that can hide a light.
#[derive(Clone, Debug)]
pub struct Blocker {
    /// Where the frame is.
    pub placement: Placement,
    /// Its matter at coarse precision.
    pub matter: Matter,
}

impl Blocker {
    /// The ball, frame coordinates, holding all of the frame's matter:
    /// center and radius. `None` when the frame has none.
    fn bound(&self) -> Option<(V3, f64)> {
        match &self.matter {
            Matter::Surface(t) => {
                let high = t.highest_coarse?;
                Some(([0.0; 3], t.radius_xy.max(t.radius_z) + high.max(0.0)))
            }
            Matter::Cell(c) => {
                let half = 0.5 * c.edge;
                Some((c.origin.map(|o| o + half), half * 3f64.sqrt()))
            }
        }
    }

    /// The spacing of the points a line is tested at (module docs).
    fn spacing(&self) -> f64 {
        match &self.matter {
            Matter::Surface(t) => quad_edge(t.radius_xy.min(t.radius_z), LIGHT_LEVEL) / 4.0,
            Matter::Cell(c) => c.sample_edge() / 2.0,
        }
    }

    /// True when `p` (frame coordinates) is in the matter.
    fn inside(&self, p: V3) -> bool {
        match &self.matter {
            Matter::Surface(t) => {
                let Some((face, s, u, h)) = place(p, t.radius_xy, t.radius_z) else {
                    return false;
                };
                // A point lifted onto the top is on it, not in it.
                let tolerance = 1e-9 * t.radius_xy.max(t.radius_z);
                t.coarse_top(face, s, u)
                    .is_some_and(|top| h < top - tolerance)
            }
            Matter::Cell(c) => c.occupancy_at(p) > 0.5,
        }
    }

    /// `p` (scene coordinates) lifted onto the frame's coarse top when it
    /// is below it; as it is otherwise.
    fn lift(&self, p: V3) -> V3 {
        let Matter::Surface(t) = &self.matter else {
            return p;
        };
        let q = self.placement.to_frame(p);
        let Some((face, s, u, h)) = place(q, t.radius_xy, t.radius_z) else {
            return p;
        };
        let Some(top) = t.coarse_top(face, s, u) else {
            return p;
        };
        if h >= top {
            return p;
        }
        let Some(n) = crate::gas::ellipsoid_normal(q, t.radius_xy, t.radius_z) else {
            return p;
        };
        self.placement.to_scene(add_scaled(q, n, top - h))
    }

    /// The share `0` to `1` along the line from `a` to `b` (scene
    /// coordinates) of the first tested point in the matter, or `None`.
    fn hit(&self, a: V3, b: V3, scale: f64) -> Option<f64> {
        let (center, radius) = self.bound()?;
        let (fa, fb) = (self.placement.to_frame(a), self.placement.to_frame(b));
        let d = sub(fb, fa);
        let len = length(d);
        if len <= 0.0 {
            return None;
        }
        let (t0, t1) = clip_ball(fa, d, center, radius)?;
        let spacing = (self.spacing() * scale) / len;
        let count = ((t1 - t0) / spacing).ceil().max(1.0) as u64;
        let skip = match &self.matter {
            Matter::Cell(c) if t0 == 0.0 => c.sample_edge() / len,
            _ => 0.0,
        };
        let mut leading = true;
        for k in 0..=count {
            let t = t0 + (t1 - t0) * k as f64 / count as f64;
            let inside = self.inside(add_scaled(fa, d, t));
            if leading && inside && t <= skip {
                continue;
            }
            leading = false;
            if inside {
                return Some(t);
            }
        }
        None
    }
}

/// The shortest edge, meters, of a quad of the face grid at `level` over a
/// ball of `radius`: a face is `2` across in face coordinates at its
/// center, `2^level * 64` quads, and a quad at a corner is a third as long
/// as at the center.
fn quad_edge(radius: f64, level: u8) -> f64 {
    2.0 * radius / ((TILE_QUADS as f64) * (1u64 << level) as f64) / 3.0
}

/// The shares `t0 <= t1` in `0` to `1` of the line `a + t d` inside the
/// ball of `center` and `radius`, or `None` when it misses.
fn clip_ball(a: V3, d: V3, center: V3, radius: f64) -> Option<(f64, f64)> {
    let m = sub(a, center);
    let dd = dot(d, d);
    let b = dot(m, d);
    let c = dot(m, m) - radius * radius;
    let disc = b * b - dd * c;
    if disc < 0.0 || dd <= 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let t0 = ((-b - root) / dd).max(0.0);
    let t1 = ((-b + root) / dd).min(1.0);
    (t0 < t1).then_some((t0, t1))
}

/// A light (item 3): where it is, the ball of its emitting matter, and its
/// radiant intensity.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Light {
    /// The center, meters, in the scene's coordinates.
    pub position: V3,
    /// The radius of the ball of its emitting matter, meters, as the far
    /// view sizes it ([`crate::farfield::matter_radius`] of its frame's
    /// depth-0 cell, as the renderer's lights use).
    pub radius: f64,
    /// Radiant intensity per band, watts per steradian, long to short
    /// wavelength.
    pub intensity: [f64; BANDS],
}

/// One frame's gas, placed in the scene.
#[derive(Clone, Debug)]
pub struct GasFrame {
    /// Where the frame is.
    pub placement: Placement,
    /// Its gas field, with the frame's tops set
    /// ([`GasField::set_tops`]).
    pub field: GasField,
}

impl GasFrame {
    /// The ball, frame coordinates, holding all of the gas: the origin and
    /// the larger radius plus the highest stored height. `None` without
    /// gas.
    fn shell(&self) -> Option<f64> {
        let high = self.field.highest()?;
        Some(self.field.radius_xy.max(self.field.radius_z) + high.max(0.0))
    }

    /// The longest step at `p` (scene coordinates) along the unit `dir`
    /// with the largest extinction `k` last met (the step rule, module
    /// docs), before [`Quality::step_scale`].
    fn step(&self, p: V3, dir: V3, k: f64) -> f64 {
        let f = &self.field;
        let q = self.placement.to_frame(p);
        let dir = self.placement.axes.map(|a| dot(a, dir));
        let r = length(q);
        let climb = if r > 0.0 {
            (dot(q, dir) / r).abs()
        } else {
            1.0
        };
        let gap = f.smallest_gap().unwrap_or(f64::INFINITY) / 4.0;
        let mut step = quad_edge(f.radius_xy.min(f.radius_z), GAS_LEVEL) / 2.0;
        if climb > 0.0 {
            step = step.min(gap / climb);
        }
        if k > 0.0 {
            step = step.min(0.1 / k);
        }
        step
    }
}

/// How finely the reference computes (module docs).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Quality {
    /// Multiplies every step of the step rule and the spacing of the
    /// points a line is tested at against matter: `0.5` halves them.
    pub step_scale: f64,
    /// Points over a light's disc ([`visibility`]).
    pub disc_points: usize,
}

impl Default for Quality {
    fn default() -> Quality {
        Quality {
            step_scale: 1.0,
            disc_points: 256,
        }
    }
}

/// Everything the reference reads: the matter that hides light, the gas,
/// and the lights, in one set of coordinates.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Every frame's matter that can hide a light.
    pub blockers: Vec<Blocker>,
    /// Every frame's gas.
    pub gas: Vec<GasFrame>,
    /// The lights.
    pub lights: Vec<Light>,
}

/// The gas at a point of the scene: the extinction summed over every gas
/// frame and each layer's share.
#[derive(Clone, Debug, Default)]
pub struct SceneGas {
    /// Extinction per meter in each band, `k`.
    pub extinction: [f64; BANDS],
    /// Every layer with gas at the point.
    pub layers: Vec<LayerGas>,
}

impl SceneGas {
    fn largest(&self) -> f64 {
        self.extinction.iter().copied().fold(0.0, f64::max)
    }
}

impl Scene {
    /// The gas at `p` (scene coordinates).
    pub fn gas_at(&self, p: V3) -> SceneGas {
        let mut out = SceneGas::default();
        for g in &self.gas {
            let s = g.field.sample(g.placement.to_frame(p));
            for b in 0..BANDS {
                out.extinction[b] += s.extinction[b];
            }
            out.layers.extend(s.layers);
        }
        out
    }

    /// The pieces `[t0, t1]` (meters along the unit `dir` from `a`, at most
    /// `len`) inside some frame's gas shell, sorted and merged.
    fn gas_spans(&self, a: V3, dir: V3, len: f64) -> Vec<(f64, f64)> {
        let mut spans: Vec<(f64, f64)> = Vec::new();
        for g in &self.gas {
            let Some(radius) = g.shell() else {
                continue;
            };
            let m = sub(a, g.placement.origin);
            let b = dot(m, dir);
            let c = dot(m, m) - radius * radius;
            let disc = b * b - c;
            if disc < 0.0 {
                continue;
            }
            let root = disc.sqrt();
            let (t0, t1) = ((-b - root).max(0.0), (-b + root).min(len));
            if t0 < t1 {
                spans.push((t0, t1));
            }
        }
        spans.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for s in spans {
            match merged.last_mut() {
                Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
                _ => merged.push(s),
            }
        }
        merged
    }

    /// The longest step at `p` along `dir` (the step rule, module docs).
    fn step(&self, p: V3, dir: V3, k: f64, scale: f64) -> f64 {
        let mut step = f64::INFINITY;
        for g in &self.gas {
            // A point where a line enters a shell lies on it up to
            // rounding: a relative margin keeps it inside, so its step is
            // the frame's and not unbounded.
            if g.shell()
                .is_some_and(|r| length(sub(p, g.placement.origin)) <= r * (1.0 + 1e-9))
            {
                step = step.min(g.step(p, dir, k));
            }
        }
        step * scale
    }

    /// The farthest any matter or gas reaches from `p`, meters.
    fn reach(&self, p: V3) -> f64 {
        let blockers = self.blockers.iter().filter_map(|b| {
            let (c, r) = b.bound()?;
            Some(length(sub(p, b.placement.to_scene(c))) + r)
        });
        let gas =
            (self.gas.iter()).filter_map(|g| Some(length(sub(p, g.placement.origin)) + g.shell()?));
        blockers.chain(gas).fold(0.0, f64::max)
    }
}

/// Walks the gas along `dir` from `a` for `len` meters by the step rule,
/// handing each piece (its length and the gas at its middle) to `piece`.
fn walk(
    scene: &Scene,
    a: V3,
    dir: V3,
    len: f64,
    scale: f64,
    mut piece: impl FnMut(f64, V3, &SceneGas),
) {
    let has_gas = |s: f64| scene.gas_at(add_scaled(a, dir, s)).largest() > 0.0;
    for (t0, t1) in scene.gas_spans(a, dir, len) {
        let mut s = t0;
        let mut k = scene.gas_at(add_scaled(a, dir, s)).largest();
        let floor = (t1 - t0) * 1e-9;
        let mut gas_here = k > 0.0;
        while s < t1 {
            let step = scene.step(add_scaled(a, dir, s), dir, k, scale).max(floor);
            let end = (s + step).min(t1);
            let gas_there = has_gas(end);
            let mut cuts = vec![s];
            if gas_here != gas_there {
                // The gas starts or ends inside the step: find the edge.
                let (mut lo, mut hi) = (s, end);
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    if has_gas(mid) == gas_here {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                cuts.push(0.5 * (lo + hi));
            }
            cuts.push(end);
            for w in cuts.windows(2) {
                let ds = w[1] - w[0];
                if ds <= 0.0 {
                    continue;
                }
                let mid = add_scaled(a, dir, 0.5 * (w[0] + w[1]));
                let g = scene.gas_at(mid);
                if g.largest() > 0.0 {
                    k = g.largest();
                }
                piece(ds, mid, &g);
            }
            s = end;
            gas_here = gas_there;
        }
    }
}

/// The share per band of light that crosses the gas on the straight line
/// from `a` to `b` (scene coordinates): `e^(-tau)` with the optical depth
/// `tau` integrated by the step rule (module docs).
pub fn transmittance(scene: &Scene, a: V3, b: V3, quality: Quality) -> [f64; BANDS] {
    let d = sub(b, a);
    let len = length(d);
    if len <= 0.0 {
        return [1.0; BANDS];
    }
    let mut tau = [0.0; BANDS];
    walk(scene, a, unit(d), len, quality.step_scale, |ds, _, g| {
        for (t, k) in tau.iter_mut().zip(g.extinction) {
            *t += k * ds;
        }
    });
    tau.map(|t| (-t).exp())
}

/// The share `V` of `light`'s disc that no frame's matter hides from `p`
/// (scene coordinates), by points over the disc (module docs).
pub fn visibility(scene: &Scene, p: V3, light: &Light, quality: Quality) -> f64 {
    let p = scene.blockers.iter().fold(p, |p, b| b.lift(p));
    let to_light = sub(light.position, p);
    let d = length(to_light);
    if d <= light.radius {
        return 1.0;
    }
    let (e1, e2) = across(to_light.map(|x| x / d));
    let disc = light.radius * d / (d * d - light.radius * light.radius).sqrt();
    let n = if light.radius > 0.0 {
        quality.disc_points.max(1)
    } else {
        1
    };
    let mut seen = 0usize;
    for i in 0..n {
        let r = if n == 1 {
            0.0
        } else {
            disc * ((i as f64 + 0.5) / n as f64).sqrt()
        };
        let angle = i as f64 * GOLDEN_ANGLE;
        let q = add_scaled(
            add_scaled(light.position, e1, r * angle.cos()),
            e2,
            r * angle.sin(),
        );
        if !scene
            .blockers
            .iter()
            .any(|b| b.hit(p, q, quality.step_scale).is_some())
        {
            seen += 1;
        }
    }
    seen as f64 / n as f64
}

/// The light arriving at `p` (scene coordinates) from `light`, per band,
/// W m^-2 across the direction of travel: `E_l = (I / d^2) V T_l` (item
/// 3), with `V` by [`visibility`] and `T_l` by [`transmittance`] from the
/// light's center.
pub fn light_irradiance(scene: &Scene, p: V3, light: &Light, quality: Quality) -> [f64; BANDS] {
    let d2 = dot(sub(light.position, p), sub(light.position, p));
    if d2 <= 0.0 {
        return [0.0; BANDS];
    }
    let v = visibility(scene, p, light, quality);
    if v <= 0.0 {
        return [0.0; BANDS];
    }
    let t = transmittance(scene, p, light.position, quality);
    core::array::from_fn(|b| light.intensity[b] / d2 * v * t[b])
}

/// A light's irradiance, per band, at a surface point `p` with unit normal
/// `n` (item 4): [`light_irradiance`] times `max(0, n . l)`.
pub fn surface_irradiance(
    scene: &Scene,
    p: V3,
    n: V3,
    light: &Light,
    quality: Quality,
) -> [f64; BANDS] {
    let l = unit(sub(light.position, p));
    let c = dot(n, l);
    if c <= 0.0 {
        return [0.0; BANDS];
    }
    light_irradiance(scene, p, light, quality).map(|e| e * c)
}

/// What [`march_line`] gives for one line.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Line {
    /// The radiance the gas adds along the line, per band, W m^-2 sr^-1.
    pub radiance: [f64; BANDS],
    /// `T_v` at the line's end, per band: the share of `L_behind` that
    /// reaches the camera.
    pub transmittance: [f64; BANDS],
}

/// The light sent on per meter toward the camera at `p` (scene
/// coordinates), per band, W m^-3 sr^-1, by the gas `g` there:
/// `k_s sum_l p(theta_l) E_l` per layer, with `toward` the unit direction
/// from `p` toward the camera and `E_l` by [`light_irradiance`]. `M = 0`
/// ([`march_line_with`] adds it).
pub fn sent_on(scene: &Scene, p: V3, toward: V3, g: &SceneGas, quality: Quality) -> [f64; BANDS] {
    if g.layers
        .iter()
        .all(|l| l.scattering.iter().all(|&s| s <= 0.0))
    {
        return [0.0; BANDS];
    }
    let arriving: Vec<[f64; BANDS]> = (scene.lights.iter())
        .map(|light| light_irradiance(scene, p, light, quality))
        .collect();
    scattered(scene, p, toward, g, &arriving)
}

/// [`sent_on`] with the light arriving from each of the scene's lights at
/// `p` given, in the order of [`Scene::lights`].
pub fn scattered(
    scene: &Scene,
    p: V3,
    toward: V3,
    g: &SceneGas,
    arriving: &[[f64; BANDS]],
) -> [f64; BANDS] {
    let mut out = [0.0; BANDS];
    for (light, e) in scene.lights.iter().zip(arriving) {
        if e.iter().all(|&x| x <= 0.0) {
            continue;
        }
        let travel = unit(sub(p, light.position));
        let c = dot(travel, toward);
        for l in &g.layers {
            let ph = phase(l.forward, c);
            for b in 0..BANDS {
                out[b] += l.scattering[b] * ph * e[b];
            }
        }
    }
    out
}

/// Item 1 along the line from `camera` (scene coordinates) along the unit
/// `dir` for `len` meters (`f64::INFINITY` for the whole gas): the
/// radiance the gas adds and `T_v` at the end (module docs), with `M = 0`.
pub fn march_line(scene: &Scene, camera: V3, dir: V3, len: f64, quality: Quality) -> Line {
    march_line_with(scene, camera, dir, len, quality, &[])
}

/// [`march_line`] with `M` (item 6) from `more`, the estimate's table of
/// each gas frame that has one ([`crate::multiple::Table`], matched by
/// frame): at each piece, `k_s M` is added to the light sent on, with
/// `M` the sum over the scene's lights of [`crate::multiple::Table::more`]
/// times the light's irradiance at the point with the table's own frame
/// taken away ([`light_irradiance`] in a scene without that frame's matter
/// and gas, which the table holds itself). With no table, `M = 0` and the
/// result is [`march_line`]'s to the bit.
pub fn march_line_with(
    scene: &Scene,
    camera: V3,
    dir: V3,
    len: f64,
    quality: Quality,
    more: &[crate::multiple::Table],
) -> Line {
    let toward = dir.map(|x| -x);
    let others: Vec<(&GasFrame, &crate::multiple::Table, Scene)> = (scene.gas.iter())
        .filter_map(|g| {
            let t = more.iter().find(|t| t.frame_id == g.field.frame_id)?;
            Some((g, t, scene.without(g.field.frame_id)))
        })
        .collect();
    let mut t_v = [1.0; BANDS];
    let mut radiance = [0.0; BANDS];
    let mut planck: Vec<(f64, [f64; BANDS])> = Vec::new();
    walk(scene, camera, dir, len, quality.step_scale, |ds, p, g| {
        if g.largest() <= 0.0 {
            return;
        }
        let scattered = sent_on(scene, p, toward, g, quality);
        let mut source = scattered;
        for (frame, table, rest) in &others {
            let m = more_at(frame, table, rest, p, quality);
            for l in &g.layers {
                for b in 0..BANDS {
                    source[b] += l.scattering[b] * m[b];
                }
            }
        }
        for l in &g.layers {
            let b_t = match planck.iter().find(|(t, _)| *t == l.temperature) {
                Some((_, b)) => *b,
                None => {
                    let b = band_radiance(Kelvin::new(l.temperature));
                    planck.push((l.temperature, b));
                    b
                }
            };
            for b in 0..BANDS {
                source[b] += l.absorption[b] * b_t[b];
            }
        }
        for b in 0..BANDS {
            let k = g.extinction[b];
            let through = (-k * ds).exp();
            let added = if k * ds > 1e-12 {
                source[b] / k * (1.0 - through)
            } else {
                source[b] * ds
            };
            radiance[b] += t_v[b] * added;
            t_v[b] *= through;
        }
    });
    Line {
        radiance,
        transmittance: t_v,
    }
}

/// `M` at `p` (scene coordinates) from one frame's table: per light, the
/// table's value for the light's direction in the frame's axes times the
/// light's irradiance in `rest` (the scene without that frame).
fn more_at(
    frame: &GasFrame,
    table: &crate::multiple::Table,
    rest: &Scene,
    p: V3,
    quality: Quality,
) -> [f64; BANDS] {
    let q = frame.placement.to_frame(p);
    let mut out = [0.0; BANDS];
    for light in &rest.lights {
        let to = sub(light.position, p);
        if length(to) <= 0.0 {
            continue;
        }
        let l = frame.placement.axes.map(|a| dot(a, unit(to)));
        let per = table.more(q, l);
        if per.iter().all(|&x| x <= 0.0) {
            continue;
        }
        let e = light_irradiance(rest, p, light, quality);
        for b in 0..BANDS {
            out[b] += per[b] * e[b];
        }
    }
    out
}

impl Scene {
    /// The scene without frame `frame_id`'s matter and gas.
    fn without(&self, frame_id: u64) -> Scene {
        let own = |m: &Matter| match m {
            Matter::Surface(t) => t.frame_id == frame_id,
            // Gas tiles of a frame without surface tiles are ignored, so
            // a frame with gas has no cell matter here.
            Matter::Cell(_) => false,
        };
        Scene {
            blockers: (self.blockers.iter())
                .filter(|b| !own(&b.matter))
                .cloned()
                .collect(),
            gas: (self.gas.iter())
                .filter(|g| g.field.frame_id != frame_id)
                .cloned()
                .collect(),
            lights: self.lights.clone(),
        }
    }
}

/// How far along the unit `dir` from `p` (scene coordinates) the first
/// matter is met, meters, or `f64::INFINITY`.
pub fn first_matter(scene: &Scene, p: V3, dir: V3, quality: Quality) -> f64 {
    let p = scene.blockers.iter().fold(p, |p, b| b.lift(p));
    let reach = scene.reach(p);
    if reach <= 0.0 {
        return f64::INFINITY;
    }
    let end = add_scaled(p, dir, reach);
    let first = (scene.blockers.iter())
        .filter_map(|b| b.hit(p, end, quality.step_scale))
        .fold(f64::INFINITY, f64::min);
    first * reach
}

/// The light the gas sends toward a surface point `p` (scene coordinates)
/// with unit normal `n`, per band, W m^-2 (item 4): `E_g`, by the product
/// rule of the module docs with `rings` values of `u` and `turns` values of
/// `phi`. Each direction's `L_g` is [`march_line`] up to the first matter
/// met. The surface adds `(albedo / pi) E_g` to its radiance.
pub fn gas_irradiance(
    scene: &Scene,
    p: V3,
    n: V3,
    rings: usize,
    turns: usize,
    quality: Quality,
) -> [f64; BANDS] {
    gas_irradiance_with(scene, p, n, rings, turns, quality, &[])
}

/// [`gas_irradiance`] with `M` from the estimate's tables `more`: each
/// direction's `L_g` is [`march_line_with`].
pub fn gas_irradiance_with(
    scene: &Scene,
    p: V3,
    n: V3,
    rings: usize,
    turns: usize,
    quality: Quality,
    more: &[crate::multiple::Table],
) -> [f64; BANDS] {
    let p = scene.blockers.iter().fold(p, |p, b| b.lift(p));
    let (e1, e2) = across(n);
    let mut sum = [0.0; BANDS];
    for a in 0..rings {
        let u = (a as f64 + 0.5) / rings as f64;
        let (up, side) = (u.sqrt(), (1.0 - u).sqrt());
        for b in 0..turns {
            let phi = 2.0 * PI * (b as f64 + 0.5) / turns as f64;
            let w: V3 = core::array::from_fn(|k| {
                side * phi.cos() * e1[k] + side * phi.sin() * e2[k] + up * n[k]
            });
            let len = first_matter(scene, p, w, quality);
            let line = march_line_with(scene, p, w, len, quality, more);
            for (s, l) in sum.iter_mut().zip(line.radiance) {
                *s += l;
            }
        }
    }
    let weight = PI / (rings * turns) as f64;
    sum.map(|s| s * weight)
}

/// What [`scattered_more`] gives at a point: `M` and its statistical
/// error, per band.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScatteredMore {
    /// `M`: the light reaching the point after two or more scatterings,
    /// W m^-2 sr^-1 per band, as it stands in item 1.
    pub more: [f64; BANDS],
    /// The standard error of [`ScatteredMore::more`] over the walks.
    pub error: [f64; BANDS],
    /// The part of [`ScatteredMore::more`] scattered exactly twice.
    pub second: [f64; BANDS],
}

/// A random number generator with a fixed seed (SplitMix64), so the
/// reference gives the same numbers on every run.
struct Draws(u64);

impl Draws {
    /// A number in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A unit direction drawn evenly over all directions.
    fn direction(&mut self) -> V3 {
        let z = 1.0 - 2.0 * self.next();
        let r = (1.0 - z * z).max(0.0).sqrt();
        let a = 2.0 * PI * self.next();
        [r * a.cos(), r * a.sin(), z]
    }
}

/// The law of the gas `g` at the cosine `c` per band, weighted by each
/// layer's share of the scattering: `sum k_s,layer p_layer(c) / k_s`.
fn mixed_phase(g: &SceneGas, c: f64) -> [f64; BANDS] {
    let mut num = [0.0; BANDS];
    let mut den = [0.0; BANDS];
    for l in &g.layers {
        let ph = phase(l.forward, c);
        for b in 0..BANDS {
            num[b] += l.scattering[b] * ph;
            den[b] += l.scattering[b];
        }
    }
    core::array::from_fn(|b| if den[b] > 0.0 { num[b] / den[b] } else { 0.0 })
}

/// The reference for `M` at `p` (scene coordinates) toward the camera
/// along the unit `toward`, or the mean over every such direction with
/// `None` (module docs): `walks` random walks drawn from `seed`.
pub fn scattered_more(
    scene: &Scene,
    p: V3,
    toward: Option<V3>,
    walks: usize,
    seed: u64,
    quality: Quality,
) -> ScatteredMore {
    let mut draws = Draws(seed);
    let at_p = scene.gas_at(p);
    let mut sum = [0.0; BANDS];
    let mut sum2 = [0.0; BANDS];
    let mut second = [0.0; BANDS];
    for _ in 0..walks {
        let mut dir = draws.direction();
        let mut weight = match toward {
            Some(v) => mixed_phase(&at_p, dot(dir.map(|x| -x), v)).map(|x| 4.0 * PI * x),
            None => [1.0; BANDS],
        };
        let mut from = p;
        let mut total = [0.0; BANDS];
        for turn in 0..64 {
            let len = first_matter(scene, from, dir, quality);
            let mut pieces: Vec<(f64, f64, SceneGas)> = Vec::new();
            walk(scene, from, dir, len, quality.step_scale, |ds, mid, g| {
                if g.largest() > 0.0 {
                    let s = dot(sub(mid, from), dir) - 0.5 * ds;
                    pieces.push((s, ds, g.clone()));
                }
            });
            // A free path in one band drawn evenly.
            let band = ((draws.next() * BANDS as f64) as usize).min(BANDS - 1);
            let target = -(1.0 - draws.next()).ln();
            let mut tau = [0.0; BANDS];
            let mut hit: Option<(f64, SceneGas)> = None;
            for (s, ds, g) in &pieces {
                let k = g.extinction[band];
                if tau[band] + k * ds >= target && k > 0.0 {
                    let into = (target - tau[band]) / k;
                    for (t, k) in tau.iter_mut().zip(g.extinction) {
                        *t += k * into;
                    }
                    hit = Some((s + into, g.clone()));
                    break;
                }
                for (t, k) in tau.iter_mut().zip(g.extinction) {
                    *t += k * ds;
                }
            }
            let Some((t, g)) = hit else {
                break;
            };
            let t_b = tau.map(|x| (-x).exp());
            let pdf: f64 = (0..BANDS).map(|b| g.extinction[b] * t_b[b]).sum::<f64>() / 3.0;
            if pdf <= 0.0 {
                break;
            }
            let y = add_scaled(from, dir, t);
            for b in 0..BANDS {
                weight[b] *= t_b[b] / pdf;
            }
            // The light of every light scattered at `y` toward `from`.
            let back = dir.map(|x| -x);
            for light in &scene.lights {
                let e = light_irradiance(scene, y, light, quality);
                if e.iter().all(|&x| x <= 0.0) {
                    continue;
                }
                let travel = unit(sub(y, light.position));
                let c = dot(travel, back);
                for l in &g.layers {
                    let ph = phase(l.forward, c);
                    for b in 0..BANDS {
                        let add = weight[b] * l.scattering[b] * ph * e[b];
                        total[b] += add;
                        if turn == 0 {
                            second[b] += add;
                        }
                    }
                }
            }
            // Turn.
            let next = draws.direction();
            let ks: [f64; BANDS] =
                core::array::from_fn(|b| (g.layers.iter()).map(|l| l.scattering[b]).sum::<f64>());
            let ph = mixed_phase(&g, dot(next, dir));
            for b in 0..BANDS {
                weight[b] *= 4.0 * PI * ks[b] * ph[b];
            }
            let largest = weight.iter().copied().fold(0.0, f64::max);
            if largest <= 0.0 {
                break;
            }
            if largest < 0.05 {
                if draws.next() < 0.5 {
                    break;
                }
                weight = weight.map(|w| 2.0 * w);
            }
            from = y;
            dir = next;
        }
        for b in 0..BANDS {
            sum[b] += total[b];
            sum2[b] += total[b] * total[b];
        }
    }
    let n = walks.max(1) as f64;
    let more = sum.map(|s| s / n);
    let error = core::array::from_fn(|b| {
        let var = (sum2[b] / n - more[b] * more[b]).max(0.0);
        (var / (n - 1.0).max(1.0)).sqrt()
    });
    ScatteredMore {
        more,
        error,
        second: second.map(|s| s / n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::surface::{HEIGHT_SIDE, PARENT_SIDE};

    /// A made-up base of `key` at `height` everywhere.
    fn base(key: SurfaceKey, height: f32) -> SurfaceTile {
        SurfaceTile {
            key,
            radius_xy: 9.0e5,
            radius_z: 8.0e5,
            height_floor: -10.0,
            heights: vec![height; HEIGHT_SIDE * HEIGHT_SIDE],
            parent_heights: vec![height; PARENT_SIDE * PARENT_SIDE],
            albedo: vec![[90; 3]; VERTEX_COUNT],
            roughness: vec![40; VERTEX_COUNT],
            temperature: vec![150.0; VERTEX_COUNT],
        }
    }

    /// A made-up sheet of `key` with its top at `top`, present where
    /// `present` says so at vertex `(i, j)`.
    fn sheet_of(key: SurfaceKey, top: f32, present: impl Fn(usize, usize) -> bool) -> SheetTile {
        SheetTile {
            key,
            state: sheet::State::Fluid,
            density: 900.0,
            refractive_index: 1.4,
            rhythm_rates: Vec::new(),
            top: vec![top; sheet::TOP_COUNT],
            parent_top: vec![top; sheet::PARENT_TOP_COUNT],
            presence: (0..VERTEX_COUNT)
                .map(|n| {
                    if present(n % TILE_VERTICES, n / TILE_VERTICES) {
                        200
                    } else {
                        20
                    }
                })
                .collect(),
            parent_presence: vec![200; gx_core::overlay::PARENT_COUNT],
            albedo: vec![[9000; 3]; VERTEX_COUNT],
            clarity: vec![[150; 3]; VERTEX_COUNT],
            roughness: vec![10; VERTEX_COUNT],
            temperature: vec![150.0; VERTEX_COUNT],
            rhythm_terms: Vec::new(),
            parent_rhythm_terms: Vec::new(),
        }
    }

    #[test]
    fn a_top_is_the_base_or_the_highest_sheet_present() {
        let key = SurfaceKey::new(4, 2, 0, 0, 0).unwrap();
        let mut tops = Tops::new(4, 9.0e5, 8.0e5);
        let low = sheet_of(key, 150.0, |_, _| true);
        let high = sheet_of(key, 700.0, |i, _| i >= 32);
        let other = sheet_of(SurfaceKey::new(4, 3, 0, 0, 0).unwrap(), 5000.0, |_, _| true);
        tops.insert(&base(key, 300.0), &[&low, &high, &other]);
        // Where the high sheet is absent the base is higher than the low
        // sheet; where it is present it is the top.
        assert_eq!(tops.coarse_top(2, -0.5, 0.0), Some(300.0));
        assert_eq!(tops.coarse_top(2, 0.5, 0.25), Some(700.0));
        // Halfway between vertices 31 and 32, bilinear.
        let s = (31.5 / 32.0) - 1.0;
        assert!((tops.finest_top(2, s, 0.0).unwrap() - 500.0).abs() < 1e-9);
        assert_eq!(tops.coarse_top(3, 0.0, 0.0), None);
    }

    #[test]
    fn a_finer_tile_sets_the_gas_ground_but_not_what_hides_light() {
        let root = SurfaceKey::new(4, 0, 0, 0, 0).unwrap();
        let mut tops = Tops::new(4, 9.0e5, 9.0e5);
        tops.insert_grid(root, vec![100.0; VERTEX_COUNT]);
        let child = root.children().unwrap()[0];
        tops.insert_grid(child, vec![900.0; VERTEX_COUNT]);
        // The child covers the face's lower left quarter.
        assert_eq!(tops.finest_top(0, -0.5, -0.5), Some(900.0));
        assert_eq!(tops.coarse_top(0, -0.5, -0.5), Some(100.0));
        assert_eq!(tops.finest_top(0, 0.5, 0.5), Some(100.0));
    }

    #[test]
    fn occupancy_is_trilinear_between_sample_centers_and_zero_outside() {
        let c = CellMatter {
            origin: [0.0; 3],
            edge: 4.0,
            n: 2,
            occupancy: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        };
        // Centers at 1 and 3 along x: 1 then 0.
        assert!((c.occupancy_at([1.0, 1.0, 1.0]) - 1.0).abs() < 1e-12);
        assert!((c.occupancy_at([2.0, 1.0, 1.0]) - 0.5).abs() < 1e-12);
        assert!((c.occupancy_at([1.0, 1.0, 0.5]) - 0.75).abs() < 1e-12);
        assert_eq!(c.occupancy_at([-1.0, 1.0, 1.0]), 0.0);
        assert_eq!(c.occupancy_at([1.0, 5.0, 1.0]), 0.0);
    }
}
