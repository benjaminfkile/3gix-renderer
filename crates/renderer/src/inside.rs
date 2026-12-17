//! The view from inside a sheet (`rendering.md` section 7 item 14).
//!
//! Each frame with drawn sheets, [`locate`] finds, along the camera's own
//! direction from the frame's origin, the finest drawn tile there and in
//! it the base and each shown sheet's top (rhythms included, agitation
//! not: the agitation pattern never moves the camera's sheet), as
//! distances from the origin along that direction on the drawn
//! triangles. The camera is inside a sheet when it is closer to the
//! origin than the sheet's top, farther than what is below the sheet (the
//! highest of the base and the earlier present tops), and the sheet is
//! present there. [`view`] then gives the shader what item 14 needs: the
//! extinction and albedo of the sheet at the camera, and the light its
//! matter adds, `(albedo / pi) E`, with `E` the lights' irradiance at the
//! top above the camera times `T` over the camera's depth below the top
//! (and through the sheets above, as item 10 lights a point under them),
//! each cosine floored by [`COSINE_FLOOR`].
//!
//! The rest is the GPU's (`render::gpu`, `shaders/inside.wgsl`): every
//! shown sheet of the frame above the camera's (a later layer) is drawn
//! from beneath, outermost first, multiplying what is beyond it by
//! `T(s_v)` and adding `(1 - T(s_v)) (albedo / pi) E T(s_l)` with no mirror
//! term; the sheet's top is drawn from beneath into a depth target of its
//! own; and a full-screen pass multiplies what is drawn by `T(s)` per
//! band and adds `(1 - T(s)) (albedo / pi) E`, with `s` the distance to
//! the nearer of the drawn point and the top from beneath along the
//! pixel's line. A frame
//! with the camera outside every sheet does none of it.
//!
//! Nothing here moves the camera (`rendering.md` section 8 rule 3).

use crate::light::PointLight;
use crate::light::MAX_LIGHTS;
use crate::render::scene::TileDraw;
use crate::sheet_mesh::COSINE_FLOOR;
use crate::tiles::TileDrawInfo;
use gx_core::surface::{face_axes, TILE_QUADS};

/// One shown sheet along a direction: what [`locate`] finds of it.
#[derive(Clone, Debug, PartialEq)]
pub struct SheetAt {
    /// The sheet layer's index.
    pub layer: usize,
    /// Index of the sheet among the tile's sheet meshes.
    pub mesh: usize,
    /// Distance of the top from the frame's origin along the direction,
    /// meters, rhythms included.
    pub top: f64,
    /// Whether the sheet is present there (its interpolated presence is
    /// at least one half, as the fragment stage draws it).
    pub present: bool,
    /// Extinction per band, per meter.
    pub extinction: [f32; 3],
    /// Albedo per band.
    pub albedo: [f32; 3],
    /// Optical depth along the normal of the shown sheets above, per band.
    pub depth_above: [f32; 3],
    /// The top's unit normal, frame axes.
    pub normal: [f64; 3],
}

/// What lies along one direction from a frame's origin in one drawn tile.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// Distance of the base surface from the origin, meters.
    pub base: f64,
    /// The tile's shown sheets in layer order.
    pub sheets: Vec<SheetAt>,
}

impl Column {
    /// The sheet holding a point at distance `r` from the origin along the
    /// column's direction, as an index into [`Column::sheets`]: below its
    /// top, above what is below it, and present.
    pub fn holding(&self, r: f64) -> Option<usize> {
        let mut below = self.base;
        for (n, s) in self.sheets.iter().enumerate() {
            if s.present {
                if r < s.top && r > below {
                    return Some(n);
                }
                below = below.max(s.top);
            }
        }
        None
    }
}

/// Where the camera is in a sheet, and what that sheet's matter adds.
#[derive(Clone, Debug, PartialEq)]
pub struct InsideView {
    /// The frame whose sheet holds the camera.
    pub frame_id: u64,
    /// The sheet layer's index.
    pub layer: usize,
    /// The camera's depth below the sheet's top along its direction from
    /// the frame's origin, meters.
    pub depth: f64,
    /// Extinction of the sheet at the camera, per band, per meter.
    pub extinction: [f32; 3],
    /// Albedo of the sheet at the camera, per band.
    pub albedo: [f32; 3],
    /// `E`: the lights' irradiance at the top above the camera, through
    /// the sheets above it and the camera's depth, W m^-2 per band.
    pub irradiance: [f32; 3],
}

impl InsideView {
    /// The radiance the sheet's matter adds for a line of infinite length,
    /// `(albedo / pi) E` per band, W m^-2 sr^-1.
    pub fn glow(&self) -> [f32; 3] {
        core::array::from_fn(|b| self.albedo[b] / std::f32::consts::PI * self.irradiance[b])
    }

    /// `T(s)` per band for a length `s` inside the sheet.
    pub fn transmittance(&self, s: f64) -> [f64; 3] {
        self.extinction.map(|k| (-f64::from(k) * s).exp())
    }
}

/// The face coordinates `(i, j)` of unit direction `d` in the vertex grid
/// of tile `t`, `None` when `d` is outside the part of the tile drawn.
fn grid_at(t: &TileDrawInfo, d: [f64; 3]) -> Option<(f64, f64)> {
    let key = t.geometry.key;
    let (n, u, v) = face_axes(key.face);
    let dn = dot(d, n);
    if dn <= 0.0 {
        return None;
    }
    let side = (TILE_QUADS as u64) << key.level;
    let grid = |s: f64, at: u32| 0.5 * (s + 1.0) * side as f64 - f64::from(at) * TILE_QUADS as f64;
    let (i, j) = (grid(dot(d, u) / dn, key.x), grid(dot(d, v) / dn, key.y));
    let (qi, qj) = t.quads();
    let inside = |g: f64, q: &std::ops::Range<usize>| g >= q.start as f64 && g <= q.end as f64;
    (inside(i, &qi) && inside(j, &qj)).then_some((i, j))
}

/// Where the ray from the origin along `d` meets triangle `(a, b, c)`:
/// its distance and the weights of `a`, `b`, `c`, `None` when it misses.
fn ray_triangle(d: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<(f64, [f64; 3])> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1.0e-300 {
        return None;
    }
    let s = a.map(|x| -x);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    let t = dot(e2, q) / det;
    const EDGE: f64 = -1.0e-9;
    (u >= EDGE && v >= EDGE && u + v <= 1.0 - EDGE).then_some((t, [1.0 - u - v, u, v]))
}

/// The distance and weights where the ray along `d` meets the quad at
/// `(i, j)` of a grid whose vertex `n` is at `at(n)`, split from `(i, j)`
/// to `(i + 1, j + 1)` as [`crate::tiles::TileGeometry::indices`].
fn on_quad(
    d: [f64; 3],
    i: usize,
    j: usize,
    at: impl Fn(usize) -> [f64; 3],
) -> Option<(f64, [usize; 3], [f64; 3])> {
    let side = TILE_QUADS + 1;
    let (a, b, c, e) = (
        i + side * j,
        i + 1 + side * j,
        i + 1 + side * (j + 1),
        i + side * (j + 1),
    );
    if let Some((t, w)) = ray_triangle(d, at(a), at(b), at(c)) {
        return Some((t, [a, b, c], w));
    }
    ray_triangle(d, at(a), at(c), at(e)).map(|(t, w)| (t, [a, c, e], w))
}

/// What lies along unit direction `d` (frame axes) in drawn tile `t`, from
/// its own vertices (the morph is left out: at the camera a tile is near
/// its own level), `None` when `d` is outside the part drawn.
pub fn column(t: &TileDrawInfo, d: [f64; 3]) -> Option<Column> {
    let (gi, gj) = grid_at(t, d)?;
    let last = TILE_QUADS - 1;
    let (i, j) = (
        (gi.floor() as usize).min(last),
        (gj.floor() as usize).min(last),
    );
    let g = &t.geometry;
    let (base, _, _) = on_quad(d, i, j, |n| g.positions[n])?;
    let shape = &g.tile_shape.shape;
    let mut sheets = Vec::with_capacity(g.sheets.len());
    for (n, m) in g.sheets.iter().enumerate() {
        // A mesh that cannot show has no data and lies nowhere above the
        // base (`crate::sheet_mesh::can_show`).
        if !m.can_show {
            continue;
        }
        let grids = t.rhythms.get(n).and_then(Option::as_ref);
        let position = |v: usize| match grids {
            Some(r) => crate::rhythm::displaced(m, r, v, shape.radius_xy, shape.radius_z)[0],
            None => m.positions[v],
        };
        let Some((top, v, w)) = on_quad(d, i, j, position) else {
            continue;
        };
        let mix = |f: &dyn Fn(usize) -> f64| w[0] * f(v[0]) + w[1] * f(v[1]) + w[2] * f(v[2]);
        let band = |f: &dyn Fn(usize, usize) -> f32| -> [f32; 3] {
            core::array::from_fn(|b| mix(&|x| f64::from(f(x, b))) as f32)
        };
        let normal = core::array::from_fn(|a| mix(&|x| f64::from(m.normals[x][a])));
        sheets.push(SheetAt {
            layer: m.layer,
            mesh: n,
            top,
            present: mix(&|x| f64::from(m.presence[x][0])) >= 0.5,
            extinction: band(&|x, b| m.extinction[x][b]),
            albedo: band(&|x, b| m.albedo[x][b]),
            depth_above: band(&|x, b| m.depth_above[x][0][b]),
            normal: unit(normal),
        });
    }
    Some(Column { base, sheets })
}

/// The finest drawn tile of the frame along unit direction `d` and what
/// lies along it there; `tiles` are the drawn tiles of any frames.
pub fn locate<'a>(
    tiles: impl IntoIterator<Item = &'a TileDrawInfo>,
    frame_id: u64,
    d: [f64; 3],
) -> Option<(&'a TileDrawInfo, Column)> {
    tiles
        .into_iter()
        .filter(|t| t.geometry.key.frame_id == frame_id && !t.geometry.sheets.is_empty())
        .filter(|t| grid_at(t, d).is_some())
        .max_by_key(|t| t.geometry.key.level)
        .and_then(|t| column(t, d).map(|c| (t, c)))
}

/// The view from inside a sheet, `None` when the camera is in no sheet:
/// for each frame with drawn sheets in `tiles` (in order), the camera at
/// `camera(frame)` (frame coordinates), and the frame's drawn tiles
/// placed as `draws` place them, lit by `lights`, each scaled by the share
/// the frame receives in `shares` (1 for a frame not listed,
/// [`crate::render::scene::Scene::light_shares`]).
pub fn view(
    draws: &[TileDraw],
    lights: &[PointLight],
    shares: &std::collections::BTreeMap<u64, [f32; MAX_LIGHTS]>,
    camera: impl Fn(u64) -> [f64; 3],
) -> Option<InsideView> {
    let mut frames: Vec<u64> = (draws.iter())
        .filter(|t| !t.tile.geometry.sheets.is_empty())
        .map(|t| t.tile.geometry.key.frame_id)
        .collect();
    frames.dedup();
    for frame in frames {
        let p = camera(frame);
        let r = length(p);
        if !(r.is_finite() && r > 0.0) {
            continue;
        }
        let d = p.map(|x| x / r);
        let Some((tile, column)) = locate(draws.iter().map(|t| &t.tile), frame, d) else {
            continue;
        };
        let Some(n) = column.holding(r) else {
            continue;
        };
        let s = &column.sheets[n];
        let draw = (draws.iter())
            .find(|t| std::ptr::eq(&t.tile, tile))
            .expect("the tile is one of the draws");
        let depth = s.top - r;
        let rot = draw.rotation;
        let up: [f64; 3] = core::array::from_fn(|a| {
            (0..3)
                .map(|c| f64::from(rot[c][a]) * s.normal[c])
                .sum::<f64>()
        });
        // The top above the camera, camera-relative, root axes.
        let at = up.map(|x| x * depth);
        let mut irradiance = [0.0f64; 3];
        let share = shares.get(&frame).copied().unwrap_or([1.0; MAX_LIGHTS]);
        for ((l, pos), share) in lights.iter().zip(&draw.lights).zip(share) {
            let to: [f64; 3] = core::array::from_fn(|a| f64::from(pos[a]) - at[a]);
            let d2 = dot(to, to);
            if d2 <= 0.0 {
                continue;
            }
            let ndl = dot(up, to) / d2.sqrt();
            if ndl <= 0.0 {
                continue;
            }
            let c = ndl.max(f64::from(COSINE_FLOOR));
            for (b, e) in irradiance.iter_mut().enumerate() {
                let tau = f64::from(s.depth_above[b]) + f64::from(s.extinction[b]) * depth;
                *e += f64::from(l.intensity[b] * share) / d2 * ndl * (-tau / c).exp();
            }
        }
        return Some(InsideView {
            frame_id: frame,
            layer: s.layer,
            depth,
            extinction: s.extinction,
            albedo: s.albedo,
            irradiance: irradiance.map(|x| x as f32),
        });
    }
    None
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = length(a);
    if l > 0.0 {
        a.map(|x| x / l)
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sheet(layer: usize, top: f64, present: bool) -> SheetAt {
        SheetAt {
            layer,
            mesh: layer,
            top,
            present,
            extinction: [0.1; 3],
            albedo: [0.5; 3],
            depth_above: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
        }
    }

    #[test]
    fn a_point_is_held_by_the_sheet_between_what_is_below_and_its_top() {
        let c = Column {
            base: 100.0,
            sheets: vec![
                sheet(2, 110.0, true),
                sheet(3, 105.0, true),
                sheet(4, 130.0, true),
            ],
        };
        assert_eq!(c.holding(99.0), None);
        assert_eq!(c.holding(101.0), Some(0));
        // Sheet 3's top is under sheet 2's: it holds nothing.
        assert_eq!(c.holding(108.0), Some(0));
        assert_eq!(c.holding(120.0), Some(2));
        assert_eq!(c.holding(131.0), None);
        let absent = Column {
            base: 100.0,
            sheets: vec![sheet(2, 110.0, false), sheet(3, 120.0, true)],
        };
        assert_eq!(absent.holding(105.0), Some(1));
    }

    #[test]
    fn the_ray_meets_a_triangle_at_its_distance() {
        let a = [-1.0, -1.0, 5.0];
        let b = [3.0, -1.0, 5.0];
        let c = [-1.0, 3.0, 5.0];
        let (t, w) = ray_triangle([0.0, 0.0, 1.0], a, b, c).unwrap();
        assert!((t - 5.0).abs() < 1.0e-12);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        assert!(ray_triangle([0.0, 0.0, -1.0], a, b, c).is_none_or(|(t, _)| t < 0.0));
        assert!(ray_triangle(unit([5.0, 5.0, 1.0]), a, b, c).is_none());
    }
}
