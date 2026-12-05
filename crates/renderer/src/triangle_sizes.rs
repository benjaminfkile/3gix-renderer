//! How large the drawn surface tiles' triangles are on the screen: a
//! measurement for the flight report (`crate::flight_report`), not a rule
//! anything is drawn by.
//!
//! Each drawn tile's grid is looked at in blocks of [`BLOCK`] quads a
//! side. A block is taken as flat: its area and normal come from its four
//! corner vertices, and its distance and direction from their mean. Its
//! triangles are all given the block's mean size on the screen,
//! `focal^2 * area * cos / distance^2` square pixels over the block's
//! triangle count, with `cos` the cosine between the block's normal and
//! the direction to the camera. A block facing away from the camera, one
//! behind it, and one outside the picture are counted apart, since their
//! triangles cover no pixel. The morph and the sheets' own tops are left
//! out: every mesh of a tile is counted with the base's shape.

use crate::camera::Camera;
use crate::farfield::focal_px;
use crate::tiles::TileDrawInfo;
use gx_core::frames::FrameSystem;
use gx_core::surface::{TILE_QUADS, TILE_VERTICES};
use gx_core::units::Vec3;
use std::collections::BTreeMap;

/// Quads along a block's side.
pub const BLOCK: usize = 8;

/// The upper bounds, square pixels, of the size classes of triangles in
/// the picture and facing the camera; a last class holds the rest.
pub const AREA_BOUNDS_PX: [f64; 5] = [0.25, 1.0, 4.0, 16.0, 64.0];

/// Triangles drawn by where they are and how large they come out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleSizes {
    /// Triangles outside the picture (to a side of it or behind the
    /// camera): drawn for the view's margin.
    pub outside: u64,
    /// Triangles in the picture facing away from the camera.
    pub facing_away: u64,
    /// Triangles in the picture facing the camera, by mean size: one count
    /// per bound of [`AREA_BOUNDS_PX`] (smaller than it and not smaller
    /// than the bound before), then the rest.
    pub by_area: [u64; AREA_BOUNDS_PX.len() + 1],
    /// Square pixels the triangles of [`TriangleSizes::by_area`] cover
    /// together, hidden ones included.
    pub covered_px: f64,
    /// Tiles (whole or in part) and triangles drawn per tile level.
    pub by_level: BTreeMap<u8, (u64, u64)>,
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

/// The camera as one frame sees it: where it is, the three axes of its
/// view, and the picture's half extents.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Eye {
    /// The camera, frame coordinates, meters.
    pub position: [f64; 3],
    /// The view direction, frame axes.
    pub forward: [f64; 3],
    /// The picture's up, frame axes.
    pub up: [f64; 3],
    /// Tangents of half the picture's horizontal and vertical angles.
    pub half_tan: (f64, f64),
    /// Pixels per unit tangent ([`focal_px`]).
    pub focal: f64,
}

impl Eye {
    /// The camera of a `view_px` picture as frame `frame_id` sees it.
    pub fn of(system: &FrameSystem, camera: &Camera, view_px: (u32, u32), frame_id: u64) -> Eye {
        let to_frame = system.root_orientation(frame_id).conjugate();
        let axis = |v: Vec3| {
            let v = to_frame.rotate(camera.root_orientation(system).rotate(v));
            [v.x, v.y, v.z]
        };
        let p = crate::stream::camera_in_frame(system, camera, frame_id);
        let half_y = (0.5 * camera.fov_y).tan();
        let aspect = f64::from(view_px.0.max(1)) / f64::from(view_px.1.max(1));
        Eye {
            position: [p.x, p.y, p.z],
            forward: axis(Vec3::new(0.0, 0.0, -1.0)),
            up: axis(Vec3::new(0.0, 1.0, 0.0)),
            half_tan: (half_y * aspect, half_y),
            focal: focal_px(f64::from(view_px.1.max(1)), camera.fov_y),
        }
    }
}

impl TriangleSizes {
    /// Adds one drawn tile as `eye` sees it.
    pub fn add(&mut self, tile: &TileDrawInfo, eye: &Eye) {
        let g = &tile.geometry;
        let (is, js) = tile.quads();
        let quads = (is.len() * js.len()).max(1);
        // Every mesh of the tile (the base, its shown sheets) draws the
        // same quads.
        let meshes = (tile.triangles() / (2 * quads)) as u64;
        let level = self.by_level.entry(g.key.level).or_default();
        level.0 += 1;
        level.1 += tile.triangles() as u64;
        if meshes == 0 || g.positions.len() != TILE_VERTICES * TILE_VERTICES {
            return;
        }
        let right = cross(eye.forward, eye.up);
        let at =
            |i: usize, j: usize| g.positions[j.min(TILE_QUADS) * TILE_VERTICES + i.min(TILE_QUADS)];
        for j0 in js.clone().step_by(BLOCK) {
            for i0 in is.clone().step_by(BLOCK) {
                let (i1, j1) = ((i0 + BLOCK).min(is.end), (j0 + BLOCK).min(js.end));
                let triangles = (2 * (i1 - i0) * (j1 - j0)) as u64 * meshes;
                let (a, b, c, d) = (at(i0, j0), at(i1, j0), at(i1, j1), at(i0, j1));
                let center = [0, 1, 2].map(|k| 0.25 * (a[k] + b[k] + c[k] + d[k]));
                let to_block = sub(center, eye.position);
                let depth = dot(to_block, eye.forward);
                let inside = depth > 0.0
                    && dot(to_block, right).abs() <= depth * eye.half_tan.0
                    && dot(to_block, eye.up).abs() <= depth * eye.half_tan.1;
                if !inside {
                    self.outside += triangles;
                    continue;
                }
                // The cross product of the diagonals: the block's normal,
                // twice its area long. Which of its two directions is the
                // outside comes from the format: a tile's heights are
                // measured outward from a reference shape around the
                // frame's origin (`matter-format.md` section 10).
                let n = cross(sub(c, a), sub(d, b));
                let n = if dot(n, center) < 0.0 {
                    [-n[0], -n[1], -n[2]]
                } else {
                    n
                };
                let distance2 = dot(to_block, to_block).max(1e-12);
                let facing = -dot(n, to_block) / distance2.sqrt();
                if facing <= 0.0 {
                    self.facing_away += triangles;
                    continue;
                }
                let px = eye.focal * eye.focal * 0.5 * facing / distance2;
                let each = px * meshes as f64 / triangles as f64;
                let class = AREA_BOUNDS_PX
                    .iter()
                    .position(|bound| each < *bound)
                    .unwrap_or(AREA_BOUNDS_PX.len());
                self.by_area[class] += triangles;
                self.covered_px += px * meshes as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_size_classes_are_ascending() {
        assert!(AREA_BOUNDS_PX.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(TILE_QUADS % BLOCK, 0);
    }
}
