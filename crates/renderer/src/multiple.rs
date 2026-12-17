//! Light scattered more than once: the estimate of `M` (`rendering.md`
//! section 9 item 6, where `M` stands in item 1), on the CPU in `f64`, the
//! form the GPU's table takes and the result the GPU's port is checked
//! against. [`crate::reference::scattered_more`] is the reference it is
//! measured against.
//!
//! # The method
//!
//! After Hillaire (2020, "A Scalable and Production Ready ... Rendering
//! Technique", Eurographics Symposium on Rendering), computed from the
//! frame's own gas tiles ([`GasField`]) and its own coarse matter
//! ([`Tops`], `rendering.md` 9 item 3) rather than from gas that is the
//! same all around a ball. Everything after the first scattering is taken
//! as spread evenly over directions. At a point `x`, for a light far away
//! in the unit direction `l` delivering irradiance 1 in every band with
//! nothing in the way ([`estimate_at`]):
//!
//! - along each of [`TableSize::directions`] lines from `x`, evenly spread
//!   over all directions (a sunflower spiral: line `i` of `N` at the
//!   cosine `1 - (2 i + 1) / N` from the ellipsoid's normal at `x`, turned
//!   by `i` golden angles, so every point sees the same pattern about its
//!   horizon; with the spiral fixed to the frame's axes, neighbouring
//!   points differed by up to 70 percent at 64 lines),
//!   up to where the line meets the frame's coarse top or leaves the ball
//!   around the gas, at [`TableSize::steps`] samples (step `j` from
//!   `(j / S)^2` to `((j + 1) / S)^2` of the line, read at its middle and
//!   integrated exactly for constant gas):
//!   - the light scattered once at the sample toward `x`, arriving at `x`:
//!     `L_2 = integral of T_v k_s p(l . w) E dt`, with `p` each layer's law
//!     and `E = T_l V` the light reaching the sample: `T_l` integrated
//!     along `l` to where the line leaves the ball in
//!     [`TableSize::light_steps`] steps spaced the same way, `V` 0 when a
//!     step's end lies below the coarse top and 1 otherwise (a light far
//!     away taken as a point);
//!   - the share of light spread evenly at the samples that is scattered
//!     again toward `x`: `f = integral of T_v k_s dt`;
//! - `L_2` and `f` are the means over the lines, and
//!   `M = L_2 / (1 - f)` ([`Spread`]): the sum `L_2 (1 + f + f^2 + ...)`
//!   of every further scattering, each spread evenly, `f` below 1.
//!
//! What it leaves out: the law of the gas after the second scattering (it
//! is spread evenly), the light the frame's surface reflects back into the
//! gas, and the gas's own thermal light scattered (neither is in `M` of
//! the reference either), and how `f` changes from place to place (it is
//! taken where `M` is wanted). The errors measured against the reference
//! are in `tests/scattered_more.rs` and `rendering.md` item 6.
//!
//! # The table
//!
//! [`Table`] holds `M` per unit of the light's irradiance with nothing in
//! the way, by the axes of the gas pass's optical depth table, so it does
//! not depend on where any light is: nothing is made again when a light
//! turns, and any number of lights read the same table. Axes:
//!
//! - place: [`TableSize::places`] nodes per face edge at face coordinates
//!   `-1 + 2 i / (P - 1)`, bilinear between them;
//! - height above the reference ellipsoid: [`TableSize::heights`] nodes
//!   from the node's low (the higher of its coarse top and the lowest
//!   stored height) to the highest stored height, spaced as the square of
//!   an even step;
//! - the cosine `mu` between the light's direction and the ellipsoid's
//!   normal: [`TableSize::cosines`] nodes at `mu = u |u|` for `u` evenly
//!   from `-1` to `1`, finer near the horizon, where `M` falls past the lit
//!   side's edge (with even nodes, 12 of them, the table was off by 30
//!   times the estimate 10 degrees past the edge);
//! - the light's direction around the normal: [`TableSize::around`] nodes,
//!   periodic, from the face's own `u` axis laid across the normal.
//!
//! Linear between nodes on every axis. On the GPU: per light, four places
//! times two directions around, each one filtered read of an
//! `Rgba16Float` 3D texture over height and cosine, eight reads (four with
//! one direction around), the count the optical depth table already takes.
//! A light's `M` at a point is the table's value times `I / d^2` and
//! whatever else hides or dims the light at the point itself
//! ([`crate::reference::march_line_with`]).
//!
//! What this form cannot hold: a light near the frame (its direction and
//! distance change over the gas; the table takes both from the point
//! where `M` is wanted), and other frames' matter and gas between the
//! light and the gas around the point (only their effect at the point
//! itself is taken, so a second frame's shadow reaches `M` as sharp as
//! the direct light's, where the true `M` is blurred over the gas around
//! the shadow). Measured in `tests/scattered_more.rs`.

use crate::gas::{ellipsoid_normal, GasField};
use crate::reference::Tops;
use gx_core::gas::{phase, BANDS};
use gx_core::key::SURFACE_FACES;
use gx_core::surface::face_axes;
use std::f64::consts::PI;

type V3 = [f64; 3];

/// How the golden angle turns the sunflower's points: `pi (3 - sqrt 5)`.
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add_scaled(a: V3, b: V3, s: f64) -> V3 {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    a.map(|x| x / l)
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The size of a [`Table`] and how finely each of its values is computed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TableSize {
    /// Place nodes per face edge, at least 2.
    pub places: usize,
    /// Height nodes, at least 2.
    pub heights: usize,
    /// Nodes of the light's cosine from the normal, at least 2.
    pub cosines: usize,
    /// Nodes of the light's direction around the normal, at least 1.
    pub around: usize,
    /// Lines from each point, evenly over all directions.
    pub directions: usize,
    /// Samples along each line.
    pub steps: usize,
    /// Steps along the line from a sample toward the light.
    pub light_steps: usize,
}

/// The table the GPU makes: `6 x 8^2` places, 16 heights, 16 cosines, 4
/// directions around, 393,216 values of 8 bytes (`Rgba16Float`), 3.0 MiB a
/// frame with gas; each value from 64 lines of 24 samples.
pub const GPU_SIZE: TableSize = TableSize {
    places: 8,
    heights: 16,
    cosines: 16,
    around: 4,
    directions: 64,
    steps: 24,
    light_steps: 16,
};

impl TableSize {
    /// The number of values.
    pub fn values(&self) -> usize {
        SURFACE_FACES as usize
            * self.places
            * self.places
            * self.around
            * self.heights
            * self.cosines
    }

    /// Bytes on the GPU: 8 a value (`Rgba16Float`).
    pub fn gpu_bytes(&self) -> u64 {
        8 * self.values() as u64
    }

    /// The lines marched to make the whole table.
    pub fn lines(&self) -> u64 {
        self.values() as u64 * self.directions as u64
    }

    /// The samples of the gas read to make the whole table as
    /// [`estimate_at`] does it: per line sample, one at the sample and one
    /// per step toward the light.
    pub fn gas_reads(&self) -> u64 {
        self.lines() * self.steps as u64 * (1 + self.light_steps as u64)
    }
}

/// What [`estimate_at`] gives, per band, per unit of the light's
/// irradiance with nothing in the way.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Spread {
    /// `L_2`: the light scattered once on the way and arriving at the
    /// point, averaged over directions, sr^-1.
    pub second: [f64; BANDS],
    /// `f`: the share of light spread evenly about the point that is
    /// scattered again toward it.
    pub again: [f64; BANDS],
    /// `M = L_2 / (1 - f)`, sr^-1.
    pub more: [f64; BANDS],
}

/// The point of frame coordinates at height `h` over face coordinates
/// `(s, t)` of `face`, on the ellipsoid of radii `a` and `c`: the inverse
/// of [`crate::gas::place`].
pub fn point_at(face: u8, s: f64, t: f64, h: f64, a: f64, c: f64) -> V3 {
    let (n, u, v) = face_axes(face);
    let d: V3 = core::array::from_fn(|k| n[k] + s * u[k] + t * v[k]);
    let q = (d[0] * d[0] + d[1] * d[1]) / (a * a) + d[2] * d[2] / (c * c);
    let foot = d.map(|x| x / q.sqrt());
    let normal = unit([foot[0] / (a * a), foot[1] / (a * a), foot[2] / (c * c)]);
    add_scaled(foot, normal, h)
}

/// The frame's gas and coarse matter as the estimate reads them.
struct Gas<'a> {
    field: &'a GasField,
    tops: Option<&'a Tops>,
    shell: f64,
}

impl Gas<'_> {
    fn new<'a>(field: &'a GasField, tops: Option<&'a Tops>) -> Option<Gas<'a>> {
        let high = field.highest()?;
        Some(Gas {
            field,
            tops,
            shell: field.radius_xy.max(field.radius_z) + high.max(0.0),
        })
    }

    /// True when `q` lies below the frame's coarse top.
    fn below(&self, q: V3) -> bool {
        let Some(tops) = self.tops else {
            return false;
        };
        let Some((face, s, t, h)) = self.field.place(q) else {
            return true;
        };
        tops.coarse_top(face, s, t).is_some_and(|top| h < top)
    }

    /// How far along the unit `dir` from `q` the line leaves the ball
    /// around the gas.
    fn exit(&self, q: V3, dir: V3) -> f64 {
        let b = dot(q, dir);
        let c = dot(q, q) - self.shell * self.shell;
        let disc = b * b - c;
        if disc <= 0.0 {
            return 0.0;
        }
        (-b + disc.sqrt()).max(0.0)
    }

    /// `T_l V` at `y` for a light far away along the unit `l`.
    fn light(&self, y: V3, l: V3, steps: usize) -> [f64; BANDS] {
        let len = self.exit(y, l);
        let mut tau = [0.0; BANDS];
        for j in 0..steps {
            let (t0, t1) = (spaced(j, steps) * len, spaced(j + 1, steps) * len);
            if self.below(add_scaled(y, l, t1)) {
                return [0.0; BANDS];
            }
            let g = self.field.sample(add_scaled(y, l, 0.5 * (t0 + t1)));
            for (t, k) in tau.iter_mut().zip(g.extinction) {
                *t += k * (t1 - t0);
            }
        }
        tau.map(|t| (-t).exp())
    }

    /// How far along the unit `dir` from `x` the line runs before it
    /// meets the coarse top or leaves the ball: tested at the ends of the
    /// line's steps, then halved down to the edge.
    fn line_length(&self, x: V3, dir: V3, steps: usize) -> f64 {
        let len = self.exit(x, dir);
        let mut before = 0.0;
        for j in 1..=4 * steps {
            let t = spaced(j, 4 * steps) * len;
            if self.below(add_scaled(x, dir, t)) {
                let (mut lo, mut hi) = (before, t);
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    if self.below(add_scaled(x, dir, mid)) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return lo;
            }
            before = t;
        }
        len
    }
}

/// `(j / n)^2`: the spacing of steps along a line, finer near its start.
fn spaced(j: usize, n: usize) -> f64 {
    let u = j as f64 / n as f64;
    u * u
}

/// The estimate at `x` (frame coordinates) for a light far away along the
/// unit `l` (frame axes, toward the light) delivering irradiance 1 with
/// nothing in the way (module docs). Zero without gas.
pub fn estimate_at(
    field: &GasField,
    tops: Option<&Tops>,
    x: V3,
    l: V3,
    size: &TableSize,
) -> Spread {
    let Some(gas) = Gas::new(field, tops) else {
        return Spread::default();
    };
    let n = size.directions.max(1);
    let up = ellipsoid_normal(x, field.radius_xy, field.radius_z).unwrap_or([0.0, 0.0, 1.0]);
    let (e1, e2) = {
        let helper = if up[0].abs() < 0.6 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e1 = unit(cross(up, helper));
        (e1, cross(up, e1))
    };
    let mut second = [0.0; BANDS];
    let mut again = [0.0; BANDS];
    for i in 0..n {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let a = i as f64 * GOLDEN_ANGLE;
        let w: V3 = core::array::from_fn(|k| r * (a.cos() * e1[k] + a.sin() * e2[k]) + z * up[k]);
        let len = gas.line_length(x, w, size.steps);
        let mut t_v = [1.0; BANDS];
        for j in 0..size.steps {
            let (t0, t1) = (spaced(j, size.steps) * len, spaced(j + 1, size.steps) * len);
            let ds = t1 - t0;
            let y = add_scaled(x, w, 0.5 * (t0 + t1));
            let g = field.sample(y);
            if g.extinction.iter().all(|&k| k <= 0.0) {
                continue;
            }
            let e = gas.light(y, l, size.light_steps);
            for b in 0..BANDS {
                let k = g.extinction[b];
                let through = (-k * ds).exp();
                let span = if k * ds > 1e-12 {
                    (1.0 - through) / k
                } else {
                    ds
                };
                let mut lit = 0.0;
                for layer in &g.layers {
                    lit += layer.scattering[b] * phase(layer.forward, dot(l, w));
                }
                second[b] += t_v[b] * lit * e[b] * span;
                again[b] += t_v[b] * g.scattering[b] * span;
                t_v[b] *= through;
            }
        }
    }
    let second = second.map(|s| s / n as f64);
    let again = again.map(|s| s / n as f64);
    let more = core::array::from_fn(|b| {
        if again[b] < 1.0 {
            second[b] / (1.0 - again[b])
        } else {
            0.0
        }
    });
    Spread {
        second,
        again,
        more,
    }
}

/// The face's own `u` axis laid across the unit normal `n`, and the axis
/// across both: where the direction around the normal is counted from.
fn around_axes(face: u8, n: V3) -> (V3, V3) {
    let u = face_axes(face).1;
    let e1 = unit(add_scaled(u, n, -dot(u, n)));
    (e1, cross(n, e1))
}

/// `M` per unit of a light's irradiance with nothing in the way, over one
/// frame's gas (module docs, "The table"). Made in parts
/// ([`Table::make_part`]), as the GPU makes it over several frames.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// The frame.
    pub frame_id: u64,
    /// Its size.
    pub size: TableSize,
    radius_xy: f64,
    radius_z: f64,
    high: f64,
    /// Per place node (face, row, column): the lowest height node.
    lows: Vec<f64>,
    /// Per value, in the order of [`Table::index`]: `M` per band.
    values: Vec<[f64; BANDS]>,
}

impl Table {
    /// A table of `size` over `field` with every value 0 (made by
    /// [`Table::make_part`]); `tops` is the frame's coarse matter. `None`
    /// without gas.
    pub fn new(field: &GasField, tops: Option<&Tops>, size: TableSize) -> Option<Table> {
        let high = field.highest()?;
        let lowest = field.lowest()?;
        let p = size.places.max(2);
        let size = TableSize {
            places: p,
            heights: size.heights.max(2),
            cosines: size.cosines.max(2),
            around: size.around.max(1),
            ..size
        };
        let mut lows = Vec::with_capacity(SURFACE_FACES as usize * p * p);
        for face in 0..SURFACE_FACES {
            for j in 0..p {
                for i in 0..p {
                    let (s, t) = (node(i, p), node(j, p));
                    let top = tops.and_then(|tops| tops.coarse_top(face, s, t));
                    lows.push(top.map_or(lowest, |top| top.max(lowest)).min(high));
                }
            }
        }
        Some(Table {
            frame_id: field.frame_id,
            size,
            radius_xy: field.radius_xy,
            radius_z: field.radius_z,
            high,
            lows,
            values: vec![[0.0; BANDS]; size.values()],
        })
    }

    /// [`Table::new`] made whole.
    pub fn build(field: &GasField, tops: Option<&Tops>, size: TableSize) -> Option<Table> {
        let mut t = Table::new(field, tops, size)?;
        let all = t.values.len();
        t.make_part(field, tops, 0..all);
        Some(t)
    }

    /// The index of the value at place node `(i, j)` of `face`, direction
    /// around `a`, height `k`, and cosine `c`.
    pub fn index(&self, face: u8, i: usize, j: usize, a: usize, k: usize, c: usize) -> usize {
        let z = &self.size;
        ((((face as usize * z.places + j) * z.places + i) * z.around + a) * z.heights + k)
            * z.cosines
            + c
    }

    /// The value at index `n` ([`Table::index`]): `M` per band.
    pub fn value(&self, n: usize) -> [f64; BANDS] {
        self.values[n]
    }

    /// Sets the value at index `n` ([`Table::index`]): for a table made
    /// elsewhere (the GPU's, read back) to be read as this one is.
    pub fn set_value(&mut self, n: usize, v: [f64; BANDS]) {
        self.values[n] = v;
    }

    /// Makes the values of `range` (indices of [`Table::index`]) from
    /// `field` and `tops`, the same as given to [`Table::new`].
    pub fn make_part(
        &mut self,
        field: &GasField,
        tops: Option<&Tops>,
        range: core::ops::Range<usize>,
    ) {
        let z = self.size;
        for n in range.start..range.end.min(self.values.len()) {
            let c = n % z.cosines;
            let k = (n / z.cosines) % z.heights;
            let a = (n / (z.cosines * z.heights)) % z.around;
            let place = n / (z.cosines * z.heights * z.around);
            let i = place % z.places;
            let j = (place / z.places) % z.places;
            let face = (place / (z.places * z.places)) as u8;
            let low = self.lows[place];
            let h = low + (self.high - low) * spaced(k, z.heights - 1);
            let (s, t) = (node(i, z.places), node(j, z.places));
            let x = point_at(face, s, t, h, self.radius_xy, self.radius_z);
            let Some(nrm) = ellipsoid_normal(x, self.radius_xy, self.radius_z) else {
                continue;
            };
            let (e1, e2) = around_axes(face, nrm);
            let u = -1.0 + 2.0 * c as f64 / (z.cosines - 1) as f64;
            let mu = u * u.abs();
            let phi = 2.0 * PI * a as f64 / z.around as f64;
            let side = (1.0 - mu * mu).max(0.0).sqrt();
            let l: V3 = core::array::from_fn(|m| {
                mu * nrm[m] + side * (phi.cos() * e1[m] + phi.sin() * e2[m])
            });
            self.values[n] = estimate_at(field, tops, x, l, &z).more;
        }
    }

    /// `M` per unit of a light's irradiance with nothing in the way, at
    /// `q` (frame coordinates) for a light along the unit `l` (frame axes,
    /// toward the light): linear between the nodes of every axis (module
    /// docs). Zero at the frame's origin.
    pub fn more(&self, q: V3, l: V3) -> [f64; BANDS] {
        let z = &self.size;
        let Some((face, s, t, h)) = crate::gas::place(q, self.radius_xy, self.radius_z) else {
            return [0.0; BANDS];
        };
        let Some(nrm) = ellipsoid_normal(q, self.radius_xy, self.radius_z) else {
            return [0.0; BANDS];
        };
        let (e1, e2) = around_axes(face, nrm);
        let mu = dot(l, nrm).clamp(-1.0, 1.0);
        let mut phi = dot(l, e2).atan2(dot(l, e1));
        if phi < 0.0 {
            phi += 2.0 * PI;
        }
        let split = |x: f64, n: usize| {
            let x = x.clamp(0.0, (n - 1) as f64);
            let i = (x as usize).min(n.saturating_sub(2));
            (i, x - i as f64)
        };
        let (i0, fi) = split(0.5 * (s + 1.0) * (z.places - 1) as f64, z.places);
        let (j0, fj) = split(0.5 * (t + 1.0) * (z.places - 1) as f64, z.places);
        let u = mu.signum() * mu.abs().sqrt();
        let (c0, fc) = split(0.5 * (u + 1.0) * (z.cosines - 1) as f64, z.cosines);
        let around = phi / (2.0 * PI) * z.around as f64;
        let a0 = (around as usize).min(z.around - 1);
        let fa = around - a0 as f64;
        let a1 = (a0 + 1) % z.around;
        let mut out = [0.0; BANDS];
        for (dj, wj) in [(0, 1.0 - fj), (1, fj)] {
            for (di, wi) in [(0, 1.0 - fi), (1, fi)] {
                let (i, j) = (i0 + di, j0 + dj);
                let low = self.lows[(face as usize * z.places + j) * z.places + i];
                let span = self.high - low;
                let rise = if span > 0.0 {
                    ((h - low) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (k0, fk) = split(rise.sqrt() * (z.heights - 1) as f64, z.heights);
                for (a, wa) in [(a0, 1.0 - fa), (a1, fa)] {
                    for (dk, wk) in [(0, 1.0 - fk), (1, fk)] {
                        for (dc, wc) in [(0, 1.0 - fc), (1, fc)] {
                            let w = wj * wi * wa * wk * wc;
                            if w == 0.0 {
                                continue;
                            }
                            let v = self.values[self.index(face, i, j, a, k0 + dk, c0 + dc)];
                            for b in 0..BANDS {
                                out[b] += w * v[b];
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// The face coordinate of node `i` of `n`.
fn node(i: usize, n: usize) -> f64 {
    -1.0 + 2.0 * i as f64 / (n - 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_placed_by_face_and_height_is_found_there_again() {
        let (a, c) = (7.0e5, 6.1e5);
        for face in 0..SURFACE_FACES {
            for &(s, t, h) in &[(0.0, 0.0, 10.0), (-0.7, 0.4, 3.0e3), (0.95, -0.95, 4.2e4)] {
                let q = point_at(face, s, t, h, a, c);
                let (f2, s2, t2, h2) = crate::gas::place(q, a, c).unwrap();
                assert_eq!(f2, face);
                assert!((s2 - s).abs() < 1e-9 && (t2 - t).abs() < 1e-9);
                assert!((h2 - h).abs() < 1e-6 * h.abs().max(1.0), "{h2} {h}");
            }
        }
    }

    #[test]
    fn the_gpu_table_is_three_mebibytes() {
        assert_eq!(GPU_SIZE.values(), 393_216);
        assert_eq!(GPU_SIZE.gpu_bytes(), 3_145_728);
    }
}
