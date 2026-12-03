//! The agitation pattern (`rendering.md` section 7 item 13,
//! `matter-format.md` section 12.3): the shape the renderer gives an
//! agitated top, a continuous function of position in frame coordinates
//! and universe time only. This module is the reference implementation;
//! `pattern` and its helpers in `shaders/surface.wgsl` are the same
//! function on the GPU, and the documentation of the exact function is
//! `docs/architecture.md` ("The agitation pattern").
//!
//! Bands are lattices of cell size `2^j` meters. A point with agitation
//! height `h` and length `L` uses the bands `j0 = floor(log2 L)` and
//! `j0 + 1`, weighted `1 - f` and `f` (`f = log2 L - j0`), and for each one
//! band finer at half its weight ([`band_weights`]); the weights are
//! scaled so the root mean square height is `h` ([`NOISE_RMS`]). Each band
//! is three-dimensional gradient noise ([`noise`]) periodic every
//! [`PERIOD`] cells per axis, evaluated at `p / 2^j - u s tau / 2^j`, with
//! `u` the direction along the top, `s` the speed the law gives a length
//! `2^j` under the frame's own gravity
//! (`gx_core::overlay::agitation_speed`), and `tau` the time into a
//! window of `W = 8 2^j / s` seconds. Each band is drawn in two phases half
//! a window apart, each with its own lattice offset per window
//! ([`window_offset`]), blended by `w_a = sin^2(pi tau_a / W)` and
//! `w_b = 1 - w_a`, so a phase weighs zero where it restarts, and divided
//! by `sqrt(w_a^2 + w_b^2)` to keep the root mean square.
//!
//! The GPU cannot hold `p / 2^j` for a frame-sized `p`: per band the
//! anchor's lattice position is split in `f64` into a whole cell (modulo
//! [`PERIOD`], with the window's offset added) and a fraction
//! ([`Bands::new`]); the shader adds the anchor-relative position over
//! `2^j`. [`at_anchor`] is that path on the CPU in `f32`, as the shader
//! computes it.

use gx_core::overlay::{agitation_length, agitation_speed, Agitation};

/// Cells per axis after which every band repeats.
pub const PERIOD: i64 = 4096;

/// The finest band any agitation length uses: one finer than
/// `floor(log2 L)` for the shortest length a code gives.
pub const J_LOW: i32 = -5;

/// Bands the uniforms carry, `J_LOW ..= J_LOW + BANDS - 1`: up to one
/// coarser than `floor(log2 L)` for the longest length a code gives.
pub const BANDS: usize = 20;

/// Windows a band's travel spans, in cells: `W = WINDOW_CELLS 2^j / s`.
pub const WINDOW_CELLS: f64 = 8.0;

/// Root mean square of one band of [`noise`] over its lattice: the
/// weights are divided by it so the pattern's is `h`. Measured over a
/// large patch (`tests::noise_rms_is_the_constant`).
pub const NOISE_RMS: f64 = 0.2699;

/// A band is displaced (moves the top) when its cell is at least this
/// many quads of its tile long; finer ones only widen the roughness.
pub const QUADS_PER_DISPLACED_CELL: f64 = 4.0;

/// The fixed rotation from frame axes to lattice axes: no plane of frame
/// axes lies along a plane of the lattice, so a top level in frame axes
/// samples every fraction of a cell (`TURN` in the shader).
pub const TURN: [[f64; 3]; 3] = [
    [0.483366733, -0.188376754, 0.854909820],
    [0.688176353, 0.685370741, -0.238076152],
    [-0.541082164, 0.703406814, 0.460921844],
];

/// `v` in lattice axes ([`TURN`]).
pub fn turn(v: [f64; 3]) -> [f64; 3] {
    TURN.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

/// [`turn`] in `f32`, as the shader.
pub fn turn_f32(v: [f32; 3]) -> [f32; 3] {
    TURN.map(|r| r[0] as f32 * v[0] + r[1] as f32 * v[1] + r[2] as f32 * v[2])
}

/// The 32 bit integer hash of the lattice (`hash` in the shader).
pub fn hash(x: u32) -> u32 {
    let mut h = x;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// The hash of lattice cell `c` (each axis modulo [`PERIOD`]) of band `j`.
pub fn cell_hash(c: [i64; 3], j: i32) -> u32 {
    let m = |v: i64| (v.rem_euclid(PERIOD)) as u32;
    let mut h = hash((j + 64) as u32);
    h = hash(h ^ m(c[0]));
    h = hash(h ^ m(c[1]));
    hash(h ^ m(c[2]))
}

/// The gradient of a lattice corner from its hash: one of the twelve
/// vectors to the edge midpoints of a cube.
pub fn gradient(h: u32) -> [f64; 3] {
    match h % 12 {
        0 => [1.0, 1.0, 0.0],
        1 => [-1.0, 1.0, 0.0],
        2 => [1.0, -1.0, 0.0],
        3 => [-1.0, -1.0, 0.0],
        4 => [1.0, 0.0, 1.0],
        5 => [-1.0, 0.0, 1.0],
        6 => [1.0, 0.0, -1.0],
        7 => [-1.0, 0.0, -1.0],
        8 => [0.0, 1.0, 1.0],
        9 => [0.0, -1.0, 1.0],
        10 => [0.0, 1.0, -1.0],
        _ => [0.0, -1.0, -1.0],
    }
}

/// The quintic fade `6t^5 - 15t^4 + 10t^3`.
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Gradient noise of band `j` at lattice cell `c` and fraction `f`
/// (each in `0 ..= 1`): the eight corners' gradients dotted with the
/// offsets from them, blended by the quintic fade. Zero at every lattice
/// point, continuous with its first two derivatives.
pub fn noise(c: [i64; 3], f: [f64; 3], j: i32) -> f64 {
    let w = f.map(fade);
    let mut sum = 0.0;
    for corner in 0..8u32 {
        let o = [corner & 1, (corner >> 1) & 1, corner >> 2].map(i64::from);
        let g = gradient(cell_hash([c[0] + o[0], c[1] + o[1], c[2] + o[2]], j));
        let d: [f64; 3] = core::array::from_fn(|n| f[n] - o[n] as f64);
        let mut weight = 1.0;
        for n in 0..3 {
            weight *= if o[n] == 1 { w[n] } else { 1.0 - w[n] };
        }
        sum += weight * (g[0] * d[0] + g[1] * d[1] + g[2] * d[2]);
    }
    sum
}

/// The bands a point of agitation length `length` uses and their
/// weights before scaling (module docs): `[(j0 - 1, (1 - f) / 2),
/// (j0, (1 - f) + f / 2), (j0 + 1, f)]`.
pub fn band_weights(length: f64) -> [(i32, f64); 3] {
    let l = length.max(f64::MIN_POSITIVE).log2();
    let j0 = l.floor();
    let f = l - j0;
    let j0 = j0 as i32;
    [
        (j0 - 1, 0.5 * (1.0 - f)),
        (j0, (1.0 - f) + 0.5 * f),
        (j0 + 1, f),
    ]
}

/// The amplitude of each band of [`band_weights`] for a point of height
/// `h`: its weight times `h / (NOISE_RMS sqrt(sum of weights^2))`.
pub fn amplitudes(h: f64, length: f64) -> [(i32, f64); 3] {
    let w = band_weights(length);
    let norm = w.iter().map(|(_, c)| c * c).sum::<f64>().sqrt();
    w.map(|(j, c)| (j, h * c / (norm * NOISE_RMS)))
}

/// The share of height `h` carried by the bands finer than `j_min`: the
/// root mean square of those bands alone (what widens the roughness where
/// the quads cannot carry them, `crate::sheet_mesh::mirror_roughness`).
pub fn undisplaced_height(h: f64, length: f64, j_min: i32) -> f64 {
    let w = band_weights(length);
    let all: f64 = w.iter().map(|(_, c)| c * c).sum();
    let fine: f64 = w
        .iter()
        .filter(|(j, _)| *j < j_min)
        .map(|(_, c)| c * c)
        .sum();
    h * (fine / all).sqrt()
}

/// The finest band a tile of quad length `quad` meters displaces:
/// the smallest `j` with `2^j >= QUADS_PER_DISPLACED_CELL quad`.
pub fn displaced_from(quad: f64) -> i32 {
    (QUADS_PER_DISPLACED_CELL * quad).log2().ceil() as i32
}

/// The nominal quad length of a tile at level `level` of a frame whose
/// reference ellipsoid has radius `a` in frame x and y: a quarter of the
/// circle of that radius over `2^level` tiles of 64 quads. One value per level, so a
/// tile and its parent's neighbor agree on the bands they displace.
pub fn quad_length(a: f64, level: u8) -> f64 {
    0.5 * std::f64::consts::PI * a / (64.0 * f64::from(1u32 << level.min(31)))
}

/// The lattice offset of window `n` of band `j`, phase `phase` (0 or 1):
/// three cells from the hash of the window's index, modulo [`PERIOD`], so
/// the noise does not repeat from one window to the next.
pub fn window_offset(n: i64, j: i32, phase: u32) -> [i64; 3] {
    let lo = n as u64 as u32;
    let hi = ((n as u64) >> 32) as u32;
    let mut h = hash(hash((j + 64) as u32 ^ (phase << 8)) ^ lo);
    h = hash(h ^ hi);
    let a = hash(h ^ 1);
    let b = hash(h ^ 2);
    let c = hash(h ^ 3);
    [a, b, c].map(|v| i64::from(v % PERIOD as u32))
}

/// One phase of band `j` at time `t` under speed `s`: the window's index,
/// the time into it, and the window's length.
fn phase_time(t: f64, j: i32, s: f64, phase: u32) -> (i64, f64, f64) {
    let w = WINDOW_CELLS * (j as f64).exp2() / s;
    let t = t + 0.5 * w * f64::from(phase);
    let n = (t / w).floor();
    (n as i64, t - n * w, w)
}

/// The weight of phase a, `sin^2(pi tau_a / W)`; phase b's is `1 - w_a`.
fn phase_weight(tau_a: f64, w: f64) -> f64 {
    let s = (std::f64::consts::PI * tau_a / w).sin();
    s * s
}

/// The value of band `j` at frame position `p` and time `t`, for unit
/// direction `u` (zero for none) and gravity `g` (the reference: module
/// docs), before its amplitude.
pub fn band(p: [f64; 3], t: f64, u: [f64; 3], g: f64, j: i32) -> f64 {
    let cell = (j as f64).exp2();
    let s = agitation_speed(g, cell);
    let (p, u) = (turn(p), turn(u));
    let mut v = [0.0; 2];
    let mut wa = 0.0;
    for phase in 0..2u32 {
        let (n, tau, w) = phase_time(t, j, s, phase);
        if phase == 0 {
            wa = phase_weight(tau, w);
        }
        let off = window_offset(n, j, phase);
        let x: [f64; 3] = core::array::from_fn(|k| (p[k] - u[k] * s * tau) / cell + off[k] as f64);
        let c = x.map(|x| x.floor());
        let f: [f64; 3] = core::array::from_fn(|k| x[k] - c[k]);
        v[phase as usize] = noise(c.map(|c| c as i64), f, j);
    }
    let wb = 1.0 - wa;
    (wa * v[0] + wb * v[1]) / (wa * wa + wb * wb).sqrt()
}

/// The pattern's height at frame position `p` (meters) and universe time
/// `t` (seconds) for agitation `a` (its direction already a unit vector
/// along the top, or zero) under gravity `g`, summed over the bands `j >=
/// j_min` (`i32::MIN` for all): the reference implementation.
pub fn height(p: [f64; 3], t: f64, a: &Agitation, g: f64, j_min: i32) -> f64 {
    if a.height <= 0.0 || a.length <= 0.0 || g <= 0.0 {
        return 0.0;
    }
    let u = a.direction.map(f64::from);
    amplitudes(f64::from(a.height), f64::from(a.length))
        .iter()
        .filter(|(j, _)| *j >= j_min)
        .map(|&(j, amp)| amp * band(p, t, u, g, j))
        .sum()
}

/// The magnitude of a frame's own gravity at `p` (frame coordinates) by
/// the core library's law, with the frame's mass `mass` (kilograms) at
/// its origin.
pub fn gravity_at(p: [f64; 3], mass: f64) -> f64 {
    use gx_core::units::{Kilograms, Vec3};
    let a = gx_core::gravity::acceleration_at(
        Vec3::new(p[0], p[1], p[2]),
        &[(Vec3::zero(), Kilograms::new(mass))],
    );
    a.length()
}

/// The gravity a frame's agitation uses everywhere: its own at the point
/// of its reference ellipsoid on its first axis (`radius_xy`
/// `a`). One value per frame, so a vertex shared by two tiles moves
/// identically in both.
pub fn frame_gravity(mass: f64, a: f64) -> f64 {
    gravity_at([a, 0.0, 0.0], mass)
}

/// One band's uniforms (`Agitation` in `shaders/surface.wgsl`): per phase
/// the anchor's whole cell plus the window's offset, modulo [`PERIOD`],
/// and the travel `s tau / 2^j` in cells; the anchor's fraction and the
/// weight of phase a.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BandUniform {
    /// Phase a: whole cell xyz, travel in cells.
    pub a: [f32; 4],
    /// Phase b: whole cell xyz, travel in cells.
    pub b: [f32; 4],
    /// The anchor's fraction of a cell xyz, and phase a's weight.
    pub f: [f32; 4],
}

/// The pattern's uniforms for one frame at one time and anchor
/// ([`Bands::new`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Bands {
    /// The frame's anchor, frame coordinates, meters.
    pub anchor: [f64; 3],
    /// The universe time shown, seconds.
    pub time: f64,
    /// The frame's gravity the pattern uses ([`frame_gravity`]).
    pub gravity: f64,
    /// Bands `J_LOW ..`, [`BANDS`] of them.
    pub bands: Vec<BandUniform>,
}

impl Bands {
    /// The uniforms for a frame with anchor `anchor` at time `t` under
    /// gravity `g` (module docs: the split is in `f64`, so the same point
    /// gives the same pattern whatever the anchor).
    pub fn new(anchor: [f64; 3], t: f64, g: f64) -> Bands {
        let bands = (0..BANDS)
            .map(|b| {
                let j = J_LOW + b as i32;
                let cell = (j as f64).exp2();
                let s = agitation_speed(g, cell);
                let q = turn(anchor).map(|x| x / cell);
                let whole = q.map(|x| x.floor());
                let frac: [f64; 3] = core::array::from_fn(|k| q[k] - whole[k]);
                let mut out = BandUniform {
                    a: [0.0; 4],
                    b: [0.0; 4],
                    f: [frac[0] as f32, frac[1] as f32, frac[2] as f32, 0.0],
                };
                for phase in 0..2u32 {
                    let (n, tau, w) = phase_time(t, j, s, phase);
                    let off = window_offset(n, j, phase);
                    let c: [f32; 3] = core::array::from_fn(|k| {
                        ((whole[k] as i64 + off[k]).rem_euclid(PERIOD)) as f32
                    });
                    let travel = (s * tau / cell) as f32;
                    let v = [c[0], c[1], c[2], travel];
                    if phase == 0 {
                        out.a = v;
                        out.f[3] = phase_weight(tau, w) as f32;
                    } else {
                        out.b = v;
                    }
                }
                out
            })
            .collect();
        Bands {
            anchor,
            time: t,
            gravity: g,
            bands,
        }
    }

    /// The uniforms as the shader reads them: per band `a`, `b`, `f`.
    pub fn flat(&self) -> Vec<[f32; 4]> {
        self.bands.iter().flat_map(|b| [b.a, b.b, b.f]).collect()
    }
}

/// [`noise`] in `f32` with the cell taken modulo [`PERIOD`], as the shader.
fn noise_f32(c: [i32; 3], f: [f32; 3], j: i32) -> f32 {
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let w = f.map(fade);
    let mut sum = 0.0f32;
    for corner in 0..8u32 {
        let o = [corner & 1, (corner >> 1) & 1, corner >> 2].map(|v| v as i32);
        let cc = [c[0] + o[0], c[1] + o[1], c[2] + o[2]].map(|v| i64::from(v & 4095));
        let g = gradient(cell_hash(cc, j)).map(|v| v as f32);
        let d: [f32; 3] = core::array::from_fn(|n| f[n] - o[n] as f32);
        let mut weight = 1.0f32;
        for n in 0..3 {
            weight *= if o[n] == 1 { w[n] } else { 1.0 - w[n] };
        }
        sum += weight * (g[0] * d[0] + g[1] * d[1] + g[2] * d[2]);
    }
    sum
}

/// The pattern's height at `rel`, the position relative to the anchor of
/// `bands` in `f32`, through the uniforms, in `f32`: the path the shader
/// takes (`pattern` in `shaders/surface.wgsl`), for agitation of height
/// `h`, length `length`, unit direction `u`, over the bands `j >= j_min`.
pub fn at_anchor(
    bands: &Bands,
    rel: [f32; 3],
    h: f32,
    length: f32,
    u: [f32; 3],
    j_min: i32,
) -> f32 {
    if h <= 0.0 || length <= 0.0 {
        return 0.0;
    }
    let (rel, u) = (turn_f32(rel), turn_f32(u));
    let mut sum = 0.0f32;
    for (j, amp) in amplitudes(f64::from(h), f64::from(length)) {
        let b = j - J_LOW;
        if j < j_min || b < 0 || b >= BANDS as i32 {
            continue;
        }
        let bu = &bands.bands[b as usize];
        let inv = (-j as f32).exp2();
        let mut v = [0.0f32; 2];
        for (n, ph) in [bu.a, bu.b].iter().enumerate() {
            let x: [f32; 3] = core::array::from_fn(|k| bu.f[k] + rel[k] * inv - u[k] * ph[3]);
            let fl = x.map(|x| x.floor());
            let c: [i32; 3] = core::array::from_fn(|k| ph[k] as i32 + fl[k] as i32);
            let f: [f32; 3] = core::array::from_fn(|k| x[k] - fl[k]);
            v[n] = noise_f32(c, f, j);
        }
        let wa = bu.f[3];
        let wb = 1.0 - wa;
        sum += amp as f32 * (wa * v[0] + wb * v[1]) / (wa * wa + wb * wb).sqrt();
    }
    sum
}

/// The unit normal of a top of unit normal `n` moved by the pattern
/// along it, at `rel` relative to the anchor of `bands`, where the
/// pattern is `h0`: `n` tilted by the pattern's gradient along the top,
/// by forward differences of step `2^j_min / 16` along two tangents, in
/// `f32` as `agit_normal` in the shader (the path both builds take; the
/// arguments as [`at_anchor`]).
#[allow(clippy::too_many_arguments)]
pub fn normal_at_anchor(
    bands: &Bands,
    rel: [f32; 3],
    n: [f32; 3],
    h: f32,
    length: f32,
    u: [f32; 3],
    j_min: i32,
    h0: f32,
) -> [f32; 3] {
    let unit = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / l)
    };
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let delta = (j_min as f32).exp2() / 16.0;
    let side = if n[0].abs() > 0.7 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t1 = unit(cross(n, side));
    let t2 = cross(n, t1);
    let slope = |t: [f32; 3]| {
        let q: [f32; 3] = core::array::from_fn(|k| rel[k] + delta * t[k]);
        (at_anchor(bands, q, h, length, u, j_min) - h0) / delta
    };
    let (g1, g2) = (slope(t1), slope(t2));
    unit(core::array::from_fn(|k| n[k] - g1 * t1[k] - g2 * t2[k]))
}

/// A bound on the distance, meters, the displaced bands of a top with
/// agitation heights up to `h_max` and lengths up to `l_max` can move a
/// vertex over `dt` seconds under gravity `g`, displacing bands `j >=
/// j_min`: a vertex uses at most three bands, each of amplitude at most
/// `h_max / NOISE_RMS`, moving at most at the rate of the finest band
/// displaced: its travel times the noise's slope bound ([`SLOPE_BOUND`])
/// plus the change of the phase blend times its peak bound
/// ([`PEAK_BOUND`]). Zero when no band is displaced.
pub fn largest_move(h_max: f64, l_max: f64, j_min: i32, g: f64, dt: f64) -> f64 {
    if h_max <= 0.0 || l_max <= 0.0 || g <= 0.0 {
        return 0.0;
    }
    let top = band_weights(l_max)[2].0;
    let j = j_min.max(J_LOW);
    if j > top {
        return 0.0;
    }
    let cell = (j as f64).exp2();
    let s = agitation_speed(g, cell);
    let w = WINDOW_CELLS * cell / s;
    let rate = SLOPE_BOUND * s / cell + 2.0 * std::f64::consts::PI / w * PEAK_BOUND;
    3.0 * h_max / NOISE_RMS * rate * dt.abs()
}

/// A bound on the gradient of [`noise`] per cell (the twelve gradients
/// have length `sqrt 2`; the fade's slope is at most `15 / 8`).
pub const SLOPE_BOUND: f64 = 2.0 * 1.875 * std::f64::consts::SQRT_2;

/// A bound on the magnitude of one band of [`noise`].
pub const PEAK_BOUND: f64 = 1.5;

/// A bound on how far the pattern can move a top of root mean square
/// height `h` from its stored height, meters, over every band, time, and
/// position: what [`crate::sheet_mesh::can_show`] adds to the highest
/// possible top.
///
/// Derivation. [`band`] blends two phases of [`noise`], each at most
/// [`PEAK_BOUND`] in magnitude, with weights `w_a + w_b = 1`, and divides
/// by `sqrt(w_a^2 + w_b^2)`, at least `1 / sqrt 2`: one band is at most
/// `sqrt 2 PEAK_BOUND`. [`height`] sums at most three bands with the
/// amplitudes of [`amplitudes`], `h c_k / (NOISE_RMS sqrt(sum c^2))`,
/// whose sum is at most `sqrt 3 h / NOISE_RMS` (Cauchy and Schwarz). So
/// the pattern moves a top by at most `sqrt 6 PEAK_BOUND h / NOISE_RMS`,
/// and so does the morph target, a mean of two such moves. Zero for
/// `h <= 0`.
pub fn peak_height(h: f64) -> f64 {
    if h <= 0.0 {
        return 0.0;
    }
    6.0f64.sqrt() * PEAK_BOUND * h / NOISE_RMS
}

/// The moves of vertex `v` of `m` by the pattern at time `t` under
/// gravity `g`, frame coordinates, as `vs_sheet` makes them (the reference
/// in `f64`): `[position, target]` moved along the reference ellipsoid's
/// normal (`crate::rhythm::up`, radii `a` and `c`), the position by the
/// bands from `m.displaced_from[0]` at itself, the target by the mean of
/// the moves at the parent's two vertices whose mean it is, by the bands
/// from `m.displaced_from[1]`. Unmoved without agitation.
pub fn moved(
    m: &crate::sheet_mesh::SheetMesh,
    v: usize,
    t: f64,
    g: f64,
    a: f64,
    c: f64,
) -> [[f64; 3]; 2] {
    let (p, q) = (m.positions[v], m.targets[v]);
    if m.agitation.is_empty() {
        return [p, q];
    }
    let side = gx_core::surface::TILE_VERTICES;
    let at = |x: [f64; 3], n: usize, j: i32| -> [f64; 3] {
        let d = height(x, t, &m.agitation[n], g, j);
        let up = crate::rhythm::up(x, a, c);
        up.map(|u| d * u)
    };
    let own = at(p, v, m.displaced_from[0]);
    let (vi, vj) = ((v % side) as i64, (v / side) as i64);
    let corners = crate::tiles::parent_corners(vi, vj)
        .map(|(k, n)| (2 * k) as usize + side * (2 * n) as usize);
    let m0 = at(m.targets[corners[0]], corners[0], m.displaced_from[1]);
    let m1 = at(m.targets[corners[1]], corners[1], m.displaced_from[1]);
    [
        core::array::from_fn(|k| p[k] + own[k]),
        core::array::from_fn(|k| q[k] + 0.5 * (m0[k] + m1[k])),
    ]
}

/// A vertex's agitation as the shader reads it (`unpack` in the shader):
/// `(h, L, u.x, u.y)`, with `L` negative when `u.z < 0`, and `u.x = 2`
/// for no direction. Zeros (no agitation) when `h` or `L` is 0.
pub fn pack(g: &Agitation) -> [f32; 4] {
    if g.height <= 0.0 || g.length <= 0.0 {
        return [0.0; 4];
    }
    let u = g.direction;
    if u == [0.0; 3] {
        return [g.height, g.length, 2.0, 0.0];
    }
    let l = if u[2] < 0.0 { -g.length } else { g.length };
    [g.height, l, u[0], u[1]]
}

/// The agitation [`pack`] packed, as the shader unpacks it.
pub fn unpack(v: [f32; 4]) -> Agitation {
    if v[2] > 1.5 {
        return Agitation {
            height: v[0],
            length: v[1].abs(),
            direction: [0.0; 3],
        };
    }
    let z = (1.0 - v[2] * v[2] - v[3] * v[3]).max(0.0).sqrt();
    Agitation {
        height: v[0],
        length: v[1].abs(),
        direction: [v[2], v[3], if v[1] < 0.0 { -z } else { z }],
    }
}

/// Every length a code gives uses only the bands the uniforms carry.
pub fn bands_cover_codes() -> bool {
    [1u8, 255].iter().all(|&v| {
        let w = band_weights(f64::from(agitation_length(v)));
        w.iter()
            .all(|(j, _)| *j >= J_LOW && *j < J_LOW + BANDS as i32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 7.3;

    fn ag(h: f32, l: f32, u: [f32; 3]) -> Agitation {
        Agitation {
            height: h,
            length: l,
            direction: u,
        }
    }

    #[test]
    fn bands_cover_every_code() {
        assert!(bands_cover_codes());
    }

    /// One band's noise over a large patch has root mean square
    /// [`NOISE_RMS`] (within 2 percent).
    #[test]
    fn noise_rms_is_the_constant() {
        let unit = |x: u32| f64::from(hash(x)) / 4294967296.0;
        let (mut sum, mut n) = (0.0, 0.0);
        for i in 0..200_000u32 {
            let c = [i64::from(i % 97), i64::from(i % 89), i64::from(i % 83)];
            let f = [unit(3 * i), unit(3 * i + 1), unit(3 * i + 2)];
            let v = noise(c, f, 2);
            sum += v * v;
            n += 1.0;
        }
        let rms = (sum / n).sqrt();
        assert!((rms / NOISE_RMS - 1.0).abs() < 0.01, "rms {rms}");
    }

    /// The pattern's root mean square height over a large patch is within
    /// 10 percent of `h`, for lengths on and between bands.
    #[test]
    fn rms_height_is_h() {
        for (h, l) in [(0.8f32, 6.0f32), (1.7, 8.0), (0.05, 0.9), (3.0, 41.0)] {
            let a = ag(h, l, [0.6, 0.8, 0.0]);
            let (mut sum, mut n) = (0.0, 0.0);
            let step = f64::from(l) * 0.37;
            for i in 0..90 {
                for k in 0..90 {
                    let p = [1.0e6 + i as f64 * step, -3.0e5 + k as f64 * step, 2.0e5];
                    let v = height(p, 1234.5 + 0.7 * (i + k) as f64, &a, G, i32::MIN);
                    sum += v * v;
                    n += 1.0;
                }
            }
            let rms = (sum / n).sqrt();
            assert!(
                (rms / f64::from(h) - 1.0).abs() < 0.1,
                "h {h} L {l}: rms {rms}"
            );
        }
    }

    /// The pattern through the anchor's split (the shader's path, in
    /// `f32`) is the reference's, and is the same before and after an
    /// anchor move.
    #[test]
    fn anchor_split_is_the_reference() {
        let a = ag(0.9, 12.0, [0.0, 0.6, 0.8]);
        let t = 8.0e7 + 0.25;
        let anchors = [
            [3.1e6, -2.2e6, 4.4e6],
            [3.1e6 + 731.3, -2.2e6 - 44.2, 4.4e6 + 9.9],
        ];
        for i in 0..40 {
            let p = [
                3.1e6 + 13.7 * i as f64,
                -2.2e6 + 5.1 * (i % 7) as f64,
                4.4e6 - 3.3 * i as f64,
            ];
            let want = height(p, t, &a, G, i32::MIN);
            let mut got = Vec::new();
            for anchor in anchors {
                let b = Bands::new(anchor, t, G);
                let rel = core::array::from_fn(|k| (p[k] - anchor[k]) as f32);
                got.push(at_anchor(
                    &b,
                    rel,
                    a.height,
                    a.length,
                    a.direction,
                    i32::MIN,
                ));
            }
            for g in &got {
                assert!((f64::from(*g) - want).abs() < 2e-3, "{g} vs {want}");
            }
            assert!((got[0] - got[1]).abs() < 2e-3);
        }
    }

    /// The pattern is continuous: two points a micrometer apart differ by
    /// little, on and off cell boundaries.
    #[test]
    fn continuous_in_position() {
        let a = ag(1.0, 4.0, [1.0, 0.0, 0.0]);
        for i in 0..200 {
            let p = [i as f64 * 0.25, 7.0, -3.0];
            let q = [p[0] + 1e-6, p[1], p[2]];
            let d = height(p, 50.0, &a, G, i32::MIN) - height(q, 50.0, &a, G, i32::MIN);
            assert!(d.abs() < 1e-4, "{d}");
        }
    }

    /// A feature travels along the direction at the speed the law gives:
    /// one band alone, sampled at the speed of its cell over a tenth of a
    /// window, matches itself shifted (within the blend's tolerance), and
    /// does not match when shifted against the direction.
    #[test]
    fn features_travel_at_the_law_speed() {
        let j = 3;
        let cell = (j as f64).exp2();
        let s = agitation_speed(G, cell);
        let u = [0.0, 1.0, 0.0];
        let w = WINDOW_CELLS * cell / s;
        // Start where phase a dominates and move a tenth of a window.
        let t0 = 40.0 * w + 0.45 * w;
        let dt = 0.1 * w;
        let (mut along, mut against, mut n) = (0.0, 0.0, 0.0);
        for i in 0..200 {
            let p = [
                0.37 * i as f64,
                1.3 * (i % 11) as f64,
                0.21 * (i % 5) as f64,
            ];
            let v0 = band(p, t0, u, G, j);
            let moved = [p[0], p[1] + s * dt, p[2]];
            let back = [p[0], p[1] - s * dt, p[2]];
            along += (band(moved, t0 + dt, u, G, j) - v0).powi(2);
            against += (band(back, t0 + dt, u, G, j) - v0).powi(2);
            n += v0 * v0;
        }
        assert!(along < 0.25 * n, "along {along} of {n}");
        assert!(against > along * 4.0, "against {against} along {along}");
    }

    #[test]
    fn undisplaced_share() {
        let (h, l) = (2.0, 10.0);
        assert_eq!(undisplaced_height(h, l, i32::MIN), 0.0);
        assert!((undisplaced_height(h, l, i32::MAX) - h).abs() < 1e-12);
        let part = undisplaced_height(h, l, 3);
        assert!(part > 0.0 && part < h);
    }
}
