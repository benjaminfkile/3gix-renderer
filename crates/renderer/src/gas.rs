//! Gas tiles held for a frame and the gas field they give
//! (`matter-format.md` section 14, `rendering.md` section 9 items 1, 2,
//! and 7).
//!
//! A sheet layer may answer a surface key with a gas tile
//! (`client-compute.md` section 2.2); the layer is then a gas layer
//! ([`crate::tiles::Surfaces::gas_layers`]). A gas layer is no part of the
//! stack of sheets (`matter-format.md` 14.5): its tiles are held apart
//! ([`crate::tiles::DecodedTile::gas`]) and only [`GasField`] reads them.
//! Tiles are fetched up to level [`GAS_LEVEL`]; finer keys are taken as
//! arrived and empty ([`crate::directions`], module docs, item 8).
//!
//! [`GasField`] answers, at a point in frame coordinates, per band the
//! extinction and the scattering of every shown gas layer, with what the
//! rule of section 9 item 1 needs besides: each layer's `forward` with
//! its scattering, its absorption, and the temperature the absorption
//! radiates at. The density is `gx_core::gas::density_at`, so the rule of
//! `matter-format.md` 14.3 is evaluated in one place. All in `f64`, and
//! the field owns what it reads, so it can be used off the frame thread.
//! Given the frame's tops ([`GasField::set_tops`]), the gas is only above
//! the base surface and above every solid and fluid sheet present
//! (`matter-format.md` 14.3), read from the finest tiles held at the
//! place. What the gas does to light is [`crate::reference`]. [`GasGpu`]
//! is the field's tiles packed for the gas pass (`render::gas_pass`).

use gx_core::gas::{self, GasTile, BANDS};
use gx_core::key::{SurfaceKey, SURFACE_FACES};
use gx_core::radiance::band_radiance;
use gx_core::surface::{face_axes, TILE_QUADS};
use gx_core::units::Kelvin;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The finest level a gas layer's tiles are fetched and drawn at
/// (`rendering.md` section 9 item 7, `G`). Every key of a gas layer at a
/// finer level is taken as arrived and empty at once, as below a tile
/// flagged ENDS: never asked for, read, computed, or uploaded, and nothing
/// waits for it. Set to 0 for now: a later task of this wave fixes it by
/// measurement against the budget of `rendering.md` section 5.
///
/// The tiles of levels 0 to `GAS_LEVEL` are wanted over the whole frame:
/// at 0 these are the level-0 surface keys of all six faces, which every
/// selection already asks for and holds
/// ([`crate::tiles::Surfaces::select`]).
pub const GAS_LEVEL: u8 = 0;

/// True when a gas layer's tile at `level` is fetched and held: levels 0
/// to [`GAS_LEVEL`]. Finer ones are taken as arrived and empty.
#[allow(clippy::absurd_extreme_comparisons)]
pub fn fetched_level(level: u8) -> bool {
    level <= GAS_LEVEL
}

/// Bytes a decoded gas tile holds: the struct and each array's capacity
/// (the memory budget). A free function since the type is the core
/// library's.
pub fn gas_heap_bytes(t: &GasTile) -> u64 {
    (std::mem::size_of::<GasTile>()
        + t.heights.capacity() * std::mem::size_of::<f32>()
        + t.density.capacity() * std::mem::size_of::<f32>()) as u64
}

/// One shown gas layer's share of the gas at a point
/// ([`GasField::sample`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerGas {
    /// The layer's index.
    pub layer: usize,
    /// The density, kg/m^3 (`gx_core::gas::density_at`).
    pub density: f64,
    /// Extinction per meter in each band, `k`.
    pub extinction: [f64; BANDS],
    /// Scattering per meter in each band, `k_s`.
    pub scattering: [f64; BANDS],
    /// Absorption per meter in each band, `k_a = k - k_s`: what radiates
    /// at [`LayerGas::temperature`].
    pub absorption: [f64; BANDS],
    /// The `g` of the scattering law the layer's scattering follows
    /// (`matter-format.md` 14.4).
    pub forward: f64,
    /// The temperature, kelvin, the layer's gas radiates at.
    pub temperature: f64,
}

/// The gas at a point ([`GasField::sample`]): the sums over the shown gas
/// layers and each layer's share.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GasSample {
    /// Extinction per meter in each band, summed over the layers.
    pub extinction: [f64; BANDS],
    /// Scattering per meter in each band, summed over the layers.
    pub scattering: [f64; BANDS],
    /// Each layer with gas at the point, in layer order.
    pub layers: Vec<LayerGas>,
}

/// One gas layer's tiles of a frame, by key.
#[derive(Clone, Debug, Default)]
struct LayerTiles {
    layer: usize,
    tiles: BTreeMap<SurfaceKey, Arc<GasTile>>,
}

/// The gas of one frame (module docs): its shown gas layers' tiles at
/// levels 0 to [`GAS_LEVEL`], and the frame's reference ellipsoid the
/// heights are measured from.
#[derive(Clone, Debug, Default)]
pub struct GasField {
    /// The frame.
    pub frame_id: u64,
    /// The reference ellipsoid's radius in frame x and y, meters.
    pub radius_xy: f64,
    /// The reference ellipsoid's radius along frame z, meters.
    pub radius_z: f64,
    layers: Vec<LayerTiles>,
    tops: Option<Arc<crate::reference::Tops>>,
}

impl GasField {
    /// An empty field of `frame_id` over the ellipsoid of radii
    /// `radius_xy` and `radius_z`.
    pub fn new(frame_id: u64, radius_xy: f64, radius_z: f64) -> GasField {
        GasField {
            frame_id,
            radius_xy,
            radius_z,
            layers: Vec::new(),
            tops: None,
        }
    }

    /// Adds `tile` of gas layer `layer`. Tiles of another frame or finer
    /// than [`GAS_LEVEL`] are ignored.
    pub fn insert(&mut self, layer: usize, tile: Arc<GasTile>) {
        let key = tile.key;
        if key.frame_id != self.frame_id || !fetched_level(key.level) {
            return;
        }
        let n = match self.layers.binary_search_by_key(&layer, |l| l.layer) {
            Ok(n) => n,
            Err(n) => {
                self.layers.insert(
                    n,
                    LayerTiles {
                        layer,
                        tiles: BTreeMap::new(),
                    },
                );
                n
            }
        };
        self.layers[n].tiles.insert(key, tile);
    }

    /// The gas layers the field holds tiles of, in layer order.
    pub fn layers(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.layer).collect()
    }

    /// What the field is made of: each layer's index and its tiles'
    /// addresses, in order. Equal signatures hold the same tiles.
    pub fn signature(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.push(l.layer);
            out.extend(l.tiles.values().map(|t| Arc::as_ptr(t) as usize));
        }
        out
    }

    /// True when the field holds no tile.
    pub fn is_empty(&self) -> bool {
        self.layers.iter().all(|l| l.tiles.is_empty())
    }

    /// Where `p` (frame coordinates, meters) lies over the frame
    /// ([`place`]).
    pub fn place(&self, p: [f64; 3]) -> Option<(u8, f64, f64, f64)> {
        place(p, self.radius_xy, self.radius_z)
    }

    /// Sets what is below the gas (`matter-format.md` 14.3): the gas is
    /// only above the top `tops` gives at the place, read from the
    /// finest tile it holds there
    /// ([`crate::reference::Tops::finest_top`]). Without it, or where it
    /// holds no tile, the gas tiles alone say where the gas is.
    pub fn set_tops(&mut self, tops: Arc<crate::reference::Tops>) {
        self.tops = Some(tops);
    }

    /// The highest stored height of any tile held, meters above the
    /// reference ellipsoid: above it there is no gas. `None` when the
    /// field holds no tile.
    pub fn highest(&self) -> Option<f64> {
        let tiles = self.layers.iter().flat_map(|l| l.tiles.values());
        tiles
            .filter_map(|t| t.heights.last().map(|&h| f64::from(h)))
            .reduce(f64::max)
    }

    /// The smallest gap, meters, between two neighbouring stored heights of
    /// any tile held: how fast the density can change with height.
    /// `None` when the field holds no tile.
    pub fn smallest_gap(&self) -> Option<f64> {
        let tiles = self.layers.iter().flat_map(|l| l.tiles.values());
        tiles
            .flat_map(|t| t.heights.windows(2).map(|w| f64::from(w[1] - w[0])))
            .reduce(f64::min)
    }

    /// The gas at `p` (frame coordinates, meters): for each layer, the
    /// finest tile held at the place, read by `gx_core::gas::density_at`,
    /// and turned into extinction and scattering by
    /// `gx_core::gas::extinction` and `gx_core::gas::scattering`. A layer
    /// with no tile there, or no gas at `p`, adds nothing. At or below the
    /// frame's top ([`GasField::set_tops`]) there is no gas.
    pub fn sample(&self, p: [f64; 3]) -> GasSample {
        let mut out = GasSample::default();
        let Some((face, s, t, h)) = self.place(p) else {
            return out;
        };
        if let Some(top) = self.tops.as_ref().and_then(|g| g.finest_top(face, s, t)) {
            if h <= top {
                return out;
            }
        }
        for l in &self.layers {
            let Some((tile, i, j)) = finest(&l.tiles, self.frame_id, face, s, t, GAS_LEVEL) else {
                continue;
            };
            let density = gas::density_at(tile, i, j, h);
            if density <= 0.0 {
                continue;
            }
            let extinction = gas::extinction(tile, density);
            let scattering = gas::scattering(tile, density);
            for b in 0..BANDS {
                out.extinction[b] += extinction[b];
                out.scattering[b] += scattering[b];
            }
            out.layers.push(LayerGas {
                layer: l.layer,
                density,
                extinction,
                scattering,
                absorption: core::array::from_fn(|b| extinction[b] - scattering[b]),
                forward: f64::from(tile.forward),
                temperature: f64::from(tile.temperature),
            });
        }
        out
    }
}

/// Words before the first face block of [`GasGpu::data`]: the layer count,
/// then per layer six face offsets.
const GPU_HEADER: usize = 1;

/// Words at the start of each face block of [`GasGpu::data`] before its
/// heights: `M`, the attenuation (three), the albedo (three), `forward`,
/// and the band radiance of the temperature (three).
const FACE_HEADER: usize = 11;

/// The gas of one frame in the form `shaders/gas.wgsl` samples
/// (`rendering.md` section 9 item 1): every shown gas layer's tiles of
/// level 0 (all [`GAS_LEVEL`] holds now) one after another in one array
/// of 32-bit words, read by the shader from a storage buffer.
///
/// Layout, in words (floats stored by their bits):
///
/// - `0`: the number of layers `n`;
/// - `1 + 6 l + f`: the first word of layer `l`'s block for face `f`, or
///   0 when the layer holds no tile there;
/// - a face block: `M`, the attenuation per band, the albedo per band,
///   `forward`, the band radiance of the temperature
///   (`gx_core::radiance::band_radiance`, W m^-2 sr^-1) per band, the `M`
///   heights, then the `M * 65^2`
///   densities planar by height (`matter-format.md` 14.3).
///
/// Each face block carries its own heights and constants, since those hold
/// per tile. The shader reads the density by the rule of 14.3 as
/// `gx_core::gas::density_at` does, in `f32`: [`GasGpu::density`] is the
/// same reading on the CPU, checked against [`GasField::sample`]. Built
/// from a [`GasField`] by [`GasGpu::pack`], which owns nothing the frame
/// thread holds, so it can be built anywhere.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GasGpu {
    /// The frame.
    pub frame_id: u64,
    /// The reference ellipsoid's radius in frame x and y, meters.
    pub radius_xy: f64,
    /// The reference ellipsoid's radius along frame z, meters.
    pub radius_z: f64,
    /// The highest stored height of any tile, meters above the ellipsoid:
    /// above it there is no gas.
    pub highest: f64,
    /// The smallest gap, meters, between two neighbouring stored heights
    /// of any tile packed ([`GasField::smallest_gap`]): the finest change
    /// of the gas with height, which sets the gas pass's lattice
    /// (`render::gas_pass`). 0 when no tile has two heights.
    pub finest: f64,
    /// The largest extinction, per meter, the packed gas can give at any
    /// point: per layer its largest stored density times its largest
    /// attenuation, summed over the layers (14.3 never reads a density
    /// above the stored ones). It sets how wide the gas pass's nearest
    /// slices may be (`render::gas_pass`).
    pub densest: f64,
    /// The layers packed, in layer order.
    pub layers: Vec<usize>,
    /// The words (type docs).
    pub data: Vec<u32>,
}

impl GasGpu {
    /// The GPU form of `field`'s level-0 tiles. `None` when the field holds
    /// no tile.
    pub fn pack(field: &GasField) -> Option<GasGpu> {
        let highest = field.highest()?;
        let n = field.layers.len();
        let mut data = vec![0u32; GPU_HEADER + 6 * n];
        data[0] = n as u32;
        let mut densest = 0.0f64;
        for (l, layer) in field.layers.iter().enumerate() {
            let mut layer_densest = 0.0f64;
            for face in 0..SURFACE_FACES {
                let key = SurfaceKey {
                    frame_id: field.frame_id,
                    face,
                    level: 0,
                    x: 0,
                    y: 0,
                };
                let Some(t) = layer.tiles.get(&key) else {
                    continue;
                };
                data[GPU_HEADER + 6 * l + usize::from(face)] = data.len() as u32;
                data.push(t.heights.len() as u32);
                data.extend(t.attenuation.iter().map(|v| v.to_bits()));
                data.extend(t.albedo.iter().map(|v| v.to_bits()));
                data.push(t.forward.to_bits());
                let b = band_radiance(Kelvin::new(f64::from(t.temperature)));
                data.extend(b.iter().map(|v| (*v as f32).to_bits()));
                data.extend(t.heights.iter().map(|v| v.to_bits()));
                data.extend(t.density.iter().map(|v| v.to_bits()));
                let most = t.density.iter().copied().fold(0.0f32, f32::max);
                let att = t.attenuation.iter().copied().fold(0.0f32, f32::max);
                layer_densest = layer_densest.max(f64::from(most) * f64::from(att));
            }
            densest += layer_densest;
        }
        Some(GasGpu {
            frame_id: field.frame_id,
            radius_xy: field.radius_xy,
            radius_z: field.radius_z,
            highest,
            finest: field.smallest_gap().unwrap_or(0.0),
            densest,
            layers: field.layers(),
            data,
        })
    }

    /// Bytes the packed words take.
    pub fn bytes(&self) -> u64 {
        (self.data.len() * 4) as u64
    }

    fn word(&self, at: usize) -> f32 {
        f32::from_bits(self.data[at])
    }

    /// Layer `l`'s (index into [`GasGpu::layers`]) density, kg/m^3, at the
    /// grid place `(i, j)` (0 to 64) of `face` and `h` meters above the
    /// ellipsoid, read as `shaders/gas.wgsl` reads it (`layer_density`
    /// there), in `f32`.
    pub fn density(&self, l: usize, face: u8, i: f32, j: f32, h: f32) -> f32 {
        let at = self.data[GPU_HEADER + 6 * l + usize::from(face)] as usize;
        if at == 0 {
            return 0.0;
        }
        let m = self.data[at] as usize;
        let heights = at + FACE_HEADER;
        let block = heights + m;
        let last = (gas::TILE_VERTICES - 1) as f32;
        let cell = |x: f32| {
            let x = x.clamp(0.0, last);
            let x0 = (x.floor() as usize).min(gas::TILE_VERTICES - 2);
            (x0, x - x0 as f32)
        };
        let ((i0, fi), (j0, fj)) = (cell(i), cell(j));
        let bilinear = |k: usize| {
            let d = |i: usize, j: usize| {
                self.word(block + k * gas::VERTEX_COUNT + i + gas::TILE_VERTICES * j)
            };
            let low = d(i0, j0) * (1.0 - fi) + d(i0 + 1, j0) * fi;
            let high = d(i0, j0 + 1) * (1.0 - fi) + d(i0 + 1, j0 + 1) * fi;
            low * (1.0 - fj) + high * fj
        };
        if h > self.word(heights + m - 1) {
            return 0.0;
        }
        if h <= self.word(heights) {
            return bilinear(0);
        }
        let mut b = 1;
        while b < m - 1 && h >= self.word(heights + b) {
            b += 1;
        }
        let (ha, hb) = (self.word(heights + b - 1), self.word(heights + b));
        let (da, db) = (bilinear(b - 1), bilinear(b));
        let t = ((h - ha) / (hb - ha)).clamp(0.0, 1.0);
        if da > 0.0 && db > 0.0 {
            da * (t * (db / da).ln()).exp()
        } else {
            da + (db - da) * t
        }
    }

    /// The extinction per band, per meter, summed over the layers at the
    /// grid place `(i, j)` of `face`, `h` meters above the ellipsoid, as
    /// the shader sums it.
    pub fn extinction(&self, face: u8, i: f32, j: f32, h: f32) -> [f32; BANDS] {
        let mut out = [0.0; BANDS];
        for l in 0..self.layers.len() {
            let at = self.data[GPU_HEADER + 6 * l + usize::from(face)] as usize;
            if at == 0 {
                continue;
            }
            let d = self.density(l, face, i, j, h);
            for (b, o) in out.iter_mut().enumerate() {
                *o += d * self.word(at + 1 + b);
            }
        }
        out
    }
}

/// Where `p` (frame coordinates, meters) lies over the ellipsoid of radii
/// `a` (in the x-y plane) and `c` (along z): the face, the face
/// coordinates `-1` to `1` of the foot of `p` on the ellipsoid, and the
/// height of `p` above it along its normal. `None` at the origin.
pub fn place(p: [f64; 3], a: f64, c: f64) -> Option<(u8, f64, f64, f64)> {
    let n = ellipsoid_normal(p, a, c)?;
    let h = ellipsoid_height(p, a, c);
    let foot: [f64; 3] = core::array::from_fn(|k| p[k] - h * n[k]);
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let mut best: Option<(u8, f64)> = None;
    for face in 0..SURFACE_FACES {
        let dn = dot(foot, face_axes(face).0);
        if best.is_none_or(|(_, b)| dn > b) {
            best = Some((face, dn));
        }
    }
    let (face, dn) = best?;
    if dn <= 0.0 {
        return None;
    }
    let (_, u, v) = face_axes(face);
    let hold = |s: f64| s.clamp(-1.0, 1.0);
    Some((face, hold(dot(foot, u) / dn), hold(dot(foot, v) / dn), h))
}

/// The finest tile of `tiles` at `finest_level` or coarser holding the
/// place at face coordinates `(s, t)` of `face`, and the place in its grid
/// (`0` to `64` each way).
pub(crate) fn finest<T>(
    tiles: &BTreeMap<SurfaceKey, T>,
    frame_id: u64,
    face: u8,
    s: f64,
    t: f64,
    finest_level: u8,
) -> Option<(&T, f64, f64)> {
    for level in (0..=finest_level).rev() {
        let side = 1u64 << level;
        let cell = |c: f64| {
            let g = 0.5 * (c + 1.0) * side as f64;
            let n = (g as u64).min(side - 1);
            (n as u32, (g - n as f64) * TILE_QUADS as f64)
        };
        let ((x, i), (y, j)) = (cell(s), cell(t));
        let key = SurfaceKey {
            frame_id,
            face,
            level,
            x,
            y,
        };
        if let Some(tile) = tiles.get(&key) {
            return Some((tile, i, j));
        }
    }
    None
}

/// The height of `p` (frame coordinates) above the ellipsoid of radii `a`
/// (in the x-y plane, `radius_xy`) and `c` (along z, `radius_z`), along the
/// ellipsoid's normal.
pub fn ellipsoid_height(p: [f64; 3], a: f64, c: f64) -> f64 {
    if a == c {
        return (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - a;
    }
    let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let z = p[2];
    let e2 = 1.0 - (c * c) / (a * a);
    // The angle of the normal from the x-y plane by fixed point
    // iteration, then the height in the form that holds on the z axis too.
    let mut phi = z.atan2(rho * (1.0 - e2));
    let mut h = 0.0;
    for _ in 0..16 {
        let s = phi.sin();
        let n = a / (1.0 - e2 * s * s).sqrt();
        h = rho * phi.cos() + z * s - a * (1.0 - e2 * s * s).sqrt();
        let next = z.atan2(rho * (1.0 - e2 * n / (n + h)));
        if next == phi {
            break;
        }
        phi = next;
    }
    h
}

/// The unit normal of the ellipsoid of radii `a` (in the x-y plane) and `c`
/// (along z) through `p` (frame coordinates): the direction
/// [`ellipsoid_height`] is measured along. `None` at the origin.
pub fn ellipsoid_normal(p: [f64; 3], a: f64, c: f64) -> Option<[f64; 3]> {
    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if !(l.is_finite() && l > 0.0) {
        return None;
    }
    if a == c {
        return Some(p.map(|x| x / l));
    }
    // The point `h` below `p` along the normal is on the ellipsoid, where
    // the normal is the gradient of x^2/a^2 + y^2/a^2 + z^2/c^2.
    let h = ellipsoid_height(p, a, c);
    let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let e2 = 1.0 - (c * c) / (a * a);
    let mut phi = p[2].atan2(rho * (1.0 - e2));
    for _ in 0..16 {
        let s = phi.sin();
        let n = a / (1.0 - e2 * s * s).sqrt();
        let next = p[2].atan2(rho * (1.0 - e2 * n / (n + h)));
        if next == phi {
            break;
        }
        phi = next;
    }
    let (sin, cos) = phi.sin_cos();
    if rho == 0.0 {
        return Some([0.0, 0.0, sin.signum()]);
    }
    Some([cos * p[0] / rho, cos * p[1] / rho, sin])
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::gas::VERTEX_COUNT;

    /// A made-up gas tile of `key`: density `base + 0.001 * i` at the
    /// lowest height, half that at the top.
    fn tile(key: SurfaceKey, base: f32) -> Arc<GasTile> {
        let side = gx_core::gas::TILE_VERTICES;
        let mut density = Vec::with_capacity(2 * VERTEX_COUNT);
        for k in 0..2 {
            for _j in 0..side {
                for i in 0..side {
                    let d = base + 0.001 * i as f32;
                    density.push(if k == 0 { d } else { 0.5 * d });
                }
            }
        }
        Arc::new(GasTile {
            key,
            attenuation: [0.2, 0.4, 0.9],
            albedo: [0.7, 0.7, 0.7],
            forward: 0.3,
            temperature: 140.0,
            heights: vec![0.0, 1000.0],
            density,
        })
    }

    fn root(face: u8) -> SurfaceKey {
        SurfaceKey::new(9, face, 0, 0, 0).unwrap()
    }

    #[test]
    fn a_point_over_a_face_reads_that_faces_tile_by_the_core_rule() {
        let mut field = GasField::new(9, 5.0e5, 4.0e5);
        for face in 0..SURFACE_FACES {
            field.insert(2, tile(root(face), 0.01 * f32::from(face + 1)));
        }
        // Straight over the centre of face 0 at 400 m: the place is the
        // middle of the grid.
        let p = [5.0e5 + 400.0, 0.0, 0.0];
        let (face, s, t, h) = field.place(p).unwrap();
        assert_eq!(face, 0);
        assert!(s.abs() < 1e-12 && t.abs() < 1e-12);
        assert!((h - 400.0).abs() < 1e-6, "{h}");
        let got = field.sample(p);
        let want = gas::density_at(&tile(root(0), 0.01), 32.0, 32.0, h);
        assert_eq!(got.layers.len(), 1);
        assert!((got.layers[0].density - want).abs() <= 1e-15 * want);
        let t0 = tile(root(0), 0.01);
        for b in 0..BANDS {
            let k = want * f64::from(t0.attenuation[b]);
            assert!((got.extinction[b] - k).abs() <= 1e-12 * k);
            let ks = k * f64::from(t0.albedo[b]);
            assert!((got.scattering[b] - ks).abs() <= 1e-12 * ks);
            assert!((got.layers[0].absorption[b] - (k - ks)).abs() <= 1e-12 * k);
        }
        assert_eq!(got.layers[0].forward, f64::from(t0.forward));
        assert_eq!(got.layers[0].temperature, f64::from(t0.temperature));
    }

    #[test]
    fn above_the_top_and_off_the_held_tiles_there_is_no_gas() {
        let mut field = GasField::new(9, 5.0e5, 5.0e5);
        field.insert(1, tile(root(4), 0.02));
        assert_eq!(field.sample([0.0, 0.0, 5.0e5 + 2000.0]).layers, vec![]);
        assert_eq!(field.sample([5.0e5 + 10.0, 0.0, 0.0]).layers, vec![]);
        assert_eq!(field.sample([0.0, 0.0, 0.0]).layers, vec![]);
        assert_eq!(field.sample([0.0, 0.0, 5.0e5 + 10.0]).layers.len(), 1);
    }

    #[test]
    fn layers_add_up_and_tiles_finer_than_the_gas_level_are_ignored() {
        let mut field = GasField::new(9, 5.0e5, 5.0e5);
        field.insert(3, tile(root(0), 0.02));
        field.insert(1, tile(root(0), 0.01));
        field.insert(1, tile(root(0).children().unwrap()[0], 5.0));
        field.insert(1, tile(SurfaceKey::new(8, 0, 0, 0, 0).unwrap(), 5.0));
        assert_eq!(field.layers(), vec![1, 3]);
        let got = field.sample([5.0e5 + 100.0, 0.0, 0.0]);
        let layers: Vec<usize> = got.layers.iter().map(|l| l.layer).collect();
        assert_eq!(layers, vec![1, 3]);
        for b in 0..BANDS {
            let sum = got.layers[0].extinction[b] + got.layers[1].extinction[b];
            assert_eq!(got.extinction[b], sum);
        }
    }

    #[test]
    fn the_packed_gas_reads_as_the_field_does() {
        let mut field = GasField::new(9, 5.0e5, 4.0e5);
        for face in 0..SURFACE_FACES {
            field.insert(2, tile(root(face), 0.01 * f32::from(face + 1)));
        }
        field.insert(5, tile(root(3), 0.03));
        let packed = GasGpu::pack(&field).unwrap();
        assert_eq!(packed.layers, vec![2, 5]);
        assert_eq!(packed.highest, 1000.0);
        let mut worst = 0.0f64;
        for n in 0..400 {
            let f = f64::from(n);
            let dir = [(f * 0.37).sin(), (f * 0.71).cos(), (f * 0.13).sin() - 0.2];
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let h = 1200.0 * ((f * 0.29).sin() * 0.5 + 0.5) - 50.0;
            let p = dir.map(|d| d / len * (4.5e5 + h));
            let Some((face, s, t, height)) = field.place(p) else {
                continue;
            };
            let want = field.sample(p);
            let (i, j) = (32.0 * (s + 1.0), 32.0 * (t + 1.0));
            let got = packed.extinction(face, i as f32, j as f32, height as f32);
            for (g, w) in got.iter().zip(want.extinction) {
                worst = worst.max((f64::from(*g) - w).abs() / w.max(1e-6));
            }
        }
        assert!(worst < 1e-4, "{worst}");
        assert_eq!(GasGpu::pack(&GasField::new(9, 1.0, 1.0)), None);
    }
}
