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
//! place. What the gas does to light is [`crate::reference`].

use gx_core::gas::{self, GasTile, BANDS};
use gx_core::key::{SurfaceKey, SURFACE_FACES};
use gx_core::surface::{face_axes, TILE_QUADS};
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
}
