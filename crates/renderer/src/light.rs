//! Lights from the light escaping matter, and the emission lookup for hot
//! surfaces.
//!
//! Implements the renderer's step "derives emission from temperature" of
//! `space-model.md` section 2 with the emission derived quantity of
//! `matter-format.md` section 3.3 (blackbody radiance from the radiating
//! temperature, scaled by `1 - albedo` per band, escaping through the
//! matter around it). Nothing here knows what is hot.
//!
//! # From cells to lights
//!
//! 1. The depth-0 cell of every frame (pinned, see [`crate::world`]) holds
//!    all of the frame's matter, so the light escaping it is the light the
//!    frame sends into space: [`gx_core::emission::summarize`], radiative
//!    transfer through the section, from every sample that holds matter:
//!    all matter radiates at its temperature, and how much reaches the
//!    visible bands is the blackbody law's business, not a temperature
//!    cutoff ([`cell_emitter`]). An emitter that cannot light anything to
//!    a radiance the renderer can show, even at its own surface, is no
//!    light ([`MIN_LIGHT_RADIANCE`]). Finer cells give none.
//! 2. The emitters of one frame are merged ([`merge_frame_emitters`]): the
//!    band powers add, and the position is the centroid weighted by total
//!    power.
//! 3. Each lit frame receives the eight lights that deliver the most to its
//!    origin ([`choose_frame_lights`], `rendering.md` section 9 item 5):
//!    among the emitters, with radiant intensity `band_power / (4 pi)` per
//!    band in watts per steradian, and the light every other frame reflects
//!    of every emitter but itself, with the far view's intensity
//!    `(2/3) a E R^2 phi(alpha)` ([`crate::farfield::reflected_intensity`]).
//!    Reflected light is not reflected again.
//! 4. Each light reaches the lit frame from where its matter was when the
//!    light left it (`space-model.md` section 6.4): an emitter one light
//!    time before the lit frame is seen; a reflecting frame one light time
//!    before that, and the emitter it reflects one light time before that
//!    again ([`crate::seen::Seen::reflected_shift`]). Each surface draw
//!    carries its own light positions.
//! 5. The GPU holds each light's intensity and disc once per scene, in at
//!    most [`MAX_LIGHTS`] slots ([`scene_lights`]), and each draw scales a
//!    slot's intensity by the share its frame receives ([`slot_share`]): 1
//!    for an emitter, 0 for a light the frame does not receive.
//! 6. The far sprites reflect emitted light only: the eight strongest
//!    emitters by power ([`strongest_lights`]), each moved for the sprite's
//!    frame ([`lights_for`]).
//!
//! A surface point at distance `d` with unit normal `n` and unit direction
//! `l` toward a light of intensity `I` receives the irradiance
//! `E = I / d^2 * max(0, n . l)` per band ([`irradiance`]). The distance is
//! computed in `f64` camera-relative space on the CPU, and the light
//! position reaches the shader as an `f32` offset from the camera. There are
//! no shadows in v1.
//!
//! # Emission of a surface
//!
//! A hot surface glows whether or not any light reaches it: its own
//! `emitted_band_radiance(temperature, albedo)` is added to the reflected
//! light. `gx-core` computes radiance in `f64` on the CPU, so the renderer
//! evaluates [`gx_core::radiance::band_radiance`] once per 1 K temperature
//! bucket that appears in a drawn mesh ([`EmissionTable`]), uploads the
//! values as a small lookup texture, and the shader multiplies by
//! `1 - albedo`.

use crate::camera::Camera;
use gx_core::emission::{summarize, Emitter};
use gx_core::frames::FrameSystem;
use gx_core::matter::Section;
use gx_core::radiance::band_radiance;
use gx_core::units::{Kelvin, Vec3};
use std::collections::BTreeMap;

/// The faintest radiance, W m^-2 sr^-1, the renderer shows: the floor of
/// the exposure pass (`MIN_LUMINANCE` in `shaders/exposure.wgsl`). An
/// emitter whose light, at the distance of its own matter's radius (the
/// most it can deliver to anything outside it), would reflect off a white
/// surface below this in every band, or show its own surface below it, is
/// not a light ([`cell_emitter`]).
pub const MIN_LIGHT_RADIANCE: f64 = 1.0e-12;

/// Most point lights in a scene.
pub const MAX_LIGHTS: usize = 8;

/// The light escaping one cell's composited section, or `None` when it
/// holds no matter, none of its light escapes, or what escapes is below
/// what the renderer can show ([`MIN_LIGHT_RADIANCE`]).
pub fn cell_emitter(section: &Section) -> Option<Emitter> {
    let e = summarize(section, Kelvin::new(0.0))?;
    let r = e.radius.value();
    if r > 0.0 {
        // Irradiance I / r^2 on a white Lambertian surface reflects
        // I / (pi r^2); its own surface shows P / (4 pi^2 r^2), less.
        let peak = radiant_intensity(e.band_power)
            .into_iter()
            .fold(0.0, f64::max)
            / (core::f64::consts::PI * r * r);
        if peak.is_nan() || peak < MIN_LIGHT_RADIANCE {
            return None;
        }
    }
    Some(e)
}

/// The merged emitters of one frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FrameEmitter {
    /// The frame the emitting matter is in.
    pub frame_id: u64,
    /// Power-weighted centroid, meters, frame coordinates.
    pub position: Vec3,
    /// Power per band, watts, long wavelength first.
    pub band_power: [f64; 3],
}

impl FrameEmitter {
    /// Power over all three bands, watts.
    pub fn total_power(&self) -> f64 {
        self.band_power[0] + self.band_power[1] + self.band_power[2]
    }
}

/// Merges cell emitters per frame: band powers add, the position is the
/// centroid weighted by total power. Inputs are summed in the order given;
/// the output is in ascending frame id. A frame whose emitters carry no
/// power at all gives no output.
pub fn merge_frame_emitters<'a>(
    cells: impl IntoIterator<Item = (u64, &'a Emitter)>,
) -> Vec<FrameEmitter> {
    struct Acc {
        band_power: [f64; 3],
        weight: f64,
        weighted: Vec3,
    }
    let mut frames: BTreeMap<u64, Acc> = BTreeMap::new();
    for (frame_id, e) in cells {
        let acc = frames.entry(frame_id).or_insert(Acc {
            band_power: [0.0; 3],
            weight: 0.0,
            weighted: Vec3::zero(),
        });
        let w = e.band_power[0] + e.band_power[1] + e.band_power[2];
        for b in 0..3 {
            acc.band_power[b] += e.band_power[b];
        }
        acc.weight += w;
        acc.weighted = acc.weighted + e.position.scale(w);
    }
    frames
        .into_iter()
        .filter(|(_, a)| a.weight > 0.0)
        .map(|(frame_id, a)| FrameEmitter {
            frame_id,
            position: a.weighted.scale(1.0 / a.weight),
            band_power: a.band_power,
        })
        .collect()
}

/// A point light ready for the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PointLight {
    /// The frame the light's matter is in.
    pub frame_id: u64,
    /// Light position relative to the camera, root axes, meters: the
    /// `f64` offset cast to `f32`.
    pub position: [f32; 3],
    /// Radiant intensity per band, watts per steradian.
    pub intensity: [f32; 3],
}

/// Radiant intensity per band of an isotropic emitter of `band_power`
/// watts: `band_power / (4 pi)` watts per steradian.
pub fn radiant_intensity(band_power: [f64; 3]) -> [f64; 3] {
    band_power.map(|p| p / (4.0 * core::f64::consts::PI))
}

/// The [`MAX_LIGHTS`] strongest emitters as point lights relative to the
/// camera, strongest first; equal powers go to the lower frame id.
pub fn strongest_lights(
    emitters: &[FrameEmitter],
    system: &FrameSystem,
    camera: &Camera,
) -> Vec<PointLight> {
    let mut order: Vec<&FrameEmitter> = emitters.iter().collect();
    order.sort_by(|a, b| {
        b.total_power()
            .total_cmp(&a.total_power())
            .then(a.frame_id.cmp(&b.frame_id))
    });
    order
        .into_iter()
        .take(MAX_LIGHTS)
        .map(|e| {
            let rel = camera.relative(system, e.position, e.frame_id);
            PointLight {
                frame_id: e.frame_id,
                position: [rel.x as f32, rel.y as f32, rel.z as f32],
                intensity: radiant_intensity(e.band_power).map(|v| v as f32),
            }
        })
        .collect()
}

/// The lights as the matter of frame `lit` receives them: each light moved
/// by `shift(lit, emitter frame)`, root axes, meters. With light time the
/// shift is [`crate::seen::Seen::emitter_shift`]: the light that reaches the
/// lit frame left its emitter one light-travel time before the lit frame's
/// own retarded time (`space-model.md` section 6.4), so the light direction
/// and the distance in the irradiance are taken from there. The offset is
/// added in `f64` before the cast to `f32`.
pub fn lights_for(
    lights: &[PointLight],
    lit: u64,
    shift: impl Fn(u64, u64) -> Vec3,
) -> Vec<PointLight> {
    lights
        .iter()
        .map(|l| {
            let d = shift(lit, l.frame_id);
            let p = Vec3::new(
                f64::from(l.position[0]),
                f64::from(l.position[1]),
                f64::from(l.position[2]),
            ) + d;
            PointLight {
                position: [p.x as f32, p.y as f32, p.z as f32],
                ..*l
            }
        })
        .collect()
}

/// The matter a light comes from (`rendering.md` section 9 item 5): an
/// emitting frame (`frame_id == emitter`), or a frame reflecting an
/// emitting frame's light.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LightSource {
    /// The frame whose matter sends the light toward the lit frame.
    pub frame_id: u64,
    /// The frame whose matter emitted it.
    pub emitter: u64,
}

impl LightSource {
    /// Whether the light is reflected, not emitted.
    pub fn reflected(&self) -> bool {
        self.frame_id != self.emitter
    }
}

/// A frame that reflects the light falling on it, as the far view sees it
/// (`rendering.md` section 7 item 15, [`crate::farfield::FarFieldCell`]).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Reflector {
    /// The frame.
    pub frame_id: u64,
    /// The far view's albedo per band.
    pub albedo: [f64; 3],
    /// Radius of the ball of its matter, meters
    /// ([`crate::farfield::matter_radius`]).
    pub radius: f64,
}

/// Where the lights of one lit frame are, camera-relative, root axes,
/// meters ([`choose_frame_lights`]).
pub trait LightPlaces {
    /// Where the emitter's light leaves from as the observer sees it.
    fn emitter(&self, emitter: &FrameEmitter) -> Vec3;
    /// Where a frame's origin is as the observer sees it.
    fn origin(&self, frame_id: u64) -> Vec3;
    /// How far `from` moves for the light reaching `lit`: the first leg
    /// ([`crate::seen::Seen::emitter_shift`]).
    fn shift(&self, lit: u64, from: u64) -> Vec3;
    /// How far `emitter` moves for the light it sends to `via` that `via`
    /// reflects to `lit`: the second leg
    /// ([`crate::seen::Seen::reflected_shift`]).
    fn second_shift(&self, lit: u64, via: u64, emitter: u64) -> Vec3;
}

/// One light chosen for a lit frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChosenLight {
    /// Its matter.
    pub source: LightSource,
    /// Where it is and its radiant intensity toward the lit frame.
    pub light: PointLight,
    /// Irradiance, summed over the bands, W m^-2, it delivers to the lit
    /// frame's origin (facing it).
    pub delivered: f64,
}

/// The lights of frame `lit` (`rendering.md` section 9 item 5,
/// `space-model.md` section 6.4): among every emitter and every other
/// reflecting frame's reflection of every emitter but itself, the
/// [`MAX_LIGHTS`] that deliver the most to the lit frame's origin, most
/// first, equal amounts in source order.
///
/// - An emitter's light comes from where it was one light time before the
///   lit frame is seen, with intensity `band_power / (4 pi)`.
/// - A reflector `R` sends emitter `E`'s light from where `R` was one light
///   time before the lit frame is seen, and `E`'s light left `E` one light
///   time before that. Its intensity is the far view's
///   ([`crate::farfield::reflected_intensity`]), `E` the emitter's
///   irradiance at `R` and `alpha` the angle at `R` between `E` and the lit
///   frame. Reflected light is not reflected again, and a frame is not lit
///   by its own reflection. A reflection that could not light a white
///   surface at the reflector's own radius to [`MIN_LIGHT_RADIANCE`] in any
///   band is no light, as for an emitter ([`cell_emitter`]).
pub fn choose_frame_lights(
    lit: u64,
    emitters: &[FrameEmitter],
    reflectors: &[Reflector],
    places: &impl LightPlaces,
) -> Vec<ChosenLight> {
    let target = places.origin(lit);
    let delivered = |position: Vec3, intensity: [f64; 3]| {
        let d2 = (position - target).length_squared();
        let total = intensity[0] + intensity[1] + intensity[2];
        if d2 > 0.0 {
            total / d2
        } else if total > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    };
    let light = |frame_id: u64, p: Vec3, intensity: [f64; 3]| PointLight {
        frame_id,
        position: [p.x as f32, p.y as f32, p.z as f32],
        intensity: intensity.map(|v| v as f32),
    };
    let mut out = Vec::new();
    for e in emitters {
        let p = places.emitter(e) + places.shift(lit, e.frame_id);
        let i = radiant_intensity(e.band_power);
        out.push(ChosenLight {
            source: LightSource {
                frame_id: e.frame_id,
                emitter: e.frame_id,
            },
            light: light(e.frame_id, p, i),
            delivered: delivered(p, i),
        });
    }
    for r in reflectors {
        if r.frame_id == lit || r.radius.is_nan() || r.radius <= 0.0 {
            continue;
        }
        let at = places.origin(r.frame_id) + places.shift(lit, r.frame_id);
        let Some(to_lit) = (target - at).normalized() else {
            continue;
        };
        for e in emitters.iter().filter(|e| e.frame_id != r.frame_id) {
            let from = places.emitter(e) + places.second_shift(lit, r.frame_id, e.frame_id);
            let to_emitter = from - at;
            let d2 = to_emitter.length_squared();
            let Some(n) = to_emitter.normalized() else {
                continue;
            };
            let e_at = radiant_intensity(e.band_power).map(|i| i / d2);
            let i = crate::farfield::reflected_intensity(r.albedo, r.radius, e_at, n.dot(to_lit));
            let peak =
                i.into_iter().fold(0.0, f64::max) / (core::f64::consts::PI * r.radius * r.radius);
            if peak.is_nan() || peak < MIN_LIGHT_RADIANCE {
                continue;
            }
            out.push(ChosenLight {
                source: LightSource {
                    frame_id: r.frame_id,
                    emitter: e.frame_id,
                },
                light: light(r.frame_id, at, i),
                delivered: delivered(at, i),
            });
        }
    }
    out.sort_by(|a, b| {
        b.delivered
            .total_cmp(&a.delivered)
            .then(a.source.cmp(&b.source))
    });
    out.truncate(MAX_LIGHTS);
    out
}

/// The scene's light slots and every lit frame's lights in them
/// ([`SceneLights`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneLights {
    /// The source of each slot.
    pub sources: Vec<LightSource>,
    /// Each slot as the observer sees its matter, with the largest
    /// intensity per band any lit frame receives from it.
    pub slots: Vec<PointLight>,
    /// Per lit frame, one entry per slot: where the slot's light is for the
    /// frame and its intensity toward it, 0 for a slot it does not receive.
    pub frames: BTreeMap<u64, Vec<PointLight>>,
}

/// Puts the lights chosen per lit frame ([`choose_frame_lights`]) into at
/// most [`MAX_LIGHTS`] slots shared by the scene: the GPU holds each slot's
/// intensity and disc once, and each draw scales it by its frame's share
/// ([`slot_share`]).
///
/// When the lit frames choose more than [`MAX_LIGHTS`] sources between
/// them, the slots go to those that deliver the most to any lit frame, and
/// a frame loses the light of a source left out. The emitted lights come
/// first, strongest by power first as [`strongest_lights`] orders them,
/// then the reflected ones, most delivered first. Slots left over take the
/// remaining emitters of `emitters` in that order, which no lit frame
/// receives, so that a scene without reflected light has the slots it had
/// before reflected light. `seen_at` gives a slot's position as the
/// observer sees its matter.
pub fn scene_lights(
    chosen: &BTreeMap<u64, Vec<ChosenLight>>,
    emitters: &[FrameEmitter],
    seen_at: impl Fn(LightSource) -> [f32; 3],
) -> SceneLights {
    let mut best: BTreeMap<LightSource, (f64, [f32; 3])> = BTreeMap::new();
    for c in chosen.values().flatten() {
        let entry = best.entry(c.source).or_insert((0.0, [0.0; 3]));
        entry.0 = entry.0.max(c.delivered);
        for b in 0..3 {
            entry.1[b] = entry.1[b].max(c.light.intensity[b]);
        }
    }
    let mut order: Vec<(LightSource, (f64, [f32; 3]))> = best.into_iter().collect();
    order.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0).then(a.0.cmp(&b.0)));
    order.truncate(MAX_LIGHTS);
    let mut by_power: Vec<&FrameEmitter> = emitters.iter().collect();
    by_power.sort_by(|a, b| {
        b.total_power()
            .total_cmp(&a.total_power())
            .then(a.frame_id.cmp(&b.frame_id))
    });
    let rank = |s: &LightSource| {
        (by_power.iter())
            .position(|e| e.frame_id == s.emitter)
            .unwrap_or(usize::MAX)
    };
    // Emitted by power, then reflected as chosen (a stable sort).
    order.sort_by_key(|(s, _)| if s.reflected() { usize::MAX } else { rank(s) });
    for e in &by_power {
        if order.len() >= MAX_LIGHTS {
            break;
        }
        let s = LightSource {
            frame_id: e.frame_id,
            emitter: e.frame_id,
        };
        if order.iter().all(|(o, _)| *o != s) {
            let i = radiant_intensity(e.band_power).map(|v| v as f32);
            order.push((s, (0.0, i)));
        }
    }
    let sources: Vec<LightSource> = order.iter().map(|(s, _)| *s).collect();
    let slots: Vec<PointLight> = order
        .iter()
        .map(|(s, (_, intensity))| PointLight {
            frame_id: s.frame_id,
            position: seen_at(*s),
            intensity: *intensity,
        })
        .collect();
    let frames = chosen
        .iter()
        .map(|(&frame, lights)| {
            let row = (sources.iter().zip(&slots))
                .map(|(s, slot)| {
                    lights.iter().find(|c| c.source == *s).map_or(
                        PointLight {
                            intensity: [0.0; 3],
                            ..*slot
                        },
                        |c| c.light,
                    )
                })
                .collect();
            (frame, row)
        })
        .collect();
    SceneLights {
        sources,
        slots,
        frames,
    }
}

/// The share of a slot's intensity (`slot`, [`SceneLights::slots`]) a lit
/// frame receives (`frame`, its entry in [`SceneLights::frames`]): the
/// ratio of the two in the slot's strongest band. A reflected light's
/// intensity toward every frame has the same ratio between the bands, so
/// one number scales all three; 0 for a slot with no intensity.
pub fn slot_share(slot: &PointLight, frame: &PointLight) -> f32 {
    let mut b = 0;
    for k in 1..3 {
        if slot.intensity[k] > slot.intensity[b] {
            b = k;
        }
    }
    if slot.intensity[b] > 0.0 {
        frame.intensity[b] / slot.intensity[b]
    } else {
        0.0
    }
}

/// Irradiance per band, watts per square meter, at a surface point with
/// unit `normal` from a light of `intensity` watts per steradian per band:
/// `I / d^2 * max(0, n . l)`. Points and light share any one origin; the
/// renderer uses the camera. The shader evaluates the same formula in
/// `f32`.
pub fn irradiance(intensity: [f64; 3], light: Vec3, point: Vec3, normal: Vec3) -> [f64; 3] {
    let to_light = light - point;
    let d2 = to_light.length_squared();
    if d2 <= 0.0 {
        return [0.0; 3];
    }
    let cos = (normal.dot(to_light) / d2.sqrt()).max(0.0);
    intensity.map(|i| i / d2 * cos)
}

/// The 1 K bucket of a temperature: the nearest whole kelvin.
pub fn temperature_bucket(temperature: f64) -> u32 {
    let t = temperature.max(0.0) + 0.5;
    if t >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        t as u32
    }
}

/// Width of the emission lookup texture, texels. Entry `i` sits at
/// `(i % width, i / width)`.
pub const EMISSION_TABLE_WIDTH: u32 = 1024;

/// Blackbody band radiance per 1 K temperature bucket, in the order the
/// buckets were first seen, for the GPU lookup texture.
///
/// Append only: an index handed out stays valid for the life of the table,
/// so uploaded meshes never need rewriting.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmissionTable {
    index: BTreeMap<u32, u32>,
    radiance: Vec<[f32; 4]>,
}

impl EmissionTable {
    /// An empty table.
    pub fn new() -> EmissionTable {
        EmissionTable::default()
    }

    /// The table index for a temperature, adding its bucket if new.
    pub fn index_for(&mut self, temperature: f64) -> u32 {
        let bucket = temperature_bucket(temperature);
        if let Some(&i) = self.index.get(&bucket) {
            return i;
        }
        let i = self.radiance.len() as u32;
        let b = band_radiance(Kelvin::new(f64::from(bucket)));
        self.radiance
            .push([b[0] as f32, b[1] as f32, b[2] as f32, 0.0]);
        self.index.insert(bucket, i);
        i
    }

    /// Number of buckets.
    pub fn len(&self) -> usize {
        self.radiance.len()
    }

    /// Returns `true` when no bucket has been added.
    pub fn is_empty(&self) -> bool {
        self.radiance.is_empty()
    }

    /// Band radiance per entry, W m^-2 sr^-1, long wavelength first, the
    /// fourth channel 0.
    pub fn texels(&self) -> &[[f32; 4]] {
        &self.radiance
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;
    use gx_core::key::CellKey;
    use gx_core::matter::{Sample, Samples, State};
    use gx_core::radiance::emitted_band_radiance;
    use gx_core::units::{Attenuation, Density, Meters, Ratio};

    fn hot(t: f64) -> Sample {
        Sample {
            density: Density::new(1.0e-3),
            state: State::Plasma,
            temperature: Kelvin::new(t),
            albedo: [Ratio::new(0.1), Ratio::new(0.2), Ratio::new(0.3)],
            roughness: Ratio::new(1.0),
            // Optically thick: 2e6 across one sample.
            attenuation: Attenuation::new(1.0e9),
            radiating_temperature: Kelvin::new(t),
            occupancy: Ratio::new(1.0),
        }
    }

    fn section(frame: u64) -> Section {
        Section::new(
            CellKey::new(frame, 0, 0, 0, 0).unwrap(),
            Vec3::new(-4.0, -4.0, -4.0),
            Meters::new(8.0),
            4,
            Samples::from_fn(4, |x, y, z| match (x, y, z) {
                (1, 1, 1) => hot(6000.0),
                (2, 1, 1) => hot(4000.0),
                (3, 3, 3) => hot(500.0),
                _ => Sample::VACUUM,
            }),
        )
        .unwrap()
    }

    #[test]
    fn hot_samples_give_one_emitter_with_their_summed_power() {
        let s = section(3);
        let e = cell_emitter(&s).expect("hot samples emit");
        // As gx-core defines it: emitted band radiance times 2 pi / 3 times
        // (e / n)^2 per ray that escapes. The two hot samples touch along
        // x, so each hides one face of the other: five rays each.
        let face = 5.0 * 2.0 / 3.0 * 2.0 * 2.0;
        let mut want = [0.0; 3];
        for t in [6000.0, 4000.0] {
            // The section stores albedo as f32, as on the wire.
            let albedo = [0.1f32, 0.2, 0.3].map(|a| Ratio::new(f64::from(a)));
            let l = emitted_band_radiance(Kelvin::new(t), albedo);
            for b in 0..3 {
                want[b] += l[b] * PI * face;
            }
        }
        for (got, want) in e.band_power.iter().zip(want) {
            assert!((got - want).abs() <= 1e-9 * want, "{got} vs {want}");
        }
        // Between the two hot centers, nearer the hotter one.
        assert!(e.position.x > -1.0 && e.position.x < 0.0);

        let merged = merge_frame_emitters([(3, &e)]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].band_power, e.band_power);
    }

    #[test]
    fn matter_too_faint_to_show_is_no_light() {
        // Room-temperature matter radiates, but its visible light at its
        // own surface is far below what the renderer shows; a 1500 K ball
        // of the same size is a light. No temperature cutoff decides it.
        let ball = |t: f64| {
            Section::new(
                CellKey::new(5, 0, 0, 0, 0).unwrap(),
                Vec3::new(-4.0, -4.0, -4.0),
                Meters::new(8.0),
                4,
                Samples::from_fn(4, |x, y, z| {
                    if (1..3).contains(&x) && (1..3).contains(&y) && (1..3).contains(&z) {
                        hot(t)
                    } else {
                        Sample::VACUUM
                    }
                }),
            )
            .unwrap()
        };
        assert!(summarize(&ball(305.0), Kelvin::new(0.0)).is_some());
        assert_eq!(cell_emitter(&ball(305.0)), None);
        assert!(cell_emitter(&ball(1500.0)).is_some());
    }

    #[test]
    fn merging_sums_power_and_weights_position() {
        let a = Emitter {
            position: Vec3::new(0.0, 0.0, 0.0),
            band_power: [1.0, 1.0, 1.0],
            radius: Meters::new(0.0),
        };
        let b = Emitter {
            position: Vec3::new(4.0, 0.0, 0.0),
            band_power: [3.0, 3.0, 3.0],
            radius: Meters::new(0.0),
        };
        let m = merge_frame_emitters([(7, &a), (9, &a), (7, &b)]);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].frame_id, 7);
        assert_eq!(m[0].band_power, [4.0; 3]);
        assert_eq!(m[0].position, Vec3::new(3.0, 0.0, 0.0));
        assert_eq!(m[1].frame_id, 9);
    }

    #[test]
    fn irradiance_falls_with_square_and_cosine() {
        let i = [4.0, 8.0, 12.0];
        let n = Vec3::new(0.0, 0.0, 1.0);
        let e = irradiance(i, Vec3::new(0.0, 0.0, 2.0), Vec3::zero(), n);
        assert_eq!(e, [1.0, 2.0, 3.0]);
        let back = irradiance(i, Vec3::new(0.0, 0.0, -2.0), Vec3::zero(), n);
        assert_eq!(back, [0.0; 3]);
        let slant = irradiance([1.0; 3], Vec3::new(1.0, 0.0, 1.0), Vec3::zero(), n);
        assert!((slant[0] - 0.5 / 2.0f64.sqrt()).abs() < 1e-15);
        assert_eq!(radiant_intensity([4.0 * PI; 3]), [1.0; 3]);
    }

    #[test]
    fn emission_table_buckets_by_kelvin() {
        let mut t = EmissionTable::new();
        assert_eq!(t.index_for(5999.6), 0);
        assert_eq!(t.index_for(6000.4), 0);
        assert_eq!(t.index_for(300.0), 1);
        assert_eq!(t.index_for(6000.0), 0);
        assert_eq!(t.len(), 2);
        let b = band_radiance(Kelvin::new(6000.0));
        assert_eq!(t.texels()[0][0], b[0] as f32);
        assert_eq!(temperature_bucket(-5.0), 0);
        assert_eq!(temperature_bucket(f64::INFINITY), u32::MAX);
    }
}
