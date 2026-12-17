//! The far field: frames too small on screen for cells, drawn as one point
//! sprite each.
//!
//! The renderer "renders whatever matter is near the camera and lets the
//! camera go anywhere" (`space-model.md` sections 1 and 2). Matter far away
//! still has to show up: a hot frame must be visible from anywhere in the
//! system, and a cold one should be a faint dot where the lights make it
//! bright. Cells cannot do that once a frame covers a pixel or two, so this
//! module replaces them with a point sprite of the right brightness, worked
//! out from the frame's depth-0 cell with the emission and albedo of
//! `matter-format.md` section 3.3.
//!
//! # Which frames
//!
//! Only frames with mass above 0 take part. A frame's size on screen is the
//! projected size of the ball of the volume its matter fills, from its
//! depth-0 cell ([`matter_radius`]); until that cell has arrived, of the
//! ball around its whole cube ([`unknown_radius`]), which its matter cannot
//! exceed ([`region_projected_px`]):
//!
//! | Projected size | Drawn as |
//! |---|---|
//! | under 2 px | a sprite only; its cells are not selected |
//! | 2 to 8 px | the sprite fading out while the cells fade in |
//! | 8 px and up | cells only |
//!
//! In the transition the sprite is weighted by `(8 - px) / 6` and the
//! frame's cells by the rest ([`sprite_weight`]).
//!
//! # Cell reach and surface tiles
//!
//! Cells are selected only within [`CELL_REACH_EXTENTS`] root extents of a
//! frame's cube ([`cells_out_of_reach`]); beyond it a frame drawn by cells
//! is a sprite only, whatever its size. That reach is a limit of cell
//! selection only (`rendering.md` section 7 item 8): a frame with surface
//! tiles is drawn from its tiles by the same table at any distance, its
//! tiles taking the place of its cells ([`FarFrame::tile_weight`]).
//!
//! # Brightness
//!
//! The depth-0 cell of every frame that may need a sprite is fetched once
//! for this purpose and kept by the cell cache (it is pinned and never
//! evicted). From it ([`FarFieldCell`]):
//!
//! - the light its matter emits (its depth-0 cell's emitter, see
//!   [`crate::light::cell_emitter`]) arrives as from a point source of
//!   intensity `band_power / (4 pi)`: `I / D^2` ([`hot_irradiance`]);
//! - and it reflects every active light of another frame as a Lambertian
//!   ball of the volume its matter fills (radius `R` from the depth-0
//!   cell's occupancy, [`matter_radius`]) with the albedo `a` of the far
//!   view: the mass-weighted mean albedo of its depth-0 cell, or, for a
//!   frame with surface tiles, the mean its level-0 tiles show once they
//!   have arrived (`rendering.md` section 7 item 15,
//!   `crate::world::World::far_field_cell`):
//!   `(2/3) a E_l R^2 phi(alpha) / D^2` per light, with
//!   `E_l = I_l / d_l^2` the irradiance from the light, `alpha` the phase
//!   angle (at the frame, between the light and the camera), and
//!   `phi(alpha) = (sin alpha + (pi - alpha) cos alpha) / pi` the phase
//!   function of a Lambertian ball, 1 at full phase and 0 only with the
//!   light straight behind the frame ([`reflected_irradiance`]). A frame
//!   seen past a right angle from its light still shows a lit crescent.
//!   With no light it delivers nothing and no sprite is drawn.
//!
//! The sprite is a disc whose diameter grows by one pixel per decade of
//! irradiance from 2 px at [`SPRITE_MIN_IRRADIANCE`] to 6 px
//! ([`sprite_size_px`]). Its radiance spreads the irradiance over the disc:
//! `L = E f^2 / (pi r^2)` with `f` the focal length in pixels and `r` the
//! disc radius in pixels, so the disc's pixels together deliver `E` to the
//! camera ([`sprite_radiance`]). Sprites are drawn after volumes with
//! additive blending.

use crate::camera::Camera;
use crate::light::{radiant_intensity, PointLight};
use gx_core::emission::Emitter;
use gx_core::frames::FrameSystem;
use gx_core::key::CellKey;
use gx_core::matter::Section;
use gx_core::registry::Frame;
use gx_core::units::Vec3;

/// Below this projected size of the `root_extent / 8` region, pixels, a
/// frame is a sprite only.
pub const SPRITE_ONLY_BELOW_PX: f64 = 2.0;

/// From this projected size, pixels, a frame is drawn by its cells only.
pub const CELLS_ONLY_FROM_PX: f64 = 8.0;

/// Smallest sprite diameter, pixels.
pub const SPRITE_MIN_PX: f64 = 2.0;

/// Largest sprite diameter, pixels.
pub const SPRITE_MAX_PX: f64 = 6.0;

/// Irradiance at the camera, W m^-2 (luminance weighted over the bands),
/// that gets the smallest sprite. Each decade above adds a pixel.
pub const SPRITE_MIN_IRRADIANCE: f64 = 1.0e-8;

/// Rec. 709 weights on the three bands (red is band 0), the weights of the
/// exposure pass.
pub const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// Pixels per unit of `size / distance` for a view `view_height_px` tall
/// with the vertical field of view `fov_y`, radians ([`Camera::fov_y`]).
pub fn focal_px(view_height_px: f64, fov_y: f64) -> f64 {
    view_height_px / (2.0 * (0.5 * fov_y).tan())
}

/// How far from a frame's cube, in root extents, cells are selected:
/// `gx_core::lod::select_cells_with` culls every cell farther than this
/// (tested against it). Beyond it a frame can only be a sprite.
pub const CELL_REACH_EXTENTS: f64 = 4.0;

/// Whether `frame`'s cells are beyond the selection's reach from `camera`:
/// the camera is more than [`CELL_REACH_EXTENTS`] root extents from the
/// frame's cube (its depth-0 cell).
pub fn cells_out_of_reach(system: &FrameSystem, camera: &Camera, frame: &Frame) -> bool {
    let extent = frame.root_extent.value();
    let c = crate::stream::camera_in_frame(system, camera, frame.frame_id);
    let gap = |v: f64| (v.abs() - 0.5 * extent).max(0.0);
    let d = Vec3::new(gap(c.x), gap(c.y), gap(c.z)).length();
    d > CELL_REACH_EXTENTS * extent
}

/// The radius of the ball around a frame's whole cube, meters: what its
/// matter's size is taken as before its depth-0 cell has arrived.
pub fn unknown_radius(frame: &Frame) -> f64 {
    0.5 * 3.0f64.sqrt() * frame.root_extent.value()
}

/// The projected size, pixels, of a ball of `radius` about `frame`'s origin
/// seen from `camera` in a view `view_height_px` tall: `radius / D * f`,
/// with `D` the distance to the frame origin. Infinite when the camera is
/// inside the ball.
pub fn region_projected_px(
    system: &FrameSystem,
    camera: &Camera,
    frame: &Frame,
    radius: f64,
    view_height_px: f64,
) -> f64 {
    let region = radius;
    let d = camera
        .relative(system, Vec3::zero(), frame.frame_id)
        .length();
    if d <= region {
        return f64::INFINITY;
    }
    region / d * focal_px(view_height_px, camera.fov_y)
}

/// The weight of a frame's sprite for its projected size: 1 below
/// [`SPRITE_ONLY_BELOW_PX`], 0 from [`CELLS_ONLY_FROM_PX`], linear between.
/// The frame's cells are drawn with weight `1 - w`.
pub fn sprite_weight(projected_px: f64) -> f64 {
    ((CELLS_ONLY_FROM_PX - projected_px) / (CELLS_ONLY_FROM_PX - SPRITE_ONLY_BELOW_PX))
        .clamp(0.0, 1.0)
}

/// How one frame is drawn this frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FarFrame {
    /// The frame.
    pub frame_id: u64,
    /// Projected size of its matter, pixels ([`region_projected_px`]).
    pub projected_px: f64,
    /// Weight of its sprite, 0 to 1 ([`sprite_weight`]; 1 when its cells
    /// are out of reach).
    pub sprite_weight: f64,
    /// Its cells are beyond the selection's reach ([`cells_out_of_reach`]):
    /// its cells are not selected, whatever its size.
    pub out_of_reach: bool,
    /// It is drawn from surface tiles: the reach does not apply to them,
    /// and its sprite weight follows its projected size alone.
    pub surface: bool,
}

impl FarFrame {
    /// Returns `true` when the frame is a sprite only and its cells are not
    /// selected.
    pub fn sprite_only(&self) -> bool {
        self.out_of_reach || self.projected_px < SPRITE_ONLY_BELOW_PX
    }

    /// The weight its cells are drawn with: `1 - sprite_weight`, 0 when
    /// they are out of reach.
    pub fn cell_weight(&self) -> f64 {
        if self.out_of_reach {
            0.0
        } else {
            1.0 - self.sprite_weight
        }
    }

    /// The weight its surface tiles are drawn with: `1 - sprite_weight`,
    /// at any distance (`rendering.md` section 7 item 8).
    pub fn tile_weight(&self) -> f64 {
        1.0 - self.sprite_weight
    }
}

/// Every frame with mass above 0 whose matter projects to less than
/// [`CELLS_ONLY_FROM_PX`], or whose cells are out of the selection's reach
/// (then a sprite only, at full weight), in ascending frame id order. `radius_of` gives a
/// frame's matter radius from its depth-0 cell ([`matter_radius`]) once it
/// has arrived; until then (or for 0) [`unknown_radius`] is used.
pub fn far_frames(
    system: &FrameSystem,
    camera: &Camera,
    view_height_px: f64,
    radius_of: impl Fn(u64) -> Option<f64>,
) -> Vec<FarFrame> {
    far_frames_with_surfaces(system, camera, view_height_px, radius_of, |_| false)
}

/// [`far_frames`], with `has_surface` telling which frames are drawn from
/// surface tiles. For those the reach of the cells does not force a
/// sprite: their sprite weight is [`sprite_weight`] of their projected size
/// at any distance, and an out of reach one larger than
/// [`CELLS_ONLY_FROM_PX`] is listed with sprite weight 0 (its cells still
/// out of reach, its tiles at weight 1).
pub fn far_frames_with_surfaces(
    system: &FrameSystem,
    camera: &Camera,
    view_height_px: f64,
    radius_of: impl Fn(u64) -> Option<f64>,
    has_surface: impl Fn(u64) -> bool,
) -> Vec<FarFrame> {
    system
        .tree()
        .frames()
        .iter()
        .filter(|f| f.mass.value() > 0.0)
        .filter_map(|f| {
            let radius = radius_of(f.frame_id)
                .filter(|r| *r > 0.0)
                .unwrap_or_else(|| unknown_radius(f));
            let px = region_projected_px(system, camera, f, radius, view_height_px);
            let out_of_reach = cells_out_of_reach(system, camera, f);
            let surface = has_surface(f.frame_id);
            (px < CELLS_ONLY_FROM_PX || out_of_reach).then(|| FarFrame {
                frame_id: f.frame_id,
                projected_px: px,
                sprite_weight: if out_of_reach && !surface {
                    1.0
                } else {
                    sprite_weight(px)
                },
                out_of_reach,
                surface,
            })
        })
        .collect()
}

/// The depth-0 cell of a frame, the cell that stands for it in the far
/// field.
pub fn depth_zero_key(frame_id: u64) -> CellKey {
    CellKey::new(frame_id, 0, 0, 0, 0).expect("depth 0 cell 0 is always valid")
}

/// What the far field needs from a frame's depth-0 cell.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FarFieldCell {
    /// The light its matter emits, as one emitter, if any.
    pub emitter: Option<Emitter>,
    /// Mass-weighted mean albedo of its samples, three bands; for a
    /// frame with surface tiles, the mean its level-0 tiles show once that
    /// exists (`crate::world::World::far_field_cell`).
    pub mean_albedo: [f64; 3],
    /// Radius of the ball of the volume its matter fills, meters
    /// ([`matter_radius`]).
    pub radius: f64,
}

/// Radius, meters, of the ball whose volume is the volume a section's
/// matter fills: `(3 V / (4 pi))^(1/3)` with `V` the sum of every sample's
/// occupancy times its sub-cube's volume; 0 for an empty section. Sums run
/// in sample order.
pub fn matter_radius(section: &Section) -> f64 {
    let Some(samples) = section.samples() else {
        return 0.0;
    };
    let n = usize::from(section.resolution());
    let step = section.edge().value() / n as f64;
    let filled: f64 = (0..samples.len())
        .map(|i| samples.occupancy(i).value())
        .sum();
    let volume = filled * step * step * step;
    (3.0 * volume / (4.0 * std::f64::consts::PI)).cbrt()
}

/// Mass-weighted mean albedo of a section's samples, three bands; 0 for an
/// empty section. Sums run in sample order.
pub fn mean_albedo(section: &Section) -> [f64; 3] {
    let Some(samples) = section.samples() else {
        return [0.0; 3];
    };
    let mut sum = [0.0; 3];
    let mut weight = 0.0;
    for s in samples.iter() {
        let w = s.density.value();
        if w <= 0.0 {
            continue;
        }
        for (acc, a) in sum.iter_mut().zip(s.albedo) {
            *acc += w * a.value();
        }
        weight += w;
    }
    if weight > 0.0 {
        sum.map(|v| v / weight)
    } else {
        [0.0; 3]
    }
}

/// Irradiance per band, W m^-2, at a camera `distance` meters from a hot
/// frame's emitter: `band_power / (4 pi) / D^2`.
pub fn hot_irradiance(emitter: &Emitter, distance: f64) -> [f64; 3] {
    let d2 = (distance * distance).max(f64::MIN_POSITIVE);
    radiant_intensity(emitter.band_power).map(|i| i / d2)
}

/// The phase function of a Lambertian ball for the cosine `c` of the
/// phase angle `alpha`: `(sin alpha + (pi - alpha) cos alpha) / pi`, the
/// light it reflects toward an observer relative to full phase: 1 at
/// `c = 1`, `1 / pi` at a right angle, and 0 at `c = -1`.
pub fn lambert_ball_phase(c: f64) -> f64 {
    let c = c.clamp(-1.0, 1.0);
    let alpha = c.acos();
    let sin = (1.0 - c * c).sqrt();
    ((sin + (core::f64::consts::PI - alpha) * c) / core::f64::consts::PI).max(0.0)
}

/// Irradiance per band, W m^-2, at the camera from a cold frame at
/// `frame_rel` (camera-relative, meters) reflecting `lights` as a Lambertian
/// ball of `radius` meters and `albedo` (see the module docs):
/// `(2/3) a E_l R^2 phi(alpha) / D^2` per light, with
/// [`lambert_ball_phase`] for `phi`.
pub fn reflected_irradiance(
    albedo: [f64; 3],
    radius: f64,
    frame_rel: Vec3,
    lights: &[PointLight],
) -> [f64; 3] {
    let d2 = frame_rel.length_squared();
    let Some(to_camera) = (-frame_rel).normalized() else {
        return [0.0; 3];
    };
    let mut out = [0.0; 3];
    for l in lights {
        let p = Vec3::new(
            f64::from(l.position[0]),
            f64::from(l.position[1]),
            f64::from(l.position[2]),
        );
        let to_light = p - frame_rel;
        let dl2 = to_light.length_squared();
        let Some(n) = to_light.normalized() else {
            continue;
        };
        let e_l = l.intensity.map(|i| f64::from(i) / dl2);
        let i = reflected_intensity(albedo, radius, e_l, n.dot(to_camera));
        for b in 0..3 {
            out[b] += i[b] / d2;
        }
    }
    out
}

/// Radiant intensity per band, W sr^-1, that a Lambertian ball of `radius`
/// meters and `albedo` sends toward a direction at phase angle `alpha`
/// (cosine `cos_alpha`) from the light it receives, `irradiance` W m^-2
/// per band: `(2/3) a E R^2 phi(alpha)`, [`lambert_ball_phase`] for `phi`.
/// The far view's sprites ([`reflected_irradiance`]) and a reflected light
/// (`rendering.md` section 9 item 5, [`crate::light::choose_frame_lights`])
/// both use it.
pub fn reflected_intensity(
    albedo: [f64; 3],
    radius: f64,
    irradiance: [f64; 3],
    cos_alpha: f64,
) -> [f64; 3] {
    let phase = lambert_ball_phase(cos_alpha);
    if phase <= 0.0 {
        return [0.0; 3];
    }
    core::array::from_fn(|b| 2.0 / 3.0 * albedo[b] * irradiance[b] * radius * radius * phase)
}

/// Luminance-weighted irradiance, W m^-2.
pub fn luminance(irradiance: [f64; 3]) -> f64 {
    irradiance[0] * LUMA[0] + irradiance[1] * LUMA[1] + irradiance[2] * LUMA[2]
}

/// Sprite diameter, pixels, for an irradiance at the camera: one pixel per
/// decade above [`SPRITE_MIN_IRRADIANCE`], from [`SPRITE_MIN_PX`] to
/// [`SPRITE_MAX_PX`].
pub fn sprite_size_px(irradiance: [f64; 3]) -> f64 {
    let y = luminance(irradiance);
    if y.is_nan() || y <= 0.0 {
        return SPRITE_MIN_PX;
    }
    (SPRITE_MIN_PX + (y / SPRITE_MIN_IRRADIANCE).log10()).clamp(SPRITE_MIN_PX, SPRITE_MAX_PX)
}

/// Radiance per band, W m^-2 sr^-1, of a sprite disc `size_px` across that
/// delivers `irradiance` to the camera in a view with focal length
/// `focal_px`: each pixel subtends `1 / f^2` steradians, so
/// `L = E f^2 / (pi (size / 2)^2)`.
pub fn sprite_radiance(irradiance: [f64; 3], size_px: f64, focal_px: f64) -> [f64; 3] {
    let r = 0.5 * size_px;
    let area = core::f64::consts::PI * r * r;
    irradiance.map(|e| e * focal_px * focal_px / area)
}

/// One point sprite, ready for the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Sprite {
    /// The frame it stands for.
    pub frame_id: u64,
    /// Frame origin relative to the camera, root axes, meters.
    pub position: [f32; 3],
    /// Diameter, pixels.
    pub size_px: f32,
    /// Radiance per band, W m^-2 sr^-1, already weighted.
    pub radiance: [f32; 3],
}

/// The sprite of a far frame, or `None` when it delivers no light. `cell`
/// is what its depth-0 cell holds; `lights` are the active lights, camera
/// relative.
pub fn frame_sprite(
    system: &FrameSystem,
    camera: &Camera,
    far: &FarFrame,
    cell: &FarFieldCell,
    lights: &[PointLight],
    view_height_px: f64,
) -> Option<Sprite> {
    if far.sprite_weight <= 0.0 {
        return None;
    }
    system.tree().get(far.frame_id)?;
    let rel = camera.relative(system, Vec3::zero(), far.frame_id);
    // What it emits plus what it reflects of the other frames' lights
    // (its own light does not light it from outside).
    let others: Vec<PointLight> = lights
        .iter()
        .filter(|l| l.frame_id != far.frame_id)
        .copied()
        .collect();
    let mut irradiance = reflected_irradiance(cell.mean_albedo, cell.radius, rel, &others);
    if let Some(e) = &cell.emitter {
        let at = camera.relative(system, e.position, far.frame_id);
        let hot = hot_irradiance(e, at.length());
        for b in 0..3 {
            irradiance[b] += hot[b];
        }
    }
    let y = luminance(irradiance);
    if y.is_nan() || y <= 0.0 {
        return None;
    }
    let size = sprite_size_px(irradiance);
    let radiance = sprite_radiance(irradiance, size, focal_px(view_height_px, camera.fov_y));
    Some(Sprite {
        frame_id: far.frame_id,
        position: [rel.x as f32, rel.y as f32, rel.z as f32],
        size_px: size as f32,
        radiance: radiance.map(|l| (l * far.sprite_weight) as f32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gx_core::units::Meters;

    #[test]
    fn weights_across_the_transition() {
        assert_eq!(sprite_weight(1.0), 1.0);
        assert_eq!(sprite_weight(2.0), 1.0);
        assert_eq!(sprite_weight(5.0), 0.5);
        assert_eq!(sprite_weight(8.0), 0.0);
        assert_eq!(sprite_weight(f64::INFINITY), 0.0);
        let f = FarFrame {
            frame_id: 1,
            projected_px: 1.5,
            sprite_weight: sprite_weight(1.5),
            out_of_reach: false,
            surface: false,
        };
        assert!(f.sprite_only());
        assert_eq!(f.cell_weight(), 0.0);
    }

    #[test]
    fn cell_reach_is_the_selections() {
        // The core selection culls the depth-0 cell exactly where
        // CELL_REACH_EXTENTS says the cells are out of reach.
        use gx_core::lod::{select_cells_with, SelectionParams};
        use gx_core::registry::{Registry, ROOT_PARENT};
        let frame = Frame {
            frame_id: 1,
            parent_frame_id: ROOT_PARENT,
            root_extent: Meters::new(10.0),
            max_depth: 0,
            mass: gx_core::units::Kilograms::new(1.0),
            position: Vec3::zero(),
            velocity: Vec3::zero(),
            orientation: gx_core::units::Quat::identity(),
            angular_velocity: Vec3::zero(),
            j2: 0.0,
            reference_radius: Meters::new(0.0),
            principal_moments: Vec3::zero(),
        };
        let params = SelectionParams {
            pixel_error: 512.0,
            view_height_px: 720.0,
            vertical_fov_rad: 1.0,
            max_cells: 16,
        };
        let reg = Registry::new(gx_core::units::Seconds::new(0.0), vec![frame]).unwrap();
        let system =
            FrameSystem::from_tree(gx_core::registry::FrameTree::from_registries(&[reg]).unwrap());
        for (x, reach) in [(44.9, true), (45.1, false)] {
            let selected = !select_cells_with(&frame, Vec3::new(x, 0.0, 0.0), &params, |_| false)
                .cells
                .is_empty();
            let camera = Camera {
                frame_id: 1,
                position: Vec3::new(x, 0.0, 0.0),
                orientation: gx_core::units::Quat::identity(),
                speed: 1.0,
                cruise: 1.0,
                fov_y: crate::camera::FIELD_OF_VIEW_Y,
            };
            assert_eq!(selected, reach, "x {x}");
            assert_eq!(
                cells_out_of_reach(&system, &camera, &frame),
                !reach,
                "x {x}"
            );
        }
    }

    #[test]
    fn sizes_by_decade_and_radiance_conserves_irradiance() {
        assert_eq!(sprite_size_px([0.0; 3]), 2.0);
        assert_eq!(sprite_size_px([1.0e-8; 3]), 2.0);
        assert!((sprite_size_px([1.0e-6; 3]) - 4.0).abs() < 1e-12);
        assert_eq!(sprite_size_px([1.0; 3]), 6.0);
        // The disc's pixels together give back E: L * pi r^2 / f^2.
        let e = [2.0, 3.0, 4.0];
        let l = sprite_radiance(e, 4.0, 100.0);
        for b in 0..3 {
            let back = l[b] * core::f64::consts::PI * 4.0 / 1.0e4;
            assert!((back - e[b]).abs() < 1e-12);
        }
    }

    #[test]
    fn hot_and_reflected_irradiance() {
        let e = Emitter {
            position: Vec3::zero(),
            band_power: [4.0 * core::f64::consts::PI * 100.0; 3],
            radius: Meters::new(0.0),
        };
        assert_eq!(hot_irradiance(&e, 10.0), [1.0; 3]);

        // A light behind the camera, the frame ahead: full phase.
        let light = PointLight {
            frame_id: 9,
            position: [0.0, 0.0, 10.0],
            intensity: [100.0; 3],
        };
        let frame = Vec3::new(0.0, 0.0, -10.0);
        let full = reflected_irradiance([0.5; 3], 2.0, frame, &[light]);
        // E_l = 100 / 400; (2/3) a E_l R^2 / D^2 = (2/3) 0.5 * 0.25 * 4 / 100.
        assert!((full[0] - 0.005 * 2.0 / 3.0).abs() < 1e-15, "{full:?}");
        // At a right angle, a half lit disc: 1 / pi of full phase. The light
        // is 20 m from the frame with 4 times the intensity, so E_l = 1 W m^-2,
        // 4 times the full phase case.
        let side = PointLight {
            position: [20.0, 0.0, -10.0],
            intensity: [100.0 * 4.0; 3],
            ..light
        };
        let quarter = reflected_irradiance([0.5; 3], 2.0, frame, &[side]);
        let want = 4.0 * full[0] / core::f64::consts::PI;
        assert!((quarter[0] - want).abs() < 1e-15, "{quarter:?} {want}");
        // The light beyond the frame: the camera sees the unlit side.
        let behind = PointLight {
            position: [0.0, 0.0, -30.0],
            ..light
        };
        assert_eq!(
            reflected_irradiance([0.5; 3], 2.0, frame, &[behind]),
            [0.0; 3]
        );
        assert_eq!(reflected_irradiance([0.5; 3], 2.0, frame, &[]), [0.0; 3]);
    }

    #[test]
    fn lambert_ball_phase_values() {
        assert_eq!(lambert_ball_phase(1.0), 1.0);
        assert_eq!(lambert_ball_phase(-1.0), 0.0);
        assert!((lambert_ball_phase(0.0) - 1.0 / core::f64::consts::PI).abs() < 1e-15);
        // Past a right angle it falls smoothly and stays above 0.
        let a = lambert_ball_phase(-0.14);
        assert!(a > 0.2 && a < 1.0 / core::f64::consts::PI, "{a}");
        assert_eq!(lambert_ball_phase(2.0), 1.0);
    }
}
