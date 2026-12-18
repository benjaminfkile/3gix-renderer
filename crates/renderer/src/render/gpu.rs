//! The wgpu renderer: lit matter surfaces, ray marched volumes, and far
//! field sprites into a float target, automatic exposure, the tone curve,
//! then frame markers, frame-to-parent lines, and the overlay text.
//!
//! One frame is:
//!
//! 1. the surface pass: every drawn cell's mesh with `shaders/surface.wgsl`
//!    into an `Rgba16Float` target holding radiance per band times the
//!    pre-exposure (below), with the
//!    reversed-z `Depth32Float` depth buffer cleared to 0 and a
//!    greater-or-equal test (see [`crate::render::scene`]);
//! 2. the volume pass: every drawn cell's gas and plasma with
//!    `shaders/volume.wgsl`, back to front, blended over the surfaces, each
//!    ray stopping at the surface depth (read as a texture; nothing writes
//!    depth), the light its gas scatters read from its frame's shares,
//!    made first by a compute pass where not up to date
//!    ([`super::volume_light`]);
//! 3. the sprite pass: far field point sprites with `shaders/sprite.wgsl`,
//!    added to the target, tested against the surface depth;
//!    then the gas pass ([`super::gas_pass`], `rendering.md` section 9):
//!    every frame with shown gas, the farthest first, its lines ending at
//!    the surface depth, what is drawn multiplied by the share its gas
//!    lets through and the gas's radiance added; then, only while the camera is inside a sheet ([`crate::inside`],
//!    `rendering.md` section 7 item 14), every shown sheet above it drawn
//!    from beneath over the target, outermost first
//!    (`fs_sheet_overhead_through`, `fs_sheet_overhead`), that sheet's top
//!    drawn from beneath into a depth target of its own
//!    (`fs_sheet_beneath`), and the full-screen pass of
//!    `shaders/inside.wgsl` over the target;
//! 4. the exposure compute passes of `shaders/exposure.wgsl`: log-average
//!    luminance and adaptation, and the key of dark scenes
//!    (`rendering.md` section 10, [`exposure_key`]);
//! 5. the display pass into the color target (a window surface or the
//!    offscreen texture of [`crate::render::headless`]): the tone-mapped
//!    float target, then markers and lines tested against the surface
//!    pass's depth, then the overlay: a crosshair at the screen center
//!    (the view direction, where the forward key flies) and the text.
//!
//! # Pre-exposure
//!
//! The radiance target is half float (8 bytes a pixel, half the memory
//! traffic of 32-bit floats). Radiance spans far more than half floats hold
//! (hot plasma shows about 1e7 W m^-2 sr^-1), so every pass that writes it
//! multiplies by the pre-exposure: the exposure of a recent frame, read
//! back from the GPU without waiting ([`Renderer::pre_exposure`]), which
//! keeps what the eye sees near 1. Values are clamped to [`RADIANCE_MAX`].
//! The exposure pass and the tone curve divide it out again, so the image
//! does not depend on it. Half floats blend on every device.
//!
//! The lighting model, the volume model, the far field, exposure, and the
//! tone curve are described in `docs/shading.md`.

use super::overlay::{MARGIN_PX, TEXT_COLOR, TEXT_PX};
use super::scene::Scene;
use crate::blockers::{CoarseShape, SceneShade, MAX_BLOCKERS};
use crate::extract::SurfaceMesh;
use crate::light::{EmissionTable, EMISSION_TABLE_WIDTH, MAX_LIGHTS};
use crate::render::scene::MeshMode;
use crate::volume::{VolumeGrid, CUBE_TRIANGLES};
use bytemuck::{Pod, Zeroable};
use gx_core::key::CellKey;
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;
use wgpu_text::glyph_brush::ab_glyph::FontRef;
use wgpu_text::glyph_brush::{Section, Text};
use wgpu_text::{BrushBuilder, TextBrush};

/// Format of the depth buffer: 32-bit float, reversed-z.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Blending that multiplies what is in the target by the fragment per
/// channel and keeps the alpha: the first draw of a sheet and of the view
/// from inside one.
const MULTIPLY_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::Src,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Blending that adds the fragment to the target and sets the alpha: the
/// second draw of a sheet and of the view from inside one.
const ADD_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent::REPLACE,
};

/// The uniform of `shaders/inside.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct InsideGpu {
    extinction: [f32; 4],
    glow: [f32; 4],
    view: [f32; 4],
}

/// Format of the surface pass target: radiance per band, W m^-2 sr^-1.
pub const RADIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The largest value written to the radiance target (pre-exposed), below
/// the half float maximum of 65504. Repeated in the shaders.
pub const RADIANCE_MAX: f32 = 60000.0;

/// The value the depth buffer clears to: the far end in reversed-z.
pub const DEPTH_CLEAR: f32 = 0.0;

/// `shaders/surface.wgsl` with `shaders/shade.wgsl` after it: the lights,
/// the coarse matter, and the shadow test it shares with the gas pass.
pub const SURFACE_WGSL: &str = concat!(
    include_str!("../shaders/surface.wgsl"),
    "\n",
    include_str!("../shaders/shade.wgsl")
);

/// `shaders/gas.wgsl` with `shaders/shade.wgsl` after it (the same shadow
/// test as the surface pass, one source).
pub const GAS_WGSL: &str = concat!(
    include_str!("../shaders/gas.wgsl"),
    "\n",
    include_str!("../shaders/shade.wgsl")
);

/// The color the target clears to. Space itself is not drawn
/// (`space-model.md` section 1, rule 3), so it stays black.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color::BLACK;

/// Vertices of the crosshair drawn with the overlay (`vs_crosshair` in
/// `markers.wgsl`): eight bars of two triangles.
const CROSSHAIR_VERTICES: u32 = 48;

/// The overlay typeface, embedded so every machine draws the same glyphs.
pub const OVERLAY_FONT: &[u8] = epaint_default_fonts::HACK_REGULAR;

/// Time constant of the exposure adaptation, seconds.
pub const ADAPTATION_SECONDS: f64 = 0.5;

/// Exposure bias change per `+` or `-` key press, stops. The same step
/// changes a fixed exposure.
pub const EXPOSURE_STEP_STOPS: f64 = 0.5;

/// Middle grey: the luminance the exposure maps the log-average (automatic,
/// at and above [`PHOTOPIC_LUMINANCE`]; below it see [`exposure_key`]) or
/// the reference luminance (fixed) to, before the tone curve.
pub const EXPOSURE_KEY: f64 = 0.18;

/// The luminance of the reference scene a fixed exposure is relative to,
/// W m^-2 sr^-1: a scene whose log-average luminance is exactly this has
/// the automatic exposure `EXPOSURE_KEY / REFERENCE_LUMINANCE` at bias 0,
/// and a fixed exposure of `s` stops is that value times `2^s`.
pub const REFERENCE_LUMINANCE: f64 = 1.0;

/// The multiplier a fixed exposure of `stops` applies to the radiance
/// before the tone curve: `EXPOSURE_KEY * 2^stops / REFERENCE_LUMINANCE`,
/// in m^2 sr W^-1. At 0 stops a radiance of 1 W m^-2 sr^-1 lands on middle
/// grey (0.18 before the curve); each stop doubles the multiplier.
pub fn fixed_exposure(stops: f64) -> f64 {
    EXPOSURE_KEY * stops.exp2() / REFERENCE_LUMINANCE
}

/// Mean of the CIE photopic luminosity function `V` over each band of
/// [`gx_core::radiance::BAND_EDGES`] (band 0 first: 600 to 700 nm, 500 to
/// 600 nm, 400 to 500 nm), averaged by the trapezoid rule from the CIE
/// 1924 table at 10 nm steps ([`CIE_1924_PHOTOPIC`]). `shaders/exposure.wgsl`
/// holds the same values (`PHOTOPIC`).
pub const PHOTOPIC_BAND_MEANS: [f64; 3] = [0.1866761, 0.807495, 0.0737528];

/// The CIE 1924 photopic luminosity function `V` from 400 nm to 700 nm in
/// 10 nm steps, the table [`PHOTOPIC_BAND_MEANS`] is averaged from.
pub const CIE_1924_PHOTOPIC: [f64; 31] = [
    0.000396, 0.00121, 0.004, 0.0116, 0.023, 0.038, 0.06, 0.09098, 0.13902, 0.20802, 0.323, 0.503,
    0.71, 0.862, 0.954, 0.99495, 0.995, 0.952, 0.87, 0.757, 0.631, 0.503, 0.381, 0.265, 0.175,
    0.107, 0.061, 0.032, 0.017, 0.00821, 0.004102,
];

/// Lumens per watt at the peak of the photopic luminosity function.
pub const LUMENS_PER_WATT: f64 = 683.0;

/// `L_p` of `rendering.md` section 10, candela per square meter: the
/// luminance above which vision is fully photopic. At and above it the
/// automatic exposure's key is [`EXPOSURE_KEY`].
pub const PHOTOPIC_LUMINANCE: f64 = 5.0;

/// Luminance in candela per square meter of radiance per band, W m^-2
/// sr^-1 (`rendering.md` section 10): [`LUMENS_PER_WATT`] times the sum
/// of each band's radiance times its [`PHOTOPIC_BAND_MEANS`].
pub fn photopic_luminance(radiance: [f64; 3]) -> f64 {
    LUMENS_PER_WATT
        * (radiance[0] * PHOTOPIC_BAND_MEANS[0]
            + radiance[1] * PHOTOPIC_BAND_MEANS[1]
            + radiance[2] * PHOTOPIC_BAND_MEANS[2])
}

/// `K(L) = 1.03 - 2 / (2 + log10(L + 1))` (Krawczyk, Myszkowski, and
/// Seidel, 2005), `L` in candela per square meter.
pub fn key_curve(luminance: f64) -> f64 {
    1.03 - 2.0 / (2.0 + (luminance + 1.0).log10())
}

/// The key of the automatic exposure (`rendering.md` section 10) at an
/// adapted luminance `l_v`, candela per square meter: [`EXPOSURE_KEY`]
/// times `K(l_v) / K(L_p)` below [`PHOTOPIC_LUMINANCE`], and
/// [`EXPOSURE_KEY`] at and above it. `shaders/exposure.wgsl` computes the
/// same in `f32`.
pub fn exposure_key(l_v: f64) -> f64 {
    if l_v < PHOTOPIC_LUMINANCE {
        EXPOSURE_KEY * key_curve(l_v) / key_curve(PHOTOPIC_LUMINANCE)
    } else {
        EXPOSURE_KEY
    }
}

/// The exposure state of one frame as `shaders/exposure.wgsl` leaves it
/// (`State` there), read back from the GPU.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ExposureState {
    /// Adapted luminance (Rec. 709 weights on the bands), W m^-2 sr^-1;
    /// 0 until the first lit frame.
    pub adapted: f32,
    /// The multiplier applied to radiance before the tone curve.
    pub exposure: f32,
    /// Lit pixels counted (every second pixel each way).
    pub pixels: f32,
    /// The pre-exposure the frame was written with.
    pub pre: f32,
    /// Adapted photopic luminance `L_v`, candela per square meter.
    pub adapted_v: f32,
    /// The key the frame was exposed with ([`exposure_key`] of
    /// `adapted_v`; [`EXPOSURE_KEY`] for a fixed exposure).
    pub key: f32,
}

/// Bytes of the exposure state on the GPU (`State` in
/// `shaders/exposure.wgsl`).
const EXPOSURE_STATE_BYTES: u64 = 32;

/// Bytes of the part of the state the tone curve reads (`Applied`).
const EXPOSURE_APPLIED_BYTES: u64 = 16;

/// Pixels per side of one block of the luminance reduction.
const LUMINANCE_BLOCK: u32 = 16;

/// Bytes between per-draw model transforms in the dynamic uniform buffer.
const MODEL_STRIDE: u64 = 256;

/// Bytes between two sheet meshes' rhythm uniforms ([`RhythmGpu`]).
const RHYTHM_STRIDE: u64 = 2048;

/// A sheet mesh's rhythms as the vertex stage reads them (`Rhythm` in
/// `shaders/surface.wgsl`, [`crate::rhythm`]): its own and parent offset
/// grids, the frame's anchor, and the reference ellipsoid's radii; and
/// the agitation pattern's uniforms (`crate::agitation::Bands::flat`)
/// with the finest band displaced, own and the parent's, and whether the
/// pattern is on; and the offset grids of the sheet it lies on
/// (`crate::sheet_mesh::SheetMesh::rides_on`), zero when it lies on none.
/// All zero (the first entry of the buffer) for a sheet without rhythms
/// or agitation that lies on no moving sheet.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct RhythmGpu {
    own: [f32; 84],
    parent: [f32; 28],
    anchor: [f32; 4],
    radii: [f32; 4],
    agit: [f32; 4],
    bands: [[f32; 4]; 3 * crate::agitation::BANDS],
    below_own: [f32; 84],
    below_parent: [f32; 28],
}

/// Frames a mesh or volume may go undrawn before its GPU buffers are
/// dropped.
const MESH_IDLE_FRAMES: u64 = 600;

/// Bytes of mesh and tile buffers kept on the GPU beyond what the frame
/// draws: past this (or past 1.5 times what one frame draws, if more), the
/// copies drawn longest ago go first. Tile copies made for an anchor its
/// frame has moved on from are dropped at once: they are never drawn again.
const GPU_CACHE_BYTES: u64 = 512 << 20;

/// The device features the renderer uses when the adapter has them:
/// timestamp queries, for the overlay's GPU time ([`super::gpu_timer`]).
/// Nothing drawn needs an optional feature: the half float radiance target
/// blends on every device.
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::TIMESTAMP_QUERY
}

/// Which idle copies to drop: `idle` holds (last drawn, bytes, is a tile,
/// index) of everything not drawn this frame, `total` the bytes of all
/// copies, `drawn` those drawn this frame. Drops the ones drawn longest ago
/// until the total is within [`GPU_CACHE_BYTES`] or 1.5 times `drawn`,
/// whichever is more; never anything drawn this frame.
fn evictions(
    mut idle: Vec<(u64, u64, bool, usize)>,
    mut total: u64,
    drawn: u64,
) -> Vec<(bool, usize)> {
    let budget = GPU_CACHE_BYTES.max(drawn + drawn / 2);
    let mut out = Vec::new();
    if total <= budget {
        return out;
    }
    idle.sort_by_key(|e| (e.0, e.2, e.3));
    for (_, b, tile, i) in idle {
        if total <= budget {
            break;
        }
        out.push((tile, i));
        total -= b;
    }
    out
}

/// One line naming an adapter: its name, backend, and kind.
pub fn describe_adapter(adapter: &wgpu::Adapter) -> String {
    let info = adapter.get_info();
    format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type)
}

/// Picks the adapter to render with. With `wanted`, the first adapter whose
/// name contains it (case-insensitive) among those that can draw to
/// `surface`; without, the one the system considers high performance, so a
/// machine with an integrated and a discrete GPU uses the discrete one.
/// Software adapters are allowed, so headless runs work without a GPU.
#[cfg(not(target_arch = "wasm32"))]
pub async fn pick_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    wanted: Option<&str>,
) -> anyhow::Result<wgpu::Adapter> {
    if let Some(wanted) = wanted.map(str::trim).filter(|w| !w.is_empty()) {
        let needle = wanted.to_lowercase();
        let mut names = Vec::new();
        for adapter in instance.enumerate_adapters(wgpu::Backends::all()).await {
            let name = adapter.get_info().name;
            if name.to_lowercase().contains(&needle)
                && surface.is_none_or(|s| adapter.is_surface_supported(s))
            {
                return Ok(adapter);
            }
            names.push(describe_adapter(&adapter));
        }
        anyhow::bail!(
            "no graphics adapter matches {wanted:?}; available: {}",
            if names.is_empty() {
                "none".to_string()
            } else {
                names.join(", ")
            }
        );
    }
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(|e| anyhow::anyhow!("no graphics adapter: {e}"))
}

/// The present mode for a window surface: `Fifo` (one frame per display
/// refresh, so the frame rate cannot run away) when the surface offers it,
/// otherwise the first mode it lists.
pub fn present_mode(caps: &wgpu::SurfaceCapabilities) -> wgpu::PresentMode {
    if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
        wgpu::PresentMode::Fifo
    } else {
        caps.present_modes
            .first()
            .copied()
            .unwrap_or(wgpu::PresentMode::Fifo)
    }
}

/// How one frame is exposed.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Exposure {
    /// User exposure bias, stops (`+` and `-` keys). Ignored when the
    /// exposure is fixed.
    pub bias_stops: f64,
    /// A fixed exposure, stops relative to [`REFERENCE_LUMINANCE`] (see
    /// [`fixed_exposure`]); `None` adapts to the scene.
    pub fixed_stops: Option<f64>,
    /// Wall-clock seconds since the previous frame, for the adaptation; or
    /// `None` to jump straight to this frame's luminance (headless renders,
    /// so one render of one state is always the same image).
    pub adapt_seconds: Option<f64>,
}

impl Exposure {
    /// The fraction of the way, in log luminance, the adapted value moves
    /// toward this frame's: `1 - exp(-dt / 0.5 s)`, or 1 without a delta.
    pub fn alpha(&self) -> f32 {
        match self.adapt_seconds {
            None => 1.0,
            Some(dt) => (1.0 - (-dt.max(0.0) / ADAPTATION_SECONDS).exp()) as f32,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 2],
    pad: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct LightGpu {
    position: [f32; 4],
    intensity: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SurfaceGlobals {
    view_proj: [[f32; 4]; 4],
    counts: [u32; 4],
    /// x: the pre-exposure; y, z: the shares of the lights' light and of
    /// the gas's light a surface under gas takes
    /// ([`Renderer::set_surface_gas_terms`]).
    params: [f32; 4],
    lights: [LightGpu; MAX_LIGHTS],
    blockers: [BlockerGpu; MAX_BLOCKERS],
}

/// One frame's coarse matter placed for the shadow test, as
/// `shaders/surface.wgsl` reads it (`Blocker` there, [`crate::blockers`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BlockerGpu {
    origin: [f32; 4],
    ax: [f32; 4],
    ay: [f32; 4],
    az: [f32; 4],
    ball: [f32; 4],
    shape: [f32; 4],
    spacing: [f32; 4],
    at: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ModelGpu {
    columns: [[f32; 4]; 3],
    offset: [f32; 4],
    /// Camera-relative light positions for this draw's frame; `w` the
    /// share of each light's intensity it receives.
    lights: [[f32; 4]; MAX_LIGHTS],
    /// Surface tiles: morph start and end distances, meters.
    morph: [f32; 4],
    /// Per light, the bits of [`SurfaceGlobals::blockers`] its points
    /// test against.
    shade: [[u32; 4]; 2],
}

/// The order a draw's lights are taken in (`render::gas_pass::light_order`,
/// by what each delivers to the draw's offset), as the bits of the `f32`
/// in its model's `morph.w` (`shaders/surface.wgsl`, `ordered_lights`).
fn light_order_word(
    scene: &Scene,
    positions: &[[f32; 3]; MAX_LIGHTS],
    frame: u64,
    offset: [f32; 3],
) -> f32 {
    let intensities: Vec<[f32; 3]> = scene.lights.iter().map(|l| l.intensity).collect();
    f32::from_bits(super::gas_pass::light_order(
        positions,
        &intensities,
        scene.shares_of(frame),
        offset,
    ))
}

/// Per light, its camera-relative position and, in `w`, the share of its
/// intensity the draw's frame receives (`shaders/surface.wgsl`).
fn lights_with_shares(
    positions: [[f32; 3]; MAX_LIGHTS],
    shares: [f32; MAX_LIGHTS],
) -> [[f32; 4]; MAX_LIGHTS] {
    core::array::from_fn(|i| {
        let p = positions[i];
        [p[0], p[1], p[2], shares[i]]
    })
}

/// One vertex of a surface tile as the GPU reads it (`crate::tiles`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TileGpuVertex {
    /// Relative to the frame's anchor, frame axes, meters.
    position: [f32; 3],
    /// The parent level's surface at this vertex, relative to the anchor.
    target: [f32; 3],
    normal: [f32; 3],
    target_normal: [f32; 3],
    albedo: [f32; 3],
    roughness: f32,
    emission_index: u32,
}

/// One vertex of a sheet mesh as the GPU reads it (`crate::sheet_mesh`):
/// the surface tile vertex's fields for the sheet's top and material, and
/// what decides where it shows and what seeing through it needs.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SheetGpuVertex {
    /// Relative to the frame's anchor, frame axes, meters.
    position: [f32; 3],
    /// The parent's top at this vertex, relative to the anchor.
    target: [f32; 3],
    normal: [f32; 3],
    target_normal: [f32; 3],
    albedo: [f32; 3],
    /// The roughness of the mirror reflection: the top's, widened by its
    /// agitation (`crate::sheet_mesh::SheetMesh::mirror_roughness`).
    roughness: f32,
    emission_index: u32,
    /// Presence, own and the parent's, 0 to 1; thickness, own and the
    /// parent's, meters.
    presence_thickness: [f32; 4],
    /// The agitation at the vertex, packed (`crate::agitation::pack`).
    agitation: [f32; 4],
    /// Extinction per band, per meter.
    extinction: [f32; 3],
    /// Mirror reflectance at normal incidence (one attribute with the
    /// extinction).
    mirror: f32,
    /// Optical depth along the normal of the sheets above, own and the
    /// parent's, per band.
    depth_above: [[f32; 3]; 2],
    /// How much of what is below the vertex moves with the sheet this
    /// one lies on, own and the parent's
    /// (`crate::sheet_mesh::SheetMesh::rides_at`); then the mesh's place
    /// among its tile's sheets, from 1 for the lowest: the depth it is
    /// drawn at is brought toward the camera by that many steps
    /// (`SHEET_DEPTH_STEP` in `shaders/surface.wgsl`).
    rides_place: [f32; 3],
    /// Half the vector between the parent's two vertices whose mean is
    /// the target, zero at an even vertex (`crate::tiles::parent_corners`):
    /// the pattern moves the target by the mean of its moves there.
    corner_half: [f32; 3],
    /// The agitation at those two vertices, packed.
    corner_agitation: [[f32; 4]; 2],
}

/// A surface tile uploaded to the GPU for one anchor: the base and each
/// shown sheet's mesh, in layer order (`None` for a mesh that cannot show,
/// [`crate::sheet_mesh::SheetMesh::can_show`]: it has no copy), and with
/// shown sheets the base's optical depth above.
struct GpuTile {
    vertices: wgpu::Buffer,
    depth_above: Option<wgpu::Buffer>,
    sheets: Vec<Option<wgpu::Buffer>>,
    last_drawn: u64,
}

impl GpuTile {
    /// Bytes of the copy's vertex buffers.
    fn bytes(&self) -> u64 {
        self.vertices.size()
            + self.depth_above.as_ref().map_or(0, wgpu::Buffer::size)
            + self
                .sheets
                .iter()
                .flatten()
                .map(wgpu::Buffer::size)
                .sum::<u64>()
    }
}

/// What a GPU tile copy was made from: the tile, its geometry's identity,
/// and the anchor generation.
type TileCopyKey = (gx_core::key::SurfaceKey, usize, u64);

/// One vertex of a surface mesh as the GPU reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SurfaceGpuVertex {
    /// Relative to the cell origin, frame axes, meters.
    position: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
    roughness: f32,
    emission_index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VolumeGlobals {
    view_proj: [[f32; 4]; 4],
    forward: [f32; 4],
    /// x: the pre-exposure.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VolumeGpu {
    columns: [[f32; 4]; 3],
    offset: [f32; 4],
    box_min: [f32; 4],
    box_max: [f32; 4],
    /// xyz: the cell's origin minus its frame's depth-0 cell's origin.
    light_at: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SpriteInstance {
    center: [f32; 3],
    size_px: f32,
    radiance: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ExposureParams {
    /// The bias, or the fixed exposure in stops when `fixed` is 1.
    stops: f32,
    alpha: f32,
    partial_count: u32,
    fixed: u32,
    /// The pre-exposure the radiance target was written with.
    pre: f32,
    pad: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MarkerInstance {
    center: [f32; 3],
    size_px: f32,
    color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct LineGpuVertex {
    position: [f32; 3],
    color: [f32; 4],
}

/// A mesh uploaded to the GPU.
struct GpuMesh {
    vertices: wgpu::Buffer,
    vertex_count: u32,
    indices: wgpu::Buffer,
    index_count: u32,
    /// Pairs of indices, the three edges of every triangle, for
    /// [`MeshMode::Edges`].
    edges: wgpu::Buffer,
    edge_count: u32,
    last_drawn: u64,
}

/// A volume uploaded to the GPU: its two 3D textures and its uniform.
struct GpuVolume {
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    last_drawn: u64,
}

/// What the last frame drew.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    /// Meshes drawn.
    pub meshes: usize,
    /// Triangles drawn.
    pub triangles: usize,
    /// Point lights in use.
    pub lights: usize,
    /// Volumes drawn.
    pub volumes: usize,
    /// Point sprites drawn.
    pub sprites: usize,
    /// Surface tile bases and sheet meshes left out because a sheet above
    /// them hides them over the whole tile (`rendering.md` section 7 item
    /// 11).
    pub hidden_below: usize,
    /// Frames whose gas was drawn ([`super::gas_pass`]).
    pub gas: usize,
    /// Light grids the gas pass has made since the renderer was built
    /// ([`super::gas_pass`]: one only when a grid is not up to date).
    pub gas_grids: u64,
    /// Surface lookups the gas pass has made since the renderer was built
    /// ([`super::gas_pass`], "Surfaces under gas": one only when a frame's
    /// optical depth table or clearance map is made new).
    pub gas_lookups: u64,
    /// Share textures of the lights scattered by volumes made since the
    /// renderer was built ([`super::volume_light`]: one only when a frame's
    /// shares are not up to date).
    pub volume_shares: u64,
    /// The count of this frame's gas work: its lattice, the step samples
    /// run, and the reads of one step sample ([`super::gas_pass::GasWork`]).
    pub gas_work: super::gas_pass::GasWork,
}

/// The size-dependent targets: depth, the float radiance target, and the
/// bind groups that read it.
struct Targets {
    depth: wgpu::TextureView,
    radiance_texture: wgpu::Texture,
    radiance: wgpu::TextureView,
    partial_count: u32,
    groups: (u32, u32),
    exposure_bind: wgpu::BindGroup,
    tonemap_bind: wgpu::BindGroup,
}

/// The targets of a render scale below 1 ([`Renderer::set_render_scale`]):
/// the picture at the render size, in the output's format, and what the
/// pass that stretches it over the output needs.
struct Upscale {
    picture: wgpu::TextureView,
    bind: wgpu::BindGroup,
    /// A depth buffer of the output's size: the overlay's pipelines are
    /// built for a pass with one.
    depth: wgpu::TextureView,
}

/// The least render scale ([`Renderer::set_render_scale`]).
pub const RENDER_SCALE_MIN: f64 = 0.25;

/// The size matter is drawn at for an output of `out` pixels at render
/// scale `scale`: each side scaled and rounded, at least 1.
pub fn render_size(out: (u32, u32), scale: f64) -> (u32, u32) {
    let side = |n: u32| ((f64::from(n) * scale).round() as u32).clamp(1, n.max(1));
    (side(out.0), side(out.1))
}

/// The pipelines and buffers of the frame.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The size matter is drawn at: the output's unless the render scale
    /// is below 1.
    width: u32,
    height: u32,
    /// The output's size, pixels.
    out: (u32, u32),
    /// The output's format.
    format: wgpu::TextureFormat,
    render_scale: f64,
    upscale_layout: wgpu::BindGroupLayout,
    upscale_pipeline: wgpu::RenderPipeline,
    upscale_sampler: wgpu::Sampler,
    upscale: Option<Upscale>,
    frame: u64,
    globals: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    marker_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    crosshair_pipeline: wgpu::RenderPipeline,
    markers: GrowBuffer,
    lines: GrowBuffer,
    surface_pipeline: wgpu::RenderPipeline,
    vertex_pipeline: wgpu::RenderPipeline,
    edge_pipeline: wgpu::RenderPipeline,
    surface_globals: wgpu::Buffer,
    surface_layout: wgpu::BindGroupLayout,
    surface_bind: wgpu::BindGroup,
    /// The frames' coarse matter one after another ([`crate::blockers`]),
    /// at least 16 bytes.
    blocker_data: wgpu::Buffer,
    /// What [`Gpu::blocker_data`] holds: each frame's matter (the
    /// allocation) and its first value.
    blocker_held: Vec<(usize, u32)>,
    model_layout: wgpu::BindGroupLayout,
    models: wgpu::Buffer,
    model_bind: wgpu::BindGroup,
    /// The sheet meshes' rhythms ([`RhythmGpu`]), one per drawn sheet
    /// with rhythms after a zero entry, at dynamic offsets.
    rhythm_layout: wgpu::BindGroupLayout,
    rhythms: wgpu::Buffer,
    rhythm_bind: wgpu::BindGroup,
    emission: EmissionTable,
    emission_texture: wgpu::Texture,
    emission_uploaded: usize,
    meshes: BTreeMap<CellKey, GpuMesh>,
    tile_pipeline: wgpu::RenderPipeline,
    /// Tile bases under shown sheets: lit with the light through them.
    tile_below_pipeline: wgpu::RenderPipeline,
    /// Sheet meshes (`crate::sheet_mesh`), first draw: what is below
    /// multiplied by `(1 - F) T(s_v)`.
    sheet_through_pipeline: wgpu::RenderPipeline,
    /// Sheet meshes, second draw: the sheet's own terms added.
    sheet_pipeline: wgpu::RenderPipeline,
    /// [`Self::sheet_through_pipeline`] for a mesh whose top the
    /// agitation pattern moves (`vs_sheet_agitated`).
    agitated_through_pipeline: wgpu::RenderPipeline,
    /// [`Self::sheet_pipeline`] for a mesh whose top the agitation
    /// pattern moves.
    agitated_pipeline: wgpu::RenderPipeline,
    /// Sheet meshes seen from beneath, depth only, while the camera is
    /// inside the sheet (`crate::inside`).
    beneath_pipeline: wgpu::RenderPipeline,
    /// [`Self::beneath_pipeline`] for a mesh whose top the agitation
    /// pattern moves.
    agitated_beneath_pipeline: wgpu::RenderPipeline,
    /// Every shown sheet above the camera's own seen from beneath while
    /// the camera is inside a sheet (`crate::inside`): what is beyond it
    /// times `T(s_v)`, then its matter added.
    overhead_pipelines: [wgpu::RenderPipeline; 2],
    /// [`Self::overhead_pipelines`] for a mesh whose top the agitation
    /// pattern moves.
    agitated_overhead_pipelines: [wgpu::RenderPipeline; 2],
    /// The full-screen pass inside a sheet (`shaders/inside.wgsl`): its
    /// bind group layout, what is drawn times `T(s)`, the sheet's matter
    /// added, and its uniform ([`InsideGpu`]).
    inside_layout: wgpu::BindGroupLayout,
    inside_through_pipeline: wgpu::RenderPipeline,
    inside_pipeline: wgpu::RenderPipeline,
    inside_uniform: wgpu::Buffer,
    /// The depth of the sheet's top seen from beneath: made the first
    /// time the camera is inside a sheet at this size, dropped on resize.
    beneath_depth: Option<wgpu::TextureView>,
    tile_indices: wgpu::Buffer,
    tile_index_count: u32,
    tiles: std::collections::HashMap<TileCopyKey, GpuTile>,
    volume_pipeline: wgpu::RenderPipeline,
    volume_globals: wgpu::Buffer,
    volume_globals_layout: wgpu::BindGroupLayout,
    volume_layout: wgpu::BindGroupLayout,
    cube: wgpu::Buffer,
    volumes: BTreeMap<CellKey, GpuVolume>,
    /// The shares of the lights each frame's cells scatter
    /// ([`super::volume_light`]).
    volume_light: super::volume_light::VolumeLightPass,
    sprite_pipeline: wgpu::RenderPipeline,
    sprites: GrowBuffer,
    exposure_layout: wgpu::BindGroupLayout,
    partial_pipeline: wgpu::ComputePipeline,
    adapt_pipeline: wgpu::ComputePipeline,
    exposure_state: wgpu::Buffer,
    exposure_params: wgpu::Buffer,
    exposure_applied: wgpu::Buffer,
    tonemap_layout: wgpu::BindGroupLayout,
    tonemap_pipeline: wgpu::RenderPipeline,
    targets: Targets,
    stats: FrameStats,
    brush: TextBrush<FontRef<'static>>,
    /// The pre-exposure of the next frame (module docs).
    pre: f32,
    /// The pre-exposure the last frame was written with.
    pre_used: f32,
    /// Where the exposure state is read back, without waiting.
    exposure_readback: wgpu::Buffer,
    /// The state read back, once the map has finished; `None` while a map
    /// is in flight or none was started.
    readback_result: std::sync::Arc<std::sync::Mutex<Option<ExposureState>>>,
    readback_in_flight: bool,
    /// The last exposure state read back.
    last_exposure: Option<ExposureState>,
    /// Per-frame GPU time ([`super::gpu_timer`]).
    gpu_timer: super::gpu_timer::GpuTimer,
    /// Gas tiles drawn ([`super::gas_pass`]).
    gas: super::gas_pass::GasPass,
    /// Test hooks ([`Renderer::set_surface_gas_terms`],
    /// [`Renderer::set_gas_drawn`]): the shares of a light's light and of
    /// the gas's light a surface under gas takes, and whether the gas
    /// itself is drawn.
    surface_gas_terms: [f32; 2],
    gas_drawn: bool,
    /// Per-frame CPU time of [`Renderer::render`], milliseconds.
    record_times: crate::clock::StepTimes,
}

/// How long the latest frames took to draw, for the overlay.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FrameTimes {
    /// 95th percentile of the GPU time per frame, milliseconds, or `None`
    /// before the first read.
    pub gpu_p95_ms: Option<f64>,
    /// Whether the device can time the GPU at all (timestamp queries).
    pub gpu_timed: bool,
    /// 95th percentile of the CPU time [`Renderer::render`] takes to
    /// upload and record a frame, milliseconds, or `None` before the first.
    pub record_p95_ms: Option<f64>,
    /// 95th percentile of a whole tick on the frame thread (input, the
    /// simulation, the matter step, the scene), milliseconds, or `None`
    /// where not measured.
    pub tick_p95_ms: Option<f64>,
    /// 95th percentile of a drawn frame's wait for the display (taking the
    /// surface texture and presenting it), milliseconds, or `None` where
    /// not measured.
    pub display_wait_p95_ms: Option<f64>,
}

/// A vertex buffer that grows to fit what is written to it.
struct GrowBuffer {
    buffer: wgpu::Buffer,
    label: &'static str,
    len: u32,
}

impl GrowBuffer {
    fn new(device: &wgpu::Device, label: &'static str) -> GrowBuffer {
        GrowBuffer {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            label,
            len: 0,
        }
    }

    fn write<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, items: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        if bytes.len() as u64 > self.buffer.size() {
            self.buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(self.label),
                contents: bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
        } else if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        self.len = items.len() as u32;
    }
}

fn texture_2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// The bits of the blockers each light's points of `frame` test against,
/// four lights to a vector ([`ModelGpu::shade`]).
fn shade_masks(shade: &SceneShade, frame: u64) -> [[u32; 4]; 2] {
    let mut out = [[0; 4]; 2];
    if let Some(f) = shade.frames.get(&frame) {
        for (i, m) in f.masks.iter().enumerate() {
            out[i / 4][i % 4] = *m;
        }
    }
    out
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn float_texture_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn emission_texture(device: &wgpu::Device, rows: u32) -> wgpu::Texture {
    texture_2d(
        device,
        "emission table",
        EMISSION_TABLE_WIDTH,
        rows.max(1),
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    )
}

impl Renderer {
    /// Builds the pipelines for color targets of `format` at the given size.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Renderer {
        let (width, height) = (width.max(1), height.max(1));
        let shader = device.create_shader_module(wgpu::include_wgsl!("markers.wgsl"));
        let surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SURFACE_WGSL.into()),
        });
        let exposure_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/exposure.wgsl"));
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                false,
            )],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("markers"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let depth_test = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let no_depth = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let pipeline = |label: &str,
                        vs: &str,
                        fs: &str,
                        buffer: wgpu::VertexBufferLayout<'_>,
                        topology: wgpu::PrimitiveTopology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[Some(buffer)],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(depth_test.clone()),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                cache: None,
                multiview_mask: None,
            })
        };
        let marker_pipeline = pipeline(
            "markers",
            "vs_marker",
            "fs_marker",
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<MarkerInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4],
            },
            wgpu::PrimitiveTopology::TriangleList,
        );
        let line_pipeline = pipeline(
            "lines",
            "vs_line",
            "fs_line",
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<LineGpuVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4],
            },
            wgpu::PrimitiveTopology::LineList,
        );
        let crosshair_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crosshair"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_crosshair"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(no_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_crosshair"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });

        // Surfaces.
        let surface_globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface globals"),
            size: std::mem::size_of::<SurfaceGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surface globals"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    false,
                ),
                float_texture_entry(1, wgpu::ShaderStages::VERTEX),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // The surface lookup of the frames with gas
                // (`render::gas_pass`, "Surfaces under gas").
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model"),
            entries: &[uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                true,
            )],
        });
        let emission_tex = emission_texture(device, 1);
        let blocker_data = Self::blocker_buffer(device, &[0.0; 4]);
        let gas = super::gas_pass::GasPass::new(device);
        let surface_bind = Self::surface_bind_group(
            device,
            &surface_layout,
            &surface_globals,
            &emission_tex,
            &blocker_data,
            &gas,
        );
        let models = Self::model_buffer(device, 64);
        let model_bind = Self::model_bind_group(device, &model_layout, &models);
        let surface_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surfaces"),
                bind_group_layouts: &[Some(&surface_layout), Some(&model_layout)],
                immediate_size: 0,
            });
        let rhythm_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rhythm"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX, true)],
        });
        let rhythms = Self::rhythm_buffer(device, 1);
        let rhythm_bind = Self::rhythm_bind_group(device, &rhythm_layout, &rhythms);
        let sheet_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sheets"),
                bind_group_layouts: &[
                    Some(&surface_layout),
                    Some(&model_layout),
                    Some(&rhythm_layout),
                ],
                immediate_size: 0,
            });
        let surface_like =
            |label: &str, fs: &str, topology: wgpu::PrimitiveTopology, cull: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&surface_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &surface_shader,
                        entry_point: Some("vs_surface"),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<SurfaceGpuVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![
                                0 => Float32x3,
                                1 => Float32x3,
                                2 => Float32x3,
                                3 => Float32,
                                4 => Uint32
                            ],
                        })],
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: cull,
                        ..Default::default()
                    },
                    depth_stencil: Some(depth_test.clone()),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &surface_shader,
                        entry_point: Some(fs),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: RADIANCE_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    cache: None,
                    multiview_mask: None,
                })
            };
        let surface_pipeline = surface_like(
            "surfaces",
            "fs_surface",
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::Face::Back),
        );
        // Surface tiles (`crate::tiles`): their own vertex layout and
        // vertex stage (the morph), the surfaces' lighting.
        let tile_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("surface tiles"),
            layout: Some(&surface_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &surface_shader,
                entry_point: Some("vs_tile"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TileGpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x3,
                        2 => Float32x3,
                        3 => Float32x3,
                        4 => Float32x3,
                        5 => Float32,
                        6 => Uint32
                    ],
                })],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_test.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &surface_shader,
                entry_point: Some("fs_surface"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RADIANCE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });
        // Tile bases under shown sheets: the tile layout and a second
        // buffer with the optical depth above, lit through the sheets.
        let tile_attributes = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x3,
            3 => Float32x3,
            4 => Float32x3,
            5 => Float32,
            6 => Uint32
        ];
        let tile_below_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("surface tiles under sheets"),
            layout: Some(&surface_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &surface_shader,
                entry_point: Some("vs_tile_below"),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TileGpuVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &tile_attributes,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[[f32; 3]; 2]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            7 => Float32x3,
                            8 => Float32x3
                        ],
                    }),
                ],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_test.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &surface_shader,
                entry_point: Some("fs_tile_below"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RADIANCE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });
        // Sheet meshes (`crate::sheet_mesh`): the tile layout with
        // presence, thickness, extinction, optical depth above, and mirror
        // reflectance; depth tested and written, drawn after the bases,
        // twice each: what is in the target multiplied by the fragment
        // (`fs_sheet_through`), then the fragment added (`fs_sheet`). The
        // alpha that marks a covered pixel is kept, then set to 1. Plain
        // blending, which every build has.
        // A mesh whose top the agitation pattern moves is drawn by the
        // same pipelines with `vs_sheet_agitated` (`crate::agitation`),
        // so no other mesh runs the pattern.
        // `blend` `None`: depth only, the top seen from beneath
        // (`fs_sheet_beneath`, `crate::inside`). `beneath`: front faces
        // culled, the top seen from beneath (that and the sheets overhead,
        // `fs_sheet_overhead_through` and `fs_sheet_overhead`).
        let sheet_like =
            |label: &str, vs: &str, fs: &str, blend: Option<wgpu::BlendState>, beneath: bool| {
                let color = blend.map(|blend| wgpu::ColorTargetState {
                    format: RADIANCE_FORMAT,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                });
                let targets: &[Option<wgpu::ColorTargetState>] = if color.is_some() {
                    std::slice::from_ref(&color)
                } else {
                    &[]
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&sheet_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &surface_shader,
                        entry_point: Some(vs),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<SheetGpuVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![
                                0 => Float32x3,
                                1 => Float32x3,
                                2 => Float32x3,
                                3 => Float32x3,
                                4 => Float32x3,
                                5 => Float32,
                                6 => Uint32,
                                7 => Float32x4,
                                8 => Float32x4,
                                9 => Float32x4,
                                10 => Float32x3,
                                11 => Float32x3,
                                12 => Float32x3,
                                13 => Float32x3,
                                14 => Float32x4,
                                15 => Float32x4
                            ],
                        })],
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(if beneath {
                            wgpu::Face::Front
                        } else {
                            wgpu::Face::Back
                        }),
                        ..Default::default()
                    },
                    depth_stencil: Some(depth_test.clone()),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &surface_shader,
                        entry_point: Some(fs),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    cache: None,
                    multiview_mask: None,
                })
            };
        let through = |label: &str, vs: &str| {
            sheet_like(label, vs, "fs_sheet_through", Some(MULTIPLY_BLEND), false)
        };
        let own_terms =
            |label: &str, vs: &str| sheet_like(label, vs, "fs_sheet", Some(ADD_BLEND), false);
        let sheet_through_pipeline = through("sheets: what is below", "vs_sheet");
        let sheet_pipeline = own_terms("sheets: own terms", "vs_sheet");
        let agitated_through_pipeline =
            through("agitated sheets: what is below", "vs_sheet_agitated");
        let agitated_pipeline = own_terms("agitated sheets: own terms", "vs_sheet_agitated");
        let beneath_pipeline = sheet_like(
            "sheets: top from beneath",
            "vs_sheet",
            "fs_sheet_beneath",
            None,
            true,
        );
        let agitated_beneath_pipeline = sheet_like(
            "agitated sheets: top from beneath",
            "vs_sheet_agitated",
            "fs_sheet_beneath",
            None,
            true,
        );
        // The sheets above the camera's own seen from beneath while the
        // camera is inside a sheet (`crate::inside`): what is beyond, then
        // their matter, with and without the agitation pattern.
        let overhead = |label: &str, vs: &str| {
            [
                ("fs_sheet_overhead_through", MULTIPLY_BLEND),
                ("fs_sheet_overhead", ADD_BLEND),
            ]
            .map(|(fs, blend)| sheet_like(label, vs, fs, Some(blend), true))
        };
        let overhead_pipelines = overhead("sheets overhead", "vs_sheet");
        let agitated_overhead_pipelines = overhead("agitated sheets overhead", "vs_sheet_agitated");
        // The view from inside a sheet (`crate::inside`): a full-screen
        // pass reading both depths, drawn twice (what is drawn times
        // `T(s)`, then the sheet's matter added).
        let inside_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/inside.wgsl"));
        let inside_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inside a sheet"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT, false),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
                texture_entry(
                    2,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });
        let inside_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inside a sheet"),
                bind_group_layouts: &[Some(&inside_layout)],
                immediate_size: 0,
            });
        let inside_like = |label: &str, fs: &str, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&inside_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &inside_shader,
                    entry_point: Some("vs_inside"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &inside_shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: RADIANCE_FORMAT,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                cache: None,
                multiview_mask: None,
            })
        };
        let inside_through_pipeline =
            inside_like("inside: what is drawn", "fs_inside_through", MULTIPLY_BLEND);
        let inside_pipeline = inside_like("inside: the sheet's matter", "fs_inside", ADD_BLEND);
        let inside_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inside a sheet"),
            size: std::mem::size_of::<InsideGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_index_list = crate::tiles::TileGeometry::indices();
        let tile_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("surface tile indices"),
            contents: bytemuck::cast_slice(&tile_index_list),
            usage: wgpu::BufferUsages::INDEX,
        });
        // Debug drawing of the same meshes (`MeshMode`): their vertices as
        // points and their triangle edges as lines, unlit.
        let vertex_pipeline = surface_like(
            "mesh vertices",
            "fs_mesh_debug",
            wgpu::PrimitiveTopology::PointList,
            None,
        );
        let edge_pipeline = surface_like(
            "mesh edges",
            "fs_mesh_debug",
            wgpu::PrimitiveTopology::LineList,
            None,
        );

        // Volumes and sprites, blended into the radiance target when the
        // device can blend 32-bit floats.
        let blendable = true;
        let over = blendable.then_some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        });
        let additive = blendable.then_some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        });
        let volume_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/volume.wgsl"));
        let volume_light = super::volume_light::VolumeLightPass::new(device);
        let volume_globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volume globals"),
            size: std::mem::size_of::<VolumeGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let volume_globals_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volume globals"),
                entries: &[
                    uniform_entry(
                        0,
                        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        false,
                    ),
                    float_texture_entry(1, wgpu::ShaderStages::FRAGMENT),
                    texture_entry(
                        2,
                        wgpu::TextureSampleType::Depth,
                        wgpu::TextureViewDimension::D2,
                    ),
                ],
            });
        let volume_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    false,
                ),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D3,
                ),
                texture_entry(
                    2,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D3,
                ),
            ],
        });
        let volume_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volumes"),
                bind_group_layouts: &[
                    Some(&volume_globals_layout),
                    Some(&volume_layout),
                    Some(&volume_light.frame_layout),
                ],
                immediate_size: 0,
            });
        let volume_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volumes"),
            layout: Some(&volume_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &volume_shader,
                entry_point: Some("vs_volume"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // Back faces only: one fragment per covered pixel.
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &volume_shader,
                entry_point: Some("fs_volume"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RADIANCE_FORMAT,
                    blend: over,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });
        let cube = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("volume box"),
            contents: bytemuck::cast_slice(&CUBE_TRIANGLES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sprite_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/sprite.wgsl"));
        let sprite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sprites"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sprite_shader,
                entry_point: Some("vs_sprite"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x4],
                })],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sprite_shader,
                entry_point: Some("fs_sprite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RADIANCE_FORMAT,
                    blend: additive,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });

        // Exposure.
        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure"),
            entries: &[
                float_texture_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1),
                storage_entry(2),
                uniform_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let exposure_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("exposure"),
                bind_group_layouts: &[Some(&exposure_layout)],
                immediate_size: 0,
            });
        let compute = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&exposure_pipeline_layout),
                module: &exposure_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let partial_pipeline = compute("log luminance", "cs_partial");
        let adapt_pipeline = compute("adaptation", "cs_adapt");
        let exposure_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure state"),
            size: EXPOSURE_STATE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let exposure_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure params"),
            size: std::mem::size_of::<ExposureParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let exposure_applied = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure applied"),
            size: EXPOSURE_APPLIED_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone curve"),
            entries: &[
                float_texture_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(4, wgpu::ShaderStages::FRAGMENT, false),
            ],
        });
        let tonemap_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tone curve"),
                bind_group_layouts: &[Some(&tonemap_layout)],
                immediate_size: 0,
            });
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tone curve"),
            layout: Some(&tonemap_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &exposure_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(no_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &exposure_shader,
                entry_point: Some("fs_tonemap"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });

        let upscale_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/upscale.wgsl"));
        let upscale_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("upscale"),
            entries: &[
                texture_entry(
                    0,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let upscale_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("upscale"),
                bind_group_layouts: &[Some(&upscale_layout)],
                immediate_size: 0,
            });
        let upscale_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("upscale"),
            layout: Some(&upscale_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &upscale_shader,
                entry_point: Some("vs_upscale"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(no_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &upscale_shader,
                entry_point: Some("fs_upscale"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            cache: None,
            multiview_mask: None,
        });
        let upscale_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("upscale"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // The text shares the display pass and its depth buffer, drawn last,
        // on top of everything, without touching depth.
        let brush = BrushBuilder::using_font_bytes(OVERLAY_FONT)
            .expect("the embedded overlay font parses")
            .with_depth_stencil(Some(no_depth))
            .build(device, width, height, format);
        let targets = Self::targets(
            device,
            width,
            height,
            &exposure_layout,
            &tonemap_layout,
            &exposure_state,
            &exposure_params,
            &exposure_applied,
        );
        Renderer {
            device: device.clone(),
            queue: queue.clone(),
            width,
            height,
            out: (width, height),
            format,
            render_scale: 1.0,
            upscale_layout,
            upscale_pipeline,
            upscale_sampler,
            upscale: None,
            frame: 0,
            globals,
            bind_group,
            marker_pipeline,
            line_pipeline,
            crosshair_pipeline,
            markers: GrowBuffer::new(device, "markers"),
            lines: GrowBuffer::new(device, "lines"),
            surface_pipeline,
            vertex_pipeline,
            edge_pipeline,
            surface_globals,
            surface_layout,
            surface_bind,
            blocker_data,
            blocker_held: Vec::new(),
            model_layout,
            models,
            model_bind,
            rhythm_layout,
            rhythms,
            rhythm_bind,
            emission: EmissionTable::new(),
            emission_texture: emission_tex,
            emission_uploaded: 0,
            meshes: BTreeMap::new(),
            tile_pipeline,
            tile_below_pipeline,
            sheet_through_pipeline,
            sheet_pipeline,
            agitated_through_pipeline,
            agitated_pipeline,
            beneath_pipeline,
            agitated_beneath_pipeline,
            overhead_pipelines,
            agitated_overhead_pipelines,
            inside_layout,
            inside_through_pipeline,
            inside_pipeline,
            inside_uniform,
            beneath_depth: None,
            tile_indices,
            tile_index_count: tile_index_list.len() as u32,
            tiles: std::collections::HashMap::new(),
            volume_pipeline,
            volume_globals,
            volume_globals_layout,
            volume_layout,
            cube,
            volumes: BTreeMap::new(),
            volume_light,
            sprite_pipeline,
            sprites: GrowBuffer::new(device, "sprites"),
            exposure_layout,
            partial_pipeline,
            adapt_pipeline,
            exposure_state,
            exposure_params,
            exposure_applied,
            tonemap_layout,
            tonemap_pipeline,
            targets,
            stats: FrameStats::default(),
            brush,
            pre: 1.0,
            pre_used: 1.0,
            exposure_readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("exposure readback"),
                size: EXPOSURE_STATE_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            readback_result: std::sync::Arc::new(std::sync::Mutex::new(None)),
            readback_in_flight: false,
            last_exposure: None,
            gpu_timer: super::gpu_timer::GpuTimer::new(device, queue),
            gas,
            surface_gas_terms: [1.0, 1.0],
            gas_drawn: true,
            record_times: crate::clock::StepTimes::new(),
        }
    }

    fn surface_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        globals: &wgpu::Buffer,
        emission: &wgpu::Texture,
        blockers: &wgpu::Buffer,
        gas: &super::gas_pass::GasPass,
    ) -> wgpu::BindGroup {
        let view = emission.create_view(&wgpu::TextureViewDescriptor::default());
        let lookup = gas.surface_texture_view();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("surface globals"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: blockers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gas.surface_light().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&lookup),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(gas.lookup_sampler()),
                },
            ],
        })
    }

    /// Makes the surface pass's bind group again from what it reads now.
    fn rebind_surface(&mut self) {
        self.surface_bind = Self::surface_bind_group(
            &self.device,
            &self.surface_layout,
            &self.surface_globals,
            &self.emission_texture,
            &self.blocker_data,
            &self.gas,
        );
    }

    /// A storage buffer holding `values`.
    fn blocker_buffer(device: &wgpu::Device, values: &[f32]) -> wgpu::Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blockers"),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    /// Puts the coarse matter of `shade`'s blockers in the storage buffer
    /// when it is not what the buffer holds, and returns the blockers as
    /// the shader reads them.
    fn sync_blockers(&mut self, shade: &SceneShade) -> [BlockerGpu; MAX_BLOCKERS] {
        let mut held = Vec::with_capacity(shade.blockers.len());
        let mut first = 0u32;
        for b in &shade.blockers {
            held.push((std::sync::Arc::as_ptr(&b.matter) as usize, first));
            first += b.matter.data.len() as u32;
        }
        if held != self.blocker_held {
            let mut values = Vec::with_capacity(first as usize + 4);
            for b in &shade.blockers {
                values.extend_from_slice(&b.matter.data);
            }
            values.resize(values.len().max(4), 0.0);
            self.blocker_data = Self::blocker_buffer(&self.device, &values);
            self.rebind_surface();
            self.blocker_held = held.clone();
        }
        let mut out = [BlockerGpu::zeroed(); MAX_BLOCKERS];
        for ((slot, b), (_, first)) in out.iter_mut().zip(&shade.blockers).zip(&held) {
            let r = b.rotation;
            let (center, radius) = b.ball();
            let f = |v: f64| v as f32;
            let (kind, shape, skip, per_edge) = match &b.matter.shape {
                CoarseShape::Tops {
                    radius_xy,
                    radius_z,
                    ..
                } => (1.0, [f(*radius_xy), f(*radius_z), 0.0, 0.0], 0.0, 0),
                CoarseShape::Cell {
                    origin, edge, n, ..
                } => {
                    let step = edge / *n as f64;
                    (
                        2.0,
                        [f(origin[0]), f(origin[1]), f(origin[2]), f(0.5 * step)],
                        f(step),
                        2 * *n as u32 + 3,
                    )
                }
            };
            *slot = BlockerGpu {
                origin: [f(b.origin[0]), f(b.origin[1]), f(b.origin[2]), kind],
                ax: [f(r[0][0]), f(r[0][1]), f(r[0][2]), 0.0],
                ay: [f(r[1][0]), f(r[1][1]), f(r[1][2]), 0.0],
                az: [f(r[2][0]), f(r[2][1]), f(r[2][2]), 0.0],
                ball: [f(center[0]), f(center[1]), f(center[2]), f(radius)],
                shape,
                spacing: [f(b.matter.spacing()), skip, f(b.matter.resolution()), 0.0],
                at: [*first, per_edge, 0, 0],
            };
        }
        out
    }

    fn model_buffer(device: &wgpu::Device, draws: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("models"),
            size: draws.max(1) * MODEL_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn rhythm_buffer(device: &wgpu::Device, entries: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rhythms"),
            size: entries.max(1) * RHYTHM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn rhythm_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        rhythms: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rhythm"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: rhythms,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<RhythmGpu>() as u64),
                }),
            }],
        })
    }

    fn model_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        models: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: models,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<ModelGpu>() as u64),
                }),
            }],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        exposure_layout: &wgpu::BindGroupLayout,
        tonemap_layout: &wgpu::BindGroupLayout,
        state: &wgpu::Buffer,
        params: &wgpu::Buffer,
        applied: &wgpu::Buffer,
    ) -> Targets {
        let depth = texture_2d(
            device,
            "depth",
            width,
            height,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&wgpu::TextureViewDescriptor::default());
        let radiance_texture = texture_2d(
            device,
            "radiance",
            width,
            height,
            RADIANCE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                // The gas pass writes the pixels that march their own
                // line (`super::gas_pass`).
                | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let radiance = radiance_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // The exposure pass reads every second pixel each way.
        let groups = (
            width.div_ceil(2 * LUMINANCE_BLOCK),
            height.div_ceil(2 * LUMINANCE_BLOCK),
        );
        let partial_count = groups.0 * groups.1;
        let partials = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("luminance partials"),
            size: u64::from(partial_count) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let exposure_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure"),
            layout: exposure_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: partials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let tonemap_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tone curve"),
            layout: tonemap_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: applied.as_entire_binding(),
                },
            ],
        });
        Targets {
            depth,
            radiance_texture,
            radiance,
            partial_count,
            groups,
            exposure_bind,
            tonemap_bind,
        }
    }

    /// The output's size in pixels.
    pub fn size(&self) -> (u32, u32) {
        self.out
    }

    /// The size matter is drawn at, pixels: the output's unless the
    /// render scale is below 1.
    pub fn render_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The render scale ([`Renderer::set_render_scale`]).
    pub fn render_scale(&self) -> f64 {
        self.render_scale
    }

    /// For the tests: whether a surface under gas takes a light's light
    /// through the gas (`light`) and the gas's own light (`gas`)
    /// (`rendering.md` section 9 item 4), so each can be judged alone. A
    /// surface under no gas is not affected. Both are on by default.
    pub fn set_surface_gas_terms(&mut self, light: bool, gas: bool) {
        self.surface_gas_terms = [f32::from(u8::from(light)), f32::from(u8::from(gas))];
    }

    /// For the tests: the list of pixels the gas pass's last frame marched
    /// along their own lines ([`super::gas_pass::GasPass::marching_list`]).
    pub fn gas_marching_list(&self) -> Option<&wgpu::Buffer> {
        self.gas.marching_list()
    }

    /// For a measurement only, not for drawing: the gas pass's lattice cell
    /// times `scale` ([`super::gas_pass::GasPass::lattice_scale`]).
    pub fn set_lattice_scale(&mut self, scale: f64) {
        self.gas.lattice_scale = scale;
    }

    /// For the tests: frame `frame`'s table of light scattered more than
    /// once, once complete ([`super::gas_pass::GasPass::more_table`]).
    pub fn more_table(&self, frame: u64) -> Option<&wgpu::Texture> {
        self.gas.more_table(frame)
    }

    /// For the tests: whether light scattered more than once (`M`,
    /// `rendering.md` section 9 items 1 and 6) is drawn, so a picture can be
    /// judged against single scattering alone. On by default.
    pub fn set_more(&mut self, on: bool) {
        self.gas.more_on = on;
    }

    /// For the tests: whether the gas itself is drawn. Its lookups are made
    /// and the surfaces under it lit as always; off, a picture shows the
    /// surfaces as they are lit under the gas with nothing in front, the
    /// `L_behind` of `rendering.md` section 9 item 1. On by default.
    pub fn set_gas_drawn(&mut self, drawn: bool) {
        self.gas_drawn = drawn;
    }

    /// Sets the render scale, [`RENDER_SCALE_MIN`] to 1: matter is drawn
    /// at this fraction of the output's width and height and the picture
    /// stretched over the output, so the GPU shades `scale^2` of the
    /// pixels. The crosshair and the overlay text are still drawn at the
    /// output's size. At 1 the frame is drawn straight to the output, as
    /// without a scale.
    pub fn set_render_scale(&mut self, scale: f64) {
        let scale = if scale.is_finite() {
            scale.clamp(RENDER_SCALE_MIN, 1.0)
        } else {
            1.0
        };
        if scale != self.render_scale {
            self.render_scale = scale;
            self.size_targets(self.out, true);
        }
    }

    /// Builds the targets for an output of `out` pixels at the render
    /// scale: those of the render size when it changed (or `force`), and
    /// those of the upscale when the render size is not the output's.
    fn size_targets(&mut self, out: (u32, u32), force: bool) {
        let render = render_size(out, self.render_scale);
        if force || render != (self.width, self.height) {
            (self.width, self.height) = render;
            self.targets = Self::targets(
                &self.device,
                render.0,
                render.1,
                &self.exposure_layout,
                &self.tonemap_layout,
                &self.exposure_state,
                &self.exposure_params,
                &self.exposure_applied,
            );
            self.beneath_depth = None;
        }
        self.out = out;
        self.upscale = (render != out).then(|| {
            let picture = texture_2d(
                &self.device,
                "picture at the render scale",
                render.0,
                render.1,
                self.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("upscale"),
                layout: &self.upscale_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&picture),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.upscale_sampler),
                    },
                ],
            });
            let depth = texture_2d(
                &self.device,
                "overlay depth",
                out.0,
                out.1,
                DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
            Upscale {
                picture,
                bind,
                depth,
            }
        });
        self.brush
            .resize_view(out.0 as f32, out.1 as f32, &self.queue);
    }

    /// What the last frame drew.
    pub fn stats(&self) -> FrameStats {
        self.stats
    }

    /// The GPU time of the frames drawn since the last
    /// [`Renderer::reset_gpu_times`] (or since the start): the whole frame
    /// and each timed part ([`super::gpu_timer::Scope`]), as far as read
    /// back.
    pub fn gpu_report(&self) -> super::gpu_timer::GpuReport {
        self.gpu_timer.report()
    }

    /// Forgets the GPU times recorded so far ([`Renderer::gpu_report`]),
    /// after waiting for the frames in flight.
    pub fn reset_gpu_times(&mut self) {
        self.finish_gpu_times();
        self.gpu_timer.reset_times();
    }

    /// Waits for the GPU to finish every frame submitted and takes their
    /// times in ([`Renderer::gpu_report`]): for runs that time a set
    /// number of frames, not for the frame loop.
    pub fn finish_gpu_times(&mut self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.gpu_timer.collect();
    }

    /// Every timed frame's GPU time and every frame's recording time so
    /// far, milliseconds, for a flight report.
    pub fn frame_time_samples(&self) -> (&crate::clock::StepTimes, &crate::clock::StepTimes) {
        (self.gpu_timer.times(), &self.record_times)
    }

    /// How long the latest frames took on the GPU and to record.
    pub fn frame_times(&self) -> FrameTimes {
        FrameTimes {
            gpu_p95_ms: self.gpu_timer.p95_ms(),
            gpu_timed: self.gpu_timer.supported(),
            record_p95_ms: self
                .record_times
                .recent_percentile(crate::clock::OVERLAY_STEPS, 95.0),
            tick_p95_ms: None,
            display_wait_p95_ms: None,
        }
    }

    /// The float radiance target of the last frame, W m^-2 sr^-1 per band
    /// in red, green, blue, before exposure (`Rgba32Float`, copyable).
    pub fn radiance_texture(&self) -> &wgpu::Texture {
        &self.targets.radiance_texture
    }

    /// Resizes the output: the depth buffer, the radiance target, and the
    /// overlay projection follow.
    pub fn resize(&mut self, width: u32, height: u32) {
        let out = (width.max(1), height.max(1));
        if out != self.out {
            self.size_targets(out, false);
        }
    }

    /// Every shown sheet of the camera's frame above the sheet holding the
    /// camera (a later layer), seen from beneath (`rendering.md` section 7
    /// item 14): outermost first, each tested against and writing the
    /// surface pass's depth, multiplies what is beyond it by `T(s_v)` and
    /// adds its matter (`fs_sheet_overhead_through`, `fs_sheet_overhead`).
    /// Nothing is drawn when no sheet lies above.
    fn draw_overhead(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        inside: &crate::inside::InsideView,
        rhythm_at: &[Vec<(u32, bool)>],
    ) {
        let mut above: Vec<usize> = (scene.tiles.iter())
            .filter(|t| t.tile.geometry.key.frame_id == inside.frame_id)
            .flat_map(|t| t.tile.geometry.sheets.iter())
            .filter(|m| m.can_show)
            .map(|m| m.layer)
            .filter(|&l| l > inside.layer)
            .collect();
        if above.is_empty() {
            return;
        }
        above.sort_unstable_by(|a, b| b.cmp(a));
        above.dedup();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sheets overhead"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.radiance,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.surface_bind, &[]);
        pass.set_index_buffer(self.tile_indices.slice(..), wgpu::IndexFormat::Uint32);
        let first_tile = scene.surfaces.len();
        for layer in above {
            for (i, draw) in scene.tiles.iter().enumerate() {
                let t = &draw.tile;
                if t.geometry.key.frame_id != inside.frame_id {
                    continue;
                }
                let copy = (
                    t.geometry.key,
                    std::sync::Arc::as_ptr(&t.geometry) as usize,
                    t.anchor.generation,
                );
                let Some(g) = self.tiles.get(&copy) else {
                    continue;
                };
                let range = t.indices.start.min(self.tile_index_count)
                    ..t.indices.end.min(self.tile_index_count);
                let sheets = t.geometry.sheets.iter().zip(&g.sheets);
                for (n, (m, buffer)) in sheets.enumerate() {
                    let Some(buffer) = buffer.as_ref().filter(|_| m.layer == layer) else {
                        continue;
                    };
                    pass.set_bind_group(
                        1,
                        &self.model_bind,
                        &[((first_tile + i) as u64 * MODEL_STRIDE) as u32],
                    );
                    let (entry, agitated) = rhythm_at[i][n];
                    pass.set_bind_group(
                        2,
                        &self.rhythm_bind,
                        &[(u64::from(entry) * RHYTHM_STRIDE) as u32],
                    );
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    let pipelines = if agitated {
                        &self.agitated_overhead_pipelines
                    } else {
                        &self.overhead_pipelines
                    };
                    for p in pipelines {
                        pass.set_pipeline(p);
                        pass.draw_indexed(range.clone(), 0, 0..1);
                    }
                }
            }
        }
    }

    /// The view from inside a sheet (`crate::inside`, `rendering.md`
    /// section 7 item 14), after the sprites: every shown sheet above it
    /// from beneath ([`Self::draw_overhead`]), the sheet's top drawn from
    /// beneath into its own depth target, then `shaders/inside.wgsl` over
    /// the radiance target. `rhythm_at` is the render's rhythm entry of
    /// each tile's sheets.
    fn draw_inside(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        inside: &crate::inside::InsideView,
        rhythm_at: &[Vec<(u32, bool)>],
        pre: f32,
    ) {
        let beneath = self
            .beneath_depth
            .get_or_insert_with(|| {
                texture_2d(
                    &self.device,
                    "sheet top from beneath",
                    self.width,
                    self.height,
                    DEPTH_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                )
                .create_view(&wgpu::TextureViewDescriptor::default())
            })
            .clone();
        let glow = inside.glow();
        let k = inside.extinction;
        let u = InsideGpu {
            extinction: [k[0], k[1], k[2], 0.0],
            glow: [glow[0] * pre, glow[1] * pre, glow[2] * pre, 0.0],
            view: [
                scene.near,
                (0.5 * scene.fov_y).tan(),
                self.out.0 as f32 / self.out.1 as f32,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.inside_uniform, 0, bytemuck::bytes_of(&u));
        self.draw_overhead(encoder, scene, inside, rhythm_at);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sheet top from beneath"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &beneath,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.surface_bind, &[]);
            pass.set_index_buffer(self.tile_indices.slice(..), wgpu::IndexFormat::Uint32);
            let first_tile = scene.surfaces.len();
            for (i, draw) in scene.tiles.iter().enumerate() {
                let t = &draw.tile;
                if t.geometry.key.frame_id != inside.frame_id {
                    continue;
                }
                let copy = (
                    t.geometry.key,
                    std::sync::Arc::as_ptr(&t.geometry) as usize,
                    t.anchor.generation,
                );
                let Some(g) = self.tiles.get(&copy) else {
                    continue;
                };
                let range = t.indices.start.min(self.tile_index_count)
                    ..t.indices.end.min(self.tile_index_count);
                let sheets = t.geometry.sheets.iter().zip(&g.sheets);
                for (n, (m, buffer)) in sheets.enumerate() {
                    let Some(buffer) = buffer.as_ref().filter(|_| m.layer == inside.layer) else {
                        continue;
                    };
                    pass.set_bind_group(
                        1,
                        &self.model_bind,
                        &[((first_tile + i) as u64 * MODEL_STRIDE) as u32],
                    );
                    let (entry, agitated) = rhythm_at[i][n];
                    pass.set_bind_group(
                        2,
                        &self.rhythm_bind,
                        &[(u64::from(entry) * RHYTHM_STRIDE) as u32],
                    );
                    pass.set_pipeline(if agitated {
                        &self.agitated_beneath_pipeline
                    } else {
                        &self.beneath_pipeline
                    });
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.draw_indexed(range.clone(), 0, 0..1);
                }
            }
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inside a sheet"),
            layout: &self.inside_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.inside_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.targets.depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&beneath),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("inside a sheet"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.radiance,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_pipeline(&self.inside_through_pipeline);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.inside_pipeline);
        pass.draw(0..3, 0..1);
    }

    /// Uploads a mesh: positions relative to the cell origin in `f32`, and
    /// each vertex's temperature turned into an emission table index.
    fn upload_mesh(&mut self, mesh: &SurfaceMesh) -> GpuMesh {
        let o = [mesh.origin.x, mesh.origin.y, mesh.origin.z];
        let vertices: Vec<SurfaceGpuVertex> = mesh
            .positions
            .iter()
            .zip(&mesh.vertices)
            .map(|(p, v)| SurfaceGpuVertex {
                position: [
                    (p[0] - o[0]) as f32,
                    (p[1] - o[1]) as f32,
                    (p[2] - o[2]) as f32,
                ],
                normal: v.normal,
                albedo: v.albedo,
                roughness: v.roughness,
                emission_index: self.emission.index_for(f64::from(v.temperature)),
            })
            .collect();
        let edges: Vec<u32> = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|t| [t[0], t[1], t[1], t[2], t[2], t[0]])
            .collect();
        GpuMesh {
            vertices: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("surface vertices"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            indices: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("surface indices"),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            index_count: mesh.indices.len() as u32,
            vertex_count: vertices.len() as u32,
            edges: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("surface edges"),
                    contents: bytemuck::cast_slice(&edges),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            edge_count: edges.len() as u32,
            last_drawn: self.frame,
        }
    }

    /// Uploads a surface tile relative to its frame's anchor.
    fn upload_tile(&mut self, t: &crate::tiles::TileDrawInfo) -> GpuTile {
        let vertices = tile_vertices(t, &mut self.emission);
        // A mesh that cannot show gets no copy.
        let sheets = (t.geometry.sheets.iter())
            .enumerate()
            .map(|(n, m)| {
                m.can_show.then(|| {
                    let v = sheet_vertices(m, n + 1, t.anchor.position, &mut self.emission);
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("sheet vertices"),
                            contents: bytemuck::cast_slice(&v),
                            usage: wgpu::BufferUsages::VERTEX,
                        })
                })
            })
            .collect();
        let depth_above = (!t.geometry.depth_above.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("surface tile depth above"),
                    contents: bytemuck::cast_slice(&t.geometry.depth_above),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        GpuTile {
            depth_above,
            vertices: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("surface tile vertices"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            sheets,
            last_drawn: self.frame,
        }
    }

    /// Uploads a volume: its samples as two `n^3` 3D textures (see
    /// [`VolumeGrid::texels`]), each temperature turned into an emission
    /// table index, and a uniform buffer for its placement.
    fn upload_volume(&mut self, grid: &VolumeGrid) -> GpuVolume {
        let n = u32::from(grid.resolution);
        let emission = &mut self.emission;
        let (params, albedo) = grid.texels(|t| emission.index_for(t));
        let texture = |label: &str, data: &[[f32; 4]]| {
            self.device
                .create_texture_with_data(
                    &self.queue,
                    &wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: n,
                            height: n,
                            depth_or_array_layers: n,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D3,
                        format: wgpu::TextureFormat::Rgba32Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    bytemuck::cast_slice(data),
                )
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let params = texture("volume samples", &params);
        let albedo = texture("volume albedo", &albedo);
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volume"),
            size: std::mem::size_of::<VolumeGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume"),
            layout: &self.volume_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&params),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&albedo),
                },
            ],
        });
        GpuVolume {
            uniform,
            bind,
            last_drawn: self.frame,
        }
    }

    /// Writes new emission table entries, growing the texture when needed.
    fn sync_emission(&mut self) {
        let len = self.emission.len();
        if len == self.emission_uploaded {
            return;
        }
        let width = EMISSION_TABLE_WIDTH as usize;
        let rows = len.div_ceil(width) as u32;
        if rows > self.emission_texture.height() {
            self.emission_texture = emission_texture(&self.device, rows.next_power_of_two());
            self.rebind_surface();
        }
        let mut texels = self.emission.texels().to_vec();
        texels.resize(rows as usize * width, [0.0; 4]);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.emission_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(EMISSION_TABLE_WIDTH * 16),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: EMISSION_TABLE_WIDTH,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        self.emission_uploaded = len;
    }

    /// Records and submits one frame into `target`: lit surfaces, exposure,
    /// the tone curve, markers, lines, and the overlay lines when given.
    pub fn render(
        &mut self,
        target: &wgpu::TextureView,
        scene: &Scene,
        overlay: Option<&str>,
        exposure: Exposure,
    ) {
        let started = crate::clock::now_seconds();
        self.frame += 1;
        self.take_readback();
        let pre = self.pre;
        self.pre_used = pre;
        // The picture is stretched over the output, so its shape and the
        // sizes given in pixels are the output's.
        let aspect = self.out.0 as f32 / self.out.1 as f32;
        let view_proj = scene.view_projection(aspect).to_cols_array_2d();
        let globals = Globals {
            view_proj,
            viewport: [self.out.0 as f32, self.out.1 as f32],
            pad: [pre, 0.0],
        };
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));

        // Surfaces: lights, meshes, model transforms.
        let mut lights = [LightGpu::zeroed(); MAX_LIGHTS];
        let light_count = scene.lights.len().min(MAX_LIGHTS);
        for ((slot, l), radius) in lights.iter_mut().zip(&scene.lights).zip(scene.shade.radii) {
            slot.position = [l.position[0], l.position[1], l.position[2], radius as f32];
            slot.intensity = [l.intensity[0], l.intensity[1], l.intensity[2], 0.0];
        }
        let blockers = self.sync_blockers(&scene.shade);
        let surface_globals = SurfaceGlobals {
            view_proj,
            counts: [light_count as u32, 0, 0, 0],
            params: [
                pre,
                self.surface_gas_terms[0],
                self.surface_gas_terms[1],
                0.0,
            ],
            lights,
            blockers,
        };
        self.queue.write_buffer(
            &self.surface_globals,
            0,
            bytemuck::bytes_of(&surface_globals),
        );
        for draw in &scene.surfaces {
            let key = draw.mesh.key;
            if !self.meshes.contains_key(&key) {
                let gpu = self.upload_mesh(&draw.mesh);
                self.meshes.insert(key, gpu);
            }
            if let Some(m) = self.meshes.get_mut(&key) {
                m.last_drawn = self.frame;
            }
        }
        for draw in &scene.tiles {
            let t = &draw.tile;
            let copy = (
                t.geometry.key,
                std::sync::Arc::as_ptr(&t.geometry) as usize,
                t.anchor.generation,
            );
            if !self.tiles.contains_key(&copy) {
                let gpu = self.upload_tile(t);
                self.tiles.insert(copy, gpu);
            }
            if let Some(g) = self.tiles.get_mut(&copy) {
                g.last_drawn = self.frame;
            }
        }
        for draw in &scene.volumes {
            let key = draw.grid.key;
            if !self.volumes.contains_key(&key) {
                let gpu = self.upload_volume(&draw.grid);
                self.volumes.insert(key, gpu);
            }
            if let Some(v) = self.volumes.get_mut(&key) {
                v.last_drawn = self.frame;
                let r = draw.rotation;
                let g = &draw.grid;
                let o = [g.origin.x, g.origin.y, g.origin.z];
                let local =
                    |c: [f64; 3]| -> [f32; 3] { core::array::from_fn(|a| (c[a] - o[a]) as f32) };
                let (lo, hi) = (local(g.bounds_min), local(g.bounds_max));
                let gpu = VolumeGpu {
                    columns: [
                        [r[0][0], r[0][1], r[0][2], 0.0],
                        [r[1][0], r[1][1], r[1][2], 0.0],
                        [r[2][0], r[2][1], r[2][2], 0.0],
                    ],
                    offset: [draw.offset[0], draw.offset[1], draw.offset[2], draw.weight],
                    box_min: [lo[0], lo[1], lo[2], g.edge as f32],
                    box_max: [hi[0], hi[1], hi[2], f32::from(g.resolution)],
                    light_at: match &draw.light_cell {
                        Some(c) => [c.local[0], c.local[1], c.local[2], 0.0],
                        None => [0.0; 4],
                    },
                };
                self.queue
                    .write_buffer(&v.uniform, 0, bytemuck::bytes_of(&gpu));
            }
        }
        let frame = self.frame;
        self.meshes
            .retain(|_, m| frame - m.last_drawn <= MESH_IDLE_FRAMES);
        self.tiles
            .retain(|_, t| frame - t.last_drawn <= MESH_IDLE_FRAMES);
        self.volumes
            .retain(|_, v| frame - v.last_drawn <= MESH_IDLE_FRAMES);
        self.keep_gpu_budget();
        self.sync_emission();
        // The view direction (camera -z) in root axes: minus the third row
        // of the rotation from root into camera axes.
        let vr = scene.view_rotation;
        let volume_globals = VolumeGlobals {
            view_proj,
            forward: [-vr[0][2], -vr[1][2], -vr[2][2], scene.near],
            params: [pre, 0.0, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.volume_globals, 0, bytemuck::bytes_of(&volume_globals));
        let sprites: Vec<SpriteInstance> = scene
            .sprites
            .iter()
            .map(|s| SpriteInstance {
                center: s.position,
                size_px: s.size_px,
                radiance: [s.radiance[0], s.radiance[1], s.radiance[2], 0.0],
            })
            .collect();
        self.sprites.write(&self.device, &self.queue, &sprites);
        let draws = (scene.surfaces.len() + scene.tiles.len()) as u64;
        if draws * MODEL_STRIDE > self.models.size() {
            self.models = Self::model_buffer(&self.device, draws.next_power_of_two());
            self.model_bind =
                Self::model_bind_group(&self.device, &self.model_layout, &self.models);
        }
        let mut model_bytes = vec![0u8; (draws * MODEL_STRIDE) as usize];
        for (i, draw) in scene.surfaces.iter().enumerate() {
            let r = draw.rotation;
            let m = ModelGpu {
                columns: [
                    [r[0][0], r[0][1], r[0][2], 0.0],
                    [r[1][0], r[1][1], r[1][2], 0.0],
                    [r[2][0], r[2][1], r[2][2], 0.0],
                ],
                offset: [draw.offset[0], draw.offset[1], draw.offset[2], draw.weight],
                lights: lights_with_shares(draw.lights, scene.shares_of(draw.mesh.key.frame_id)),
                // Cell meshes under gas take T_l and E_g as tiles do.
                morph: [
                    0.0,
                    0.0,
                    super::gas_pass::surface_lookup_of(scene, draw.mesh.key.frame_id),
                    light_order_word(scene, &draw.lights, draw.mesh.key.frame_id, draw.offset),
                ],
                shade: shade_masks(&scene.shade, draw.mesh.key.frame_id),
            };
            let at = i * MODEL_STRIDE as usize;
            model_bytes[at..at + std::mem::size_of::<ModelGpu>()]
                .copy_from_slice(bytemuck::bytes_of(&m));
        }
        let first_tile = scene.surfaces.len();
        for (i, draw) in scene.tiles.iter().enumerate() {
            let r = draw.rotation;
            // Level-0 tiles never morph: a start beyond any distance.
            let morph = draw
                .tile
                .morph
                .map(|v| if v.is_finite() { v } else { 3.0e38 });
            let m = ModelGpu {
                columns: [
                    [r[0][0], r[0][1], r[0][2], 0.0],
                    [r[1][0], r[1][1], r[1][2], 0.0],
                    [r[2][0], r[2][1], r[2][2], 0.0],
                ],
                offset: [draw.offset[0], draw.offset[1], draw.offset[2], draw.weight],
                lights: lights_with_shares(
                    draw.lights,
                    scene.shares_of(draw.tile.geometry.key.frame_id),
                ),
                morph: [
                    morph[0],
                    morph[1],
                    super::gas_pass::surface_lookup_of(scene, draw.tile.geometry.key.frame_id),
                    light_order_word(
                        scene,
                        &draw.lights,
                        draw.tile.geometry.key.frame_id,
                        draw.offset,
                    ),
                ],
                shade: shade_masks(&scene.shade, draw.tile.geometry.key.frame_id),
            };
            let at = (first_tile + i) * MODEL_STRIDE as usize;
            model_bytes[at..at + std::mem::size_of::<ModelGpu>()]
                .copy_from_slice(bytemuck::bytes_of(&m));
        }
        if !model_bytes.is_empty() {
            self.queue.write_buffer(&self.models, 0, &model_bytes);
        }
        // The sheets' rhythms: a zero entry, then one per drawn sheet mesh
        // with rhythms or a top the agitation pattern moves;
        // `rhythm_at[tile][sheet]` is its entry and whether the pattern
        // moves it.
        let mut rhythm_entries: Vec<RhythmGpu> = vec![RhythmGpu::zeroed()];
        let rhythm_at: Vec<Vec<(u32, bool)>> = (scene.tiles.iter())
            .map(|draw| {
                let t = &draw.tile;
                let shape = &t.geometry.tile_shape.shape;
                let a = t.anchor.position;
                (0..t.geometry.sheets.len())
                    .map(|n| {
                        let m = &t.geometry.sheets[n];
                        if !m.can_show {
                            return (0, false);
                        }
                        let rhythms = t.rhythms.get(n).and_then(Option::as_ref);
                        // The grids of the sheet it lies on: what is
                        // below it moves by them.
                        let below =
                            (m.rides_on).and_then(|r| t.rhythms.get(r).and_then(Option::as_ref));
                        let bands = (t.agitation.as_ref())
                            .filter(|_| !m.agitation.is_empty() && m.displaces());
                        if rhythms.is_none() && bands.is_none() && below.is_none() {
                            return (0, false);
                        }
                        let mut e = RhythmGpu::zeroed();
                        e.anchor = [a[0] as f32, a[1] as f32, a[2] as f32, 0.0];
                        e.radii = [shape.radius_xy as f32, shape.radius_z as f32, 0.0, 0.0];
                        if let Some(g) = rhythms {
                            e.own[..g.own.len()].copy_from_slice(&g.own);
                            e.parent[..g.parent.len()].copy_from_slice(&g.parent);
                            e.radii[2] = 1.0;
                        }
                        if let Some(g) = below {
                            e.below_own[..g.own.len()].copy_from_slice(&g.own);
                            e.below_parent[..g.parent.len()].copy_from_slice(&g.parent);
                        }
                        if let Some(b) = bands {
                            let [own, parent] = m.displaced_from;
                            e.agit = [own as f32, parent as f32, 1.0, 0.0];
                            e.bands.copy_from_slice(&b.flat());
                        }
                        rhythm_entries.push(e);
                        ((rhythm_entries.len() - 1) as u32, bands.is_some())
                    })
                    .collect()
            })
            .collect();
        if rhythm_entries.len() > 1 {
            let entries = rhythm_entries.len() as u64;
            if entries * RHYTHM_STRIDE > self.rhythms.size() {
                self.rhythms = Self::rhythm_buffer(&self.device, entries.next_power_of_two());
                self.rhythm_bind =
                    Self::rhythm_bind_group(&self.device, &self.rhythm_layout, &self.rhythms);
            }
            let mut bytes = vec![0u8; (entries * RHYTHM_STRIDE) as usize];
            for (n, e) in rhythm_entries.iter().enumerate() {
                let at = n * RHYTHM_STRIDE as usize;
                bytes[at..at + std::mem::size_of::<RhythmGpu>()]
                    .copy_from_slice(bytemuck::bytes_of(e));
            }
            self.queue.write_buffer(&self.rhythms, 0, &bytes);
        }
        let params = ExposureParams {
            stops: exposure.fixed_stops.unwrap_or(exposure.bias_stops) as f32,
            alpha: exposure.alpha(),
            partial_count: self.targets.partial_count,
            fixed: u32::from(exposure.fixed_stops.is_some()),
            pre,
            pad: [0.0; 3],
        };
        self.queue
            .write_buffer(&self.exposure_params, 0, bytemuck::bytes_of(&params));

        // Markers and lines.
        let instances: Vec<MarkerInstance> = scene
            .markers
            .iter()
            .map(|m| MarkerInstance {
                center: m.position,
                size_px: m.size_px,
                color: m.color,
            })
            .collect();
        self.markers.write(&self.device, &self.queue, &instances);
        let vertices: Vec<LineGpuVertex> = scene
            .lines
            .iter()
            .map(|v| LineGpuVertex {
                position: v.position,
                color: v.color,
            })
            .collect();
        self.lines.write(&self.device, &self.queue, &vertices);

        let text = overlay.unwrap_or("");
        let section = Section::default()
            .with_screen_position((MARGIN_PX, MARGIN_PX))
            .add_text(Text::new(text).with_scale(TEXT_PX).with_color(TEXT_COLOR));
        self.brush
            .queue(&self.device, &self.queue, [&section])
            .expect("the overlay fits the glyph cache");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.gpu_timer.begin_frame();
        let mut stats = FrameStats {
            lights: light_count,
            ..FrameStats::default()
        };
        if scene.mesh_mode == MeshMode::Surfaces {
            // The gas's tables, maps, and surface lookup, before the
            // surface pass reads the lookup (`render::gas_pass`).
            let remade = self.gas.prepare(
                &self.device,
                &self.queue,
                &mut encoder,
                scene,
                &self.surface_globals,
                &self.blocker_data,
                (self.width, self.height),
                pre,
                &self.gpu_timer,
            );
            if remade {
                self.rebind_surface();
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("surface pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.radiance,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.gpu_timer.start_surface(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(match scene.mesh_mode {
                MeshMode::Surfaces => &self.surface_pipeline,
                MeshMode::Vertices => &self.vertex_pipeline,
                MeshMode::Edges => &self.edge_pipeline,
            });
            pass.set_bind_group(0, &self.surface_bind, &[]);
            for (i, draw) in scene.surfaces.iter().enumerate() {
                let Some(m) = self.meshes.get(&draw.mesh.key) else {
                    continue;
                };
                pass.set_bind_group(1, &self.model_bind, &[(i as u64 * MODEL_STRIDE) as u32]);
                pass.set_vertex_buffer(0, m.vertices.slice(..));
                match scene.mesh_mode {
                    MeshMode::Surfaces => {
                        pass.set_index_buffer(m.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.index_count, 0, 0..1);
                    }
                    MeshMode::Vertices => pass.draw(0..m.vertex_count, 0..1),
                    MeshMode::Edges => {
                        pass.set_index_buffer(m.edges.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..m.edge_count, 0, 0..1);
                    }
                }
                stats.meshes += 1;
                stats.triangles += m.index_count as usize / 3;
            }
            if scene.mesh_mode == MeshMode::Surfaces && !scene.tiles.is_empty() {
                pass.set_pipeline(&self.tile_pipeline);
                pass.set_index_buffer(self.tile_indices.slice(..), wgpu::IndexFormat::Uint32);
                let first_tile = scene.surfaces.len();
                for (i, draw) in scene.tiles.iter().enumerate() {
                    let t = &draw.tile;
                    let copy = (
                        t.geometry.key,
                        std::sync::Arc::as_ptr(&t.geometry) as usize,
                        t.anchor.generation,
                    );
                    let Some(g) = self.tiles.get(&copy) else {
                        continue;
                    };
                    pass.set_bind_group(
                        1,
                        &self.model_bind,
                        &[((first_tile + i) as u64 * MODEL_STRIDE) as u32],
                    );
                    // The whole index list or one quarter's range
                    // (`crate::tiles::quarter_indices`).
                    let range = t.indices.start.min(self.tile_index_count)
                        ..t.indices.end.min(self.tile_index_count);
                    if t.geometry.base_hidden {
                        stats.hidden_below += 1;
                        continue;
                    }
                    pass.set_vertex_buffer(0, g.vertices.slice(..));
                    // Under shown sheets with the camera inside one of
                    // the frame's: lit through them here, since no top
                    // between the camera and the base does it
                    // (`shaders/surface.wgsl`, `T_l`).
                    let below = (g.depth_above.as_ref()).filter(|_| {
                        (scene.inside.as_ref())
                            .is_some_and(|i| i.frame_id == t.geometry.key.frame_id)
                    });
                    if let Some(depth) = below {
                        pass.set_pipeline(&self.tile_below_pipeline);
                        pass.set_vertex_buffer(1, depth.slice(..));
                    }
                    stats.triangles += range.len() / 3;
                    pass.draw_indexed(range, 0, 0..1);
                    stats.meshes += 1;
                    if below.is_some() {
                        pass.set_pipeline(&self.tile_pipeline);
                    }
                }
                // Sheets after every base, each tile's in layer order from
                // the lowest up, each drawn twice (what is below, then its
                // own terms), with the depth test and writes on and the
                // same index ranges (`crate::sheet_mesh`).
                for (i, draw) in scene.tiles.iter().enumerate() {
                    let t = &draw.tile;
                    if t.geometry.sheets.is_empty() {
                        continue;
                    }
                    let copy = (
                        t.geometry.key,
                        std::sync::Arc::as_ptr(&t.geometry) as usize,
                        t.anchor.generation,
                    );
                    let Some(g) = self.tiles.get(&copy) else {
                        continue;
                    };
                    pass.set_bind_group(
                        1,
                        &self.model_bind,
                        &[((first_tile + i) as u64 * MODEL_STRIDE) as u32],
                    );
                    let range = t.indices.start.min(self.tile_index_count)
                        ..t.indices.end.min(self.tile_index_count);
                    let sheets = t.geometry.sheets.iter().zip(&g.sheets);
                    for (n, (m, buffer)) in sheets.enumerate() {
                        if m.hidden_below {
                            stats.hidden_below += 1;
                            continue;
                        }
                        // A mesh that cannot show is not drawn
                        // (`crate::sheet_mesh::can_show`).
                        let Some(buffer) = buffer else {
                            continue;
                        };
                        let (entry, agitated) = rhythm_at[i][n];
                        let entry = u64::from(entry);
                        pass.set_bind_group(
                            2,
                            &self.rhythm_bind,
                            &[(entry * RHYTHM_STRIDE) as u32],
                        );
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        stats.triangles += range.len() / 3;
                        let (through, own) = if agitated {
                            (&self.agitated_through_pipeline, &self.agitated_pipeline)
                        } else {
                            (&self.sheet_through_pipeline, &self.sheet_pipeline)
                        };
                        pass.set_pipeline(through);
                        pass.draw_indexed(range.clone(), 0, 0..1);
                        pass.set_pipeline(own);
                        pass.draw_indexed(range.clone(), 0, 0..1);
                        stats.meshes += 1;
                    }
                }
            }
        }
        if !scene.volumes.is_empty() {
            self.volume_light.prepare(
                &self.device,
                &self.queue,
                &mut encoder,
                scene,
                &self.surface_globals,
                &self.blocker_data,
                self.frame,
                &self.gpu_timer,
            );
            stats.volume_shares = self.volume_light.made;
            let depth_view = &self.targets.depth;
            let emission_view = self
                .emission_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let globals_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volume globals"),
                layout: &self.volume_globals_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.volume_globals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&emission_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.radiance,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_bind_group(0, &globals_bind, &[]);
            pass.set_vertex_buffer(0, self.cube.slice(..));
            for draw in &scene.volumes {
                let Some(v) = self.volumes.get(&draw.grid.key) else {
                    continue;
                };
                pass.set_bind_group(1, &v.bind, &[]);
                pass.set_bind_group(2, self.volume_light.bind_for(draw.grid.key.frame_id), &[]);
                pass.draw(0..CUBE_TRIANGLES.len() as u32, 0..1);
                stats.volumes += 1;
            }
        }
        if self.sprites.len > 0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sprite pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.radiance,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.sprite_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.sprites.buffer.slice(..));
            pass.draw(0..6, 0..self.sprites.len);
            stats.sprites = self.sprites.len as usize;
        }
        if scene.mesh_mode == MeshMode::Surfaces && self.gas_drawn {
            stats.gas = self.gas.draw(
                &self.device,
                &mut encoder,
                scene,
                &self.surface_globals,
                &self.blocker_data,
                &self.targets.radiance_texture,
                &self.targets.radiance,
                &self.targets.depth,
                (self.width, self.height),
                &self.gpu_timer,
            );
            stats.gas_work = self.gas.work;
        }
        if scene.mesh_mode == MeshMode::Surfaces {
            stats.gas_grids = self.gas.grids_made;
            stats.gas_lookups = self.gas.lookups_made;
        }
        if let (Some(inside), MeshMode::Surfaces) = (&scene.inside, scene.mesh_mode) {
            self.draw_inside(&mut encoder, scene, inside, &rhythm_at, pre);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("exposure"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.targets.exposure_bind, &[]);
            pass.set_pipeline(&self.partial_pipeline);
            pass.dispatch_workgroups(self.targets.groups.0, self.targets.groups.1, 1);
            pass.set_pipeline(&self.adapt_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.exposure_state,
            0,
            &self.exposure_applied,
            0,
            EXPOSURE_APPLIED_BYTES,
        );
        let start_readback = !self.readback_in_flight;
        if start_readback {
            encoder.copy_buffer_to_buffer(
                &self.exposure_state,
                0,
                &self.exposure_readback,
                0,
                EXPOSURE_STATE_BYTES,
            );
        }
        // The frame's GPU time ends with its last pass.
        let mut timed_end = self.gpu_timer.finish();
        let upscale_end = match self.upscale {
            Some(_) => timed_end.take(),
            None => None,
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("display pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: self.upscale.as_ref().map_or(target, |u| &u.picture),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timed_end.take(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &self.targets.tonemap_bind, &[]);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(0, &self.bind_group, &[]);
            if self.lines.len > 0 {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, self.lines.buffer.slice(..));
                pass.draw(0..self.lines.len, 0..1);
            }
            if self.markers.len > 0 {
                pass.set_pipeline(&self.marker_pipeline);
                pass.set_vertex_buffer(0, self.markers.buffer.slice(..));
                pass.draw(0..6, 0..self.markers.len);
            }
            if overlay.is_some() && self.upscale.is_none() {
                // The view direction: where the forward key flies.
                pass.set_pipeline(&self.crosshair_pipeline);
                pass.draw(0..CROSSHAIR_VERTICES, 0..1);
                self.brush.draw(&mut pass);
            }
        }
        if let Some(u) = &self.upscale {
            // The picture stretched over the output, then the crosshair
            // and the text at the output's size.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("upscale pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &u.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: upscale_end,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.upscale_pipeline);
            pass.set_bind_group(0, &u.bind, &[]);
            pass.draw(0..3, 0..1);
            if overlay.is_some() {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&self.crosshair_pipeline);
                pass.draw(0..CROSSHAIR_VERTICES, 0..1);
                self.brush.draw(&mut pass);
            }
        }
        self.gpu_timer.end(&mut encoder);
        self.queue.submit([encoder.finish()]);
        self.gpu_timer.submitted();
        self.stats = stats;
        self.record_times
            .record((crate::clock::now_seconds() - started) * 1e3);
        if start_readback {
            self.readback_in_flight = true;
            let result = std::sync::Arc::clone(&self.readback_result);
            let buffer = self.exposure_readback.clone();
            self.exposure_readback
                .map_async(wgpu::MapMode::Read, .., move |r| {
                    let mut value = None;
                    if r.is_ok() {
                        if let Ok(data) = buffer.get_mapped_range(..) {
                            // State: adapted, exposure, pixels, pre,
                            // adapted_v, key, two pads.
                            let f = |i: usize| {
                                f32::from_le_bytes([
                                    data[4 * i],
                                    data[4 * i + 1],
                                    data[4 * i + 2],
                                    data[4 * i + 3],
                                ])
                            };
                            value = Some(ExposureState {
                                adapted: f(0),
                                exposure: f(1),
                                pixels: f(2),
                                pre: f(3),
                                adapted_v: f(4),
                                key: f(5),
                            });
                        }
                        buffer.unmap();
                    }
                    *result.lock().expect("readback") = Some(value.unwrap_or(ExposureState {
                        exposure: f32::NAN,
                        ..ExposureState::default()
                    }));
                });
        }
    }

    /// Drops tile copies of anchors their frame has moved on from, then the
    /// mesh and tile copies drawn longest ago while the total is over
    /// [`GPU_CACHE_BYTES`] (or 1.5 times what this frame draws).
    fn keep_gpu_budget(&mut self) {
        let frame = self.frame;
        let mut current: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
        for (k, t) in &self.tiles {
            if t.last_drawn == frame {
                let g = current.entry(k.0.frame_id).or_insert(k.2);
                *g = (*g).max(k.2);
            }
        }
        self.tiles.retain(|k, t| {
            t.last_drawn == frame || current.get(&k.0.frame_id).is_none_or(|&g| k.2 >= g)
        });
        let mesh_bytes = |m: &GpuMesh| m.vertices.size() + m.indices.size() + m.edges.size();
        let mut drawn = 0u64;
        let mut total = 0u64;
        // (last drawn, is a tile, index) of everything not drawn now.
        let mut idle: Vec<(u64, u64, bool, usize)> = Vec::new();
        let tile_keys: Vec<TileCopyKey> = self.tiles.keys().copied().collect();
        for (i, k) in tile_keys.iter().enumerate() {
            let t = &self.tiles[k];
            let b = t.bytes();
            total += b;
            if t.last_drawn == frame {
                drawn += b;
            } else {
                idle.push((t.last_drawn, b, true, i));
            }
        }
        let mesh_keys: Vec<CellKey> = self.meshes.keys().copied().collect();
        for (i, k) in mesh_keys.iter().enumerate() {
            let m = &self.meshes[k];
            let b = mesh_bytes(m);
            total += b;
            if m.last_drawn == frame {
                drawn += b;
            } else {
                idle.push((m.last_drawn, b, false, i));
            }
        }
        for (tile, i) in evictions(idle, total, drawn) {
            if tile {
                self.tiles.remove(&tile_keys[i]);
            } else {
                self.meshes.remove(&mesh_keys[i]);
            }
        }
    }

    /// The longest GPU time of the latest frames (as many as the overlay's
    /// percentiles cover), milliseconds, or `None` where it is not timed.
    pub fn gpu_worst_ms(&self) -> Option<f64> {
        self.gpu_timer.worst_ms()
    }

    /// True while the gas pass is making a light grid again over several
    /// frames ([`super::gas_pass::GasPass::pending`]): the window loops
    /// draw another frame then, even when nothing else changed, so the new
    /// grid is finished and drawn.
    pub fn gas_pending(&self) -> bool {
        self.gas.pending()
    }

    /// Bytes of mesh and tile buffers on the GPU now, what the gas pass
    /// holds ([`super::gas_pass::GasPass::bytes`]: the packed gas, the
    /// light grids and clearance maps, the lattice, the copy of the
    /// picture, and the list of pixels that march their own line), the
    /// share textures of gas in cells
    /// ([`super::volume_light::VolumeLightPass::bytes`]), and the storage
    /// buffer of the frames' coarse matter ([`crate::blockers`]).
    pub fn gpu_cache_bytes(&self) -> u64 {
        self.gas.bytes()
            + self.volume_light.bytes()
            + self.blocker_data.size()
            + self.tiles.values().map(GpuTile::bytes).sum::<u64>()
            + self
                .meshes
                .values()
                .map(|m| m.vertices.size() + m.indices.size() + m.edges.size())
                .sum::<u64>()
    }

    /// Picks up a finished exposure readback (without waiting) and takes
    /// the exposure it read as the next pre-exposure.
    fn take_readback(&mut self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.gpu_timer.collect();
        let done = self.readback_result.lock().expect("readback").take();
        if let Some(state) = done {
            self.readback_in_flight = false;
            let e = state.exposure;
            if e.is_finite() && e > 0.0 {
                self.pre = e;
                self.last_exposure = Some(state);
            }
        }
    }

    /// Waits for the exposure readback in flight and takes it as the next
    /// pre-exposure: for a render that must be exact in one frame
    /// (headless), render once, call this, and render again.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn settle_pre_exposure(&mut self) {
        if self.readback_in_flight {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        self.take_readback();
    }

    /// Starts the next frame from a pre-exposure of 1, whatever came
    /// before (after waiting for any readback in flight, which it drops).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reset_pre_exposure(&mut self) {
        self.settle_pre_exposure();
        self.pre = 1.0;
    }

    /// The exposure state read back most recently (without waiting; see
    /// [`Self::settle_pre_exposure`] to wait for the frame in flight), or
    /// `None` before the first.
    pub fn exposure_state(&self) -> Option<ExposureState> {
        self.last_exposure
    }

    /// The pre-exposure the last frame's radiance target was written with
    /// (module docs): divide the target by it for radiance.
    pub fn pre_exposure(&self) -> f32 {
        self.pre_used
    }
}

/// A surface tile's vertices as the GPU reads them, relative to its
/// frame's anchor: the shape's positions, targets, normals, and
/// temperature, and the drawn geometry's own material.
fn tile_vertices(
    t: &crate::tiles::TileDrawInfo,
    emission: &mut EmissionTable,
) -> Vec<TileGpuVertex> {
    let g = &t.geometry;
    let a = t.anchor.position;
    let rel = |p: &[f64; 3]| -> [f32; 3] {
        [
            (p[0] - a[0]) as f32,
            (p[1] - a[1]) as f32,
            (p[2] - a[2]) as f32,
        ]
    };
    (0..g.positions.len())
        .map(|i| TileGpuVertex {
            position: rel(&g.positions[i]),
            target: rel(&g.targets[i]),
            normal: g.normals[i],
            target_normal: g.target_normals[i],
            albedo: g.albedo[i],
            roughness: g.roughness[i],
            emission_index: emission.index_for(f64::from(g.temperature[i])),
        })
        .collect()
}

/// A sheet mesh's vertices as the GPU reads them, relative to its
/// frame's anchor `anchor` (`crate::sheet_mesh`); `place` is the mesh's
/// place among its tile's sheets, from 1 for the lowest.
fn sheet_vertices(
    m: &crate::sheet_mesh::SheetMesh,
    place: usize,
    anchor: [f64; 3],
    emission: &mut EmissionTable,
) -> Vec<SheetGpuVertex> {
    let rel = |p: &[f64; 3]| -> [f32; 3] { core::array::from_fn(|n| (p[n] - anchor[n]) as f32) };
    let packed =
        |v: usize| -> [f32; 4] { m.agitation.get(v).map_or([0.0; 4], crate::agitation::pack) };
    let side = gx_core::surface::TILE_VERTICES;
    (0..m.positions.len())
        .map(|i| {
            let (vi, vj) = ((i % side) as i64, (i / side) as i64);
            let c = crate::tiles::parent_corners(vi, vj)
                .map(|(k, n)| (2 * k) as usize + side * (2 * n) as usize);
            let (c0, c1) = (m.targets[c[0]], m.targets[c[1]]);
            SheetGpuVertex {
                position: rel(&m.positions[i]),
                target: rel(&m.targets[i]),
                normal: m.normals[i],
                target_normal: m.target_normals[i],
                albedo: m.albedo[i],
                // The mirror reflection's roughness, widened by the
                // agitation the quads cannot carry (`rendering.md`
                // section 7 item 13).
                roughness: m.mirror_roughness(i),
                emission_index: emission.index_for(f64::from(m.temperature[i])),
                presence_thickness: [
                    m.presence[i][0],
                    m.presence[i][1],
                    m.thickness[i][0],
                    m.thickness[i][1],
                ],
                agitation: packed(i),
                extinction: m.extinction[i],
                mirror: m.mirror,
                depth_above: m.depth_above[i],
                rides_place: {
                    let [own, parent] = m.rides_at(i);
                    [own, parent, place as f32]
                },
                corner_half: core::array::from_fn(|n| (0.5 * (c1[n] - c0[n])) as f32),
                corner_agitation: [packed(c[0]), packed(c[1])],
            }
        })
        .collect()
}

#[cfg(test)]
mod tile_vertex_tests {
    use super::*;
    use crate::tiles::{composite_tile, Anchor, TileDrawInfo, TileGeometry, TileShape};
    use gx_core::key::SurfaceKey;
    use gx_core::overlay::{self, OverlayTile};
    use gx_core::surface::{SurfaceTile, HEIGHT_SIDE, PARENT_SIDE, VERTEX_COUNT};
    use std::sync::Arc;

    fn surface(key: SurfaceKey) -> SurfaceTile {
        SurfaceTile {
            key,
            radius_xy: 4.6e6,
            radius_z: 4.5e6,
            height_floor: -500.0,
            heights: (0..HEIGHT_SIDE * HEIGHT_SIDE)
                .map(|n| (n % 97) as f32 * 3.0)
                .collect(),
            parent_heights: (0..PARENT_SIDE * PARENT_SIDE)
                .map(|n| (n % 89) as f32 * 3.0)
                .collect(),
            albedo: (0..VERTEX_COUNT)
                .map(|n| [(n % 251) as u8, 90, (n % 13) as u8])
                .collect(),
            roughness: (0..VERTEX_COUNT).map(|n| (n % 199) as u8).collect(),
            temperature: (0..VERTEX_COUNT).map(|n| 250.0 + (n % 7) as f32).collect(),
        }
    }

    fn overlay_tile(key: SurfaceKey, coverage: u8, albedo: u8, roughness: u8) -> OverlayTile {
        OverlayTile {
            key,
            coverage: (0..VERTEX_COUNT)
                .map(|n| if n % 3 == 0 { 0 } else { coverage })
                .collect(),
            albedo: vec![[albedo, 7, 200]; VERTEX_COUNT],
            roughness: vec![roughness; VERTEX_COUNT],
            parent_coverage: vec![coverage; overlay::PARENT_COUNT],
            parent_albedo: vec![[albedo; 3]; overlay::PARENT_COUNT],
            parent_roughness: vec![roughness; overlay::PARENT_COUNT],
            agitation: None,
        }
    }

    /// The composite as it was made before the shape was shared: a whole
    /// copy of the base, shape included, with its material replaced.
    fn whole_copy_composite(base: &TileGeometry, overlays: &[&OverlayTile]) -> TileGeometry {
        let mut out = TileGeometry {
            tile_shape: Arc::new(TileShape::clone(&base.tile_shape)),
            albedo: base.albedo.clone(),
            roughness: base.roughness.clone(),
            sheets: Vec::new(),
            base_hidden: false,
            depth_above: Vec::new(),
        };
        for v in 0..out.albedo.len() {
            let samples: Vec<overlay::OverlaySample> = overlays
                .iter()
                .map(|o| {
                    (
                        overlay::unit(o.coverage[v]),
                        o.albedo[v].map(overlay::unit),
                        overlay::unit(o.roughness[v]),
                    )
                })
                .collect();
            let (a, r) = overlay::composite(base.albedo[v], base.roughness[v], &samples);
            out.albedo[v] = a;
            out.roughness[v] = r;
        }
        out
    }

    #[test]
    fn a_tile_with_two_overlays_uploads_the_same_bytes_with_a_shared_shape() {
        let key = SurfaceKey::new(9, 3, 2, 1, 2).unwrap();
        let base = TileGeometry::new(&surface(key));
        let (paint, stain) = (
            overlay_tile(key, 255, 40, 10),
            overlay_tile(key, 128, 220, 90),
        );
        let shown = [&paint, &stain];
        let old = whole_copy_composite(&base, &shown);
        let new = composite_tile(&base, &shown);
        assert!(Arc::ptr_eq(&new.tile_shape, &base.tile_shape));
        assert!(!Arc::ptr_eq(&old.tile_shape, &base.tile_shape));
        let draw = |g: TileGeometry| TileDrawInfo {
            geometry: Arc::new(g),
            anchor: Anchor {
                position: [4096.0, -8192.0, 4.5e6],
                generation: 3,
            },
            morph: [1.0e5, 2.0e5],
            indices: crate::tiles::WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        };
        let bytes = |t: &TileDrawInfo| -> Vec<u8> {
            bytemuck::cast_slice(&tile_vertices(t, &mut EmissionTable::new())).to_vec()
        };
        let (old, new) = (bytes(&draw(old)), bytes(&draw(new)));
        assert_eq!(
            old.len(),
            VERTEX_COUNT * std::mem::size_of::<TileGpuVertex>()
        );
        assert!(old == new, "the vertex bytes differ");
        // The overlays changed the material: the comparison is not of
        // the plain base.
        assert_ne!(bytes(&draw(base)), new);
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn evicts_oldest_idle_copies_down_to_the_budget() {
        let mb = 1u64 << 20;
        // 600 MB idle in six copies, nothing drawn: down to 512 MB, oldest first.
        let idle: Vec<_> = (0..6)
            .map(|i| (i as u64, 100 * mb, i % 2 == 0, i))
            .collect();
        let out = evictions(idle.clone(), 600 * mb, 0);
        assert_eq!(out, vec![(true, 0)]);
        // Within budget: nothing.
        assert!(evictions(idle.clone(), 500 * mb, 0).is_empty());
        // A frame drawing 1000 MB keeps 1.5 times that.
        assert!(evictions(idle.clone(), 1400 * mb, 1000 * mb).is_empty());
        let out = evictions(idle, 1700 * mb, 1000 * mb);
        assert_eq!(out, vec![(true, 0), (false, 1)]);
    }
}

#[cfg(test)]
mod exposure_key_tests {
    use super::*;

    #[test]
    fn band_means_are_the_cie_table_averaged_over_each_band() {
        // Band i runs from BAND_EDGES[i + 1] to BAND_EDGES[i]; the table
        // starts at 400 nm in 10 nm steps.
        let edges = gx_core::radiance::BAND_EDGES;
        for (band, want) in PHOTOPIC_BAND_MEANS.iter().enumerate() {
            let lo = ((edges[band + 1] * 1e9 - 400.0) / 10.0).round() as usize;
            let hi = ((edges[band] * 1e9 - 400.0) / 10.0).round() as usize;
            let v = &CIE_1924_PHOTOPIC[lo..=hi];
            let inner: f64 = v.iter().sum::<f64>() - 0.5 * (v[0] + v[v.len() - 1]);
            let mean = inner / (hi - lo) as f64;
            assert!((mean - want).abs() < 1e-12, "band {band}: {mean} {want}");
        }
    }

    #[test]
    fn shader_holds_the_same_constants() {
        let wgsl = include_str!("../shaders/exposure.wgsl");
        assert!(
            wgsl.contains("const PHOTOPIC: vec3<f32> = vec3<f32>(0.1866761, 0.807495, 0.0737528);")
        );
        assert_eq!(PHOTOPIC_BAND_MEANS, [0.1866761, 0.807495, 0.0737528]);
        assert!(wgsl.contains("const LUMENS_PER_WATT: f32 = 683.0;"));
        assert!(wgsl.contains("const L_P: f32 = 5.0;"));
        assert!(wgsl.contains("const KEY: f32 = 0.18;"));
        assert_eq!(LUMENS_PER_WATT, 683.0);
        assert_eq!(PHOTOPIC_LUMINANCE, 5.0);
    }

    #[test]
    fn key_at_the_ends_and_in_the_middle() {
        // K(L) = 1.03 - 2 / (2 + log10(L + 1)), worked out here.
        // K(0) = 1.03 - 1 = 0.03.
        // K(5) = 1.03 - 2 / (2 + log10 6) = 1.03 - 2 / 2.7781512503836434.
        let k5 = 1.03 - 2.0 / 2.778_151_250_383_643_4;
        // K(1) = 1.03 - 2 / (2 + log10 2) = 1.03 - 2 / 2.3010299956639813.
        let k1 = 1.03 - 2.0 / 2.301_029_995_663_981_3;
        // K(0.05) = 1.03 - 2 / (2 + log10 1.05).
        let k005 = 1.03 - 2.0 / (2.0 + 0.021_189_299_069_938_07);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
        assert!(close(exposure_key(0.0), 0.18 * 0.03 / k5));
        assert!(close(exposure_key(0.05), 0.18 * k005 / k5));
        assert!(close(exposure_key(1.0), 0.18 * k1 / k5));
        assert_eq!(exposure_key(5.0), 0.18);
        assert_eq!(exposure_key(1000.0), 0.18);
        assert_eq!(exposure_key(1.0e30), 0.18);
        // The darkest scene sits about 3.4 stops below a bright one.
        let stops = (exposure_key(0.0) / 0.18).log2();
        assert!((stops + 3.37).abs() < 0.01, "{stops}");
        // The key rises with the luminance up to L_p.
        let mut last = exposure_key(0.0);
        for i in 1..=500 {
            let k = exposure_key(f64::from(i) * 0.01);
            assert!(k > last);
            last = k;
        }
        // Just below L_p it meets 0.18.
        assert!((exposure_key(5.0 - 1e-9) - 0.18).abs() < 1e-9);
    }

    #[test]
    fn photopic_luminance_weights_the_bands_by_their_means() {
        assert_eq!(photopic_luminance([0.0; 3]), 0.0);
        let one = photopic_luminance([1.0, 1.0, 1.0]);
        assert!((one - 683.0 * (0.1866761 + 0.807495 + 0.0737528)).abs() < 1e-9);
        assert!((photopic_luminance([0.0, 2.0, 0.0]) - 2.0 * 683.0 * 0.807495).abs() < 1e-9);
    }
}
