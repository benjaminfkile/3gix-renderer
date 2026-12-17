//! The gas pass: gas tiles drawn (`rendering.md` section 9 items 1, 2, and
//! 3; `shaders/gas.wgsl` with `shaders/shade.wgsl`).
//!
//! # Order
//!
//! After the surface pass (surfaces and sheets, which write the depth the
//! gas's lines end at), the volume pass, and the far sprites, and before
//! the view from inside a sheet and exposure. Every frame with shown gas
//! ([`crate::render::scene::GasDraw`]) is drawn in turn from the farthest:
//!
//! 1. its light grid (`cs_light_grid`) and clearance map
//!    (`cs_map_start`, `cs_light_map`), only when not up to date
//!    ([`GridKey`]): per light, the optical depth toward the light per
//!    band (`T_l` the exponential of minus it) at `64 x 64` places per
//!    face and 96 heights, an `Rgba16Float` 3D texture of
//!    `64 L x 64 x 576` texels for `L` lights in use (8 bytes a texel:
//!    18 MiB per light), and the clearance map ("The clearance map"
//!    below), `256 L x 256` texels (512 KiB per light). Made whole when
//!    there are none; made again into a second set [`GRID_PART`] layers
//!    (and the same share of the map's rows) a frame while the old one
//!    serves, and swapped in when done ("The light grid" below);
//! 2. the march (`cs_lattice`) on the lattice of the view ("The lattice"
//!    below) into two `Rgba16Float` 3D textures of `cells x 33` texels
//!    (30 MB together at 1280 x 720): per cell and slice, the gas's own
//!    radiance from the camera to the slice and where along the line it
//!    holds, and the share `T_v` let through;
//! 3. the picture so far copied (8 bytes a pixel, [`GasPass::bytes`]
//!    counts the copy), then one full-screen draw (`fs_composite`) that
//!    writes, per pixel at its own depth, what is behind times the share
//!    plus the gas's radiance, so what is behind the gas (surfaces,
//!    sheets, volumes, the far sprites, and the gas of frames farther
//!    away) is dimmed and the gas's light added. (Two draws with blending
//!    would read the lattice twice: the share is per band, and one blend
//!    of `behind * share + light` per band needs dual-source blending,
//!    which is not in WebGPU's core.) A pixel whose columns disagree
//!    ("The lattice") is listed instead, in a storage buffer of one word a
//!    pixel;
//! 4. the listed pixels marched (`cs_march_args` turns their count into
//!    the work of an indirect dispatch, `cs_march_pixels` marches each
//!    one's line and writes it through a storage view of the picture).
//!
//! The gas itself is read from [`crate::gas::GasVolume`], packed when the
//! gas changes: one filtered read of an `Rgba16Float` 3D texture per four
//! layers gives their densities at a point, bilinear between the tiles'
//! vertices (exactly the rule of `matter-format.md` 14.3) and linear
//! between height levels spaced by [`crate::gas::VOLUME_SPACING`] of the
//! steepest e-folding height (within 1.5 percent of the largest extinction
//! of `GasField::sample`, tested in `gas.rs` on points across face edges).
//! For the example gases of the tests: 41 levels, 8.3 MB.
//!
//! A frame without gas draws nothing here and costs nothing: no pass is
//! begun and nothing is made.
//!
//! # The light arriving at a step sample
//!
//! `E_l = (I / d^2) T_l V` (section 9 item 3). `T_l` is smooth (the gas
//! between the light and the point): its optical depth is read from the
//! light grid, trilinear, and the exponential taken after (the optical
//! depth is far nearer linear between places than `T_l`, which linear
//! filtering overestimates where the line toward the light grazes dense
//! gas). At a grid place whose disc is wholly hidden the line toward the
//! light runs through the matter, where there is no gas, so its optical
//! depth would fall as the line passes lower and drag down the light
//! filtered at partly lit samples beside it; there the gas is read as if
//! no top cut it. (An optical depth held along the light's own lines was
//! tried and is not used: 64 places along a line could not follow a steep
//! line through the dense gas near the matter.)
//!
//! `V` against the frame's own coarse matter comes from the clearance
//! map ("The clearance map"), with no march per sample; against any other
//! frame's matter (two frames in line with a light) from R3's own function
//! (`visible` in `shaders/shade.wgsl`), at each sample, the least of the
//! two. Surfaces use `visible` unchanged.
//!
//! # The clearance map
//!
//! `V` steps from 1 to 0 across a thin curved sheet, so a grid fixed to
//! the body cannot hold it; what R3's rule reads along the line from the
//! point to the light is smooth across that sheet. Per frame and light,
//! over a plane across the light's direction through the center of the
//! ball around the frame's coarse matter (frame axes, the light's
//! direction as the map was made), each texel is the line from the
//! light's center through it (exact for a near light as for a far one):
//! [`MAP_STEPS`] clearances of the coarse matter along the line through
//! the ball (R3's `tops_clearance` or `cell_clearance`), the least, and a
//! parabola through it and its neighbours: the least clearance (signed),
//! where along the line it lies, and the clearance's curvature there. A
//! sample projects its own line to the light onto the plane, reads the
//! texel bilinearly, and applies R3's rule to the clearance along its
//! line as the parabola gives it: the point between the sample and the
//! light where the clearance over the cone radius is least (in closed
//! form), the share of the disc there, curved over one cone radius either
//! side (`curved_share`), and the same snap to 0 and 1. What the map does
//! not hold: along a line, only the one least clearance (a second close
//! pass of the matter nearer the sample is not seen); between texels, the
//! least clearance and where it lies are bilinear; and while the map is
//! being made again, the light it was made for (within [`GRID_TURN`]).
//!
//! # The lattice
//!
//! The gas is marched on a lattice fixed to the camera ([`Lattice`]):
//! square cells of `cell` pixels across the picture, one line (column)
//! through each cell's center, and [`SLICES`] `+ 1` slices along it at
//! the same distances for every line ([`Slices`]): slice 0 where the
//! nearest line can meet the ball around the gas, the last where the
//! farthest leaves it, the first slice no wider than [`TAU_SLICE`] over
//! the gas's largest extinction ([`GasGpu::densest`]) and the rest wider
//! by a constant factor (evenly spaced where that already holds). A
//! column runs from where its line enters the ball to the farthest depth
//! of the pixels that read the cell (the pixels between its center and
//! its neighbours'), or where the line leaves the ball. Between two slices
//! the column is cut into equal steps, as many as the span's optical depth
//! over [`TAU_STEP`], at least one and at most [`SUB_MAX`], so the steps
//! are short where the gas is dense and the line is long where it is thin.
//! A step also climbs at most [`STEP_CLIMB`] of the finest stored height
//! spacing and is at most one quad edge of the gas tiles long, so gas
//! between two samples that both read none (a line from above the
//! highest stored height down to a surface) is not stepped over. Each
//! step is integrated from samples at its two ends: the extinction as an
//! exponential between them (its log mean), the gas's radiance per
//! extinction as their mean. Where the gas begins or ends inside a step
//! (a top, the highest stored height) the edge is found by halving and
//! the gas is read at the edge, as the reference splits its step there.
//!
//! A pixel reads the lattice at its own depth (the surface pass's depth,
//! or the far end of the gas) in the four cells around it: in each, the
//! two slices around the depth at the distances their values hold (a
//! column that ends between two slices stores its end at the next), the
//! share falling exponentially between them; then bilinear between the
//! cells' centers. Because the depth is the pixel's own, an edge of a
//! surface in front of gas stays sharp at full resolution. Before that it
//! compares what the four columns around it give at that depth (behind
//! times share plus radiance, per band): where they differ by more than
//! [`FLAG`] of the largest (and more than [`FLAG_FLOOR`]), the pixel
//! marches its own line with the same slices and steps instead. That is
//! where the gas is a pixel or a few thick (the rim seen from afar), where
//! matter behind the gas ends (a horizon), and where the light's disc is
//! hidden along a sharp band: the cell rule then depends on what is on
//! the screen and not on the picture's size alone. A pixel whose line
//! misses the ball reads nothing; a column whose line misses it, or whose
//! pixels' surfaces lie in front of the gas, marches nothing.
//!
//! The rule of the lattice ([`Lattice::for_gas`]):
//!
//! 1. The finest change of the gas is its smallest stored height spacing
//!    `dh` ([`GasGpu::finest`]), seen at the nearest gas: `D` the
//!    distance from the camera to the ball around the gas, but no less
//!    than `sqrt(2 r dh)` (`r` the smaller radius), the distance at which
//!    a level line from inside the gas has risen by `dh`. It covers
//!    `p = dh / (D * 2 tan(fov_y / 2) / H)` pixels, and the cell may be
//!    half of that: `cell = clamp(floor(p / 2), MIN_CELL, MAX_CELL)`.
//!    Both are 4 now ([`MAX_CELL`] says why), so the cell is 4 pixels:
//!    where the gas is finer on the screen, the pixels march their own
//!    lines (above).
//! 2. The columns times the slices are held to [`STEP_LIMIT`] by widening
//!    the cell.
//!
//! What the lattice does not resolve: where the columns agree within
//! [`FLAG`] the radiance across the picture is linear between cell
//! centers (4 pixels apart), so a change narrower than 8 pixels that the
//! four columns around a pixel do not see (it lies between them and is
//! undone within the cell) is smoothed; along a line, the light added is
//! taken as from even gas between two slices, which is within
//! `TAU_SLICE^2 / 8` where a slice holds at most [`TAU_SLICE`]; a pixel
//! whose depth lies inside a slice holding more marches that slice
//! itself. The tests of `tests/gas_drawn.rs` and
//! `tests/gas_tiles_drawn.rs` give the measured differences.
//!
//! # The light grid
//!
//! Marching toward every light from every step of every pixel is too slow,
//! so the light let through to a point is read from a grid made per frame
//! and light (with the clearance map). It is made again when the gas changes, the lights in use or
//! the frames tested change, or a light has turned by more than 1/512 rad
//! as seen from the frame (`rendering.md` section 4), measured on the
//! directions [`crate::blockers::FrameShade`] gives. Made again, it is
//! made into a second grid a part at a time while the old one serves, so
//! no frame pays the whole grid; the light and camera of each frame are
//! used for that frame's part of the grid, so its parts differ by what the
//! light turned over the 32 frames (the clearance map keeps the light's
//! direction of its first part). While a grid is
//! being made [`GasPass::pending`] is true and the window loops draw
//! again until it is swapped in (`crate::redraw`).

use super::scene::{GasDraw, Scene};
use crate::blockers::FrameShade;
use crate::gas::GasGpu;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Places per face edge of the light grid (`GRID_SIDE` in
/// `shaders/gas.wgsl`). Measured against the reference toward a light at
/// the horizon (`tests/gas_drawn.rs`): 32 places and 24 heights left 7.4
/// percent in the band where the light is partly hidden; 96 places (with
/// 48 heights) moved the pixels just above the edge of the matter only
/// from 5.8 to 5.4 percent.
pub const GRID_SIDE: u32 = 64;
/// Heights of the light grid (`GRID_HEIGHTS` in `shaders/gas.wgsl`),
/// spaced as the square of an even step. Measured: with 48 the pixels
/// just above the edge of the matter toward a light low over it were 5.8
/// percent off (the optical depth toward a light near a point's own
/// horizon changes fastest with height), with 96 they are within 3.
pub const GRID_HEIGHTS: u32 = 96;
/// Texels per edge of a light's clearance map (`MAP_SIDE` in
/// `shaders/gas.wgsl`; module docs, "The clearance map"): over the ball
/// around a frame's coarse matter of radius `r`, lines `2 r / 256` apart;
/// the least clearance changes with the line nearly linearly across the
/// edge of the shade, and bilinear filtering of it is within a few meters
/// over a curved edge of radius `r` (`(2 r / 256)^2 / (8 r)`).
pub const MAP_SIDE: u32 = 256;
/// Clearances read along each line of the clearance map (`MAP_STEPS` in
/// `shaders/gas.wgsl`); a parabola through the least and its neighbours
/// places the least between them. Measured: 256 and 128 give the same
/// differences on every test, 128 costs half as much to make.
pub const MAP_STEPS: u32 = 128;
/// The turn of a light, radians, as seen from the frame, after which its
/// grid is made again (`rendering.md` section 4).
pub const GRID_TURN: f64 = 1.0 / 512.0;
/// Layers of the light grid (of its `6 GRID_HEIGHTS`) made again in one
/// frame while the old grid serves, with the same share of the clearance
/// map's rows: both are made again over 32 frames. Measured on an Apple
/// M4: a light turning all the time adds under 0.5 ms to the worst frame
/// over the steady cost.
pub const GRID_PART: u32 = 18;
/// The format of the gas pass's targets and grid.
const GAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// No blocker is the frame's own (`NO_BLOCKER` in `shaders/gas.wgsl`).
const NO_BLOCKER: u32 = 255;

/// The slices of the lattice besides slice 0. The light and the share are
/// linear between two slices for a pixel that reads the lattice; 32
/// keeps the nearest slices within [`TAU_SLICE`] over the depth range of
/// a camera inside gas whose ball is a thousand times the first slice
/// (the slices then grow by about a quarter each), and the lattice's two
/// textures at [`MIN_CELL`] over 1280 x 720 at 30 MB.
pub const SLICES: u32 = 32;
/// The optical depth the first slice may span at the gas's largest
/// extinction: reading as of even gas between slices is then within
/// `TAU_SLICE^2 / 8` (about 1 percent) of the exponential. A pixel whose
/// depth lies inside a slice holding more (`TAU_SLICE` in
/// `shaders/gas.wgsl`: farther slices are wider, and the gas thickens
/// toward a surface within one) marches that slice itself, from the
/// lattice's reading at the slice before when its columns agree there.
pub const TAU_SLICE: f64 = 0.3;
/// The most optical depth one step of the march spans (`TAU_STEP` in
/// `shaders/gas.wgsl`): the extinction is integrated as an exponential
/// between a step's ends, so the step's error is in how the gas departs
/// from that, which over a quarter of an optical depth is far inside the
/// 5 percent of `rendering.md` section 5 (measured by the tests).
pub const TAU_STEP: f32 = 0.25;
/// The most steps between two slices (`SUB_MAX` in `shaders/gas.wgsl`):
/// a bound against runaway work only, not a setting of the march. The
/// step rules (optical depth, climb, quad edge) decide the steps; a cap
/// of 4, measured against the gases of `tests/gas_drawn.rs`, let a 360 km
/// slice near a frame of radius 3.9e6 m take four 90 km steps across a gas
/// 12 km thick and miss it (`tests/gas_tiles_drawn.rs`).
pub const SUB_MAX: u32 = 64;
/// The most a step of the march may climb, as a share of the gas's
/// smallest stored height spacing ([`GasGpu::finest`]): the density
/// changes by the rule of `matter-format.md` 14.3 between stored heights,
/// and a step that climbs at most half a spacing samples every spacing
/// at least twice (the reference climbs a quarter).
pub const STEP_CLIMB: f64 = 0.5;
/// The share of the picture the four columns around a pixel may differ
/// by, at its depth, before the pixel marches its own line (`FLAG` in
/// `shaders/gas.wgsl`). Bilinear reading between columns that agree
/// within it is off by at most half of it where the columns bracket the
/// truth; on a surface seen from afar near the edge of the disc the four
/// can all read short of the dense gas just above their own surfaces, so
/// it is set by measurement on the GPU tests: 0.06 left 6 percent there,
/// 0.04 keeps every test within the 5 percent of `rendering.md` section 5.
/// Where they differ by more, the pixel marches only if the step between
/// its columns departs from the steps just outside them by more than
/// `FLAG` too (an even gradient is read exactly by bilinear reading), or
/// they differ by more than [`FLAG_WIDE`].
pub const FLAG: f32 = 0.04;
/// The share of the picture the four columns around a pixel may differ
/// by, however even the change, before the pixel marches its own line
/// (`FLAG_WIDE` in `shaders/gas.wgsl`). Measured on the GPU tests: 0.15
/// with a kink limit of `FLAG` keeps every test within 5 percent; 0.2
/// with a kink limit of 0.06 left 8 percent at the rim.
pub const FLAG_WIDE: f32 = 0.15;
/// A difference of pre-exposed radiance below which a pixel never marches
/// (`FLAG_FLOOR` in `shaders/gas.wgsl`): a tenth of one step of an 8-bit
/// picture at the exposure's white of 1 (`render::gpu`, pre-exposure).
pub const FLAG_FLOOR: f32 = 0.0005;
/// The narrowest cell, pixels: the lattice's two textures over 1280 x 720
/// then hold 30 MB ([`SLICES`]); finer gas is marched by the pixels.
pub const MIN_CELL: u32 = 4;
/// The widest cell, pixels. Measured on an Apple M4 at 1280 x 720: with
/// 16-pixel cells near the surface the four columns around a pixel differ
/// by more than [`FLAG`] across smooth changes of the gas and many pixels
/// march (5 to 7 ms); with 4-pixel cells few do and the lattice itself
/// costs under 2 ms.
pub const MAX_CELL: u32 = 4;
/// The most columns times slices a frame's lattice may hold. Measured on
/// an Apple M4 at 1280 x 720 (the cost test of `tests/gas_drawn.rs`, no
/// pixel marching its own line): 57,600 columns of 33 slices cost 1.2 to
/// 3.1 ms with the composite, so this holds the lattice inside the 4 ms
/// of `rendering.md` section 5. Not scaled by the picture: the budget is
/// per frame.
pub const STEP_LIMIT: u64 = 2_500_000;

/// The lattice of the view a frame's gas is marched on (module docs, "The
/// lattice").
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Lattice {
    /// The width and height of a cell, pixels.
    pub cell: u32,
    /// The slices of a column besides slice 0 ([`SLICES`]).
    pub slices: u32,
    /// The cells across and down.
    pub cells: (u32, u32),
}

impl Lattice {
    /// The lattice for `gas` with its frame's center at `origin`
    /// (camera-relative, meters) in a picture of `size` pixels whose half
    /// vertical field has the tangent `tan_y`, by the rule of the module
    /// docs.
    pub fn for_gas(size: (u32, u32), tan_y: f64, gas: &GasGpu, origin: [f64; 3]) -> Lattice {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let pixel = 2.0 * tan_y / f64::from(h);
        let ball = gas.radius_xy.max(gas.radius_z) + gas.highest.max(0.0);
        let dist = (origin[0] * origin[0] + origin[1] * origin[1] + origin[2] * origin[2]).sqrt();
        let horizon = (2.0 * gas.radius_xy.min(gas.radius_z) * gas.finest.max(0.0)).sqrt();
        let nearest = (dist - ball).max(horizon);
        let mut cell = if gas.finest > 0.0 && nearest > 0.0 {
            let pixels = gas.finest / nearest / pixel;
            ((0.5 * pixels).floor() as u32).clamp(MIN_CELL, MAX_CELL)
        } else {
            MAX_CELL
        };
        let count = |c: u32| u64::from(w.div_ceil(c)) * u64::from(h.div_ceil(c));
        while count(cell) * u64::from(SLICES + 1) > STEP_LIMIT && cell < w.max(h) {
            cell += 1;
        }
        Lattice {
            cell,
            slices: SLICES,
            cells: (w.div_ceil(cell), h.div_ceil(cell)),
        }
    }

    /// The cells whose center line meets the ball around `draw`'s gas:
    /// the columns marched (the others store nothing but no gas).
    pub fn cells_meeting(&self, scene: &Scene, draw: &GasDraw, size: (u32, u32)) -> u64 {
        let g = &draw.gas;
        let ball = g.radius_xy.max(g.radius_z) + g.highest.max(0.0);
        let vr = scene.view_rotation;
        let col = |c: usize| {
            [
                f64::from(vr[0][c]),
                f64::from(vr[1][c]),
                f64::from(vr[2][c]),
            ]
        };
        let (right, up, back) = (col(0), col(1), col(2));
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let tan_x = tan_y * f64::from(size.0) / f64::from(size.1.max(1));
        let o = draw.origin;
        let oo = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        let mut n = 0;
        for cy in 0..self.cells.1 {
            let y = 1.0 - (f64::from(cy) + 0.5) * f64::from(self.cell) / f64::from(size.1) * 2.0;
            for cx in 0..self.cells.0 {
                let x =
                    (f64::from(cx) + 0.5) * f64::from(self.cell) / f64::from(size.0) * 2.0 - 1.0;
                let r: [f64; 3] =
                    core::array::from_fn(|k| -back[k] + right[k] * x * tan_x + up[k] * y * tan_y);
                let rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                // The line t r / |r| against the ball around o.
                let b = (r[0] * o[0] + r[1] * o[1] + r[2] * o[2]) / rr.sqrt();
                let disc = b * b - (oo - ball * ball);
                if disc > 0.0 && b + disc.sqrt() > 0.0 {
                    n += 1;
                }
            }
        }
        n
    }
}

/// Where the slices of the lattice lie along every line (module docs):
/// slice `i` at `first + scale (e^(i step) - 1)` meters from the camera.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Slices {
    /// The distance of slice 0, meters.
    pub first: f64,
    /// The scale `a`, meters: the slices are evenly spaced well inside it
    /// and grow by a constant factor well beyond it.
    pub scale: f64,
    /// The step of the logarithm per slice.
    pub step: f64,
}

impl Slices {
    /// The slices for gas whose ball of radius `ball` has its center
    /// `dist` meters from the camera, with the largest extinction
    /// `densest` per meter, in `slices` slices: from where the ball begins
    /// to where it ends, the first no wider than [`TAU_SLICE`] over
    /// `densest` (or an even share of the span, if narrower).
    pub fn new(dist: f64, ball: f64, densest: f64, slices: u32) -> Slices {
        let first = (dist - ball).max(0.0);
        let span = (dist + ball - first).max(1.0);
        let n = f64::from(slices.max(1));
        let even = span / n;
        let widest = if densest > 0.0 {
            TAU_SLICE / densest
        } else {
            even
        };
        // The first slice's width for the scale a, which grows with a
        // up to the even share.
        let width = |a: f64| a * (((1.0 + span / a).ln() / n).exp() - 1.0);
        let (mut lo, mut hi) = (1.0e-9 * span, 100.0 * span);
        if widest < width(hi) {
            for _ in 0..80 {
                let mid = (lo * hi).sqrt();
                if width(mid) < widest {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        }
        let scale = hi;
        Slices {
            first,
            scale,
            step: (1.0 + span / scale).ln() / n,
        }
    }

    /// The distance of slice `i`, meters.
    pub fn distance(&self, i: f64) -> f64 {
        self.first + self.scale * ((i * self.step).exp() - 1.0)
    }
}

/// The count of a frame's gas work ([`GasPass::work`]), for the tests and
/// the cost report.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GasWork {
    /// The lattice's cell width, pixels.
    pub cell: u32,
    /// The slices of a column besides slice 0.
    pub slices: u32,
    /// The cells of the lattice.
    pub cells: u64,
    /// The columns marched, summed over the frames with gas.
    pub marched: u64,
    /// Step samples the lattice runs at the least: columns marched times
    /// the slices plus one. A slice of more optical depth than
    /// [`TAU_STEP`] takes up to [`SUB_MAX`] steps, and the pixels that
    /// march their own lines (module docs) add theirs; neither is counted
    /// here (the GPU time is the measure).
    pub step_samples: u64,
    /// Buffer and texture reads of one full step sample, counted from the
    /// shader's code ([`reads_per_sample`]).
    pub reads_per_sample: u32,
}

/// The buffer and texture reads of one step sample of `gas` with `lights`
/// lights, counted from `shaders/gas.wgsl`: the frame's own top (one
/// blocker header and four corners), the gas's levels, base, spacing and
/// slabs, per light its grid texel, its clearance map texel, its map's
/// direction and the frame's blocker header, one filtered read of the
/// packed gas per four layers, and per layer its 12 constants (the same
/// words for every sample of a face). A light another frame's matter may
/// hide adds R3's `visible` against that frame (up to
/// `blockers::MAX_STEPS` clearance reads of five each).
pub fn reads_per_sample(gas: &GasGpu, lights: usize) -> u32 {
    let n = gas.layers.len() as u32;
    5 + 4 + 4 * lights as u32 + n.div_ceil(4) + 12 * n
}

/// The uniforms of one frame's gas (`GasGlobals` in `shaders/gas.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GasGlobalsGpu {
    origin: [f32; 4],
    ax: [f32; 4],
    ay: [f32; 4],
    az: [f32; 4],
    shape: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    lights: [[f32; 4]; 8],
    shade: [[u32; 4]; 2],
    counts: [u32; 4],
    size: [f32; 4],
    lattice: [u32; 4],
    slices: [f32; 4],
}

/// What a frame's light grid was made for: made again when this differs
/// beyond [`GRID_TURN`] (module docs).
#[derive(Clone, Debug, PartialEq)]
struct GridKey {
    data: usize,
    lights: usize,
    low: f64,
    shade: FrameShade,
    blockers: Vec<u64>,
}

impl GridKey {
    /// True when a grid made for `self` still holds for `now`.
    fn holds(&self, now: &GridKey) -> bool {
        if self.data != now.data
            || self.lights != now.lights
            || self.low != now.low
            || self.blockers != now.blockers
            || self.shade.masks != now.shade.masks
        {
            return false;
        }
        let turned = |a: [f64; 3], b: [f64; 3]| {
            let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            c.clamp(-1.0, 1.0).acos() > GRID_TURN
        };
        for l in 0..self.lights.min(self.shade.own.len()) {
            if turned(self.shade.own[l], now.shade.own[l]) {
                return false;
            }
            let between = self.shade.between[l].iter().zip(&now.shade.between[l]);
            if between.into_iter().any(|(a, b)| (a - b).abs() > GRID_TURN) {
                return false;
            }
        }
        true
    }
}

/// What the pass keeps for one frame's gas.
struct FrameGas {
    data: wgpu::Buffer,
    volume: wgpu::Texture,
    /// The clearance map serving (module docs, "The clearance map").
    map: Option<wgpu::Texture>,
    /// The lights' directions the serving map was made for, and those of
    /// the map being made (`map_dirs`, `map_dirs_next` in the shader).
    dirs: wgpu::Buffer,
    dirs_next: wgpu::Buffer,
    data_of: usize,
    uniform: wgpu::Buffer,
    grid: Option<(wgpu::Texture, usize)>,
    grid_key: Option<GridKey>,
    next: Option<Rebuild>,
    last_drawn: u64,
}

/// A light grid being made again a part at a time ([`GRID_PART`] layers a
/// frame) while the one before serves.
struct Rebuild {
    texture: wgpu::Texture,
    map: wgpu::Texture,
    key: GridKey,
    done: u32,
}

/// The pipelines, the targets, and each frame's buffers of the gas pass
/// (module docs).
pub struct GasPass {
    grid_pipeline: wgpu::ComputePipeline,
    lattice_pipeline: wgpu::ComputePipeline,
    composite_pipeline: wgpu::RenderPipeline,
    args_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    map_start_pipeline: wgpu::ComputePipeline,
    map_pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    /// The list of pixels that march their own line and the work it makes
    /// (`cs_march_args`), kept while the picture's size holds.
    marching: Option<(wgpu::Buffer, wgpu::Buffer, (u32, u32))>,
    lattice: Option<LatticeTargets>,
    behind: Option<(wgpu::Texture, (u32, u32))>,
    frames: BTreeMap<u64, FrameGas>,
    frame: u64,
    /// Light grids begun since the pass was built: made whole, or made
    /// again over several frames ([`GRID_PART`]).
    pub grids_made: u64,
    /// The count of the last frame's work ([`GasWork`]).
    pub work: GasWork,
}

/// The lattice's textures, kept while its size holds.
struct LatticeTargets {
    lattice: Lattice,
    light: wgpu::Texture,
    share: wgpu::Texture,
}

impl LatticeTargets {
    fn bytes(&self) -> u64 {
        grid_bytes(&self.light) + grid_bytes(&self.share)
    }
}

impl GasPass {
    /// The pass's pipelines.
    pub fn new(device: &wgpu::Device) -> GasPass {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gas.wgsl"),
            source: wgpu::ShaderSource::Wgsl(super::gpu::GAS_WGSL.into()),
        });
        let grid_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gas light grid"),
            layout: None,
            module: &module,
            entry_point: Some("cs_light_grid"),
            compilation_options: Default::default(),
            cache: None,
        });
        let lattice_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gas lattice"),
            layout: None,
            module: &module,
            entry_point: Some("cs_lattice"),
            compilation_options: Default::default(),
            cache: None,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gas composite"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_gas"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: super::gpu::RADIANCE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let args_pipeline = compute("cs_march_args");
        let march_pipeline = compute("cs_march_pixels");
        let map_start_pipeline = compute("cs_map_start");
        let map_pipeline = compute("cs_light_map");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gas grid"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        GasPass {
            grid_pipeline,
            lattice_pipeline,
            composite_pipeline,
            args_pipeline,
            march_pipeline,
            map_start_pipeline,
            map_pipeline,
            sampler,
            marching: None,
            lattice: None,
            behind: None,
            frames: BTreeMap::new(),
            frame: 0,
            grids_made: 0,
            work: GasWork::default(),
        }
    }

    /// Bytes the pass holds on the GPU: the lattice, the copy of the
    /// picture, the list of pixels that march, and each frame's packed
    /// gas, light grids (serving and being made), clearance maps, and
    /// buffers.
    pub fn bytes(&self) -> u64 {
        let targets = self.lattice.as_ref().map_or(0, LatticeTargets::bytes);
        let behind = self
            .behind
            .as_ref()
            .map_or(0, |(_, s)| 8 * u64::from(s.0) * u64::from(s.1));
        let frames: u64 = (self.frames.values())
            .map(|f| {
                let v = f.volume.size();
                let next = f
                    .next
                    .as_ref()
                    .map_or(0, |r| grid_bytes(&r.texture) + map_bytes(&r.map));
                let map = f.map.as_ref().map_or(0, map_bytes)
                    + f.dirs.size()
                    + f.dirs_next.size()
                    + f.uniform.size();
                f.data.size()
                    + 8 * u64::from(v.width)
                        * u64::from(v.height)
                        * u64::from(v.depth_or_array_layers)
                    + f.grid.as_ref().map_or(0, |(t, _)| grid_bytes(t))
                    + next
                    + map
            })
            .sum();
        let marching = (self.marching.as_ref()).map_or(0, |(l, a, _)| l.size() + a.size());
        targets + behind + marching + frames
    }

    fn lattice(&mut self, device: &wgpu::Device, lattice: Lattice) -> &LatticeTargets {
        if self.lattice.as_ref().is_none_or(|t| t.lattice != lattice) {
            let make = |label| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: lattice.cells.0,
                        height: lattice.cells.1,
                        depth_or_array_layers: lattice.slices + 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: GAS_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            self.lattice = Some(LatticeTargets {
                lattice,
                light: make("gas lattice light"),
                share: make("gas lattice share"),
            });
        }
        self.lattice.as_ref().expect("made above")
    }

    fn behind(&mut self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::Texture {
        if self.behind.as_ref().is_none_or(|(_, s)| *s != size) {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("gas behind"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: super::gpu::RADIANCE_FORMAT,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            self.behind = Some((t, size));
        }
        self.behind.as_ref().expect("made above").0.clone()
    }

    /// True while a light grid is being made again over several frames
    /// ([`GRID_PART`]): frames must keep coming until it is swapped in
    /// (`crate::redraw`, the window loops), even when nothing else changes.
    pub fn pending(&self) -> bool {
        self.frames.values().any(|f| f.next.is_some())
    }

    /// Draws the gas of `scene` (module docs) into `radiance` (the texture
    /// `radiance_texture`, which can be copied from), the lines ending at
    /// `depth`. `globals` and `blockers` are the surface pass's uniforms
    /// and coarse matter, written for this frame; `size` is the picture's
    /// size and `pre` the pre-exposure. Returns the frames drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        radiance_texture: &wgpu::Texture,
        radiance: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        pre: f32,
    ) -> usize {
        self.frame += 1;
        let frame = self.frame;
        self.work = GasWork::default();
        if scene.gas.is_empty() {
            self.frames.clear();
            self.lattice = None;
            self.behind = None;
            self.marching = None;
            return 0;
        }
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let lattice = (scene.gas.iter())
            .map(|d| Lattice::for_gas(size, tan_y, &d.gas, d.origin))
            .min_by_key(|l| l.cell)
            .expect("gas is not empty");
        let light_count = scene.lights.len().min(crate::light::MAX_LIGHTS);
        let behind = self.behind(device, size);
        if self.marching.as_ref().is_none_or(|(_, _, s)| *s != size) {
            let list = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gas marching pixels"),
                size: 16 + 4 * u64::from(size.0) * u64::from(size.1),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let args = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gas marching work"),
                size: 12,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            self.marching = Some((list, args, size));
        }
        let (list, args, _) = self.marching.clone().expect("made above");
        let behind_view = behind.create_view(&wgpu::TextureViewDescriptor::default());
        let targets = self.lattice(device, lattice);
        let light_view = (targets.light).create_view(&wgpu::TextureViewDescriptor::default());
        let share_view = (targets.share).create_view(&wgpu::TextureViewDescriptor::default());
        self.work.cell = lattice.cell;
        self.work.slices = lattice.slices;
        self.work.cells = u64::from(lattice.cells.0) * u64::from(lattice.cells.1);
        let mut drawn = 0;
        for draw in &scene.gas {
            let id = draw.gas.frame_id;
            let data_of = Arc::as_ptr(&draw.gas) as usize;
            let held = self.frames.get(&id).is_some_and(|f| f.data_of == data_of);
            if !held {
                let data = upload(device, queue, &draw.gas.volume.table);
                let volume = volume_texture(device, queue, &draw.gas.volume);
                let dirs_buffer = || {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gas map directions"),
                        size: 16 * 8,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let (dirs, dirs_next) = (dirs_buffer(), dirs_buffer());
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gas uniform"),
                    size: std::mem::size_of::<GasGlobalsGpu>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.frames.insert(
                    id,
                    FrameGas {
                        data,
                        volume,
                        map: None,
                        dirs,
                        dirs_next,
                        data_of,
                        uniform,
                        grid: None,
                        grid_key: None,
                        next: None,
                        last_drawn: frame,
                    },
                );
            }
            let own = (scene.shade.blockers.iter())
                .position(|b| b.matter.frame_id == id)
                .map_or(NO_BLOCKER, |n| n as u32);
            let shade = scene.shade.frames.get(&id).cloned().unwrap_or_default();
            let mut uniform =
                globals_for(scene, draw, &shade, own, light_count, size, pre, lattice);
            let marched = lattice.cells_meeting(scene, draw, size);
            self.work.marched += marched;
            self.work.step_samples += marched * u64::from(lattice.slices + 1);
            self.work.reads_per_sample = self
                .work
                .reads_per_sample
                .max(reads_per_sample(&draw.gas, light_count));
            let f = self.frames.get_mut(&id).expect("inserted above");
            f.last_drawn = frame;
            let lights = light_count.max(1);
            let key = GridKey {
                data: data_of,
                lights: light_count,
                low: draw.low,
                shade,
                blockers: (scene.shade.blockers.iter())
                    .map(|b| b.matter.frame_id)
                    .collect(),
            };
            // The grid (module docs, "The light grid"): made whole when
            // there is none to serve (or the lights in use changed);
            // otherwise made again into a second grid a part at a time
            // while the old one serves, and swapped in when done.
            let whole = f.grid.as_ref().is_none_or(|(_, n)| *n != lights);
            if whole {
                f.grid = Some((grid_texture(device, lights as u32), lights));
                f.map = Some(map_texture(device, lights as u32));
                f.grid_key = None;
                f.next = None;
            }
            let stale = !f.grid_key.as_ref().is_some_and(|k| k.holds(&key));
            if !whole && stale && f.next.is_none() {
                f.next = Some(Rebuild {
                    texture: grid_texture(device, lights as u32),
                    map: map_texture(device, lights as u32),
                    key: key.clone(),
                    done: 0,
                });
                self.grids_made += 1;
            }
            let layers = 6 * GRID_HEIGHTS;
            // The grid layers made this frame, and into which grid.
            let part = if whole {
                self.grids_made += 1;
                Some((0, layers))
            } else {
                f.next
                    .as_ref()
                    .map(|r| (r.done, (r.done + GRID_PART).min(layers)))
            };
            if let Some((from, to)) = part {
                uniform.counts[2] = from;
                uniform.counts[3] = to;
            }
            queue.write_buffer(&f.uniform, 0, bytemuck::bytes_of(&uniform));
            let volume_view = (f.volume).create_view(&wgpu::TextureViewDescriptor::default());
            let sampler = &self.sampler;
            let group0 = |layout: wgpu::BindGroupLayout| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas globals"),
                    layout: &layout,
                    entries: &[
                        buffer_entry(0, globals),
                        buffer_entry(1, &f.uniform),
                        buffer_entry(2, blockers),
                        buffer_entry(3, &f.data),
                        texture_entry(4, &volume_view),
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            };
            if let Some((from, to)) = part {
                // The clearance map's rows of the same part, into the map
                // being made; its lights' directions taken at its first.
                let map_target = match (&f.next, whole) {
                    (Some(r), false) => &r.map,
                    _ => f.map.as_ref().expect("made above"),
                };
                let map_view = map_target.create_view(&wgpu::TextureViewDescriptor::default());
                let s0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas map start"),
                    layout: &self.map_start_pipeline.get_bind_group_layout(0),
                    entries: &[buffer_entry(0, globals), buffer_entry(1, &f.uniform)],
                });
                let s1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas map start out"),
                    layout: &self.map_start_pipeline.get_bind_group_layout(1),
                    entries: &[buffer_entry(14, &f.dirs_next)],
                });
                let k0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas map"),
                    layout: &self.map_pipeline.get_bind_group_layout(0),
                    entries: &[
                        buffer_entry(0, globals),
                        buffer_entry(1, &f.uniform),
                        buffer_entry(2, blockers),
                    ],
                });
                let k1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas map out"),
                    layout: &self.map_pipeline.get_bind_group_layout(1),
                    entries: &[texture_entry(13, &map_view), buffer_entry(14, &f.dirs_next)],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas clearance map"),
                    timestamp_writes: None,
                });
                if from == 0 {
                    pass.set_pipeline(&self.map_start_pipeline);
                    pass.set_bind_group(0, &s0, &[]);
                    pass.set_bind_group(1, &s1, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let rows = |l: u32| l * MAP_SIDE / layers;
                pass.set_pipeline(&self.map_pipeline);
                pass.set_bind_group(0, &k0, &[]);
                pass.set_bind_group(1, &k1, &[]);
                pass.dispatch_workgroups(
                    (MAP_SIDE * lights as u32).div_ceil(8),
                    (rows(to) - rows(from)).div_ceil(8),
                    1,
                );
                drop(pass);
                if whole {
                    encoder.copy_buffer_to_buffer(&f.dirs_next, 0, &f.dirs, 0, 16 * 8);
                }
                let serving_map = (f.map.as_ref().expect("made above"))
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let target = match (&f.next, whole) {
                    (Some(r), false) => &r.texture,
                    _ => &f.grid.as_ref().expect("made above").0,
                };
                let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
                let out = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas grid out"),
                    layout: &self.grid_pipeline.get_bind_group_layout(1),
                    entries: &[
                        texture_entry(0, &target_view),
                        texture_entry(15, &serving_map),
                        buffer_entry(16, &f.dirs),
                    ],
                });
                let g0 = group0(self.grid_pipeline.get_bind_group_layout(0));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas light grid"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.grid_pipeline);
                pass.set_bind_group(0, &g0, &[]);
                pass.set_bind_group(1, &out, &[]);
                pass.dispatch_workgroups(
                    (GRID_SIDE * lights as u32).div_ceil(4),
                    GRID_SIDE.div_ceil(4),
                    (to - from).div_ceil(4),
                );
                drop(pass);
                if !whole && to >= layers {
                    encoder.copy_buffer_to_buffer(&f.dirs_next, 0, &f.dirs, 0, 16 * 8);
                }
                if whole {
                    f.grid_key = Some(key);
                } else if let Some(r) = f.next.as_mut() {
                    r.done = to;
                    if to >= layers {
                        // Done: swapped in, and drawn from this frame on.
                        let r = f.next.take().expect("held above");
                        f.grid = Some((r.texture, lights));
                        f.map = Some(r.map);
                        f.grid_key = Some(r.key);
                    }
                }
            }
            let grid = &f.grid.as_ref().expect("made above").0;
            let grid_view = grid.create_view(&wgpu::TextureViewDescriptor::default());
            let map_view = (f.map.as_ref().expect("made with the grid"))
                .create_view(&wgpu::TextureViewDescriptor::default());
            let g0 = group0(self.lattice_pipeline.get_bind_group_layout(0));
            let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas lattice"),
                layout: &self.lattice_pipeline.get_bind_group_layout(1),
                entries: &[
                    texture_entry(1, &grid_view),
                    texture_entry(3, depth),
                    texture_entry(4, &light_view),
                    texture_entry(5, &share_view),
                    texture_entry(15, &map_view),
                    buffer_entry(16, &f.dirs),
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas lattice"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.lattice_pipeline);
                pass.set_bind_group(0, &g0, &[]);
                pass.set_bind_group(1, &g1, &[]);
                pass.dispatch_workgroups(
                    lattice.cells.0.div_ceil(8),
                    lattice.cells.1.div_ceil(8),
                    1,
                );
            }
            encoder.copy_texture_to_texture(
                radiance_texture.as_image_copy(),
                behind.as_image_copy(),
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
            // The composite reads the gas's uniform alone in group 0.
            let c0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas composite globals"),
                layout: &self.composite_pipeline.get_bind_group_layout(0),
                entries: &[buffer_entry(1, &f.uniform)],
            });
            let c1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas composite"),
                layout: &self.composite_pipeline.get_bind_group_layout(1),
                entries: &[
                    texture_entry(3, depth),
                    texture_entry(6, &light_view),
                    texture_entry(7, &share_view),
                    texture_entry(9, &behind_view),
                    buffer_entry(10, &list),
                ],
            });
            encoder.clear_buffer(&list, 0, Some(16));
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gas composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: radiance,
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
                pass.set_pipeline(&self.composite_pipeline);
                pass.set_bind_group(0, &c0, &[]);
                pass.set_bind_group(1, &c1, &[]);
                pass.draw(0..3, 0..1);
            }
            // The listed pixels march their own lines (module docs).
            let a1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas marching work"),
                layout: &self.args_pipeline.get_bind_group_layout(1),
                entries: &[buffer_entry(10, &list), buffer_entry(11, &args)],
            });
            let m0 = group0(self.march_pipeline.get_bind_group_layout(0));
            let m1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas marching pixels"),
                layout: &self.march_pipeline.get_bind_group_layout(1),
                entries: &[
                    texture_entry(1, &grid_view),
                    texture_entry(3, depth),
                    texture_entry(9, &behind_view),
                    texture_entry(6, &light_view),
                    texture_entry(7, &share_view),
                    buffer_entry(10, &list),
                    texture_entry(12, radiance),
                    texture_entry(15, &map_view),
                    buffer_entry(16, &f.dirs),
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas marching pixels"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.args_pipeline);
                pass.set_bind_group(1, &a1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.march_pipeline);
                pass.set_bind_group(0, &m0, &[]);
                pass.set_bind_group(1, &m1, &[]);
                pass.dispatch_workgroups_indirect(&args, 0);
            }
            drawn += 1;
        }
        self.frames.retain(|_, f| f.last_drawn == frame);
        drawn
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, words: &[u32]) -> wgpu::Buffer {
    let bytes = (words.len().max(4) * 4) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gas data"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(words));
    buffer
}

/// The packed gas ([`crate::gas::GasVolume`]) as an `Rgba16Float` 3D
/// texture, filtered when read.
fn volume_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    volume: &crate::gas::GasVolume,
) -> wgpu::Texture {
    let [w, h, d] = volume.size();
    let size = wgpu::Extent3d {
        width: w.max(1),
        height: h.max(1),
        depth_or_array_layers: d.max(1),
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas volume"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    if !volume.texels.is_empty() {
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&volume.texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8 * w),
                rows_per_image: Some(h),
            },
            size,
        );
    }
    texture
}

fn grid_texture(device: &wgpu::Device, lights: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas light grid"),
        size: wgpu::Extent3d {
            width: GRID_SIDE * lights,
            height: GRID_SIDE,
            depth_or_array_layers: 6 * GRID_HEIGHTS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// The clearance map of `lights` lights (module docs, "The clearance
/// map"): an `Rgba16Float` texture of `MAP_SIDE L x MAP_SIDE` texels.
fn map_texture(device: &wgpu::Device, lights: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas clearance map"),
        size: wgpu::Extent3d {
            width: MAP_SIDE * lights,
            height: MAP_SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn map_bytes(t: &wgpu::Texture) -> u64 {
    let s = t.size();
    8 * u64::from(s.width) * u64::from(s.height)
}

fn grid_bytes(t: &wgpu::Texture) -> u64 {
    let s = t.size();
    8 * u64::from(s.width) * u64::from(s.height) * u64::from(s.depth_or_array_layers)
}

/// The longest step of the march, meters: the edge of a quad of the gas
/// tiles at [`crate::gas::GAS_LEVEL`] (64 quads over a face edge of a
/// quarter turn of the smaller radius), so every quad a line crosses is
/// sampled. Inside a quad the density is bilinear between its vertices
/// (`matter-format.md` 14.3), which the exponential between a step's ends
/// follows to within the tests' measure. (The reference takes half a quad
/// edge; a full one halves the samples of a line grazing the gas.)
fn longest_step(g: &GasGpu) -> f64 {
    let quads = f64::from(64u32 << crate::gas::GAS_LEVEL);
    let edge = g.radius_xy.min(g.radius_z) * std::f64::consts::FRAC_PI_2 / quads;
    edge.max(1.0)
}

#[allow(clippy::too_many_arguments)]
fn globals_for(
    scene: &Scene,
    draw: &GasDraw,
    shade: &FrameShade,
    own: u32,
    light_count: usize,
    size: (u32, u32),
    pre: f32,
    lattice: Lattice,
) -> GasGlobalsGpu {
    let g = &draw.gas;
    let col = |v: [f64; 3], w: f64| [v[0] as f32, v[1] as f32, v[2] as f32, w as f32];
    let r = draw.rotation;
    let ball = g.radius_xy.max(g.radius_z) + g.highest.max(0.0);
    let o = draw.origin;
    let dist = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
    let slices = Slices::new(dist, ball, g.densest, lattice.slices);
    let vr = scene.view_rotation;
    let tan_y = (0.5 * scene.fov_y).tan();
    let aspect = size.0 as f32 / size.1.max(1) as f32;
    let mut lights = [[0.0f32; 4]; 8];
    for (slot, l) in lights.iter_mut().zip(&draw.lights) {
        *slot = [l[0], l[1], l[2], 0.0];
    }
    let mut masks = [[0u32; 4]; 2];
    for (i, m) in shade.masks.iter().enumerate().take(8) {
        masks[i / 4][i % 4] = *m;
    }
    GasGlobalsGpu {
        origin: col(draw.origin, ball),
        ax: col(r[0], 0.0),
        ay: col(r[1], 0.0),
        az: col(r[2], 0.0),
        shape: [
            g.radius_xy as f32,
            g.radius_z as f32,
            g.highest as f32,
            draw.low.min(g.highest) as f32,
        ],
        forward: [-vr[0][2], -vr[1][2], -vr[2][2], scene.near],
        right: [vr[0][0], vr[1][0], vr[2][0], tan_y * aspect],
        up: [vr[0][1], vr[1][1], vr[2][1], tan_y],
        lights,
        shade: masks,
        counts: [light_count as u32, own, 0, 0],
        size: [size.0 as f32, size.1 as f32, pre, longest_step(g) as f32],
        lattice: [
            lattice.cell,
            lattice.slices,
            lattice.cells.0,
            lattice.cells.1,
        ],
        slices: [
            slices.first as f32,
            slices.scale as f32,
            slices.step as f32,
            (STEP_CLIMB * g.finest).max(1.0) as f32,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gas(radius: f64, highest: f64, finest: f64) -> GasGpu {
        GasGpu {
            frame_id: 1,
            radius_xy: radius,
            radius_z: 0.7 * radius,
            highest,
            finest,
            ..Default::default()
        }
    }

    /// At 1280 x 720 the lattice stays inside the limit for gas of several
    /// sizes seen from inside and from far away, and the cell is never
    /// narrower than [`MIN_CELL`].
    #[test]
    fn the_lattice_keeps_the_step_limit() {
        let size = (1280, 720);
        let tan_y = 0.45f64.tan();
        for (radius, highest, finest) in [
            (3.0e3, 50.0, 5.0),
            (4.0e5, 3.0e4, 2.5e3),
            (9.0e7, 2.0e6, 4.0e4),
        ] {
            let g = gas(radius, highest, finest);
            for away in [0.0, 1.5 * radius, 6.0 * radius, 60.0 * radius] {
                let l = Lattice::for_gas(size, tan_y, &g, [0.0, 0.0, -(radius + away)]);
                let cells = u64::from(l.cells.0) * u64::from(l.cells.1);
                assert!(cells * u64::from(l.slices + 1) <= STEP_LIMIT, "{l:?}");
                assert!((MIN_CELL..=MAX_CELL).contains(&l.cell));
            }
        }
    }

    /// The same gas seen from farther away gets cells no wider.
    #[test]
    fn farther_gas_gets_narrower_cells() {
        let g = gas(4.0e5, 3.0e4, 2.5e3);
        let tan_y = 0.45f64.tan();
        let mut last = u32::MAX;
        for away in [0.0, 1.0e5, 1.0e6, 1.0e7] {
            let l = Lattice::for_gas((1280, 720), tan_y, &g, [4.0e5 + 3.0e4 + away, 0.0, 0.0]);
            assert!(l.cell <= last, "{l:?}");
            last = l.cell;
        }
    }

    /// The slices run from where the ball begins to where it ends, the
    /// first no wider than the optical depth allows, and are even where
    /// that already holds.
    #[test]
    fn the_slices_span_the_ball_and_keep_the_first_thin() {
        for (dist, ball, densest) in [
            (1.0e6, 2.0e6, 1.0e-4),
            (5.0e6, 1.0e6, 1.0e-4),
            (5.0e6, 1.0e6, 1.0e-9),
            (10.0, 1.0e3, 0.5),
        ] {
            let s = Slices::new(dist, ball, densest, SLICES);
            let n = f64::from(SLICES);
            let first = (dist - ball).max(0.0);
            let last = dist + ball;
            assert!((s.distance(0.0) - first).abs() <= 1e-6 * last, "{s:?}");
            assert!((s.distance(n) - last).abs() <= 1e-6 * last, "{s:?}");
            let width = s.distance(1.0) - s.distance(0.0);
            let even = (last - first) / n;
            assert!(width <= (TAU_SLICE / densest).min(even) * 1.0001, "{s:?}");
            if TAU_SLICE / densest >= even {
                assert!(width >= 0.98 * even, "{s:?}");
            }
        }
    }
}
