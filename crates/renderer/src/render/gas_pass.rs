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
//! 1. its optical depth table (`cs_depth_table`, "The optical depth
//!    table" below), only when its gas or its lowest top changes, never
//!    when a light turns; and its clearance map (`cs_map_start`,
//!    `cs_light_map`, "The clearance map" below), `256 L x 256` texels for
//!    `L` lights in use (512 KiB per light), only when not up to date
//!    ([`GridKey`]): made whole when there is none; made again into a
//!    second map [`MAP_PART`] rows a frame while the old one serves, and
//!    swapped in when done;
//! 2. the march (`cs_lattice`) on the lattice of the view ("The lattice"
//!    below) into two `Rgba16Float` 3D textures of `cells x 33` texels
//!    (30 MB together at 1280 x 720) and an `Rg32Uint` texture of where
//!    each column's stretch ends and where its own line meets a surface: per cell and slice, the gas's own
//!    radiance from the camera to the slice and the share `T_v` let
//!    through;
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
//! Steps 1 and the surface lookup ("Surfaces under gas") run in
//! [`GasPass::prepare`], before the surface pass; steps 2 to 4 in
//! [`GasPass::draw`], after it.
//!
//! A frame without gas draws nothing here and costs nothing: no pass is
//! begun and nothing is made (the surface lookup's buffer is 16 bytes and
//! a surface draw reads one word of its model to know it has no gas).
//!
//! # The light arriving at a step sample
//!
//! `E_l = (I / d^2) T_l V` (section 9 item 3). `T_l` is read from the
//! optical depth table ("The optical depth table"), at the sample's own
//! place, height, and direction toward the light.
//!
//! `V` against the frame's own coarse matter comes from the clearance
//! map ("The clearance map"), with no march per sample; against any other
//! frame's matter (two frames in line with a light) from R3's own function
//! (`visible` in `shaders/shade.wgsl`), at each sample, the least of the
//! two. Surfaces use `visible` unchanged.
//!
//! # Light scattered more than once
//!
//! `M` (section 9 items 1 and 6) from the estimate of [`crate::multiple`]
//! (after Hillaire 2020; its module docs hold the method), made on the GPU
//! by `cs_more_table` into a table per frame with gas of the CPU's
//! [`crate::multiple::GPU_SIZE`] ([`MT_PLACES`], [`MT_HEIGHTS`],
//! [`MT_COS`], [`MT_AROUND`]; `Rgba16Float`, 3.0 MiB), laid out as the
//! optical depth table: one workgroup a value, its 64 lines spread over
//! all directions as the CPU's, 24 steps each, the light at each step
//! `T_l` read from the optical depth table (the CPU marches 16 steps
//! toward the light) and `V` the coarse top tested at the CPU's own 16
//! points toward it. Against the CPU's values (`tests/gas_drawn.rs`,
//! `the_table_of_m_matches_the_cpu_on_the_ball`; `tests/gas_tiles_drawn.rs`,
//! `the_table_of_m_matches_the_cpu_over_uneven_tops`): within 0.13 and
//! 0.75 percent. One direction around instead of four would be 4 times
//! less work but is off the four's table by up to 53 percent (mean 2.2)
//! on the uneven example gas, and 32 lines instead of 64 by up to 52
//! (mean 3.3) (`cheaper_forms_of_m_are_measured`): the CPU's form is kept.
//!
//! Made a part a frame, [`MORE_PART`] values (about 1 ms on the machine
//! measured), from its first value whenever the optical depth table is
//! made (the gas or its lowest top changed), never when a light turns: the
//! whole in about 1,540 frames. Until it is complete `M` is 0; the frame
//! after it is, the pass asks for a frame ([`GasPass::pending`]), so the
//! change of light is drawn.
//!
//! The table's values for the frame's lights are resolved
//! (`cs_more_resolve`) into a grid of [`MR_SIDE`] places per face edge and
//! [`MR_HEIGHTS`] heights from the lowest stored height (6.3 MiB), each
//! point the table read at its own place, height, and the light's
//! direction there (the places' lows from a small texture written as the
//! table is made); made when `M` is first drawn and again when a light has
//! turned as the clearance map's rule counts it. A sample then takes one
//! filtered read a light where it took the table's eight (whole frame and
//! rim: `M` added 5.0 and 6.1 ms, now 1.7 and 1.9).
//!
//! At a step sample (`step_gas`: the lattice, the single-pixel march, and
//! the surface lookup's lines, so `E_g` holds `M` too), per light taken
//! (the order and skip rule below: a light skipped adds no `M` read), the
//! resolved grid read at the sample's place and height (one filtered read), times
//! `I / d^2`, times `V` against other frames only (the frame's own matter
//! is in the table; so a light the own matter hides still adds `M`),
//! added as `k_s M`, spread evenly over directions
//! ([`crate::reference::march_line_with`]). Left out by
//! `render::gpu::Renderer::set_more` (for the tests that judge single
//! scattering); on otherwise, in the web API and the native app alike.
//!
//! # Many lights
//!
//! A frame with gas has its eight lights (section 9 item 5), most of them
//! reflections delivering a millionth of the strongest or less. At a step
//! sample (`step_gas`, so also at a line of the surface lookup's build)
//! and at a surface pixel (`ordered_lights` in `shaders/surface.wgsl`),
//! the lights are taken strongest first, in the order of [`light_order`]
//! (what each delivers to the frame's origin with nothing in the way), and
//! the rest are skipped as soon as the irradiance already gathered there
//! is at least 512 times the most all the remaining could deliver there
//! with nothing in the way (each one's intensity times its share over the
//! squared distance), in every band: what is skipped is below 1/512 of
//! what is drawn (the documents' measure of a change that counts). Where
//! the strongest is hidden, the others are taken until one that arrives
//! dominates; a light whose `V` is 0 needs no `T_l` read.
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
//! through each cell's center, and [`SLICES`] `+ 1` slices along the
//! column's own stretch through the gas: from where its line enters the
//! ball around the gas (or the camera, if inside) to the farthest depth
//! of the pixels that read the cell (the pixels between its center and
//! its neighbours'), or where the line leaves the ball. Slice `i` lies at
//! `(i / N)^2` of the stretch (finer at its start, where a line from
//! inside the gas meets the densest gas nearest the camera; a cosine
//! spacing, finer at both ends, was measured no cheaper). Every pixel
//! works out the same stretch for each of its four columns: the start in
//! closed form from the column's line, the end from where the column
//! stored it. Seen from outside, a line crosses a thin gas in one short
//! stretch, and the slices lie there, not at distances from the camera.
//!
//! Between two slices the column is cut into equal steps by the format's
//! own measure: [`STEPS_PER_INTERVAL`] for each stored height the span
//! crosses (between two stored heights the density is an exponential in
//! height, `matter-format.md` 14.3; the heights at the span's ends and
//! middle tell which it crosses, down and back up where its middle lies
//! lowest), none longer than a quad edge of the gas tiles (the gas changes
//! across the surface between vertices), and none spanning more than
//! [`TAU_STEP`] of optical depth; at least one, at most [`SUB_MAX`]. (The
//! optical depth weighted by the share let through was measured and
//! dropped: the light a long step sends can change within it, in the band
//! where the light's disc is partly hidden, more than its optical depth
//! says.) The march of a line stops once less
//! than [`TV_DONE`] is let through in every band. Each step is integrated
//! from samples at its two ends: the extinction as an exponential between
//! them (its log mean), the gas's radiance per extinction as their mean.
//! Where the gas begins or ends inside a step (a top, the highest stored
//! height) the edge is found by halving and the gas is read at the edge,
//! as the reference splits its step there.
//!
//! A pixel reads the lattice at its own depth (the surface pass's depth,
//! or the far end of the gas) in the four cells around it: in each, the
//! two slices of that column's stretch around the depth, the share
//! falling exponentially between them; then bilinear between the cells'
//! centers. A pixel whose line ends at a surface reads each column at
//! where that column's own line meets its surface (stored with the
//! column's end, from the four pixels around its line), so the four are
//! read down to their surfaces alike: at the pixel's distance a column's
//! line can lie tens of kilometers above its own surface where the
//! surface is seen at a slant, short of the densest gas, and all four
//! short alike, which no comparison of the four reveals (measured on the
//! whole body seen from four radii, `tests/gas_drawn.rs`: 8 percent).
//! Because the depth is the pixel's own, an edge of a surface in front of
//! gas stays sharp at full resolution. Before that it compares what the
//! four columns around it give (behind times share plus radiance, per
//! band), as read and also as read at the pixel's own distance: where
//! they differ by more than [`FLAG`] of the largest (and more than
//! [`FLAG_FLOOR`]) in either, and the difference is not an even gradient
//! across the cell (the kink test below, made on each set apart: a
//! slanted surface behind the gas gives an even gradient at the pixel's
//! distance, which bilinear reading follows; judging that set by its
//! difference alone marched most of a surface seen whole, 4.5 ms on the
//! whole frame and on the rim), the pixel
//! marches its own line with the same slices of its own stretch and the
//! same steps instead (cutting it into 8 pieces, as it stores nothing per
//! slice, was measured: 3 to 7 percent off on the streamed tiles). That is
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
//! taken as from even gas between two slices of a stretch. The tests of
//! `tests/gas_drawn.rs` and `tests/gas_tiles_drawn.rs` give the measured
//! differences.
//!
//! # The optical depth table
//!
//! `T_l` is read from a table that does not depend on where the light is
//! (`table_depth` in `shaders/gas.wgsl`), made when the gas or the
//! frame's lowest top changes: per place ([`DT_PLACES`] per face edge,
//! bilinear between them), height above the reference ellipsoid
//! ([`DT_HEIGHTS`], spaced as the square of an even step from the lowest
//! top to the highest stored height), cosine between the direction and
//! the ellipsoid's normal ([`DT_COS`], counted from the cosine of the line
//! from that height tangent to the lowest top, spaced as the cube of an
//! even step, so the sharp change where lines begin to touch the matter
//! lies at the same index at every height), and direction around the
//! normal ([`DT_AROUND`], from the face's own axis laid across the normal,
//! periodic), the logarithm of the optical depth per band from the point
//! to where the line leaves the ball around the gas, integrated through
//! the field from the real point with the frame's coarse top cutting the
//! gas as the reference does. A sample reads it at its own exact cosine
//! and direction for each light: eight filtered reads, any number of
//! lights, nothing made again when a light turns.
//!
//! Its one approximation is how the gas changes between the table's places
//! and around a point between its stored directions, measured on the
//! uneven example gas (`tests/gas_tiles_drawn.rs`, the band where the
//! light is partly hidden): with the mean over four directions and no
//! direction axis 7 percent off (a flattened frame curves differently
//! along its two principal directions, and a grazing line's optical depth follows
//! that), with eight directions under 1.5; doubling the places, heights,
//! or cosines changed nothing. Size `8 x 96 x 32 x 150` texels of 8 bytes,
//! 29.5 MB.

//! # Surfaces under gas
//!
//! `rendering.md` section 9 item 4 on surface tiles, sheets' tops, what
//! lies below a sheet, and cell meshes (`shaders/surface.wgsl`,
//! `under_gas`, `gas_through`, `gas_irradiance`; a draw finds its frame's
//! place among the frames with gas in its model's `morph.z`). Per frame
//! with gas, a header ([`GasPass::surface_light`], [`SL_HEADER`] values:
//! the frame's origin relative to the camera, its radii, its lowest top),
//! written each frame, and a block of the lookup's texture
//! ([`GasPass::surface_texture_view`]: half floats, [`SL_T_SIDE`] texels
//! square, [`SL_LAYERS`] layers a face, 5.1 MB a frame; the layout at
//! `cs_surface_pack` in `shaders/gas.wgsl`), read through the hardware's
//! filter, which interpolates between places as described below (the
//! logarithms of the optical depths and of `E_up`, the heights, and the
//! shape linearly). A pixel takes 8 filtered reads for the gas's light and
//! 3 a light evaluated for `T_l` (it took 120 and 32 reads of a storage
//! buffer). Half floats change no test's number by more than 0.002:
//!
//! - `T_l`: over the coarse tops' own grid ([`SL_T_SIDE`] per face edge),
//!   at the coarse top `h0` and at `h1`, an eighth of the gas above it,
//!   per light the logarithm of the optical depth toward the light, read
//!   from the optical depth table (8 filtered reads each). A surface point
//!   reads it bilinearly between the four places around it, exponential
//!   in height between `h0` and `h1` (a point below the top taken as on
//!   it): 4 x (2 + 6) values per light. Every light's irradiance at the
//!   point is multiplied by it. Read straight from the table at the pixel
//!   instead, and from a table of 9 places per face edge, it gives the
//!   same values to 0.3 percent near the edge of the lit side: the grid
//!   adds nothing measurable there.
//! - `E_g`: over the same grid ([`SL_E_SIDE`] per face edge), at the
//!   coarse top, per band: `E_up`, the gas's light on a surface facing the
//!   ellipsoid's normal `n0` there, and the gas's radiance over directions
//!   as spherical harmonics to the second order in the irradiance form
//!   (each order times its cosine lobe's factor), divided by `E_up`: the
//!   shape (30 values a place). From [`SL_DIRECTIONS`] lines marched by
//!   the gas pass's own march, its steps 8 times coarser (`SL_COARSE`,
//!   24 spans: an integral over directions does not need the view's
//!   steps), evenly in the cosine to `n0` above its plane (4 rings) and
//!   below it (1 ring, ending at the lowest top: a line down does not
//!   cross the body), 6 around it; 32, one group of the GPU's threads (36
//!   cost as much as 64). A point reads `E_up` bilinear in its logarithm
//!   (`E_g` falls exponentially past the edge of the lit side) and the
//!   shape bilinearly, and takes `E_up S(n) / S(n0)`, `S` the shape's sum
//!   at its own normal and at `n0`: exact for `n0`, the second order's
//!   irradiance for a tilted normal (where `max(0, n . F)` lost 5 to 27
//!   percent at 15 degrees away from the light and up to all of it at
//!   30). A point above the coarse top takes the value at the top. The
//!   surface adds `(albedo / pi) E_g`; a sheet's top, and what is below a
//!   sheet, take it through the sheet's `T` along the normal; the mirror
//!   term does not reflect the gas.
//!
//!   The places are made in two passes: the even ones (both indices even,
//!   a grid of 33 per face edge), then the others, each the mean of the
//!   even places around it (`E_up`'s logarithm, the shape) where `E_up`
//!   changes across them by less than `SL_SMOOTH` (0.2 as the ratio's
//!   logarithm) in every band, marched otherwise: only where `E_g` bends,
//!   near the edge of a lit side, is the finer grid marched.
//!
//! Always made a part at a time, [`SL_E_PART`] places of the gas's light
//! grid a frame (a part does not cross from the even places to the
//! others), into a staging buffer of one segment (f32): the light grid,
//! made with the first part, is packed into the texture then
//! (`cs_surface_pack`); the gas's light when complete, the old one serving
//! meanwhile; the first time surfaces
//! go without `E_g` until it is in (34 renders, 68 frames, on the frames
//! measured). Begun again from its first part when the optical depth table
//! or the clearance map is made whole or the segment moved; when the
//! clearance map is made new a part at a time (a light turned
//! [`GRID_TURN`] as seen from the frame), begun when the one being made
//! is done.
//!
//! Measured against the reference (`tests/gas_tiles_drawn.rs`,
//! `surfaces_under_the_gas_match_the_reference` and
//! `the_gas_light_on_a_tilted_surface_matches_the_reference`, the example
//! gases, the three groups the gas views are judged in).

use super::gpu_timer::{GpuTimer, Scope};
use super::scene::{GasDraw, Scene};
use crate::blockers::FrameShade;
use crate::gas::GasGpu;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Texels per edge of a light's clearance map (`MAP_SIDE` in
/// `shaders/gas.wgsl`; module docs, "The clearance map"): over the ball
/// around a frame's coarse matter of radius `r`, lines `2 r / 256` apart;
/// the least clearance changes with the line nearly linearly across the
/// edge of the shade, and bilinear filtering of it is within a few meters
/// over a curved edge of radius `r` (`(2 r / 256)^2 / (8 r)`).
pub const MAP_SIDE: u32 = 256;
/// Places per face edge of the optical depth table (`DT_PLACES` in
/// `shaders/gas.wgsl`; module docs, "The optical depth table").
pub const DT_PLACES: u32 = 5;
/// Heights of the optical depth table (`DT_HEIGHTS`).
pub const DT_HEIGHTS: u32 = 32;
/// Cosines of the optical depth table (`DT_COS`).
pub const DT_COS: u32 = 96;
/// Directions around the normal of the optical depth table (`DT_AROUND`).
pub const DT_AROUND: u32 = 8;
/// Clearances read along each line of the clearance map (`MAP_STEPS` in
/// `shaders/gas.wgsl`); a parabola through the least and its neighbours
/// places the least between them. Measured: 256 and 128 give the same
/// differences on every test, 128 costs half as much to make.
pub const MAP_STEPS: u32 = 128;
/// The turn of a light, radians, as seen from the frame, after which its
/// clearance map is made again (`rendering.md` section 4).
pub const GRID_TURN: f64 = 1.0 / 512.0;
/// Rows of the clearance map (of its [`MAP_SIDE`]) made again in one frame
/// while the old map serves: the map is made again over 32 frames.
pub const MAP_PART: u32 = 8;
/// Places per face edge of the surface lookup's light grid (`SL_T_SIDE`
/// in the shaders; module docs, "Surfaces under gas"): the coarse tops'
/// own grid.
pub const SL_T_SIDE: u32 = 65;
/// Values per place of the light grid (`SL_T_STRIDE`): the heights `h0`
/// and `h1`, and per light the logarithm of the optical depth per band at
/// each.
pub const SL_T_STRIDE: u32 = 2 + 6 * crate::light::MAX_LIGHTS as u32;
/// Places per face edge of the surface lookup's grid of the gas's light
/// (`SL_E_SIDE`): the light grid's own. 33 leaves 10 to 16 percent past
/// the edge of the lit side, where `E_g` bends faster than its spacing.
pub const SL_E_SIDE: u32 = 65;
/// Places of the gas's light grid made in one frame (module docs,
/// "Surfaces under gas"): under 1 ms of GPU time on the machine measured
/// (an Apple M4), a whole lookup in 66 frames.
pub const SL_E_PART: u32 = 384;
/// Values per place of the gas's light grid (`SL_E_STRIDE`): per band
/// `E_up` and the 9 values of the shape (module docs, "Surfaces under
/// gas").
pub const SL_E_STRIDE: u32 = 30;
/// Values of the header of a frame's surface lookup (`SL_HEADER`).
pub const SL_HEADER: u32 = 8;
/// Directions marched per place of the gas's light grid (`(SL_UP +
/// SL_DOWN) x SL_TURNS` in `shaders/gas.wgsl`).
pub const SL_DIRECTIONS: u32 = 64;
/// Layers a face of the surface lookup's texture (`SL_LAYERS`): the light
/// grid's heights, two a light for its optical depths, and 8 for the gas's
/// light (module docs, "Surfaces under gas").
pub const SL_LAYERS: u32 = 1 + 2 * crate::light::MAX_LIGHTS as u32 + 8;
/// Places of the optical depth table (of its `6 x DT_PLACES^2`) made in
/// one frame when it is made again (module docs, "The optical depth
/// table"): the whole in 19 frames.
pub const DT_PART: u32 = 8;
/// The table of light scattered more than once (`MT_*` in
/// `shaders/gas.wgsl`; module docs, "Light scattered more than once"):
/// [`crate::multiple::GPU_SIZE`]'s place nodes per face edge.
pub const MT_PLACES: u32 = 8;
/// Its height nodes.
pub const MT_HEIGHTS: u32 = 16;
/// Its nodes of the light's cosine from the normal.
pub const MT_COS: u32 = 16;
/// Its nodes of the light's direction around the normal.
pub const MT_AROUND: u32 = 4;
/// Its values (one workgroup of 64 lines each to make).
pub const MT_VALUES: u32 = 6 * MT_PLACES * MT_PLACES * MT_AROUND * MT_HEIGHTS * MT_COS;
/// `M` resolved for the frame's lights (`MR_*` in the shader): places per
/// face edge.
pub const MR_SIDE: u32 = 32;
/// Its heights.
pub const MR_HEIGHTS: u32 = 16;
/// Values of it made in one frame: about 1 ms of GPU time on the machine
/// measured (module docs).
pub const MORE_PART: u32 = 256;
/// Values of one frame's staging buffer of the surface lookup.
pub const SURFACE_SEGMENT: u32 =
    SL_HEADER + 6 * SL_T_SIDE * SL_T_SIDE * SL_T_STRIDE + 6 * SL_E_SIDE * SL_E_SIDE * SL_E_STRIDE;
/// The format of the gas pass's targets and tables.
const GAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// No blocker is the frame's own (`NO_BLOCKER` in `shaders/gas.wgsl`).
const NO_BLOCKER: u32 = 255;

/// The slices of a column's stretch besides slice 0: 32 keeps the
/// lattice's two textures at [`MIN_CELL`] over 1280 x 720 at 30 MB.
pub const SLICES: u32 = 32;
/// The most optical depth one step of the march spans (`TAU_STEP` in
/// `shaders/gas.wgsl`): the extinction is integrated as an exponential
/// between a step's ends, so the step's error is in how the gas departs
/// from that, which over a quarter of an optical depth is far inside the
/// 5 percent of `rendering.md` section 5 (measured by the tests).
pub const TAU_STEP: f32 = 0.25;
/// Steps per stored height interval a span crosses (`STEPS_PER_INTERVAL`
/// in `shaders/gas.wgsl`): the density is an exponential in height between
/// two stored heights, which the exponential between a step's ends follows
/// when each interval has a step inside it; two leave room for where the
/// rule changes at a stored height.
pub const STEPS_PER_INTERVAL: f32 = 2.0;
/// The share let through, in every band, below which a line's march stops
/// (`TV_DONE`): what lies farther changes its picture by less than this
/// share of its own light, a quarter of an 8-bit step.
pub const TV_DONE: f32 = 1.0 / 1024.0;
/// The most steps between two slices (`SUB_MAX` in `shaders/gas.wgsl`):
/// a bound against runaway work only, not a setting of the march. The
/// step rules (stored heights crossed, optical depth, quad edge) decide
/// the steps; a cap
/// of 4, measured against the gases of `tests/gas_drawn.rs`, let a 360 km
/// slice near a frame of radius 3.9e6 m take four 90 km steps across a gas
/// 12 km thick and miss it (`tests/gas_tiles_drawn.rs`).
pub const SUB_MAX: u32 = 64;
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

    /// This lattice with its cell times `scale` (1: itself), for a
    /// measurement only ([`GasPass::lattice_scale`]).
    pub fn scaled(self, scale: f64, size: (u32, u32)) -> Lattice {
        if scale == 1.0 {
            return self;
        }
        let cell = ((f64::from(self.cell) * scale).round() as u32).max(1);
        Lattice {
            cell,
            slices: self.slices,
            cells: (size.0.div_ceil(cell), size.1.div_ceil(cell)),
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
/// slabs, per light eight filtered reads of the optical depth table, its
/// clearance map texel, its map's direction and the frame's blocker
/// header, one filtered read of the packed gas per four layers, and per
/// layer its 12 constants (the same words for every sample of a face). A
/// span between two slices also reads each layer's stored heights once
/// (`heights_crossed`). A light another frame's matter may
/// hide adds R3's `visible` against that frame (up to
/// `blockers::MAX_STEPS` clearance reads of five each).
pub fn reads_per_sample(gas: &GasGpu, lights: usize) -> u32 {
    let n = gas.layers.len() as u32;
    5 + 4 + 11 * lights as u32 + n.div_ceil(4) + 12 * n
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
    depth: [f32; 4],
    /// x: the order the lights are taken in ([`light_order`]).
    order: [u32; 4],
    /// Light scattered more than once: x 1 when its table is made and `M`
    /// is drawn; y the first value of the table made this frame; z the
    /// lowest stored height (module docs, "Light scattered more than
    /// once").
    more: [f32; 4],
}

/// What a frame's clearance map was made for: made again when this differs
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
    /// The optical depth table (module docs, "The optical depth table"),
    /// and the lowest coarse top it was made for.
    table: wgpu::Texture,
    table_low: Option<f64>,
    /// The gas changed since the table was made (a new pack): it is made
    /// again a part at a time into `table_next` (its lowest top and the
    /// places done) while the old one serves.
    table_stale: bool,
    table_next: Option<(wgpu::Texture, f64, u32)>,
    /// The clearance map serving (module docs, "The clearance map").
    map: Option<wgpu::Texture>,
    /// The lights' directions the serving map was made for, and those of
    /// the map being made (`map_dirs`, `map_dirs_next` in the shader).
    dirs: wgpu::Buffer,
    dirs_next: wgpu::Buffer,
    data_of: usize,
    uniform: wgpu::Buffer,
    /// The lights the clearance map was made for.
    map_lights: usize,
    grid_key: Option<GridKey>,
    next: Option<Rebuild>,
    last_drawn: u64,
    /// The first value of the segment of [`GasPass::surface_light`] its
    /// surface lookup was made into, if made.
    surface_for: Option<u32>,
    /// The surface lookup being made again a part at a time: the next
    /// place of the gas's light grid to make, and whether to begin again
    /// when done (the clearance map was made new meanwhile).
    surface_next: Option<u32>,
    surface_again: bool,
    /// The segment the lookup being made is for.
    surface_making: Option<u32>,
    /// Where the surface lookup is made before it is copied into the
    /// frame's segment (one segment's size, made with the first lookup).
    staging: Option<wgpu::Buffer>,
    /// The table of light scattered more than once (module docs, "Light
    /// scattered more than once"), the next value of it to make while it
    /// is made a part a frame, and whether it is complete (and drawn).
    more: wgpu::Texture,
    /// The table's lows, one a place node (`more_lows` in the shader).
    more_lows: wgpu::Texture,
    /// `M` resolved for the frame's lights (`more_lit` in the shader), and
    /// the lights it was made for.
    more_lit: wgpu::Texture,
    more_lit_for: Option<GridKey>,
    /// Where the table of M and its lows are made, swapped in when
    /// complete (the old serving meanwhile), and whether it is to be begun
    /// again (the optical depth table it reads was made new).
    more_build: wgpu::Texture,
    more_lows_build: wgpu::Texture,
    more_restart: bool,
    more_next: Option<u32>,
    more_ready: bool,
    more_shown: bool,
}

/// A clearance map being made again a part at a time ([`MAP_PART`] rows a
/// frame) while the one before serves.
struct Rebuild {
    map: wgpu::Texture,
    key: GridKey,
    done: u32,
}

/// The pipelines, the targets, and each frame's buffers of the gas pass
/// (module docs).
pub struct GasPass {
    lattice_pipeline: wgpu::ComputePipeline,
    composite_pipeline: wgpu::RenderPipeline,
    args_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    map_start_pipeline: wgpu::ComputePipeline,
    map_pipeline: wgpu::ComputePipeline,
    table_pipeline: wgpu::ComputePipeline,
    depth_lookup_pipeline: wgpu::ComputePipeline,
    gas_lookup_pipeline: wgpu::ComputePipeline,
    pack_pipeline: wgpu::ComputePipeline,
    more_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
    /// Whether `M` is drawn (on but in the tests that leave it out,
    /// `render::gpu::Renderer::set_more`).
    pub more_on: bool,
    /// For a measurement only (`render::gpu::Renderer::set_lattice_scale`):
    /// the lattice's cell times this; 1 otherwise.
    pub lattice_scale: f64,
    sampler: wgpu::Sampler,
    /// The surface lookup's header of every frame with gas, [`SL_HEADER`]
    /// values each (module docs, "Surfaces under gas"); 16 bytes when no
    /// frame has gas.
    surface: wgpu::Buffer,
    /// The surface lookup of every frame with gas (module docs, "Surfaces
    /// under gas"): [`SL_T_SIDE`] texels a frame side by side in x,
    /// [`SL_LAYERS`] layers a face; one texel when no frame has gas.
    surface_texture: wgpu::Texture,
    /// The segments [`GasPass::surface`] holds.
    surface_count: usize,
    /// Surface lookups made since the pass was built.
    pub lookups_made: u64,
    /// Values of the tables of light scattered more than once made since
    /// the pass was built.
    pub more_made: u64,
    /// The list of pixels that march their own line and the work it makes
    /// (`cs_march_args`), kept while the picture's size holds.
    marching: Option<(wgpu::Buffer, wgpu::Buffer, (u32, u32))>,
    lattice: Option<LatticeTargets>,
    behind: Option<(wgpu::Texture, (u32, u32))>,
    frames: BTreeMap<u64, FrameGas>,
    frame: u64,
    /// Clearance maps begun since the pass was built: made whole, or made
    /// again over several frames ([`MAP_PART`]).
    pub grids_made: u64,
    /// The count of the last frame's work ([`GasWork`]).
    pub work: GasWork,
}

/// The lattice's textures, kept while its size holds.
struct LatticeTargets {
    lattice: Lattice,
    light: wgpu::Texture,
    share: wgpu::Texture,
    /// Where each column's stretch ends (`column_end` in the shader).
    end: wgpu::Texture,
}

impl LatticeTargets {
    fn bytes(&self) -> u64 {
        grid_bytes(&self.light) + grid_bytes(&self.share) + map_bytes(&self.end)
    }
}

impl GasPass {
    /// The pass's pipelines.
    pub fn new(device: &wgpu::Device) -> GasPass {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gas.wgsl"),
            source: wgpu::ShaderSource::Wgsl(super::gpu::GAS_WGSL.into()),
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
        let table_pipeline = compute("cs_depth_table");
        let depth_lookup_pipeline = compute("cs_surface_depth");
        let gas_lookup_pipeline = compute("cs_surface_gas");
        let pack_pipeline = compute("cs_surface_pack");
        let more_pipeline = compute("cs_more_table");
        let resolve_pipeline = compute("cs_more_resolve");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gas grid"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let surface_texture = surface_texture(device, 0);
        GasPass {
            pack_pipeline,
            more_pipeline,
            resolve_pipeline,
            more_on: true,
            lattice_scale: 1.0,
            surface_texture,
            lattice_pipeline,
            composite_pipeline,
            args_pipeline,
            march_pipeline,
            map_start_pipeline,
            map_pipeline,
            table_pipeline,
            depth_lookup_pipeline,
            gas_lookup_pipeline,
            sampler,
            surface: surface_buffer(device, 0),
            surface_count: 0,
            lookups_made: 0,
            more_made: 0,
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
    /// gas, optical depth table, clearance maps (serving and being made), and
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
                let next = f.next.as_ref().map_or(0, |r| map_bytes(&r.map));
                let map = grid_bytes(&f.table)
                    + f.map.as_ref().map_or(0, map_bytes)
                    + f.dirs.size()
                    + f.dirs_next.size()
                    + f.uniform.size()
                    + f.staging.as_ref().map_or(0, wgpu::Buffer::size)
                    + grid_bytes(&f.more)
                    + grid_bytes(&f.more_lit)
                    + 4 * u64::from(6 * MT_PLACES * MT_PLACES);
                f.data.size()
                    + 8 * u64::from(v.width)
                        * u64::from(v.height)
                        * u64::from(v.depth_or_array_layers)
                    + next
                    + map
            })
            .sum();
        let marching = (self.marching.as_ref()).map_or(0, |(l, a, _)| l.size() + a.size());
        targets + behind + marching + frames + self.surface.size()
    }

    /// The surface lookup's buffer, read by the surface pass (binding 3 of
    /// its group 0).
    pub fn surface_light(&self) -> &wgpu::Buffer {
        &self.surface
    }

    /// The surface lookup's texture, read by the surface pass (binding 4
    /// of its group 0, filtered by [`GasPass::lookup_sampler`]).
    pub fn surface_texture_view(&self) -> wgpu::TextureView {
        self.surface_texture
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
    }

    /// Frame `frame`'s table of light scattered more than once, once
    /// complete (module docs, "Light scattered more than once").
    pub fn more_table(&self, frame: u64) -> Option<&wgpu::Texture> {
        (self.frames.get(&frame))
            .filter(|f| f.more_ready)
            .map(|f| &f.more)
    }

    /// The list of pixels the last frame marched along their own lines
    /// (its first word their count), for the tests.
    pub fn marching_list(&self) -> Option<&wgpu::Buffer> {
        self.marching.as_ref().map(|(l, _, _)| l)
    }

    /// The filtering sampler the surface pass reads the lookup with.
    pub fn lookup_sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Holds `count` segments in the surface lookup's buffer; true when it
    /// was made again.
    fn surface_segments(&mut self, device: &wgpu::Device, count: usize) -> bool {
        if count == self.surface_count {
            return false;
        }
        self.surface = surface_buffer(device, count);
        self.surface_texture = surface_texture(device, count);
        self.surface_count = count;
        true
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
            let end = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("gas lattice column ends"),
                size: wgpu::Extent3d {
                    width: lattice.cells.0,
                    height: lattice.cells.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            self.lattice = Some(LatticeTargets {
                lattice,
                light: make("gas lattice light"),
                share: make("gas lattice share"),
                end,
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

    /// True while a clearance map is being made again over several frames
    /// ([`MAP_PART`]): frames must keep coming until it is swapped in
    /// (`crate::redraw`, the window loops), even when nothing else changes.
    pub fn pending(&self) -> bool {
        (self.frames.values()).any(|f| {
            f.next.is_some()
                || f.surface_next.is_some()
                || f.table_next.is_some()
                || (self.more_on && (!f.more_shown || f.more_next.is_some()))
        })
    }

    /// Readies the gas of `scene` before the surface pass (module docs,
    /// "Order" steps 1 and "Surfaces under gas"): each frame's packed gas,
    /// optical depth table, clearance map, and surface lookup, and its
    /// uniform. `globals` and `blockers` are the surface pass's uniforms
    /// and coarse matter, written for this frame; `size` is the picture's
    /// size and `pre` the pre-exposure. Returns true when the surface
    /// lookup's buffer was made again (the surface pass's bind group must
    /// then be made again, [`GasPass::surface_light`]).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        size: (u32, u32),
        pre: f32,
        timer: &GpuTimer,
    ) -> bool {
        self.frame += 1;
        let frame = self.frame;
        self.work = GasWork::default();
        if scene.gas.is_empty() {
            self.frames.clear();
            self.lattice = None;
            self.behind = None;
            self.marching = None;
            return self.surface_segments(device, 0);
        }
        let remade = self.surface_segments(device, scene.gas.len());
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let lattice = (scene.gas.iter())
            .map(|d| Lattice::for_gas(size, tan_y, &d.gas, d.origin))
            .min_by_key(|l| l.cell)
            .expect("gas is not empty")
            .scaled(self.lattice_scale, size);
        let light_count = scene.lights.len().min(crate::light::MAX_LIGHTS);
        for draw in &scene.gas {
            let id = draw.gas.frame_id;
            let data_of = Arc::as_ptr(&draw.gas) as usize;
            let held = self.frames.get(&id).is_some_and(|f| f.data_of == data_of);
            let kept = !held && self.frames.contains_key(&id);
            if kept {
                let f = self.frames.get_mut(&id).expect("held above");
                // A new pack of a frame already held (gas tiles arrived):
                // everything else is kept and made again a part at a time,
                // the old serving, so nothing lands whole in one frame.
                f.data = upload(device, queue, &draw.gas.volume.table);
                f.volume = volume_texture(device, queue, &draw.gas.volume);
                f.data_of = data_of;
                f.table_stale = true;
            } else if !held {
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
                        table: table_texture(device),
                        table_low: None,
                        table_stale: false,
                        table_next: None,
                        map: None,
                        dirs,
                        dirs_next,
                        data_of,
                        uniform,
                        map_lights: 0,
                        grid_key: None,
                        next: None,
                        last_drawn: frame,
                        surface_for: None,
                        surface_next: None,
                        surface_again: false,
                        surface_making: None,
                        staging: None,
                        more: more_texture(device),
                        more_lows: lows_texture(device),
                        more_lit: device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("gas M for the lights"),
                            size: wgpu::Extent3d {
                                width: MR_SIDE,
                                height: MR_SIDE,
                                depth_or_array_layers: 8 * 6 * MR_HEIGHTS,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D3,
                            format: GAS_FORMAT,
                            usage: wgpu::TextureUsages::STORAGE_BINDING
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        }),
                        more_lit_for: None,
                        more_build: more_texture(device),
                        more_lows_build: lows_texture(device),
                        more_restart: false,
                        more_next: Some(0),
                        more_ready: false,
                        more_shown: false,
                    },
                );
            }
            let own = (scene.shade.blockers.iter())
                .position(|b| b.matter.frame_id == id)
                .map_or(NO_BLOCKER, |n| n as u32);
            let shade = scene.shade.frames.get(&id).cloned().unwrap_or_default();
            let mut uniform =
                globals_for(scene, draw, &shade, own, light_count, size, pre, lattice);
            let first = surface_first_of(scene, id);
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
            // The clearance map (module docs, "The clearance map"): made
            // whole when there is none to serve (or the lights in use
            // changed); otherwise made again into a second map a part at a
            // time while the old one serves, and swapped in when done.
            let whole = f.map.is_none() || f.map_lights != lights;
            if whole {
                f.map = Some(map_texture(device, lights as u32));
                f.map_lights = lights;
                f.grid_key = None;
                f.next = None;
            }
            let stale = !f.grid_key.as_ref().is_some_and(|k| k.holds(&key));
            if !whole && stale && f.next.is_none() {
                f.next = Some(Rebuild {
                    map: map_texture(device, lights as u32),
                    key: key.clone(),
                    done: 0,
                });
                self.grids_made += 1;
            }
            let layers = MAP_SIDE;
            // The map's rows made this frame, and into which map.
            let part = if whole {
                self.grids_made += 1;
                Some((0, layers))
            } else {
                f.next
                    .as_ref()
                    .map(|r| (r.done, (r.done + MAP_PART).min(layers)))
            };
            if let Some((from, to)) = part {
                uniform.counts[2] = from;
                uniform.counts[3] = to;
            }
            // Light scattered more than once: made again from its first
            // value when the gas or its lowest top changes (with the
            // optical depth table, which it reads); M drawn once complete.
            if f.more_restart {
                f.more_next = Some(0);
                f.more_restart = false;
            }
            // The optical depth table: whole the first time; when the gas or
            // its lowest top changes after, made again a part at a time
            // ([`DT_PART`] places a frame) into a second table while the old
            // serves, then swapped in.
            let first_table = f.table_low.is_none();
            if !first_table
                && (f.table_stale || f.table_low != Some(draw.low))
                && (f.table_stale || f.table_next.as_ref().is_none_or(|n| n.1 != draw.low))
            {
                f.table_next = Some((table_texture(device), draw.low, 0));
                f.table_stale = false;
            }
            let places = 6 * DT_PLACES * DT_PLACES;
            let table_part = if first_table {
                Some((0, places))
            } else {
                (f.table_next.as_ref()).map(|n| (n.2, (n.2 + DT_PART).min(places)))
            };
            uniform.more[3] = table_part.map_or(0, |p| p.0) as f32;
            let more_part =
                (f.more_next.filter(|_| self.more_on)).map(|p| (p, (p + MORE_PART).min(MT_VALUES)));
            uniform.more[0] = f32::from(u8::from(self.more_on && f.more_ready));
            uniform.more[1] = more_part.map_or(0, |p| p.0) as f32;
            // The first frame that draws M makes the surface lookup again
            // (a part a frame, the old one serving), so E_g holds M too.
            let more_arrived = self.more_on && f.more_ready && !f.more_shown;
            if self.more_on && f.more_ready {
                f.more_shown = true;
            }
            queue.write_buffer(&f.uniform, 0, bytemuck::bytes_of(&uniform));

            let lit_table_view = (f.more_lit).create_view(&wgpu::TextureViewDescriptor::default());
            let more_table_view = (f.more).create_view(&wgpu::TextureViewDescriptor::default());
            let lows_table_view =
                (f.more_lows).create_view(&wgpu::TextureViewDescriptor::default());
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
            // The surface lookup is made whole when the table or the map is
            // made whole; when the map is made new a part at a time, it is
            // made again a part at a time too, the old one serving.
            let mut table_made = false;
            if let Some((from, to)) = table_part {
                // The optical depth table's places of this frame: made when
                // the gas or the frame's lowest top changes, never when a
                // light turns.
                let target = match (&f.table_next, first_table) {
                    (Some(n), false) => n.0.create_view(&wgpu::TextureViewDescriptor::default()),
                    _ => f.table.create_view(&wgpu::TextureViewDescriptor::default()),
                };
                let t0 = group0(self.table_pipeline.get_bind_group_layout(0));
                let t1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas optical depth table out"),
                    layout: &self.table_pipeline.get_bind_group_layout(1),
                    entries: &[texture_entry(20, &target)],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas optical depth table"),
                    timestamp_writes: timer.scope_compute(Scope::GasLookups),
                });
                pass.set_pipeline(&self.table_pipeline);
                pass.set_bind_group(0, &t0, &[]);
                pass.set_bind_group(1, &t1, &[]);
                pass.dispatch_workgroups(
                    (DT_AROUND * DT_COS).div_ceil(8),
                    DT_HEIGHTS.div_ceil(8),
                    to - from,
                );
                drop(pass);
                if first_table {
                    f.table_low = Some(draw.low);
                    table_made = true;
                } else if let Some(n) = f.table_next.as_mut() {
                    n.2 = to;
                    if to >= places {
                        let (t, low, _) = f.table_next.take().expect("held above");
                        f.table = t;
                        f.table_low = Some(low);
                        table_made = true;
                        // The table of M reads it: begun again, the old
                        // serving.
                        f.more_restart = true;
                    }
                }
            }
            let table_view = (f.table).create_view(&wgpu::TextureViewDescriptor::default());
            let mut lookup_whole = table_made;
            let mut lookup_stale = more_arrived;
            if let Some((from, to)) = more_part {
                let more_view = f
                    .more_build
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let lows_view = f
                    .more_lows_build
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let m0 = group0(self.more_pipeline.get_bind_group_layout(0));
                let m1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas table of light scattered more than once"),
                    layout: &self.more_pipeline.get_bind_group_layout(1),
                    entries: &[
                        texture_entry(19, &table_view),
                        texture_entry(26, &more_view),
                        texture_entry(28, &lows_view),
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas table of light scattered more than once"),
                    timestamp_writes: timer.scope_compute(Scope::GasLookups),
                });
                pass.set_pipeline(&self.more_pipeline);
                pass.set_bind_group(0, &m0, &[]);
                pass.set_bind_group(1, &m1, &[]);
                pass.dispatch_workgroups(to - from, 1, 1);
                drop(pass);
                self.more_made += u64::from(to - from);
                if to >= MT_VALUES {
                    // Complete: swapped in, drawn from the next frame on
                    // (which makes the lights' grid and the surface lookup
                    // again).
                    f.more_next = None;
                    std::mem::swap(&mut f.more, &mut f.more_build);
                    std::mem::swap(&mut f.more_lows, &mut f.more_lows_build);
                    f.more_ready = true;
                    f.more_shown = false;
                    f.more_lit_for = None;
                } else {
                    f.more_next = Some(to);
                }
            }
            // M resolved for the lights: made when M is first drawn and
            // again when a light has turned as the clearance map's rule
            // counts it (module docs).
            let lit_stale = !f.more_lit_for.as_ref().is_some_and(|k| k.holds(&key));
            if uniform.more[0] > 0.5 && lit_stale {
                let more_view = f.more.create_view(&wgpu::TextureViewDescriptor::default());
                let lows_view = f
                    .more_lows
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let lit_view = f
                    .more_lit
                    .create_view(&wgpu::TextureViewDescriptor::default());
                // It reads the gas's uniform and the filtering sampler alone.
                let r0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas M for the lights, globals"),
                    layout: &self.resolve_pipeline.get_bind_group_layout(0),
                    entries: &[
                        buffer_entry(1, &f.uniform),
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                });
                let r1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas M for the lights"),
                    layout: &self.resolve_pipeline.get_bind_group_layout(1),
                    entries: &[
                        texture_entry(25, &more_view),
                        texture_entry(27, &lows_view),
                        texture_entry(30, &lit_view),
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas M for the lights"),
                    timestamp_writes: timer.scope_compute(Scope::GasLookups),
                });
                pass.set_pipeline(&self.resolve_pipeline);
                pass.set_bind_group(0, &r0, &[]);
                pass.set_bind_group(1, &r1, &[]);
                pass.dispatch_workgroups(
                    MR_SIDE.div_ceil(8),
                    MR_SIDE.div_ceil(8),
                    8 * 6 * MR_HEIGHTS,
                );
                drop(pass);
                f.more_lit_for = Some(key.clone());
            }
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
                    timestamp_writes: timer.scope_compute(Scope::GasLookups),
                });
                if from == 0 {
                    pass.set_pipeline(&self.map_start_pipeline);
                    pass.set_bind_group(0, &s0, &[]);
                    pass.set_bind_group(1, &s1, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                pass.set_pipeline(&self.map_pipeline);
                pass.set_bind_group(0, &k0, &[]);
                pass.set_bind_group(1, &k1, &[]);
                pass.dispatch_workgroups(
                    (MAP_SIDE * lights as u32).div_ceil(8),
                    (to - from).div_ceil(8),
                    1,
                );
                drop(pass);
                if whole || to >= layers {
                    encoder.copy_buffer_to_buffer(&f.dirs_next, 0, &f.dirs, 0, 16 * 8);
                }
                if whole {
                    f.grid_key = Some(key);
                    lookup_whole = true;
                } else if let Some(r) = f.next.as_mut() {
                    r.done = to;
                    if to >= layers {
                        lookup_stale = true;
                        // Done: swapped in, and drawn from this frame on.
                        let r = f.next.take().expect("held above");
                        f.map = Some(r.map);
                        f.grid_key = Some(r.key);
                    }
                }
            }
            // The surface lookup (module docs, "Surfaces under gas"): its
            // header each frame; the rest when the optical depth table or
            // the clearance map is made new, or its place in the buffer
            // moved.
            let header = [
                draw.origin[0] as f32,
                draw.origin[1] as f32,
                draw.origin[2] as f32,
                draw.gas.radius_xy as f32,
                draw.gas.radius_z as f32,
                draw.low.min(draw.gas.highest) as f32,
                0.0,
                0.0,
            ];
            queue.write_buffer(
                &self.surface,
                4 * u64::from(first * SL_HEADER),
                bytemuck::cast_slice(&header),
            );
            let total = 6 * SL_E_SIDE * SL_E_SIDE;
            // Begun again from its first part when the table or the map was
            // made whole or the segment moved (what was being made no
            // longer holds); when the map was made new a part at a time,
            // begun when the one being made is done.
            let moved = f.surface_for != Some(first) && f.surface_making != Some(first);
            if remade || lookup_whole || moved {
                f.surface_next = Some(0);
                f.surface_making = Some(first);
                f.surface_again = false;
            } else if lookup_stale {
                if f.surface_next.is_some() {
                    f.surface_again = true;
                } else {
                    f.surface_next = Some(0);
                    f.surface_making = Some(first);
                }
            }
            // The places of the gas's light grid made this frame, the next
            // SL_E_PART, into the frame's staging buffer: the light grid,
            // made with the first part, is packed into the texture then;
            // the gas's light when complete, the old one serving (none,
            // the first time: surfaces go without E_g until then).
            // A part does not cross from the even places to the others,
            // which read them.
            let even = 6 * SL_E_SIDE.div_ceil(2) * SL_E_SIDE.div_ceil(2);
            let part = f.surface_next.map(|p| {
                let end = if p < even { even } else { total };
                (p, (p + SL_E_PART).min(end))
            });
            if let Some((from, to)) = part {
                let staging = f.staging.get_or_insert_with(|| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gas surface lookup being made"),
                        size: 4 * u64::from(SURFACE_SEGMENT),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    })
                });
                uniform.depth[2] = 0.0;
                uniform.depth[3] = from as f32;
                // What the pack pass writes into the texture this frame
                // (cs_surface_pack): 1 the light grid, 2 the gas's light;
                // and the frame's first texel in x.
                uniform.order[1] = u32::from(from == 0) | (u32::from(to >= total) << 1);
                uniform.order[2] = first * SL_T_SIDE;
                queue.write_buffer(&f.uniform, 0, bytemuck::bytes_of(&uniform));
                let map_view = (f.map.as_ref().expect("made above"))
                    .create_view(&wgpu::TextureViewDescriptor::default());
                // The optical depths read the gas's uniform, the coarse
                // tops, and the table (filtered) alone.
                let d0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas surface depths globals"),
                    layout: &self.depth_lookup_pipeline.get_bind_group_layout(0),
                    entries: &[
                        buffer_entry(0, globals),
                        buffer_entry(1, &f.uniform),
                        buffer_entry(2, blockers),
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                });
                let d1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas surface depths"),
                    layout: &self.depth_lookup_pipeline.get_bind_group_layout(1),
                    entries: &[texture_entry(19, &table_view), buffer_entry(23, staging)],
                });
                let e0 = group0(self.gas_lookup_pipeline.get_bind_group_layout(0));
                let e1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas surface light"),
                    layout: &self.gas_lookup_pipeline.get_bind_group_layout(1),
                    entries: &[
                        texture_entry(15, &map_view),
                        buffer_entry(16, &f.dirs),
                        texture_entry(19, &table_view),
                        buffer_entry(23, staging),
                        texture_entry(29, &lit_table_view),
                        texture_entry(25, &more_table_view),
                        texture_entry(27, &lows_table_view),
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas surface lookup"),
                    timestamp_writes: timer.scope_compute(Scope::GasLookups),
                });
                if from == 0 {
                    pass.set_pipeline(&self.depth_lookup_pipeline);
                    pass.set_bind_group(0, &d0, &[]);
                    pass.set_bind_group(1, &d1, &[]);
                    pass.dispatch_workgroups(SL_T_SIDE.div_ceil(8), (6 * SL_T_SIDE).div_ceil(8), 1);
                }
                pass.set_pipeline(&self.gas_lookup_pipeline);
                pass.set_bind_group(0, &e0, &[]);
                pass.set_bind_group(1, &e1, &[]);
                pass.dispatch_workgroups(to - from, 1, 1);
                // The light grid with the first part, the gas's light when
                // complete: packed into the texture from the staging buffer.
                if uniform.order[1] != 0 {
                    let view = self
                        .surface_texture
                        .create_view(&wgpu::TextureViewDescriptor {
                            dimension: Some(wgpu::TextureViewDimension::D2Array),
                            ..Default::default()
                        });
                    let p0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gas surface pack globals"),
                        layout: &self.pack_pipeline.get_bind_group_layout(0),
                        entries: &[buffer_entry(1, &f.uniform)],
                    });
                    let p1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gas surface pack"),
                        layout: &self.pack_pipeline.get_bind_group_layout(1),
                        entries: &[
                            buffer_entry(23, staging),
                            wgpu::BindGroupEntry {
                                binding: 24,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                        ],
                    });
                    pass.set_pipeline(&self.pack_pipeline);
                    pass.set_bind_group(0, &p0, &[]);
                    pass.set_bind_group(1, &p1, &[]);
                    pass.dispatch_workgroups(SL_T_SIDE.div_ceil(8), SL_T_SIDE.div_ceil(8), 6);
                }
                drop(pass);
                if to >= total {
                    f.surface_for = Some(first);
                    self.lookups_made += 1;
                    f.surface_next = f.surface_again.then_some(0);
                    f.surface_making = f.surface_again.then_some(first);
                    f.surface_again = false;
                } else {
                    f.surface_next = Some(to);
                }
            }
        }
        self.frames.retain(|_, f| f.last_drawn == frame);
        remade
    }

    /// Draws the gas of `scene` (module docs) into `radiance` (the texture
    /// `radiance_texture`, which can be copied from), the lines ending at
    /// `depth`, after [`GasPass::prepare`] readied it this frame.
    /// `globals` and `blockers` are the surface pass's uniforms and coarse
    /// matter; `size` is the picture's size. Returns the frames drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        radiance_texture: &wgpu::Texture,
        radiance: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        timer: &GpuTimer,
    ) -> usize {
        if scene.gas.is_empty() {
            return 0;
        }
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let lattice = (scene.gas.iter())
            .map(|d| Lattice::for_gas(size, tan_y, &d.gas, d.origin))
            .min_by_key(|l| l.cell)
            .expect("gas is not empty")
            .scaled(self.lattice_scale, size);
        let light_count = scene.lights.len().min(crate::light::MAX_LIGHTS);
        let behind = self.behind(device, size);
        if self.marching.as_ref().is_none_or(|(_, _, s)| *s != size) {
            let list = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gas marching pixels"),
                size: 16 + 4 * u64::from(size.0) * u64::from(size.1),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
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
        let end_view = (targets.end).create_view(&wgpu::TextureViewDescriptor::default());
        self.work.cell = lattice.cell;
        self.work.slices = lattice.slices;
        self.work.cells = u64::from(lattice.cells.0) * u64::from(lattice.cells.1);
        let mut drawn = 0;
        for draw in &scene.gas {
            let id = draw.gas.frame_id;
            let marched = lattice.cells_meeting(scene, draw, size);
            self.work.marched += marched;
            self.work.step_samples += marched * u64::from(lattice.slices + 1);
            self.work.reads_per_sample = self
                .work
                .reads_per_sample
                .max(reads_per_sample(&draw.gas, light_count));
            let Some(f) = self.frames.get(&id) else {
                continue;
            };
            let table_view = (f.table).create_view(&wgpu::TextureViewDescriptor::default());
            let lit_view = (f.more_lit).create_view(&wgpu::TextureViewDescriptor::default());
            let more_view = (f.more).create_view(&wgpu::TextureViewDescriptor::default());
            let lows_view = (f.more_lows).create_view(&wgpu::TextureViewDescriptor::default());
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
            let map_view = (f.map.as_ref().expect("made above"))
                .create_view(&wgpu::TextureViewDescriptor::default());
            let g0 = group0(self.lattice_pipeline.get_bind_group_layout(0));
            let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas lattice"),
                layout: &self.lattice_pipeline.get_bind_group_layout(1),
                entries: &[
                    texture_entry(3, depth),
                    texture_entry(4, &light_view),
                    texture_entry(5, &share_view),
                    texture_entry(21, &end_view),
                    texture_entry(15, &map_view),
                    buffer_entry(16, &f.dirs),
                    texture_entry(19, &table_view),
                    texture_entry(29, &lit_view),
                    texture_entry(25, &more_view),
                    texture_entry(27, &lows_view),
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas lattice"),
                    timestamp_writes: timer.scope_compute(Scope::Gas),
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
                    texture_entry(22, &end_view),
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
                    timestamp_writes: timer.scope_render(Scope::Gas),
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
                    texture_entry(3, depth),
                    texture_entry(9, &behind_view),
                    buffer_entry(10, &list),
                    texture_entry(12, radiance),
                    texture_entry(15, &map_view),
                    buffer_entry(16, &f.dirs),
                    texture_entry(19, &table_view),
                    texture_entry(29, &lit_view),
                    texture_entry(25, &more_view),
                    texture_entry(27, &lows_view),
                ],
            });
            {
                // The work is counted in a pass of its own, so the count
                // is written before the dispatch reads it as its
                // arguments (WebGPU orders the uses of a buffer between
                // passes).
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas marching work"),
                    timestamp_writes: timer.scope_compute(Scope::Gas),
                });
                pass.set_pipeline(&self.args_pipeline);
                pass.set_bind_group(1, &a1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas marching pixels"),
                    timestamp_writes: timer.scope_compute(Scope::Gas),
                });
                pass.set_pipeline(&self.march_pipeline);
                pass.set_bind_group(0, &m0, &[]);
                pass.set_bind_group(1, &m1, &[]);
                pass.dispatch_workgroups_indirect(&args, 0);
            }
            drawn += 1;
        }
        drawn
    }
}

/// The surface lookup's buffer of `count` segments (at least 16 bytes).
fn surface_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gas surface lookup"),
        size: (4 * u64::from(SL_HEADER) * count as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The surface lookup's texture (module docs, "Surfaces under gas"): for
/// `count` frames with gas, or one texel for none.
fn surface_texture(device: &wgpu::Device, count: usize) -> wgpu::Texture {
    let (width, height, layers) = if count == 0 {
        (1, 1, 1)
    } else {
        (SL_T_SIDE * count as u32, SL_T_SIDE, 6 * SL_LAYERS)
    };
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas surface lookup"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

/// Frame `id`'s place among the frames with gas in order of frame id: its
/// header and its block of the surface lookup's texture.
fn surface_first_of(scene: &Scene, id: u64) -> u32 {
    scene.gas.iter().filter(|d| d.gas.frame_id < id).count() as u32
}

/// The order a frame's lights are taken in at a sample (module docs,
/// "Many lights"): strongest first by what each delivers to `origin`
/// (camera-relative, as the lights' `positions`) with nothing in the way,
/// its intensity (summed over the bands) times the frame's `shares` over
/// the squared distance; lights the frame does not receive last. Slot
/// numbers packed four bits each, the first in the lowest; slots from
/// `intensities.len()` on keep their own place.
pub fn light_order(
    positions: &[[f32; 3]; crate::light::MAX_LIGHTS],
    intensities: &[[f32; 3]],
    shares: [f32; crate::light::MAX_LIGHTS],
    origin: [f32; 3],
) -> u32 {
    let count = intensities.len().min(crate::light::MAX_LIGHTS);
    let delivered = |i: usize| -> f64 {
        if i >= count || shares[i] <= 0.0 {
            return -1.0;
        }
        let d2: f64 = (0..3)
            .map(|k| f64::from(positions[i][k] - origin[k]).powi(2))
            .sum();
        let total: f64 = intensities[i].iter().map(|&v| f64::from(v)).sum();
        total * f64::from(shares[i]) / d2.max(1.0e-30)
    };
    let mut slots: Vec<usize> = (0..crate::light::MAX_LIGHTS).collect();
    slots[..count].sort_by(|&a, &b| delivered(b).total_cmp(&delivered(a)));
    (slots.iter().enumerate()).fold(0u32, |o, (k, &i)| o | ((i as u32) << (4 * k)))
}

/// What a surface draw of frame `id` puts in its model's `morph.z`
/// (`shaders/surface.wgsl`): one more than the first value of the frame's
/// segment of the surface lookup, 0 when the frame has no shown gas or
/// the gas pass does not run (module docs, "Surfaces under gas").
pub fn surface_lookup_of(scene: &Scene, id: u64) -> f32 {
    if scene.mesh_mode != super::scene::MeshMode::Surfaces
        || !scene.gas.iter().any(|d| d.gas.frame_id == id)
    {
        return 0.0;
    }
    (surface_first_of(scene, id) + 1) as f32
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

/// The optical depth table (module docs): an `Rgba16Float` 3D texture of
/// `DT_COS x DT_HEIGHTS x 6 DT_PLACES^2` texels.
fn table_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas optical depth table"),
        size: wgpu::Extent3d {
            width: DT_AROUND * DT_COS,
            height: DT_HEIGHTS,
            depth_or_array_layers: 6 * DT_PLACES * DT_PLACES,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn lows_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas table of M, lows"),
        size: wgpu::Extent3d {
            width: MT_PLACES * MT_PLACES,
            height: 6,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn more_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas table of light scattered more than once"),
        size: wgpu::Extent3d {
            width: MT_AROUND * MT_COS,
            height: MT_HEIGHTS,
            depth_or_array_layers: 6 * MT_PLACES * MT_PLACES,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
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
    let vr = scene.view_rotation;
    let tan_y = (0.5 * scene.fov_y).tan();
    let aspect = size.0 as f32 / size.1.max(1) as f32;
    let mut lights = [[0.0f32; 4]; 8];
    let shares = scene.shares_of(draw.gas.frame_id);
    for ((slot, l), share) in lights.iter_mut().zip(&draw.lights).zip(shares) {
        *slot = [l[0], l[1], l[2], share];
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
        depth: {
            // The lowest cosine a line from the gas's top to the lowest
            // top can make with the normal (the horizon's dip there).
            let r = g.radius_xy.min(g.radius_z);
            let low = draw.low.min(g.highest);
            let ratio = ((r + low) / (r + g.highest.max(low + 1.0))).clamp(0.0, 1.0);
            let dip = (1.0 - ratio * ratio).sqrt();
            [-dip as f32, low as f32, 0.0, 0.0]
        },
        order: [
            light_order(
                &draw.lights,
                &(scene.lights.iter())
                    .map(|l| l.intensity)
                    .collect::<Vec<_>>(),
                shares,
                draw.origin.map(|v| v as f32),
            ),
            0,
            0,
            0,
        ],
        more: [0.0, 0.0, g.lowest as f32, 0.0],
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
}
