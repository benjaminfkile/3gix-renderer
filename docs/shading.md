# Shading

How radiance from matter becomes pixels. The code is
`src/shaders/surface.wgsl`, `src/shaders/volume.wgsl`,
`src/shaders/sprite.wgsl`, `src/shaders/exposure.wgsl`, `src/light.rs`,
`src/volume.rs`, `src/farfield.rs`, and `src/render/gpu.rs`. Everything here
is physics applied to samples; nothing depends on what the matter is.

## Bands to channels

Format version 1 carries three wavelength bands (`gx_core::radiance::BAND_EDGES`,
long to short wavelength). Every radiance in the renderer is per band, and
the bands map to the output channels in that order:

| Band | Wavelengths | Channel |
|---|---|---|
| 0 | 600 to 700 nm | red |
| 1 | 500 to 600 nm | green |
| 2 | 400 to 500 nm | blue |

Albedo uses the same order, so albedo band 0 is the red reflectance.

## Lighting model

The surface pass writes radiance in W m^-2 sr^-1 per band into an
`Rgba16Float` target, multiplied by the pre-exposure (see "Float target"
below). For a surface point with unit normal `n`, view
direction `v`, albedo `a`, and roughness `r`:

```
L = emission + sum over lights of (a / pi + specular) * E
E = (I / d^2) V * max(0, n . l)
```

- **Lights.** Point lights from the light escaping each frame's depth-0
  cell (`docs/architecture.md`, step 5):
  radiant intensity `I = band_power / (4 pi)` W/sr per band. `d` and `l` come
  from the light position relative to the camera, computed in `f64` on the
  CPU and handed to the shader as `f32`. At most eight lights.
- **Reflected light** (`rendering.md` 9.5, `light::choose_frame_lights`).
  Each lit frame receives the eight lights that deliver the most to its
  origin: the emitters, and every other frame's reflection of every
  emitter but itself, of radiant intensity `(2/3) a E R^2 phi(alpha)` per
  band, the far view's own function (`farfield::reflected_intensity`):
  `E` the emitter's irradiance at the reflecting frame, `alpha` the angle
  there between the emitter and the lit frame. Reflected light is not
  reflected again. Both legs are retarded: the light left the reflecting
  frame one light time before the lit frame is seen, and the emitter one
  light time before that (`seen::Seen::reflected_shift`). A reflected
  light is a light everywhere: `V`, `T_l`, sheets, gas. Its disc is the
  ball of radius `R`.
- **Slots and shares.** The GPU holds each light's intensity and disc once
  per scene, in at most eight slots (`light::scene_lights`); each draw
  carries, in the `w` of its light positions, the share of each slot's
  intensity its frame receives (`light::slot_share`): 1 for an emitter, 0
  for a light the frame does not receive, the ratio to the brightest for a
  reflected light. When the drawn frames choose more than eight lights
  between them, the slots go to those that deliver the most to any of
  them.
- **Matter between** (`rendering.md` 9.3, `src/blockers.rs`). `V` is the
  share of the light's disc (radius: the far view's size of its frame's
  matter) that the frames' coarse matter leaves seen: the tops of a frame's
  level-0 surface tiles, or the level set of its depth-0 cell as a signed
  distance grid. The shader follows the line to the light's center past
  each frame the CPU chose for the lit frame and light (its own always),
  and takes the share beside the matter's edge where the clearance over
  the cone of lines to the disc is least, the edge straight or curved as
  the clearance's second difference says. All frames' coarse matter is one
  read-only storage buffer, uploaded again only when a frame's changes. It
  multiplies the light at surfaces, sheet tops, and below sheets; the
  tests compare it with the reference (`src/reference.rs`).
- **Diffuse.** Lambert, `a / pi` per band.
- **Specular.** GGX microfacet: `D * G * F / (4 (n . l) (n . v))` with
  `alpha = r^2` (at least 0.002 so a perfectly smooth surface stays finite),
  `D = alpha^2 / (pi ((n . h)^2 (alpha^2 - 1) + 1)^2)`, Smith-Schlick
  `G` with `k = alpha / 2`, and Schlick `F` with a fixed `F0` of 0.04. The
  specular term is the same in every band.
- **Emission.** A hot surface glows whether or not any light reaches it:
  `emitted_band_radiance(T, a) = band_radiance(T) * (1 - a)` from `gx-core`,
  with `T` the samples' radiating temperature (`matter-format.md` 3.3), what
  the matter shows to the outside, so a coarse cell whose samples hold hot
  interior matter still glows only as much as its surface does. Volumes use
  the radiating temperature the same way.
  `gx-core` is `f64` CPU code, so the renderer evaluates `band_radiance` once
  per 1 K temperature bucket that appears in a drawn mesh and uploads the
  values as a small lookup texture (`light::EmissionTable`, 1024 texels per
  row, append only). Each vertex carries the index of its bucket; the vertex
  shader looks the radiance up and multiplies by `1 - albedo`.

Surface normals are the negated density gradient, so they point from dense
to thin matter. Faces seen from inside (from denser matter) are culled.

## Surfaces and volumes

The state of a sample decides how it is drawn:

| State | Drawn as |
|---|---|
| solid, fluid | a surface: the level set `occupancy = 0.5`, extracted with Transvoxel across depths (`docs/architecture.md`, step 4) |
| gas, plasma | a volume: ray marched |

Extraction counts gas and plasma as vacuum and the volume counts solid and
fluid as vacuum, so a cell whose densest sample is gas or plasma is drawn
as a volume, and a cell that holds both kinds draws both: the mesh of its
solid and fluid samples and the volume of the rest.

## Volume model

The model is the emission and extinction of `matter-format.md` section 3.3,
with the extinction exactly as in `gx-core`'s `extinction.rs`:

- Extinction per meter `k = density * attenuation`, from the sample whose
  sub-cube contains the point (nearest sample, the lookup of
  `gx_core::extinction::optical_depth_along`).
- Transmittance over a step `ds`: `exp(-k ds)` (Beer-Lambert,
  `gx_core::extinction::transmittance`).
- Emission `E = band_radiance(T) * (1 - albedo)`, with `band_radiance` from
  the same emission table as surfaces (1 K buckets) and the albedo of the
  sample.
- Scattering: of the extinction, the share `albedo` (per band) is
  scattering, sent on by the law of `matter-format.md` 14.4 at `g = 0`,
  `p(theta) = (3 / (16 pi)) (1 + cos^2 theta)` (`matter-format.md` 3.3).
  `E k` is exactly the emission term `k_a B` of `rendering.md` 9.1, since
  `k_a = (1 - albedo) k`.

Each cell with gas or plasma uploads its density, attenuation, emission
table index (from the temperature), temperature, and albedo as two
`Rgba32Float` 3D textures of `n^3` texels (`n` up to 64), and draws the back
faces of the box around its gas and plasma samples, so every covered pixel
runs one ray whether the camera is outside the box or inside it. The ray
from the camera is clipped to that box (outside it the cell is vacuum and
adds nothing) and to the opaque surface depth from the surface pass, then
split into 64 equal steps and marched front to back from `L = 0`, `T = 1`,
sampling at the middle of each step:

```
L += T * E * k * ds
L += T * albedo * S * k * ds
T *= exp(-k * ds)
```

with `S = sum over the frame's lights of p(theta_l) (I_l / d^2) V_l T_l`
(`rendering.md` 9.1 and 9.3, light scattered once), `theta_l` the angle
between the light's direction of travel and the line toward the camera.
The lights are exactly those the frame's surfaces receive
(`light::lights_for`). `V_l T_l` is read, nearest, from the frame's shares:
`V T` per light at the sample centers of the frame's depth-0 cell, made by
a compute pass (`src/render/volume_light.rs`, `src/shaders/volume_light.wgsl`
with `shade.wgsl`) into an `Rgba16Float` 3D texture of `n x n x 2n` texels
(four lights a texel), only when the depth-0 cell, the lights, or the
blockers change or a light turns by more than 1/512 rad as seen from the
frame. `V` is the shadow test of `shade.wgsl`; `T` is `exp(-sum k ds)` along
the line from the sample center toward the light through the depth-0 cell's
gas in 128 steps. The precision of `V T` is therefore the depth-0 cell's.
Without lights, or for a frame whose depth-0 cell holds no gas, the shader
runs the emission-only loop; with albedo 0 the second line adds exactly 0.
`tests/volume_light.rs` checks a cold ball of gas beside a light against the
mirror (`VolumeGrid::march_lit`, `LightShares::compute`) within 5 percent,
a thin slab against the closed form of single scattering, and that albedo
0 and a frame without lights draw exactly as without the term.

The fragment is `(w L, w (1 - T))` with `w` the far field weight (1 unless
the frame is fading in, below), blended as `dst = src + (1 - src.a) dst`:
the volume's glow plus what is behind it, dimmed by its transmittance. The
alpha channel then holds the coverage, so the exposure pass counts volume
pixels.

For uniform matter of depth `D` the march tends to `E (1 - exp(-k D))`.
With 64 steps the midpoint sum is high by about `k ds / 2`: 0.8 percent at
an optical depth of 1. `tests/volume.rs` renders a uniform cell of plasma
at 6000 K headless and checks the center pixel of the float target against
that analytic result within 2 percent, and against the CPU mirror of the
march (`VolumeGrid::march`) within 0.1 percent.

The nearest-sample lookup makes a volume blocky at the scale of its samples;
the compiler's resolution decides how fine it is, as for surfaces.

## Far field

A frame with mass above 0 whose matter projects to `p` pixels (radius over
distance to its origin, times the focal length in pixels; the radius is
that of the ball of the volume its depth-0 cell's matter fills,
`farfield::matter_radius`, and before that cell arrives the ball around
the frame's cube, which its matter cannot exceed) is drawn as follows:

| `p` | Drawn as |
|---|---|
| under 2 | one point sprite; none of its cells are selected |
| 2 to 8 | the sprite with weight `(8 - p) / 6`, its cells with the rest |
| 8 and up | its cells only |

Cells farther than `4 * root_extent` from the frame's cube are never
selected (`gx_core::lod`), so beyond that a frame is a sprite only at full
weight whatever its size (`farfield::cells_out_of_reach`); otherwise a
large frame between that reach and 8 px would show nothing. That reach is
a limit of cell selection only (`rendering.md` section 7 item 8): a frame
with surface tiles is drawn from its tiles by the table above at any
distance, its tiles in place of its cells with the same weights
(`farfield::FarFrame::tile_weight`, `farfield::far_frames_with_surfaces`).

The cells' weight (and the tiles' weight) multiplies the radiance of their surfaces and the glow
and opacity of their volumes, so the sprite blends out as the depth-0 mesh
or volume blends in.

The sprite's brightness comes from the frame's depth-0 cell, which the cell
cache fetches once for this purpose and keeps (pinned, never evicted):

The sprite's irradiance is the sum of what the frame emits and what it
reflects of the other frames' lights:

- **Emitted** (the cell has an emitter, see "Lights" above): the irradiance of
  a point source of intensity `I = band_power / (4 pi)` at the camera
  distance `D`: `E = I / D^2` per band. The emitter also stays a point
  light whenever none of the frame's drawn cells is hot: for a sprite-only
  frame, and for a frame in the transition whose cells are beyond the
  selection range (`gx_core::lod` culls cells farther than
  `4 * root_extent`), so a far hot frame keeps lighting the rest.
- **Reflected**: the active lights of other frames reflected by a
  Lambertian ball of the matter's radius `R` with the albedo `a` of the
  far view (below):
  `E = sum (2/3) a E_l R^2 phi(alpha) / D^2`, with `E_l` the irradiance from
  the light at the frame, `alpha` the phase angle (at the frame, between the
  light and the camera), and `phi(alpha) = (sin alpha + (pi - alpha)
  cos alpha) / pi` the Lambertian phase function (`farfield::lambert_ball_phase`):
  1 at full phase, `1 / pi` at a right angle, 0 only with the light straight
  behind the frame. A frame seen past a right angle from its light still
  shows its lit crescent as a dim dot; with no light it is nothing. (Before
  D5 the model was a disc facing each light, `a E_l R^2 max(0, cos theta) /
  D^2`, which put every frame seen past a right angle at exactly 0.)

The albedo of the far view (`rendering.md` section 7 item 15,
`World::far_field_cell`): for a frame without surface tiles, the
mass-weighted mean albedo of its depth-0 cell. For a frame with surface
tiles, once each of its six level-0 tiles has arrived with every shown
overlay and sheet it waits for, the mean per band, weighted by the area
each vertex stands for, of what each vertex shows looking along the
normal (`tiles::Surfaces::far_albedo`): the base albedo after the shown
overlays, then each shown sheet from the lowest up, `(1 - T(d)) a_s +
T(d) below`, with `d` its thickness from its stored top and `T` its
transmittance (`n . v = 1`; the mirror terms are left out). A vertex
stands for a quarter of each quad it is a corner of, a quad's area being
that of its two triangles from the core library's vertex positions
(`tiles::vertex_areas`). Until then the depth-0 cell's albedo is used.
The radius, the emission, and everything else stay the cell's. The mean
is worked out again only when a level-0 tile's drawn geometry changes (a
tile, overlay, or sheet arrives, or a layer is shown or hidden); per
frame it is a look-up of the six tiles. The same value lies behind the
sprite and behind the light the frame reflects onto other frames
(`light::choose_frame_lights`). The sprites themselves reflect emitted
light only.

The sprite is a disc `s` pixels across, `s = 2 + log10(Y / 1e-8 W m^-2)`
clamped to 2 to 6 (`Y` the luminance-weighted irradiance), with a flat
radiance `L = E f^2 / (pi (s / 2)^2)` per band, `f` the focal length in
pixels: each pixel subtends `1 / f^2` steradians, so the disc delivers `E`.
Sprites are added on top of surfaces and volumes (additive blending),
tested against the surface depth, and mark their pixels as covered for the
exposure.

## Inside a sheet

`rendering.md` section 7 item 14, `src/inside.rs` and
`src/shaders/inside.wgsl`. Each frame with drawn sheets, the camera's
place is found along its own direction from the frame's origin in the
finest drawn tile there: the distances from the origin along that
direction to the base and to each shown sheet's top (rhythms included,
agitation not) on the drawn triangles, ignoring the morph (at the camera a
tile is at its own level). The camera is inside a sheet when it is closer
than the sheet's top, farther than what is below the sheet (the highest
of the base and the earlier present tops), and the sheet is present there
(interpolated presence at least one half, as drawn). Then, with `k` and
the albedo `a` of the sheet interpolated at the camera, its depth `z`
below the top, and the top's normal `n` there:

```
E = sum over lights of I / d^2 * (n . l) * exp(-(tau + k z) / max(n . l, c))
L = T(s) L_drawn + (1 - T(s)) (a / pi) E,    T(s) = exp(-k s) per band
```

`tau` is the optical depth of the shown sheets above (stored tops,
`sheet_mesh`) and `c` the floor `sheet_mesh::COSINE_FLOOR`. `E` is
worked out on the CPU per frame (`InsideView::irradiance`), at the top
above the camera.

On the GPU the sheet's mesh is drawn a second time from beneath (front
faces culled, depth only, discarded where not present) into a depth
target of its own, made the first time it is needed. A full-screen pass
then reads both depths: `s` is the distance along the pixel's line to
the nearer of the drawn point and the top from beneath, so what lies in
the sheet (the base, lower sheets, the top itself) is seen across the
distance to it and what lies beyond the top (a light, other matter,
empty space) across the distance to the top. It is drawn twice with
the sheets' blending: the target times `T(s)`, then `(1 - T(s)) (a / pi)
E` added. A line that meets neither ends inside the sheet. The top seen
from beneath adds no mirror term. An opaque sheet gives its albedo lit by
nothing (`E` is 0 under any depth). With the camera outside every sheet
none of this runs and nothing is allocated for it. The camera is never
moved, slowed, or stopped by a sheet. Checked headless by
`tests/sheets_inside.rs`.

Sheets overhead. Before that, every shown sheet of the same frame with a
later layer than the camera's sheet is drawn from beneath over the
radiance target (front faces culled, tested against and writing the
surface pass's depth, discarded where not present), outermost layer
first, twice with the sheets' blending (`fs_sheet_overhead_through`,
then `fs_sheet_overhead` in `shaders/surface.wgsl`):

```
L = T(s_v) L_beyond + (1 - T(s_v)) (a / pi) E',   s_v = d / max(-n . v, c)
E' = sum over lights of I / d_l^2 * (n . l) * exp(-(tau + k d) / max(n . l, c))
```

with `d` the sheet's thickness, `tau` the optical depth of the shown
sheets above it, so `E'` is the light that crossed it from the lights'
side (`E T(s_l)`). No mirror term and no emission (item 14 names
neither). An opaque sheet overhead hides what is beyond it and shows
dark. The camera's own sheet then applies the rule above over the length
to the nearest thing drawn. Checked headless by
`tests/sheets_overhead.rs`.

## Float target

The radiance target is `Rgba16Float`: half the memory traffic of 32-bit
floats, and it blends on every device. Half floats hold up to 65504, far
less than radiance spans, so every pass that writes the target multiplies
by the pre-exposure, the exposure of a recent frame read back from the GPU
without waiting, and clamps to 60000; the exposure pass and the tone curve
divide it out, so the image does not depend on it. A headless render, which
must be exact in one frame, renders once from a pre-exposure of 1 to learn
the scene's exposure and again with it.

## Exposure

The radiance target spans many orders of magnitude, so by default exposure
is automatic:

1. A compute pass sums `ln(Y)` over every covered pixel whose luminance `Y`
   is above 1e-12 W m^-2 sr^-1, in 16 x 16 blocks, with
   `Y = 0.2126 R + 0.7152 G + 0.0722 B` (Rec. 709 weights on the bands).
   Empty space is not drawn and unlit matter carries no information about
   the exposure; counting either would drag the average toward black.
   It reads every second pixel in each direction, a quarter of the target:
   the average does not need every pixel.
   Beside it, over the same pixels, it sums `ln(L)` of the photopic
   luminance in candela per square meter (`rendering.md` section 10),
   `L = 683 (0.1866761 R + 0.807495 G + 0.0737528 B)`: 683 lumens per watt
   times each band's radiance times the mean of the CIE 1924 photopic
   luminosity function over the band (`render::gpu::PHOTOPIC_BAND_MEANS`,
   averaged by the trapezoid rule from the table at 10 nm steps).
2. A second pass adds the block sums in a fixed order:
   `Y_avg = exp(sum / count)`, the log-average luminance, and `L_avg` the
   same way.
3. The adapted luminance moves toward `Y_avg` in log space by
   `alpha = 1 - exp(-dt / 0.5 s)` each frame (`dt` is the wall-clock frame
   time), so it settles with a 0.5 s time constant; the adapted photopic
   luminance `L_v` moves toward `L_avg` in the same way. Headless renders
   jump straight to `Y_avg` and `L_avg`, so one state always gives one
   image.
4. The key is `0.18 K(L_v) / K(L_p)` for `L_v` below `L_p = 5 cd m^-2` and
   `0.18` at and above it, with `K(L) = 1.03 - 2 / (2 + log10(L + 1))`
   (Krawczyk, Myszkowski, and Seidel, 2005; `render::gpu::exposure_key`).
   The picture is made for human viewers: a dark scene is shown darker, as
   a person would see it, the darkest about 3.4 stops below a bright one
   (the key is 0.0174 at `L_v = 0`, 0.0235 at 0.05, 0.0934 at 1). A scene
   at or above `L_p` is exposed exactly as before.
5. The exposure is `key * 2^bias / Y_adapted`: the log-average maps to the
   key, and the user bias (`+` and `-`, half a stop per press, between -16
   and +16 stops) shifts it.

`tests/exposure.rs` checks the key the GPU used against the formula, that a
scene a million times weaker is shown darker by the ratio of the keys, that
a bright scene's exposure is the one of before to the last float step, the
adaptation over time, and that one picture gives one exposure.

### Fixed exposure

`--exposure-stops <s>` fixes the exposure and turns adaptation off. The
number is in stops relative to a reference: the automatic exposure (bias 0)
of a scene whose log-average luminance is exactly `Y_ref = 1 W m^-2 sr^-1`
(`render::gpu::REFERENCE_LUMINANCE`; such a scene is far above `L_p`
whatever its color, so its key is 0.18). A fixed exposure does not use the
key of dark scenes. The exposure is then

```
exposure = 0.18 * 2^s / Y_ref    (m^2 sr W^-1)
```

so at `s = 0` a radiance of 1 W m^-2 sr^-1 lands on middle grey (0.18
before the tone curve, 0.267 after it, 141 in the 8-bit sRGB image), and a
radiance `L` lands there at `s = log2(Y_ref / L)`. Nothing in it depends on
the image, the device, or the frame time, so one number means the same
exposure everywhere. `+` and `-` change the fixed value by half a stop,
between -64 and +64 stops, and the overlay shows `exposure fixed <s>`; with
the automatic exposure it shows `exposure auto`. `tests/farfield.rs` checks
that a grey sprite of radiance `L` alone in view gives the same pixels at
the automatic exposure and at `s = log2(Y_ref / L)`.

A far field sprite delivering an irradiance `E` (luminance weighted) is a
disc `s_px` across with radiance `E f^2 / (pi (s_px / 2)^2)` (above), so the
exposure that puts it on middle grey is
`log2(Y_ref pi (s_px / 2)^2 / (E f^2))` stops. `scripts/e2e.sh` uses that
for `home.png`.

## Tone curve

The exposed radiance goes through a filmic curve per channel, the rational
fit of the ACES reference rendering transform by Krzysztof Narkowicz (2015):

```
f(x) = x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14), clamped to [0, 1]
```

| x | f(x) |
|---|---|
| 0.05 | 0.044 |
| 0.18 | 0.27 |
| 0.5 | 0.62 |
| 1 | 0.80 |
| 4 | 0.97 |

It has a slight toe that deepens shadows, runs close to linear through the
mid tones, and rolls the highlights off toward 1 instead of clipping, so a
hot surface many times brighter than its lit surroundings still reads as a
bright, unclipped shape. The display target is sRGB, so the hardware applies
the sRGB transfer function after the curve.

## Depth

Surfaces use the reversed-z infinite projection of `docs/architecture.md`
(`Depth32Float`, clear 0, greater-or-equal test). The surface pass writes
depth; the display pass loads it so markers and lines are hidden behind
matter.

## Order of the frame

1. Surface pass: opaque meshes with depth, one draw per cell, each with a
   dynamic-offset uniform holding the frame rotation, the camera-relative
   cell origin, and the far field weight.
2. Volume pass: volumes sorted back to front by the camera distance to the
   center of their gas box, blended over the surfaces, each ray stopping at
   the surface depth (read as a texture: depth testing against the mesh
   depth buffer, no depth writes).
3. Sprite pass: far field sprites, added, tested against the surface depth,
   no depth writes.
   Gas pass (`src/render/gas_pass.rs`, `src/shaders/gas.wgsl`): for every
   frame with shown gas, the farthest first, its light grid when not up
   to date, the march along every pixel's line to the surface depth, then
   the radiance target multiplied by the share the gas lets through and
   the gas's radiance added. Nothing at all without gas.
   Only while the camera is inside a sheet: every shown sheet above it
   from beneath over the radiance target, that sheet's top from beneath
   into its own depth target, then the view from inside the sheet over
   the radiance target (below).
4. Exposure compute passes (the reduction runs for a fixed exposure too,
   the adaptation does not).
5. Display pass: the tone-mapped radiance as a full-screen triangle, then
   lines and markers against the surface depth, then the overlay text.
