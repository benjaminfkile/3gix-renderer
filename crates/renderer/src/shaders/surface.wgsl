// Lit surfaces of extracted matter.
//
// Output is radiance in W m^-2 sr^-1 per band into a float target: red is
// band 0 (600 to 700 nm), green band 1 (500 to 600 nm), blue band 2 (400 to
// 500 nm), the order of BAND_EDGES in gx-core (long to short wavelength).
// Alpha 1 marks a covered pixel for the exposure pass.
//
// Sheets (src/sheet_mesh.rs, vs_sheet) are seen through by
// rendering.md section 7 item 10, discarded where not present or where
// the thickness at the fragment is not above 0 (not_shown). After the
// bases, each sheet is drawn twice in layer order, lowest first, with the
// depth test on and depth written: fs_sheet_through multiplies what is in
// the target (what is drawn below along the same line) by
// (1 - F) T(s_v) T_l per band (blending: target times source), then
// fs_sheet adds the sheet's own terms (blending: target plus source):
//
//   L = sum over lights of specular(F0 = mirror) * E
//       + (1 - F) (1 - T(s_v)) (albedo / pi) E
//       + (1 - T(s_v)) emission
//   T(s) = exp(-k s) per band, k the extinction from the sheet's clarity
//   s_v = d / max(n . v, COSINE_FLOOR), d the thickness at the fragment
//   F = mirror + (1 - mirror) (1 - n . v)^5  (Schlick, the line of sight)
//   T_l = sum over lights of E T(s_l) / sum over lights of E,
//         s_l = d / max(n . l, COSINE_FLOOR); 1 where no light reaches
//         the top
//
// mirror is ((r - 1) / (r + 1))^2 from the tile's refractive index; the
// specular term is the GGX term below with Schlick's F at v . h from that
// mirror reflectance. T_l is the light that reaches what is below through
// the sheet (the rule's "each light's irradiance multiplied by T(s_l)"),
// taken where the line of sight crosses the sheet's top, with the top's
// own thickness, presence, and normal at the moment drawn: with one light
// it is that light's T(s_l) exactly; with several, their mean weighted by
// the irradiance each gives the top. It multiplies everything drawn
// below along the line, so what is below is lit as if nothing were above
// it and a place the sheet does not cover is not darkened by it. (The
// emission of what is below is multiplied by T_l as well, which the rule
// does not ask for; it is 1 where no light reaches the top.) A tile base
// is drawn by vs_tile and fs_surface. While the camera is inside a sheet
// of the frame, no top lies between it and what is below, so the bases
// of that frame are drawn by vs_tile_below and fs_tile_below instead,
// lit through the optical depth tau along the normal of the shown sheets
// above them (src/sheet_mesh.rs, stored tops); the sheet's top is also
// drawn from beneath by fs_sheet_beneath (depth only) for
// shaders/inside.wgsl, and every shown sheet above it from beneath by
// fs_sheet_overhead_through and fs_sheet_overhead, lit through tau the
// same way.
//
// Radiance leaving a surface point toward the camera, per band:
//
//   L = emission + sum over lights of (albedo / pi + specular) * E
//   E = (I / d^2) V * max(0, n . l)                   (irradiance, W m^-2)
//   emission = band_radiance(T) * (1 - albedo)        (from the lookup table)
//
// Specular is GGX: D * G * F / (4 (n . l) (n . v)) with alpha = roughness^2
// (at least MIN_ALPHA), Smith-Schlick G with k = alpha / 2, and Schlick F
// with a fixed F0 of 0.04. V is the share of the light's disc that the
// frames' coarse matter leaves seen (rendering.md section 9 item 3,
// visible at the end of this file); it multiplies every light's
// irradiance at a surface, a sheet's top, and the light below a sheet.
//
// Light travels at c: each light's position comes with the model, as the
// cell's own frame receives it, so the lit side faces where the emitter was
// when the light reaching that frame left it.
//
// Every position is relative to the camera, in root axes. A mesh arrives
// relative to its cell origin and the model transform adds the rotation of
// its frame and the camera-relative cell origin.
//
// The radiance is scaled by the model's weight: 1, or less while the cell's
// frame fades in from the far field (src/farfield.rs).

const PI: f32 = 3.14159265358979;
const F0: f32 = 0.04;
const MIN_ALPHA: f32 = 0.002;
const MAX_LIGHTS: u32 = 8u;
// The largest pre-exposed value written (RADIANCE_MAX in render::gpu).
const RADIANCE_MAX: f32 = 60000.0;
const EMISSION_TABLE_WIDTH: u32 = 1024u;
// How a sheet is kept in front of the sheet it lies on (sheet_out).
// Which of two tops is in front is decided by the signed thickness
// (not_shown), exactly; the depth test only has to agree with it, and it
// cannot tell apart two tops a few centimeters apart. What blurs them is
// f32 alone, in two places (F32_STEP is one step of an f32 of size 1,
// 2^-23):
// - a vertex is an f32 position relative to the frame's anchor, which
//   lies as far away as the camera is high: at a distance p from the
//   anchor one step is p times F32_STEP, in each coordinate, for this
//   top and for the one below. A sheet above the lowest is lifted along
//   its own normal by SHEET_ANCHOR_STEPS such steps per place above the
//   lowest (along the line of sight would not do: seen at a low angle
//   that hardly raises it).
// - at a distance d from the camera the position is an f32 of size d,
//   the product with the view and projection matrix loses a few of its
//   steps, and the depth buffer holds d to about half a step. A sheet's
//   depth is brought toward the camera along the line of sight (the
//   pixel it covers does not change) by SHEET_CAMERA_STEPS such steps
//   per place.
// A sheet whose top is under what is below it is not drawn at all, so
// neither shows anything that should be hidden there.
const F32_STEP: f32 = 1.1920929e-7;
const SHEET_ANCHOR_STEPS: f32 = 4.0;
const SHEET_CAMERA_STEPS: f32 = 16.0;
// The most a sheet's depth is brought nearer, as a part of its distance:
// a top a hand's width from the camera stays on its side of the near
// plane.
const SHEET_DEPTH_MOST: f32 = 0.01;
// The floor c of the cosines in s_v and s_l (rendering.md section 7 item
// 10): a line stays inside a sheet for at most 1 / c = 20 times its
// thickness. COSINE_FLOOR in src/sheet_mesh.rs.
const COSINE_FLOOR: f32 = 0.05;

struct Light {
    // Camera-relative position as the observer sees the emitter, root
    // axes, meters; w: the radius of its disc, meters (src/blockers.rs).
    // Surfaces use their model's light positions.
    position: vec4<f32>,
    // Radiant intensity per band, W sr^-1; w unused.
    intensity: vec4<f32>,
};

struct Globals {
    view_proj: mat4x4<f32>,
    // x: number of lights in use.
    counts: vec4<u32>,
    // x: the pre-exposure (render::gpu): what the output is multiplied by.
    params: vec4<f32>,
    lights: array<Light, 8>,
    // The frames whose matter can hide a light (src/blockers.rs).
    blockers: array<Blocker, 8>,
};

// One frame's coarse matter placed for the shadow test (src/blockers.rs).
struct Blocker {
    // xyz: the frame's origin relative to the camera, root axes, meters;
    // w: 1 a frame with surface tiles, 2 a cell frame.
    origin: vec4<f32>,
    // Columns of the rotation from frame axes to root axes; w unused.
    ax: vec4<f32>,
    ay: vec4<f32>,
    az: vec4<f32>,
    // xyz: the center of the ball holding its matter, relative to the
    // camera, root axes; w: its radius, meters.
    ball: vec4<f32>,
    // Surface tiles: the ellipsoid's radii radius_xy (x) and radius_z (y).
    // Cells: the cell's lowest corner, frame coordinates (xyz), and half
    // the sample edge (w, the spacing of the distance grid), meters.
    shape: vec4<f32>,
    // x: the spacing of the points tested; y: the stretch inside a cell
    // frame's matter that is not counted; z: the finest shape the matter
    // holds (the least baseline of the curvature), meters.
    spacing: vec4<f32>,
    // x: the first value in blocker_data; y: values per edge of a cell's
    // distance grid.
    at: vec4<u32>,
};

struct Model {
    // Columns of the rotation from frame axes to root axes.
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    // xyz: camera-relative cell origin, root axes, meters; w: weight.
    offset: vec4<f32>,
    // Camera-relative position of each light as this cell's frame receives
    // it: from where the emitter was one light-travel time before the
    // frame is seen (src/seen.rs). w unused.
    lights: array<vec4<f32>, 8>,
    // Surface tiles (vs_tile): camera distances where the morph toward
    // the parent level begins (x) and is complete (y); zw unused.
    morph: vec4<f32>,
    // Per light (four to a vector), the bits of globals.blockers its
    // points test against (src/blockers.rs).
    shade: array<vec4<u32>, 2>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
// Band radiance per 1 K temperature bucket, W m^-2 sr^-1.
@group(0) @binding(1) var emission_table: texture_2d<f32>;
@group(1) @binding(0) var<uniform> model: Model;
// The frames' coarse matter, one after another (src/blockers.rs).
@group(0) @binding(2) var<storage, read> blocker_data: array<f32>;

// A sheet mesh's rhythms at the time the view shows (src/rhythm.rs,
// rendering.md section 7 item 12): the offsets of its top, meters, at the
// tile's vertices (8p, 8q) (own, 81 values) and (16p, 16q) (parent, 25),
// row major, four to a vec4. All zero for a sheet without rhythms.
struct Rhythm {
    own: array<vec4<f32>, 21>,
    parent: array<vec4<f32>, 7>,
    // xyz: the frame's anchor, frame coordinates, meters; w unused.
    anchor: vec4<f32>,
    // x, y: the reference ellipsoid's radii a and c, meters; z: 1 when
    // the sheet has rhythms; w unused.
    radii: vec4<f32>,
    // The agitation pattern (src/agitation.rs): x, y the finest band
    // displaced, own and the parent's; z 1 when the pattern is on (the
    // mesh is drawn by vs_sheet_agitated).
    agit: vec4<f32>,
    // Per band from AGIT_J_LOW: phase a (whole cell, travel in cells),
    // phase b (the same), the anchor's fraction and phase a's weight.
    bands: array<vec4<f32>, 60>,
    // The offsets, laid out as own and parent, of the sheet this one
    // lies on (src/sheet_mesh.rs, rides_on): what is below it moves by
    // them where a vertex rides. All zero when it lies on none.
    below_own: array<vec4<f32>, 21>,
    below_parent: array<vec4<f32>, 7>,
};

@group(2) @binding(0) var<uniform> rhythm: Rhythm;

// The grids of the uniform: the sheet's own offsets and its parent's,
// and those of the sheet it lies on.
const GRID_OWN: u32 = 0u;
const GRID_PARENT: u32 = 1u;
const GRID_BELOW_OWN: u32 = 2u;
const GRID_BELOW_PARENT: u32 = 3u;

fn grid_offset(grid: u32, n: u32) -> f32 {
    switch grid {
        case 0u: {
            return rhythm.own[n / 4u][n % 4u];
        }
        case 1u: {
            return rhythm.parent[n / 4u][n % 4u];
        }
        case 2u: {
            return rhythm.below_own[n / 4u][n % 4u];
        }
        default: {
            return rhythm.below_parent[n / 4u][n % 4u];
        }
    }
}

// Bilinear between the stored offsets of `grid` around vertex (i, j), as
// src/rhythm.rs (bilinear) and the core library's rhythm_at.
fn rhythm_at(i: u32, j: u32, side: u32, step: u32, grid: u32) -> f32 {
    let p = min(i / step, side - 2u);
    let q = min(j / step, side - 2u);
    let fx = f32(i - p * step) / f32(step);
    let fy = f32(j - q * step) / f32(step);
    let n = p + side * q;
    let g = vec4<f32>(
        grid_offset(grid, n),
        grid_offset(grid, n + 1u),
        grid_offset(grid, n + side),
        grid_offset(grid, n + side + 1u),
    );
    let row0 = (1.0 - fx) * g.x + fx * g.y;
    let row1 = (1.0 - fx) * g.z + fx * g.w;
    return (1.0 - fy) * row0 + fy * row1;
}

// The reference ellipsoid's unit normal through the point p, relative to
// the anchor: the direction a rhythm moves a top along.
fn rhythm_up(p: vec3<f32>) -> vec3<f32> {
    let q = p + rhythm.anchor.xyz;
    let a = rhythm.radii.x;
    let c = rhythm.radii.y;
    return normalize(vec3<f32>(q.x / a / a, q.y / a / a, q.z / c / c));
}

// The agitation pattern (src/agitation.rs, the reference, and
// docs/architecture.md, "The agitation pattern"): the same function in
// f32 through the anchor's split.
const AGIT_J_LOW: i32 = -5;
const AGIT_BANDS: i32 = 20;
const AGIT_NOISE_RMS: f32 = 0.2699;
// Frame axes to lattice axes (TURN in src/agitation.rs), by columns.
const AGIT_TURN: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.483366733, 0.688176353, -0.541082164),
    vec3<f32>(-0.188376754, 0.685370741, 0.703406814),
    vec3<f32>(0.854909820, -0.238076152, 0.460921844),
);

fn agit_hash(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn agit_cell_hash(c: vec3<i32>, j: i32) -> u32 {
    var h = agit_hash(u32(j + 64));
    h = agit_hash(h ^ u32(c.x & 4095));
    h = agit_hash(h ^ u32(c.y & 4095));
    return agit_hash(h ^ u32(c.z & 4095));
}

// The gradient of hash h (one of twelve cube edge midpoints) dotted
// with d.
fn agit_grad(h: u32, d: vec3<f32>) -> f32 {
    let k = h % 12u;
    let s1 = select(1.0, -1.0, (k & 1u) != 0u);
    let s2 = select(1.0, -1.0, (k & 2u) != 0u);
    let g = k / 4u;
    let a = select(d.y, d.x, g < 2u);
    let b = select(d.z, d.y, g == 0u);
    return s1 * a + s2 * b;
}

fn agit_noise(c: vec3<i32>, f: vec3<f32>, j: i32) -> f32 {
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var sum = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
        let d = f - vec3<f32>(o);
        let wt = select(vec3<f32>(1.0) - w, w, o == vec3<i32>(1));
        sum += wt.x * wt.y * wt.z * agit_grad(agit_cell_hash(c + o, j), d);
    }
    return sum;
}

// The pattern's height at rel (relative to the anchor, frame axes) for
// the packed agitation g (src/agitation.rs, pack), bands j >= j_min.
fn pattern(rel: vec3<f32>, g: vec4<f32>, j_min: i32) -> f32 {
    if g.x <= 0.0 || g.y == 0.0 {
        return 0.0;
    }
    var u = vec3<f32>(0.0);
    if g.z <= 1.5 {
        let z = sqrt(max(1.0 - g.z * g.z - g.w * g.w, 0.0));
        u = vec3<f32>(g.z, g.w, select(z, -z, g.y < 0.0));
    }
    let r = AGIT_TURN * rel;
    u = AGIT_TURN * u;
    let l = log2(abs(g.y));
    let j0f = floor(l);
    let f = l - j0f;
    let j0 = i32(j0f);
    let c = vec3<f32>(0.5 * (1.0 - f), (1.0 - f) + 0.5 * f, f);
    let scale = g.x / (length(c) * AGIT_NOISE_RMS);
    var sum = 0.0;
    for (var n = 0; n < 3; n++) {
        let j = j0 - 1 + n;
        let b = j - AGIT_J_LOW;
        if j < j_min || b < 0 || b >= AGIT_BANDS {
            continue;
        }
        let pa = rhythm.bands[3 * b];
        let pb = rhythm.bands[3 * b + 1];
        let fr = rhythm.bands[3 * b + 2];
        let inv = exp2(-f32(j));
        let xa = fr.xyz + r * inv - u * pa.w;
        let fa = floor(xa);
        let va = agit_noise(vec3<i32>(pa.xyz) + vec3<i32>(fa), xa - fa, j);
        let xb = fr.xyz + r * inv - u * pb.w;
        let fb = floor(xb);
        let vb = agit_noise(vec3<i32>(pb.xyz) + vec3<i32>(fb), xb - fb, j);
        let wa = fr.w;
        let wb = 1.0 - wa;
        sum += scale * c[n] * (wa * va + wb * vb) / sqrt(wa * wa + wb * wb);
    }
    return sum;
}

// The unit normal of a top of unit normal n moved by the pattern along
// it: n tilted by the pattern's gradient along the top, by finite
// differences of step delta from p, where the pattern is h0.
fn agit_normal(p: vec3<f32>, n: vec3<f32>, g: vec4<f32>, j_min: i32, h0: f32) -> vec3<f32> {
    let delta = exp2(f32(j_min)) / 16.0;
    let side = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7);
    let t1 = normalize(cross(n, side));
    let t2 = cross(n, t1);
    let g1 = (pattern(p + delta * t1, g, j_min) - h0) / delta;
    let g2 = (pattern(p + delta * t2, g, j_min) - h0) / delta;
    return normalize(n - g1 * t1 - g2 * t2);
}

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) emission_index: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) emission: vec3<f32>,
    @location(5) weight: f32,
};

@vertex
fn vs_surface(in: VsIn) -> VsOut {
    let rot = mat3x3<f32>(model.c0.xyz, model.c1.xyz, model.c2.xyz);
    let rel = rot * in.position + model.offset.xyz;
    let i = in.emission_index;
    let band = textureLoad(
        emission_table,
        vec2<u32>(i % EMISSION_TABLE_WIDTH, i / EMISSION_TABLE_WIDTH),
        0
    ).rgb;
    var out: VsOut;
    out.clip = globals.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = rot * in.normal;
    out.albedo = in.albedo;
    out.roughness = in.roughness;
    out.emission = band * (vec3<f32>(1.0) - in.albedo);
    out.weight = model.offset.w;
    return out;
}

struct TileIn {
    // Relative to the frame's anchor, frame axes, meters.
    @location(0) position: vec3<f32>,
    // The parent level's surface at this vertex, relative to the anchor.
    @location(1) target_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) target_normal: vec3<f32>,
    @location(4) albedo: vec3<f32>,
    @location(5) roughness: f32,
    @location(6) emission_index: u32,
};

// A surface tile vertex (src/tiles.rs): moved from its own position to the
// parent level's as its distance from the camera goes from morph.x to
// morph.y. Shared vertices of two tiles have the same inputs and the same
// offset, so they are drawn at the same point.
@vertex
fn vs_tile(in: TileIn) -> VsOut {
    return tile_vertex(in);
}

// The body of vs_tile, shared with vs_sheet.
fn tile_vertex(in: TileIn) -> VsOut {
    let rot = mat3x3<f32>(model.c0.xyz, model.c1.xyz, model.c2.xyz);
    let d = length(rot * in.position + model.offset.xyz);
    let k = clamp((d - model.morph.x) / max(model.morph.y - model.morph.x, 1.0e-6), 0.0, 1.0);
    let p = mix(in.position, in.target_position, k);
    let rel = rot * p + model.offset.xyz;
    let i = in.emission_index;
    let band = textureLoad(
        emission_table,
        vec2<u32>(i % EMISSION_TABLE_WIDTH, i / EMISSION_TABLE_WIDTH),
        0
    ).rgb;
    var out: VsOut;
    out.clip = globals.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = rot * normalize(mix(in.normal, in.target_normal, k));
    out.albedo = in.albedo;
    out.roughness = in.roughness;
    out.emission = band * (vec3<f32>(1.0) - in.albedo);
    out.weight = model.offset.w;
    return out;
}

struct SheetIn {
    // The tile vertex's fields, for the sheet's top (src/sheet_mesh.rs).
    @location(0) position: vec3<f32>,
    @location(1) target_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) target_normal: vec3<f32>,
    @location(4) albedo: vec3<f32>,
    @location(5) roughness: f32,
    @location(6) emission_index: u32,
    // Presence, own (x) and the parent's (y), 0 to 1; thickness, own (z)
    // and the parent's (w), meters (for seeing through).
    @location(7) presence_thickness: vec4<f32>,
    // The agitation at the vertex, packed (src/agitation.rs, pack).
    @location(8) agitation: vec4<f32>,
    // xyz: extinction per band, per meter; w: mirror reflectance at
    // normal incidence.
    @location(9) extinction_mirror: vec4<f32>,
    // Optical depth along the normal of the sheets above, own and the
    // parent's, per band.
    @location(10) depth_above: vec3<f32>,
    @location(11) parent_depth_above: vec3<f32>,
    // How much of what is below the vertex moves with the sheet this one
    // lies on, own (x) and the parent's (y), 0 to 1; z: the mesh's place
    // among its tile's sheets, from 1 for the lowest.
    @location(12) rides: vec3<f32>,
    // Half the vector between the parent's two vertices whose mean is the
    // target, and the agitation at each, packed.
    @location(13) corner_half: vec3<f32>,
    @location(14) corner_agitation0: vec4<f32>,
    @location(15) corner_agitation1: vec4<f32>,
};

// VsOut's fields and the presence, thickness, and optical depth above,
// morphed between own and the parent's. The position is invariant: both
// draws of a sheet must reach the same depth.
struct SheetOut {
    @invariant @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) emission: vec3<f32>,
    @location(5) weight: f32,
    @location(6) presence: f32,
    @location(7) thickness: f32,
    @location(8) extinction: vec3<f32>,
    @location(9) depth_above: vec3<f32>,
    @location(10) mirror: f32,
};

// A sheet vertex on its way through the vertex stage: the tile vertex,
// and the moves of the top along the normal, own and the parent's, the
// thickness grows by.
struct SheetMoved {
    tile: TileIn,
    own: f32,
    parent: f32,
    // The moves of what is below the vertex, own and the parent's.
    below_own: f32,
    below_parent: f32,
};

// A sheet vertex (src/sheet_mesh.rs) moved by the rhythms' offsets, own
// and the parent's, along the normal (src/rhythm.rs, displaced).
fn sheet_moved(in: SheetIn, vertex: u32) -> SheetMoved {
    let i = vertex % 65u;
    let j = vertex / 65u;
    let own = rhythm_at(i, j, 9u, 8u, GRID_OWN);
    let parent = rhythm_at(i, j, 5u, 16u, GRID_PARENT);
    var tile: TileIn;
    tile.position = in.position;
    tile.target_position = in.target_position;
    if rhythm.radii.z > 0.0 {
        tile.position = in.position + own * rhythm_up(in.position);
        tile.target_position = in.target_position + parent * rhythm_up(in.target_position);
    }
    tile.normal = in.normal;
    tile.target_normal = in.target_normal;
    tile.albedo = in.albedo;
    tile.roughness = in.roughness;
    tile.emission_index = in.emission_index;
    var m: SheetMoved;
    m.tile = tile;
    m.own = own;
    m.parent = parent;
    m.below_own = 0.0;
    m.below_parent = 0.0;
    if in.rides.x > 0.0 {
        m.below_own = in.rides.x * rhythm_at(i, j, 9u, 8u, GRID_BELOW_OWN);
    }
    if in.rides.y > 0.0 {
        m.below_parent = in.rides.y * rhythm_at(i, j, 5u, 16u, GRID_BELOW_PARENT);
    }
    return m;
}

// The sheet vertex moved by m: shaded exactly as a tile vertex of the
// same tile, with its presence moved the same way.
fn sheet_out(in: SheetIn, m: SheetMoved) -> SheetOut {
    let rot = mat3x3<f32>(model.c0.xyz, model.c1.xyz, model.c2.xyz);
    let d = length(rot * m.tile.position + model.offset.xyz);
    let k = clamp((d - model.morph.x) / max(model.morph.y - model.morph.x, 1.0e-6), 0.0, 1.0);
    let v = tile_vertex(m.tile);
    var out: SheetOut;
    // Kept in front of the sheet it lies on (SHEET_ANCHOR_STEPS,
    // SHEET_CAMERA_STEPS).
    let from_anchor = max(length(in.position), length(in.target_position));
    let lift = (in.rides.z - 1.0) * SHEET_ANCHOR_STEPS * F32_STEP * from_anchor;
    let near = in.rides.z * SHEET_CAMERA_STEPS * F32_STEP;
    let drawn = (v.rel + lift * v.normal) * (1.0 - min(near, SHEET_DEPTH_MOST));
    out.clip = globals.view_proj * vec4<f32>(drawn, 1.0);
    out.rel = v.rel;
    out.normal = v.normal;
    out.albedo = v.albedo;
    out.roughness = v.roughness;
    out.emission = v.emission;
    out.weight = v.weight;
    out.presence = mix(in.presence_thickness.x, in.presence_thickness.y, k);
    // The moving top's thickness: the stored one plus the top's moves
    // less the moves of what is below it (src/rhythm.rs,
    // src/agitation.rs). Signed, as stored (src/sheet_mesh.rs,
    // SheetMesh::thickness): below 0 where the top is under what is
    // below, exactly 0 at a vertex without the sheet, which stays 0.
    var thickness = in.presence_thickness.zw;
    if thickness.x != 0.0 {
        thickness.x = thickness.x + m.own - m.below_own;
    }
    if thickness.y != 0.0 {
        thickness.y = thickness.y + m.parent - m.below_parent;
    }
    out.thickness = mix(thickness.x, thickness.y, k);
    out.extinction = in.extinction_mirror.xyz;
    out.depth_above = mix(in.depth_above, in.parent_depth_above, k);
    out.mirror = in.extinction_mirror.w;
    return out;
}

// A sheet vertex of a mesh the agitation pattern does not move.
@vertex
fn vs_sheet(in: SheetIn, @builtin(vertex_index) vertex: u32) -> SheetOut {
    return sheet_out(in, sheet_moved(in, vertex));
}

// A sheet vertex of a mesh whose top the agitation pattern moves: a
// pipeline of its own, so a mesh without it runs none of this. The
// pattern moves the top along the reference ellipsoid's normal by the
// bands the quads carry (rendering.md section 7 item 13), as a function
// of the stored top's position and the time only; the target by the mean
// of its moves at the parent's two vertices; the normals follow.
@vertex
fn vs_sheet_agitated(in: SheetIn, @builtin(vertex_index) vertex: u32) -> SheetOut {
    var m = sheet_moved(in, vertex);
    let jo = i32(rhythm.agit.x);
    let jp = i32(rhythm.agit.y);
    let own_move = pattern(in.position, in.agitation, jo);
    m.tile.position += own_move * rhythm_up(in.position);
    m.own += own_move;
    // The morph factor sheet_out takes: the own normal is used only below
    // 1, the target and its normal only above 0 (mix by 0 or 1 is exact).
    let rot = mat3x3<f32>(model.c0.xyz, model.c1.xyz, model.c2.xyz);
    let d = length(rot * m.tile.position + model.offset.xyz);
    let k = clamp((d - model.morph.x) / max(model.morph.y - model.morph.x, 1.0e-6), 0.0, 1.0);
    if k < 1.0 {
        m.tile.normal = agit_normal(in.position, in.normal, in.agitation, jo, own_move);
    }
    if k > 0.0 {
        let c0 = in.target_position - in.corner_half;
        let c1 = in.target_position + in.corner_half;
        let m0 = pattern(c0, in.corner_agitation0, jp);
        let m1 = pattern(c1, in.corner_agitation1, jp);
        m.tile.target_position += 0.5 * (m0 * rhythm_up(c0) + m1 * rhythm_up(c1));
        let mt = pattern(in.target_position, in.corner_agitation0, jp);
        m.tile.target_normal = agit_normal(in.target_position, in.target_normal, in.corner_agitation0, jp, mt);
        m.parent += 0.5 * (m0 + m1);
    }
    return sheet_out(in, m);
}

// Whether a sheet fragment is not drawn (rendering.md section 7 item 9:
// a sheet is drawn only where it is present and its top is above what is
// below it): the interpolated presence is below one half, or the
// interpolated thickness, signed, is not above 0. The thickness crosses 0
// where the moving top meets what is below it, so the edge there does not
// depend on the depth test telling two nearly equal depths apart.
fn not_shown(in: SheetOut) -> bool {
    return in.presence < 0.5 || in.thickness <= 0.0;
}

// T(s_v) per band at a sheet fragment (the rule at the top of this file).
fn view_transmittance(in: SheetOut, ndv: f32) -> vec3<f32> {
    return exp(-in.extinction * (max(in.thickness, 0.0) / max(ndv, COSINE_FLOOR)));
}

// Schlick's F along the line of sight.
fn view_reflectance(mirror: f32, ndv: f32) -> f32 {
    return mirror + (1.0 - mirror) * pow(1.0 - clamp(ndv, 0.0, 1.0), 5.0);
}

// T_l per band at a sheet fragment with unit normal n (the rule at the
// top of this file): the share of the lights' irradiance at the top that
// crosses the sheet, each light along its own path.
fn light_transmittance(in: SheetOut, n: vec3<f32>) -> vec3<f32> {
    let tau = in.extinction * max(in.thickness, 0.0);
    var through = vec3<f32>(0.0);
    var whole = vec3<f32>(0.0);
    let count = min(globals.counts.x, MAX_LIGHTS);
    for (var i = 0u; i < count; i++) {
        let to_light = model.lights[i].xyz - in.rel;
        let d2 = dot(to_light, to_light);
        if d2 <= 0.0 {
            continue;
        }
        let ndl = dot(n, to_light * inverseSqrt(d2));
        if ndl <= 0.0 {
            continue;
        }
        let e = globals.lights[i].intensity.rgb / d2 * ndl * light_visible(i, in.rel);
        through += e * exp(-tau / max(ndl, COSINE_FLOOR));
        whole += e;
    }
    return select(vec3<f32>(1.0), through / max(whole, vec3<f32>(1.0e-30)), whole > vec3<f32>(0.0));
}

// The first draw of a sheet: what is below it, times (1 - F) T(s_v) T_l
// per band. Not drawn where the interpolated presence is below one half
// or its top is not above what is below it (not_shown).
@fragment
fn fs_sheet_through(in: SheetOut) -> @location(0) vec4<f32> {
    if not_shown(in) {
        discard;
    }
    let n = normalize(in.normal);
    let ndv = dot(n, normalize(-in.rel));
    let f = view_reflectance(in.mirror, ndv);
    return vec4<f32>((1.0 - f) * view_transmittance(in, ndv) * light_transmittance(in, n), 1.0);
}

// The second draw of a sheet: its own terms, added.
@fragment
fn fs_sheet(in: SheetOut) -> @location(0) vec4<f32> {
    if not_shown(in) {
        discard;
    }
    let n = normalize(in.normal);
    let ndv = dot(n, normalize(-in.rel));
    let f = view_reflectance(in.mirror, ndv);
    let opacity = vec3<f32>(1.0) - view_transmittance(in, ndv);
    let diffuse = (1.0 - f) * opacity * in.albedo;
    let color = opacity * in.emission + lit(in.rel, n, in.roughness, diffuse, in.mirror);
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

// A sheet's top seen from beneath while the camera is inside the sheet
// (src/inside.rs, shaders/inside.wgsl): depth only, into a target of its
// own, where the sheet is present. No mirror term: what is beyond the
// top passes, dimmed by the path to the top.
@fragment
fn fs_sheet_beneath(in: SheetOut) {
    if not_shown(in) {
        discard;
    }
}

// A shown sheet above the camera's own while the camera is inside a
// sheet (src/inside.rs, rendering.md section 7 item 14), seen from
// beneath, front faces culled, drawn outermost first. The first draw
// multiplies what is beyond it by T(s_v); the second adds its matter:
//
//   (1 - T(s_v)) (albedo / pi) E T(s_l)
//
// E the lights' irradiance at its top through the sheets above it (tau),
// T(s_l) the light's path across the sheet, s_v and s_l with the floor
// COSINE_FLOOR. No mirror term.
fn beneath_cosine(in: SheetOut) -> f32 {
    return -dot(normalize(in.normal), normalize(-in.rel));
}

@fragment
fn fs_sheet_overhead_through(in: SheetOut) -> @location(0) vec4<f32> {
    if not_shown(in) {
        discard;
    }
    return vec4<f32>(view_transmittance(in, beneath_cosine(in)), 1.0);
}

@fragment
fn fs_sheet_overhead(in: SheetOut) -> @location(0) vec4<f32> {
    if not_shown(in) {
        discard;
    }
    let n = normalize(in.normal);
    let opacity = vec3<f32>(1.0) - view_transmittance(in, beneath_cosine(in));
    // The optical depth along the normal from the lights' side to its
    // underside: the sheets above, then the sheet itself.
    let tau = in.depth_above + in.extinction * max(in.thickness, 0.0);
    var e = vec3<f32>(0.0);
    let count = min(globals.counts.x, MAX_LIGHTS);
    for (var i = 0u; i < count; i++) {
        let to_light = model.lights[i].xyz - in.rel;
        let d2 = dot(to_light, to_light);
        if d2 <= 0.0 {
            continue;
        }
        let ndl = dot(n, to_light * inverseSqrt(d2));
        if ndl <= 0.0 {
            continue;
        }
        let seen = light_visible(i, in.rel);
        e += globals.lights[i].intensity.rgb / d2 * ndl * seen * exp(-tau / max(ndl, COSINE_FLOOR));
    }
    let color = opacity * in.albedo / PI * e;
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

struct TileBelowIn {
    @location(0) position: vec3<f32>,
    @location(1) target_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) target_normal: vec3<f32>,
    @location(4) albedo: vec3<f32>,
    @location(5) roughness: f32,
    @location(6) emission_index: u32,
    // Optical depth along the normal of the shown sheets above, own and
    // the parent's, per band (a second vertex buffer).
    @location(7) depth_above: vec3<f32>,
    @location(8) parent_depth_above: vec3<f32>,
};

// VsOut's fields and the optical depth above, morphed.
struct BelowOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) emission: vec3<f32>,
    @location(5) weight: f32,
    @location(6) depth_above: vec3<f32>,
};

// A tile base under shown sheets while the camera is inside one of
// them: vs_tile with the optical depth above.
@vertex
fn vs_tile_below(in: TileBelowIn) -> BelowOut {
    var tile: TileIn;
    tile.position = in.position;
    tile.target_position = in.target_position;
    tile.normal = in.normal;
    tile.target_normal = in.target_normal;
    tile.albedo = in.albedo;
    tile.roughness = in.roughness;
    tile.emission_index = in.emission_index;
    let rot = mat3x3<f32>(model.c0.xyz, model.c1.xyz, model.c2.xyz);
    let d = length(rot * in.position + model.offset.xyz);
    let k = clamp((d - model.morph.x) / max(model.morph.y - model.morph.x, 1.0e-6), 0.0, 1.0);
    let v = tile_vertex(tile);
    var out: BelowOut;
    out.clip = v.clip;
    out.rel = v.rel;
    out.normal = v.normal;
    out.albedo = v.albedo;
    out.roughness = v.roughness;
    out.emission = v.emission;
    out.weight = v.weight;
    out.depth_above = mix(in.depth_above, in.parent_depth_above, k);
    return out;
}

// A tile base under shown sheets while the camera is inside one of
// them: lit with the light through the sheets above it (no top between
// the camera and the base multiplies it by T_l then).
@fragment
fn fs_tile_below(in: BelowOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let color = in.emission + lit_through(in.rel, n, in.roughness, in.albedo, F0, in.depth_above);
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

// The lights at a point of a sheet's top, per band: sum of
// (diffuse / pi + specular) E, with GGX specular from the reflectance f0
// at normal incidence (the rule at the top of this file).
fn lit(
    rel: vec3<f32>,
    n: vec3<f32>,
    roughness: f32,
    diffuse: vec3<f32>,
    f0: f32,
) -> vec3<f32> {
    return lit_through(rel, n, roughness, diffuse, f0, vec3<f32>(0.0));
}

// lit with each light's irradiance through the optical depth `depth`
// above the point, along the normal: E exp(-depth / max(n . l, c)).
fn lit_through(
    rel: vec3<f32>,
    n: vec3<f32>,
    roughness: f32,
    diffuse: vec3<f32>,
    f0: f32,
    depth: vec3<f32>,
) -> vec3<f32> {
    let v = normalize(-rel);
    let alpha = max(roughness * roughness, MIN_ALPHA);
    let a2 = alpha * alpha;
    let k = 0.5 * alpha;
    let ndv = max(dot(n, v), 1.0e-4);
    let gv = ndv / (ndv * (1.0 - k) + k);
    var color = vec3<f32>(0.0);
    let count = min(globals.counts.x, MAX_LIGHTS);
    for (var i = 0u; i < count; i++) {
        let light = globals.lights[i];
        let to_light = model.lights[i].xyz - rel;
        let d2 = dot(to_light, to_light);
        if d2 <= 0.0 {
            continue;
        }
        let l = to_light * inverseSqrt(d2);
        let ndl = dot(n, l);
        if ndl <= 0.0 {
            continue;
        }
        let seen = light_visible(i, rel);
        if seen <= 0.0 {
            continue;
        }
        let through = exp(-depth / max(ndl, COSINE_FLOOR));
        let irradiance = light.intensity.rgb / d2 * ndl * seen * through;
        let h = normalize(l + v);
        let ndh = max(dot(n, h), 0.0);
        let vdh = max(dot(v, h), 0.0);
        let dd = ndh * ndh * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * dd * dd);
        let g = gv * ndl / (ndl * (1.0 - k) + k);
        let f = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
        let specular = d * g * f / (4.0 * ndl * ndv);
        color += (diffuse / PI + vec3<f32>(specular)) * irradiance;
    }
    return color;
}

// Debug drawing of a mesh's vertices or edges: a fixed unlit color.
@fragment
fn fs_mesh_debug(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(min(vec3<f32>(30.0, 100.0, 60.0) * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

@fragment
fn fs_surface(in: VsOut) -> @location(0) vec4<f32> {
    return shade(in);
}

// The lit radiance of a surface point (the rule at the top of this file).
fn shade(in: VsOut) -> vec4<f32> {
    let n = normalize(in.normal);
    let v = normalize(-in.rel);
    let alpha = max(in.roughness * in.roughness, MIN_ALPHA);
    let a2 = alpha * alpha;
    let k = 0.5 * alpha;
    let ndv = max(dot(n, v), 1.0e-4);
    let gv = ndv / (ndv * (1.0 - k) + k);
    var color = in.emission;
    let count = min(globals.counts.x, MAX_LIGHTS);
    for (var i = 0u; i < count; i++) {
        let light = globals.lights[i];
        let to_light = model.lights[i].xyz - in.rel;
        let d2 = dot(to_light, to_light);
        if d2 <= 0.0 {
            continue;
        }
        let l = to_light * inverseSqrt(d2);
        let ndl = dot(n, l);
        if ndl <= 0.0 {
            continue;
        }
        let seen = light_visible(i, in.rel);
        if seen <= 0.0 {
            continue;
        }
        let irradiance = light.intensity.rgb / d2 * ndl * seen;
        let h = normalize(l + v);
        let ndh = max(dot(n, h), 0.0);
        let vdh = max(dot(v, h), 0.0);
        let dd = ndh * ndh * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * dd * dd);
        let g = gv * ndl / (ndl * (1.0 - k) + k);
        let f = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
        let specular = d * g * f / (4.0 * ndl * ndv);
        color += (in.albedo / PI + vec3<f32>(specular)) * irradiance;
    }
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

// What blocks light (rendering.md section 9 item 3, src/blockers.rs): the
// share V of a light's disc that the frames' coarse matter leaves seen
// from a point. The line from the point to the light's center is followed;
// at the point where the clearance c over the radius r = R' s / d of the
// cone of lines to the disc is least, the share open beside the matter's
// edge, straight or, where the clearance curves up along the line over
// one cone radius (or the matter's resolution) either side, a circle of the curvature the second
// difference gives. V is the least share over the frames tested, 0 or 1
// within SHARE_SNAP of them. blockers::visibility is the same in f64.

// A value at or below this is a face with no tile held.
const NO_TOP: f32 = -1.0e38;
// One of the reference's 256 points over the disc.
const SHARE_SNAP: f32 = 0.00390625;
// A circle of matter over this many disc radii is a straight edge.
const STRAIGHT: f32 = 50.0;
// The most points tested along one line against one frame.
const SHADOW_STEPS: u32 = 96u;

struct Clearance {
    held: bool,
    // Meters, negative in the matter.
    c: f32,
    // Surface tiles: the ellipsoid's normal there, frame axes.
    n: vec3<f32>,
};

fn to_frame(b: Blocker, p: vec3<f32>) -> vec3<f32> {
    let d = p - b.origin.xyz;
    return vec3<f32>(dot(b.ax.xyz, d), dot(b.ay.xyz, d), dot(b.az.xyz, d));
}

fn to_root(b: Blocker, v: vec3<f32>) -> vec3<f32> {
    return v.x * b.ax.xyz + v.y * b.ay.xyz + v.z * b.az.xyz;
}

// The height of q (frame coordinates) above the coarse top.
fn tops_clearance(b: Blocker, q: vec3<f32>) -> Clearance {
    let none = Clearance(false, 0.0, vec3<f32>(0.0));
    let a = b.shape.x;
    let k = (a / b.shape.y) * (a / b.shape.y);
    let r = length(q);
    if r <= 0.0 {
        return none;
    }
    let u = q / r;
    let rho = a * inverseSqrt(u.x * u.x + u.y * u.y + u.z * u.z * k);
    let n = normalize(vec3<f32>(q.x, q.y, q.z * k));
    let h = (r - rho) * dot(u, n);
    let foot = q - h * n;
    var face = 0u;
    var dn = foot.x;
    var st = foot.yz;
    if -foot.x > dn {
        face = 1u;
        dn = -foot.x;
        st = vec2<f32>(-foot.y, foot.z);
    }
    if foot.y > dn {
        face = 2u;
        dn = foot.y;
        st = vec2<f32>(-foot.x, foot.z);
    }
    if -foot.y > dn {
        face = 3u;
        dn = -foot.y;
        st = vec2<f32>(foot.x, foot.z);
    }
    if foot.z > dn {
        face = 4u;
        dn = foot.z;
        st = vec2<f32>(foot.x, foot.y);
    }
    if -foot.z > dn {
        face = 5u;
        dn = -foot.z;
        st = vec2<f32>(foot.x, -foot.y);
    }
    if dn <= 0.0 {
        return none;
    }
    let g = 0.5 * (clamp(st / dn, vec2<f32>(-1.0), vec2<f32>(1.0)) + 1.0) * 64.0;
    let g0 = clamp(floor(g), vec2<f32>(0.0), vec2<f32>(63.0));
    let f = g - g0;
    let base = b.at.x + face * 4225u + u32(g0.x) + 65u * u32(g0.y);
    let c00 = blocker_data[base];
    if c00 <= NO_TOP {
        return none;
    }
    let c10 = blocker_data[base + 1u];
    let c01 = blocker_data[base + 65u];
    let c11 = blocker_data[base + 66u];
    let low = c00 + (c10 - c00) * f.x;
    let high = c01 + (c11 - c01) * f.x;
    return Clearance(true, h - (low + (high - low) * f.y), n);
}

// The signed distance of q (frame coordinates) to a cell frame's level
// set, trilinear in its padded grid, plus the distance to the grid beyond
// it.
fn cell_clearance(b: Blocker, q: vec3<f32>) -> Clearance {
    let step = b.shape.w;
    let m = b.at.y;
    let last = f32(m - 1u);
    let g = (q - b.shape.xyz) / step + 1.0;
    let held = clamp(g, vec3<f32>(0.0), vec3<f32>(last));
    let beyond = length(g - held) * step;
    let base = min(floor(held), vec3<f32>(last - 1.0));
    let f = held - base;
    let i = b.at.x + u32(base.x) + m * (u32(base.y) + m * u32(base.z));
    let mm = m * m;
    let x0 = mix(blocker_data[i], blocker_data[i + 1u], f.x);
    let x1 = mix(blocker_data[i + m], blocker_data[i + m + 1u], f.x);
    let x2 = mix(blocker_data[i + mm], blocker_data[i + mm + 1u], f.x);
    let x3 = mix(blocker_data[i + mm + m], blocker_data[i + mm + m + 1u], f.x);
    let c = mix(mix(x0, x1, f.y), mix(x2, x3, f.y), f.z);
    return Clearance(true, c + beyond, vec3<f32>(0.0));
}

fn clearance(b: Blocker, p: vec3<f32>) -> Clearance {
    let q = to_frame(b, p);
    if b.origin.w < 1.5 {
        return tops_clearance(b, q);
    }
    return cell_clearance(b, q);
}

// The share of a disc on the open side of a straight edge at offset x
// disc radii.
fn segment_share(x: f32) -> f32 {
    let y = clamp(x, -1.0, 1.0);
    return 0.5 + (y * sqrt(max(1.0 - y * y, 0.0)) + asin(y)) / PI;
}

// The area common to circles of radii r and rho with centers e apart.
fn circle_overlap(r: f32, rho: f32, e: f32) -> f32 {
    if e >= r + rho {
        return 0.0;
    }
    if e <= abs(rho - r) {
        let small = min(r, rho);
        return PI * small * small;
    }
    let ca = clamp((e * e + r * r - rho * rho) / (2.0 * e * r), -1.0, 1.0);
    let cb = clamp((e * e + rho * rho - r * r) / (2.0 * e * rho), -1.0, 1.0);
    let k = (-e + r + rho) * (e + r - rho) * (e - r + rho) * (e + r + rho);
    return r * r * acos(ca) + rho * rho * acos(cb) - 0.5 * sqrt(max(k, 0.0));
}

// The share at the middle point m of three along a line (distance,
// clearance), the disc's cone there of radius cone.
fn curved_share(a: vec2<f32>, m: vec2<f32>, b: vec2<f32>, cone: f32) -> f32 {
    let ha = m.x - a.x;
    let hb = b.x - m.x;
    let curve = 2.0 * ((b.y - m.y) / hb - (m.y - a.y) / ha) / (ha + hb);
    let c = m.y;
    if !(curve > 0.0) {
        return segment_share(c / cone);
    }
    let rho = 1.0 / curve - c;
    if !(rho > 0.0) || rho > STRAIGHT * cone {
        return segment_share(c / cone);
    }
    let e = max(c + rho, 0.0);
    return 1.0 - circle_overlap(cone, rho, e) / (PI * cone * cone);
}

// V for the light at light_pos (camera-relative) of disc radius radius,
// seen from rel, against the blockers of mask.
fn visible(rel: vec3<f32>, light_pos: vec3<f32>, radius: f32, mask: u32) -> f32 {
    if mask == 0u {
        return 1.0;
    }
    // A point below a frame's coarse top is lifted onto it.
    var p = rel;
    for (var bi = 0u; bi < 8u; bi++) {
        let b = globals.blockers[bi];
        if (mask & (1u << bi)) == 0u || b.origin.w > 1.5 {
            continue;
        }
        let cl = tops_clearance(b, to_frame(b, p));
        if cl.held && cl.c < 0.0 {
            p += to_root(b, cl.n) * -cl.c;
        }
    }
    let to = light_pos - p;
    let d = length(to);
    if d <= radius {
        return 1.0;
    }
    let u = to / d;
    let disc = radius * d / sqrt((d - radius) * (d + radius));
    var v = 1.0;
    for (var bi = 0u; bi < 8u; bi++) {
        if (mask & (1u << bi)) == 0u {
            continue;
        }
        let b = globals.blockers[bi];
        let mc = p - b.ball.xyz;
        let hb = dot(mc, u);
        let cc = dot(mc, mc) - b.ball.w * b.ball.w;
        let root2 = hb * hb - cc;
        if root2 < 0.0 {
            continue;
        }
        let root = sqrt(root2);
        let s0 = max(-hb - root, 0.0);
        let s1 = min(-hb + root, d);
        if s0 >= s1 {
            continue;
        }
        let spacing = b.spacing.x;
        let spread = max((s1 - s0) / f32(SHADOW_STEPS), spacing);
        var s = max(s0, 0.5 * spacing);
        var leading = true;
        var count = 0u;
        // The point with the least clearance over cone radius: distance
        // along the line, clearance, and their ratio.
        var critical = vec3<f32>(0.0, 0.0, 3.0e38);
        var found = false;
        while s <= s1 && count < SHADOW_STEPS {
            count++;
            let cl = clearance(b, p + u * s);
            if !cl.held {
                s += spread;
                continue;
            }
            if leading && cl.c < 0.0 && s <= b.spacing.y {
                s += spread;
                continue;
            }
            leading = false;
            let x = cl.c / max(disc * s / d, 1.0e-30);
            if x < critical.z {
                critical = vec3<f32>(s, cl.c, x);
                found = true;
            }
            s += max(spread, 0.5 * cl.c);
        }
        if !found {
            continue;
        }
        // The edge's curvature over one cone radius either side.
        let sc = critical.x;
        let cone = max(disc * sc / d, 1.0e-30);
        let h = max(cone, b.spacing.z);
        let before = clearance(b, p + u * (sc - h));
        let after = clearance(b, p + u * (sc + h));
        var share = segment_share(critical.z);
        if before.held && after.held && sc > h {
            share = curved_share(vec2<f32>(sc - h, before.c), critical.xy, vec2<f32>(sc + h, after.c), cone);
        }
        v = min(v, share);
    }
    if v <= SHARE_SNAP {
        return 0.0;
    }
    if v >= 1.0 - SHARE_SNAP {
        return 1.0;
    }
    return v;
}

// V of light i at rel for this draw's frame.
fn light_visible(i: u32, rel: vec3<f32>) -> f32 {
    return visible(rel, model.lights[i].xyz, globals.lights[i].position.w, model.shade[i / 4u][i % 4u]);
}
