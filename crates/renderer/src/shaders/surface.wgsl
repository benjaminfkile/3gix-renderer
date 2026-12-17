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

// Light, Globals, Blocker, and the shadow test V are shaders/shade.wgsl,
// put after this text when the module is made (render::gpu).

struct Model {
    // Columns of the rotation from frame axes to root axes.
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    // xyz: camera-relative cell origin, root axes, meters; w: weight.
    offset: vec4<f32>,
    // Camera-relative position of each light as this cell's frame receives
    // it: from where its matter was when the light left it (src/seen.rs).
    // w: the share of the light's intensity the frame receives (light.rs).
    lights: array<vec4<f32>, 8>,
    // Surface tiles (vs_tile): camera distances where the morph toward
    // the parent level begins (x) and is complete (y); z: one more than
    // the first value of the frame's segment of surface_light, 0 when the
    // frame has no shown gas; w: the bits of the order the lights are taken
    // in (ordered_lights), for every draw.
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
// The surface lookup of the frames with gas (render::gas_pass, "Surfaces
// under gas"): a draw whose frame has gas is the frame at model.morph.z -
// 1 among them; its header (SL_HEADER values) here, its block of the
// texture (layout at cs_surface_pack in shaders/gas.wgsl) filtered by the
// sampler.
@group(0) @binding(3) var<storage, read> surface_light: array<f32>;
@group(0) @binding(4) var surface_lookup: texture_2d_array<f32>;
@group(0) @binding(5) var lookup_sampler: sampler;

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

// Many lights (render::gas_pass, "Many lights"): a draw's lights are
// taken strongest first (model.morph.w, the order of
// render::gas_pass::light_order, by what each delivers to the frame's
// origin with nothing in the way), and the rest are skipped as soon as
// the irradiance already gathered at the point is at least LIGHTS_RATIO
// times the most all the remaining could deliver there with nothing in
// the way (each light's intensity times its share over the squared
// distance), in every band: what is skipped is below 1/512 of what is
// drawn. A light whose V is 0 needs no T_l read.
const LIGHTS_RATIO: f32 = 512.0;

struct OrderedLights {
    slot: array<u32, 8>,
    // Per place in the order, the most the light could deliver at the
    // point with nothing in the way; and the sum.
    bound: array<vec3<f32>, 8>,
    total: vec3<f32>,
}

fn ordered_lights(rel: vec3<f32>) -> OrderedLights {
    var out: OrderedLights;
    let count = min(globals.counts.x, MAX_LIGHTS);
    var order = bitcast<u32>(model.morph.w);
    if order == 0u {
        // A draw that gives no order (one light): the slots in turn.
        order = 0x76543210u;
    }
    out.total = vec3<f32>(0.0);
    for (var k = 0u; k < count; k++) {
        let i = (order >> (4u * k)) & 15u;
        out.slot[k] = i;
        out.bound[k] = vec3<f32>(0.0);
        if i < count && model.lights[i].w > 0.0 {
            let to = model.lights[i].xyz - rel;
            out.bound[k] = globals.lights[i].intensity.rgb * model.lights[i].w / max(dot(to, to), 1.0e-30);
        }
        out.total += out.bound[k];
    }
    return out;
}

// True when what is gathered makes all the remaining lights not matter.
fn lights_done(gathered: vec3<f32>, rest: vec3<f32>) -> bool {
    return all(gathered >= rest * LIGHTS_RATIO);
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
    // The gas's light crosses along the normal.
    let under = under_gas(in.rel);
    let eg = gas_irradiance(under, n);
    var through = eg * exp(-tau);
    var whole = eg;
    let count = min(globals.counts.x, MAX_LIGHTS);
    let ordered = ordered_lights(in.rel);
    var rest = ordered.total;
    var gathered = eg;
    for (var taken = 0u; taken < count; taken++) {
        if lights_done(gathered, rest) {
            break;
        }
        let i = ordered.slot[taken];
        rest -= ordered.bound[taken];
        // A light the frame does not receive (share 0) is skipped.
        if model.lights[i].w <= 0.0 {
            continue;
        }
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
        if seen <= 0.0 {
            continue;
        }
        let e = globals.lights[i].intensity.rgb * model.lights[i].w / d2 * ndl * seen * gas_through(under, i);
        through += e * exp(-tau / max(ndl, COSINE_FLOOR));
        whole += e;
        gathered += e;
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
    let under = under_gas(in.rel);
    let eg = gas_irradiance(under, n);
    var e = eg * exp(-tau);
    let count = min(globals.counts.x, MAX_LIGHTS);
    let ordered = ordered_lights(in.rel);
    var rest = ordered.total;
    var gathered = eg;
    for (var taken = 0u; taken < count; taken++) {
        if lights_done(gathered, rest) {
            break;
        }
        let i = ordered.slot[taken];
        rest -= ordered.bound[taken];
        // A light the frame does not receive (share 0) is skipped.
        if model.lights[i].w <= 0.0 {
            continue;
        }
        let to_light = model.lights[i].xyz - in.rel;
        let d2 = dot(to_light, to_light);
        if d2 <= 0.0 {
            continue;
        }
        let ndl = dot(n, to_light * inverseSqrt(d2));
        if ndl <= 0.0 {
            continue;
        }
        let v = light_visible(i, in.rel);
        if v <= 0.0 {
            continue;
        }
        let arriving = globals.lights[i].intensity.rgb * model.lights[i].w / d2 * ndl * v * gas_through(under, i);
        e += arriving * exp(-tau / max(ndl, COSINE_FLOOR));
        gathered += arriving;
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
    // The gas's light, along the normal through the optical depth above
    // (rendering.md section 9 item 4 with section 7 item 10).
    let under = under_gas(rel);
    let eg = gas_irradiance(under, n);
    var color = diffuse / PI * eg * exp(-depth);
    let count = min(globals.counts.x, MAX_LIGHTS);
    let ordered = ordered_lights(rel);
    var rest = ordered.total;
    var gathered = eg;
    for (var taken = 0u; taken < count; taken++) {
        if lights_done(gathered, rest) {
            break;
        }
        let i = ordered.slot[taken];
        rest -= ordered.bound[taken];
        // A light the frame does not receive (share 0) is skipped.
        if model.lights[i].w <= 0.0 {
            continue;
        }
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
        let irradiance = light.intensity.rgb * model.lights[i].w / d2 * ndl * seen * through * gas_through(under, i);
        gathered += irradiance;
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
    let under = under_gas(in.rel);
    let eg = gas_irradiance(under, n);
    color += in.albedo / PI * eg;
    let count = min(globals.counts.x, MAX_LIGHTS);
    let ordered = ordered_lights(in.rel);
    var rest = ordered.total;
    var gathered = eg;
    for (var taken = 0u; taken < count; taken++) {
        if lights_done(gathered, rest) {
            break;
        }
        let i = ordered.slot[taken];
        rest -= ordered.bound[taken];
        // A light the frame does not receive (share 0) is skipped.
        if model.lights[i].w <= 0.0 {
            continue;
        }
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
        let irradiance = light.intensity.rgb * model.lights[i].w / d2 * ndl * seen * gas_through(under, i);
        gathered += irradiance;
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

// V of light i at rel for this draw's frame.
fn light_visible(i: u32, rel: vec3<f32>) -> f32 {
    return visible(rel, model.lights[i].xyz, globals.lights[i].position.w, model.shade[i / 4u][i % 4u]);
}

// The surface lookup (render::gas_pass, "Surfaces under gas"; layout at
// cs_surface_gas in shaders/gas.wgsl). SL_* as there.
const SL_HEADER: u32 = 8u;
const SL_T_SIDE: u32 = 65u;
const SL_LAYERS: u32 = 25u;

// Where a point lies in its frame's surface lookup: ok false when the
// frame has no shown gas.
struct UnderGas {
    ok: bool,
    first: u32,
    face: u32,
    g: vec2<f32>,
    h: f32,
    // The ellipsoid's normal at the point, frame axes. The point's own
    // normal is turned into frame axes by the model's columns.
    n0: vec3<f32>,
};

fn under_gas(rel: vec3<f32>) -> UnderGas {
    var out = UnderGas(false, 0u, 0u, vec2<f32>(0.0), 0.0, vec3<f32>(0.0, 0.0, 1.0));
    let at = u32(model.morph.z);
    if at == 0u {
        return out;
    }
    let first = at - 1u;
    let hb = first * SL_HEADER;
    let d = rel - vec3<f32>(surface_light[hb], surface_light[hb + 1u], surface_light[hb + 2u]);
    let q = vec3<f32>(dot(model.c0.xyz, d), dot(model.c1.xyz, d), dot(model.c2.xyz, d));
    let place = surface_place(q, surface_light[hb + 3u], surface_light[hb + 4u]);
    if !place.ok {
        return out;
    }
    return UnderGas(true, first, place.face, place.g, place.h, place.n);
}

// Where the point reads its frame's block of the lookup's texture: the
// texel coordinates of its grid place (between texel centers, so the
// filter never reaches another face or frame).
fn sl_uv(u: UnderGas) -> vec2<f32> {
    let size = vec2<f32>(textureDimensions(surface_lookup));
    let g = clamp(u.g, vec2<f32>(0.0), vec2<f32>(64.0)) * (f32(SL_T_SIDE - 1u) / 64.0);
    return (g + vec2<f32>(f32(u.first * SL_T_SIDE) + 0.5, 0.5)) / size;
}

fn sl_read(u: UnderGas, layer: u32) -> vec4<f32> {
    return textureSampleLevel(surface_lookup, lookup_sampler, sl_uv(u), u.face * SL_LAYERS + layer, 0.0);
}

// T_l of light i at the point: the optical depth toward it, its
// logarithm filtered between the four places around the point, and
// exponential in height between the coarse top h0 and h1 above it (a
// point below the top taken as on it), the heights filtered too.
fn gas_through(u: UnderGas, i: u32) -> vec3<f32> {
    if !u.ok {
        return vec3<f32>(1.0);
    }
    let hh = sl_read(u, 0u);
    let a = sl_read(u, 1u + 2u * i);
    let b = sl_read(u, 2u + 2u * i);
    let low = surface_light[u.first * SL_HEADER + 5u];
    let f = clamp((u.h - low - hh.x) / max(hh.y, 1.0e-3), 0.0, 4.0);
    let l0 = a.xyz;
    let l1 = vec3<f32>(a.w, b.x, b.y);
    let lg = l0 + (l1 - l0) * f;
    // globals.params.y: the share of the lights' light the tests keep
    // (render::gpu::Renderer::set_surface_gas_terms), 1 otherwise.
    return exp(-exp(lg)) * globals.params.y;
}

// The 9 real spherical harmonics to the second order at the unit d.
fn sh9(d: vec3<f32>) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    );
}

// E_g at the point for the unit normal n (root axes), from the four
// places around the point (at their coarse tops: a point above the top
// takes the value at it): E_up, bilinear in its logarithm (E_g falls
// exponentially past the lit side's edge), times S(n) / S(n0), S the sum
// of the shape (bilinear) with the spherical harmonics at the normal and
// at the ellipsoid's normal n0 there: exact for n0, the second order's
// irradiance for a tilted normal.
fn gas_irradiance(u: UnderGas, n: vec3<f32>) -> vec3<f32> {
    if !u.ok {
        return vec3<f32>(0.0);
    }
    let nf = vec3<f32>(dot(model.c0.xyz, n), dot(model.c1.xyz, n), dot(model.c2.xyz, n));
    let yn = sh9(nf);
    let y0 = sh9(u.n0);
    var v: array<f32, 32>;
    for (var t = 0u; t < 8u; t++) {
        let r = sl_read(u, 17u + t);
        v[4u * t] = r.x;
        v[4u * t + 1u] = r.y;
        v[4u * t + 2u] = r.z;
        v[4u * t + 3u] = r.w;
    }
    var e = vec3<f32>(0.0);
    for (var b = 0u; b < 3u; b++) {
        var at_n = 0.0;
        var at_0 = 0.0;
        for (var q = 0u; q < 9u; q++) {
            at_n += v[4u + b * 9u + q] * yn[q];
            at_0 += v[4u + b * 9u + q] * y0[q];
        }
        e[b] = exp(v[b]) * max(at_n, 0.0) / max(at_0, 1.0e-6);
    }
    // globals.params.z: the share of the gas's light the tests keep, 1
    // otherwise.
    return e * globals.params.z;
}
