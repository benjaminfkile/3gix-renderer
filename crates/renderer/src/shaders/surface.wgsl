// Lit surfaces of extracted matter.
//
// Output is radiance in W m^-2 sr^-1 per band into a float target: red is
// band 0 (600 to 700 nm), green band 1 (500 to 600 nm), blue band 2 (400 to
// 500 nm), the order of BAND_EDGES in gx-core (long to short wavelength).
// Alpha 1 marks a covered pixel for the exposure pass.
//
// Sheets (src/sheet_mesh.rs, vs_sheet) are seen through by
// rendering.md section 7 item 10, discarded where not present. After the
// bases, each sheet is drawn twice in layer order, lowest first, with the
// depth test on and depth written: fs_sheet_through multiplies what is in
// the target (what is drawn below along the same line) by
// (1 - F) T(s_v) per band (blending: target times source), then fs_sheet
// adds the sheet's own terms (blending: target plus source):
//
//   L = sum over lights of specular(F0 = mirror) * E'
//       + (1 - F) (1 - T(s_v)) (albedo / pi) E'
//       + (1 - T(s_v)) emission
//   T(s) = exp(-k s) per band, k the extinction from the sheet's clarity
//   s_v = d / max(n . v, COSINE_FLOOR), d the morphed thickness
//   F = mirror + (1 - mirror) (1 - n . v)^5  (Schlick, the line of sight)
//   E' = E exp(-tau / max(n . l, COSINE_FLOOR))
//
// mirror is ((r - 1) / (r + 1))^2 from the tile's refractive index; the
// specular term is the GGX term below with Schlick's F at v . h from that
// mirror reflectance. tau is the optical depth along the normal of the
// sheets above the point (src/sheet_mesh.rs), so E' is the light that
// reaches it through them, with n the point's own normal. A tile base
// under shown sheets is drawn by vs_tile_below and fs_tile_below: the
// rule below with E' for E; its emission is not reduced (the sheets above
// multiply it by T(s_v) when they are drawn). A tile without shown sheets
// is drawn by vs_tile and fs_surface exactly as before. While the camera
// is inside a sheet, its top is also drawn from beneath by fs_sheet_beneath
// (depth only) for shaders/inside.wgsl, and every shown sheet above it
// from beneath by fs_sheet_overhead_through and fs_sheet_overhead.
//
// Radiance leaving a surface point toward the camera, per band:
//
//   L = emission + sum over lights of (albedo / pi + specular) * E
//   E = I / d^2 * max(0, n . l)                       (irradiance, W m^-2)
//   emission = band_radiance(T) * (1 - albedo)        (from the lookup table)
//
// Specular is GGX: D * G * F / (4 (n . l) (n . v)) with alpha = roughness^2
// (at least MIN_ALPHA), Smith-Schlick G with k = alpha / 2, and Schlick F
// with a fixed F0 of 0.04. No shadows in v1.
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
// The floor c of the cosines in s_v and s_l (rendering.md section 7 item
// 10): a line stays inside a sheet for at most 1 / c = 20 times its
// thickness. COSINE_FLOOR in src/sheet_mesh.rs.
const COSINE_FLOOR: f32 = 0.05;

struct Light {
    // Camera-relative position as the observer sees the emitter, root
    // axes, meters; w unused. Surfaces use their model's light positions.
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
};

@group(0) @binding(0) var<uniform> globals: Globals;
// Band radiance per 1 K temperature bucket, W m^-2 sr^-1.
@group(0) @binding(1) var emission_table: texture_2d<f32>;
@group(1) @binding(0) var<uniform> model: Model;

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
};

@group(2) @binding(0) var<uniform> rhythm: Rhythm;

fn own_offset(n: u32) -> f32 {
    return rhythm.own[n / 4u][n % 4u];
}

fn parent_offset(n: u32) -> f32 {
    return rhythm.parent[n / 4u][n % 4u];
}

// Bilinear between the stored offsets around vertex (i, j), as
// src/rhythm.rs (bilinear) and the core library's rhythm_at.
fn rhythm_at(i: u32, j: u32, side: u32, step: u32, parent: bool) -> f32 {
    let p = min(i / step, side - 2u);
    let q = min(j / step, side - 2u);
    let fx = f32(i - p * step) / f32(step);
    let fy = f32(j - q * step) / f32(step);
    let n = p + side * q;
    var g = vec4<f32>(own_offset(n), own_offset(n + 1u), own_offset(n + side), own_offset(n + side + 1u));
    if parent {
        g = vec4<f32>(parent_offset(n), parent_offset(n + 1u), parent_offset(n + side), parent_offset(n + side + 1u));
    }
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
    // Extinction per band, per meter.
    @location(9) extinction: vec3<f32>,
    // Optical depth along the normal of the sheets above, own and the
    // parent's, per band.
    @location(10) depth_above: vec3<f32>,
    @location(11) parent_depth_above: vec3<f32>,
    // Mirror reflectance at normal incidence.
    @location(12) mirror: f32,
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
};

// A sheet vertex (src/sheet_mesh.rs) moved by the rhythms' offsets, own
// and the parent's, along the normal (src/rhythm.rs, displaced).
fn sheet_moved(in: SheetIn, vertex: u32) -> SheetMoved {
    let i = vertex % 65u;
    let j = vertex / 65u;
    let own = rhythm_at(i, j, 9u, 8u, false);
    let parent = rhythm_at(i, j, 5u, 16u, true);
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
    out.clip = v.clip;
    out.rel = v.rel;
    out.normal = v.normal;
    out.albedo = v.albedo;
    out.roughness = v.roughness;
    out.emission = v.emission;
    out.weight = v.weight;
    out.presence = mix(in.presence_thickness.x, in.presence_thickness.y, k);
    // The moving top's thickness: the stored one plus the top's moves
    // where the sheet has matter (src/rhythm.rs, src/agitation.rs).
    var thickness = in.presence_thickness.zw;
    if thickness.x > 0.0 {
        thickness.x = max(thickness.x + m.own, 0.0);
    }
    if thickness.y > 0.0 {
        thickness.y = max(thickness.y + m.parent, 0.0);
    }
    out.thickness = mix(thickness.x, thickness.y, k);
    out.extinction = in.extinction;
    out.depth_above = mix(in.depth_above, in.parent_depth_above, k);
    out.mirror = in.mirror;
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

// T(s_v) per band at a sheet fragment (the rule at the top of this file).
fn view_transmittance(in: SheetOut, ndv: f32) -> vec3<f32> {
    return exp(-in.extinction * (max(in.thickness, 0.0) / max(ndv, COSINE_FLOOR)));
}

// Schlick's F along the line of sight.
fn view_reflectance(mirror: f32, ndv: f32) -> f32 {
    return mirror + (1.0 - mirror) * pow(1.0 - clamp(ndv, 0.0, 1.0), 5.0);
}

// The first draw of a sheet: what is below it, times (1 - F) T(s_v) per
// band. Not drawn where the interpolated presence is below one half;
// where its top is under what is below it, the depth test hides it.
@fragment
fn fs_sheet_through(in: SheetOut) -> @location(0) vec4<f32> {
    if in.presence < 0.5 {
        discard;
    }
    let ndv = dot(normalize(in.normal), normalize(-in.rel));
    let f = view_reflectance(in.mirror, ndv);
    return vec4<f32>((1.0 - f) * view_transmittance(in, ndv), 1.0);
}

// The second draw of a sheet: its own terms, added.
@fragment
fn fs_sheet(in: SheetOut) -> @location(0) vec4<f32> {
    if in.presence < 0.5 {
        discard;
    }
    let n = normalize(in.normal);
    let ndv = dot(n, normalize(-in.rel));
    let f = view_reflectance(in.mirror, ndv);
    let opacity = vec3<f32>(1.0) - view_transmittance(in, ndv);
    let diffuse = (1.0 - f) * opacity * in.albedo;
    let color = opacity * in.emission
        + lit(in.rel, n, in.roughness, diffuse, in.mirror, in.depth_above);
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

// A sheet's top seen from beneath while the camera is inside the sheet
// (src/inside.rs, shaders/inside.wgsl): depth only, into a target of its
// own, where the sheet is present. No mirror term: what is beyond the
// top passes, dimmed by the path to the top.
@fragment
fn fs_sheet_beneath(in: SheetOut) {
    if in.presence < 0.5 {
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
    if in.presence < 0.5 {
        discard;
    }
    return vec4<f32>(view_transmittance(in, beneath_cosine(in)), 1.0);
}

@fragment
fn fs_sheet_overhead(in: SheetOut) -> @location(0) vec4<f32> {
    if in.presence < 0.5 {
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
        e += globals.lights[i].intensity.rgb / d2 * ndl * exp(-tau / max(ndl, COSINE_FLOOR));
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

// A tile base under shown sheets: vs_tile with the optical depth above.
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

// A tile base under shown sheets: lit with the light through them.
@fragment
fn fs_tile_below(in: BelowOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let color = in.emission + lit(in.rel, n, in.roughness, in.albedo, F0, in.depth_above);
    return vec4<f32>(min(color * in.weight * globals.params.x, vec3<f32>(RADIANCE_MAX)), 1.0);
}

// The lights at a point under sheets or of a sheet's top, per band:
// sum of (diffuse / pi + specular) E', with GGX specular from the
// reflectance f0 at normal incidence and E' the irradiance through the
// optical depth `depth` above (the rule at the top of this file).
fn lit(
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
        let through = exp(-depth / max(ndl, COSINE_FLOOR));
        let irradiance = light.intensity.rgb / d2 * ndl * through;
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
        let irradiance = light.intensity.rgb / d2 * ndl;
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
