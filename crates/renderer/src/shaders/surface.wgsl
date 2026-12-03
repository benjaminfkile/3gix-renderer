// Lit surfaces of extracted matter.
//
// Output is radiance in W m^-2 sr^-1 per band into a float target: red is
// band 0 (600 to 700 nm), green band 1 (500 to 600 nm), blue band 2 (400 to
// 500 nm), the order of BAND_EDGES in gx-core (long to short wavelength).
// Alpha 1 marks a covered pixel for the exposure pass.
//
// Sheets (src/sheet_mesh.rs, vs_sheet and fs_sheet) are drawn as opaque
// surfaces with their own material, discarded where not present.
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
    // Presence, own (x) and the parent's (y), 0 to 1.
    @location(7) presence: vec2<f32>,
    // Thickness, own and the parent's, meters (for seeing through).
    @location(8) thickness: vec2<f32>,
    // Extinction per band, per meter (for seeing through).
    @location(9) extinction: vec3<f32>,
};

// VsOut's fields and the presence, morphed between own and the parent's.
struct SheetOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) emission: vec3<f32>,
    @location(5) weight: f32,
    @location(6) presence: f32,
};

// A sheet vertex (src/sheet_mesh.rs): moved and shaded exactly as a tile
// vertex of the same tile, with its presence moved the same way.
@vertex
fn vs_sheet(in: SheetIn) -> SheetOut {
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
    var out: SheetOut;
    out.clip = v.clip;
    out.rel = v.rel;
    out.normal = v.normal;
    out.albedo = v.albedo;
    out.roughness = v.roughness;
    out.emission = v.emission;
    out.weight = v.weight;
    out.presence = mix(in.presence.x, in.presence.y, k);
    return out;
}

// An opaque sheet: lit as every surface, and not drawn where the
// interpolated presence is below one half. Where its top is under what is
// below it, the depth test hides it.
@fragment
fn fs_sheet(in: SheetOut) -> @location(0) vec4<f32> {
    if in.presence < 0.5 {
        discard;
    }
    var v: VsOut;
    v.clip = in.clip;
    v.rel = in.rel;
    v.normal = in.normal;
    v.albedo = in.albedo;
    v.roughness = in.roughness;
    v.emission = in.emission;
    v.weight = in.weight;
    return shade(v);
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
