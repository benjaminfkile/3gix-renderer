// The view from inside a sheet (src/inside.rs, rendering.md section 7
// item 14): a full-screen pass over the radiance target, run only while
// the camera is inside a sheet, after the sprites.
//
// Per pixel, s is the distance along the pixel's line to the nearer of
// the drawn point (the surface pass's depth) and the sheet's top seen
// from beneath (its own depth target): what lies inside the sheet is
// seen across the distance to it, what lies beyond the top across the
// distance to the top. Two draws, as the sheets of surface.wgsl:
// fs_inside_through multiplies what is in the target by T(s) per band
// (target times source), then fs_inside adds the sheet's matter
// (target plus source):
//
//   L = T(s) L_drawn + (1 - T(s)) (albedo / pi) E
//   T(s) = exp(-k s) per band
//
// with k, albedo, and E those of src/inside.rs (InsideView). A line that
// meets neither ends inside the sheet: T is 0 where k is above 0.

// The largest pre-exposed value written (RADIANCE_MAX in render::gpu).
const RADIANCE_MAX: f32 = 60000.0;
// A length no line inside a sheet reaches, meters.
const ENDLESS: f32 = 1.0e30;

struct Inside {
    // xyz: extinction per band, per meter; w unused.
    extinction: vec4<f32>,
    // xyz: (albedo / pi) E times the pre-exposure; w unused.
    glow: vec4<f32>,
    // x: the near plane, meters; y: tan(fov_y / 2); z: width over height;
    // w unused.
    view: vec4<f32>,
};

@group(0) @binding(0) var<uniform> inside: Inside;
// Reversed-z depth of what is drawn (the surface pass).
@group(0) @binding(1) var scene_depth: texture_depth_2d;
// Reversed-z depth of the sheet's top seen from beneath.
@group(0) @binding(2) var top_depth: texture_depth_2d;

@vertex
fn vs_inside(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(2.0 * x - 1.0, 2.0 * y - 1.0, 0.0, 1.0);
}

// s for the pixel at frag: the depth is near / (distance along the view
// direction), so the distance along the line is that times the length
// of the line's direction scaled to 1 along the view direction.
fn path(frag: vec4<f32>) -> f32 {
    let p = vec2<i32>(frag.xy);
    let z = max(textureLoad(scene_depth, p, 0), textureLoad(top_depth, p, 0));
    if z <= 0.0 {
        return ENDLESS;
    }
    let size = vec2<f32>(textureDimensions(scene_depth));
    let ndc = vec2<f32>(2.0 * frag.x / size.x - 1.0, 1.0 - 2.0 * frag.y / size.y);
    let t = inside.view.y;
    let line = vec3<f32>(ndc.x * t * inside.view.z, ndc.y * t, 1.0);
    return inside.view.x / z * length(line);
}

fn transmittance(frag: vec4<f32>) -> vec3<f32> {
    return exp(-inside.extinction.xyz * path(frag));
}

@fragment
fn fs_inside_through(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(transmittance(frag), 1.0);
}

@fragment
fn fs_inside(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let glow = (vec3<f32>(1.0) - transmittance(frag)) * inside.glow.xyz;
    return vec4<f32>(min(glow, vec3<f32>(RADIANCE_MAX)), 1.0);
}
