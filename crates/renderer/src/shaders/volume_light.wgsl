// The share V T of each light at the sample centers of a frame's depth-0
// cell (src/volume.rs "Light scattered once", render::volume_light):
// rendering.md section 9 item 3 at the precision of the depth-0 cell.
//
// V is the shadow test of shade.wgsl against the frame's blockers for the
// light (the masks the frame's surfaces use). T is exp(-sum k ds) along
// the line from the sample center toward the light, over SHARE_STEPS equal
// steps of the part of it inside the box around the depth-0 cell's gas, k
// = density * attenuation of the sample containing each step's midpoint.
// VolumeGrid::transmittance_toward is the same loop in f64.
//
// The output holds lights 0 to 3 in the channels of layers 0 to n - 1 and
// lights 4 to 7 in layers n to 2n - 1.

const SHARE_STEPS: u32 = 128u;
// Direction components smaller than this are treated as this, so the slab
// test never divides by zero.
const SHARE_MIN_DIR: f32 = 1.0e-30;

struct ShareJob {
    // xyz: the depth-0 cell's origin relative to the camera, root axes,
    // meters; w: its sample edge, meters.
    origin: vec4<f32>,
    // Columns of the rotation from frame axes to root axes.
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    // xyz: smallest corner of the box around the depth-0 cell's gas,
    // relative to its origin, frame axes, meters; w unused.
    box_min: vec4<f32>,
    // xyz: largest corner of that box; w: samples per axis.
    box_max: vec4<f32>,
    // The lights as the frame receives them, camera-relative, root axes.
    lights: array<vec4<f32>, 8>,
    // Per light, the bits of the blockers to test, four lights a vector.
    masks: array<vec4<u32>, 2>,
    // x: lights in use.
    counts: vec4<u32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> blocker_data: array<f32>;
@group(0) @binding(2) var<uniform> job: ShareJob;
// The depth-0 cell's samples as volume.wgsl reads them: density,
// attenuation, emission index, temperature.
@group(0) @binding(3) var cell_params: texture_3d<f32>;
@group(0) @binding(4) var shares_out: texture_storage_3d<rgba16float, write>;

fn share_safe_dir(d: f32) -> f32 {
    if abs(d) < SHARE_MIN_DIR {
        return select(-SHARE_MIN_DIR, SHARE_MIN_DIR, d >= 0.0);
    }
    return d;
}

// T from c to l, both frame axes relative to the depth-0 cell's origin.
fn transmittance_toward(c: vec3<f32>, l: vec3<f32>) -> f32 {
    let to = l - c;
    let len = length(to);
    if len <= 0.0 {
        return 1.0;
    }
    let u = to / len;
    let inv = vec3<f32>(1.0 / share_safe_dir(u.x), 1.0 / share_safe_dir(u.y), 1.0 / share_safe_dir(u.z));
    let a = (job.box_min.xyz - c) * inv;
    let b = (job.box_max.xyz - c) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    let t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
    let t1 = min(min(hi.x, hi.y), min(hi.z, len));
    if t1 <= t0 {
        return 1.0;
    }
    let n = i32(job.box_max.w);
    let step = job.origin.w;
    let ds = (t1 - t0) / f32(SHARE_STEPS);
    var tau = 0.0;
    for (var i = 0u; i < SHARE_STEPS; i++) {
        let p = c + u * (t0 + (f32(i) + 0.5) * ds);
        let idx = clamp(vec3<i32>(floor(p / step)), vec3<i32>(0), vec3<i32>(n - 1));
        let s = textureLoad(cell_params, idx, 0);
        tau += s.x * s.y * ds;
    }
    return exp(-tau);
}

@compute @workgroup_size(4, 4, 4)
fn cs_light_shares(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(job.box_max.w);
    if id.x >= n || id.y >= n || id.z >= n {
        return;
    }
    let rot = mat3x3<f32>(job.c0.xyz, job.c1.xyz, job.c2.xyz);
    let c = (vec3<f32>(id) + vec3<f32>(0.5)) * job.origin.w;
    let rel = rot * c + job.origin.xyz;
    var low = vec4<f32>(0.0);
    var high = vec4<f32>(0.0);
    for (var l = 0u; l < min(job.counts.x, 8u); l++) {
        let lp = job.lights[l].xyz;
        let v = visible(rel, lp, globals.lights[l].position.w, job.masks[l / 4u][l % 4u]);
        var share = 0.0;
        if v > 0.0 {
            share = v * transmittance_toward(c, transpose(rot) * (lp - job.origin.xyz));
        }
        if l < 4u {
            low[l] = share;
        } else {
            high[l - 4u] = share;
        }
    }
    textureStore(shares_out, id, low);
    textureStore(shares_out, id + vec3<u32>(0u, 0u, n), high);
}
