// Gas tiles drawn (rendering.md section 9 items 1 to 3, src/gas.rs).
// shaders/shade.wgsl follows this text in the module (render::gpu), so
// the share V of a light's disc is the surface pass's own function.
//
// For one frame with shown gas, three entry points:
//
// - cs_light_grid: the light let through to the points of a coarse grid
//   over the gas, per light: T_l V, per band, where T_l is the share that
//   crosses the gas between the light and the point and V the share of
//   the light's disc that the coarse matter leaves seen. The grid has, per
//   face, GRID_SIDE x GRID_SIDE places at the vertices of an even grid
//   over the face (edges included) and GRID_HEIGHTS heights from the
//   frame's lowest coarse top to the gas's highest stored height, spaced
//   as the square of an even step (closer near the bottom, where the gas
//   is densest). T_l is integrated along the line toward the light with
//   LIGHT_STEPS steps spaced as the square of an even step from the
//   point (closer near it, where the gas is densest along a line that
//   rises) up to where the line leaves the ball around the gas.
// - fs_gas: along every pixel's line from the camera to the first opaque
//   thing drawn (the depth of the surface pass: surfaces and sheets'
//   tops) or to where the line leaves the ball around the gas, VIEW_STEPS
//   steps of equal length over the part inside that ball, each at its
//   midpoint:
//
//     L += T_v S (1 - exp(-k ds)) / k,  T_v *= exp(-k ds)
//     S = sum over layers of k_s,i sum over lights of p_i(theta) E_l
//         + k_a B
//     E_l = (I / d^2) (T_l V)    (T_l V read from the grid)
//
//   with M = 0. Writes the gas's own radiance (pre-exposed) and the
//   share T_v of what is behind that crosses it.
// - fs_composite_share and fs_composite_light: the target times the
//   share, then plus the radiance (blending), so what is behind the gas
//   is dimmed and the gas's light added.
//
// The density of a layer at a point is the rule of matter-format.md 14.3
// read from the packed tiles (gas::GasGpu, layer_density): bilinear at
// each stored height, the exponential between two heights, the first
// value below the first height, none above the last, and none at or
// below the frame's coarse top (the frame's own blocker).

const VIEW_STEPS: u32 = 64u;
const LIGHT_STEPS: u32 = 32u;
const GRID_SIDE: u32 = 32u;
const GRID_HEIGHTS: u32 = 24u;
const RADIANCE_MAX: f32 = 60000.0;
const NO_BLOCKER: u32 = 255u;
const FACE_HEADER: u32 = 11u;

struct GasGlobals {
    // xyz: the frame's origin relative to the camera, root axes, meters;
    // w: the radius of the ball around the gas, meters.
    origin: vec4<f32>,
    // Columns of the rotation from frame axes to root axes.
    ax: vec4<f32>,
    ay: vec4<f32>,
    az: vec4<f32>,
    // x, y: the ellipsoid's radii a and c; z: the gas's highest stored
    // height; w: the lowest coarse top, meters.
    shape: vec4<f32>,
    // The camera's forward (w: the near distance), right (w: the tangent
    // of half the horizontal field), and up (w: of half the vertical) in
    // root axes.
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // Camera-relative position of each light as the frame receives it.
    lights: array<vec4<f32>, 8>,
    // Per light (four to a vector), the bits of globals.blockers its
    // points test against.
    shade: array<vec4<u32>, 2>,
    // x: lights in use; y: the frame's own blocker (NO_BLOCKER: none).
    counts: vec4<u32>,
    // xy: the picture's size, pixels; z: the pre-exposure.
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<uniform> gas: GasGlobals;
@group(0) @binding(2) var<storage, read> blocker_data: array<f32>;
@group(0) @binding(3) var<storage, read> gas_data: array<u32>;

fn word(i: u32) -> f32 {
    return bitcast<f32>(gas_data[i]);
}

fn to_gas_frame(p: vec3<f32>) -> vec3<f32> {
    let d = p - gas.origin.xyz;
    return vec3<f32>(dot(gas.ax.xyz, d), dot(gas.ay.xyz, d), dot(gas.az.xyz, d));
}

// Layer l's density at a place (gas::GasGpu::density).
fn layer_density(at: u32, g: vec2<f32>, h: f32) -> f32 {
    let m = gas_data[at];
    let heights = at + FACE_HEADER;
    let block = heights + m;
    let x = clamp(g, vec2<f32>(0.0), vec2<f32>(64.0));
    let x0 = min(floor(x), vec2<f32>(63.0));
    let f = x - x0;
    let corner = u32(x0.x) + 65u * u32(x0.y);
    if h > word(heights + m - 1u) {
        return 0.0;
    }
    var b = 1u;
    if h > word(heights) {
        while b < m - 1u && h >= word(heights + b) {
            b++;
        }
    }
    let ka = block + (b - 1u) * 4225u + corner;
    let kb = block + b * 4225u + corner;
    let da = mix(mix(word(ka), word(ka + 1u), f.x), mix(word(ka + 65u), word(ka + 66u), f.x), f.y);
    if h <= word(heights) {
        return da;
    }
    let db = mix(mix(word(kb), word(kb + 1u), f.x), mix(word(kb + 65u), word(kb + 66u), f.x), f.y);
    let ha = word(heights + b - 1u);
    let hb = word(heights + b);
    let t = clamp((h - ha) / (hb - ha), 0.0, 1.0);
    if da > 0.0 && db > 0.0 {
        return da * exp(t * log(db / da));
    }
    return da + (db - da) * t;
}

// Where a camera-relative point lies over the frame, with ok false where
// there is no gas: off the ellipsoid, at or below the coarse top, or
// above the highest stored height.
fn gas_place(rel: vec3<f32>) -> Place {
    var at = surface_place(to_gas_frame(rel), gas.shape.x, gas.shape.y);
    if !at.ok || at.h > gas.shape.z {
        at.ok = false;
        return at;
    }
    if gas.counts.y != NO_BLOCKER {
        let top = top_at(globals.blockers[gas.counts.y], at);
        if top.y > 0.5 && at.h <= top.x {
            at.ok = false;
        }
    }
    return at;
}

// The extinction per band summed over the layers at a camera-relative
// point.
fn extinction_at(rel: vec3<f32>) -> vec3<f32> {
    let at = gas_place(rel);
    var k = vec3<f32>(0.0);
    if !at.ok {
        return k;
    }
    let n = gas_data[0];
    for (var l = 0u; l < n; l++) {
        let face = gas_data[1u + 6u * l + at.face];
        if face == 0u {
            continue;
        }
        let d = layer_density(face, at.g, at.h);
        k += d * vec3<f32>(word(face + 1u), word(face + 2u), word(face + 3u));
    }
    return k;
}

// Where the line from o along the unit u meets the ball around the gas:
// the distances in and out (in above out where it misses).
fn ball_span(o: vec3<f32>, u: vec3<f32>) -> vec2<f32> {
    let mc = o - gas.origin.xyz;
    let hb = dot(mc, u);
    let cc = dot(mc, mc) - gas.origin.w * gas.origin.w;
    let root2 = hb * hb - cc;
    if root2 < 0.0 {
        return vec2<f32>(1.0, 0.0);
    }
    let root = sqrt(root2);
    return vec2<f32>(-hb - root, -hb + root);
}

// The frame coordinates of grid place (iu, iv, ih) of a face: the foot
// on the ellipsoid of the face point lifted to the height.
fn grid_point(face: u32, iu: u32, iv: u32, ih: u32) -> vec3<f32> {
    let s = -1.0 + 2.0 * f32(iu) / f32(GRID_SIDE - 1u);
    let t = -1.0 + 2.0 * f32(iv) / f32(GRID_SIDE - 1u);
    var d = vec3<f32>(1.0, s, t);
    switch face {
        case 1u: { d = vec3<f32>(-1.0, -s, t); }
        case 2u: { d = vec3<f32>(-s, 1.0, t); }
        case 3u: { d = vec3<f32>(s, -1.0, t); }
        case 4u: { d = vec3<f32>(s, t, 1.0); }
        case 5u: { d = vec3<f32>(s, -t, -1.0); }
        default: {}
    }
    let a = gas.shape.x;
    let k = (a / gas.shape.y) * (a / gas.shape.y);
    let u = normalize(d);
    let rho = a * inverseSqrt(u.x * u.x + u.y * u.y + u.z * u.z * k);
    let foot = u * rho;
    let n = normalize(vec3<f32>(foot.x, foot.y, foot.z * k));
    let w = f32(ih) / f32(GRID_HEIGHTS - 1u);
    let h = gas.shape.w + (gas.shape.z - gas.shape.w) * w * w;
    return foot + n * h;
}

@group(1) @binding(0) var light_grid_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_light_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let lights = gas.counts.x;
    if id.x >= GRID_SIDE * lights || id.y >= GRID_SIDE || id.z >= 6u * GRID_HEIGHTS {
        return;
    }
    let li = id.x / GRID_SIDE;
    let face = id.z / GRID_HEIGHTS;
    let q = grid_point(face, id.x % GRID_SIDE, id.y, id.z % GRID_HEIGHTS);
    let rel = gas.origin.xyz + q.x * gas.ax.xyz + q.y * gas.ay.xyz + q.z * gas.az.xyz;
    let light_pos = gas.lights[li].xyz;
    let v = visible(rel, light_pos, globals.lights[li].position.w, gas.shade[li / 4u][li % 4u]);
    var share = vec3<f32>(0.0);
    if v > 0.0 {
        let to = light_pos - rel;
        let d = length(to);
        let u = to / d;
        let span = ball_span(rel, u);
        let len = clamp(span.y, 0.0, d);
        var tau = vec3<f32>(0.0);
        var prev = 0.0;
        for (var i = 1u; i <= LIGHT_STEPS; i++) {
            let w = f32(i) / f32(LIGHT_STEPS);
            let s = len * w * w;
            let mid = 0.5 * (prev + s);
            tau += extinction_at(rel + u * mid) * (s - prev);
            prev = s;
        }
        share = exp(-tau) * v;
    }
    textureStore(light_grid_out, id, vec4<f32>(share, 1.0));
}

@group(1) @binding(1) var light_grid: texture_3d<f32>;
@group(1) @binding(2) var grid_sampler: sampler;
@group(1) @binding(3) var surface_depth: texture_depth_2d;

// T_l V of light li at a place, trilinear in the grid of its face.
fn light_share(li: u32, at: Place) -> vec3<f32> {
    let side = f32(GRID_SIDE);
    let span = max(gas.shape.z - gas.shape.w, 1.0e-30);
    let w = sqrt(clamp((at.h - gas.shape.w) / span, 0.0, 1.0));
    let uv = at.g / 64.0 * (side - 1.0) + 0.5;
    let hz = w * f32(GRID_HEIGHTS - 1u) + 0.5;
    let dims = vec3<f32>(side * f32(gas.counts.x), side, 6.0 * f32(GRID_HEIGHTS));
    let c = vec3<f32>(f32(li) * side + uv.x, uv.y, f32(at.face * GRID_HEIGHTS) + hz);
    return textureSampleLevel(light_grid, grid_sampler, c / dims, 0.0).rgb;
}

fn phase(g: f32, c: f32) -> f32 {
    let g2 = g * g;
    let base = 1.0 + g2 - 2.0 * g * c;
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * base * sqrt(base));
}

struct VsOut {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_gas(@builtin(vertex_index) i: u32) -> VsOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0));
}

struct GasOut {
    @location(0) light: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_gas(in: VsOut) -> GasOut {
    let ndc = vec2<f32>(in.position.x / gas.size.x * 2.0 - 1.0, 1.0 - in.position.y / gas.size.y * 2.0);
    let ray = gas.forward.xyz + gas.right.xyz * (ndc.x * gas.right.w) + gas.up.xyz * (ndc.y * gas.up.w);
    let ray_len = length(ray);
    let dir = ray / ray_len;
    var end = 3.0e38;
    let depth = textureLoad(surface_depth, vec2<i32>(in.position.xy), 0);
    if depth > 0.0 {
        end = gas.forward.w / depth * ray_len;
    }
    let span = ball_span(vec3<f32>(0.0), dir);
    let t0 = max(span.x, 0.0);
    let t1 = min(span.y, end);
    var out = GasOut(vec4<f32>(0.0), vec4<f32>(1.0));
    if t1 <= t0 {
        return out;
    }
    let ds = (t1 - t0) / f32(VIEW_STEPS);
    var tv = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    let n = gas_data[0];
    for (var i = 0u; i < VIEW_STEPS; i++) {
        let p = dir * (t0 + (f32(i) + 0.5) * ds);
        let at = gas_place(p);
        if !at.ok {
            continue;
        }
        var k = vec3<f32>(0.0);
        var source = vec3<f32>(0.0);
        // Per light, the irradiance and the cosine of the turn toward the
        // camera.
        var e: array<vec4<f32>, 8>;
        for (var li = 0u; li < gas.counts.x; li++) {
            let to = gas.lights[li].xyz - p;
            let d2 = dot(to, to);
            let shared_light = light_share(li, at);
            let c = dot(-to * inverseSqrt(d2), -dir);
            e[li] = vec4<f32>(globals.lights[li].intensity.rgb / d2 * shared_light, c);
        }
        for (var l = 0u; l < n; l++) {
            let face = gas_data[1u + 6u * l + at.face];
            if face == 0u {
                continue;
            }
            let d = layer_density(face, at.g, at.h);
            if d <= 0.0 {
                continue;
            }
            let kl = d * vec3<f32>(word(face + 1u), word(face + 2u), word(face + 3u));
            let albedo = vec3<f32>(word(face + 4u), word(face + 5u), word(face + 6u));
            let g = word(face + 7u);
            let b = vec3<f32>(word(face + 8u), word(face + 9u), word(face + 10u));
            var scattered = vec3<f32>(0.0);
            for (var li = 0u; li < gas.counts.x; li++) {
                scattered += phase(g, e[li].w) * e[li].rgb;
            }
            k += kl;
            source += kl * albedo * scattered + kl * (1.0 - albedo) * b;
        }
        let step_share = exp(-k * ds);
        let kept = select(source / max(k, vec3<f32>(1.0e-30)) * (1.0 - step_share), source * ds, k * ds < vec3<f32>(1.0e-4));
        radiance += tv * kept;
        tv *= step_share;
    }
    out.light = vec4<f32>(min(radiance * gas.size.z, vec3<f32>(RADIANCE_MAX)), 0.0);
    out.share = vec4<f32>(tv, 1.0);
    return out;
}

@group(0) @binding(4) var gas_light: texture_2d<f32>;
@group(0) @binding(5) var gas_share: texture_2d<f32>;

@fragment
fn fs_composite_share(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(gas_share, vec2<i32>(in.position.xy), 0).rgb, 1.0);
}

@fragment
fn fs_composite_light(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(gas_light, vec2<i32>(in.position.xy), 0).rgb, 0.0);
}
