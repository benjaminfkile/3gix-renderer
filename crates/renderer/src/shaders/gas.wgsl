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
// - cs_lattice: one column of the lattice of the view per cell
//   (render::gas_pass, module docs, "The lattice"): along the line
//   through the cell's center, steps placed by the gas's own density,
//   each integrated from samples at its two ends:
//
//     L += T_v J (1 - exp(-k ds)),  T_v *= exp(-k ds)
//     J = S / k,  S = sum over layers of k_s,i sum over lights of
//         p_i(theta) E_l + k_a B
//     E_l = (I / d^2) (T_l V)    (T_l V read from the grid)
//
//   k the log mean of the ends' extinction and J the mean of theirs,
//   with M = 0. Stores, per slice, the gas's own radiance (pre-exposed)
//   and the share T_v of what is behind that crosses it.
// - fs_composite_share and fs_composite_light: each pixel reads the
//   lattice at its own depth (cell_read, lattice_read), then the target
//   times the share, then plus the radiance (blending), so what is
//   behind the gas is dimmed and the gas's light added.
//
// The density of a layer at a point is the rule of matter-format.md 14.3
// read from the packed tiles (gas::GasGpu, layer_density): bilinear at
// each stored height, the exponential between two heights, the first
// value below the first height, none above the last, and none at or
// below the frame's coarse top (the frame's own blocker).

const COARSE: u32 = 8u;
const KNOTS: u32 = 8u;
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
    // The lattice (render::gas_pass::Lattice): x the cell width, pixels;
    // y the steps of a column; z, w the cells across and down.
    lattice: vec4<u32>,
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

// The gas's own radiance and the extinction per band at one step sample
// of a line along dir at the camera-relative point p.
struct StepGas {
    k: vec3<f32>,
    source: vec3<f32>,
};

fn step_gas(p: vec3<f32>, dir: vec3<f32>) -> StepGas {
    var out = StepGas(vec3<f32>(0.0), vec3<f32>(0.0));
    let at = gas_place(p);
    if !at.ok {
        return out;
    }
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
    let n = gas_data[0];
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
        out.k += kl;
        out.source += kl * albedo * scattered + kl * (1.0 - albedo) * b;
    }
    return out;
}

// The unit direction the camera sees at a place of the picture (pixels,
// a pixel's center at its index plus one half), and in w the length of
// the unnormalized ray (the depth to a distance along the line).
fn picture_dir(px: vec2<f32>) -> vec4<f32> {
    let ndc = vec2<f32>(px.x / gas.size.x * 2.0 - 1.0, 1.0 - px.y / gas.size.y * 2.0);
    let ray = gas.forward.xyz + gas.right.xyz * (ndc.x * gas.right.w) + gas.up.xyz * (ndc.y * gas.up.w);
    let ray_len = length(ray);
    return vec4<f32>(ray / ray_len, ray_len);
}

// The distance along a column's line at the share u (0 to 1) of its
// steps: piecewise linear through the column's KNOTS + 1 knots.
fn knot_at(kn: ptr<function, array<f32, 9>>, u: f32) -> f32 {
    let x = clamp(u, 0.0, 1.0) * f32(KNOTS);
    let k = min(u32(floor(x)), KNOTS - 1u);
    return mix((*kn)[k], (*kn)[k + 1u], x - f32(k));
}

@group(1) @binding(4) var lattice_light_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(5) var lattice_share_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(6) var<storage, read_write> knots_out: array<vec4<f32>>;

// One column of the lattice (render::gas_pass, module docs): the line
// through the center of cell id.xy from the camera to the farthest depth
// of the pixels that read the cell, or to where it leaves the ball around
// the gas. COARSE extinction samples place KNOTS + 1 knots at equal
// shares of the optical depth (a fifth of the weight spread evenly); the
// steps are equal in that share, and slice i + 1 holds the radiance the
// gas added and the share let through from the camera to the end of
// step i (slice 0: none added, all let through).
@compute @workgroup_size(8, 8, 1)
fn cs_lattice(@builtin(global_invocation_id) id: vec3<u32>) {
    let cells = gas.lattice.zw;
    if id.x >= cells.x || id.y >= cells.y {
        return;
    }
    let c = f32(gas.lattice.x);
    let steps = gas.lattice.y;
    let idx = id.x + id.y * cells.x;
    textureStore(lattice_light_out, vec3<u32>(id.xy, 0u), vec4<f32>(0.0));
    textureStore(lattice_share_out, vec3<u32>(id.xy, 0u), vec4<f32>(1.0));
    let dir = picture_dir((vec2<f32>(id.xy) + 0.5) * c).xyz;
    let span = ball_span(vec3<f32>(0.0), dir);
    let t0 = max(span.x, 0.0);
    var t1 = span.y;
    if t1 > t0 {
        // The pixels whose reads use this cell (between cell centers).
        let lo = max(vec2<i32>(floor((vec2<f32>(id.xy) - 0.5) * c)) - 1, vec2<i32>(0));
        let hi = min(vec2<i32>(ceil((vec2<f32>(id.xy) + 1.5) * c)) + 1, vec2<i32>(gas.size.xy));
        var end = 0.0;
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                let depth = textureLoad(surface_depth, vec2<i32>(x, y), 0);
                if depth <= 0.0 {
                    end = 3.0e38;
                } else {
                    let len = picture_dir(vec2<f32>(f32(x), f32(y)) + 0.5).w;
                    end = max(end, gas.forward.w / depth * len);
                }
            }
        }
        t1 = min(t1, end);
    }
    if t1 <= t0 {
        // No line of the cell meets the gas: every read is of slice 0.
        let none = vec4<f32>(3.0e38);
        knots_out[3u * idx] = none;
        knots_out[3u * idx + 1u] = none;
        knots_out[3u * idx + 2u] = none;
        return;
    }
    let len = t1 - t0;
    var w: array<f32, COARSE>;
    var total = 0.0;
    var let_through = 1.0;
    for (var j = 0u; j < COARSE; j++) {
        let k = extinction_at(dir * (t0 + (f32(j) + 0.5) / f32(COARSE) * len));
        let crossed = exp(-(k.r + k.g + k.b) / 3.0 * len / f32(COARSE));
        w[j] = let_through * (1.0 - crossed);
        let_through *= crossed;
        total += w[j];
    }
    let even = max(total / f32(COARSE), 1.0e-30);
    total += even * f32(COARSE);
    var kn: array<f32, 9>;
    kn[0] = t0;
    kn[KNOTS] = t1;
    var acc = 0.0;
    var j = 0u;
    for (var k = 1u; k < KNOTS; k++) {
        let target_w = total * f32(k) / f32(KNOTS);
        while j < COARSE - 1u && acc + w[j] + even < target_w {
            acc += w[j] + even;
            j++;
        }
        let frac = clamp((target_w - acc) / (w[j] + even), 0.0, 1.0);
        kn[k] = t0 + (f32(j) + frac) * len / f32(COARSE);
    }
    knots_out[3u * idx] = vec4<f32>(kn[0], kn[1], kn[2], kn[3]);
    knots_out[3u * idx + 1u] = vec4<f32>(kn[4], kn[5], kn[6], kn[7]);
    knots_out[3u * idx + 2u] = vec4<f32>(kn[8], 0.0, 0.0, 0.0);
    var tv = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    var prev = t0;
    var a = step_gas(dir * t0, dir);
    for (var i = 0u; i < steps; i++) {
        let next = knot_at(&kn, f32(i + 1u) / f32(steps));
        let ds = next - prev;
        prev = next;
        let b = step_gas(dir * next, dir);
        if ds > 0.0 {
            // The extinction as an exponential between the step's ends
            // (its log mean), and the gas's radiance per extinction as
            // the mean of the ends'.
            let lo = min(a.k, b.k);
            let hi = max(a.k, b.k);
            let ratio = hi / max(lo, vec3<f32>(1.0e-30));
            let k = select((hi - lo) / log(max(ratio, vec3<f32>(1.0))), 0.5 * (a.k + b.k), ratio < vec3<f32>(1.001) | lo <= vec3<f32>(0.0));
            let ja = select(a.source / max(a.k, vec3<f32>(1.0e-30)), vec3<f32>(0.0), a.k <= vec3<f32>(0.0));
            let jb = select(b.source / max(b.k, vec3<f32>(1.0e-30)), vec3<f32>(0.0), b.k <= vec3<f32>(0.0));
            let j = select(0.5 * (ja + jb), ja + jb, a.k <= vec3<f32>(0.0) | b.k <= vec3<f32>(0.0));
            let step_share = exp(-k * ds);
            radiance += tv * j * (1.0 - step_share);
            tv *= step_share;
        }
        a = b;
        let at = vec3<u32>(id.xy, i + 1u);
        textureStore(lattice_light_out, at, vec4<f32>(min(radiance * gas.size.z, vec3<f32>(RADIANCE_MAX)), 0.0));
        textureStore(lattice_share_out, at, vec4<f32>(tv, 1.0));
    }
}

@group(0) @binding(4) var lattice_light: texture_3d<f32>;
@group(0) @binding(5) var lattice_share: texture_3d<f32>;
@group(0) @binding(6) var<storage, read> knots: array<vec4<f32>>;
@group(0) @binding(8) var composite_depth: texture_depth_2d;

// The share of its steps (0 to 1) at which the column of cell idx reaches
// the distance d.
fn column_share(idx: u32, d: f32) -> f32 {
    let a = knots[3u * idx];
    let b = knots[3u * idx + 1u];
    let c = knots[3u * idx + 2u];
    let kn = array<f32, 9>(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x);
    if d <= kn[0] {
        return 0.0;
    }
    for (var k = 0u; k < KNOTS; k++) {
        if d < kn[k + 1u] {
            return (f32(k) + (d - kn[k]) / max(kn[k + 1u] - kn[k], 1.0e-30)) / f32(KNOTS);
        }
    }
    return 1.0;
}

// What the gas adds (light) and lets through (share) between the camera
// and a pixel's depth.
struct GasRead {
    light: vec3<f32>,
    share: vec3<f32>,
};

// The lattice read for one cell at the share u of its steps: between the
// two slices around it, the share let through falling exponentially and
// the light added as by gas of even radiance over the slice.
fn cell_read(cell: vec2<i32>, u: f32) -> GasRead {
    let z = u * f32(gas.lattice.y);
    let z0 = min(u32(floor(z)), gas.lattice.y - 1u);
    let f = clamp(z - f32(z0), 0.0, 1.0);
    let la = textureLoad(lattice_light, vec3<i32>(cell, i32(z0)), 0).rgb;
    let lb = textureLoad(lattice_light, vec3<i32>(cell, i32(z0) + 1), 0).rgb;
    let ta = textureLoad(lattice_share, vec3<i32>(cell, i32(z0)), 0).rgb;
    let tb = textureLoad(lattice_share, vec3<i32>(cell, i32(z0) + 1), 0).rgb;
    // The share of the slice crossed so far: (tb / ta)^f, and the part
    // of the slice's light sent from that far: (1 - q^f) / (1 - q).
    let q = clamp(tb / max(ta, vec3<f32>(1.0e-30)), vec3<f32>(1.0e-30), vec3<f32>(1.0));
    let qf = exp(f * log(q));
    let part = select((1.0 - qf) / (1.0 - q), vec3<f32>(f), q > vec3<f32>(0.999));
    return GasRead(la + (lb - la) * part, ta * qf);
}

// The lattice read for the pixel at px at its own depth d: in each of
// the four nearest cells at the slice of that depth, then bilinear
// between the cells' centers.
fn lattice_read(px: vec2<f32>, d: f32) -> GasRead {
    let c = f32(gas.lattice.x);
    let cells = vec2<i32>(gas.lattice.zw);
    let f = px / c - 0.5;
    let f0 = floor(f);
    let w = f - f0;
    let a = clamp(vec2<i32>(f0), vec2<i32>(0), cells - 1);
    let b = clamp(vec2<i32>(f0) + 1, vec2<i32>(0), cells - 1);
    var v: array<GasRead, 4>;
    let at = array<vec2<i32>, 4>(a, vec2<i32>(b.x, a.y), vec2<i32>(a.x, b.y), b);
    for (var n = 0u; n < 4u; n++) {
        let cell = at[n];
        v[n] = cell_read(cell, column_share(u32(cell.x + cell.y * cells.x), d));
    }
    let light = mix(mix(v[0].light, v[1].light, w.x), mix(v[2].light, v[3].light, w.x), w.y);
    let share = mix(mix(v[0].share, v[1].share, w.x), mix(v[2].share, v[3].share, w.x), w.y);
    return GasRead(light, share);
}

// The distance the pixel at px reads the lattice at: its depth, or
// where its line leaves the ball; negative where its line misses the
// ball (no gas, nothing read).
fn pixel_depth(px: vec2<f32>) -> f32 {
    let r = picture_dir(px);
    let span = ball_span(vec3<f32>(0.0), r.xyz);
    if span.y <= max(span.x, 0.0) {
        return -1.0;
    }
    let depth = textureLoad(composite_depth, vec2<i32>(px), 0);
    if depth > 0.0 {
        return gas.forward.w / depth * r.w;
    }
    return 3.0e38;
}

@fragment
fn fs_composite_share(in: VsOut) -> @location(0) vec4<f32> {
    let d = pixel_depth(in.position.xy);
    if d < 0.0 {
        return vec4<f32>(1.0);
    }
    return vec4<f32>(lattice_read(in.position.xy, d).share, 1.0);
}

@fragment
fn fs_composite_light(in: VsOut) -> @location(0) vec4<f32> {
    let d = pixel_depth(in.position.xy);
    if d < 0.0 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(lattice_read(in.position.xy, d).light, 0.0);
}
