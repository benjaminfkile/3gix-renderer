// Gas tiles drawn (rendering.md section 9 items 1 to 3, src/gas.rs).
// shaders/shade.wgsl follows this text in the module (render::gpu), so
// the share V of a light's disc is the surface pass's own function.
//
// For one frame with shown gas, three entry points:
//
// - cs_light_grid: the light let through to the points of a coarse grid
//   over the gas, per light: T_l per band (rgb), the share that crosses
//   the gas between the light and the point, and V (a), the share of the
//   light's disc that the coarse matter leaves seen. The grid has, per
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
//   through the cell's center, cut at the slices (the same distances for
//   every column), each piece cut again into steps by its optical depth
//   (march_to), each step integrated from samples at its two ends:
//
//     L += T_v J (1 - exp(-k ds)),  T_v *= exp(-k ds)
//     J = S / k,  S = sum over layers of k_s,i sum over lights of
//         p_i(theta) E_l + k_a B
//     E_l = (I / d^2) T_l V
//
//   k the log mean of the ends' extinction and J the mean of theirs,
//   with M = 0; T_l read from the grid, V from the grid where it is 0 or
//   1 there and from shade.wgsl's visible at the sample elsewhere
//   (light_seen). Stores, per slice, the gas's own radiance
//   (pre-exposed) and the share T_v of what is behind that crosses it.
// - fs_composite: each pixel at its own depth reads the lattice (or,
//   where the columns around it disagree, marches its own line) and
//   writes what is behind (a copy of the picture) times the share plus
//   the radiance.
//
// The density of a layer at a point is the rule of matter-format.md 14.3
// read from the packed tiles (gas::GasGpu, layer_density): bilinear at
// each stored height, the exponential between two heights, the first
// value below the first height, none above the last, and none at or
// below the frame's coarse top (the frame's own blocker).

// The most optical depth (in the band of the largest extinction) one
// step of the march spans (render::gas_pass::TAU_STEP).
const TAU_STEP: f32 = 0.25;
// Halvings that find where the gas begins or ends inside a step: the
// edge to 1/1024 of the step.
const EDGE_HALVINGS: u32 = 10u;
// The most steps between two slices (render::gas_pass::SUB_MAX).
const SUB_MAX: u32 = 16u;
// A filtered V within this of 0 or 1 is taken as the grid's places
// agreeing (one of the reference's 512 points over half the disc).
const V_SNAP: f32 = 0.001953125;
// The share of the picture the four columns around a pixel may differ by
// before the pixel marches its own line (render::gas_pass::FLAG).
const FLAG: f32 = 0.04;
// Below this difference of pre-exposed radiance a pixel never marches
// (render::gas_pass::FLAG_FLOOR).
const FLAG_FLOOR: f32 = 0.0005;
const LIGHT_STEPS: u32 = 32u;
const GRID_SIDE: u32 = 64u;
const GRID_HEIGHTS: u32 = 48u;
const RADIANCE_MAX: f32 = 60000.0;
// The largest optical depth the light grid stores (half precision holds
// up to 65504); e^-TAU_MAX is 0 in any band.
const TAU_MAX: f32 = 60000.0;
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
    // xy: the picture's size, pixels; z: the pre-exposure; w: the
    // longest step, meters.
    size: vec4<f32>,
    // The lattice (render::gas_pass::Lattice): x the cell width, pixels;
    // y the slices besides slice 0; z, w the cells across and down.
    lattice: vec4<u32>,
    // Where the slices lie along every line (slice_dist): x the distance
    // of slice 0, y the scale a, z the step of the logarithm per slice,
    // meters; w the most a step may climb, meters.
    slices: vec4<f32>,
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
    // T_l is integrated whether or not the disc is hidden, so it is smooth
    // across the edge of the lit side and filters between places.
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
    // The optical depth is stored, not T_l: it is far closer to linear
    // between places than its exponential, which linear filtering would
    // overestimate where the line toward the light grazes dense gas.
    textureStore(light_grid_out, id, vec4<f32>(min(tau, vec3<f32>(TAU_MAX)), v));
}

@group(1) @binding(1) var light_grid: texture_3d<f32>;
@group(1) @binding(2) var grid_sampler: sampler;
@group(1) @binding(3) var surface_depth: texture_depth_2d;

// The optical depth toward light li (rgb, T_l its exponential) and V (a)
// at a place, trilinear in the grid of its face.
fn light_share(li: u32, at: Place) -> vec4<f32> {
    let side = f32(GRID_SIDE);
    let span = max(gas.shape.z - gas.shape.w, 1.0e-30);
    let w = sqrt(clamp((at.h - gas.shape.w) / span, 0.0, 1.0));
    let uv = at.g / 64.0 * (side - 1.0) + 0.5;
    let hz = w * f32(GRID_HEIGHTS - 1u) + 0.5;
    let dims = vec3<f32>(side * f32(gas.counts.x), side, 6.0 * f32(GRID_HEIGHTS));
    let c = vec3<f32>(f32(li) * side + uv.x, uv.y, f32(at.face * GRID_HEIGHTS) + hz);
    return textureSampleLevel(light_grid, grid_sampler, c / dims, 0.0);
}

// V of light li at the camera-relative point p: the grid's where all the
// places around agree that the disc is wholly seen or wholly hidden (the
// filtered value is 0 or 1 within V_SNAP), else R3's own function at p,
// so the band where the disc is partly hidden is as sharp as the
// reference's.
fn light_seen(li: u32, p: vec3<f32>, grid_v: f32) -> f32 {
    if grid_v <= V_SNAP {
        return 0.0;
    }
    if grid_v >= 1.0 - V_SNAP {
        return 1.0;
    }
    return visible(p, gas.lights[li].xyz, globals.lights[li].position.w, gas.shade[li / 4u][li % 4u]);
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
        let grid = light_share(li, at);
        let v = light_seen(li, p, grid.a);
        let c = dot(-to * inverseSqrt(d2), -dir);
        e[li] = vec4<f32>(globals.lights[li].intensity.rgb / d2 * exp(-grid.rgb) * v, c);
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

// The distance along a line of slice i of the lattice (render::gas_pass,
// "The lattice"): the same for every line.
fn slice_dist(i: f32) -> f32 {
    return gas.slices.x + gas.slices.y * (exp(i * gas.slices.z) - 1.0);
}

// The slice (0 to the slice count, fractional) at the distance d.
fn slice_of(d: f32) -> f32 {
    let z = log(1.0 + max(d - gas.slices.x, 0.0) / gas.slices.y) / gas.slices.z;
    return clamp(z, 0.0, f32(gas.lattice.y));
}

// The march along one line from the camera: at the distance t, the
// radiance the gas added (light), the share let through (tv), and the
// gas there (its extinction k, and its radiance per extinction j, 0 where
// there is no gas).
struct March {
    t: f32,
    tv: vec3<f32>,
    light: vec3<f32>,
    k: vec3<f32>,
    j: vec3<f32>,
};

fn per_extinction(s: StepGas) -> vec3<f32> {
    return select(s.source / max(s.k, vec3<f32>(1.0e-30)), vec3<f32>(0.0), s.k <= vec3<f32>(0.0));
}

fn march_start(dir: vec3<f32>, t: f32) -> March {
    let s = step_gas(dir * t, dir);
    return March(t, vec3<f32>(1.0), vec3<f32>(0.0), s.k, per_extinction(s));
}

// One step of m along dir to the distance t, where the gas is b: the
// extinction as an exponential between the step's ends (its log mean),
// the radiance per extinction as the mean of the ends'. Where the gas
// begins or ends inside the step (a top, the highest stored height), the
// edge is found by EDGE_HALVINGS halvings, as the reference splits its
// step there, and the gas end's values hold up to it.
fn march_step(m: ptr<function, March>, dir: vec3<f32>, t: f32, b: StepGas) {
    let ds = t - (*m).t;
    let jb = per_extinction(b);
    if ds > 0.0 {
        let ka = (*m).k;
        let a_in = any(ka > vec3<f32>(0.0));
        let b_in = any(b.k > vec3<f32>(0.0));
        var step = Step(vec3<f32>(0.0), vec3<f32>(0.0), ds);
        if a_in && b_in {
            step = log_mean(ka, (*m).j, b.k, jb, ds);
        } else if a_in || b_in {
            var lo = (*m).t;
            var hi = t;
            for (var i = 0u; i < EDGE_HALVINGS; i++) {
                let mid = 0.5 * (lo + hi);
                if gas_place(dir * mid).ok == a_in {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // The gas at the edge, read on its side.
            if a_in {
                let e = step_gas(dir * lo, dir);
                step = log_mean(ka, (*m).j, e.k, per_extinction(e), lo - (*m).t);
            } else {
                let e = step_gas(dir * hi, dir);
                step = log_mean(e.k, per_extinction(e), b.k, jb, t - hi);
            }
        }
        let share = exp(-step.k * step.len);
        (*m).light += (*m).tv * step.j * (1.0 - share);
        (*m).tv *= share;
    }
    (*m).t = t;
    (*m).k = b.k;
    (*m).j = jb;
}

// The gas over one step of length len: its extinction k and radiance per
// extinction j.
struct Step {
    k: vec3<f32>,
    j: vec3<f32>,
    len: f32,
};

// A step between ends of extinction ka and kb and radiance per extinction
// ja and jb: the extinction as an exponential between the ends (its log
// mean), the radiance per extinction as the mean of the ends' (the end
// with gas alone where the other has none).
fn log_mean(ka: vec3<f32>, ja: vec3<f32>, kb: vec3<f32>, jb: vec3<f32>, len: f32) -> Step {
    let lo = min(ka, kb);
    let hi = max(ka, kb);
    let ratio = hi / max(lo, vec3<f32>(1.0e-30));
    let k = select((hi - lo) / log(max(ratio, vec3<f32>(1.0))), 0.5 * (ka + kb), ratio < vec3<f32>(1.001) | lo <= vec3<f32>(0.0));
    let j = select(0.5 * (ja + jb), ja + jb, ka <= vec3<f32>(0.0) | kb <= vec3<f32>(0.0));
    return Step(k, j, max(len, 0.0));
}

// How fast the line along dir climbs at the camera-relative point p: the
// cosine between it and the frame's outward direction there.
fn climb(p: vec3<f32>, dir: vec3<f32>) -> f32 {
    let q = to_gas_frame(p);
    let d = vec3<f32>(dot(gas.ax.xyz, dir), dot(gas.ay.xyz, dir), dot(gas.az.xyz, dir));
    return abs(dot(normalize(q), d));
}

// m carried to the distance t: the span cut into equal steps by the
// reference's step rule, as coarse as render::gas_pass allows (its
// module docs): no step climbs more than gas.slices.w (half the
// smallest stored height spacing), none is longer than gas.size.w (half
// the edge of a quad of the gas tiles), and none spans more than
// TAU_STEP of optical depth (by the larger extinction of its ends); at
// least one and at most SUB_MAX.
fn march_to(m: ptr<function, March>, dir: vec3<f32>, t: f32) {
    let t0 = (*m).t;
    let len = t - t0;
    if len <= 0.0 {
        return;
    }
    let b = step_gas(dir * t, dir);
    let ka = (*m).k;
    let kmax = max(max(max(ka.r, ka.g), ka.b), max(max(b.k.r, b.k.g), b.k.b));
    let rise = max(climb(dir * t0, dir), climb(dir * t, dir));
    let wanted = max(max(kmax * len / TAU_STEP, len * rise / gas.slices.w), len / gas.size.w);
    let n = u32(clamp(ceil(wanted), 1.0, f32(SUB_MAX)));
    for (var i = 1u; i < n; i++) {
        let ti = t0 + len * f32(i) / f32(n);
        march_step(m, dir, ti, step_gas(dir * ti, dir));
    }
    march_step(m, dir, t, b);
}

@group(1) @binding(4) var lattice_light_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(5) var lattice_share_out: texture_storage_3d<rgba16float, write>;

// One column of the lattice (render::gas_pass, module docs): the line
// through the center of cell id.xy, from where it enters the ball around
// the gas to the farthest depth of the pixels that read the cell, or to
// where it leaves the ball. Slice i holds the radiance the gas added
// (pre-exposed) and the share let through from the camera to the slice's
// distance (slice_dist), the same for every column, and (alpha of the
// light) where along the line those values hold.
@compute @workgroup_size(8, 8, 1)
fn cs_lattice(@builtin(global_invocation_id) id: vec3<u32>) {
    let cells = gas.lattice.zw;
    if id.x >= cells.x || id.y >= cells.y {
        return;
    }
    let c = f32(gas.lattice.x);
    let slices = gas.lattice.y;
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
    let marched = t1 > t0;
    var m = March(t0, vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if marched {
        m = march_start(dir, t0);
    }
    for (var i = 0u; i <= slices; i++) {
        if marched {
            var d = min(slice_dist(f32(i)), t1);
            if i == slices {
                d = t1;
            }
            if d > m.t {
                march_to(&m, dir, d);
            }
        }
        // Where the slice's values hold along the line, as an offset in
        // slices from its own distance: before the column begins they
        // hold up to t0, after it ends they are those at t1.
        var offset = 0.0;
        if marched {
            let held = clamp(slice_dist(f32(i)), t0, t1);
            offset = clamp(slice_of(held) - f32(i), -1.0, 1.0);
        }
        let at = vec3<u32>(id.xy, i);
        textureStore(lattice_light_out, at, vec4<f32>(min(m.light * gas.size.z, vec3<f32>(RADIANCE_MAX)), offset));
        textureStore(lattice_share_out, at, vec4<f32>(m.tv, 1.0));
    }
}

@group(1) @binding(6) var lattice_light: texture_3d<f32>;
@group(1) @binding(7) var lattice_share: texture_3d<f32>;
@group(1) @binding(9) var behind: texture_2d<f32>;

// What the gas adds (light, pre-exposed) and lets through (share) between
// the camera and a pixel's depth.
struct GasRead {
    light: vec3<f32>,
    share: vec3<f32>,
};

// A pixel's own line marched from t0 to t1, cut at the lattice's slices
// as a column is, so a pixel marched and a pixel read agree.
fn pixel_march(dir: vec3<f32>, t0: f32, t1: f32) -> GasRead {
    var m = march_start(dir, t0);
    let slices = gas.lattice.y;
    for (var i = 0u; i <= slices; i++) {
        var d = min(slice_dist(f32(i)), t1);
        if i == slices {
            d = t1;
        }
        if d > m.t {
            march_to(&m, dir, d);
        }
        if m.t >= t1 {
            break;
        }
    }
    return GasRead(min(m.light * gas.size.z, vec3<f32>(RADIANCE_MAX)), m.tv);
}

// The lattice read for one cell at the slice z (fractional): between
// the two slices around it, at the distances their values hold (the
// light texture's alpha), the share let through falling exponentially
// and the light added as by gas of even radiance between them.
fn cell_read(cell: vec2<i32>, z: f32) -> GasRead {
    let k = min(i32(floor(z)), i32(gas.lattice.y) - 1);
    let a = textureLoad(lattice_light, vec3<i32>(cell, k), 0);
    let b = textureLoad(lattice_light, vec3<i32>(cell, k + 1), 0);
    let ta = textureLoad(lattice_share, vec3<i32>(cell, k), 0).rgb;
    let tb = textureLoad(lattice_share, vec3<i32>(cell, k + 1), 0).rgb;
    let za = f32(k) + a.a;
    let zb = f32(k + 1) + b.a;
    let f = clamp((z - za) / max(zb - za, 1.0e-6), 0.0, 1.0);
    // The share of the slice crossed so far: (tb / ta)^f, and the part of
    // the slice's light sent from that far: (1 - q^f) / (1 - q).
    let q = clamp(tb / max(ta, vec3<f32>(1.0e-30)), vec3<f32>(1.0e-30), vec3<f32>(1.0));
    let qf = exp(f * log(q));
    let part = select((1.0 - qf) / (1.0 - q), vec3<f32>(f), q > vec3<f32>(0.999));
    return GasRead(a.rgb + (b.rgb - a.rgb) * part, ta * qf);
}

// Each pixel at its own depth (the surface pass's, or the far end of the
// gas): what is behind (a copy of the picture) times the share let
// through, plus the gas's radiance. The lattice is read in the four
// cells around the pixel at its depth (cell_read), then bilinear between
// the cells' centers, where the four agree within FLAG of the picture
// they give; elsewhere (the gas a few pixels thick, an edge of matter
// behind the gas, a sharp band of shadow) the pixel marches its own line.
@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let px = in.position.xy;
    let ip = vec2<i32>(px);
    let back = textureLoad(behind, ip, 0);
    let r = picture_dir(px);
    let span = ball_span(vec3<f32>(0.0), r.xyz);
    let t0 = max(span.x, 0.0);
    if span.y <= t0 {
        return back;
    }
    let depth = textureLoad(surface_depth, ip, 0);
    var d = 3.0e38;
    if depth > 0.0 {
        d = gas.forward.w / depth * r.w;
    }
    if d <= t0 {
        return back;
    }
    let z = slice_of(d);
    let c = f32(gas.lattice.x);
    let cells = vec2<i32>(gas.lattice.zw);
    let fc = px / c - 0.5;
    let f0 = floor(fc);
    let w = fc - f0;
    let a = clamp(vec2<i32>(f0), vec2<i32>(0), cells - 1);
    let b = clamp(vec2<i32>(f0) + 1, vec2<i32>(0), cells - 1);
    let corners = array<vec2<i32>, 4>(a, vec2<i32>(b.x, a.y), vec2<i32>(a.x, b.y), b);
    var v: array<GasRead, 4>;
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(0.0);
    for (var n = 0u; n < 4u; n++) {
        v[n] = cell_read(corners[n], z);
        let seen = v[n].light + v[n].share * back.rgb;
        lo = min(lo, seen);
        hi = max(hi, seen);
    }
    var g: GasRead;
    if any(hi - lo > FLAG * hi + FLAG_FLOOR) {
        g = pixel_march(r.xyz, t0, min(span.y, d));
    } else {
        let light = mix(mix(v[0].light, v[1].light, w.x), mix(v[2].light, v[3].light, w.x), w.y);
        let share = mix(mix(v[0].share, v[1].share, w.x), mix(v[2].share, v[3].share, w.x), w.y);
        g = GasRead(light, share);
    }
    return vec4<f32>(back.rgb * g.share + g.light, back.a);
}
