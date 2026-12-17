// Gas tiles drawn (rendering.md section 9 items 1 to 3, src/gas.rs).
// shaders/shade.wgsl follows this text in the module (render::gpu), so
// the share V of a light's disc is the surface pass's own function.
//
// For one frame with shown gas:
//
// - cs_map_start and cs_light_map: the clearance map of the frame's own
//   coarse matter per light (map_seen; render::gas_pass, "The clearance
//   map"), made with the light grid and in the same parts.
// - cs_light_grid: the light let through to the points of a coarse grid
//   over the gas, per light: the optical depth per band (rgb; T_l, the
//   share that crosses the gas between the light and the point, is the
//   exponential of minus it), and V (a) from the clearance map, used only
//   to tell where the disc is wholly hidden. The grid has, per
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
//   with M = 0; T_l read from the grid, V from the clearance map against
//   the frame's own matter and from shade.wgsl's visible against any
//   other frame's (light_seen). Stores, per slice, the gas's own radiance
//   (pre-exposed) and the share T_v of what is behind that crosses it.
// - fs_composite: each pixel at its own depth reads the lattice and
//   writes what is behind (a copy of the picture) times the share plus
//   the radiance; where the columns around it disagree it lists the
//   pixel instead, and cs_march_args and cs_march_pixels march the
//   listed pixels' own lines in whole workgroups and write them.
//
// The density of a layer at a point is the rule of matter-format.md 14.3
// read from the packed gas (gas::GasVolume; packed, layer_density): one
// filtered read per four layers, bilinear between vertices, linear
// between height levels spaced by gas::VOLUME_SPACING of the gas's
// steepest e-folding height, the first value below the first height,
// none above a tile's last, and none at or below the frame's coarse top
// (the frame's own blocker).

// The most optical depth (in the band of the largest extinction) one
// step of the march spans (render::gas_pass::TAU_STEP).
const TAU_STEP: f32 = 0.25;
// Halvings that find where the gas begins or ends inside a step: the
// edge to 1/1024 of the step.
const EDGE_HALVINGS: u32 = 10u;
// The most steps between two slices (render::gas_pass::SUB_MAX).
const SUB_MAX: u32 = 64u;
// Texels per edge of the clearance map of one light
// (render::gas_pass::MAP_SIDE), and clearances read along each of its
// lines (render::gas_pass::MAP_STEPS).
const MAP_SIDE: u32 = 256u;
const MAP_STEPS: u32 = 128u;
// The clearance the map holds at most, meters: a line clearing the matter
// by more is far from any shade (half precision holds up to 65504).
const MAP_CLEAR: f32 = 60000.0;
// The share of the picture the four columns around a pixel may differ by
// before the pixel marches its own line (render::gas_pass::FLAG).
const FLAG: f32 = 0.04;
// Below this difference of pre-exposed radiance a pixel never marches
// (render::gas_pass::FLAG_FLOOR).
const FLAG_FLOOR: f32 = 0.0005;
// The optical depth one slice may hold where a pixel reads inside it
// (render::gas_pass::TAU_SLICE), and how far inside counts (a share of
// the slice from either end, below which the reading is the column's own
// value).
const TAU_SLICE: f32 = 0.3;
const SLICE_INSIDE: f32 = 0.01;
// The share of the picture the four columns may differ by at all before
// the pixel marches its own line, however even the change
// (render::gas_pass::FLAG_WIDE).
const FLAG_WIDE: f32 = 0.15;
// Pixels per workgroup of cs_march_pixels.
const MARCH_GROUP: u32 = 64u;
const LIGHT_STEPS: u32 = 32u;
const GRID_SIDE: u32 = 64u;
const GRID_HEIGHTS: u32 = 96u;
const RADIANCE_MAX: f32 = 60000.0;
// The largest optical depth the light grid stores (half precision holds
// up to 65504); e^-TAU_MAX is 0 in any band.
const TAU_MAX: f32 = 60000.0;
const NO_BLOCKER: u32 = 255u;
// Words of gas_data before the first layer's constants, and per layer
// and face (gas::TABLE_HEADER, gas::TABLE_STRIDE).
const TABLE_HEADER: u32 = 8u;
const TABLE_STRIDE: u32 = 12u;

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
    // x: lights in use; y: the frame's own blocker (NO_BLOCKER: none);
    // z, w: the light grid's layers made this frame (cs_light_grid).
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
@group(0) @binding(4) var gas_volume: texture_3d<f32>;
@group(0) @binding(5) var grid_sampler: sampler;

fn word(i: u32) -> f32 {
    return bitcast<f32>(gas_data[i]);
}

fn to_gas_frame(p: vec3<f32>) -> vec3<f32> {
    let d = p - gas.origin.xyz;
    return vec3<f32>(dot(gas.ax.xyz, d), dot(gas.ay.xyz, d), dot(gas.az.xyz, d));
}

// The densities of layers 4 s to 4 s + 3 at a place, each divided by its
// scale: one filtered read of the packed gas (gas::GasVolume, its
// density): bilinear between the tile's vertices, linear between the
// height levels, the level clamped to the grid.
fn packed(s: u32, at: Place) -> vec4<f32> {
    let levels = gas_data[1];
    let slabs = f32(gas_data[4]);
    let lv = clamp((at.h - word(2u)) / word(3u), 0.0, f32(levels - 1u));
    let g = clamp(at.g, vec2<f32>(0.0), vec2<f32>(64.0));
    let x = (f32(s) * 65.0 + g.x + 0.5) / (65.0 * slabs);
    let y = (g.y + 0.5) / 65.0;
    let z = (f32(at.face * levels) + lv + 0.5) / (6.0 * f32(levels));
    return textureSampleLevel(gas_volume, grid_sampler, vec3<f32>(x, y, z), 0.0);
}

// The first word of layer l's constants on a face in gas_data
// (gas::GasVolume, its table).
fn layer_at(l: u32, face: u32) -> u32 {
    return TABLE_HEADER + (l * 6u + face) * TABLE_STRIDE;
}

// Layer l's density at a place, kg/m^3, from its share of the texel t:
// none above its tile's last stored height or where it has no tile.
fn layer_density(t: vec4<f32>, l: u32, base: u32, h: f32) -> f32 {
    let top = gas_data[base + 11u];
    if top == 0u || h > bitcast<f32>(top) {
        return 0.0;
    }
    return t[l % 4u] * word(base + 7u);
}

// Where a camera-relative point lies over the frame, with ok false where
// there is no gas: off the ellipsoid, at or below the coarse top, or
// above the highest stored height.
fn gas_place(rel: vec3<f32>) -> Place {
    return gas_place_cut(rel, true);
}

// gas_place, with the frame's coarse top cutting the gas or not (cut
// false: the gas below a top read as at it, for cs_light_grid).
fn gas_place_cut(rel: vec3<f32>, cut: bool) -> Place {
    var at = surface_place(to_gas_frame(rel), gas.shape.x, gas.shape.y);
    if !at.ok || at.h > gas.shape.z {
        at.ok = false;
        return at;
    }
    if cut && gas.counts.y != NO_BLOCKER {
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
    return extinction_cut(rel, true);
}

// extinction_at, with the frame's coarse top cutting the gas or not.
fn extinction_cut(rel: vec3<f32>, cut: bool) -> vec3<f32> {
    let at = gas_place_cut(rel, cut);
    var k = vec3<f32>(0.0);
    if !at.ok {
        return k;
    }
    let n = gas_data[0];
    var t = vec4<f32>(0.0);
    for (var l = 0u; l < n; l++) {
        if l % 4u == 0u {
            t = packed(l / 4u, at);
        }
        let base = layer_at(l, at.face);
        let d = layer_density(t, l, base, at.h);
        k += d * vec3<f32>(word(base), word(base + 1u), word(base + 2u));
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

// The optical depth per band of the gas between the camera-relative point
// rel and the light at light_pos, integrated with LIGHT_STEPS steps spaced
// as the square of an even step from the point (closer near it, where the
// gas is densest along a line that rises) up to where the line leaves the
// ball around the gas; with the frame's coarse top cutting the gas or not
// (cs_light_grid). The light grid holds it at its places; a step sample in
// the band where the disc is partly hidden takes it at its own point.
fn light_depth(rel: vec3<f32>, light_pos: vec3<f32>, cut: bool) -> vec3<f32> {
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
        tau += extinction_cut(rel + u * mid, cut) * (s - prev);
        prev = s;
    }
    return tau;
}

@group(1) @binding(0) var light_grid_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_light_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let lights = gas.counts.x;
    // The part of the grid's layers made this frame: counts.z to counts.w.
    let gz = id.z + gas.counts.z;
    if id.x >= GRID_SIDE * lights || id.y >= GRID_SIDE || gz >= min(gas.counts.w, 6u * GRID_HEIGHTS) {
        return;
    }
    let li = id.x / GRID_SIDE;
    let face = gz / GRID_HEIGHTS;
    let q = grid_point(face, id.x % GRID_SIDE, id.y, gz % GRID_HEIGHTS);
    let rel = gas.origin.xyz + q.x * gas.ax.xyz + q.y * gas.ay.xyz + q.z * gas.az.xyz;
    let light_pos = gas.lights[li].xyz;
    // V from the clearance map serving (light_seen), only to tell where
    // the disc is wholly hidden (below).
    let v = light_seen(li, rel).x;
    // T_l is integrated whether or not the disc is hidden, so it is smooth
    // across the edge of the lit side and filters between places. Where
    // the disc is wholly hidden the line toward the light runs through
    // the matter, where there is no gas, and its optical depth would fall
    // as the line passes lower; it matters there only to the places
    // filtered beside it, so there the gas is read as if no top cut it,
    // and the optical depth keeps growing as the line passes lower.
    let cut = v > 0.0;
    let tau = light_depth(rel, light_pos, v > 0.0);
    // The optical depth is stored, not T_l: it is far closer to linear
    // between places than its exponential, which linear filtering would
    // overestimate where the line toward the light grazes dense gas.
    // (Its logarithm was measured too: no better on the tests.)
    textureStore(light_grid_out, vec3<u32>(id.xy, gz), vec4<f32>(min(tau, vec3<f32>(TAU_MAX)), v));
}

@group(1) @binding(1) var light_grid: texture_3d<f32>;
@group(1) @binding(3) var surface_depth: texture_depth_2d;

// The optical depth toward light li (rgb, T_l the exponential of minus
// it) and V (a) at a place, trilinear in the grid of its face.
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

// The clearance map (render::gas_pass, "The clearance map"): per frame
// and light, over a plane across the light's direction through the
// center of the ball around the frame's own coarse matter, for the line
// from the light's center through each texel: the least clearance of the
// matter along it (r, meters, held to +-MAP_CLEAR), where along the line
// that is (g, meters from the plane away from the light, over the ball's
// radius), and the clearance's curvature there (b, per meter, times the
// radius). map_dirs holds, per light, the direction from the ball's center
// to the light (frame axes) and its distance, as the map was made.
@group(1) @binding(15) var light_map: texture_2d<f32>;
@group(1) @binding(16) var<storage, read> map_dirs: array<vec4<f32>, 8>;
// Two unit vectors across the unit n, fixed by n alone.
fn across_dir(n: vec3<f32>) -> mat2x3<f32> {
    var t = vec3<f32>(0.0, 0.0, 1.0);
    if abs(n.z) > 0.9 {
        t = vec3<f32>(1.0, 0.0, 0.0);
    }
    let e1 = normalize(cross(n, t));
    return mat2x3<f32>(e1, cross(n, e1));
}

// The clearance of blocker b's coarse matter at q (frame coordinates).
fn frame_clearance(b: Blocker, q: vec3<f32>) -> Clearance {
    if b.origin.w < 1.5 {
        return tops_clearance(b, q);
    }
    return cell_clearance(b, q);
}

// The clearance along the line of the map with least clearance c0 at s
// from the sample, curvature kappa: a parabola.
fn map_clearance(c0: f32, kappa: f32, at: f32, s: f32) -> f32 {
    let w = s - at;
    return c0 + 0.5 * kappa * w * w;
}

// V of light li at the camera-relative point p against the frame's own
// coarse matter, from the clearance map: R3's rule (shade.wgsl, visible)
// on the clearance along the sample's line as the map gives it (a
// parabola through the least clearance): the point between the sample and
// the light where the clearance over the cone radius is least, found in
// closed form, then R3's share formula there, curved over one cone
// radius either side; 0 or 1 within SHARE_SNAP. Also (y) the least
// clearance of the sample's line between the sample and the light,
// MAP_CLEAR where the line meets no matter there.
fn map_seen(li: u32, p: vec3<f32>) -> vec2<f32> {
    let b = globals.blockers[gas.counts.y];
    let pf = to_frame(b, p);
    let cf = to_frame(b, b.ball.xyz);
    let r = b.ball.w;
    let nd = map_dirs[li];
    let n = nd.xyz;
    let lf = cf + n * nd.w;
    let to = lf - pf;
    let d = length(to);
    let radius = globals.lights[li].position.w;
    if d <= radius {
        return vec2<f32>(1.0, MAP_CLEAR);
    }
    let u = to / d;
    let dn = dot(u, n);
    if dn <= 0.0 {
        return vec2<f32>(1.0, MAP_CLEAR);
    }
    // Where the sample's line to the light crosses the plane.
    let t = dot(cf - pf, n) / dn;
    let e = across_dir(n);
    let q = pf + u * t - cf;
    let ab = vec2<f32>(dot(q, e[0]), dot(q, e[1])) / r;
    if any(abs(ab) >= vec2<f32>(1.0)) {
        return vec2<f32>(1.0, MAP_CLEAR);
    }
    let uv = vec2<f32>((f32(li) + (ab.x * 0.5 + 0.5)) / f32(gas.counts.x), ab.y * 0.5 + 0.5);
    let m = textureSampleLevel(light_map, grid_sampler, uv, 0.0);
    let c0 = m.r;
    let kappa = max(m.b / r, 0.0);
    // The least clearance lies d_min from the sample toward the light.
    let d_min = t - m.g * r;
    let s_start = 0.5 * b.spacing.x;
    if d_min <= s_start || c0 >= MAP_CLEAR {
        return vec2<f32>(1.0, MAP_CLEAR);
    }
    let disc = radius * d / sqrt((d - radius) * (d + radius));
    // Candidates: the least clearance itself, and where the clearance
    // over the distance is stationary along the parabola.
    var sc = d_min;
    var best = map_clearance(c0, kappa, d_min, d_min) / d_min;
    if kappa > 0.0 {
        let root2 = d_min * d_min + 2.0 * c0 / kappa;
        if root2 > 0.0 {
            let s2 = max(sqrt(root2), s_start);
            let g2 = map_clearance(c0, kappa, d_min, s2) / s2;
            if g2 < best {
                best = g2;
                sc = s2;
            }
        }
    }
    let cone = max(disc * sc / d, 1.0e-30);
    let x = map_clearance(c0, kappa, d_min, sc) / cone;
    var share = segment_share(x);
    let h = max(cone, b.spacing.z);
    if sc > h {
        share = curved_share(vec2<f32>(sc - h, map_clearance(c0, kappa, d_min, sc - h)), vec2<f32>(sc, map_clearance(c0, kappa, d_min, sc)), vec2<f32>(sc + h, map_clearance(c0, kappa, d_min, sc + h)), cone);
    }
    if share <= SHARE_SNAP {
        return vec2<f32>(0.0, c0);
    }
    if share >= 1.0 - SHARE_SNAP {
        return vec2<f32>(1.0, c0);
    }
    return vec2<f32>(share, c0);
}

// V of light li at the camera-relative point p: against the frame's own
// coarse matter from the clearance map (map_seen), against any other
// frame's by R3's own function (visible), the least of them; and the
// least clearance of the sample's line to the frame's own matter (y).
fn light_seen(li: u32, p: vec3<f32>) -> vec2<f32> {
    let mask = gas.shade[li / 4u][li % 4u];
    let own = gas.counts.y;
    var v = vec2<f32>(1.0, MAP_CLEAR);
    var rest = mask;
    if own != NO_BLOCKER && (mask & (1u << own)) != 0u {
        v = map_seen(li, p);
        rest = mask & ~(1u << own);
    }
    if rest != 0u && v.x > 0.0 {
        v.x = min(v.x, visible(p, gas.lights[li].xyz, globals.lights[li].position.w, rest));
    }
    return v;
}

@group(1) @binding(13) var light_map_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(14) var<storage, read_write> map_dirs_next: array<vec4<f32>, 8>;

// The direction of each light from the center of the ball around the
// frame's own matter (frame axes) and its distance, for the map about to
// be made (map_dirs once it is swapped in).
@compute @workgroup_size(8, 1, 1)
fn cs_map_start(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= gas.counts.x {
        return;
    }
    if gas.counts.y == NO_BLOCKER {
        return;
    }
    let b = globals.blockers[gas.counts.y];
    let to = to_frame(b, gas.lights[id.x].xyz) - to_frame(b, b.ball.xyz);
    let d = length(to);
    map_dirs_next[id.x] = vec4<f32>(to / d, d);
}

// The clearance map's texels of the rows in the part made this frame (the
// light grid's part, counts.z to counts.w of its layers, scaled to the
// map's rows): MAP_STEPS clearances along each line through the ball, the
// least, and a parabola through it and its neighbours.
@compute @workgroup_size(8, 8, 1)
fn cs_light_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let lights = gas.counts.x;
    let layers = 6u * GRID_HEIGHTS;
    let row_from = gas.counts.z * MAP_SIDE / layers;
    let to_row = min(gas.counts.w, layers) * MAP_SIDE / layers;
    let iy = id.y + row_from;
    if id.x >= MAP_SIDE * lights || iy >= to_row || gas.counts.y == NO_BLOCKER {
        return;
    }
    let li = id.x / MAP_SIDE;
    let ix = id.x % MAP_SIDE;
    let b = globals.blockers[gas.counts.y];
    let cf = to_frame(b, b.ball.xyz);
    let r = b.ball.w;
    let nd = map_dirs_next[li];
    let n = nd.xyz;
    let lf = cf + n * nd.w;
    let e = across_dir(n);
    let ab = (vec2<f32>(f32(ix), f32(iy)) + 0.5) / f32(MAP_SIDE) * 2.0 - 1.0;
    let at = cf + r * (ab.x * e[0] + ab.y * e[1]);
    let w = normalize(at - lf);
    var out = vec4<f32>(MAP_CLEAR, 0.0, 0.0, 1.0);
    let hb = dot(at - cf, w);
    let root2 = hb * hb - (dot(at - cf, at - cf) - r * r);
    if root2 > 0.0 {
        let root = sqrt(root2);
        let s0 = -hb - root;
        let step = 2.0 * root / f32(MAP_STEPS);
        var least = 3.0e38;
        var k_least = 0u;
        for (var k = 0u; k < MAP_STEPS; k++) {
            let cl = frame_clearance(b, at + w * (s0 + (f32(k) + 0.5) * step));
            if cl.held && cl.c < least {
                least = cl.c;
                k_least = k;
            }
        }
        if least < 3.0e38 {
            var s_least = s0 + (f32(k_least) + 0.5) * step;
            var c_least = least;
            var kappa = 0.0;
            let before = frame_clearance(b, at + w * (s_least - step));
            let after = frame_clearance(b, at + w * (s_least + step));
            if before.held && after.held {
                let bend = before.c - 2.0 * least + after.c;
                if bend > 0.0 {
                    let offset = 0.5 * (before.c - after.c) / bend;
                    s_least += offset * step;
                    c_least = least - 0.25 * (before.c - after.c) * offset;
                    kappa = bend / (step * step);
                }
            }
            out = vec4<f32>(clamp(c_least, -MAP_CLEAR, MAP_CLEAR), s_least / r, kappa * r, 1.0);
        }
    }
    textureStore(light_map_out, vec2<u32>(id.x, iy), out);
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
        let seen = light_seen(li, p);
        let v = seen.x;
        let tau = light_share(li, at).rgb;
        let c = dot(-to * inverseSqrt(d2), -dir);
        e[li] = vec4<f32>(globals.lights[li].intensity.rgb / d2 * exp(-tau) * v, c);
    }
    let n = gas_data[0];
    var t = vec4<f32>(0.0);
    for (var l = 0u; l < n; l++) {
        if l % 4u == 0u {
            t = packed(l / 4u, at);
        }
        let base = layer_at(l, at.face);
        let d = layer_density(t, l, base, at.h);
        if d <= 0.0 {
            continue;
        }
        let kl = d * vec3<f32>(word(base), word(base + 1u), word(base + 2u));
        let albedo = vec3<f32>(word(base + 4u), word(base + 5u), word(base + 6u));
        let g = word(base + 3u);
        let b = vec3<f32>(word(base + 8u), word(base + 9u), word(base + 10u));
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
    return pixel_march_from(dir, Shared(t0, vec3<f32>(0.0), vec3<f32>(1.0)), t1);
}

// Where a pixel's own march begins: the distance t, and the gas's
// radiance (not pre-exposed) and share let through from the camera to it.
struct Shared {
    t: f32,
    light: vec3<f32>,
    tv: vec3<f32>,
};

// Where the pixel at px need begin marching its own line toward t1: at
// the last slice before t1 if its four columns agree there (within FLAG
// of the picture they give with what is behind, back, as fs_composite
// judges, and none ended before it), from the lattice's bilinear reading
// there; else at t0 with nothing added.
fn shared_start(px: vec2<f32>, back: vec3<f32>, t0: f32, t1: f32) -> Shared {
    let none = Shared(t0, vec3<f32>(0.0), vec3<f32>(1.0));
    let k = u32(floor(slice_of(t1)));
    if k == 0u {
        return none;
    }
    let dk = slice_dist(f32(k));
    if dk <= t0 || dk >= t1 {
        return none;
    }
    let c = f32(gas.lattice.x);
    let cells = vec2<i32>(gas.lattice.zw);
    let fc = px / c - 0.5;
    let f0 = floor(fc);
    let w = fc - f0;
    let a = clamp(vec2<i32>(f0), vec2<i32>(0), cells - 1);
    let b = clamp(vec2<i32>(f0) + 1, vec2<i32>(0), cells - 1);
    let corners = array<vec2<i32>, 4>(a, vec2<i32>(b.x, a.y), vec2<i32>(a.x, b.y), b);
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(0.0);
    var light: array<vec3<f32>, 4>;
    var share: array<vec3<f32>, 4>;
    for (var n = 0u; n < 4u; n++) {
        let at = vec3<i32>(corners[n], i32(k));
        let lv = textureLoad(lattice_light, at, 0);
        if lv.a != 0.0 {
            return none;
        }
        light[n] = lv.rgb;
        share[n] = textureLoad(lattice_share, at, 0).rgb;
        let seen = light[n] + share[n] * back;
        lo = min(lo, seen);
        hi = max(hi, seen);
    }
    if any(hi - lo > FLAG * hi + FLAG_FLOOR) {
        return none;
    }
    let l = mix(mix(light[0], light[1], w.x), mix(light[2], light[3], w.x), w.y);
    let sh = mix(mix(share[0], share[1], w.x), mix(share[2], share[3], w.x), w.y);
    return Shared(dk, l / gas.size.z, sh);
}

// A pixel's own line marched from where st leaves it to t1, cut at the
// lattice's slices as a column is.
fn pixel_march_from(dir: vec3<f32>, st: Shared, t1: f32) -> GasRead {
    var m = march_start(dir, st.t);
    m.light = st.light;
    m.tv = st.tv;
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

// The optical depth (the largest band's) of the slice of cell's column
// around the slice z, where z lies inside it (0 at or past its ends, where
// the reading is the column's own value).
fn slice_depth(cell: vec2<i32>, z: f32) -> f32 {
    let k = min(i32(floor(z)), i32(gas.lattice.y) - 1);
    let za = f32(k) + textureLoad(lattice_light, vec3<i32>(cell, k), 0).a;
    let zb = f32(k + 1) + textureLoad(lattice_light, vec3<i32>(cell, k + 1), 0).a;
    let f = (z - za) / max(zb - za, 1.0e-6);
    if f <= SLICE_INSIDE || f >= 1.0 - SLICE_INSIDE {
        return 0.0;
    }
    let ta = textureLoad(lattice_share, vec3<i32>(cell, k), 0).rgb;
    let tb = textureLoad(lattice_share, vec3<i32>(cell, k + 1), 0).rgb;
    let q = clamp(tb / max(ta, vec3<f32>(1.0e-30)), vec3<f32>(1.0e-30), vec3<f32>(1.0));
    let tau = -log(q);
    return max(max(tau.r, tau.g), tau.b);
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
    var seen: array<vec3<f32>, 4>;
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(0.0);
    for (var n = 0u; n < 4u; n++) {
        v[n] = cell_read(corners[n], z);
        seen[n] = v[n].light + v[n].share * back.rgb;
        lo = min(lo, seen[n]);
        hi = max(hi, seen[n]);
    }
    // Where they differ by more than FLAG, the shape across the cell: the
    // step between the two columns of each row (and each column of cells)
    // against the steps just outside them.
    // Bilinear reading follows an even gradient exactly, so only a step
    // that departs from its neighbours' (an edge, a kink, gas a few
    // pixels thick) needs the pixel's own line.
    var kink = vec3<f32>(0.0);
    let differ = any(hi - lo > FLAG * hi + FLAG_FLOOR);
    let lo_x = max(a.x - 1, 0);
    let hi_x = min(b.x + 1, cells.x - 1);
    let lo_y = max(a.y - 1, 0);
    let hi_y = min(b.y + 1, cells.y - 1);
    for (var n = 0u; n < 2u && differ; n++) {
        // Along x on row n (corners 2n, 2n + 1).
        let row = corners[2u * n].y;
        let before = cell_read(vec2<i32>(lo_x, row), z);
        let after = cell_read(vec2<i32>(hi_x, row), z);
        let sa = seen[2u * n] - (before.light + before.share * back.rgb);
        let sb = (after.light + after.share * back.rgb) - seen[2u * n + 1u];
        kink = max(kink, abs(seen[2u * n + 1u] - seen[2u * n] - 0.5 * (sa + sb)));
        // Along y on column n (corners n, n + 2).
        let col = corners[n].x;
        let below = cell_read(vec2<i32>(col, lo_y), z);
        let above = cell_read(vec2<i32>(col, hi_y), z);
        let ta = seen[n] - (below.light + below.share * back.rgb);
        let tb = (above.light + above.share * back.rgb) - seen[n + 2u];
        kink = max(kink, abs(seen[n + 2u] - seen[n] - 0.5 * (ta + tb)));
    }
    // A depth inside a slice holding more optical depth than TAU_SLICE:
    // the reading as of even gas between the slices is not within
    // TAU_SLICE^2 / 8 there (the gas thickens toward a surface within a
    // long slice), so the pixel marches that slice itself.
    var deep = false;
    if depth > 0.0 {
        for (var n = 0u; n < 4u; n++) {
            deep = deep || slice_depth(corners[n], z) > TAU_SLICE;
        }
    }
    if deep || any(kink > FLAG * hi + FLAG_FLOOR) || any(hi - lo > FLAG_WIDE * hi + FLAG_FLOOR) {
        // Marched by cs_march_pixels: listed, and left as it is meanwhile.
        let n = atomicAdd(&flagged.count, 1u);
        flagged.pixels[n] = u32(ip.x) | (u32(ip.y) << 16u);
        return back;
    }
    let light = mix(mix(v[0].light, v[1].light, w.x), mix(v[2].light, v[3].light, w.x), w.y);
    let share = mix(mix(v[0].share, v[1].share, w.x), mix(v[2].share, v[3].share, w.x), w.y);
    return vec4<f32>(back.rgb * share + light, back.a);
}

// The pixels that march their own line, listed by fs_composite.
struct Flagged {
    count: atomic<u32>,
    pad: array<u32, 3>,
    // x in the low 16 bits, y in the high.
    pixels: array<u32>,
};

@group(1) @binding(10) var<storage, read_write> flagged: Flagged;
@group(1) @binding(11) var<storage, read_write> march_args: array<u32, 3>;
@group(1) @binding(12) var radiance_out: texture_storage_2d<rgba16float, write>;

// The work of cs_march_pixels: one workgroup per MARCH_GROUP pixels
// listed.
@compute @workgroup_size(1, 1, 1)
fn cs_march_args() {
    let n = atomicLoad(&flagged.count);
    march_args[0] = (n + MARCH_GROUP - 1u) / MARCH_GROUP;
    march_args[1] = 1u;
    march_args[2] = 1u;
}

// Each pixel listed by fs_composite marches its own line, packed into
// whole workgroups here rather than beside the pixels that read the
// lattice in the fragment stage, and writes what is behind times the
// share plus the radiance.
@compute @workgroup_size(64, 1, 1)
fn cs_march_pixels(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= atomicLoad(&flagged.count) {
        return;
    }
    let word_px = flagged.pixels[id.x];
    let ip = vec2<i32>(i32(word_px & 0xffffu), i32(word_px >> 16u));
    let px = vec2<f32>(ip) + 0.5;
    let back = textureLoad(behind, ip, 0);
    let r = picture_dir(px);
    let span = ball_span(vec3<f32>(0.0), r.xyz);
    let t0 = max(span.x, 0.0);
    let depth = textureLoad(surface_depth, ip, 0);
    var d = 3.0e38;
    if depth > 0.0 {
        d = gas.forward.w / depth * r.w;
    }
    let t1 = min(span.y, d);
    let g = pixel_march_from(r.xyz, shared_start(px, back.rgb, t0, t1), t1);
    textureStore(radiance_out, ip, vec4<f32>(back.rgb * g.share + g.light, back.a));
}
