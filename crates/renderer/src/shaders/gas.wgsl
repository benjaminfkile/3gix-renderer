// Gas tiles drawn (rendering.md section 9 items 1 to 3, src/gas.rs).
// shaders/shade.wgsl follows this text in the module (render::gpu), so
// the share V of a light's disc is the surface pass's own function.
//
// For one frame with shown gas:
//
// - cs_map_start and cs_light_map: the clearance map of the frame's own
//   coarse matter per light (map_seen; render::gas_pass, "The clearance
//   map"), made with the light grid and in the same parts.
// - cs_depth_table: the optical depth table (table_depth; render::gas_pass,
//   "The optical depth table"), made when the gas changes: the optical
//   depth from a point out of the gas along a direction, by place, height,
//   cosine to the normal (counted from the horizon there), and direction
//   around the normal, each line integrated through the field.
// - cs_lattice: one column of the lattice of the view per cell
//   (render::gas_pass, module docs, "The lattice"): along the line
//   through the cell's center over its own stretch through the gas, cut
//   at the slices (stretch_t), each piece cut again into steps by the
//   stored heights it crosses and its optical depth (march_to), each step
//   integrated from samples at its two ends:
//
//     L += T_v J (1 - exp(-k ds)),  T_v *= exp(-k ds)
//     J = S / k,  S = sum over layers of k_s,i sum over lights of
//         p_i(theta) E_l + k_a B
//     E_l = (I / d^2) T_l V
//
//   k the log mean of the ends' extinction and J the mean of theirs,
//   with M = 0; T_l from the optical depth table, V from the clearance map against
//   the frame's own matter and from shade.wgsl's visible against any
//   other frame's (light_seen_apart). Stores, per slice, the gas's own radiance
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
// Many lights (step_gas): the rest are skipped once what is gathered is
// this many times what they could deliver.
const LIGHTS_RATIO: f32 = 512.0;
// Halvings that find where the gas begins or ends inside a step: the
// edge to 1/1024 of the step.
const EDGE_HALVINGS: u32 = 10u;
// The most steps between two slices (render::gas_pass::SUB_MAX).
const SUB_MAX: u32 = 64u;
// Steps per stored height interval a line crosses
// (render::gas_pass::STEPS_PER_INTERVAL).
const STEPS_PER_INTERVAL: f32 = 2.0;
// Below this share let through in every band a line's march stops: what
// lies farther changes its picture by less than this share of its own
// light (render::gas_pass::TV_DONE).
const TV_DONE: f32 = 0.0009765625;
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
// The share of the picture the four columns may differ by at all before
// the pixel marches its own line, however even the change
// (render::gas_pass::FLAG_WIDE).
const FLAG_WIDE: f32 = 0.15;
// Pixels per workgroup of cs_march_pixels.
const MARCH_GROUP: u32 = 64u;
const RADIANCE_MAX: f32 = 60000.0;
// The largest optical depth the light grid stores (half precision holds
// up to 65504); e^-TAU_MAX is 0 in any band.
const TAU_MAX: f32 = 60000.0;
// Added to the optical depth before the table stores its logarithm, so a
// line with no gas stores a finite value.
const TAU_FLOOR: f32 = 1.0e-6;
// The optical depth table's size (render::gas_pass::DT_PLACES and the
// rest): places per face edge, heights, cosines, steps along each line,
// directions around the normal.
const DT_PLACES: u32 = 5u;
const DT_HEIGHTS: u32 = 32u;
const DT_COS: u32 = 96u;
const DT_STEPS: u32 = 48u;
const DT_AROUND: u32 = 8u;
const NO_BLOCKER: u32 = 255u;
// Words of gas_data before the first layer's constants, and per layer
// and face (gas::TABLE_HEADER, gas::TABLE_STRIDE).
const TABLE_HEADER: u32 = 8u;
const TABLE_STRIDE: u32 = 45u;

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
    // Camera-relative position of each light as the frame receives it; w:
    // the share of the light's intensity the frame receives (light.rs).
    lights: array<vec4<f32>, 8>,
    // Per light (four to a vector), the bits of globals.blockers its
    // points test against.
    shade: array<vec4<u32>, 2>,
    // x: lights in use; y: the frame's own blocker (NO_BLOCKER: none);
    // z, w: the clearance map's rows made this frame (cs_light_map).
    counts: vec4<u32>,
    // xy: the picture's size, pixels; z: the pre-exposure; w: the
    // longest step, meters.
    size: vec4<f32>,
    // The lattice (render::gas_pass::Lattice): x the cell width, pixels;
    // y the slices besides slice 0; z, w the cells across and down.
    lattice: vec4<u32>,
    // The optical depth table: x the lowest cosine it holds, y the height
    // of its first level, meters; the surface lookup being made: z the
    // first value written (0, the staging buffer's start), w the first
    // place of the gas's light grid made this frame.
    depth: vec4<f32>,
    // x: the order the lights are taken in (step_gas), four bits a slot.
    order: vec4<u32>,
    // Light scattered more than once (the table of M, cs_more_table): x 1
    // when the table is made and M is drawn, 0 otherwise; y the first
    // value of the part made this frame; z the lowest stored height of the
    // gas, meters; w the first place of the optical depth table made this
    // frame (cs_depth_table).
    more: vec4<f32>,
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
// false: the gas below a top read as at it).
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

// The optical depth table (render::gas_pass, "The optical depth table"):
// per place over the frame (DT_PLACES x DT_PLACES per face, at the
// vertices of an even grid over the face), height above the reference
// ellipsoid (DT_HEIGHTS, spaced as the square of an even step from
// gas.depth.y to the highest stored height) and cosine between a
// direction and the ellipsoid's normal there (DT_COS, from gas.depth.x up
// to 1, spaced as the cube of an even step so they are finest near and
// below level), the logarithm of the optical depth per band (plus
// TAU_FLOOR) from the point to where the line leaves the ball around the
// gas, the mean over DT_AROUND directions around the normal. Made when the
// gas changes; any light, any direction, reads it.
@group(1) @binding(19) var depth_table: texture_3d<f32>;
@group(1) @binding(3) var surface_depth: texture_depth_2d;
@group(1) @binding(20) var depth_table_out: texture_storage_3d<rgba16float, write>;

// The point of face face at face coordinates (s, t) (-1 to 1) and height
// h, frame coordinates, and the ellipsoid's normal there.
fn face_point(face: u32, s: f32, t: f32, h: f32) -> mat2x3<f32> {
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
    return mat2x3<f32>(foot + n * h, n);
}

// The cosine with the normal of the line from height h tangent to the
// lowest top (the reference ellipsoid of the smaller radius raised by
// gas.depth.y): below it a line meets the matter; the table's cosines are
// counted from it, so the sharp change of the optical depth where lines
// begin to touch the matter lies at the same index at every height.
fn horizon_cos(h: f32) -> f32 {
    let r = min(gas.shape.x, gas.shape.y);
    let ratio = clamp((r + gas.depth.y) / (r + max(h, gas.depth.y)), 0.0, 1.0);
    return -sqrt(max(1.0 - ratio * ratio, 0.0));
}

// The cosine of the table's index (0 to DT_COS - 1, fractional) at height
// h: from the horizon's cosine there up to 1, spaced as the cube of an even
// step (finest at the horizon).
fn table_cos(x: f32, h: f32) -> f32 {
    let lo = horizon_cos(h);
    let u = x / f32(DT_COS - 1u);
    return lo + (1.0 - lo) * u * u * u;
}

// The height of the table's index (0 to DT_HEIGHTS - 1, fractional).
fn table_height(y: f32) -> f32 {
    let w = y / f32(DT_HEIGHTS - 1u);
    return gas.depth.y + (gas.shape.z - gas.depth.y) * w * w;
}

// The optical depth along the line from the frame point q along the unit
// d (frame axes) to where it leaves the ball around the gas: DT_STEPS
// steps spaced as the square of an even step from the point (closer near
// it, where the gas is densest along a line that rises), the gas read at
// each step's middle, the frame's coarse top cutting it as the reference
// does.
fn line_depth(q: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let rel = gas.origin.xyz + q.x * gas.ax.xyz + q.y * gas.ay.xyz + q.z * gas.az.xyz;
    let u = d.x * gas.ax.xyz + d.y * gas.ay.xyz + d.z * gas.az.xyz;
    let len = max(ball_span(rel, u).y, 0.0);
    var tau = vec3<f32>(0.0);
    var prev = 0.0;
    for (var i = 1u; i <= DT_STEPS; i++) {
        let w = f32(i) / f32(DT_STEPS);
        let s = len * w * w;
        tau += extinction_at(rel + u * (0.5 * (prev + s))) * (s - prev);
        prev = s;
    }
    return tau;
}

// The face's u axis (its coordinate s grows along it), frame axes.
fn face_u(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 1u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 2u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        default: { return vec3<f32>(1.0, 0.0, 0.0); }
    }
}

// Two unit vectors across the normal n on face face: the face's u axis
// laid in the plane across n, and n crossed with it (continuous over the
// face, where the table's places are filtered).
fn face_across(face: u32, n: vec3<f32>) -> mat2x3<f32> {
    let u = face_u(face);
    let e1 = normalize(u - n * dot(n, u));
    return mat2x3<f32>(e1, cross(n, e1));
}

@compute @workgroup_size(8, 8, 1)
fn cs_depth_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    // gas.more.w: the first place of the part made this frame.
    let id = vec3<u32>(gid.xy, gid.z + u32(gas.more.w));
    if id.x >= DT_AROUND * DT_COS || id.y >= DT_HEIGHTS || id.z >= 6u * DT_PLACES * DT_PLACES {
        return;
    }
    let face = id.z / (DT_PLACES * DT_PLACES);
    let ij = id.z % (DT_PLACES * DT_PLACES);
    let s = -1.0 + 2.0 * f32(ij % DT_PLACES) / f32(DT_PLACES - 1u);
    let t = -1.0 + 2.0 * f32(ij / DT_PLACES) / f32(DT_PLACES - 1u);
    let h = table_height(f32(id.y));
    let pn = face_point(face, s, t, h);
    let n = pn[1];
    let e = face_across(face, n);
    let mu = table_cos(f32(id.x % DT_COS), h);
    let side = sqrt(max(1.0 - mu * mu, 0.0));
    let phi = f32(id.x / DT_COS) * 6.28318530718 / f32(DT_AROUND);
    let d = mu * n + side * (cos(phi) * e[0] + sin(phi) * e[1]);
    let tau = line_depth(pn[0], d);
    textureStore(depth_table_out, id, vec4<f32>(log(min(tau, vec3<f32>(TAU_MAX)) + TAU_FLOOR), 1.0));
}

// The optical depth per band from a place toward the unit direction dir
// (camera-relative axes) out of the gas, from the table: its exact cosine
// to the normal and height, bilinear between the four places around it.
fn table_depth(at: Place, dir: vec3<f32>) -> vec3<f32> {
    let df = vec3<f32>(dot(gas.ax.xyz, dir), dot(gas.ay.xyz, dir), dot(gas.az.xyz, dir));
    let w = sqrt(clamp((at.h - gas.depth.y) / max(gas.shape.z - gas.depth.y, 1.0e-30), 0.0, 1.0));
    let y = w * f32(DT_HEIGHTS - 1u);
    // The cosine counted from the horizon at the height of the table's
    // level, as the table was made.
    let lo = horizon_cos(table_height(y));
    let mu = clamp(dot(at.n, df), lo, 1.0);
    let x = pow((mu - lo) / (1.0 - lo), 1.0 / 3.0) * f32(DT_COS - 1u);
    let g = clamp(at.g / 64.0, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(DT_PLACES - 1u);
    let g0 = min(floor(g), vec2<f32>(f32(DT_PLACES - 2u)));
    let f = g - g0;
    let dims = vec3<f32>(f32(DT_AROUND * DT_COS), f32(DT_HEIGHTS), f32(6u * DT_PLACES * DT_PLACES));
    // Around the normal: the direction's angle from the face's u axis laid
    // across the normal, between the two stored directions around it.
    let e = face_across(at.face, at.n);
    var phi = atan2(dot(df, e[1]), dot(df, e[0]));
    if phi < 0.0 {
        phi += 6.28318530718;
    }
    let ar = phi / 6.28318530718 * f32(DT_AROUND);
    let a0 = min(u32(floor(ar)), DT_AROUND - 1u);
    let a1 = (a0 + 1u) % DT_AROUND;
    let fa = ar - f32(a0);
    var v: array<vec3<f32>, 4>;
    for (var c = 0u; c < 4u; c++) {
        let ij = vec2<u32>(g0) + vec2<u32>(c % 2u, c / 2u);
        let z = f32(at.face * DT_PLACES * DT_PLACES + ij.y * DT_PLACES + ij.x);
        let u0 = vec3<f32>(f32(a0 * DT_COS) + x + 0.5, y + 0.5, z + 0.5) / dims;
        let u1 = vec3<f32>(f32(a1 * DT_COS) + x + 0.5, y + 0.5, z + 0.5) / dims;
        let r0 = textureSampleLevel(depth_table, grid_sampler, u0, 0.0).rgb;
        let r1 = textureSampleLevel(depth_table, grid_sampler, u1, 0.0).rgb;
        v[c] = mix(r0, r1, fa);
    }
    let lg = mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
    return max(exp(lg) - TAU_FLOOR, vec3<f32>(0.0));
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
// V of light li at p apart: x against the frame's own matter (the
// clearance map), y against other frames' (R3's visible).
fn light_seen_apart(li: u32, p: vec3<f32>) -> vec2<f32> {
    let mask = gas.shade[li / 4u][li % 4u];
    let own = gas.counts.y;
    var v = vec2<f32>(1.0, 1.0);
    var rest = mask;
    if own != NO_BLOCKER && (mask & (1u << own)) != 0u {
        v.x = map_seen(li, p).x;
        rest = mask & ~(1u << own);
    }
    // Other frames' V is wanted where the own lets light through, or for
    // M (which the own does not hide).
    if rest != 0u && (v.x > 0.0 || gas.more.x > 0.5) {
        v.y = visible(p, gas.lights[li].xyz, globals.lights[li].position.w, rest);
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
    let row_from = gas.counts.z;
    let to_row = min(gas.counts.w, MAP_SIDE);
    let iy = id.y + row_from;
    if id.x >= MAP_SIDE * lights || iy >= to_row || gas.counts.y == NO_BLOCKER {
        return;
    }
    let li = id.x / MAP_SIDE;
    let ix = id.x % MAP_SIDE;
    // A light the frame does not receive (share 0) is not mapped.
    if gas.lights[li].w <= 0.0 {
        return;
    }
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
    // Many lights (render::gas_pass, "Many lights"): strongest first
    // (gas.order.x, render::gas_pass::light_order), the rest skipped as
    // soon as the irradiance gathered at the sample is at least
    // LIGHTS_RATIO times the most all the remaining could deliver there
    // with nothing in the way, in every band; a light whose V is 0 needs
    // no T_l read.
    var e: array<vec4<f32>, 8>;
    var bound: array<vec3<f32>, 8>;
    var rest = vec3<f32>(0.0);
    let count = gas.counts.x;
    for (var k = 0u; k < count; k++) {
        let li = (gas.order.x >> (4u * k)) & 15u;
        e[k] = vec4<f32>(0.0);
        bound[k] = vec3<f32>(0.0);
        if li < count && gas.lights[li].w > 0.0 {
            let to = gas.lights[li].xyz - p;
            bound[k] = globals.lights[li].intensity.rgb * gas.lights[li].w / max(dot(to, to), 1.0e-30);
        }
        rest += bound[k];
    }
    var gathered = vec3<f32>(0.0);
    // M summed over the lights taken (each its table value times its
    // irradiance with nothing in the way times other frames' V), spread
    // evenly over directions (crate::reference::march_line_with).
    var more = vec3<f32>(0.0);
    for (var k = 0u; k < count; k++) {
        if all(gathered >= rest * LIGHTS_RATIO) {
            break;
        }
        rest -= bound[k];
        let li = (gas.order.x >> (4u * k)) & 15u;
        // A light the frame does not receive (share 0) is skipped.
        if li >= count || gas.lights[li].w <= 0.0 {
            continue;
        }
        let to = gas.lights[li].xyz - p;
        let d2 = dot(to, to);
        // V apart: the frame's own matter (the clearance map) and other
        // frames' (R3's visible). M takes other frames' alone: the frame's
        // own matter is in its table.
        let seen = light_seen_apart(li, p);
        if seen.y <= 0.0 {
            continue;
        }
        let dir_l = to * inverseSqrt(d2);
        if gas.more.x > 0.5 {
            if more_direct {
                // The surface lookup's lines: the table at the sample
                // itself (made a part at a time, not every frame).
                let df = vec3<f32>(dot(gas.ax.xyz, dir_l), dot(gas.ay.xyz, dir_l), dot(gas.az.xyz, dir_l));
                more += more_at(at, df) * bound[k] * seen.y;
            } else {
                more += more_resolved(at, li) * bound[k] * seen.y;
            }
        }
        let v = min(seen.x, seen.y);
        if v <= 0.0 {
            continue;
        }
        let tau = table_depth(at, dir_l);
        let c = dot(-dir_l, -dir);
        e[k] = vec4<f32>(bound[k] * exp(-tau) * v, c);
        gathered += e[k].rgb;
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
        out.source += kl * albedo * (scattered + more) + kl * (1.0 - albedo) * b;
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

// The march along one line from the camera: at the distance t, the
// radiance the gas added (light), the share let through (tv), and the
// gas there (its extinction k, and its radiance per extinction j, 0 where
// there is no gas).
// Where the line being marched starts, camera-relative, root axes: the
// camera (zero) for the lines of the view, a point of a surface for the
// lines of the surface lookup (cs_surface_gas).
var<private> line_from: vec3<f32>;
// How much coarser than the view's march a march's steps are (1 but for
// the surface lookup's lines, cs_surface_gas).
var<private> march_coarse: f32 = 1.0;
// M read from the table at the sample itself rather than from the grid
// resolved for the lights (true but for the surface lookup's lines,
// cs_surface_gas, where the grid's spacing near the edge of the lit side
// would show in E_g).
var<private> more_direct: bool = false;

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
    let s = step_gas(line_from + dir * t, dir);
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
                if gas_place(line_from + dir * mid).ok == a_in {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // The gas at the edge, read on its side.
            if a_in {
                let e = step_gas(line_from + dir * lo, dir);
                step = log_mean(ka, (*m).j, e.k, per_extinction(e), lo - (*m).t);
            } else {
                let e = step_gas(line_from + dir * hi, dir);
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
    let k = select((hi - lo) / log(max(ratio, vec3<f32>(1.0))), 0.5 * (ka + kb), (ratio < vec3<f32>(1.001)) | (lo <= vec3<f32>(0.0)));
    let j = select(0.5 * (ja + jb), ja + jb, (ka <= vec3<f32>(0.0)) | (kb <= vec3<f32>(0.0)));
    return Step(k, j, max(len, 0.0));
}

// The stored heights of the layers on face face between heights a and b
// (a below b), within each layer's stored range.
fn heights_between(face: u32, a: f32, b: f32) -> f32 {
    var count = 0.0;
    let n = gas_data[0];
    for (var l = 0u; l < n; l++) {
        let base = layer_at(l, face);
        let m = gas_data[base + 12u];
        for (var k = 0u; k < m; k++) {
            let h = word(base + 13u + k);
            if h > a && h <= b {
                count += 1.0;
            }
        }
    }
    return count;
}

// How many stored heights the line along dir crosses between the
// distances t0 and t1 (render::gas_pass, "The lattice"): the heights at
// its ends and middle, down and back up where the middle lies lower than
// both ends (a line passing its lowest point inside the span), counted on
// the middle's face. Between two stored heights the density is an
// exponential in height (matter-format.md 14.3), which the steps follow.
fn heights_crossed(dir: vec3<f32>, t0: f32, t1: f32) -> f32 {
    let a = surface_place(to_gas_frame(line_from + dir * t0), gas.shape.x, gas.shape.y);
    let m = surface_place(to_gas_frame(line_from + dir * (0.5 * (t0 + t1))), gas.shape.x, gas.shape.y);
    let b = surface_place(to_gas_frame(line_from + dir * t1), gas.shape.x, gas.shape.y);
    if !m.ok {
        return 0.0;
    }
    let lo = min(a.h, b.h);
    let hi = max(a.h, b.h);
    if m.h < lo {
        return heights_between(m.face, m.h, a.h) + heights_between(m.face, m.h, b.h);
    }
    return heights_between(m.face, lo, hi);
}

// m carried to the distance t: the span cut into equal steps
// (render::gas_pass, "The lattice"): STEPS_PER_INTERVAL for each stored
// height the span crosses (heights_crossed), none longer than gas.size.w
// (the edge of a quad of the gas tiles), and none spanning more than
// TAU_STEP of optical depth (by the larger extinction of its ends); at
// least one, at most SUB_MAX.
fn march_to(m: ptr<function, March>, dir: vec3<f32>, t: f32) {
    let t0 = (*m).t;
    let len = t - t0;
    if len <= 0.0 {
        return;
    }
    let b = step_gas(line_from + dir * t, dir);
    let ka = (*m).k;
    let kmax = max(max(max(ka.r, ka.g), ka.b), max(max(b.k.r, b.k.g), b.k.b));
    let crossed = heights_crossed(dir, t0, t);
    let wanted = max(max(kmax * len / TAU_STEP, STEPS_PER_INTERVAL * crossed), len / gas.size.w) / march_coarse;
    let n = u32(clamp(ceil(wanted), 1.0, f32(SUB_MAX)));
    for (var i = 1u; i < n; i++) {
        let ti = t0 + len * f32(i) / f32(n);
        march_step(m, dir, ti, step_gas(line_from + dir * ti, dir));
    }
    march_step(m, dir, t, b);
}

@group(1) @binding(4) var lattice_light_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(5) var lattice_share_out: texture_storage_3d<rgba16float, write>;

// One column of the lattice (render::gas_pass, module docs): the line
// through the center of cell id.xy over its stretch, from where it enters
// the ball around the gas (or the camera) to the farthest depth of the
// pixels that read the cell, or to where it leaves the ball (stored in
// column_end). Slice i holds the radiance the gas added (pre-exposed) and
// the share let through from the camera to stretch_t of i; the march stops
// once less than TV_DONE is let through in every band.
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
    // The column's stretch: where it ends, for the pixels that read it.
    // Where the column's own line meets a surface: the distance there from
    // the four pixels around the column's line (0 where any sees none).
    let at_px = vec2<i32>((vec2<f32>(id.xy) + 0.5) * c);
    var own = 0.0;
    var held = 0u;
    for (var n = 0u; n < 4u; n++) {
        let q = clamp(at_px - vec2<i32>(i32(n % 2u), i32(n / 2u)), vec2<i32>(0), vec2<i32>(gas.size.xy) - 1);
        let depth = textureLoad(surface_depth, q, 0);
        if depth > 0.0 {
            own += gas.forward.w / depth * picture_dir(vec2<f32>(q) + 0.5).w;
            held++;
        }
    }
    own = select(0.0, own * 0.25, held == 4u);
    textureStore(column_end_out, id.xy, vec4<u32>(bitcast<u32>(select(t0, t1, marched)), bitcast<u32>(own), 0u, 0u));
    var m = March(t0, vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if marched {
        m = march_start(dir, t0);
    }
    for (var i = 0u; i <= slices; i++) {
        if marched && i > 0u && max(max(m.tv.r, m.tv.g), m.tv.b) > TV_DONE {
            march_to(&m, dir, stretch_t(t0, t1 - t0, f32(i)));
        }
        let at = vec3<u32>(id.xy, i);
        textureStore(lattice_light_out, at, vec4<f32>(min(m.light * gas.size.z, vec3<f32>(RADIANCE_MAX)), 0.0));
        textureStore(lattice_share_out, at, vec4<f32>(m.tv, 1.0));
    }
}

// Slice i of a stretch of the line from t_in, len long: the stretch cut
// as the square of an even step (finer at its start, where a line from
// inside the gas meets the densest gas nearest the camera).
fn stretch_t(t_in: f32, len: f32, i: f32) -> f32 {
    let x = i / f32(gas.lattice.y);
    return t_in + len * x * x;
}

// The slice (0 to the slice count, fractional) at the distance d of a
// stretch from t_in, len long.
fn stretch_z(t_in: f32, len: f32, d: f32) -> f32 {
    return sqrt(clamp((d - t_in) / max(len, 1.0e-30), 0.0, 1.0)) * f32(gas.lattice.y);
}

@group(1) @binding(21) var column_end_out: texture_storage_2d<rg32uint, write>;
@group(1) @binding(22) var column_end: texture_2d<u32>;

// Where the column of cell starts and how long its stretch is: from where
// its line enters the ball around the gas (or the camera) to the end it
// stored (closed form but for that end); and where its own line meets a
// surface (0 where it meets none).
fn column_stretch(cell: vec2<i32>) -> vec3<f32> {
    let c = f32(gas.lattice.x);
    let dir = picture_dir((vec2<f32>(cell) + 0.5) * c).xyz;
    let t_in = max(ball_span(vec3<f32>(0.0), dir).x, 0.0);
    let ends = textureLoad(column_end, cell, 0);
    let t_end = bitcast<f32>(ends.r);
    return vec3<f32>(t_in, max(t_end - t_in, 0.0), bitcast<f32>(ends.g));
}

// The slice of a column's stretch st (column_stretch) a pixel reads at:
// at its own distance d, or, for a pixel whose line ends at a surface
// (surface true), at where the column's own line meets its surface, so
// the four columns are read down to their surfaces alike (at the pixel's
// distance a column's line can lie tens of kilometers above its own
// surface where the surface is seen at a slant, short of the densest gas,
// and all four short alike).
fn read_z(st: vec3<f32>, d: f32, surface: bool) -> f32 {
    if surface && st.z > 0.0 {
        return stretch_z(st.x, st.y, st.z);
    }
    return stretch_z(st.x, st.y, d);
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

// A pixel's own line marched from t0 to t1 by the steps of march_to.
fn pixel_march(dir: vec3<f32>, t0: f32, t1: f32) -> GasRead {
    var m = march_start(dir, t0);
    // Cut at the slices of its own stretch, as a column is, so a pixel
    // marched and a pixel read agree.
    for (var i = 1u; i <= gas.lattice.y; i++) {
        if max(max(m.tv.r, m.tv.g), m.tv.b) <= TV_DONE {
            break;
        }
        march_to(&m, dir, stretch_t(t0, t1 - t0, f32(i)));
    }
    return GasRead(min(m.light * gas.size.z, vec3<f32>(RADIANCE_MAX)), m.tv);
}

// The lattice read for cell's column at the distance d along its line,
// within its own stretch.
fn read_at(cell: vec2<i32>, d: f32, surface: bool) -> GasRead {
    return cell_read(cell, read_z(column_stretch(cell), d, surface));
}

// What the lattice gives a pixel through cell's column read at the distance
// d (behind the picture behind's back).
fn read_d(cell: vec2<i32>, d: f32, back: vec3<f32>) -> vec3<f32> {
    let st = column_stretch(cell);
    let r = cell_read(cell, stretch_z(st.x, st.y, d));
    return r.light + r.share * back;
}

// The lattice read for one cell at the slice z (fractional): between the
// two slices around it, the share let through falling exponentially and
// the light added as by gas of even radiance between them.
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
    // Each column read at the pixel's depth within its own stretch.
    var zs: array<f32, 4>;
    var lo_d = vec3<f32>(3.0e38);
    var hi_d = vec3<f32>(0.0);
    var seen_d: array<vec3<f32>, 4>;
    for (var n = 0u; n < 4u; n++) {
        let st = column_stretch(corners[n]);
        zs[n] = read_z(st, d, depth > 0.0);
        v[n] = cell_read(corners[n], zs[n]);
        if depth > 0.0 {
            // The four columns are also judged as read at the pixel's own
            // distance: where they disagree there the pixel marches too.
            let at_d = cell_read(corners[n], stretch_z(st.x, st.y, d));
            seen_d[n] = at_d.light + at_d.share * back.rgb;
            lo_d = min(lo_d, seen_d[n]);
            hi_d = max(hi_d, seen_d[n]);
        }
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
        let before = read_at(vec2<i32>(lo_x, row), d, depth > 0.0);
        let after = read_at(vec2<i32>(hi_x, row), d, depth > 0.0);
        let sa = seen[2u * n] - (before.light + before.share * back.rgb);
        let sb = (after.light + after.share * back.rgb) - seen[2u * n + 1u];
        kink = max(kink, abs(seen[2u * n + 1u] - seen[2u * n] - 0.5 * (sa + sb)));
        // Along y on column n (corners n, n + 2).
        let col = corners[n].x;
        let below = read_at(vec2<i32>(col, lo_y), d, depth > 0.0);
        let above = read_at(vec2<i32>(col, hi_y), d, depth > 0.0);
        let ta = seen[n] - (below.light + below.share * back.rgb);
        let tb = (above.light + above.share * back.rgb) - seen[n + 2u];
        kink = max(kink, abs(seen[n + 2u] - seen[n] - 0.5 * (ta + tb)));
    }
    // The same at the pixel's own distance: where the four differ there,
    // the shape across the cell as read there (an even gradient, as a
    // slanted surface behind the gas gives, is followed exactly).
    let differ_d = depth > 0.0 && any(hi_d - lo_d > FLAG * hi_d + FLAG_FLOOR);
    var kink_d = vec3<f32>(0.0);
    for (var n = 0u; n < 2u && differ_d; n++) {
        let row = corners[2u * n].y;
        let before = read_d(vec2<i32>(lo_x, row), d, back.rgb);
        let after = read_d(vec2<i32>(hi_x, row), d, back.rgb);
        let sa = seen_d[2u * n] - before;
        let sb = after - seen_d[2u * n + 1u];
        kink_d = max(kink_d, abs(seen_d[2u * n + 1u] - seen_d[2u * n] - 0.5 * (sa + sb)));
        let col = corners[n].x;
        let below = read_d(vec2<i32>(col, lo_y), d, back.rgb);
        let above = read_d(vec2<i32>(col, hi_y), d, back.rgb);
        let ta = seen_d[n] - below;
        let tb = above - seen_d[n + 2u];
        kink_d = max(kink_d, abs(seen_d[n + 2u] - seen_d[n] - 0.5 * (ta + tb)));
    }
    let bent_d = differ_d && (any(kink_d > FLAG * hi_d + FLAG_FLOOR) || any(hi_d - lo_d > FLAG_WIDE * hi_d + FLAG_FLOOR));
    if bent_d || any(kink > FLAG * hi + FLAG_FLOOR) || any(hi - lo > FLAG_WIDE * hi + FLAG_FLOOR) {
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
    let g = pixel_march(r.xyz, t0, min(span.y, d));
    textureStore(radiance_out, ip, vec4<f32>(back.rgb * g.share + g.light, back.a));
}

// The surface lookup (render::gas_pass, "Surfaces under gas"), one
// segment of surface_light per frame with gas, from sl.x on. Header
// (SL_HEADER values, written by the CPU each frame): the frame's origin
// relative to the camera (3), the ellipsoid's radii (2). Then, per place
// of an even grid of SL_T_SIDE per face edge (the coarse tops' own
// grid), the height of the coarse top h0 and the height h1 above it, and
// per light the logarithm of the optical depth per band toward the light
// at h0 and at h1 (SL_T_STRIDE values). Then, per place of an even grid
// of SL_E_SIDE per face edge, per band (SL_E_STRIDE values): E_up, the
// gas's light on a surface facing the ellipsoid's normal there (exact up
// to the directions marched), and the gas's radiance over directions as
// spherical harmonics to the second order, in the irradiance form (each
// order times its cosine lobe's factor, frame axes) and divided by E_up
// (9 values): the shape. A surface with normal n takes
// E_up S(n) / S(n0), S the shape's sum at n and at the ellipsoid's normal
// n0 (shaders/surface.wgsl, gas_irradiance).
const SL_HEADER: u32 = 8u;
const SL_T_SIDE: u32 = 65u;
const SL_T_STRIDE: u32 = 50u;
const SL_E_SIDE: u32 = 65u;
const SL_E_STRIDE: u32 = 30u;
// The directions of one place (one invocation each): SL_UP even steps of
// the cosine to the normal above the ellipsoid's plane and SL_DOWN below
// it, times SL_TURNS around it.
const SL_UP: u32 = 4u;
const SL_DOWN: u32 = 1u;
const SL_TURNS: u32 = 6u;
const SL_LINES: u32 = 32u;
// The spans of a line, and how much coarser its steps are than the view's
// march (march_coarse): the result is an integral over directions.
const SL_SLICES: u32 = 24u;
const SL_COARSE: f32 = 8.0;

@group(1) @binding(23) var<storage, read_write> surface_light: array<f32>;

// The coarse top at the grid place (face, i, j) of a grid of side per
// face edge, and the place itself at height h, frame axes.
fn sl_top(face: u32, g: vec2<f32>) -> f32 {
    if gas.counts.y == NO_BLOCKER {
        return gas.shape.w;
    }
    let at = Place(true, face, g, 0.0, vec3<f32>(0.0));
    let top = top_at(globals.blockers[gas.counts.y], at);
    return select(gas.shape.w, top.x, top.y > 0.5);
}

fn sl_rel(q: vec3<f32>) -> vec3<f32> {
    return gas.origin.xyz + q.x * gas.ax.xyz + q.y * gas.ay.xyz + q.z * gas.az.xyz;
}

// The height above the coarse top h0 at which the lookup's second
// optical depth is held: an eighth of the gas above the top.
fn sl_rise(h0: f32) -> f32 {
    return max((gas.shape.z - h0) / 8.0, 1.0);
}

// The first value of this frame's segment of surface_light (gas.depth.z).
fn sl_first() -> u32 {
    return u32(gas.depth.z);
}

// The optical depths toward each light at one place of the T grid.
@compute @workgroup_size(8, 8, 1)
fn cs_surface_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= SL_T_SIDE || id.y >= 6u * SL_T_SIDE {
        return;
    }
    let face = id.y / SL_T_SIDE;
    let j = id.y % SL_T_SIDE;
    let g = vec2<f32>(f32(id.x), f32(j)) * (64.0 / f32(SL_T_SIDE - 1u));
    let st = g / 32.0 - vec2<f32>(1.0);
    let h0 = sl_top(face, g);
    let h1 = h0 + sl_rise(h0);
    let base = sl_first() + SL_HEADER + (face * SL_T_SIDE * SL_T_SIDE + j * SL_T_SIDE + id.x) * SL_T_STRIDE;
    surface_light[base] = h0;
    surface_light[base + 1u] = h1;
    for (var k = 0u; k < 2u; k++) {
        let h = select(h0, h1, k == 1u);
        let fp = face_point(face, st.x, st.y, h);
        let at = Place(true, face, g, h, fp[1]);
        let rel = sl_rel(fp[0]);
        for (var li = 0u; li < 8u; li++) {
            var lg = vec3<f32>(log(TAU_MAX));
            // A light the frame does not receive (share 0): none.
            if li < gas.counts.x && gas.lights[li].w > 0.0 {
                let to = gas.lights[li].xyz - rel;
                let tau = table_depth(at, to * inverseSqrt(max(dot(to, to), 1.0e-30)));
                lg = log(tau + vec3<f32>(TAU_FLOOR));
            }
            let o = base + 2u + li * 6u + k * 3u;
            surface_light[o] = lg.x;
            surface_light[o + 1u] = lg.y;
            surface_light[o + 2u] = lg.z;
        }
    }
}

// The places of the E grid in the order they are made: first the even
// places (both indices even: a grid of SL_E_EVEN per face edge), then the
// others, which read them (sl_mean). The face and the indices (i, j).
const SL_E_EVEN: u32 = (SL_E_SIDE + 1u) / 2u;
fn sl_order(order: u32) -> vec3<u32> {
    let even = SL_E_EVEN * SL_E_EVEN;
    if order < 6u * even {
        let r = order % even;
        return vec3<u32>(order / even, 2u * (r % SL_E_EVEN), 2u * (r / SL_E_EVEN));
    }
    let q = order - 6u * even;
    let per = SL_E_SIDE * SL_E_SIDE - even;
    let r = q % per;
    // Rows of even j hold SL_E_EVEN - 1 others (odd i); rows of odd j all.
    let in_even = SL_E_EVEN * (SL_E_EVEN - 1u);
    if r < in_even {
        return vec3<u32>(q / per, 2u * (r % (SL_E_EVEN - 1u)) + 1u, 2u * (r / (SL_E_EVEN - 1u)));
    }
    let r2 = r - in_even;
    return vec3<u32>(q / per, r2 % SL_E_SIDE, 2u * (r2 / SL_E_SIDE) + 1u);
}

// The most E_up may change across two places of the even grid, as the
// ratio's logarithm, for the place between them to be their mean.
const SL_SMOOTH: f32 = 0.2;

struct SlMean {
    ok: bool,
    v: array<f32, 30>,
}
var<workgroup> sl_between: SlMean;

// The mean of the even places around (i, j) on face (two along a row or
// a column, four at a cell's middle), and whether E_up changes across
// them by less than SL_SMOOTH in every band.
fn sl_mean(face: u32, i: u32, j: u32) -> SlMean {
    var out: SlMean;
    out.ok = true;
    var places: array<vec2<u32>, 4>;
    var count = 2u;
    if i % 2u == 1u && j % 2u == 1u {
        places = array<vec2<u32>, 4>(vec2<u32>(i - 1u, j - 1u), vec2<u32>(i + 1u, j - 1u), vec2<u32>(i - 1u, j + 1u), vec2<u32>(i + 1u, j + 1u));
        count = 4u;
    } else if i % 2u == 1u {
        places[0] = vec2<u32>(i - 1u, j);
        places[1] = vec2<u32>(i + 1u, j);
    } else {
        places[0] = vec2<u32>(i, j - 1u);
        places[1] = vec2<u32>(i, j + 1u);
    }
    let start = sl_first() + SL_HEADER + 6u * SL_T_SIDE * SL_T_SIDE * SL_T_STRIDE;
    var lo = vec3<f32>(3.0e38);
    var hi = vec3<f32>(-3.0e38);
    for (var c = 0u; c < count; c++) {
        let base = start + (face * SL_E_SIDE * SL_E_SIDE + places[c].y * SL_E_SIDE + places[c].x) * SL_E_STRIDE;
        for (var b = 0u; b < 3u; b++) {
            let lg = log(max(surface_light[base + b * 10u], 1.0e-20));
            lo[b] = min(lo[b], lg);
            hi[b] = max(hi[b], lg);
            out.v[b * 10u] += lg / f32(count);
            for (var q = 1u; q < 10u; q++) {
                out.v[b * 10u + q] += surface_light[base + b * 10u + q] / f32(count);
            }
        }
    }
    for (var b = 0u; b < 3u; b++) {
        out.ok = out.ok && hi[b] - lo[b] < SL_SMOOTH;
        out.v[b * 10u] = exp(out.v[b * 10u]);
    }
    return out;
}

// Per invocation of cs_surface_gas: its direction's radiance per band
// times the 9 spherical harmonics (27 values) and its share of E_up (3).
var<workgroup> sl_sum: array<array<f32, 30>, SL_LINES>;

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

// Where the line from the frame point q along the unit d (frame axes)
// meets the reference ellipsoid raised by the lowest top (gas.depth.y)
// going in: a line that goes down from a surface ends at the lowest top,
// and does not cross the body to its far side. 3e38 where it does not.
fn sl_ground(q: vec3<f32>, d: vec3<f32>) -> f32 {
    let a = gas.shape.x + gas.depth.y;
    let k = a / (gas.shape.y + gas.depth.y);
    let qs = vec3<f32>(q.xy, q.z * k);
    let ds = vec3<f32>(d.xy, d.z * k);
    let aa = dot(ds, ds);
    let hb = dot(qs, ds);
    let cc = dot(qs, qs) - a * a;
    let root2 = hb * hb - aa * cc;
    if hb >= 0.0 || root2 < 0.0 {
        return 3.0e38;
    }
    return max((-hb - sqrt(root2)) / aa, 0.0);
}

// One place of the E grid (one workgroup), each invocation marching one
// direction w from the place at its coarse top to where it leaves the
// ball around the gas or meets the lowest top (render::gas_pass, "Surfaces
// under gas"): directions spaced evenly in the cosine to the ellipsoid's
// normal (even in solid angle) above and below its plane, and around it.
@compute @workgroup_size(SL_LINES, 1, 1)
fn cs_surface_gas(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    // gas.depth.w: the first place of the part made this frame.
    let order = wg.x + u32(gas.depth.w);
    if order >= 6u * SL_E_SIDE * SL_E_SIDE {
        return;
    }
    let at = sl_order(order);
    let face = at.x;
    let ij = at.z * SL_E_SIDE + at.y;
    let point = face * SL_E_SIDE * SL_E_SIDE + ij;
    // A place between the even places: their mean (E_up's logarithm, the
    // shape) where they differ by less than SL_SMOOTH in every band,
    // marched otherwise.
    if order >= 6u * SL_E_EVEN * SL_E_EVEN {
        if k == 0u {
            sl_between = sl_mean(face, at.y, at.z);
        }
        let mean = workgroupUniformLoad(&sl_between);
        if mean.ok {
            if k < 30u {
                surface_light[sl_first() + SL_HEADER + 6u * SL_T_SIDE * SL_T_SIDE * SL_T_STRIDE + point * SL_E_STRIDE + k] = mean.v[k];
            }
            return;
        }
    }
    let g = vec2<f32>(f32(ij % SL_E_SIDE), f32(ij / SL_E_SIDE)) * (64.0 / f32(SL_E_SIDE - 1u));
    let st = g / 32.0 - vec2<f32>(1.0);
    let h0 = sl_top(face, g);
    let fp = face_point(face, st.x, st.y, h0);
    let n = fp[1];
    let e = across_dir(n);
    let ring = k / SL_TURNS;
    var c = 0.0;
    var weight = 0.0;
    if ring < SL_UP {
        c = (f32(ring) + 0.5) / f32(SL_UP);
        weight = 6.28318530718 / f32(SL_UP * SL_TURNS);
    } else {
        c = -(f32(ring - SL_UP) + 0.5) / f32(SL_DOWN);
        weight = 6.28318530718 / f32(SL_DOWN * SL_TURNS);
    }
    let side = sqrt(max(1.0 - c * c, 0.0));
    let phi = 6.28318530718 * (f32(k % SL_TURNS) + 0.5) / f32(SL_TURNS);
    let wf = e[0] * (side * cos(phi)) + e[1] * (side * sin(phi)) + n * c;
    let w = wf.x * gas.ax.xyz + wf.y * gas.ay.xyz + wf.z * gas.az.xyz;
    line_from = sl_rel(fp[0]);
    march_coarse = SL_COARSE;
    more_direct = true;
    let len = min(max(ball_span(line_from, w).y, 0.0), sl_ground(fp[0], wf));
    var light = vec3<f32>(0.0);
    if len > 0.0 && k < (SL_UP + SL_DOWN) * SL_TURNS {
        var m = march_start(w, 0.0);
        for (var i = 1u; i <= SL_SLICES; i++) {
            if max(max(m.tv.r, m.tv.g), m.tv.b) <= TV_DONE {
                break;
            }
            let x = f32(i) / f32(SL_SLICES);
            march_to(&m, w, len * x * x);
        }
        light = min(m.light, vec3<f32>(RADIANCE_MAX)) * weight;
    }
    let y = sh9(wf);
    for (var b = 0u; b < 3u; b++) {
        for (var q = 0u; q < 9u; q++) {
            sl_sum[k][b * 9u + q] = light[b] * y[q];
        }
        sl_sum[k][27u + b] = light[b] * max(c, 0.0);
    }
    workgroupBarrier();
    // Summed by 30 invocations, one value each.
    if k < 30u {
        var total = 0.0;
        for (var i = 0u; i < SL_LINES; i++) {
            total += sl_sum[i][k];
        }
        sl_sum[0][k] = total;
    }
    workgroupBarrier();
    if k == 0u {
        let base = sl_first() + SL_HEADER + 6u * SL_T_SIDE * SL_T_SIDE * SL_T_STRIDE + point * SL_E_STRIDE;
        // The cosine lobe's factor per order: pi, 2 pi / 3, pi / 4.
        let lobe = array<f32, 9>(3.14159265, 2.0943951, 2.0943951, 2.0943951, 0.78539816, 0.78539816, 0.78539816, 0.78539816, 0.78539816);
        for (var b = 0u; b < 3u; b++) {
            let up = sl_sum[0][27u + b];
            surface_light[base + b * 10u] = up;
            for (var q = 0u; q < 9u; q++) {
                surface_light[base + b * 10u + 1u + q] = lobe[q] * sl_sum[0][b * 9u + q] / max(up, 1.0e-30);
            }
        }
    }
}

// The surface lookup's texture (render::gas_pass, "Surfaces under gas"):
// the frame's block (gas.order.z its first texel in x), SL_LAYERS layers a
// face. Layer 0: the coarse top h0 over the lowest top (gas.depth.y) and
// h1 - h0; layers 1 + 2 l and 2 + 2 l: light l's logarithms of the
// optical depth at h0 (rgb) and at h1 (the first band in a, then the
// others); layers 17 to 24: per band the logarithm of E_up (three), then
// the shape's 27 terms, band after band. Filtered by the hardware, which
// interpolates the logarithms and the shape linearly as the reads did.
const SL_LAYERS: u32 = 25u;
@group(1) @binding(24) var surface_out: texture_storage_2d_array<rgba16float, write>;

// One place of the frame's block, from the staging buffer: gas.order.y
// bit 1 the light grid, bit 2 the gas's light.
@compute @workgroup_size(8, 8, 1)
fn cs_surface_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= SL_T_SIDE || id.y >= SL_T_SIDE {
        return;
    }
    let face = id.z;
    let at = vec2<u32>(id.x + gas.order.z, id.y);
    let place = face * SL_T_SIDE * SL_T_SIDE + id.y * SL_T_SIDE + id.x;
    let layer = face * SL_LAYERS;
    if (gas.order.y & 1u) != 0u {
        let base = SL_HEADER + place * SL_T_STRIDE;
        let h0 = surface_light[base];
        let h1 = surface_light[base + 1u];
        textureStore(surface_out, at, layer, vec4<f32>(h0 - gas.depth.y, h1 - h0, 0.0, 0.0));
        for (var l = 0u; l < 8u; l++) {
            let o = base + 2u + l * 6u;
            textureStore(surface_out, at, layer + 1u + 2u * l, vec4<f32>(surface_light[o], surface_light[o + 1u], surface_light[o + 2u], surface_light[o + 3u]));
            textureStore(surface_out, at, layer + 2u + 2u * l, vec4<f32>(surface_light[o + 4u], surface_light[o + 5u], 0.0, 0.0));
        }
    }
    if (gas.order.y & 2u) != 0u {
        let base = SL_HEADER + 6u * SL_T_SIDE * SL_T_SIDE * SL_T_STRIDE + place * SL_E_STRIDE;
        var v: array<f32, 32>;
        for (var b = 0u; b < 3u; b++) {
            v[b] = log(max(surface_light[base + b * 10u], 1.0e-20));
            for (var q = 0u; q < 9u; q++) {
                v[4u + b * 9u + q] = surface_light[base + b * 10u + 1u + q];
            }
        }
        for (var t = 0u; t < 8u; t++) {
            textureStore(surface_out, at, layer + 17u + t, vec4<f32>(v[4u * t], v[4u * t + 1u], v[4u * t + 2u], v[4u * t + 3u]));
        }
    }
}

// Light scattered more than once (render::gas_pass, "Light scattered more
// than once"; crate::multiple, whose estimate and table this is): M per
// unit of a light's irradiance with nothing in the way, by place
// (MT_PLACES nodes a face edge), height (MT_HEIGHTS, square-spaced from
// the node's low to the highest stored height), the light's cosine from
// the normal (MT_COS at u |u|, u even), and its direction around the
// normal (MT_AROUND, from the face's u axis). Laid out as the optical
// depth table: x the direction around times MT_COS plus the cosine, y the
// height, z the place.
const MT_PLACES: u32 = 8u;
const MT_HEIGHTS: u32 = 16u;
const MT_COS: u32 = 16u;
const MT_AROUND: u32 = 4u;
const MT_LINES: u32 = 64u;
const MT_STEPS: u32 = 24u;
const MT_LIGHT_STEPS: u32 = 16u;
const GOLDEN_ANGLE: f32 = 2.39996322973;
@group(1) @binding(25) var more_table: texture_3d<f32>;
@group(1) @binding(26) var more_out: texture_storage_3d<rgba16float, write>;
// The table's lows (mt_low), one a place node: written as the table is
// made (more_lows_out), read with it (more_lows).
// x: the place node on its face (i + MT_PLACES j), y: the face.
@group(1) @binding(27) var more_lows: texture_2d<f32>;
@group(1) @binding(28) var more_lows_out: texture_storage_2d<r32float, write>;

// (j / n)^2.
fn mt_spaced(j: u32, n: u32) -> f32 {
    let u = f32(j) / f32(n);
    return u * u;
}

// True when the frame point q lies below the frame's coarse top.
fn mt_below(q: vec3<f32>) -> bool {
    if gas.counts.y == NO_BLOCKER {
        return false;
    }
    let at = surface_place(q, gas.shape.x, gas.shape.y);
    if !at.ok {
        return true;
    }
    let top = top_at(globals.blockers[gas.counts.y], at);
    return top.y > 0.5 && at.h < top.x;
}

// How far along the unit d from the frame point q the line leaves the
// ball around the gas (around the frame's origin).
fn mt_exit(q: vec3<f32>, d: vec3<f32>) -> f32 {
    let b = dot(q, d);
    let c = dot(q, q) - gas.origin.w * gas.origin.w;
    let disc = b * b - c;
    if disc <= 0.0 {
        return 0.0;
    }
    return max(-b + sqrt(disc), 0.0);
}

// The low of the table's place node (face, i, j): the higher of its coarse
// top and the lowest stored height, no higher than the highest.
fn mt_low(face: u32, i: u32, j: u32) -> f32 {
    var low = gas.more.z;
    if gas.counts.y != NO_BLOCKER {
        let g = vec2<f32>(f32(i), f32(j)) * (64.0 / f32(MT_PLACES - 1u));
        let top = top_at(globals.blockers[gas.counts.y], Place(true, face, g, 0.0, vec3<f32>(0.0)));
        if top.y > 0.5 {
            low = max(top.x, low);
        }
    }
    return min(low, gas.shape.z);
}

struct MtGas {
    k: vec3<f32>,
    ks: vec3<f32>,
    // Per band, the light scattered toward the line (each layer's
    // scattering times its law at the cosine), per unit irradiance.
    lit: vec3<f32>,
}

// The gas at the frame point q for light along the unit l scattered toward
// the line direction w (cosine l . w, as the estimate takes it).
fn mt_gas(q: vec3<f32>, c: f32) -> MtGas {
    var out = MtGas(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let at = gas_place(sl_rel(q));
    if !at.ok {
        return out;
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
        let ks = kl * vec3<f32>(word(base + 4u), word(base + 5u), word(base + 6u));
        out.k += kl;
        out.ks += ks;
        out.lit += ks * phase(word(base + 3u), c);
    }
    return out;
}

// How far along the unit w from x the line runs before it meets the coarse
// top or leaves the ball: tested at the ends of 4 MT_STEPS steps, then
// halved down to the edge.
fn mt_line_length(x: vec3<f32>, w: vec3<f32>) -> f32 {
    let len = mt_exit(x, w);
    var before = 0.0;
    for (var j = 1u; j <= 4u * MT_STEPS; j++) {
        let t = mt_spaced(j, 4u * MT_STEPS) * len;
        if mt_below(x + w * t) {
            var lo = before;
            var hi = t;
            for (var h = 0u; h < 24u; h++) {
                let mid = 0.5 * (lo + hi);
                if mt_below(x + w * mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return lo;
        }
        before = t;
    }
    return len;
}

var<workgroup> mt_sum: array<array<vec3<f32>, 2>, MT_LINES>;

// One value of the table (one workgroup, one line an invocation): the
// estimate of crate::multiple::estimate_at at the node, T_l at each sample
// read from the optical depth table rather than marched toward the light
// (V by the coarse top at the estimate's own points toward the light).
@compute @workgroup_size(MT_LINES, 1, 1)
fn cs_more_table(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = wg.x + u32(gas.more.y);
    let total = 6u * MT_PLACES * MT_PLACES * MT_AROUND * MT_HEIGHTS * MT_COS;
    if n >= total {
        return;
    }
    let c = n % MT_COS;
    let k = (n / MT_COS) % MT_HEIGHTS;
    let a = (n / (MT_COS * MT_HEIGHTS)) % MT_AROUND;
    let place = n / (MT_COS * MT_HEIGHTS * MT_AROUND);
    let i = place % MT_PLACES;
    let j = (place / MT_PLACES) % MT_PLACES;
    let face = place / (MT_PLACES * MT_PLACES);
    let low = mt_low(face, i, j);
    let h = low + (gas.shape.z - low) * mt_spaced(k, MT_HEIGHTS - 1u);
    let st = vec2<f32>(f32(i), f32(j)) * (2.0 / f32(MT_PLACES - 1u)) - vec2<f32>(1.0);
    let fp = face_point(face, st.x, st.y, h);
    let x = fp[0];
    let nrm = fp[1];
    let e = face_across(face, nrm);
    let u = -1.0 + 2.0 * f32(c) / f32(MT_COS - 1u);
    let mu = u * abs(u);
    let phi = 6.28318530718 * f32(a) / f32(MT_AROUND);
    let side = sqrt(max(1.0 - mu * mu, 0.0));
    let l = mu * nrm + side * (cos(phi) * e[0] + sin(phi) * e[1]);
    let l_cam = l.x * gas.ax.xyz + l.y * gas.ay.xyz + l.z * gas.az.xyz;
    // The line: a sunflower spiral about the normal, as the estimate's.
    var helper = vec3<f32>(0.0, 1.0, 0.0);
    if abs(nrm.x) < 0.6 {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let e1 = normalize(cross(nrm, helper));
    let e2 = cross(nrm, e1);
    let z = 1.0 - (2.0 * f32(li) + 1.0) / f32(MT_LINES);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let ang = f32(li) * GOLDEN_ANGLE;
    let w = r * (cos(ang) * e1 + sin(ang) * e2) + z * nrm;
    let len = mt_line_length(x, w);
    var second = vec3<f32>(0.0);
    var again = vec3<f32>(0.0);
    var tv = vec3<f32>(1.0);
    for (var s = 0u; s < MT_STEPS; s++) {
        let t0 = mt_spaced(s, MT_STEPS) * len;
        let t1 = mt_spaced(s + 1u, MT_STEPS) * len;
        let ds = t1 - t0;
        let y = x + w * (0.5 * (t0 + t1));
        let g = mt_gas(y, dot(l, w));
        if all(g.k <= vec3<f32>(0.0)) {
            continue;
        }
        // The light reaching y: 0 where the line toward it meets the top,
        // else T_l from the table.
        var lit = vec3<f32>(0.0);
        let to = mt_exit(y, l);
        var open = true;
        for (var q = 1u; q <= MT_LIGHT_STEPS; q++) {
            if mt_below(y + l * (mt_spaced(q, MT_LIGHT_STEPS) * to)) {
                open = false;
                break;
            }
        }
        if open {
            let at = gas_place_cut(sl_rel(y), false);
            if at.ok {
                lit = exp(-table_depth(at, l_cam));
            }
        }
        let through = exp(-g.k * ds);
        let span = select(vec3<f32>(ds), (vec3<f32>(1.0) - through) / max(g.k, vec3<f32>(1.0e-30)), g.k * ds > vec3<f32>(1.0e-12));
        second += tv * g.lit * lit * span;
        again += tv * g.ks * span;
        tv *= through;
    }
    mt_sum[li][0] = second;
    mt_sum[li][1] = again;
    workgroupBarrier();
    if li == 0u {
        var s2 = vec3<f32>(0.0);
        var f = vec3<f32>(0.0);
        for (var q = 0u; q < MT_LINES; q++) {
            s2 += mt_sum[q][0];
            f += mt_sum[q][1];
        }
        s2 /= f32(MT_LINES);
        f /= f32(MT_LINES);
        let m = select(vec3<f32>(0.0), s2 / max(vec3<f32>(1.0) - f, vec3<f32>(1.0e-30)), f < vec3<f32>(1.0));
        textureStore(more_out, vec3<u32>(a * MT_COS + c, k, place), vec4<f32>(m, 1.0));
        if a == 0u && k == 0u && c == 0u {
            textureStore(more_lows_out, vec2<u32>(place % (MT_PLACES * MT_PLACES), face), vec4<f32>(low, 0.0, 0.0, 0.0));
        }
    }
}

// M per unit of light l's irradiance with nothing in the way at a place,
// for the unit direction df toward it (frame axes): the table's value,
// filtered over height and cosine, linear between the four places around
// and the two directions around (crate::multiple::Table::more). 8 reads.
fn more_at(at: Place, df: vec3<f32>) -> vec3<f32> {
    let mu = clamp(dot(at.n, df), -1.0, 1.0);
    let u = sign(mu) * sqrt(abs(mu));
    let xc = clamp(0.5 * (u + 1.0) * f32(MT_COS - 1u), 0.0, f32(MT_COS - 1u));
    let e = face_across(at.face, at.n);
    var phi = atan2(dot(df, e[1]), dot(df, e[0]));
    if phi < 0.0 {
        phi += 6.28318530718;
    }
    let ar = phi / 6.28318530718 * f32(MT_AROUND);
    let a0 = min(u32(floor(ar)), MT_AROUND - 1u);
    let a1 = (a0 + 1u) % MT_AROUND;
    let fa = ar - f32(a0);
    let gp = clamp(at.g / 64.0, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(MT_PLACES - 1u);
    let g0 = min(floor(gp), vec2<f32>(f32(MT_PLACES - 2u)));
    let f = gp - g0;
    let dims = vec3<f32>(f32(MT_AROUND * MT_COS), f32(MT_HEIGHTS), f32(6u * MT_PLACES * MT_PLACES));
    var v: array<vec3<f32>, 4>;
    for (var corner = 0u; corner < 4u; corner++) {
        let ij = vec2<u32>(g0) + vec2<u32>(corner % 2u, corner / 2u);
        let z = f32(at.face * MT_PLACES * MT_PLACES + ij.y * MT_PLACES + ij.x);
        let low = textureLoad(more_lows, vec2<u32>(ij.y * MT_PLACES + ij.x, at.face), 0).x;
        let span = gas.shape.z - low;
        let rise = select(0.0, clamp((at.h - low) / span, 0.0, 1.0), span > 0.0);
        let y = sqrt(rise) * f32(MT_HEIGHTS - 1u);
        let u0 = vec3<f32>(f32(a0 * MT_COS) + xc + 0.5, y + 0.5, z + 0.5) / dims;
        let u1 = vec3<f32>(f32(a1 * MT_COS) + xc + 0.5, y + 0.5, z + 0.5) / dims;
        let r0 = textureSampleLevel(more_table, grid_sampler, u0, 0.0).rgb;
        let r1 = textureSampleLevel(more_table, grid_sampler, u1, 0.0).rgb;
        v[corner] = mix(r0, r1, fa);
    }
    return mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
}

// M resolved for the frame's lights (render::gas_pass, "Light scattered
// more than once"): per light, the table's value (more_at) at the points
// of a grid of MR_SIDE per face edge and MR_HEIGHTS heights square-spaced
// from the lowest stored height (gas.more.z) to the highest, each for the
// light's own direction there; one filtered read a light at a sample.
// x, y the grid place, z (light 6 + face) MR_HEIGHTS + height.
const MR_SIDE: u32 = 32u;
const MR_HEIGHTS: u32 = 16u;
@group(1) @binding(29) var more_lit: texture_3d<f32>;
@group(1) @binding(30) var more_lit_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_more_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= MR_SIDE || id.y >= MR_SIDE || id.z >= 8u * 6u * MR_HEIGHTS {
        return;
    }
    let li = id.z / (6u * MR_HEIGHTS);
    let face = (id.z / MR_HEIGHTS) % 6u;
    let k = id.z % MR_HEIGHTS;
    var m = vec3<f32>(0.0);
    if li < gas.counts.x && gas.lights[li].w > 0.0 {
        let g = vec2<f32>(id.xy) * (64.0 / f32(MR_SIDE - 1u));
        let st = g / 32.0 - vec2<f32>(1.0);
        let u = f32(k) / f32(MR_HEIGHTS - 1u);
        let h = gas.more.z + (gas.shape.z - gas.more.z) * u * u;
        let fp = face_point(face, st.x, st.y, h);
        let to = gas.lights[li].xyz - sl_rel(fp[0]);
        let d = to * inverseSqrt(max(dot(to, to), 1.0e-30));
        let df = vec3<f32>(dot(gas.ax.xyz, d), dot(gas.ay.xyz, d), dot(gas.az.xyz, d));
        m = more_at(Place(true, face, g, h, fp[1]), df);
    }
    textureStore(more_lit_out, id, vec4<f32>(m, 1.0));
}

// M per unit of light li's irradiance at a place, from the resolved grid.
fn more_resolved(at: Place, li: u32) -> vec3<f32> {
    let gp = clamp(at.g / 64.0, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(MR_SIDE - 1u) + 0.5;
    let span = gas.shape.z - gas.more.z;
    let rise = select(0.0, clamp((at.h - gas.more.z) / span, 0.0, 1.0), span > 0.0);
    let y = sqrt(rise) * f32(MR_HEIGHTS - 1u) + 0.5;
    let z = f32((li * 6u + at.face) * MR_HEIGHTS) + y;
    let dims = vec3<f32>(f32(MR_SIDE), f32(MR_SIDE), f32(8u * 6u * MR_HEIGHTS));
    return textureSampleLevel(more_lit, grid_sampler, vec3<f32>(gp, z) / dims, 0.0).rgb;
}
