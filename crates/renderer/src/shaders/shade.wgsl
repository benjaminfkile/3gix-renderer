// What the passes that light matter share (render::gpu puts this text
// after each pass's own): the lights, the uniforms of the surface pass,
// the frames' coarse matter placed, and the shadow test V. A module using
// it declares `globals: Globals` and `blocker_data: array<f32>`.

const PI: f32 = 3.14159265358979;

struct Light {
    // Camera-relative position as the observer sees the emitter, root
    // axes, meters; w: the radius of its disc, meters (src/blockers.rs).
    // Surfaces use their model's light positions.
    position: vec4<f32>,
    // Radiant intensity per band, W sr^-1; w unused.
    intensity: vec4<f32>,
};

struct Globals {
    view_proj: mat4x4<f32>,
    // x: number of lights in use.
    counts: vec4<u32>,
    // x: the pre-exposure (render::gpu): what the output is multiplied by;
    // y, z (the surface pass): the shares of the lights' light and of the
    // gas's light a surface under gas takes, 1 but in the tests.
    params: vec4<f32>,
    lights: array<Light, 8>,
    // The frames whose matter can hide a light (src/blockers.rs).
    blockers: array<Blocker, 8>,
};

// One frame's coarse matter placed for the shadow test (src/blockers.rs).
struct Blocker {
    // xyz: the frame's origin relative to the camera, root axes, meters;
    // w: 1 a frame with surface tiles, 2 a cell frame.
    origin: vec4<f32>,
    // Columns of the rotation from frame axes to root axes; w unused.
    ax: vec4<f32>,
    ay: vec4<f32>,
    az: vec4<f32>,
    // xyz: the center of the ball holding its matter, relative to the
    // camera, root axes; w: its radius, meters.
    ball: vec4<f32>,
    // Surface tiles: the ellipsoid's radii radius_xy (x) and radius_z (y).
    // Cells: the cell's lowest corner, frame coordinates (xyz), and half
    // the sample edge (w, the spacing of the distance grid), meters.
    shape: vec4<f32>,
    // x: the spacing of the points tested; y: the stretch inside a cell
    // frame's matter that is not counted; z: the finest shape the matter
    // holds (the least baseline of the curvature), meters.
    spacing: vec4<f32>,
    // x: the first value in blocker_data; y: values per edge of a cell's
    // distance grid.
    at: vec4<u32>,
};

// What blocks light (rendering.md section 9 item 3, src/blockers.rs): the
// share V of a light's disc that the frames' coarse matter leaves seen
// from a point. The line from the point to the light's center is followed;
// at the point where the clearance c over the radius r = R' s / d of the
// cone of lines to the disc is least, the share open beside the matter's
// edge, straight or, where the clearance curves up along the line over
// one cone radius (or the matter's resolution) either side, a circle of the curvature the second
// difference gives. V is the least share over the frames tested, 0 or 1
// within SHARE_SNAP of them. blockers::visibility is the same in f64.

// A value at or below this is a face with no tile held.
const NO_TOP: f32 = -1.0e38;
// One of the reference's 256 points over the disc.
const SHARE_SNAP: f32 = 0.00390625;
// A circle of matter over this many disc radii is a straight edge.
const STRAIGHT: f32 = 50.0;
// The most points tested along one line against one frame.
const SHADOW_STEPS: u32 = 96u;

struct Clearance {
    held: bool,
    // Meters, negative in the matter.
    c: f32,
    // Surface tiles: the ellipsoid's normal there, frame axes.
    n: vec3<f32>,
};

fn to_frame(b: Blocker, p: vec3<f32>) -> vec3<f32> {
    let d = p - b.origin.xyz;
    return vec3<f32>(dot(b.ax.xyz, d), dot(b.ay.xyz, d), dot(b.az.xyz, d));
}

fn to_root(b: Blocker, v: vec3<f32>) -> vec3<f32> {
    return v.x * b.ax.xyz + v.y * b.ay.xyz + v.z * b.az.xyz;
}

// Where q (frame coordinates) lies over the ellipsoid of radii a (x, y)
// and c (z): the face, the place in its tile grid (0 to 64 each way), the
// height above the ellipsoid along its normal, and the normal (frame
// axes). ok is false at the origin. gas::place is the same in f64.
struct Place {
    ok: bool,
    face: u32,
    g: vec2<f32>,
    h: f32,
    n: vec3<f32>,
};

fn surface_place(q: vec3<f32>, a: f32, c: f32) -> Place {
    let none = Place(false, 0u, vec2<f32>(0.0), 0.0, vec3<f32>(0.0));
    let k = (a / c) * (a / c);
    let r = length(q);
    if r <= 0.0 {
        return none;
    }
    let u = q / r;
    let rho = a * inverseSqrt(u.x * u.x + u.y * u.y + u.z * u.z * k);
    let n = normalize(vec3<f32>(q.x, q.y, q.z * k));
    let h = (r - rho) * dot(u, n);
    let foot = q - h * n;
    var face = 0u;
    var dn = foot.x;
    var st = foot.yz;
    if -foot.x > dn {
        face = 1u;
        dn = -foot.x;
        st = vec2<f32>(-foot.y, foot.z);
    }
    if foot.y > dn {
        face = 2u;
        dn = foot.y;
        st = vec2<f32>(-foot.x, foot.z);
    }
    if -foot.y > dn {
        face = 3u;
        dn = -foot.y;
        st = vec2<f32>(foot.x, foot.z);
    }
    if foot.z > dn {
        face = 4u;
        dn = foot.z;
        st = vec2<f32>(foot.x, foot.y);
    }
    if -foot.z > dn {
        face = 5u;
        dn = -foot.z;
        st = vec2<f32>(foot.x, -foot.y);
    }
    if dn <= 0.0 {
        return none;
    }
    let g = 0.5 * (clamp(st / dn, vec2<f32>(-1.0), vec2<f32>(1.0)) + 1.0) * 64.0;
    return Place(true, face, g, h, n);
}

// The coarse top of blocker b at a place over it, meters above the
// ellipsoid; ok false where no tile is held.
fn top_at(b: Blocker, at: Place) -> vec2<f32> {
    let g0 = clamp(floor(at.g), vec2<f32>(0.0), vec2<f32>(63.0));
    let f = at.g - g0;
    let base = b.at.x + at.face * 4225u + u32(g0.x) + 65u * u32(g0.y);
    let c00 = blocker_data[base];
    if c00 <= NO_TOP {
        return vec2<f32>(0.0, 0.0);
    }
    let c10 = blocker_data[base + 1u];
    let c01 = blocker_data[base + 65u];
    let c11 = blocker_data[base + 66u];
    let low = c00 + (c10 - c00) * f.x;
    let high = c01 + (c11 - c01) * f.x;
    return vec2<f32>(low + (high - low) * f.y, 1.0);
}

// The height of q (frame coordinates) above the coarse top.
fn tops_clearance(b: Blocker, q: vec3<f32>) -> Clearance {
    let none = Clearance(false, 0.0, vec3<f32>(0.0));
    let at = surface_place(q, b.shape.x, b.shape.y);
    if !at.ok {
        return none;
    }
    let top = top_at(b, at);
    if top.y < 0.5 {
        return none;
    }
    return Clearance(true, at.h - top.x, at.n);
}

// The signed distance of q (frame coordinates) to a cell frame's level
// set, trilinear in its padded grid, plus the distance to the grid beyond
// it.
fn cell_clearance(b: Blocker, q: vec3<f32>) -> Clearance {
    let step = b.shape.w;
    let m = b.at.y;
    let last = f32(m - 1u);
    let g = (q - b.shape.xyz) / step + 1.0;
    let held = clamp(g, vec3<f32>(0.0), vec3<f32>(last));
    let beyond = length(g - held) * step;
    let base = min(floor(held), vec3<f32>(last - 1.0));
    let f = held - base;
    let i = b.at.x + u32(base.x) + m * (u32(base.y) + m * u32(base.z));
    let mm = m * m;
    let x0 = mix(blocker_data[i], blocker_data[i + 1u], f.x);
    let x1 = mix(blocker_data[i + m], blocker_data[i + m + 1u], f.x);
    let x2 = mix(blocker_data[i + mm], blocker_data[i + mm + 1u], f.x);
    let x3 = mix(blocker_data[i + mm + m], blocker_data[i + mm + m + 1u], f.x);
    let c = mix(mix(x0, x1, f.y), mix(x2, x3, f.y), f.z);
    return Clearance(true, c + beyond, vec3<f32>(0.0));
}

fn clearance(b: Blocker, p: vec3<f32>) -> Clearance {
    let q = to_frame(b, p);
    if b.origin.w < 1.5 {
        return tops_clearance(b, q);
    }
    return cell_clearance(b, q);
}

// The share of a disc on the open side of a straight edge at offset x
// disc radii.
fn segment_share(x: f32) -> f32 {
    let y = clamp(x, -1.0, 1.0);
    return 0.5 + (y * sqrt(max(1.0 - y * y, 0.0)) + asin(y)) / PI;
}

// The area common to circles of radii r and rho with centers e apart.
fn circle_overlap(r: f32, rho: f32, e: f32) -> f32 {
    if e >= r + rho {
        return 0.0;
    }
    if e <= abs(rho - r) {
        let small = min(r, rho);
        return PI * small * small;
    }
    let ca = clamp((e * e + r * r - rho * rho) / (2.0 * e * r), -1.0, 1.0);
    let cb = clamp((e * e + rho * rho - r * r) / (2.0 * e * rho), -1.0, 1.0);
    let k = (-e + r + rho) * (e + r - rho) * (e - r + rho) * (e + r + rho);
    return r * r * acos(ca) + rho * rho * acos(cb) - 0.5 * sqrt(max(k, 0.0));
}

// The share at the middle point m of three along a line (distance,
// clearance), the disc's cone there of radius cone.
fn curved_share(a: vec2<f32>, m: vec2<f32>, b: vec2<f32>, cone: f32) -> f32 {
    let ha = m.x - a.x;
    let hb = b.x - m.x;
    let curve = 2.0 * ((b.y - m.y) / hb - (m.y - a.y) / ha) / (ha + hb);
    let c = m.y;
    if !(curve > 0.0) {
        return segment_share(c / cone);
    }
    let rho = 1.0 / curve - c;
    if !(rho > 0.0) || rho > STRAIGHT * cone {
        return segment_share(c / cone);
    }
    let e = max(c + rho, 0.0);
    return 1.0 - circle_overlap(cone, rho, e) / (PI * cone * cone);
}

// V for the light at light_pos (camera-relative) of disc radius radius,
// seen from rel, against the blockers of mask.
fn visible(rel: vec3<f32>, light_pos: vec3<f32>, radius: f32, mask: u32) -> f32 {
    if mask == 0u {
        return 1.0;
    }
    // A point below a frame's coarse top is lifted onto it.
    var p = rel;
    for (var bi = 0u; bi < 8u; bi++) {
        let b = globals.blockers[bi];
        if (mask & (1u << bi)) == 0u || b.origin.w > 1.5 {
            continue;
        }
        let cl = tops_clearance(b, to_frame(b, p));
        if cl.held && cl.c < 0.0 {
            p += to_root(b, cl.n) * -cl.c;
        }
    }
    let to = light_pos - p;
    let d = length(to);
    if d <= radius {
        return 1.0;
    }
    let u = to / d;
    let disc = radius * d / sqrt((d - radius) * (d + radius));
    var v = 1.0;
    for (var bi = 0u; bi < 8u; bi++) {
        if (mask & (1u << bi)) == 0u {
            continue;
        }
        let b = globals.blockers[bi];
        let mc = p - b.ball.xyz;
        let hb = dot(mc, u);
        // The ball around the frame's matter widened by the cone's radius
        // at its far side: a line passing just outside the matter still
        // has part of the disc behind it (blockers::visibility).
        let reach = b.ball.w + disc * min(length(mc) + b.ball.w, d) / d;
        let cc = dot(mc, mc) - reach * reach;
        let root2 = hb * hb - cc;
        if root2 < 0.0 {
            continue;
        }
        let root = sqrt(root2);
        let s0 = max(-hb - root, 0.0);
        let s1 = min(-hb + root, d);
        if s0 >= s1 {
            continue;
        }
        let spacing = b.spacing.x;
        let spread = max((s1 - s0) / f32(SHADOW_STEPS), spacing);
        var s = max(s0, 0.5 * spacing);
        var leading = true;
        var count = 0u;
        // The point with the least clearance over cone radius: distance
        // along the line, clearance, and their ratio.
        var critical = vec3<f32>(0.0, 0.0, 3.0e38);
        var found = false;
        while s <= s1 && count < SHADOW_STEPS {
            count++;
            let cl = clearance(b, p + u * s);
            if !cl.held {
                s += spread;
                continue;
            }
            if leading && cl.c < 0.0 && s <= b.spacing.y {
                s += spread;
                continue;
            }
            leading = false;
            let x = cl.c / max(disc * s / d, 1.0e-30);
            if x < critical.z {
                critical = vec3<f32>(s, cl.c, x);
                found = true;
            }
            s += max(spread, 0.5 * cl.c);
        }
        if !found {
            continue;
        }
        // The edge's curvature over one cone radius either side.
        let sc = critical.x;
        let cone = max(disc * sc / d, 1.0e-30);
        let h = max(cone, b.spacing.z);
        let before = clearance(b, p + u * (sc - h));
        let after = clearance(b, p + u * (sc + h));
        var share = segment_share(critical.z);
        if before.held && after.held && sc > h {
            share = curved_share(vec2<f32>(sc - h, before.c), critical.xy, vec2<f32>(sc + h, after.c), cone);
        }
        v = min(v, share);
    }
    if v <= SHARE_SNAP {
        return 0.0;
    }
    if v >= 1.0 - SHARE_SNAP {
        return 1.0;
    }
    return v;
}

