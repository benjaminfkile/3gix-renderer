// Automatic exposure and the filmic tone curve.
//
// The float target holds radiance times the pre-exposure (render::gpu);
// every read here divides it out.
//
// 1. cs_partial: every 16 x 16 block of every second pixel each way (a
//    quarter of the target; the average does not need every pixel) sums
//    the natural log of the luminance of its covered, lit pixels (alpha 1
//    and luminance above MIN_LUMINANCE) and counts them, and beside it the natural log of their
//    photopic luminance (below). Uncovered pixels are empty space,
//    which is not drawn, and unlit ones carry no information about the
//    exposure; both would only drag the average toward black.
// 2. cs_adapt: one workgroup adds the partial sums in a fixed order. The
//    log-average luminance is exp(sum / count). The adapted luminance moves
//    toward it in log space by params.alpha (1 - exp(-dt / 0.5 s), or 1 to
//    jump straight there), and the exposure is key * 2^bias / adapted.
//    The photopic luminance is averaged and adapted beside it in the same
//    way (state.adapted_v, L_v of rendering.md section 10), and the key is
//    KEY * K(L_v) / K(L_P) for L_v below L_P and KEY at and above it, with
//    K(L) = 1.03 - 2 / (2 + log10(L + 1)) (Krawczyk, Myszkowski, and
//    Seidel, 2005). A dark scene is shown darker, as a person would see it;
//    a scene at or above L_P is exposed exactly as before.
//    A fixed exposure (params.fixed = 1) skips the adaptation: the exposure
//    is KEY * 2^stops / REFERENCE_LUMINANCE, the automatic exposure of a
//    scene whose log-average luminance is REFERENCE_LUMINANCE, shifted by
//    the fixed stops. The sums are still taken for the pixel count.
// 3. fs_tonemap: scales the float target by the exposure and applies the
//    filmic curve. The output target encodes sRGB.
//
// Luminance uses the Rec. 709 weights on the three bands (red = band 0).
// The photopic luminance of a pixel, candela per square meter, is
// LUMENS_PER_WATT times the sum over the bands of the band radiance times
// the mean of the CIE photopic luminosity function over the band
// (PHOTOPIC_BAND_MEANS in render::gpu, which holds the same values).
// Every reduction runs in a fixed order, so the same image always gives
// the same exposure on one device.

const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// W m^-2 sr^-1. Far below anything visible; above thermal glow at room
// temperature in the visible bands. Also the floor below which matter is
// no light (MIN_LIGHT_RADIANCE in light.rs): keep the two equal.
const MIN_LUMINANCE: f32 = 1.0e-12;
// Middle grey: the log-average luminance maps here before the bias.
const KEY: f32 = 0.18;
// W m^-2 sr^-1. The reference scene of a fixed exposure (render::gpu).
const REFERENCE_LUMINANCE: f32 = 1.0;
// Mean of the CIE 1924 photopic luminosity function over each band
// (render::gpu::PHOTOPIC_BAND_MEANS).
const PHOTOPIC: vec3<f32> = vec3<f32>(0.1866761, 0.807495, 0.0737528);
// Lumens per watt at the peak of the photopic luminosity function.
const LUMENS_PER_WATT: f32 = 683.0;
// cd m^-2. Above this the key is KEY (render::gpu::PHOTOPIC_LUMINANCE).
const L_P: f32 = 5.0;

struct State {
    // Adapted luminance, W m^-2 sr^-1; 0 until the first lit frame.
    adapted: f32,
    // Multiplier applied before the tone curve.
    exposure: f32,
    // Lit pixels counted this frame (every second pixel each way).
    pixels: f32,
    // The pre-exposure this frame's target was written with.
    pre: f32,
    // Adapted photopic luminance, cd m^-2; 0 until the first lit frame.
    adapted_v: f32,
    // The key this frame was exposed with (KEY for a fixed exposure).
    key: f32,
    pad0: f32,
    pad1: f32,
};

// The first four values of State, as the tone curve reads them.
struct Applied {
    adapted: f32,
    exposure: f32,
    pixels: f32,
    pre: f32,
};

struct Params {
    // The bias, or the fixed exposure when fixed is 1, stops.
    stops: f32,
    alpha: f32,
    partial_count: u32,
    fixed: u32,
    // The pre-exposure the target was written with.
    pre: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state: State;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> applied: Applied;

var<workgroup> sums: array<f32, 256>;
var<workgroup> counts: array<f32, 256>;
var<workgroup> sums_v: array<f32, 256>;

// K(L) of rendering.md section 10.
fn k_of(l: f32) -> f32 {
    return 1.03 - 2.0 / (2.0 + log(l + 1.0) / log(10.0));
}

@compute @workgroup_size(16, 16)
fn cs_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let dims = textureDimensions(hdr);
    var s = 0.0;
    var c = 0.0;
    var sv = 0.0;
    let at = gid.xy * 2u;
    if at.x < dims.x && at.y < dims.y {
        let p = textureLoad(hdr, vec2<i32>(at), 0);
        let lum = dot(p.rgb, LUMA) / params.pre;
        if p.a > 0.0 && lum > MIN_LUMINANCE {
            s = log(lum);
            c = 1.0;
            sv = log(LUMENS_PER_WATT * dot(p.rgb, PHOTOPIC) / params.pre);
        }
    }
    sums[li] = s;
    counts[li] = c;
    sums_v[li] = sv;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if li < stride {
            sums[li] += sums[li + stride];
            counts[li] += counts[li + stride];
            sums_v[li] += sums_v[li + stride];
        }
        workgroupBarrier();
    }
    if li == 0u {
        partials[wid.x + wid.y * groups.x] = vec4<f32>(sums[0], counts[0], sums_v[0], 0.0);
    }
}

@compute @workgroup_size(64)
fn cs_adapt(@builtin(local_invocation_index) li: u32) {
    var s = 0.0;
    var c = 0.0;
    var sv = 0.0;
    for (var i = li; i < params.partial_count; i += 64u) {
        s += partials[i].x;
        c += partials[i].y;
        sv += partials[i].z;
    }
    sums[li] = s;
    counts[li] = c;
    sums_v[li] = sv;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if li < stride {
            sums[li] += sums[li + stride];
            counts[li] += counts[li + stride];
            sums_v[li] += sums_v[li + stride];
        }
        workgroupBarrier();
    }
    if li == 0u {
        var adapted = state.adapted;
        var adapted_v = state.adapted_v;
        let total = counts[0];
        if total > 0.0 {
            let mean_log = sums[0] / total;
            let mean_log_v = sums_v[0] / total;
            if adapted > 0.0 && params.alpha < 1.0 {
                adapted = exp(mix(log(adapted), mean_log, params.alpha));
            } else {
                adapted = exp(mean_log);
            }
            if adapted_v > 0.0 && params.alpha < 1.0 {
                adapted_v = exp(mix(log(adapted_v), mean_log_v, params.alpha));
            } else {
                adapted_v = exp(mean_log_v);
            }
        }
        state.adapted = adapted;
        state.adapted_v = adapted_v;
        // Without a lit pixel yet adapted_v is 0: the key of the darkest
        // scene, which no exposure below uses (adapted is 0 too).
        var key = KEY;
        if params.fixed == 0u && adapted_v < L_P {
            key = KEY * k_of(adapted_v) / k_of(L_P);
        }
        state.key = key;
        if params.fixed != 0u {
            state.exposure = KEY * exp2(params.stops) / REFERENCE_LUMINANCE;
        } else if adapted > 0.0 {
            state.exposure = key * exp2(params.stops) / adapted;
        } else {
            state.exposure = exp2(params.stops);
        }
        state.pixels = total;
        state.pre = params.pre;
    }
}

// The filmic curve: the rational fit of the ACES reference rendering
// transform by Krzysztof Narkowicz (2015),
//   f(x) = x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14),
// clamped to [0, 1]. It has a toe that deepens shadows slightly, is nearly
// linear through the mid tones (f(0.18) is about 0.27), and rolls off
// highlights so f(1) is about 0.80 and f(4) about 0.97, approaching 1.
fn filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // One triangle covering the target.
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_tonemap(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = textureLoad(hdr, vec2<i32>(pos.xy), 0);
    return vec4<f32>(filmic(p.rgb * (applied.exposure / applied.pre)), 1.0);
}
