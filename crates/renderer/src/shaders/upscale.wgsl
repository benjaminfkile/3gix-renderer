// The picture drawn at a render scale below 1, stretched over the window
// (render::gpu, `Renderer::set_render_scale`): one triangle covering the
// target, sampling the smaller picture between its pixels.

struct UpscaleOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var between: sampler;

@vertex
fn vs_upscale(@builtin(vertex_index) vi: u32) -> UpscaleOut {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    var out: UpscaleOut;
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(0.5 * x + 0.5, 0.5 - 0.5 * y);
    return out;
}

@fragment
fn fs_upscale(in: UpscaleOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(picture, between, in.uv, 0.0);
}
