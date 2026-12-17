//! The gas pass: gas tiles drawn (`rendering.md` section 9 items 1, 2, and
//! 3; `shaders/gas.wgsl` with `shaders/shade.wgsl`).
//!
//! # Order
//!
//! After the surface pass (surfaces and sheets, which write the depth the
//! gas's lines end at), the volume pass, and the far sprites, and before
//! the view from inside a sheet and exposure. Every frame with shown gas
//! ([`crate::render::scene::GasDraw`]) is drawn in turn from the farthest:
//!
//! 1. its light grid (`cs_light_grid`), only when it is not up to date
//!    ([`GridKey`]): `T_l V` per light at `32 x 32` places per face and 24
//!    heights, an `Rgba16Float` 3D texture of `32 L x 32 x 144` texels for
//!    `L` lights in use (8 bytes a texel: 288 KiB per light);
//! 2. the march (`fs_gas`) over the whole picture into two `Rgba16Float`
//!    targets of the picture's size: the gas's own radiance and the share
//!    `T_v` of what is behind that crosses it;
//! 3. the radiance target multiplied by the share, then the gas's
//!    radiance added (two full-screen draws with blending), so what is
//!    behind the gas (surfaces, sheets, volumes, the far sprites, and the
//!    gas of frames farther away) is dimmed and the gas's light added.
//!
//! A frame without gas draws nothing here and costs nothing: no pass is
//! begun and nothing is made.
//!
//! # The light grid
//!
//! Marching toward every light from every step of every pixel is too slow,
//! so the light let through to a point is read from a grid made per frame
//! and light. It is made again when the gas changes, the lights in use or
//! the frames tested change, or a light has turned by more than 1/512 rad
//! as seen from the frame (`rendering.md` section 4), measured on the
//! directions [`crate::blockers::FrameShade`] gives.

use super::scene::{GasDraw, Scene};
use crate::blockers::FrameShade;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Places per face edge of the light grid (`GRID_SIDE` in
/// `shaders/gas.wgsl`).
pub const GRID_SIDE: u32 = 32;
/// Heights of the light grid (`GRID_HEIGHTS` in `shaders/gas.wgsl`).
pub const GRID_HEIGHTS: u32 = 24;
/// The turn of a light, radians, as seen from the frame, after which its
/// grid is made again (`rendering.md` section 4).
pub const GRID_TURN: f64 = 1.0 / 512.0;
/// The format of the gas pass's targets and grid.
const GAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// No blocker is the frame's own (`NO_BLOCKER` in `shaders/gas.wgsl`).
const NO_BLOCKER: u32 = 255;

/// The uniforms of one frame's gas (`GasGlobals` in `shaders/gas.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GasGlobalsGpu {
    origin: [f32; 4],
    ax: [f32; 4],
    ay: [f32; 4],
    az: [f32; 4],
    shape: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    lights: [[f32; 4]; 8],
    shade: [[u32; 4]; 2],
    counts: [u32; 4],
    size: [f32; 4],
}

/// What a frame's light grid was made for: made again when this differs
/// beyond [`GRID_TURN`] (module docs).
#[derive(Clone, Debug, PartialEq)]
struct GridKey {
    data: usize,
    lights: usize,
    low: f64,
    shade: FrameShade,
    blockers: Vec<u64>,
}

impl GridKey {
    /// True when a grid made for `self` still holds for `now`.
    fn holds(&self, now: &GridKey) -> bool {
        if self.data != now.data
            || self.lights != now.lights
            || self.low != now.low
            || self.blockers != now.blockers
            || self.shade.masks != now.shade.masks
        {
            return false;
        }
        let turned = |a: [f64; 3], b: [f64; 3]| {
            let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            c.clamp(-1.0, 1.0).acos() > GRID_TURN
        };
        for l in 0..self.lights.min(self.shade.own.len()) {
            if turned(self.shade.own[l], now.shade.own[l]) {
                return false;
            }
            let between = self.shade.between[l].iter().zip(&now.shade.between[l]);
            if between.into_iter().any(|(a, b)| (a - b).abs() > GRID_TURN) {
                return false;
            }
        }
        true
    }
}

/// What the pass keeps for one frame's gas.
struct FrameGas {
    data: wgpu::Buffer,
    data_of: usize,
    uniform: wgpu::Buffer,
    grid: Option<(wgpu::Texture, usize)>,
    grid_key: Option<GridKey>,
    last_drawn: u64,
}

/// The pipelines, the targets, and each frame's buffers of the gas pass
/// (module docs).
pub struct GasPass {
    grid_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::RenderPipeline,
    share_pipeline: wgpu::RenderPipeline,
    light_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    targets: Option<((u32, u32), wgpu::TextureView, wgpu::TextureView)>,
    frames: BTreeMap<u64, FrameGas>,
    frame: u64,
    /// Light grids made since the pass was built.
    pub grids_made: u64,
}

fn composite(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_gas"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: super::gpu::RADIANCE_FORMAT,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

impl GasPass {
    /// The pass's pipelines.
    pub fn new(device: &wgpu::Device) -> GasPass {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gas.wgsl"),
            source: wgpu::ShaderSource::Wgsl(super::gpu::GAS_WGSL.into()),
        });
        let grid_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gas light grid"),
            layout: None,
            module: &module,
            entry_point: Some("cs_light_grid"),
            compilation_options: Default::default(),
            cache: None,
        });
        let target = Some(wgpu::ColorTargetState {
            format: GAS_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let march_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gas march"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_gas"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_gas"),
                targets: &[target.clone(), target],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        // The target times the share (alpha kept), then plus the light.
        let times = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Src,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let plus = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let share_pipeline = composite(device, &module, "fs_composite_share", times);
        let light_pipeline = composite(device, &module, "fs_composite_light", plus);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gas grid"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        GasPass {
            grid_pipeline,
            march_pipeline,
            share_pipeline,
            light_pipeline,
            sampler,
            targets: None,
            frames: BTreeMap::new(),
            frame: 0,
            grids_made: 0,
        }
    }

    /// Bytes the pass holds on the GPU: the targets, each frame's packed
    /// gas, and its grid.
    pub fn bytes(&self) -> u64 {
        let targets = self
            .targets
            .as_ref()
            .map_or(0, |((w, h), _, _)| 2 * 8 * u64::from(*w) * u64::from(*h));
        let frames: u64 = (self.frames.values())
            .map(|f| f.data.size() + f.grid.as_ref().map_or(0, |(t, _)| grid_bytes(t)))
            .sum();
        targets + frames
    }

    fn targets(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
    ) -> (wgpu::TextureView, wgpu::TextureView) {
        if self.targets.as_ref().is_none_or(|(s, _, _)| *s != size) {
            let make = |label| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: GAS_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            self.targets = Some((size, make("gas light"), make("gas share")));
        }
        let (_, light, share) = self.targets.as_ref().expect("made above");
        (light.clone(), share.clone())
    }

    /// Draws the gas of `scene` (module docs) into `radiance`, the lines
    /// ending at `depth`. `globals` and `blockers` are the surface pass's
    /// uniforms and coarse matter, written for this frame; `size` is the
    /// picture's size and `pre` the pre-exposure. Returns the frames drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        radiance: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        pre: f32,
    ) -> usize {
        self.frame += 1;
        let frame = self.frame;
        if scene.gas.is_empty() {
            self.frames.clear();
            self.targets = None;
            return 0;
        }
        let (light_view, share_view) = self.targets(device, size);
        let light_count = scene.lights.len().min(crate::light::MAX_LIGHTS);
        let mut drawn = 0;
        for draw in &scene.gas {
            let id = draw.gas.frame_id;
            let data_of = Arc::as_ptr(&draw.gas) as usize;
            let held = self.frames.get(&id).is_some_and(|f| f.data_of == data_of);
            if !held {
                let data = upload(device, queue, &draw.gas.data);
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gas uniform"),
                    size: std::mem::size_of::<GasGlobalsGpu>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.frames.insert(
                    id,
                    FrameGas {
                        data,
                        data_of,
                        uniform,
                        grid: None,
                        grid_key: None,
                        last_drawn: frame,
                    },
                );
            }
            let own = (scene.shade.blockers.iter())
                .position(|b| b.matter.frame_id == id)
                .map_or(NO_BLOCKER, |n| n as u32);
            let shade = scene.shade.frames.get(&id).cloned().unwrap_or_default();
            let uniform = globals_for(scene, draw, &shade, own, light_count, size, pre);
            let f = self.frames.get_mut(&id).expect("inserted above");
            f.last_drawn = frame;
            queue.write_buffer(&f.uniform, 0, bytemuck::bytes_of(&uniform));
            let lights = light_count.max(1);
            if f.grid.as_ref().is_none_or(|(_, n)| *n != lights) {
                f.grid = Some((grid_texture(device, lights as u32), lights));
                f.grid_key = None;
            }
            let key = GridKey {
                data: data_of,
                lights: light_count,
                low: draw.low,
                shade,
                blockers: (scene.shade.blockers.iter())
                    .map(|b| b.matter.frame_id)
                    .collect(),
            };
            let grid = &f.grid.as_ref().expect("made above").0;
            let grid_view = grid.create_view(&wgpu::TextureViewDescriptor::default());
            let group0 = |layout: wgpu::BindGroupLayout| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas globals"),
                    layout: &layout,
                    entries: &[
                        buffer_entry(0, globals),
                        buffer_entry(1, &f.uniform),
                        buffer_entry(2, blockers),
                        buffer_entry(3, &f.data),
                    ],
                })
            };
            if !f.grid_key.as_ref().is_some_and(|k| k.holds(&key)) {
                let out = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas grid out"),
                    layout: &self.grid_pipeline.get_bind_group_layout(1),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&grid_view),
                    }],
                });
                let g0 = group0(self.grid_pipeline.get_bind_group_layout(0));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas light grid"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.grid_pipeline);
                pass.set_bind_group(0, &g0, &[]);
                pass.set_bind_group(1, &out, &[]);
                pass.dispatch_workgroups(
                    (GRID_SIDE * lights as u32).div_ceil(4),
                    GRID_SIDE.div_ceil(4),
                    (6 * GRID_HEIGHTS).div_ceil(4),
                );
                drop(pass);
                f.grid_key = Some(key);
                self.grids_made += 1;
            }
            let g0 = group0(self.march_pipeline.get_bind_group_layout(0));
            let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas march"),
                layout: &self.march_pipeline.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&grid_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                ],
            });
            {
                let attach = |view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gas march"),
                    color_attachments: &[attach(&light_view), attach(&share_view)],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.march_pipeline);
                pass.set_bind_group(0, &g0, &[]);
                pass.set_bind_group(1, &g1, &[]);
                pass.draw(0..3, 0..1);
            }
            let both = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas composite"),
                layout: &self.share_pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&share_view),
                }],
            });
            let light_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas composite light"),
                layout: &self.light_pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&light_view),
                }],
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gas composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: radiance,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.share_pipeline);
                pass.set_bind_group(0, &both, &[]);
                pass.draw(0..3, 0..1);
                pass.set_pipeline(&self.light_pipeline);
                pass.set_bind_group(0, &light_bind, &[]);
                pass.draw(0..3, 0..1);
            }
            drawn += 1;
        }
        self.frames.retain(|_, f| f.last_drawn == frame);
        drawn
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, words: &[u32]) -> wgpu::Buffer {
    let bytes = (words.len().max(4) * 4) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gas data"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(words));
    buffer
}

fn grid_texture(device: &wgpu::Device, lights: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas light grid"),
        size: wgpu::Extent3d {
            width: GRID_SIDE * lights,
            height: GRID_SIDE,
            depth_or_array_layers: 6 * GRID_HEIGHTS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn grid_bytes(t: &wgpu::Texture) -> u64 {
    let s = t.size();
    8 * u64::from(s.width) * u64::from(s.height) * u64::from(s.depth_or_array_layers)
}

fn globals_for(
    scene: &Scene,
    draw: &GasDraw,
    shade: &FrameShade,
    own: u32,
    light_count: usize,
    size: (u32, u32),
    pre: f32,
) -> GasGlobalsGpu {
    let g = &draw.gas;
    let col = |v: [f64; 3], w: f64| [v[0] as f32, v[1] as f32, v[2] as f32, w as f32];
    let r = draw.rotation;
    let ball = g.radius_xy.max(g.radius_z) + g.highest.max(0.0);
    let vr = scene.view_rotation;
    let tan_y = (0.5 * scene.fov_y).tan();
    let aspect = size.0 as f32 / size.1.max(1) as f32;
    let mut lights = [[0.0f32; 4]; 8];
    for (slot, l) in lights.iter_mut().zip(&draw.lights) {
        *slot = [l[0], l[1], l[2], 0.0];
    }
    let mut masks = [[0u32; 4]; 2];
    for (i, m) in shade.masks.iter().enumerate().take(8) {
        masks[i / 4][i % 4] = *m;
    }
    GasGlobalsGpu {
        origin: col(draw.origin, ball),
        ax: col(r[0], 0.0),
        ay: col(r[1], 0.0),
        az: col(r[2], 0.0),
        shape: [
            g.radius_xy as f32,
            g.radius_z as f32,
            g.highest as f32,
            draw.low.min(g.highest) as f32,
        ],
        forward: [-vr[0][2], -vr[1][2], -vr[2][2], scene.near],
        right: [vr[0][0], vr[1][0], vr[2][0], tan_y * aspect],
        up: [vr[0][1], vr[1][1], vr[2][1], tan_y],
        lights,
        shade: masks,
        counts: [light_count as u32, own, 0, 0],
        size: [size.0 as f32, size.1 as f32, pre, 0.0],
    }
}
