//! The shares of the lights a frame's cells scatter: `V T` per light at
//! the sample centers of the frame's depth-0 cell (`rendering.md` section 9
//! items 1 and 3 for gas in cells, `crate::volume` "Light scattered
//! once"; `shaders/volume_light.wgsl` with `shaders/shade.wgsl`).
//!
//! # The texture
//!
//! Per frame with drawn volumes and a depth-0 cell holding gas or plasma
//! ([`crate::render::scene::LightCell`]), one `Rgba16Float` 3D texture of
//! `n x n x 2n` texels for a depth-0 cell of `n` samples per axis: lights
//! 0 to 3 in the four channels of layers `0 .. n`, lights 4 to 7 in layers
//! `n .. 2n` (8 bytes a texel: 4 MiB for `n = 64`, 64 KiB for `n = 16`).
//! The volume pass reads it nearest, with `textureLoad`, at every step of
//! every cell of the frame.
//!
//! # When it is made
//!
//! By the compute pass `cs_light_shares`, in the frame's command buffer
//! before the volume pass, so nothing of it runs on the frame thread
//! beyond recording one dispatch. It is made only when it is not up to date
//! ([`ShareKey::holds`]): the depth-0 cell (its allocation) changed, the
//! number of lights changed, the blockers placed or tested changed, or a
//! light has turned, as seen from the depth-0 cell's center in the frame's
//! axes, by more than
//! [`super::gas_pass::GRID_TURN`] (1/512 rad), or the angle between it and
//! a blocker tested has changed by more. The rule is the gas pass's light
//! grid's. A frame not drawn for [`IDLE_FRAMES`] frames lets its texture
//! go.
//!
//! A frame without lights, or without a depth-0 cell holding gas, binds
//! one shared empty texture with 0 lights, and its cells draw exactly as
//! without this pass.

use super::gpu_timer::{GpuTimer, Scope};
use super::scene::{Scene, VolumeDraw};
use crate::blockers::FrameShade;
use crate::light::MAX_LIGHTS;
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;

/// Frames a frame's shares are kept while it is not drawn.
pub const IDLE_FRAMES: u64 = 120;

/// The share pass's shader: `shaders/volume_light.wgsl` with
/// `shaders/shade.wgsl` after it.
const SHADER: &str = concat!(
    include_str!("../shaders/volume_light.wgsl"),
    "\n",
    include_str!("../shaders/shade.wgsl")
);

/// The lights of a frame and where its shares are, as `FrameLights` in
/// `shaders/volume.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FrameLightsGpu {
    counts: [u32; 4],
    params: [f32; 4],
    positions: [[f32; 4]; MAX_LIGHTS],
    intensities: [[f32; 4]; MAX_LIGHTS],
}

/// One share computation, as `ShareJob` in `shaders/volume_light.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ShareJobGpu {
    origin: [f32; 4],
    columns: [[f32; 4]; 3],
    box_min: [f32; 4],
    box_max: [f32; 4],
    lights: [[f32; 4]; MAX_LIGHTS],
    masks: [[u32; 4]; 2],
    counts: [u32; 4],
}

/// What a frame's shares were made for (module docs, "When it is made").
#[derive(Clone, Debug, PartialEq)]
pub struct ShareKey {
    /// The depth-0 cell's gas, by allocation.
    pub cell: usize,
    /// Lights in use.
    pub lights: usize,
    /// What the frame's points test.
    pub shade: FrameShade,
    /// Per light, the unit direction from the depth-0 cell's center to
    /// the light, frame axes.
    pub own: [[f64; 3]; MAX_LIGHTS],
    /// The frames placed as blockers, in slot order.
    pub blockers: Vec<u64>,
}

impl ShareKey {
    /// True when shares made for `self` still hold for `now`.
    pub fn holds(&self, now: &ShareKey) -> bool {
        if self.cell != now.cell
            || self.lights != now.lights
            || self.blockers != now.blockers
            || self.shade.masks != now.shade.masks
        {
            return false;
        }
        let turned = |a: [f64; 3], b: [f64; 3]| {
            let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            c.clamp(-1.0, 1.0).acos() > super::gas_pass::GRID_TURN
        };
        for l in 0..self.lights.min(MAX_LIGHTS) {
            if turned(self.own[l], now.own[l]) {
                return false;
            }
            let between = self.shade.between[l].iter().zip(&now.shade.between[l]);
            if between
                .into_iter()
                .any(|(a, b)| (a - b).abs() > super::gas_pass::GRID_TURN)
            {
                return false;
            }
        }
        true
    }
}

/// Per light of `draw`'s frame, the unit direction from its depth-0 cell's
/// center to the light, frame axes (0 for lights past `lights`).
fn directions(draw: &VolumeDraw, lights: usize) -> [[f64; 3]; MAX_LIGHTS] {
    let mut out = [[0.0; 3]; MAX_LIGHTS];
    let Some(cell) = draw.light_cell.as_ref() else {
        return out;
    };
    let r = draw.rotation.map(|c| c.map(f64::from));
    let half = 0.5 * cell.grid.edge;
    let center: [f64; 3] =
        core::array::from_fn(|k| f64::from(cell.offset[k]) + half * (r[0][k] + r[1][k] + r[2][k]));
    for (l, slot) in out.iter_mut().enumerate().take(lights) {
        let to: [f64; 3] = core::array::from_fn(|k| f64::from(draw.lights[l][k]) - center[k]);
        let len = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
        if len > 0.0 {
            *slot = r.map(|a| (a[0] * to[0] + a[1] * to[1] + a[2] * to[2]) / len);
        }
    }
    out
}

/// One frame's shares on the GPU.
struct FrameShares {
    key: ShareKey,
    n: u32,
    texture: wgpu::Texture,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    last_drawn: u64,
}

/// The share pass and every frame's shares (module docs).
pub struct VolumeLightPass {
    pipeline: wgpu::ComputePipeline,
    compute_layout: wgpu::BindGroupLayout,
    /// The layout of the volume pass's group 2: the frame's lights and
    /// shares.
    pub frame_layout: wgpu::BindGroupLayout,
    empty: wgpu::BindGroup,
    frames: BTreeMap<u64, FrameShares>,
    /// The frame of the last [`VolumeLightPass::prepare`].
    current: u64,
    /// Share textures made since the pass was built.
    pub made: u64,
}

fn shares_texture(device: &wgpu::Device, n: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume light shares"),
        size: wgpu::Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: 2 * n,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage,
        view_formats: &[],
    })
}

fn frame_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    texture: &wgpu::Texture,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("volume frame lights"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    })
}

impl VolumeLightPass {
    /// The pipeline, the layouts, and the empty shares.
    pub fn new(device: &wgpu::Device) -> VolumeLightPass {
        let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture_3d =
            |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume frame lights"),
            entries: &[
                uniform(0, wgpu::ShaderStages::FRAGMENT),
                texture_3d(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume light shares"),
            entries: &[
                uniform(0, compute),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform(2, compute),
                texture_3d(3, compute),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume light shares"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("volume light shares"),
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("volume light shares"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_light_shares"),
            compilation_options: Default::default(),
            cache: None,
        });
        let empty_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("volume frame lights (none)"),
            contents: bytemuck::bytes_of(&FrameLightsGpu::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let empty_texture = shares_texture(device, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let empty = frame_bind(device, &frame_layout, &empty_uniform, &empty_texture);
        VolumeLightPass {
            pipeline,
            compute_layout,
            frame_layout,
            empty,
            frames: BTreeMap::new(),
            current: 0,
            made: 0,
        }
    }

    /// Bytes of the share textures held (`n x n x 2n` texels of 8 bytes
    /// each) and their frames' uniform buffers.
    pub fn bytes(&self) -> u64 {
        (self.frames.values())
            .map(|f| 8 * 2 * u64::from(f.n).pow(3) + f.uniform.size())
            .sum()
    }

    /// Brings every drawn frame's shares up to date (making them with a
    /// dispatch recorded into `encoder` where needed) and writes each
    /// frame's lights. `globals` and `blockers` are the surface pass's
    /// uniforms and coarse matter; `frame` counts the renderer's frames.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        frame: u64,
        timer: &GpuTimer,
    ) {
        self.current = frame;
        let lights = scene.lights.len().min(MAX_LIGHTS);
        let blocker_ids: Vec<u64> = (scene.shade.blockers.iter())
            .map(|b| b.matter.frame_id)
            .collect();
        let mut done: Vec<u64> = Vec::new();
        for draw in &scene.volumes {
            let frame_id = draw.grid.key.frame_id;
            let Some(cell) = draw.light_cell.as_ref() else {
                continue;
            };
            if lights == 0 || done.contains(&frame_id) {
                continue;
            }
            done.push(frame_id);
            let shade = scene
                .shade
                .frames
                .get(&frame_id)
                .cloned()
                .unwrap_or_default();
            let key = ShareKey {
                cell: std::sync::Arc::as_ptr(&cell.grid) as usize,
                lights,
                shade,
                own: directions(draw, lights),
                blockers: blocker_ids.clone(),
            };
            let n = u32::from(cell.grid.resolution);
            let stale = self
                .frames
                .get(&frame_id)
                .is_none_or(|f| f.n != n || !f.key.holds(&key));
            if stale {
                self.make(
                    device, queue, encoder, draw, &key, globals, blockers, frame, timer,
                );
            }
            let Some(f) = self.frames.get_mut(&frame_id) else {
                continue;
            };
            f.last_drawn = frame;
            let mut gpu = FrameLightsGpu::zeroed();
            gpu.counts = [lights as u32, n, 0, 0];
            gpu.params = [(cell.grid.edge / f64::from(n)) as f32, 0.0, 0.0, 0.0];
            let shares = scene.shares_of(frame_id);
            for (l, share) in shares.into_iter().enumerate().take(lights) {
                let p = draw.lights[l];
                let i = scene.lights[l].intensity.map(|v| v * share);
                gpu.positions[l] = [p[0], p[1], p[2], 0.0];
                gpu.intensities[l] = [i[0], i[1], i[2], 0.0];
            }
            queue.write_buffer(&f.uniform, 0, bytemuck::bytes_of(&gpu));
        }
        self.frames
            .retain(|_, f| frame.saturating_sub(f.last_drawn) <= IDLE_FRAMES);
    }

    /// Makes the shares of `draw`'s frame for `key`.
    #[allow(clippy::too_many_arguments)]
    fn make(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        draw: &VolumeDraw,
        key: &ShareKey,
        globals: &wgpu::Buffer,
        blockers: &wgpu::Buffer,
        frame: u64,
        timer: &GpuTimer,
    ) {
        let Some(cell) = draw.light_cell.as_ref() else {
            return;
        };
        let grid = &cell.grid;
        let n = u32::from(grid.resolution);
        let frame_id = draw.grid.key.frame_id;
        let (params, _) = grid.texels(|_| 0);
        let params = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("volume light cell"),
                    size: wgpu::Extent3d {
                        width: n,
                        height: n,
                        depth_or_array_layers: n,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&params),
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
        let o = [grid.origin.x, grid.origin.y, grid.origin.z];
        let local = |c: [f64; 3]| -> [f32; 3] { core::array::from_fn(|a| (c[a] - o[a]) as f32) };
        let (lo, hi) = (local(grid.bounds_min), local(grid.bounds_max));
        let r = draw.rotation;
        let mut job = ShareJobGpu::zeroed();
        job.origin = [
            cell.offset[0],
            cell.offset[1],
            cell.offset[2],
            (grid.edge / f64::from(n)) as f32,
        ];
        job.columns = [
            [r[0][0], r[0][1], r[0][2], 0.0],
            [r[1][0], r[1][1], r[1][2], 0.0],
            [r[2][0], r[2][1], r[2][2], 0.0],
        ];
        job.box_min = [lo[0], lo[1], lo[2], 0.0];
        job.box_max = [hi[0], hi[1], hi[2], n as f32];
        for l in 0..key.lights {
            let p = draw.lights[l];
            job.lights[l] = [p[0], p[1], p[2], 0.0];
            job.masks[l / 4][l % 4] = key.shade.masks[l];
        }
        job.counts = [key.lights as u32, 0, 0, 0];
        let job = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("volume light job"),
            contents: bytemuck::bytes_of(&job),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let reuse = self.frames.remove(&frame_id).filter(|f| f.n == n);
        let (texture, uniform) = match reuse {
            Some(f) => (f.texture, f.uniform),
            None => (
                shares_texture(
                    device,
                    n,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                ),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("volume frame lights"),
                    size: std::mem::size_of::<FrameLightsGpu>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            ),
        };
        let out = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume light shares"),
            layout: &self.compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: blockers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: job.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&params),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&out),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume light shares"),
                timestamp_writes: timer.scope_compute(Scope::VolumeLight),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            let groups = n.div_ceil(4);
            pass.dispatch_workgroups(groups, groups, groups);
        }
        let frame_bind = frame_bind(device, &self.frame_layout, &uniform, &texture);
        self.frames.insert(
            frame_id,
            FrameShares {
                key: key.clone(),
                n,
                texture,
                uniform,
                bind: frame_bind,
                last_drawn: frame,
            },
        );
        self.made += 1;
    }

    /// The volume pass's group 2 for the cells of `frame_id`: its lights and
    /// shares as the last [`VolumeLightPass::prepare`] left them, or the
    /// empty ones.
    pub fn bind_for(&self, frame_id: u64) -> &wgpu::BindGroup {
        (self.frames.get(&frame_id))
            .filter(|f| f.last_drawn == self.current)
            .map_or(&self.empty, |f| &f.bind)
    }
}
