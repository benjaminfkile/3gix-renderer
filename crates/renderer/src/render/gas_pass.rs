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
//! 2. the march (`cs_lattice`) on the lattice of the view ("The
//!    lattice" below) into two `Rgba16Float` 3D textures: per cell and
//!    slice, the gas's own radiance from the camera to the slice and the
//!    share `T_v` let through, and per cell the knots that place its
//!    slices along its line;
//! 3. what is behind the gas multiplied by the share, then the gas's
//!    radiance added (two full-screen draws with blending), each pixel
//!    reading the lattice at its own depth, so what is behind the gas
//!    (surfaces, sheets, volumes, the far sprites, and the gas of frames
//!    farther away) is dimmed and the gas's light added.
//!
//! A frame without gas draws nothing here and costs nothing: no pass is
//! begun and nothing is made.
//!
//! # The lattice
//!
//! The gas is marched on a lattice fixed to the camera ([`Lattice`]):
//! square cells of `cell` pixels across the picture, one line (column)
//! through each cell's center, and `steps + 1` slices along it. A column
//! runs from the camera, or where its line enters the ball around the
//! gas, to the farthest depth of the pixels that read the cell (the
//! pixels between its center and its neighbours'), or where the line
//! leaves the ball. [`COARSE`] samples of the extinction along the span
//! place 9 knots at equal shares of a weight: half the share of the light
//! each coarse segment could send to the camera (`T (1 - exp(-tau))`),
//! half spread evenly. The steps are equal in that weight, so they are
//! short where the gas is dense and seen, and long where it is thin or
//! hidden. Each step is integrated from samples at its two ends: the
//! extinction as an exponential between them (its log mean), the gas's
//! radiance per extinction as their mean.
//!
//! A pixel reads, in the four cells around it, the two slices around its
//! own depth (the surface pass's depth, or the far end of the gas): the
//! share let through falls exponentially between them and the light as
//! from even gas. Then bilinear between the cells' centers. Because the
//! depth is the pixel's own, an edge of a surface in front of gas stays
//! sharp at full resolution. A pixel whose line misses the ball reads
//! nothing; a column whose line misses it, or whose pixels' surfaces lie
//! in front of the gas, marches nothing.
//!
//! The rule of the lattice ([`Lattice::for_gas`]):
//!
//! 1. The finest change of the gas is its smallest stored height spacing
//!    `dh` ([`GasGpu::finest`]), seen at the nearest gas: `D` the
//!    distance from the camera to the ball around the gas, but no less
//!    than `sqrt(2 r dh)` (`r` the smaller radius), the distance at which
//!    a level line from inside the gas has risen by `dh`. It covers
//!    `p = dh / (D * 2 tan(fov_y / 2) / H)` pixels, and the cell may be
//!    half of that: `cell = clamp(floor(p / 2), 1, MAX_CELL)`.
//! 2. The step samples a frame may run are [`STEP_LIMIT`] at
//!    [`REFERENCE_PICTURE`], scaled by the picture's pixels (every
//!    picture spends the same per pixel). A column runs [`COARSE`] plus
//!    `steps + 1` samples. The cell is widened until every column fits
//!    [`MIN_STEPS`].
//! 3. The steps are what the limit then leaves per column, between
//!    [`MIN_STEPS`] and [`MAX_STEPS`].
//!
//! What the lattice does not resolve: the gas's radiance across the
//! picture is linear between cell centers, so a change narrower than two
//! cells (`2 cell` pixels) is smoothed. Where step 2 widens the cell
//! beyond step 1's, the gas's finest height spacing covers fewer than
//! four cells and the picture of that gas is not kept within the 5
//! percent of `rendering.md` section 5: the rim of a frame seen from
//! several radii away, where the gas is a few pixels thick, is the case
//! (the cost test and the module tests give the numbers).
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
use crate::gas::GasGpu;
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

/// Coarse extinction samples per column that place its steps
/// (`COARSE` in `shaders/gas.wgsl`).
pub const COARSE: u32 = 8;
/// The fewest steps of a column.
pub const MIN_STEPS: u32 = 8;
/// The most steps of a column.
pub const MAX_STEPS: u32 = 64;
/// The widest cell, pixels.
pub const MAX_CELL: u32 = 16;
/// The most step samples a frame at the reference picture
/// [`REFERENCE_PICTURE`]; other pictures scale it by their pixels, so
/// every picture spends the same per pixel.
pub const STEP_LIMIT: u64 = 4_000_000;
/// The picture [`STEP_LIMIT`] is given for, pixels.
pub const REFERENCE_PICTURE: (u32, u32) = (1280, 720);
/// Bytes of one cell's knots in the lattice's knot buffer.
const KNOT_BYTES: u64 = 48;

/// The lattice of the view a frame's gas is marched on (module docs, "The
/// lattice").
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Lattice {
    /// The width and height of a cell, pixels.
    pub cell: u32,
    /// The steps of a column (slices of the lattice besides slice 0).
    pub steps: u32,
    /// The cells across and down.
    pub cells: (u32, u32),
}

impl Lattice {
    /// The lattice for `gas` with its frame's center at `origin`
    /// (camera-relative, meters) in a picture of `size` pixels whose half
    /// vertical field has the tangent `tan_y`, by the rule of the module
    /// docs.
    pub fn for_gas(size: (u32, u32), tan_y: f64, gas: &GasGpu, origin: [f64; 3]) -> Lattice {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let pixel = 2.0 * tan_y / f64::from(h);
        let ball = gas.radius_xy.max(gas.radius_z) + gas.highest.max(0.0);
        let dist = (origin[0] * origin[0] + origin[1] * origin[1] + origin[2] * origin[2]).sqrt();
        let horizon = (2.0 * gas.radius_xy.min(gas.radius_z) * gas.finest.max(0.0)).sqrt();
        let nearest = (dist - ball).max(horizon);
        let mut cell = if gas.finest > 0.0 && nearest > 0.0 {
            let pixels = gas.finest / nearest / pixel;
            ((0.5 * pixels).floor() as u32).clamp(1, MAX_CELL)
        } else {
            MAX_CELL
        };
        let limit = STEP_LIMIT * u64::from(w) * u64::from(h)
            / (u64::from(REFERENCE_PICTURE.0) * u64::from(REFERENCE_PICTURE.1));
        let count = |c: u32| u64::from(w.div_ceil(c)) * u64::from(h.div_ceil(c));
        while count(cell) * u64::from(COARSE + MIN_STEPS + 1) > limit && cell < w.max(h) {
            cell += 1;
        }
        let steps = (limit / count(cell)).saturating_sub(u64::from(COARSE + 1));
        Lattice {
            cell,
            steps: (steps as u32).clamp(MIN_STEPS, MAX_STEPS),
            cells: (w.div_ceil(cell), h.div_ceil(cell)),
        }
    }

    /// The cells whose center line meets the ball around `draw`'s gas:
    /// the columns marched (the others store nothing but slice 0).
    pub fn cells_meeting(&self, scene: &Scene, draw: &GasDraw, size: (u32, u32)) -> u64 {
        let g = &draw.gas;
        let ball = g.radius_xy.max(g.radius_z) + g.highest.max(0.0);
        let vr = scene.view_rotation;
        let col = |c: usize| {
            [
                f64::from(vr[0][c]),
                f64::from(vr[1][c]),
                f64::from(vr[2][c]),
            ]
        };
        let (right, up, back) = (col(0), col(1), col(2));
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let tan_x = tan_y * f64::from(size.0) / f64::from(size.1.max(1));
        let o = draw.origin;
        let oo = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        let mut n = 0;
        for cy in 0..self.cells.1 {
            let y = 1.0 - (f64::from(cy) + 0.5) * f64::from(self.cell) / f64::from(size.1) * 2.0;
            for cx in 0..self.cells.0 {
                let x =
                    (f64::from(cx) + 0.5) * f64::from(self.cell) / f64::from(size.0) * 2.0 - 1.0;
                let r: [f64; 3] =
                    core::array::from_fn(|k| -back[k] + right[k] * x * tan_x + up[k] * y * tan_y);
                let rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                // The line t r / |r| against the ball around o.
                let b = (r[0] * o[0] + r[1] * o[1] + r[2] * o[2]) / rr.sqrt();
                let disc = b * b - (oo - ball * ball);
                if disc > 0.0 && b + disc.sqrt() > 0.0 {
                    n += 1;
                }
            }
        }
        n
    }
}

/// The count of a frame's gas work ([`GasPass::work`]), for the tests and
/// the cost report.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GasWork {
    /// The lattice's cell width, pixels.
    pub cell: u32,
    /// The steps of a column.
    pub steps: u32,
    /// The cells of the lattice.
    pub cells: u64,
    /// The columns marched, summed over the frames with gas.
    pub marched: u64,
    /// Step samples run: columns marched times ([`COARSE`] plus the steps
    /// plus one: a sample at each end of every step).
    pub step_samples: u64,
    /// Buffer and texture reads of one full step sample, counted from the
    /// shader's code ([`reads_per_sample`]).
    pub reads_per_sample: u32,
}

/// The buffer and texture reads of one step sample of `gas` with `lights`
/// lights, counted from `shaders/gas.wgsl`: the frame's own top (one
/// blocker header and four corners), per light its grid texel, and per
/// layer its face index, its 10 constants, its height count, the first and
/// last heights, the scan of up to its other heights, the two heights it
/// lies between, and the 8 corners of the two height grids. The layers are
/// read on face 0 (each face carries its own heights; the gas of a layer
/// is alike in count on every face it is packed on).
pub fn reads_per_sample(gas: &GasGpu, lights: usize) -> u32 {
    let mut reads = 5 + lights as u32;
    let n = gas.data.first().copied().unwrap_or(0) as usize;
    for l in 0..n {
        let Some(&at) = gas.data.get(1 + 6 * l) else {
            continue;
        };
        if at == 0 {
            continue;
        }
        let m = gas.data.get(at as usize).copied().unwrap_or(0);
        reads += 1 + 10 + 1 + 2 + m.saturating_sub(2) + 2 + 8;
    }
    reads
}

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
    lattice: [u32; 4],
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
    lattice_pipeline: wgpu::ComputePipeline,
    share_pipeline: wgpu::RenderPipeline,
    light_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    lattice: Option<LatticeTargets>,
    frames: BTreeMap<u64, FrameGas>,
    frame: u64,
    /// Light grids made since the pass was built.
    pub grids_made: u64,
    /// The count of the last frame's work ([`GasWork`]).
    pub work: GasWork,
}

/// The lattice's textures and knots, kept while its size holds.
struct LatticeTargets {
    lattice: Lattice,
    light: wgpu::Texture,
    share: wgpu::Texture,
    knots: wgpu::Buffer,
}

impl LatticeTargets {
    fn bytes(&self) -> u64 {
        grid_bytes(&self.light) + grid_bytes(&self.share) + self.knots.size()
    }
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
        let lattice_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gas lattice"),
            layout: None,
            module: &module,
            entry_point: Some("cs_lattice"),
            compilation_options: Default::default(),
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
            lattice_pipeline,
            share_pipeline,
            light_pipeline,
            sampler,
            lattice: None,
            frames: BTreeMap::new(),
            frame: 0,
            grids_made: 0,
            work: GasWork::default(),
        }
    }

    /// Bytes the pass holds on the GPU: the lattice, each frame's packed
    /// gas, and its grid.
    pub fn bytes(&self) -> u64 {
        let targets = self.lattice.as_ref().map_or(0, LatticeTargets::bytes);
        let frames: u64 = (self.frames.values())
            .map(|f| f.data.size() + f.grid.as_ref().map_or(0, |(t, _)| grid_bytes(t)))
            .sum();
        targets + frames
    }

    fn lattice(&mut self, device: &wgpu::Device, lattice: Lattice) -> &LatticeTargets {
        if self.lattice.as_ref().is_none_or(|t| t.lattice != lattice) {
            let make = |label| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: lattice.cells.0,
                        height: lattice.cells.1,
                        depth_or_array_layers: lattice.steps + 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: GAS_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            let knots = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gas lattice knots"),
                size: KNOT_BYTES * u64::from(lattice.cells.0) * u64::from(lattice.cells.1),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.lattice = Some(LatticeTargets {
                lattice,
                light: make("gas lattice light"),
                share: make("gas lattice share"),
                knots,
            });
        }
        self.lattice.as_ref().expect("made above")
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
        self.work = GasWork::default();
        if scene.gas.is_empty() {
            self.frames.clear();
            self.lattice = None;
            return 0;
        }
        let tan_y = f64::from((0.5 * scene.fov_y).tan());
        let lattice = (scene.gas.iter())
            .map(|d| Lattice::for_gas(size, tan_y, &d.gas, d.origin))
            .min_by_key(|l| l.cell)
            .expect("gas is not empty");
        let light_count = scene.lights.len().min(crate::light::MAX_LIGHTS);
        let targets = self.lattice(device, lattice);
        let light_view = (targets.light).create_view(&wgpu::TextureViewDescriptor::default());
        let share_view = (targets.share).create_view(&wgpu::TextureViewDescriptor::default());
        let knots = targets.knots.clone();
        self.work.cell = lattice.cell;
        self.work.steps = lattice.steps;
        self.work.cells = u64::from(lattice.cells.0) * u64::from(lattice.cells.1);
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
            let uniform = globals_for(scene, draw, &shade, own, light_count, size, pre, lattice);
            let marched = lattice.cells_meeting(scene, draw, size);
            self.work.marched += marched;
            self.work.step_samples += marched * u64::from(COARSE + lattice.steps + 1);
            self.work.reads_per_sample = self
                .work
                .reads_per_sample
                .max(reads_per_sample(&draw.gas, light_count));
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
            let g0 = group0(self.lattice_pipeline.get_bind_group_layout(0));
            let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gas lattice"),
                layout: &self.lattice_pipeline.get_bind_group_layout(1),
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
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&light_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&share_view),
                    },
                    buffer_entry(6, &knots),
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gas lattice"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.lattice_pipeline);
                pass.set_bind_group(0, &g0, &[]);
                pass.set_bind_group(1, &g1, &[]);
                pass.dispatch_workgroups(
                    lattice.cells.0.div_ceil(8),
                    lattice.cells.1.div_ceil(8),
                    1,
                );
            }
            let composite_group = |pipeline: &wgpu::RenderPipeline| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gas composite"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        buffer_entry(1, &f.uniform),
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&light_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&share_view),
                        },
                        buffer_entry(6, &knots),
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                    ],
                })
            };
            let both = composite_group(&self.share_pipeline);
            let light_bind = composite_group(&self.light_pipeline);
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

#[allow(clippy::too_many_arguments)]
fn globals_for(
    scene: &Scene,
    draw: &GasDraw,
    shade: &FrameShade,
    own: u32,
    light_count: usize,
    size: (u32, u32),
    pre: f32,
    lattice: Lattice,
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
        lattice: [
            lattice.cell,
            lattice.steps,
            lattice.cells.0,
            lattice.cells.1,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gas(radius: f64, highest: f64, finest: f64) -> GasGpu {
        GasGpu {
            frame_id: 1,
            radius_xy: radius,
            radius_z: 0.7 * radius,
            highest,
            finest,
            ..Default::default()
        }
    }

    /// At the reference picture the step samples stay inside the limit
    /// for gas of several sizes seen from inside and from far away, and
    /// the cell is never narrower than the gas's finest spacing allows.
    #[test]
    fn the_lattice_keeps_the_step_limit() {
        let size = REFERENCE_PICTURE;
        let tan_y = 0.45f64.tan();
        for (radius, highest, finest) in [
            (3.0e3, 50.0, 5.0),
            (4.0e5, 3.0e4, 2.5e3),
            (9.0e7, 2.0e6, 4.0e4),
        ] {
            let g = gas(radius, highest, finest);
            for away in [0.0, 1.5 * radius, 6.0 * radius, 60.0 * radius] {
                let l = Lattice::for_gas(size, tan_y, &g, [0.0, 0.0, -(radius + away)]);
                let cells = u64::from(l.cells.0) * u64::from(l.cells.1);
                assert!(
                    cells * u64::from(COARSE + l.steps + 1) <= STEP_LIMIT,
                    "{l:?}"
                );
                assert!((MIN_STEPS..=MAX_STEPS).contains(&l.steps));
                assert!((1..=MAX_CELL).contains(&l.cell));
            }
        }
    }

    /// The same gas seen from farther away gets cells no wider.
    #[test]
    fn farther_gas_gets_narrower_cells() {
        let g = gas(4.0e5, 3.0e4, 2.5e3);
        let tan_y = 0.45f64.tan();
        let mut last = u32::MAX;
        for away in [0.0, 1.0e5, 1.0e6, 1.0e7] {
            let l = Lattice::for_gas(
                REFERENCE_PICTURE,
                tan_y,
                &g,
                [4.0e5 + 3.0e4 + away, 0.0, 0.0],
            );
            assert!(l.cell <= last, "{l:?}");
            last = l.cell;
        }
    }
}
