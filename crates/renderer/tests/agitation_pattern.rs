//! The agitation pattern on the GPU against its CPU reference
//! (`rendering.md` section 7 item 13, `renderer::agitation`), headless.
//!
//! `pattern` of `shaders/surface.wgsl` runs in a compute probe appended
//! to the shader's own text, with the uniforms the renderer sends
//! (`agitation::Bands`), at sample points relative to an anchor and at
//! several times; each value matches the `f32` path of the reference
//! (`agitation::at_anchor`) and the `f64` reference itself
//! (`agitation::height`) at the point's frame position. Every value is
//! made up.

use gx_core::overlay::Agitation;
use renderer::agitation::{self, Bands};
use wgpu::util::DeviceExt;

/// The probe: per sample the position relative to the anchor (w: the
/// finest band, as `i32`) and the packed agitation; out the pattern.
const PROBE: &str = r#"
struct Probe {
    rel: vec4<f32>,
    g: vec4<f32>,
};
@group(3) @binding(0) var<storage, read> probes: array<Probe>;
@group(3) @binding(1) var<storage, read_write> probe_out: array<f32>;

@compute @workgroup_size(64)
fn agit_probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.x;
    if n >= arrayLength(&probe_out) {
        return;
    }
    let p = probes[n];
    probe_out[n] = pattern(p.rel.xyz, p.g, i32(p.rel.w));
}
"#;

/// Floats in the `Rhythm` uniform before the bands: own 84, parent 28,
/// anchor, radii, agit.
const HEAD: usize = 84 + 28 + 12;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

fn gpu() -> Gpu {
    pollster::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .expect("a wgpu adapter");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("agitation probe"),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .expect("a device");
        let source = format!("{}\n{}", include_str!("../src/shaders/surface.wgsl"), PROBE);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface with probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("agitation probe"),
            layout: None,
            module: &module,
            entry_point: Some("agit_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        Gpu {
            device,
            queue,
            pipeline,
        }
    })
}

/// The pattern at each `(rel, packed agitation, j_min)` on the GPU.
fn run(g: &Gpu, bands: &Bands, samples: &[([f32; 3], [f32; 4], i32)]) -> Vec<f32> {
    let mut uniform = vec![0.0f32; HEAD];
    uniform[HEAD - 2] = 1.0;
    for v in bands.flat() {
        uniform.extend_from_slice(&v);
    }
    let probes: Vec<f32> = (samples.iter())
        .flat_map(|(r, p, j)| [r[0], r[1], r[2], *j as f32, p[0], p[1], p[2], p[3]])
        .collect();
    let d = &g.device;
    let ubuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("rhythm"),
        contents: bytemuck::cast_slice(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let pbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("probes"),
        contents: bytemuck::cast_slice(&probes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (samples.len() * 4) as u64;
    let obuf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b2 = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &g.pipeline.get_bind_group_layout(2),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }],
    });
    let b3 = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &g.pipeline.get_bind_group_layout(3),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: obuf.as_entire_binding(),
            },
        ],
    });
    let empty = |n: u32| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &g.pipeline.get_bind_group_layout(n),
            entries: &[],
        })
    };
    let (b0, b1) = (empty(0), empty(1));
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&g.pipeline);
        pass.set_bind_group(0, &b0, &[]);
        pass.set_bind_group(1, &b1, &[]);
        pass.set_bind_group(2, &b2, &[]);
        pass.set_bind_group(3, &b3, &[]);
        pass.dispatch_workgroups((samples.len() as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&obuf, 0, &read, 0, size);
    g.queue.submit([enc.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let out = bytemuck::cast_slice::<u8, f32>(&read.slice(..).get_mapped_range().unwrap()).to_vec();
    out
}

/// A made-up gravity, m/s^2.
const G: f64 = 5.9;

#[test]
fn the_shader_is_the_reference() {
    let g = gpu();
    let anchor = [2.7e6, -1.9e6, 3.3e5];
    let stats = [
        Agitation {
            height: 0.6,
            length: 7.0,
            direction: [0.6, 0.0, -0.8],
        },
        Agitation {
            height: 2.1,
            length: 55.0,
            direction: [0.0; 3],
        },
        Agitation {
            height: 0.03,
            length: 0.4,
            direction: [0.0, 0.28, 0.96],
        },
    ];
    for t in [0.0, 3.25, 4.1e5 + 0.5, 9.0e8 + 17.75] {
        let bands = Bands::new(anchor, t, G);
        let mut samples = Vec::new();
        for i in 0..96 {
            let s = &stats[i % 3];
            let rel = [
                (i as f32 - 40.0) * 1.37,
                (i % 9) as f32 * 3.1 - 11.0,
                (i % 5) as f32 * 0.77,
            ];
            let j = if i % 4 == 0 { 2 } else { -100 };
            samples.push((rel, agitation::pack(s), j));
        }
        let got = run(&g, &bands, &samples);
        for ((rel, packed, j), gpu) in samples.iter().zip(&got) {
            let s = agitation::unpack(*packed);
            let cpu = agitation::at_anchor(&bands, *rel, s.height, s.length, s.direction, *j);
            let p = core::array::from_fn(|k| anchor[k] + f64::from(rel[k]));
            let exact = agitation::height(p, t, &s, G, *j);
            let tol = 2e-3 * f64::from(s.height);
            assert!(
                (f64::from(*gpu) - f64::from(cpu)).abs() <= tol,
                "t {t} at {rel:?}: gpu {gpu}, cpu {cpu}"
            );
            assert!(
                (f64::from(*gpu) - exact).abs() <= tol,
                "t {t} at {rel:?}: gpu {gpu}, reference {exact}"
            );
        }
        assert!(
            got.iter().any(|v| v.abs() > 1e-3),
            "the pattern is not flat"
        );
    }
}
