//! Headless rendering: an offscreen RGBA8 texture, read back to memory and
//! written as PNG.
//!
//! Used by `--headless`, `--screenshot`, and the integration tests. It runs
//! on any wgpu adapter, including a software Vulkan driver, and needs no
//! window or display. `WGPU_BACKEND` and the other wgpu environment
//! variables select the adapter as usual.

use super::gpu::{
    describe_adapter, pick_adapter, wanted_features, Exposure, ExposureState, FrameStats, Renderer,
};
use super::scene::Scene;
use anyhow::{anyhow, Context, Result};
use std::path::Path;

/// Format of the offscreen target: 8-bit RGBA in sRGB encoding.
pub const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// An image read back from the GPU: tightly packed RGBA8 rows, top row
/// first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

impl Image {
    /// The RGBA value of one pixel.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Writes the image as an 8-bit RGBA PNG.
    pub fn write_png(&self, path: &Path) -> Result<()> {
        let file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgba)?;
        writer.finish()?;
        Ok(())
    }
}

/// The float radiance target read back: W m^-2 sr^-1 per band in red,
/// green, blue, and the coverage in alpha, top row first.
#[derive(Clone, Debug, PartialEq)]
pub struct RadianceImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height` texels.
    pub texels: Vec<[f32; 4]>,
}

impl RadianceImage {
    /// The texel of one pixel.
    pub fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        self.texels[(y * self.width + x) as usize]
    }
}

/// A device, a renderer, and an offscreen texture to render into.
pub struct Headless {
    device: wgpu::Device,
    queue: wgpu::Queue,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    renderer: Renderer,
    width: u32,
    height: u32,
    adapter_name: String,
}

impl Headless {
    /// Opens the adapter [`pick_adapter`] chooses (software drivers
    /// included, so this works without a GPU) and creates an offscreen
    /// target of the given size.
    pub fn new(width: u32, height: u32, adapter: Option<&str>) -> Result<Headless> {
        pollster::block_on(Headless::new_async(width, height, adapter))
    }

    async fn new_async(width: u32, height: u32, wanted: Option<&str>) -> Result<Headless> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pick_adapter(&instance, None, wanted)
            .await
            .context("choosing the graphics adapter")?;
        let adapter_name = describe_adapter(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("headless"),
                required_features: wanted_features(&adapter),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .context("opening the graphics device")?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HEADLESS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let renderer = Renderer::new(&device, &queue, HEADLESS_FORMAT, width, height);
        Ok(Headless {
            device,
            queue,
            texture,
            view,
            renderer,
            width,
            height,
            adapter_name,
        })
    }

    /// The name of the adapter in use, for logs.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Renders one frame with the exposure jumping straight to the frame's
    /// luminance and no bias, and reads it back. The same scene always
    /// gives the same image.
    pub fn render(&mut self, scene: &Scene, overlay: Option<&str>) -> Result<Image> {
        self.render_with(scene, overlay, Exposure::default())
    }

    /// Renders one frame with the given exposure and reads it back.
    pub fn render_with(
        &mut self,
        scene: &Scene,
        overlay: Option<&str>,
        exposure: Exposure,
    ) -> Result<Image> {
        if exposure.adapt_seconds.is_none() {
            // One exact frame, the same every time: the radiance target is
            // written pre-exposed (render::gpu), so render once from a
            // fixed pre-exposure to learn this scene's exposure, then again
            // with it.
            self.renderer.reset_pre_exposure();
        }
        self.renderer.render(&self.view, scene, overlay, exposure);
        if exposure.adapt_seconds.is_none() {
            self.renderer.settle_pre_exposure();
            self.renderer.render(&self.view, scene, overlay, exposure);
        }
        self.read_back()
    }

    /// Sets the render scale
    /// ([`crate::render::gpu::Renderer::set_render_scale`]).
    pub fn set_render_scale(&mut self, scale: f64) {
        self.renderer.set_render_scale(scale);
    }

    /// For the tests: whether a surface under gas takes the lights' light
    /// and the gas's own light
    /// ([`crate::render::gpu::Renderer::set_surface_gas_terms`]).
    pub fn set_surface_gas_terms(&mut self, light: bool, gas: bool) {
        self.renderer.set_surface_gas_terms(light, gas);
    }

    /// For the tests: how many pixels the gas pass's last frame marched
    /// along their own lines (module docs of `render::gas_pass`, "The
    /// lattice"); 0 when it drew none.
    pub fn read_marched_pixels(&self) -> Result<u32> {
        let Some(list) = self.renderer.gas_marching_list() else {
            return Ok(0);
        };
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback of the marched pixels"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback of the marched pixels"),
            });
        encoder.copy_buffer_to_buffer(list, 0, &buffer, 0, 16);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for the GPU: {e}"))?;
        rx.recv()
            .context("readback callback dropped")?
            .map_err(|e| anyhow!("mapping the readback buffer: {e}"))?;
        let n = {
            let data = buffer
                .get_mapped_range(..)
                .map_err(|e| anyhow!("reading the readback buffer: {e:?}"))?;
            u32::from_le_bytes([data[0], data[1], data[2], data[3]])
        };
        buffer.unmap();
        Ok(n)
    }

    /// For a measurement only: the gas pass's lattice cell times `scale`
    /// ([`crate::render::gpu::Renderer::set_lattice_scale`]).
    pub fn set_lattice_scale(&mut self, scale: f64) {
        self.renderer.set_lattice_scale(scale);
    }

    /// For the tests: frame `frame`'s table of light scattered more than
    /// once as the GPU made it, `M` per band at each value in the order of
    /// `crate::multiple::Table::index`; `None` until it is complete.
    pub fn read_more_table(&self, frame: u64) -> Result<Option<Vec<[f32; 3]>>> {
        use crate::render::gas_pass::{MT_AROUND, MT_COS, MT_HEIGHTS, MT_PLACES};
        let Some(texture) = self.renderer.more_table(frame) else {
            return Ok(None);
        };
        let size = texture.size();
        let row = 8 * size.width;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback of the table of M"),
            size: u64::from(row * size.height * size.depth_or_array_layers),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback of the table of M"),
            });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for the GPU: {e}"))?;
        rx.recv()
            .context("readback callback dropped")?
            .map_err(|e| anyhow!("mapping the readback buffer: {e}"))?;
        let texel = |b: &[u8], i: usize| -> [f32; 3] {
            core::array::from_fn(|k| {
                f16_to_f32(u16::from_le_bytes([b[8 * i + 2 * k], b[8 * i + 2 * k + 1]]))
            })
        };
        let mut out = Vec::new();
        {
            let data = buffer
                .get_mapped_range(..)
                .map_err(|e| anyhow!("reading the readback buffer: {e:?}"))?;
            let (w, h) = (size.width as usize, size.height as usize);
            let places = 6 * (MT_PLACES * MT_PLACES) as usize;
            for place in 0..places {
                for a in 0..MT_AROUND as usize {
                    for k in 0..MT_HEIGHTS as usize {
                        for c in 0..MT_COS as usize {
                            let x = a * MT_COS as usize + c;
                            out.push(texel(&data, (place * h + k) * w + x));
                        }
                    }
                }
            }
        }
        buffer.unmap();
        Ok(Some(out))
    }

    /// For the tests: whether light scattered more than once is drawn
    /// ([`crate::render::gpu::Renderer::set_more`]).
    pub fn set_more(&mut self, on: bool) {
        self.renderer.set_more(on);
    }

    /// For the tests: whether the gas itself is drawn
    /// ([`crate::render::gpu::Renderer::set_gas_drawn`]).
    pub fn set_gas_drawn(&mut self, drawn: bool) {
        self.renderer.set_gas_drawn(drawn);
    }

    /// What the last frame drew.
    pub fn stats(&self) -> FrameStats {
        self.renderer.stats()
    }

    /// The longest GPU time of the latest frames, milliseconds
    /// ([`crate::render::gpu::Renderer::gpu_worst_ms`]).
    pub fn gpu_worst_ms(&self) -> Option<f64> {
        self.renderer.gpu_worst_ms()
    }

    /// True while the gas pass is making a light grid again over several
    /// frames ([`crate::render::gpu::Renderer::gas_pending`]).
    pub fn gas_pending(&self) -> bool {
        self.renderer.gas_pending()
    }

    /// The GPU time of every frame drawn since the last
    /// [`Headless::time_frames`] (or since the start), after waiting for
    /// them ([`crate::render::gpu::Renderer::gpu_report`]).
    pub fn gpu_report(&mut self) -> crate::render::gpu_timer::GpuReport {
        self.renderer.finish_gpu_times();
        self.renderer.gpu_report()
    }

    /// Draws `scene` `frames` times as the frame loop would (the exposure
    /// as given, no readback of the picture) and returns their GPU time
    /// ([`crate::render::gpu::Renderer::gpu_report`]), the times recorded
    /// before forgotten.
    pub fn time_frames(
        &mut self,
        scene: &Scene,
        exposure: Exposure,
        frames: u32,
    ) -> crate::render::gpu_timer::GpuReport {
        self.renderer.reset_gpu_times();
        for _ in 0..frames {
            self.renderer.render(&self.view, scene, None, exposure);
            // Wait for this frame's readback: with every readback buffer
            // in flight the next frame would not be timed.
            self.renderer.finish_gpu_times();
        }
        self.renderer.gpu_report()
    }

    /// How long the latest frames took on the GPU and to record.
    pub fn frame_times(&self) -> crate::render::gpu::FrameTimes {
        self.renderer.frame_times()
    }

    /// Whether the device blends into the float radiance target: always,
    /// it is half float.
    pub fn float_blending(&self) -> bool {
        true
    }

    /// The exposure state of the last frame: waits for its readback.
    /// The next frame is then pre-exposed with this frame's exposure.
    pub fn exposure_state(&mut self) -> Option<ExposureState> {
        self.renderer.settle_pre_exposure();
        self.renderer.exposure_state()
    }

    /// Reads back the float radiance target of the last frame: radiance
    /// before exposure and the tone curve (the pre-exposure divided out;
    /// alpha as written).
    pub fn read_radiance(&self) -> Result<RadianceImage> {
        let bytes = self.copy_out(self.renderer.radiance_texture(), 8)?;
        let pre = self.renderer.pre_exposure();
        Ok(RadianceImage {
            width: self.width,
            height: self.height,
            texels: bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|t| {
                    core::array::from_fn(|i| {
                        let v = f16_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]));
                        if i < 3 {
                            v / pre
                        } else {
                            v
                        }
                    })
                })
                .collect(),
        })
    }

    fn read_back(&self) -> Result<Image> {
        let rgba = self.copy_out(&self.texture, 4)?;
        Ok(Image {
            width: self.width,
            height: self.height,
            rgba,
        })
    }

    /// Copies a texture of the target size with `texel_bytes` per texel to
    /// memory, tightly packed rows, top row first.
    fn copy_out(&self, texture: &wgpu::Texture, texel_bytes: u32) -> Result<Vec<u8>> {
        let unpadded = self.width * texel_bytes;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(padded) * u64::from(self.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("waiting for the GPU: {e}"))?;
        rx.recv()
            .context("readback callback dropped")?
            .map_err(|e| anyhow!("mapping the readback buffer: {e}"))?;
        let mut rgba = Vec::with_capacity((unpadded * self.height) as usize);
        {
            let data = buffer
                .get_mapped_range(..)
                .map_err(|e| anyhow!("reading the readback buffer: {e:?}"))?;
            for row in data.chunks(padded as usize) {
                rgba.extend_from_slice(&row[..unpadded as usize]);
            }
        }
        buffer.unmap();
        Ok(rgba)
    }
}

/// An IEEE half float as `f32`.
fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f32::from(h & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}
