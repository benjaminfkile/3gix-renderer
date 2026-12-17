//! Matter blocks light on the GPU (`rendering.md` section 9 items 3 and
//! 4), headless against the reference computation
//! (`renderer::reference::visibility`) on synthetic scenes built here:
//! a flat surface lit by one light, with a ball of cells or a body with a
//! hole between them. Every value is made up.
//!
//! Each scene is drawn twice, with and without the blockers: the ratio of
//! a pixel's radiance is the share `V` the GPU used there, whatever the
//! surface's reflectance, and is compared with the reference at the point
//! the pixel's center sees.

use gx_core::key::CellKey;
use gx_core::matter::{Sample, Samples, Section, State};
use gx_core::units::{Attenuation, Density, Kelvin, Meters, Ratio, Vec3};
use renderer::blockers::{choose, CoarseMatter, LitFrame, Placed, SceneShade};
use renderer::extract::{SurfaceMesh, SurfaceVertex};
use renderer::light::{PointLight, MAX_LIGHTS};
use renderer::reference::{self, Light, Quality, Scene as RefScene};
use renderer::render::headless::Headless;
use renderer::render::scene::{MeshMode, Scene, SurfaceDraw};
use std::sync::Arc;

/// The lit frame: a flat surface.
const FLAT: u64 = 3;
/// The frame between.
const NEAR: u64 = 5;
/// The light's frame.
const LIGHT_FRAME: u64 = 9;
/// Pixels a side.
const SIZE: u32 = 256;
/// Vertical field of view, radians.
const FOV: f32 = 1.4;
/// The surface lies this far in front of the camera, meters.
const DEPTH: f64 = 4.0e4;
/// The most a pixel's share may differ from the reference's where the
/// reference is neither 0 nor 1: 5 percent of the radiance the light
/// gives the point unhidden. (A bound relative to the hidden radiance
/// itself would be finer than the reference tells near the dark edge of
/// the band: one of its 256 points over the disc is 0.0039 of the light.)
const TOLERANCE: f64 = 0.05;

fn solid() -> Sample {
    Sample {
        density: Density::new(2.0e3),
        state: State::Solid,
        temperature: Kelvin::new(10.0),
        albedo: [Ratio::new(0.5); 3],
        roughness: Ratio::new(0.5),
        attenuation: Attenuation::new(0.0),
        radiating_temperature: Kelvin::new(10.0),
        occupancy: Ratio::new(1.0),
    }
}

/// A depth-0 cell of `frame`, `edge` meters across around the frame's
/// origin, `res` samples a side, solid where `filled` says so.
fn cell(frame: u64, edge: f64, res: u8, filled: impl Fn([f64; 3]) -> bool) -> Arc<Section> {
    let step = edge / f64::from(res);
    Arc::new(
        Section::new(
            CellKey::new(frame, 0, 0, 0, 0).unwrap(),
            Vec3::new(-0.5 * edge, -0.5 * edge, -0.5 * edge),
            Meters::new(edge),
            res,
            Samples::from_fn(res, |x, y, z| {
                let c = [x, y, z].map(|i| -0.5 * edge + (f64::from(i) + 0.5) * step);
                if filled(c) {
                    solid()
                } else {
                    Sample::VACUUM
                }
            }),
        )
        .unwrap(),
    )
}

/// A square `half` meters from its center each way in the frame's x-y
/// plane, facing +z.
fn square(half: f64) -> Arc<SurfaceMesh> {
    let vertex = SurfaceVertex {
        normal: [0.0, 0.0, 1.0],
        albedo: [0.5, 0.4, 0.3],
        roughness: 0.9,
        temperature: 0.0,
        state: 1,
        density: 1.0e3,
    };
    Arc::new(SurfaceMesh {
        key: CellKey::new(FLAT, 0, 0, 0, 0).unwrap(),
        origin: Vec3::zero(),
        positions: vec![
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        vertices: vec![vertex; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: [-half, -half, 0.0],
        bounds_max: [half, half, 0.0],
    })
}

/// The flat surface `DEPTH` in front of the camera, lit by a light at
/// `light` of disc radius `radius`, with `blockers` placed.
fn scene(light: [f64; 3], radius: f64, blockers: &[Placed]) -> Scene {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let l32 = light.map(|v| v as f32);
    let mut lights = [[0.0; 3]; MAX_LIGHTS];
    lights[0] = l32;
    let lit = LitFrame {
        frame_id: FLAT,
        center: [0.0, 0.0, -DEPTH],
        radius: 5.0e4,
        rotation: identity,
        lights: vec![light],
    };
    let shade: SceneShade = choose(blockers, &[lit], &[LIGHT_FRAME], &[radius]);
    Scene {
        light_shares: Default::default(),
        mesh_mode: MeshMode::Surfaces,
        markers: Vec::new(),
        lines: Vec::new(),
        surfaces: vec![SurfaceDraw {
            mesh: square(6.0e4),
            offset: [0.0, 0.0, -DEPTH as f32],
            rotation: identity.map(|c| c.map(|v| v as f32)),
            weight: 1.0,
            lights,
        }],
        tiles: Vec::new(),
        volumes: Vec::new(),
        sprites: Vec::new(),
        lights: vec![PointLight {
            frame_id: LIGHT_FRAME,
            position: l32,
            intensity: [3.0e14, 2.0e14, 1.0e14],
        }],
        view_rotation: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        near: 1.0,
        fov_y: FOV,
        inside: None,
        shade,
        gas: Vec::new(),
    }
}

/// The point of the surface the center of pixel `(i, j)` sees.
fn seen_at(i: u32, j: u32) -> [f64; 3] {
    let t = f64::from(0.5 * FOV).tan();
    let x = (f64::from(i) + 0.5) / f64::from(SIZE) * 2.0 - 1.0;
    let y = 1.0 - (f64::from(j) + 0.5) / f64::from(SIZE) * 2.0;
    [x * t * DEPTH, y * t * DEPTH, -DEPTH]
}

struct Compared {
    worst: f64,
    partial: usize,
    dark: usize,
    lit: usize,
}

/// Draws the scene with and without its blockers and compares each
/// sampled pixel's share with the reference.
fn compare(light: [f64; 3], radius: f64, blockers: &[Placed], pixels: &[(u32, u32)]) -> Compared {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let with = scene(light, radius, blockers);
    let without = scene(light, radius, &[]);
    // The pixel centers see the points `seen_at` gives.
    let (px, py) = with
        .project(seen_at(37, 201).map(|v| v as f32), SIZE, SIZE)
        .unwrap();
    assert!(
        (px - 37.5).abs() < 0.01 && (py - 201.5).abs() < 0.01,
        "{px} {py}"
    );
    gpu.render(&with, None).unwrap();
    let shaded = gpu.read_radiance().unwrap();
    gpu.render(&without, None).unwrap();
    let free = gpu.read_radiance().unwrap();
    let reference_scene = RefScene {
        blockers: with.shade.reference_blockers(),
        ..RefScene::default()
    };
    let light = Light {
        position: light,
        radius,
        intensity: [1.0; 3],
    };
    let mut out = Compared {
        worst: 0.0,
        partial: 0,
        dark: 0,
        lit: 0,
    };
    for &(i, j) in pixels {
        let p = seen_at(i, j);
        let want = reference::visibility(&reference_scene, p, &light, Quality::default());
        let (a, b) = (shaded.pixel(i, j), free.pixel(i, j));
        assert!(b[1] > 0.0, "the surface is lit without blockers at {i} {j}");
        if want == 0.0 {
            assert_eq!(&a[..3], &[0.0; 3], "dark at {i} {j}");
            out.dark += 1;
        } else if want == 1.0 {
            // The shader multiplies by exactly 1; the two frames' radiance
            // targets differ only by their pre-exposures (f16 steps).
            for band in 0..3 {
                let got = f64::from(a[band]) / f64::from(b[band]);
                assert!(
                    (got - 1.0).abs() <= 2.0e-3,
                    "drawn as before at {i} {j}: {got}"
                );
            }
            out.lit += 1;
        } else {
            for band in 0..3 {
                let got = f64::from(a[band]) / f64::from(b[band]);
                let off = (got - want).abs();
                out.worst = out.worst.max(off);
                let cpu = renderer::blockers::visibility(
                    &with.shade.blockers,
                    1,
                    p,
                    light.position,
                    radius,
                );
                assert!(
                    off <= TOLERANCE,
                    "{i} {j} band {band}: reference {want}, GPU {got}, the GPU's rule in f64 {cpu}"
                );
            }
            out.partial += 1;
        }
    }
    out
}

#[test]
fn the_farther_frame_shows_the_nearer_ones_shade_with_the_band_between() {
    // A ball of cells 6 km across between the surface and a light 4 km
    // across, 50 km from the light and 100 km from the surface.
    let ball = cell(NEAR, 1.6e4, 16, |c| {
        (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() < 6.0e3
    });
    let blockers = vec![Placed {
        matter: Arc::new(CoarseMatter::cell(NEAR, ball).unwrap()),
        origin: [0.0, 0.0, 6.0e4],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }];
    let light = [0.0, 0.0, 1.1e5];
    // Along a row from the middle of the shade out past its edge.
    let pixels: Vec<(u32, u32)> = (128..SIZE).step_by(2).map(|i| (i, 131)).collect();
    let c = compare(light, 4.0e3, &blockers, &pixels);
    eprintln!(
        "two frames in line: {} dark, {} partly lit (largest difference {}), {} lit",
        c.dark, c.partial, c.worst, c.lit
    );
    assert!(c.dark > 0 && c.partial >= 5 && c.lit > 0);
}

#[test]
fn light_passes_the_hole_of_a_body() {
    // A ring whose hole is wider than the light's disc as the surface sees
    // it.
    let (major, minor) = (1.2e4, 4.0e3);
    let ring = cell(NEAR, 4.0e4, 32, |c| {
        let rho = (c[0] * c[0] + c[1] * c[1]).sqrt();
        (rho - major).powi(2) + c[2] * c[2] < minor * minor
    });
    let blockers = vec![Placed {
        matter: Arc::new(CoarseMatter::cell(NEAR, ring).unwrap()),
        origin: [0.0, 0.0, 2.0e4],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }];
    let light = [0.0, 0.0, 1.0e7];
    let pixels: Vec<(u32, u32)> = (128..SIZE).step_by(2).map(|i| (i, 129)).collect();
    let c = compare(light, 1.0e5, &blockers, &pixels);
    eprintln!(
        "a body with a hole: {} dark, {} partly lit (largest difference {}), {} lit",
        c.dark, c.partial, c.worst, c.lit
    );
    // Behind the hole the light is seen whole; behind the ring not at all.
    assert!(c.dark > 0 && c.lit > 0);
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    gpu.render(&scene(light, 1.0e5, &blockers), None).unwrap();
    let middle = gpu.read_radiance().unwrap().pixel(128, 128);
    assert!(middle[1] > 0.0);
}

#[test]
fn a_frame_alone_draws_as_before_where_nothing_hides_its_points() {
    // The frame's own matter (a slab under the surface, its level set at
    // the surface) is a candidate for its own points, and hides nothing
    // from a light high above.
    let slab = cell(FLAT, 2.0e5, 16, |c| c[2] < -2.0e4);
    let blockers = vec![Placed {
        matter: Arc::new(CoarseMatter::cell(FLAT, slab).unwrap()),
        origin: [0.0, 0.0, -DEPTH + 1.75e4],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }];
    let shade = scene([0.0, 0.0, 1.0e6], 1.0e4, &blockers).shade;
    assert_eq!(shade.frames[&FLAT].masks[0], 1, "its own matter is tested");
    let pixels: Vec<(u32, u32)> = (0..SIZE)
        .step_by(16)
        .flat_map(|i| (0..SIZE).step_by(16).map(move |j| (i, j)))
        .collect();
    let c = compare([0.0, 0.0, 1.0e6], 1.0e4, &blockers, &pixels);
    assert_eq!(c.lit, pixels.len(), "every point drawn as before");
}

/// The GPU time a surface view pays for its frame's own coarse matter
/// (`render::gpu_timer`): the flat surface filling the picture, its own
/// matter tested for every pixel, against the same view without it.
/// Printed, not bounded: the device here is whatever adapter the test
/// finds.
#[test]
fn the_gpu_time_of_the_own_matter_is_measured() {
    let slab = cell(FLAT, 2.0e5, 32, |c| c[2] < -2.0e4);
    let blockers = [Placed {
        matter: Arc::new(CoarseMatter::cell(FLAT, slab).unwrap()),
        origin: [0.0, 0.0, -DEPTH + 1.75e4],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }];
    let light = [3.0e5, 0.0, 2.0e5];
    let mut times = Vec::new();
    for b in [&blockers[..], &[]] {
        let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
        let s = scene(light, 1.0e4, b);
        for _ in 0..12 {
            gpu.render(&s, None).unwrap();
        }
        times.push(gpu.frame_times());
    }
    eprintln!(
        "{SIZE}x{SIZE}, GPU p95 with its own matter {:?} ms, without {:?} ms (timed: {})",
        times[0].gpu_p95_ms, times[1].gpu_p95_ms, times[0].gpu_timed
    );
}
