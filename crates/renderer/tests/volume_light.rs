//! Gas in cells sends light on (`rendering.md` section 9 items 1 and 3,
//! `matter-format.md` 3.3, `crate::volume` "Light scattered once"): the
//! volume pass on the GPU against its CPU mirror
//! ([`VolumeGrid::march_lit`]) and against the closed form of single
//! scattering, on synthetic matter with made-up values.
//!
//! Every scene is one frame whose depth-0 cell is drawn, seen from the +z
//! axis looking along -z, with a light as a point of made-up intensity.

use gx_core::frames::FrameSystem;
use gx_core::key::CellKey;
use gx_core::matter::{Sample, Samples, Section, State};
use gx_core::registry::{Frame, FrameTree, Registry, ROOT_PARENT};
use gx_core::units::{Attenuation, Density, Kelvin, Kilograms, Meters, Quat, Ratio, Seconds, Vec3};
use renderer::camera::{look_rotation, Camera};
use renderer::light::PointLight;
use renderer::render::headless::{Headless, RadianceImage};
use renderer::render::scene::{add_matter, build_scene, Scene};
use renderer::volume::{scattering_phase, LightShares, MarchLight, VolumeGrid, VOLUME_STEPS};
use renderer::world::DrawList;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Odd, so one pixel sits exactly on the axis.
const SIZE: u32 = 65;
const EDGE: f64 = 8.0;
const N: u8 = 16;
const DISTANCE: f64 = 20.0;
const FRAME: u64 = 1;
const LIGHT_FRAME: u64 = 7;

fn system() -> FrameSystem {
    let root = Frame {
        frame_id: FRAME,
        parent_frame_id: ROOT_PARENT,
        root_extent: Meters::new(EDGE),
        max_depth: 0,
        mass: Kilograms::new(0.0),
        position: Vec3::zero(),
        velocity: Vec3::zero(),
        orientation: Quat::identity(),
        angular_velocity: Vec3::zero(),
        j2: 0.0,
        reference_radius: Meters::new(0.0),
        principal_moments: Vec3::zero(),
    };
    let reg = Registry::new(Seconds::new(0.0), vec![root]).unwrap();
    FrameSystem::from_tree(FrameTree::from_registries(&[reg]).unwrap())
}

fn camera() -> Camera {
    Camera {
        frame_id: FRAME,
        position: Vec3::new(0.0, 0.0, DISTANCE),
        orientation: look_rotation(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0)),
        speed: 1.0,
        cruise: 1.0,
        fov_y: renderer::camera::FIELD_OF_VIEW_Y,
    }
}

fn gas(state: State, density: f64, attenuation: f64, albedo: f64, kelvin: f64) -> Sample {
    Sample {
        density: Density::new(density),
        state,
        temperature: Kelvin::new(kelvin),
        albedo: [Ratio::new(albedo); 3],
        roughness: Ratio::new(0.0),
        attenuation: Attenuation::new(attenuation),
        radiating_temperature: Kelvin::new(kelvin),
        occupancy: Ratio::new(1.0),
    }
}

/// The depth-0 cell of the frame, `n` samples per axis, sample `(x, y,
/// z)` from `f`.
fn cell(n: u8, f: impl FnMut(u32, u32, u32) -> Sample) -> VolumeGrid {
    let key = CellKey::new(FRAME, 0, 0, 0, 0).unwrap();
    let g = key.geometry(Meters::new(EDGE));
    let s = Section::new(key, g.origin, g.edge, n, Samples::from_fn(n, f)).unwrap();
    VolumeGrid::from_section(&s).expect("gas")
}

/// A ball of `sample` of radius 3 m about the cell's center.
fn ball(sample: Sample) -> VolumeGrid {
    let step = EDGE / f64::from(N);
    cell(N, |x, y, z| {
        let c = |i: u32| -0.5 * EDGE + (f64::from(i) + 0.5) * step;
        let r2 = c(x) * c(x) + c(y) * c(y) + c(z) * c(z);
        if r2 <= 9.0 {
            sample
        } else {
            Sample::VACUUM
        }
    })
}

/// The scene of `grid` drawn as its frame's depth-0 cell, lit by `lights`
/// (frame coordinates, intensities), with the cell given to the draw list
/// as the frame's coarse gas when `cells` is set.
fn scene(grid: &Arc<VolumeGrid>, lights: &[(Vec3, [f32; 3])], cells: bool) -> Scene {
    let system = system();
    let camera = camera();
    let mut scene = build_scene(&system, &camera, 1.0);
    scene.markers.clear();
    scene.lines.clear();
    let mut coarse = renderer::blockers::Coarse::default();
    if cells {
        coarse.cells.insert(FRAME, Arc::clone(grid));
    }
    let draw = DrawList {
        tiles: Vec::new(),
        meshes: Vec::new(),
        volumes: vec![Arc::clone(grid)],
        lights: (lights.iter())
            .map(|(p, i)| {
                let rel = *p - camera.position;
                PointLight {
                    frame_id: LIGHT_FRAME,
                    position: [rel.x as f32, rel.y as f32, rel.z as f32],
                    intensity: *i,
                }
            })
            .collect(),
        frame_lights: BTreeMap::new(),
        sprites: Vec::new(),
        cell_weights: BTreeMap::new(),
        tile_weights: BTreeMap::new(),
        coarse,
        gas: Vec::new(),
    };
    add_matter(&mut scene, &system, &camera, &draw);
    scene
}

fn draw(scene: &Scene) -> RadianceImage {
    let mut headless = Headless::new(SIZE, SIZE, None).expect("a wgpu adapter, software is fine");
    headless.render(scene, None).unwrap();
    assert_eq!(headless.stats().volumes, 1);
    headless.read_radiance().unwrap()
}

/// The line from the camera through the center of pixel `(i, j)`.
fn ray(scene: &Scene, i: u32, j: u32) -> Vec3 {
    let t = f64::from(0.5 * scene.fov_y).tan();
    let x = (f64::from(i) + 0.5) / f64::from(SIZE) * 2.0 - 1.0;
    let y = 1.0 - (f64::from(j) + 0.5) / f64::from(SIZE) * 2.0;
    Vec3::new(x * t, y * t, -1.0)
}

/// The CPU mirror of pixel `(i, j)`.
fn mirror(
    grid: &VolumeGrid,
    scene: &Scene,
    i: u32,
    j: u32,
    lights: &[(Vec3, [f32; 3])],
) -> [f64; 3] {
    let shares: Vec<LightShares> = (lights.iter())
        .map(|(p, _)| LightShares::compute(grid, *p, |_| 1.0))
        .collect();
    let march: Vec<MarchLight> = (lights.iter().zip(&shares))
        .map(|((p, i), s)| MarchLight {
            position: *p,
            intensity: i.map(f64::from),
            shares: s,
        })
        .collect();
    let m = grid.march_lit(
        camera().position,
        ray(scene, i, j),
        f64::INFINITY,
        VOLUME_STEPS,
        &march,
    );
    m.radiance
}

/// The GPU's radiance `gpu` within 0.2 percent of the mirror's `cpu` in
/// every band.
fn close_to(gpu: [f32; 4], cpu: [f64; 3]) {
    for (b, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        let rel = (f64::from(*g) - c).abs() / c;
        assert!(rel < 2e-3, "band {b}: {g} {c} ({rel})");
    }
}

fn same(a: &RadianceImage, b: &RadianceImage) {
    for j in 0..SIZE {
        for i in 0..SIZE {
            assert_eq!(a.pixel(i, j), b.pixel(i, j), "pixel ({i}, {j})");
        }
    }
}

#[test]
fn a_cold_ball_beside_a_light_has_a_lit_side() {
    // Cold: its own glow is nothing beside the light it sends on.
    let grid = Arc::new(ball(gas(State::Gas, 0.4, 0.5, 0.7, 4.0)));
    let lights = [(Vec3::new(30.0, 0.0, 0.0), [2.0e5f32, 1.5e5, 1.0e5])];
    let scene = scene(&grid, &lights, true);
    let picture = draw(&scene);
    let mid = SIZE / 2;
    let mut toward = 0.0;
    let mut away = 0.0;
    let mut compared = 0;
    for i in 0..SIZE {
        let gpu = picture.pixel(i, mid);
        let cpu = mirror(&grid, &scene, i, mid, &lights);
        if cpu[0] <= 0.0 {
            continue;
        }
        compared += 1;
        for b in 0..3 {
            let rel = (f64::from(gpu[b]) - cpu[b]).abs() / cpu[b];
            assert!(
                rel < 0.05,
                "pixel {i} band {b}: gpu {} cpu {} ({rel})",
                gpu[b],
                cpu[b]
            );
        }
        let dx = i as i64 - mid as i64;
        if (4..=8).contains(&dx) {
            toward += f64::from(gpu[0]);
        } else if (-8..=-4).contains(&dx) {
            away += f64::from(gpu[0]);
        }
    }
    println!("compared {compared} pixels; toward the light {toward}, turned from it {away}");
    assert!(compared > 10, "{compared}");
    // The side toward the light is much brighter than the side turned
    // from it, which the light reaches only through the ball.
    assert!(toward > 2.0 * away && away > 0.0, "{toward} {away}");
    // Outside the ball nothing is drawn.
    assert_eq!(picture.pixel(0, 0), [0.0; 4]);
}

#[test]
fn albedo_zero_draws_exactly_as_without_light() {
    let grid = Arc::new(ball(gas(State::Gas, 0.4, 0.5, 0.0, 1300.0)));
    let lights = [(Vec3::new(30.0, 0.0, 0.0), [2.0e5f32, 1.5e5, 1.0e5])];
    let lit = draw(&scene(&grid, &lights, true));
    let dark = draw(&scene(&grid, &[], false));
    same(&lit, &dark);
    assert!(lit.pixel(SIZE / 2, SIZE / 2)[0] > 0.0);
    // The mirror: exactly the emission-only march.
    let s = scene(&grid, &lights, true);
    let dir = ray(&s, SIZE / 2 + 3, SIZE / 2);
    let plain = grid.march(camera().position, dir, f64::INFINITY, VOLUME_STEPS);
    let shares = LightShares::compute(&grid, lights[0].0, |_| 1.0);
    let light = MarchLight {
        position: lights[0].0,
        intensity: [2.0e5, 1.5e5, 1.0e5],
        shares: &shares,
    };
    let with = grid.march_lit(
        camera().position,
        dir,
        f64::INFINITY,
        VOLUME_STEPS,
        &[light],
    );
    assert_eq!(plain, with);
}

#[test]
fn a_hot_ball_of_plasma_with_albedo_zero_is_unchanged() {
    let grid = Arc::new(ball(gas(State::Plasma, 0.3, 0.6, 0.0, 6100.0)));
    let lights = [(Vec3::new(-25.0, 10.0, 5.0), [4.0e9f32, 4.0e9, 4.0e9])];
    let lit = draw(&scene(&grid, &lights, true));
    let dark = draw(&scene(&grid, &[], false));
    same(&lit, &dark);
    let center = lit.pixel(SIZE / 2, SIZE / 2);
    let s = scene(&grid, &[], false);
    let cpu = grid.march(
        camera().position,
        ray(&s, SIZE / 2, SIZE / 2),
        f64::INFINITY,
        VOLUME_STEPS,
    );
    close_to(center, cpu.radiance);
}

#[test]
fn a_thin_slab_matches_single_scattering() {
    // A uniform slab 2 m thick across the cell (z from -1 m to 1 m),
    // optical depth 0.01 across, lit from far away at 40 degrees from its
    // normal on the camera's side.
    let (density, attenuation, albedo) = (0.01, 0.25, 0.8);
    let n = 8u8;
    let grid = Arc::new(cell(n, |_, _, z| {
        if z == 3 || z == 4 {
            gas(State::Gas, density, attenuation, albedo, 4.0)
        } else {
            Sample::VACUUM
        }
    }));
    let angle = 40f64.to_radians();
    let far = 1.0e4;
    let light = Vec3::new(angle.sin(), 0.0, angle.cos()).scale(far);
    let intensity = 3.0e9f32;
    let lights = [(light, [intensity; 3])];
    let s = scene(&grid, &lights, true);
    let picture = draw(&s);
    let center = picture.pixel(SIZE / 2, SIZE / 2);

    // The closed form along the axis: at depth s below the top, the light
    // crossed s / mu0 of gas and the scattered light s of it on its way up,
    // so L = a p E0 k integral exp(-k s (1 + 1 / mu0)) ds over the
    // thickness D, = a p E0 (1 - exp(-tau (1 + 1 / mu0))) / (1 + 1 / mu0).
    // The light's direction of travel is -light; the line to the camera
    // is +z.
    let k = density * f64::from(attenuation as f32);
    let tau = k * 2.0;
    let mu0 = angle.cos();
    let cos = -light.z / far;
    let p = 3.0 / (16.0 * std::f64::consts::PI) * (1.0 + cos * cos);
    assert!((p - scattering_phase(cos)).abs() < 1e-15);
    let e0 = f64::from(intensity) / (far * far);
    let m = 1.0 + 1.0 / mu0;
    let a = f64::from(albedo as f32);
    let want = a * p * e0 * (1.0 - (-tau * m).exp()) / m;
    let cpu = mirror(&grid, &s, SIZE / 2, SIZE / 2, &lights);
    println!("gpu {center:?} cpu {cpu:?} closed form {want}");
    for b in 0..3 {
        let rel_cpu = (cpu[b] - want).abs() / want;
        assert!(
            rel_cpu < 0.01,
            "band {b}: cpu {} closed form {want} ({rel_cpu})",
            cpu[b]
        );
        let rel = (f64::from(center[b]) - want).abs() / want;
        assert!(
            rel < 0.02,
            "band {b}: gpu {} closed form {want} ({rel})",
            center[b]
        );
    }
}

#[test]
fn a_frame_without_lights_draws_as_before() {
    let grid = Arc::new(ball(gas(State::Gas, 0.4, 0.5, 0.7, 1300.0)));
    let with_cell = draw(&scene(&grid, &[], true));
    let without = draw(&scene(&grid, &[], false));
    same(&with_cell, &without);
    let s = scene(&grid, &[], true);
    let center = with_cell.pixel(SIZE / 2, SIZE / 2);
    let cpu = grid.march(
        camera().position,
        ray(&s, SIZE / 2, SIZE / 2),
        f64::INFINITY,
        VOLUME_STEPS,
    );
    close_to(center, cpu.radiance);
}

#[test]
fn shares_are_made_once_and_the_pass_is_timed() {
    // A ball of gas filling the picture, the camera 4 m from its center.
    // The shares are made on the first frame only; the GPU time of the
    // frame (all of it the volume pass) is printed without a light and with
    // one and with eight, for the record of the change.
    const BIG: u32 = 512;
    let grid = Arc::new(ball(gas(State::Gas, 0.4, 0.5, 0.7, 4.0)));
    let one = [(Vec3::new(30.0, 0.0, 0.0), [2.0e5f32, 1.5e5, 1.0e5])];
    let eight: Vec<(Vec3, [f32; 3])> = (0..8)
        .map(|l| {
            let a = f64::from(l) * 0.7;
            (
                Vec3::new(30.0 * a.cos(), 30.0 * a.sin(), 5.0),
                [2.0e5f32; 3],
            )
        })
        .collect();
    let close = |lights: &[(Vec3, [f32; 3])]| {
        let system = system();
        let mut cam = camera();
        cam.position = Vec3::new(0.0, 0.0, 4.0);
        let mut near = build_scene(&system, &cam, 1.0);
        near.markers.clear();
        near.lines.clear();
        let draw = DrawList {
            tiles: Vec::new(),
            meshes: Vec::new(),
            volumes: vec![Arc::clone(&grid)],
            lights: (lights.iter())
                .map(|(p, i)| {
                    let rel = *p - cam.position;
                    PointLight {
                        frame_id: LIGHT_FRAME,
                        position: [rel.x as f32, rel.y as f32, rel.z as f32],
                        intensity: *i,
                    }
                })
                .collect(),
            frame_lights: BTreeMap::new(),
            sprites: Vec::new(),
            cell_weights: BTreeMap::new(),
            tile_weights: BTreeMap::new(),
            coarse: {
                let mut c = renderer::blockers::Coarse::default();
                if !lights.is_empty() {
                    c.cells.insert(FRAME, Arc::clone(&grid));
                }
                c
            },
            gas: Vec::new(),
        };
        add_matter(&mut near, &system, &cam, &draw);
        near
    };
    for (name, lights) in [
        ("no light", &[][..]),
        ("one light", &one[..]),
        ("eight lights", &eight[..]),
    ] {
        let s = close(lights);
        let mut headless = Headless::new(BIG, BIG, None).expect("a wgpu adapter");
        for _ in 0..40 {
            headless.render(&s, None).unwrap();
        }
        let stats = headless.stats();
        assert_eq!(stats.volumes, 1);
        assert_eq!(
            stats.volume_shares,
            u64::from(!lights.is_empty()),
            "{name}: {stats:?}"
        );
        let times = headless.frame_times();
        println!(
            "{name}: GPU p95 {:?} ms (timed: {}), record p95 {:?} ms",
            times.gpu_p95_ms, times.gpu_timed, times.record_p95_ms
        );
    }
}
