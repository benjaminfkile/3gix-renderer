//! The reference computation of gas and light (`rendering.md` section 9
//! item 8) on synthetic matter built here: gas over a ball, over a
//! flattened body with uneven heights, a body with a hole between a light
//! and gas over another frame, and two frames in line with a light. Every
//! value is made up.
//!
//! A frame with surface tiles is a height field over its whole reference
//! ellipsoid and cannot have a hole, and gas tiles of a frame without
//! surface tiles are ignored (item 2), so the body with a hole is a frame
//! of cells whose depth-0 cell is a ring, lying between a light and gas
//! over a ball.

use gx_core::gas::{phase, GasTile, BANDS};
use gx_core::key::{CellKey, SurfaceKey, SURFACE_FACES};
use gx_core::matter::{Sample, Samples, Section, State};
use gx_core::radiance::band_radiance;
use gx_core::surface::{TILE_VERTICES, VERTEX_COUNT};
use gx_core::units::{Attenuation, Density, Kelvin, Meters, Ratio, Vec3};
use renderer::gas::GasField;
use renderer::reference::{
    first_matter, gas_irradiance, light_irradiance, march_line, scattered, surface_irradiance,
    transmittance, visibility, Blocker, CellMatter, GasFrame, Light, Matter, Placement, Quality,
    Scene, Tops, DISC_ERROR,
};
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

const BALL: u64 = 5;
const RING: u64 = 6;

/// The tops of a frame over the ellipsoid of radii `a` and `c`, level 0 on
/// every face, `top(face, i, j)` meters at each vertex.
fn tops(frame: u64, a: f64, c: f64, top: impl Fn(u8, usize, usize) -> f32) -> Arc<Tops> {
    let mut t = Tops::new(frame, a, c);
    for face in 0..SURFACE_FACES {
        let key = SurfaceKey::new(frame, face, 0, 0, 0).unwrap();
        let grid = (0..VERTEX_COUNT)
            .map(|n| top(face, n % TILE_VERTICES, n / TILE_VERTICES))
            .collect();
        t.insert_grid(key, grid);
    }
    Arc::new(t)
}

/// One gas layer's made-up values.
#[derive(Clone)]
struct Layer {
    attenuation: [f32; 3],
    albedo: [f32; 3],
    forward: f32,
    temperature: f32,
    heights: Vec<f32>,
    /// The density at each height, the same at every vertex.
    density: Vec<f32>,
}

/// The gas field of `frame` over the under `under`, `layers` on every
/// face at level 0.
fn field(frame: u64, under: &Arc<Tops>, layers: &[Layer]) -> GasField {
    let mut f = GasField::new(frame, under.radius_xy, under.radius_z);
    for (n, l) in layers.iter().enumerate() {
        for face in 0..SURFACE_FACES {
            let mut density = Vec::with_capacity(l.heights.len() * VERTEX_COUNT);
            for d in &l.density {
                density.extend(std::iter::repeat_n(*d, VERTEX_COUNT));
            }
            let tile = GasTile {
                key: SurfaceKey::new(frame, face, 0, 0, 0).unwrap(),
                attenuation: l.attenuation,
                albedo: l.albedo,
                forward: l.forward,
                temperature: l.temperature,
                heights: l.heights.clone(),
                density,
            };
            f.insert(n, Arc::new(tile));
        }
    }
    f.set_tops(Arc::clone(under));
    f
}

/// A scene of one frame with surface tiles at the scene's origin: its tops
/// hide light and `layers` of gas lie over them.
fn one_frame(under: Arc<Tops>, layers: &[Layer], lights: Vec<Light>) -> Scene {
    Scene {
        gas: vec![GasFrame {
            placement: Placement::at([0.0; 3]),
            field: field(under.frame_id, &under, layers),
        }],
        blockers: vec![Blocker {
            placement: Placement::at([0.0; 3]),
            matter: Matter::Surface(under),
        }],
        lights,
    }
}

fn solid(occupancy: f64) -> Sample {
    Sample {
        density: Density::new(2.0e3),
        state: State::Solid,
        temperature: Kelvin::new(10.0),
        albedo: [Ratio::new(0.5); 3],
        roughness: Ratio::new(0.5),
        attenuation: Attenuation::new(0.0),
        radiating_temperature: Kelvin::new(10.0),
        occupancy: Ratio::new(occupancy),
    }
}

/// A depth-0 cell of `frame`, `edge` meters across around the frame's
/// origin, `res` samples a side, solid where `filled` says so at the
/// sample's center.
fn cell(frame: u64, edge: f64, res: u8, filled: impl Fn([f64; 3]) -> bool) -> CellMatter {
    let step = edge / f64::from(res);
    let section = Section::new(
        CellKey::new(frame, 0, 0, 0, 0).unwrap(),
        Vec3::new(-0.5 * edge, -0.5 * edge, -0.5 * edge),
        Meters::new(edge),
        res,
        Samples::from_fn(res, |x, y, z| {
            let c = [x, y, z].map(|i| -0.5 * edge + (f64::from(i) + 0.5) * step);
            if filled(c) {
                solid(1.0)
            } else {
                Sample::VACUUM
            }
        }),
    )
    .unwrap();
    CellMatter::new(&section).unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

fn quick() -> Quality {
    Quality {
        step_scale: 1.0,
        disc_points: 16,
    }
}

fn halved(q: Quality) -> Quality {
    Quality {
        step_scale: 0.5 * q.step_scale,
        ..q
    }
}

/// Made-up gas falling off with height, its attenuation rising from the
/// long band to the short band.
fn falling_gas() -> Layer {
    Layer {
        attenuation: [0.4, 0.9, 2.1],
        albedo: [0.8, 0.85, 0.9],
        forward: 0.3,
        temperature: 0.0,
        heights: vec![0.0, 3.0e3, 9.0e3, 2.0e4],
        density: vec![1.1e-4, 6.0e-5, 2.0e-5, 3.0e-6],
    }
}

#[test]
fn uniform_gas_between_two_heights_matches_the_closed_form() {
    let r = 3.1e6;
    let (h1, h2) = (200.0, 5200.0);
    let d = 5.0e-5;
    let layer = Layer {
        attenuation: [1.2, 2.0, 3.4],
        albedo: [0.6, 0.7, 0.8],
        forward: 0.25,
        temperature: 1700.0,
        heights: vec![h1 as f32, h2 as f32],
        density: vec![d as f32; 2],
    };
    let far = 1.0e9;
    let light = Light {
        position: [0.0, 0.0, r + far],
        radius: 0.0,
        intensity: [3.0e15, 2.0e15, 1.0e15],
    };
    let under = tops(BALL, r, r, |_, _, _| h1 as f32);
    let scene = one_frame(under, std::slice::from_ref(&layer), vec![light]);
    let camera = [0.0, 0.0, r + h1];
    let up = [0.0, 0.0, 1.0];
    let line = march_line(&scene, camera, up, f64::INFINITY, Quality::default());
    let depth = h2 - h1;
    let b_t = band_radiance(Kelvin::new(f64::from(layer.temperature)));
    let d0 = far - h1;
    for b in 0..BANDS {
        // The f32 the tile holds, as the field reads it.
        let k = f64::from(d as f32) * f64::from(layer.attenuation[b]);
        let albedo = f64::from(layer.albedo[b]);
        let (ks, ka) = (albedo * k, (1.0 - albedo) * k);
        let through = (-k * depth).exp();
        // T_v(s) T_l(s) is e^(-k D) all along the line, and the light falls
        // off as 1 / (d0 - s)^2.
        let sent = ks
            * phase(f64::from(layer.forward), 1.0)
            * light.intensity[b]
            * through
            * (1.0 / (d0 - depth) - 1.0 / d0);
        let glow = ka / k * b_t[b] * (1.0 - through);
        let want = sent + glow;
        assert!(
            rel(line.radiance[b], want) < 1e-6,
            "band {b}: {} against {want}",
            line.radiance[b]
        );
        assert!(rel(line.transmittance[b], through) < 1e-9);
        let t = transmittance(&scene, camera, light.position, Quality::default());
        assert!(rel(t[b], through) < 1e-9);
    }
}

#[test]
fn opaque_matter_between_hides_the_light() {
    let light = Light {
        position: [4.0e10, 0.0, 0.0],
        radius: 3.0e8,
        intensity: [1.0e24; 3],
    };
    // A ball, and a flattened body with uneven heights.
    for (a, c) in [(2.6e6, 2.6e6), (2.6e6, 1.9e6)] {
        let under = tops(BALL, a, c, |f, i, j| {
            (100 * ((i * 7 + j * 13 + usize::from(f)) % 11)) as f32
        });
        let scene = one_frame(under, &[falling_gas()], vec![light]);
        // In the gas on the far side, at the foot of the far side, and
        // below the far side's top: nothing arrives.
        for p in [
            [-a - 4.0e3, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [-a + 2.0e3, 0.0, 0.0],
        ] {
            assert_eq!(visibility(&scene, p, &light, quick()), 0.0, "{p:?}");
            assert_eq!(light_irradiance(&scene, p, &light, quick()), [0.0; 3]);
            let n = [-1.0, 0.0, 0.0];
            assert_eq!(surface_irradiance(&scene, p, n, &light, quick()), [0.0; 3]);
        }
        // On the near side all of the disc is seen.
        let p = [a + 1.2e3, 0.0, 0.0];
        assert_eq!(visibility(&scene, p, &light, quick()), 1.0);
        // Over the end of the short axis, the light on the horizon of the
        // flattened body.
        let over_end = [0.0, 0.0, c + 2.5e4];
        let v = visibility(&scene, over_end, &light, quick());
        assert_eq!(v, 1.0, "{v}");
    }
}

#[test]
fn a_point_seeing_half_the_disc_receives_about_half() {
    // A cell frame whose lower half is solid: the level set is the plane
    // z = 0 through the cell. The point and the light lie on either side.
    let edge = 2.0e6;
    let p = [-3.0e6, 0.0, 0.0];
    let radius: f64 = 2.0e5;
    let distance = 2.0e7;
    let disc = radius * distance / (distance * distance - radius * radius).sqrt();
    let mut worst: f64 = 0.0;
    // The plane turned about the line from the point to the light, so
    // edges of several directions cross the disc.
    for turn in 0..6 {
        let angle = f64::from(turn) * 0.37;
        let (sin, cos) = angle.sin_cos();
        let normal = [0.0, -sin, cos];
        let scene = Scene {
            blockers: vec![Blocker {
                placement: Placement {
                    origin: [0.0; 3],
                    axes: [[1.0, 0.0, 0.0], [0.0, cos, sin], normal],
                },
                matter: Matter::Cell(cell(RING, edge, 16, |c| c[2] < 0.0)),
            }],
            ..Scene::default()
        };
        for step in -18..=18 {
            // The light's center `offset` from the plane through the point.
            let offset = disc * f64::from(step) / 20.0;
            let light = Light {
                position: [p[0] + distance, offset * normal[1], offset * normal[2]],
                radius,
                intensity: [1.0; 3],
            };
            let v = visibility(&scene, p, &light, Quality::default());
            // The disc is hidden beyond the plane, a circular segment
            // `offset` from its center.
            let x = offset / disc;
            let want = 1.0 - (x.acos() - x * (1.0 - x * x).sqrt()) / PI;
            worst = worst.max((v - want).abs());
        }
    }
    let slab = cell(RING, edge, 16, |c| c[2] < 0.0);
    let scene = Scene {
        blockers: vec![Blocker {
            placement: Placement::at([0.0; 3]),
            matter: Matter::Cell(slab),
        }],
        ..Scene::default()
    };
    eprintln!("largest error of the share of the disc over a straight edge: {worst}");
    assert!(worst <= DISC_ERROR, "{worst}");
    // A centered disc: about half of what an unhidden one delivers.
    let light = Light {
        position: [p[0] + distance, 0.0, 0.0],
        radius,
        intensity: [2.0e20, 1.0e20, 5.0e19],
    };
    let got = light_irradiance(&scene, p, &light, Quality::default());
    let free = light_irradiance(&Scene::default(), p, &light, Quality::default());
    for b in 0..BANDS {
        assert!(
            (got[b] / free[b] - 0.5).abs() <= DISC_ERROR,
            "{:?} {:?}",
            got,
            free
        );
    }
}

#[test]
fn light_passes_through_a_hole_in_a_body() {
    // A ring: the solid lies within `minor` of the circle of radius
    // `major` about the z axis.
    let (major, minor) = (6.0e5, 2.5e5);
    let ring = cell(RING, 2.0e6, 32, |c| {
        let rho = (c[0] * c[0] + c[1] * c[1]).sqrt();
        (rho - major).powi(2) + c[2] * c[2] < minor * minor
    });
    // The ring 3e6 m from the ball, between it and a light along z.
    let r = 1.4e6;
    let under = tops(BALL, r, r, |_, _, _| 0.0);
    let mut scene = one_frame(under, &[falling_gas()], Vec::new());
    let ring_at = [0.0, 0.0, r + 3.0e6];
    scene.blockers.push(Blocker {
        placement: Placement::at(ring_at),
        matter: Matter::Cell(ring),
    });
    let light = Light {
        position: [0.0, 0.0, 5.0e10],
        radius: 1.0e6,
        intensity: [1.0e22, 1.0e22, 1.0e22],
    };
    scene.lights.push(light);
    // Behind the hole, the light is wholly seen; behind the ring, wholly
    // hidden.
    let behind_hole = [0.0, 0.0, r + 2.0e3];
    assert_eq!(visibility(&scene, behind_hole, &light, quick()), 1.0);
    let behind_ring = [major, 0.0, ring_at[2] - 1.0e6];
    assert_eq!(visibility(&scene, behind_ring, &light, quick()), 0.0);
    // Ball and ring in line with the light: a line down through the gas
    // in the ring's shadow takes no light sent on; one under the hole
    // does.
    let down = [0.0, 0.0, -1.0];
    let shadowed = [major * 0.98, 0.0, r + 3.0e4];
    let len = first_matter(&scene, shadowed, down, quick());
    let foot_z = (r * r - shadowed[0] * shadowed[0]).sqrt();
    assert!((len - (shadowed[2] - foot_z)).abs() < 2.0e4, "{len}");
    let dark = march_line(&scene, shadowed, down, len, quick());
    assert_eq!(dark.radiance, [0.0; 3]);
    assert!(dark.transmittance[2] < 1.0);
    let under_hole = [0.0, 0.0, r + 3.0e4];
    let len = first_matter(&scene, under_hole, down, quick());
    assert!((len - 3.0e4).abs() < 2.0e4, "{len}");
    let lit = march_line(&scene, under_hole, down, len, quick());
    assert!(lit.radiance.iter().all(|&l| l > 0.0), "{lit:?}");
}

#[test]
fn light_taken_from_a_ray_is_absorbed_plus_sent_on() {
    // Two layers of uniform gas sharing the space between 500 m and 8 km
    // over a ball, each with its own law. The ray from a far light grazes
    // the ball above the under.
    let r = 2.2e6;
    let (low, high) = (500.0f32, 8.0e3f32);
    let layers = [
        Layer {
            attenuation: [0.5, 0.8, 1.6],
            albedo: [0.7, 0.75, 0.8],
            forward: 0.45,
            temperature: 0.0,
            heights: vec![low, high],
            density: vec![2.0e-5; 2],
        },
        Layer {
            attenuation: [0.3, 0.3, 0.4],
            albedo: [0.2, 0.3, 0.4],
            forward: -0.2,
            temperature: 0.0,
            heights: vec![low, high],
            density: vec![1.5e-5; 2],
        },
    ];
    let far = 7.0e11;
    let light = Light {
        position: [far, r + 3.0e3, 0.0],
        radius: 0.0,
        intensity: [1.0e20, 2.0e20, 3.0e20],
    };
    let under = tops(BALL, r, r, |_, _, _| low);
    let scene = one_frame(under, &layers, vec![light]);
    // The ray's chord through the top of the gas.
    let b_dist = r + 3.0e3;
    let top = r + f64::from(high);
    let half = (top * top - b_dist * b_dist).sqrt();
    let (entry, exit) = (half, -half);
    let points = 400;
    let ds = (entry - exit) / f64::from(points);
    let rings = 96;
    let mut taken = [0.0; BANDS];
    for n in 0..points {
        let x = entry - (f64::from(n) + 0.5) * ds;
        let p = [x, b_dist, 0.0];
        let g = scene.gas_at(p);
        let e = light_irradiance(&scene, p, &light, quick());
        let d = renderer_distance(p, light.position);
        // What is sent on over all directions: rings of equal steps in the
        // cosine to the direction of travel, every turn alike.
        let travel = [
            (p[0] - light.position[0]) / d,
            (p[1] - light.position[1]) / d,
            0.0,
        ];
        let side = [-travel[1], travel[0], 0.0];
        let mut sent = [0.0; BANDS];
        for k in 0..rings {
            let mu = -1.0 + 2.0 * (f64::from(k) + 0.5) / f64::from(rings);
            let s = (1.0 - mu * mu).sqrt();
            let toward: [f64; 3] = core::array::from_fn(|a| mu * travel[a] + s * side[a]);
            let per = scattered(&scene, p, toward, &g, &[e]);
            for b in 0..BANDS {
                sent[b] += per[b] * 2.0 * PI * 2.0 / f64::from(rings);
            }
        }
        for b in 0..BANDS {
            let absorbed: f64 = g.layers.iter().map(|l| l.absorption[b]).sum::<f64>() * e[b];
            // Per steradian of the light's: E d^2.
            taken[b] += (absorbed + sent[b]) * d * d * ds;
        }
    }
    let start = [entry + 1.0e3, b_dist, 0.0];
    let end = [exit - 1.0e3, b_dist, 0.0];
    let t_start = transmittance(&scene, light.position, start, quick());
    let t_end = transmittance(&scene, light.position, end, quick());
    for b in 0..BANDS {
        let lost = light.intensity[b] * (t_start[b] - t_end[b]);
        assert!(lost > 0.0);
        assert!(
            rel(taken[b], lost) < 1e-3,
            "band {b}: {} against {lost}",
            taken[b]
        );
    }
}

fn renderer_distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn light_sent_on_is_richer_in_the_short_band_and_light_through_a_long_path_in_the_long() {
    let r = 2.9e6;
    let light = Light {
        position: [0.0, 0.0, 6.0e10],
        radius: 4.0e8,
        intensity: [1.0e22; 3],
    };
    let under = tops(BALL, r, r, |_, _, _| 0.0);
    let scene = one_frame(under, &[falling_gas()], vec![light]);
    // Looking across the light, high in thin gas: richer in the short
    // band.
    let camera = [-1.0e4, 0.0, r + 1.6e4];
    let across = [1.0, 0.0, 0.0];
    let line = march_line(&scene, camera, across, 2.0e4, quick());
    assert!(
        line.radiance[2] > line.radiance[1] && line.radiance[1] > line.radiance[0],
        "{line:?}"
    );
    // The light arriving where it lies low, through a long path:
    // richer in the long band.
    let low = [r + 50.0, 0.0, 4.0e4];
    let e = light_irradiance(&scene, low, &light, quick());
    assert!(e[0] > e[1] && e[1] > e[2], "{e:?}");
    let t = transmittance(&scene, low, light.position, quick());
    assert!(t[0] > t[2] && t[2] > 0.0, "{t:?}");
}

#[test]
fn halving_the_step_changes_a_line_by_less_than_a_thousandth() {
    let light = Light {
        position: [3.0e10, 1.0e10, 2.0e10],
        radius: 2.0e8,
        intensity: [1.0e22, 1.1e22, 0.9e22],
    };
    let mut glowing = falling_gas();
    glowing.temperature = 1900.0;
    let cases = [
        // Gas over a ball.
        (tops(BALL, 2.6e6, 2.6e6, |_, _, _| 0.0), falling_gas()),
        // Over a flattened body with uneven heights, glowing.
        (
            tops(BALL, 2.6e6, 2.1e6, |f, i, j| {
                (250 * ((i * 5 + j * 3 + usize::from(f)) % 13)) as f32
            }),
            glowing,
        ),
    ];
    for (under, layer) in cases {
        let a = under.radius_xy;
        let scene = one_frame(under, &[layer], vec![light]);
        let camera = [a + 4.0e3, 0.0, 0.0];
        let dir = {
            let d = [0.3, 0.9, 0.2];
            let l = renderer_distance(d, [0.0; 3]);
            d.map(|x| x / l)
        };
        let start = Instant::now();
        let coarse = march_line(&scene, camera, dir, f64::INFINITY, quick());
        let took = start.elapsed();
        let fine = march_line(&scene, camera, dir, f64::INFINITY, halved(quick()));
        let start = Instant::now();
        let full = march_line(&scene, camera, dir, f64::INFINITY, Quality::default());
        eprintln!(
            "one reference line, unoptimized build: {took:?} with 16 disc points, {:?} with {}",
            start.elapsed(),
            Quality::default().disc_points
        );
        assert!(rel(full.radiance[0], coarse.radiance[0]) < 1e-2);
        for b in 0..BANDS {
            assert!(coarse.radiance[b] > 0.0);
            let change = rel(coarse.radiance[b], fine.radiance[b]);
            assert!(change < 1e-3, "band {b}: {change}");
            assert!(rel(coarse.transmittance[b], fine.transmittance[b]) < 1e-3);
        }
    }
}

#[test]
fn gas_sends_a_surface_the_light_of_the_closed_form() {
    // Uniform gas that only absorbs and glows, from the under to 1 km
    // over a ball so large the gas is nearly flat:
    // `E_g = pi B (1 - 2 E_3(tau))`.
    let r = 2.3e9;
    let depth = 1.0e3;
    let layer = Layer {
        attenuation: [1.0, 2.0, 3.0],
        albedo: [0.0; 3],
        forward: 0.0,
        temperature: 2600.0,
        heights: vec![0.0, depth as f32],
        density: vec![4.0e-4; 2],
    };
    let under = tops(BALL, r, r, |_, _, _| 0.0);
    let scene = one_frame(under, std::slice::from_ref(&layer), Vec::new());
    let p = [0.0, r, 0.0];
    let n = [0.0, 1.0, 0.0];
    let got = gas_irradiance(&scene, p, n, 48, 4, Quality::default());
    let b_t = band_radiance(Kelvin::new(f64::from(layer.temperature)));
    for b in 0..BANDS {
        let tau = f64::from(4.0e-4f32) * f64::from(layer.attenuation[b]) * depth;
        // E_3(tau) = integral over mu in 0 to 1 of mu e^(-tau / mu).
        let steps = 200_000;
        let e3: f64 = (0..steps)
            .map(|k| {
                let mu = (f64::from(k) + 0.5) / f64::from(steps);
                mu * (-tau / mu).exp() / f64::from(steps)
            })
            .sum();
        let want = PI * b_t[b] * (1.0 - 2.0 * e3);
        assert!(
            rel(got[b], want) < 1e-3,
            "band {b}: {} against {want}",
            got[b]
        );
    }
}

#[test]
fn the_gas_is_only_above_the_ground_and_the_sheets() {
    // The under is the tops: the base surface and every sheet present.
    let r = 1.8e6;
    let under = tops(BALL, r, r, |_, i, _| if i < 32 { 300.0 } else { 2.0e3 });
    let f = field(BALL, &under, &[falling_gas()]);
    let over = |h: f64| [r + h, 0.0, 0.0];
    // Face 0's center is vertex 32, on the high side.
    assert!(f.sample(over(1.9e3)).layers.is_empty());
    assert!(!f.sample(over(2.1e3)).layers.is_empty());
}
