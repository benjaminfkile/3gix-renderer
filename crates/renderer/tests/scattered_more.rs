//! Light scattered more than once (`rendering.md` section 9 item 6): the
//! estimate of `renderer::multiple` against the reference
//! `renderer::reference::scattered_more`, its table, and `M` in the
//! reference line integral. Every value is made up: the thin gas has the
//! made-up values of the core library's example gas module, and the dense
//! gas is the same made four times denser here.

use gx_core::gas::{GasTile, BANDS};
use gx_core::key::{SurfaceKey, SURFACE_FACES};
use gx_core::surface::VERTEX_COUNT;
use renderer::gas::GasField;
use renderer::multiple::{estimate_at, Table, TableSize, GPU_SIZE};
use renderer::reference::{
    light_irradiance, march_line, march_line_with, scattered_more, transmittance, Blocker,
    GasFrame, Light, Matter, Placement, Quality, Scene, Tops,
};
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const BALL: u64 = 5;

/// Walks of the reference at each point.
const WALKS: usize = 4096;
const OTHER: u64 = 6;

/// The made-up radius of the example gas module, meters.
const RADIUS: f64 = 2.5e6;

/// The example gas module's heights, meters.
const HEIGHTS: [f32; 12] = [
    -2.0e3, 0.0, 4.0e3, 8.0e3, 1.3e4, 1.9e4, 2.6e4, 3.4e4, 4.4e4, 5.8e4, 7.6e4, 1.0e5,
];

/// The example gas module's density at `h`, times `times`.
fn density(h: f64, times: f64) -> f64 {
    let d = if h <= 2.6e4 {
        1.6 * (-h / 8.0e3).exp()
    } else {
        1.6 * (-2.6e4f64 / 8.0e3).exp() * (-(h - 2.6e4) / 5.5e3).exp()
    };
    d * times
}

/// The tops of `frame` over a ball of radius `r`, `top` meters everywhere.
fn tops(frame: u64, r: f64, top: f32) -> Arc<Tops> {
    let mut t = Tops::new(frame, r, r);
    for face in 0..SURFACE_FACES {
        let key = SurfaceKey::new(frame, face, 0, 0, 0).unwrap();
        t.insert_grid(key, vec![top; VERTEX_COUNT]);
    }
    Arc::new(t)
}

/// One layer on every face of `frame`, the same at every vertex.
fn field(
    under: &Arc<Tops>,
    heights: &[f32],
    density: impl Fn(f64) -> f64,
    attenuation: [f32; 3],
    albedo: [f32; 3],
    forward: f32,
) -> GasField {
    let mut f = GasField::new(under.frame_id, under.radius_xy, under.radius_z);
    for face in 0..SURFACE_FACES {
        let mut d = Vec::with_capacity(heights.len() * VERTEX_COUNT);
        for &h in heights {
            d.extend(std::iter::repeat_n(
                density(f64::from(h)) as f32,
                VERTEX_COUNT,
            ));
        }
        let tile = GasTile {
            key: SurfaceKey::new(under.frame_id, face, 0, 0, 0).unwrap(),
            attenuation,
            albedo,
            forward,
            temperature: 0.0,
            heights: heights.to_vec(),
            density: d,
        };
        f.insert(0, Arc::new(tile));
    }
    f.set_tops(Arc::clone(under));
    f
}

/// The example gas over a ball of [`RADIUS`] with its top at 0, `times`
/// as dense, with `albedo` in every band.
fn example(times: f64, albedo: f32) -> (Arc<Tops>, GasField) {
    let under = tops(BALL, RADIUS, 0.0);
    let f = field(
        &under,
        &HEIGHTS,
        |h| density(h, times),
        [6.0e-6, 1.4e-5, 3.0e-5],
        [albedo; 3],
        0.0,
    );
    (under, f)
}

/// A light far along +x delivering irradiance 1 in every band.
fn far_light() -> Light {
    let d = 3.0e11;
    Light {
        position: [d, 0.0, 0.0],
        radius: 0.0,
        intensity: [d * d; 3],
    }
}

fn scene_of(under: &Arc<Tops>, f: &GasField, lights: Vec<Light>) -> Scene {
    Scene {
        gas: vec![GasFrame {
            placement: Placement::at([0.0; 3]),
            field: f.clone(),
        }],
        blockers: vec![Blocker {
            placement: Placement::at([0.0; 3]),
            matter: Matter::Surface(Arc::clone(under)),
        }],
        lights,
    }
}

/// The reference's quality here: a light of radius 0 is one point.
fn quality() -> Quality {
    Quality {
        step_scale: 2.0,
        disc_points: 1,
    }
}

/// The point at `deg` degrees from the point under the light, in the x-z
/// plane, `h` meters above the ball of radius `r`.
fn at(deg: f64, h: f64, r: f64) -> [f64; 3] {
    let a = deg.to_radians();
    [(r + h) * a.cos(), 0.0, (r + h) * a.sin()]
}

const ANGLES: [(f64, &str); 3] = [(30.0, "full light"), (88.0, "lit edge"), (96.0, "past it")];
const LEVELS: [(f64, &str); 3] = [(100.0, "lowest"), (2.0e4, "middle"), (7.0e4, "near top")];

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

/// The estimate against the reference at nine points of one gas: prints
/// both and returns the largest error per band, beyond three standard
/// errors of the reference, as a share of the reference.
fn compare(times: f64, name: &str) -> [f64; BANDS] {
    let (under, f) = example(times, 1.0);
    let light = far_light();
    let scene = scene_of(&under, &f, vec![light]);
    let mut worst = [0.0f64; BANDS];
    for (deg, where_) in ANGLES {
        for (h, level) in LEVELS {
            let x = at(deg, h, RADIUS);
            let start = Instant::now();
            let r = scattered_more(&scene, x, None, WALKS, 17, quality());
            let ref_time = start.elapsed().as_secs_f64();
            let e = estimate_at(&f, Some(&under), x, [1.0, 0.0, 0.0], &GPU_SIZE);
            let mut errs = [0.0; BANDS];
            for b in 0..BANDS {
                let beyond = ((e.more[b] - r.more[b]).abs() - 3.0 * r.error[b]).max(0.0);
                errs[b] = beyond / r.more[b].abs().max(f64::MIN_POSITIVE);
                worst[b] = worst[b].max(errs[b]);
            }
            println!(
                "{name} {where_:>10} {level:>8}: reference {:.4e} {:.4e} {:.4e} (+- {:.1e} {:.1e} {:.1e}, second {:.3e} {:.3e} {:.3e}, {ref_time:.1} s) estimate {:.4e} {:.4e} {:.4e} (second {:.3e} {:.3e} {:.3e}, f {:.3} {:.3} {:.3}) off {:.3} {:.3} {:.3} beyond 3 sigma {:.3} {:.3} {:.3}",
                r.more[0], r.more[1], r.more[2], r.error[0], r.error[1], r.error[2],
                r.second[0], r.second[1], r.second[2],
                e.more[0], e.more[1], e.more[2], e.second[0], e.second[1], e.second[2],
                e.again[0], e.again[1], e.again[2],
                rel(e.more[0], r.more[0]), rel(e.more[1], r.more[1]), rel(e.more[2], r.more[2]),
                errs[0], errs[1], errs[2],
            );
        }
    }
    worst
}

/// The estimate against the reference in full light, near the lit side's
/// edge, and past it, at the lowest height, the middle, and near the top,
/// for the thin gas.
#[test]
fn the_estimate_is_near_the_reference_in_the_thin_gas() {
    let worst = compare(1.0, "thin");
    println!("thin: largest error beyond 3 sigma per band {worst:?}");
    for (b, w) in worst.iter().enumerate() {
        assert!(*w < LIMIT_THIN[b], "band {b}: {w}");
    }
}

/// The same for the gas made four times denser.
#[test]
fn the_estimate_is_near_the_reference_in_the_dense_gas() {
    let worst = compare(4.0, "dense");
    println!("dense: largest error beyond 3 sigma per band {worst:?}");
    for (b, w) in worst.iter().enumerate() {
        assert!(*w < LIMIT_DENSE[b], "band {b}: {w}");
    }
}

/// The largest error measured per band (long to short) beyond three
/// standard errors of the reference, with room above it.
const LIMIT_THIN: [f64; BANDS] = [0.05, 0.08, 0.12];
/// As [`LIMIT_THIN`], for the dense gas.
const LIMIT_DENSE: [f64; BANDS] = [0.15, 0.35, 0.4];

/// The table of the tests' lines: two places a face edge (the gas is the
/// same at every place and the ball the same all around, so `M` depends
/// on height and the light's cosine alone), each value from fewer lines
/// than [`GPU_SIZE`]'s.
const TEST_SIZE: TableSize = TableSize {
    places: 2,
    heights: 12,
    cosines: 12,
    around: 1,
    directions: 32,
    steps: 16,
    light_steps: 12,
};

/// The faces the x-z plane crosses.
fn faces_in_plane() -> Vec<u8> {
    let mut faces: Vec<u8> = (0..72)
        .map(|k| {
            renderer::gas::place(at(5.0 * f64::from(k), 0.0, RADIUS), RADIUS, RADIUS)
                .unwrap()
                .0
        })
        .collect();
    faces.sort_unstable();
    faces.dedup();
    faces
}

/// The thin gas's table of [`TEST_SIZE`], made on the faces the x-z
/// plane crosses (every test's points and lines lie in it), once.
fn thin_table() -> &'static (Arc<Tops>, GasField, Table) {
    static TABLE: OnceLock<(Arc<Tops>, GasField, Table)> = OnceLock::new();
    TABLE.get_or_init(|| {
        let (under, f) = example(1.0, 1.0);
        let mut t = Table::new(&f, Some(&under), TEST_SIZE).unwrap();
        let block = TEST_SIZE.places * TEST_SIZE.places * TEST_SIZE.heights * TEST_SIZE.cosines;
        let start = Instant::now();
        for face in faces_in_plane() {
            let first = t.index(face, 0, 0, 0, 0, 0);
            t.make_part(&f, Some(&under), first..first + block);
        }
        println!(
            "table of {} values a face made on {} faces in {:.1} s",
            block,
            faces_in_plane().len(),
            start.elapsed().as_secs_f64()
        );
        (under, f, t)
    })
}

/// The table's value against the estimate at the same point for the same
/// light, both of [`TEST_SIZE`]: what the table's interpolation loses.
#[test]
fn the_table_holds_the_estimate_between_its_nodes() {
    let (under, f, table) = thin_table();
    let l = [1.0, 0.0, 0.0];
    // Where the point is lit or near the edge, against the estimate there;
    // past the edge, against the estimate in full light at that height.
    let mut lit = [0.0f64; BANDS];
    let mut past = [0.0f64; BANDS];
    for h in [100.0, 3.0e3, 2.0e4, 4.5e4, 7.0e4] {
        let full = estimate_at(f, Some(under), at(0.0, h, RADIUS), l, &TEST_SIZE).more;
        for deg in [0.0, 30.0, 50.0, 75.0, 88.0, 92.0, 96.0, 100.0] {
            let x = at(deg, h, RADIUS);
            let e = estimate_at(f, Some(under), x, l, &TEST_SIZE).more;
            let t = table.more(x, l);
            for b in 0..BANDS {
                if deg < 90.0 {
                    lit[b] = lit[b].max(rel(t[b], e[b]));
                } else {
                    past[b] = past[b].max((t[b] - e[b]).abs() / full[b]);
                }
            }
            println!(
                "{deg:>5} deg {h:>7} m: estimate {:.4e} {:.4e} {:.4e} table {:.4e} {:.4e} {:.4e}",
                e[0], e[1], e[2], t[0], t[1], t[2]
            );
        }
    }
    println!("table against estimate, lit, largest per band {lit:?}");
    println!("table against estimate, past the edge, as a share of full light {past:?}");
    for b in 0..BANDS {
        assert!(lit[b] < LIMIT_TABLE_LIT, "band {b}: {}", lit[b]);
        assert!(past[b] < LIMIT_TABLE_PAST, "band {b}: {}", past[b]);
    }
}

/// The largest error of the table against the estimate measured where
/// the point is lit, with room above it.
const LIMIT_TABLE_LIT: f64 = 0.3;
/// As [`LIMIT_TABLE_LIT`] past the edge, as a share of full light.
const LIMIT_TABLE_PAST: f64 = 0.12;

/// With albedo 0 the table is 0 everywhere and a line with `M` is the
/// line without it to the bit.
#[test]
fn with_albedo_zero_m_is_zero_and_lines_are_as_before() {
    let (under, f) = example(1.0, 0.0);
    let small = TableSize {
        places: 2,
        heights: 4,
        cosines: 4,
        around: 2,
        directions: 8,
        steps: 4,
        light_steps: 4,
    };
    let t = Table::build(&f, Some(&under), small).unwrap();
    for deg in [0.0, 60.0, 95.0] {
        let x = at(deg, 1.0e3, RADIUS);
        assert_eq!(t.more(x, [1.0, 0.0, 0.0]), [0.0; BANDS]);
        assert_eq!(
            estimate_at(&f, Some(&under), x, [1.0, 0.0, 0.0], &small).more,
            [0.0; BANDS]
        );
    }
    let scene = scene_of(&under, &f, vec![far_light()]);
    let cam = at(30.0, 5.0e3, RADIUS);
    for dir in [[-0.5, 0.0, 0.866_025_403_784_438_6], [0.0, 0.0, 1.0]] {
        let a = march_line(&scene, cam, dir, f64::INFINITY, quality());
        let b = march_line_with(
            &scene,
            cam,
            dir,
            f64::INFINITY,
            quality(),
            std::slice::from_ref(&t),
        );
        assert_eq!(a, b);
    }
}

/// The three views: from inside looking level, the rim from outside, and
/// the side turned from the light looking down; returns per view the line
/// without `M` and with it.
fn views() -> Vec<(&'static str, [f64; BANDS], [f64; BANDS])> {
    let (under, f, table) = thin_table();
    let scene = scene_of(under, f, vec![far_light()]);
    let tangent = |deg: f64| {
        let a = deg.to_radians();
        [-a.sin(), 0.0, a.cos()]
    };
    let rim = at(30.0, 1.0e4, RADIUS);
    let rim_dir = tangent(30.0);
    let rim_cam: [f64; 3] = core::array::from_fn(|k| rim[k] - 2.0e6 * rim_dir[k]);
    let down = at(100.0, 2.0e5, RADIUS);
    let down_dir = at(100.0, 0.0, 1.0).map(|x| -x);
    let lines = [
        (
            "inside looking level",
            at(30.0, 100.0, RADIUS),
            tangent(30.0),
        ),
        ("the rim from outside", rim_cam, rim_dir),
        ("the side turned from the light", down, down_dir),
    ];
    lines
        .into_iter()
        .map(|(name, cam, dir)| {
            let a = march_line(&scene, cam, dir, f64::INFINITY, quality());
            let b = march_line_with(
                &scene,
                cam,
                dir,
                f64::INFINITY,
                quality(),
                std::slice::from_ref(table),
            );
            (name, a.radiance, b.radiance)
        })
        .collect()
}

/// How much `M` adds to a line's radiance in three views of the thin gas.
#[test]
fn what_m_adds_to_a_line_in_three_views() {
    for (name, without, with) in views() {
        let gain: Vec<f64> = (0..BANDS).map(|b| with[b] / without[b] - 1.0).collect();
        println!(
            "{name}: without M {:.4e} {:.4e} {:.4e}, with M {:.4e} {:.4e} {:.4e}, added {:.3} {:.3} {:.3}",
            without[0], without[1], without[2], with[0], with[1], with[2], gain[0], gain[1], gain[2]
        );
        for b in 0..BANDS {
            assert!(
                with[b] >= without[b] && with[b].is_finite(),
                "{name} band {b}"
            );
        }
    }
    // What the gas sends a surface point in full light, `E_g`.
    let (under, f, table) = thin_table();
    let scene = scene_of(under, f, vec![far_light()]);
    let p = at(30.0, 0.0, RADIUS);
    let n = at(30.0, 0.0, 1.0);
    let a = renderer::reference::gas_irradiance(&scene, p, n, 4, 8, quality());
    let b = renderer::reference::gas_irradiance_with(
        &scene,
        p,
        n,
        4,
        8,
        quality(),
        std::slice::from_ref(table),
    );
    println!(
        "E_g in full light: without M {:.4e} {:.4e} {:.4e}, with M {:.4e} {:.4e} {:.4e}",
        a[0], a[1], a[2], b[0], b[1], b[2]
    );
    for c in 0..BANDS {
        assert!(b[c] > a[c]);
    }
}

/// Energy: the light the gas sends out of itself over all directions,
/// with `M`, does not exceed what it takes from the light. The thin gas
/// over the ball, the light along +x: what it takes is the irradiance
/// times the integral over the beam's cross-section of `1 - T` up to the
/// matter or out of the gas; what it sends out is the integral over the
/// gas of `k_s` times the light scattered there (`p E` and `M`) times the
/// share that leaves the gas without meeting matter, over all directions.
/// The gas is the same about the light's axis, so both reduce to
/// integrals over the distance from the axis, and over height and the
/// angle from the light.
#[test]
fn the_gas_sends_out_no_more_than_it_takes() {
    let (under, f, table) = thin_table();
    let light = far_light();
    let scene = scene_of(under, f, vec![light]);
    let top = RADIUS + 1.0e5;
    // Taken: rings of the beam's cross-section, finer toward the rim.
    let rings = 160;
    let mut taken = [0.0; BANDS];
    for k in 0..rings {
        let u0 = k as f64 / rings as f64;
        let u1 = (k + 1) as f64 / rings as f64;
        let (b0, b1) = (top * u0.sqrt().sqrt(), top * u1.sqrt().sqrt());
        let b = 0.5 * (b0 + b1);
        let start = [2.0 * top, 0.0, b];
        let end = if b < RADIUS {
            [(RADIUS * RADIUS - b * b).sqrt(), 0.0, b]
        } else {
            [-2.0 * top, 0.0, b]
        };
        let t = transmittance(&scene, start, end, quality());
        let area = PI * (b1 * b1 - b0 * b0);
        for c in 0..BANDS {
            taken[c] += (1.0 - t[c]) * area;
        }
    }
    // Sent out: heights by the square of an even step, angles from the
    // light, and directions out of each point.
    let (heights, angles, dirs) = (10, 24, 48);
    let mut single = [0.0; BANDS];
    let mut more = [0.0; BANDS];
    for k in 0..heights {
        let (u0, u1) = (k as f64 / heights as f64, (k + 1) as f64 / heights as f64);
        let (h0, h1) = (1.0e5 * u0 * u0, 1.0e5 * u1 * u1);
        let h = 0.5 * (h0 + h1);
        let shell = 4.0 / 3.0 * PI * ((RADIUS + h1).powi(3) - (RADIUS + h0).powi(3));
        for a in 0..angles {
            let c0 = 1.0 - 2.0 * a as f64 / angles as f64;
            let c1 = 1.0 - 2.0 * (a + 1) as f64 / angles as f64;
            let cos = 0.5 * (c0 + c1);
            let x = [
                (RADIUS + h) * cos,
                0.0,
                (RADIUS + h) * (1.0 - cos * cos).sqrt(),
            ];
            let volume = shell * (c0 - c1) / 2.0;
            let g = scene.gas_at(x);
            let e = light_irradiance(&scene, x, &light, quality());
            let m = table.more(x, [1.0, 0.0, 0.0]);
            let mut out_single = [0.0; BANDS];
            let mut out_more = [0.0; BANDS];
            for i in 0..dirs {
                let z = 1.0 - (2.0 * i as f64 + 1.0) / dirs as f64;
                let r = (1.0 - z * z).sqrt();
                let turn = i as f64 * 2.399_963_229_728_653;
                let w = [r * turn.cos(), r * turn.sin(), z];
                let far: [f64; 3] = core::array::from_fn(|n| x[n] + 3.0 * top * w[n]);
                if renderer::reference::first_matter(&scene, x, w, quality()).is_finite() {
                    continue;
                }
                let leave = transmittance(&scene, x, far, quality());
                let weight = 4.0 * PI / dirs as f64;
                for c in 0..BANDS {
                    let ph: f64 = g
                        .layers
                        .iter()
                        .map(|l| l.scattering[c] * gx_core::gas::phase(l.forward, -w[0]))
                        .sum();
                    let ks: f64 = g.layers.iter().map(|l| l.scattering[c]).sum();
                    out_single[c] += weight * leave[c] * ph * e[c];
                    out_more[c] += weight * leave[c] * ks * m[c];
                }
            }
            for c in 0..BANDS {
                single[c] += volume * out_single[c];
                more[c] += volume * out_more[c];
            }
        }
    }
    for c in 0..BANDS {
        println!(
            "band {c}: taken {:.4e} W, sent out once {:.4e}, with M {:.4e} ({:.3} of taken)",
            taken[c],
            single[c],
            single[c] + more[c],
            (single[c] + more[c]) / taken[c]
        );
        assert!(single[c] + more[c] <= taken[c], "band {c}");
        assert!(more[c] > 0.0);
    }
}

/// What the table cannot hold, measured: a second frame between the light
/// and the gas. The table gives `M` at a point times the light the point
/// itself receives past the second frame, so in the second frame's shadow
/// it gives 0 where the light scattered in from the lit gas around the
/// shadow is not, and beside the shadow it gives the full value where the
/// gas around is partly shadowed.
#[test]
fn a_second_frame_in_line_with_the_light_is_what_the_table_cannot_hold() {
    let (under, f, table) = thin_table();
    let x_in = at(20.0, 2.0e4, RADIUS);
    let r_other = 2.0e5;
    let other = tops(OTHER, r_other, 0.0);
    let mut scene = scene_of(under, f, vec![far_light()]);
    // Centered on the line from the light through the first point.
    scene.blockers.push(Blocker {
        placement: Placement::at([2.0e7, 0.0, x_in[2]]),
        matter: Matter::Surface(other),
    });
    let x_out = at(20.0 + 6.0, 2.0e4, RADIUS);
    for (name, x) in [("in the shadow", x_in), ("beside it", x_out)] {
        let r = scattered_more(&scene, x, None, WALKS, 23, quality());
        let rest_e = light_irradiance(&scene, x, &far_light(), quality());
        let per = table.more(x, [1.0, 0.0, 0.0]);
        let est: [f64; BANDS] = core::array::from_fn(|b| per[b] * rest_e[b]);
        println!(
            "second frame, {name}: reference {:.4e} {:.4e} {:.4e} (+- {:.1e} {:.1e} {:.1e}) table {:.4e} {:.4e} {:.4e}",
            r.more[0], r.more[1], r.more[2], r.error[0], r.error[1], r.error[2], est[0], est[1], est[2]
        );
        if name == "in the shadow" {
            assert_eq!(est, [0.0; BANDS]);
            assert!(r.more.iter().all(|&m| m > 0.0));
        }
    }
}
