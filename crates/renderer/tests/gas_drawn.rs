//! Gas tiles drawn on the GPU (`rendering.md` section 9 items 1 to 3),
//! headless against the reference computation
//! (`renderer::reference::march_line`) on synthetic matter built here: a
//! ball and a flattened body with uneven tops, each with surface matter
//! drawn under two made-up gas layers that share the space
//! (`matter-format.md` 14.5), lit by one far light. Every value is made
//! up.
//!
//! Each scene is drawn with its gas, and with the gas itself not drawn
//! (`Headless::set_gas_drawn`; the surfaces still lit under it, section 9
//! item 4). A pixel's radiance with gas is compared with the reference's
//! `L + T_v L_behind`, `L` and `T_v` from `march_line` along the line the
//! pixel's center sees (up to the first matter) and `L_behind` the pixel
//! drawn with the gas not drawn, so the comparison is of what the gas pass
//! adds and takes away.

use gx_core::gas::{GasTile, BANDS};
use gx_core::key::{CellKey, SurfaceKey, SURFACE_FACES};
use gx_core::surface::{TILE_VERTICES, VERTEX_COUNT};
use gx_core::units::Vec3;
use renderer::blockers::{choose, CoarseMatter, LitFrame, Placed};
use renderer::extract::{SurfaceMesh, SurfaceVertex};
use renderer::gas::{GasField, GasGpu};
use renderer::light::{PointLight, MAX_LIGHTS};
use renderer::reference::{self, GasFrame, Light, Placement, Quality, Scene as RefScene, Tops};
use renderer::render::headless::Headless;
use renderer::render::scene::{GasDraw, MeshMode, Scene, SurfaceDraw};
use std::sync::Arc;

/// The frame with gas.
const BODY: u64 = 4;
/// The light's frame.
const LIGHT_FRAME: u64 = 9;
/// The frame of a second ball of matter ([`Body::other`]).
const OTHER: u64 = 5;
/// The frame of the first of [`Second`]'s lights (the next ones follow).
const SECOND_FRAME: u64 = 10;
/// Pixels a side.
const SIZE: u32 = 96;
/// Vertical field of view, radians.
const FOV: f32 = 0.9;
/// The body's radius in x and y, meters.
const RADIUS: f64 = 6.0e5;
/// The light's distance, meters, disc radius, and intensity per band.
const LIGHT_DISTANCE: f64 = 1.0e11;
const LIGHT_RADIUS: f64 = 5.0e8;
const INTENSITY: [f64; 3] = [2.0e25, 2.2e25, 2.4e25];
/// Frames timed while a light turns (the GPU timer keeps the latest 300,
/// so the first frame, which makes the grid whole, falls outside them).
const TURNING_FRAMES: usize = 300;
/// Renders (two frames each) timed for the steady cost of a place.
const STEADY_RENDERS: usize = 30;
/// The most a pixel may differ from the reference: 5 percent.
const TOLERANCE: f64 = 0.05;

type V3 = [f64; 3];

fn norm(v: V3) -> V3 {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / l)
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// One made-up gas layer.
struct Layer {
    attenuation: [f32; 3],
    albedo: [f32; 3],
    forward: f32,
    temperature: f32,
    heights: Vec<f32>,
    density: Vec<f32>,
}

/// The two gases (`matter-format.md` 14.5): one whose attenuation rises
/// toward the short band and falls off quickly with height, one grey and
/// sending light forward.
fn gases() -> Vec<Layer> {
    vec![
        Layer {
            attenuation: [2.0e-5, 5.0e-5, 1.2e-4],
            albedo: [0.95, 0.95, 0.95],
            forward: 0.0,
            temperature: 210.0,
            heights: vec![0.0, 1.0e4, 2.0e4, 4.0e4],
            density: vec![0.5, 0.143, 0.041, 0.0034],
        },
        Layer {
            attenuation: [3.0e-4, 3.0e-4, 3.0e-4],
            albedo: [0.85, 0.85, 0.85],
            forward: 0.6,
            temperature: 260.0,
            heights: vec![0.0, 6.0e3, 3.0e4],
            density: vec![0.02, 0.01, 0.0],
        },
    ]
}

/// The body's tops, meters above its ellipsoid, at vertex `(i, j)` of
/// `face`.
type TopFn = fn(u8, usize, usize) -> f32;

fn flat(_: u8, _: usize, _: usize) -> f32 {
    0.0
}

fn uneven(face: u8, i: usize, j: usize) -> f32 {
    let x = i as f32 / 64.0;
    let y = j as f32 / 64.0;
    700.0 * (x * 6.0 + f32::from(face)).sin() * (y * 5.0).cos() + 300.0
}

/// The body: radii, tops, and the gas over it.
struct Body {
    radius_z: f64,
    top: TopFn,
    layers: Vec<usize>,
    /// A second frame of matter without gas: a ball's center from the
    /// body's center, root axes, and its radius.
    other: Option<(V3, f64)>,
}

fn grid(top: TopFn, face: u8) -> Vec<f32> {
    (0..VERTEX_COUNT)
        .map(|n| top(face, n % TILE_VERTICES, n / TILE_VERTICES))
        .collect()
}

fn field(body: &Body, tops: &Arc<Tops>) -> GasField {
    field_with(body, tops, None)
}

/// [`field`], every layer's albedo `albedo` if given.
fn field_with(body: &Body, tops: &Arc<Tops>, albedo: Option<[f32; 3]>) -> GasField {
    let mut f = GasField::new(BODY, RADIUS, body.radius_z);
    let all = gases();
    for &n in &body.layers {
        let l = &all[n];
        for face in 0..SURFACE_FACES {
            let mut density = Vec::with_capacity(l.heights.len() * VERTEX_COUNT);
            for d in &l.density {
                density.extend(std::iter::repeat_n(*d, VERTEX_COUNT));
            }
            f.insert(
                n,
                Arc::new(GasTile {
                    key: SurfaceKey::new(BODY, face, 0, 0, 0).unwrap(),
                    attenuation: l.attenuation,
                    albedo: albedo.unwrap_or(l.albedo),
                    forward: l.forward,
                    temperature: l.temperature,
                    heights: l.heights.clone(),
                    density,
                }),
            );
        }
    }
    f.set_tops(Arc::clone(tops));
    f
}

/// The point of the body's tops in direction `u` (frame axes) from its
/// center, found by bisection on the reference's tops.
fn top_point(body: &Body, tops: &Tops, u: V3) -> V3 {
    let (mut lo, mut hi) = (0.5 * RADIUS.min(body.radius_z), 2.0 * RADIUS);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let p = u.map(|x| x * mid);
        let (face, s, t, h) = renderer::gas::place(p, RADIUS, body.radius_z).unwrap();
        let top = tops.finest_top(face, s, t).unwrap();
        if h > top {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    u.map(|x| x * 0.5 * (lo + hi))
}

/// [`mesh`], made once per body shape (its radius and tops).
fn cached_mesh(body: &Body, tops: &Tops) -> Arc<SurfaceMesh> {
    type Held = Vec<(u64, usize, Arc<SurfaceMesh>)>;
    static HELD: std::sync::Mutex<Held> = std::sync::Mutex::new(Vec::new());
    let key = (body.radius_z.to_bits(), body.top as usize);
    let mut held = HELD.lock().unwrap();
    if let Some((_, _, m)) = held.iter().find(|(r, t, _)| (*r, *t) == key) {
        return Arc::clone(m);
    }
    let m = mesh(body, tops);
    held.push((key.0, key.1, Arc::clone(&m)));
    m
}

/// The body's surface as a mesh of its tops (frame coordinates).
fn mesh(body: &Body, tops: &Tops) -> Arc<SurfaceMesh> {
    let (nu, nv) = (256usize, 128usize);
    let mut positions = Vec::new();
    let mut vertices = Vec::new();
    for j in 0..=nv {
        let lat = std::f64::consts::PI * (j as f64 / nv as f64 - 0.5);
        for i in 0..=nu {
            let lon = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            let u = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
            let p = top_point(body, tops, u);
            positions.push(p);
            vertices.push(SurfaceVertex {
                normal: norm(p).map(|v| v as f32),
                albedo: [0.3, 0.3, 0.3],
                roughness: 0.9,
                temperature: 0.0,
                state: 1,
                density: 1.0e3,
            });
        }
    }
    let mut indices = Vec::new();
    let row = (nu + 1) as u32;
    for j in 0..nv as u32 {
        for i in 0..nu as u32 {
            let a = j * row + i;
            indices.extend([a, a + 1, a + row + 1, a, a + row + 1, a + row]);
        }
    }
    let r = 2.0 * RADIUS;
    Arc::new(SurfaceMesh {
        key: CellKey::new(BODY, 0, 0, 0, 0).unwrap(),
        origin: Vec3::zero(),
        positions,
        vertices,
        indices,
        bounds_min: [-r, -r, -r],
        bounds_max: [r, r, r],
    })
}

/// A camera at the scene's origin looking along `forward`, the body's
/// center at `center`, the light in direction `light` from the camera.
struct View {
    center: V3,
    forward: V3,
    light: V3,
}

struct Drawn {
    scene: Scene,
    reference: RefScene,
    right: V3,
    up: V3,
}

fn build(body: &Body, view: &View, with_gas: bool) -> Drawn {
    build_with(body, view, with_gas, &[])
}

/// A second light, as R8 gives a reflected light (`light::choose_frame_lights`):
/// its own direction and distance from the camera, disc radius, and
/// intensity, and the share of it the body's frame receives
/// (`Scene::light_shares`; the reference is given the intensity times the
/// share).
struct Second {
    dir: V3,
    distance: f64,
    radius: f64,
    intensity: [f64; 3],
    share: f32,
}

/// [`build`], with `second` as the scene's further lights (up to seven).
fn build_with(body: &Body, view: &View, with_gas: bool, second: &[Second]) -> Drawn {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t = Tops::new(BODY, RADIUS, body.radius_z);
    let faces: [Option<Vec<f32>>; 6] = core::array::from_fn(|f| Some(grid(body.top, f as u8)));
    for face in 0..SURFACE_FACES {
        t.insert_grid(
            SurfaceKey::new(BODY, face, 0, 0, 0).unwrap(),
            grid(body.top, face),
        );
    }
    let tops = Arc::new(t);
    let light = view.light.map(|v| v * LIGHT_DISTANCE);
    let l32 = light.map(|v| v as f32);
    let mut lights = [[0.0; 3]; MAX_LIGHTS];
    lights[0] = l32;
    let more: Vec<V3> = second
        .iter()
        .map(|l| l.dir.map(|v| v * l.distance))
        .collect();
    for (slot, p) in lights.iter_mut().skip(1).zip(&more) {
        *slot = p.map(|v| v as f32);
    }
    let placed = Placed {
        matter: Arc::new(CoarseMatter::tops(BODY, RADIUS, body.radius_z, &faces).unwrap()),
        origin: view.center,
        rotation: identity,
    };
    let lit = LitFrame {
        frame_id: BODY,
        center: view.center,
        radius: RADIUS * 1.1,
        rotation: identity,
        lights: std::iter::once(light).chain(more.iter().copied()).collect(),
    };
    let mut matter = vec![placed];
    if let Some((from, radius)) = body.other {
        let level: [Option<Vec<f32>>; 6] = core::array::from_fn(|_| Some(vec![0.0; VERTEX_COUNT]));
        matter.push(Placed {
            matter: Arc::new(CoarseMatter::tops(OTHER, radius, radius, &level).unwrap()),
            origin: core::array::from_fn(|k| view.center[k] + from[k]),
            rotation: identity,
        });
    }
    let frames: Vec<u64> = (0..=second.len() as u64)
        .map(|n| {
            if n == 0 {
                LIGHT_FRAME
            } else {
                SECOND_FRAME + n - 1
            }
        })
        .collect();
    let radii: Vec<f64> = std::iter::once(LIGHT_RADIUS)
        .chain(second.iter().map(|l| l.radius))
        .collect();
    let shade = choose(&matter, &[lit], &frames, &radii);
    let f = field(body, &tops);
    let gas = if with_gas && !body.layers.is_empty() {
        vec![GasDraw {
            gas: Arc::new(GasGpu::pack(&f).unwrap()),
            origin: view.center,
            rotation: identity,
            lights,
            low: f64::from(
                (0..SURFACE_FACES)
                    .flat_map(|face| grid(body.top, face))
                    .fold(f32::MAX, f32::min),
            ),
        }]
    } else {
        Vec::new()
    };
    let forward = norm(view.forward);
    let right = norm(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    // Root into camera axes: the rows are right, up, and back.
    let mut view_rotation = [[0.0f32; 4]; 4];
    for (c, col) in view_rotation.iter_mut().take(3).enumerate() {
        *col = [right[c] as f32, up[c] as f32, -forward[c] as f32, 0.0];
    }
    view_rotation[3][3] = 1.0;
    let reference = RefScene {
        blockers: shade.reference_blockers(),
        gas: if body.layers.is_empty() {
            Vec::new()
        } else {
            vec![GasFrame {
                placement: Placement::at(view.center),
                field: f,
            }]
        },
        lights: std::iter::once(Light {
            position: light,
            radius: LIGHT_RADIUS,
            intensity: INTENSITY,
        })
        .chain(second.iter().zip(&more).map(|(l, &p)| Light {
            position: p,
            radius: l.radius,
            intensity: l.intensity.map(|v| v * f64::from(l.share)),
        }))
        .collect(),
    };
    let mut light_shares = std::collections::BTreeMap::new();
    if !second.is_empty() {
        let mut shares = [0.0f32; MAX_LIGHTS];
        shares[0] = 1.0;
        for (slot, l) in shares.iter_mut().skip(1).zip(second) {
            *slot = l.share;
        }
        light_shares.insert(BODY, shares);
    }
    let scene = Scene {
        light_shares,
        mesh_mode: MeshMode::Surfaces,
        markers: Vec::new(),
        lines: Vec::new(),
        surfaces: vec![SurfaceDraw {
            mesh: cached_mesh(body, &tops),
            offset: view.center.map(|v| v as f32),
            rotation: identity.map(|c| c.map(|v| v as f32)),
            weight: 1.0,
            lights,
        }],
        tiles: Vec::new(),
        volumes: Vec::new(),
        sprites: Vec::new(),
        lights: std::iter::once(PointLight {
            frame_id: LIGHT_FRAME,
            position: l32,
            intensity: INTENSITY.map(|v| v as f32),
        })
        .chain(
            second
                .iter()
                .zip(&more)
                .zip(1u64..)
                .map(|((l, p), n)| PointLight {
                    frame_id: SECOND_FRAME + n - 1,
                    position: p.map(|v| v as f32),
                    intensity: l.intensity.map(|v| v as f32),
                }),
        )
        .collect(),
        view_rotation,
        near: 1.0,
        fov_y: FOV,
        inside: None,
        shade,
        gas,
    };
    Drawn {
        scene,
        reference,
        right,
        up,
    }
}

/// The unit direction the center of pixel `(i, j)` sees, as the gas pass
/// makes it.
fn pixel_dir(d: &Drawn, forward: V3, i: u32, j: u32) -> V3 {
    picture_dir(d, forward, f64::from(i) + 0.5, f64::from(j) + 0.5)
}

/// The unit direction the camera sees at the place `(px, py)` of the
/// picture, pixels from its top left corner.
fn picture_dir(d: &Drawn, forward: V3, px: f64, py: f64) -> V3 {
    let t = f64::from(0.5 * FOV).tan();
    let x = px / f64::from(SIZE) * 2.0 - 1.0;
    let y = 1.0 - py / f64::from(SIZE) * 2.0;
    let f = norm(forward);
    norm(core::array::from_fn(|k| {
        f[k] + d.right[k] * x * t + d.up[k] * y * t
    }))
}

struct Compared {
    worst: f64,
    compared: usize,
    gas_pixels: usize,
}

/// True when the edge of the matter crosses pixel `(i, j)`: of the lines
/// through its four corners, some meet the matter and some do not. The
/// surface pass draws a mesh of the tops whose triangles lie up to their
/// chord's sag (about 45 m here) below the reference's tops, so at such a
/// pixel the two need not agree on whether its center's line meets the
/// matter at all; the comparison is of what the gas adds and takes away,
/// and is made on both sides of the edge, not across it.
fn on_the_edge(d: &Drawn, forward: V3, i: u32, j: u32, quality: Quality) -> bool {
    let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    let hits = corners.map(|(x, y)| {
        let dir = picture_dir(d, forward, f64::from(i) + x, f64::from(j) + y);
        reference::first_matter(&d.reference, [0.0; 3], dir, quality).is_finite()
    });
    hits.iter().any(|&h| h) && !hits.iter().all(|&h| h)
}

/// Renders `scene` until the gas pass asks for no more frames (its
/// clearance map and surface lookup are made a part a frame), so a
/// picture read after it is of what is made whole.
fn settled(gpu: &mut Headless, scene: &Scene) {
    gpu.render(scene, None).unwrap();
    for _ in 0..4000 {
        if !gpu.gas_pending() {
            break;
        }
        gpu.render(scene, None).unwrap();
    }
    assert!(!gpu.gas_pending(), "the gas pass's parts are done");
}

/// Draws `body` from `view` with its gas drawn and not and compares every
/// `stride`-th pixel with the reference, but for the pixels the edge of
/// the matter crosses ([`on_the_edge`]).
fn compare(name: &str, body: &Body, view: &View, stride: u32) -> Compared {
    let mut pixels = Vec::new();
    for j in (stride / 2..SIZE).step_by(stride as usize) {
        for i in (stride / 2..SIZE).step_by(stride as usize) {
            pixels.push((i, j));
        }
    }
    compare_at(name, body, view, &pixels)
}

/// [`compare`] at the pixels `pixels`.
fn compare_at(name: &str, body: &Body, view: &View, pixels: &[(u32, u32)]) -> Compared {
    compare_with(name, body, view, pixels, &[], false)
}

/// [`compare_at`] with a second light ([`build_with`]).
fn compare_with(
    name: &str,
    body: &Body,
    view: &View,
    pixels: &[(u32, u32)],
    second: &[Second],
    more: bool,
) -> Compared {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    // `M` left out: single scattering, as the reference `march_line`
    // gives it; with `M`, the reference is `march_line_with` given the
    // GPU's own table (its values read back into the CPU's form).
    gpu.set_more(more);
    let with = build_with(body, view, true, second);
    // The picture behind: the surfaces lit under the gas as they are
    // drawn with it (section 9 item 4), the gas itself not drawn.
    gpu.set_gas_drawn(false);
    settled(&mut gpu, &with.scene);
    let behind = gpu.read_radiance().unwrap();
    gpu.set_gas_drawn(true);
    gpu.render(&with.scene, None).unwrap();
    if more {
        // A few frames more, so the exposure is that of the picture with
        // its gas (M brightens a limb past what the picture behind's
        // exposure keeps in range).
        for _ in 0..8 {
            gpu.render(&with.scene, None).unwrap();
        }
    }
    assert_eq!(gpu.stats().gas, usize::from(!body.layers.is_empty()));
    eprintln!("{name}: {:?}", gpu.stats().gas_work);
    let drawn = gpu.read_radiance().unwrap();
    let mut tables = Vec::new();
    if more && !body.layers.is_empty() {
        let made = gpu
            .read_more_table(BODY)
            .unwrap()
            .expect("the table of M is made");
        let g = &with.reference.gas[0];
        let tops = match &with.reference.blockers[0].matter {
            reference::Matter::Surface(t) => Arc::clone(t),
            _ => panic!("the body's tops"),
        };
        let mut t =
            renderer::multiple::Table::new(&g.field, Some(&tops), renderer::multiple::GPU_SIZE)
                .expect("gas");
        for (n, v) in made.iter().enumerate() {
            t.set_value(n, v.map(f64::from));
        }
        tables.push(t);
    }
    // The reference's own disc points (`reference::DISC_ERROR`): with 64
    // the share of the disc is off by up to 0.03, and across another
    // frame's partly hidden band that alone moved a pixel's reference by
    // 0.05 of the scale.
    let quality = Quality::default();
    let mut out = Compared {
        worst: 0.0,
        compared: 0,
        gas_pixels: 0,
    };
    // A floor of the bound: 5 percent of the brightest radiance the
    // reference gives in the picture, so a pixel the gas leaves near black
    // is judged on the scale of the light it would get unhidden.
    let mut wanted = Vec::new();
    let mut edge = 0;
    for &(i, j) in pixels {
        {
            if on_the_edge(&with, view.forward, i, j, quality) {
                edge += 1;
                continue;
            }
            let dir = pixel_dir(&with, view.forward, i, j);
            let len = reference::first_matter(&with.reference, [0.0; 3], dir, quality);
            let line =
                reference::march_line_with(&with.reference, [0.0; 3], dir, len, quality, &tables);
            let b = behind.pixel(i, j);
            let want: [f64; BANDS] = core::array::from_fn(|k| {
                line.radiance[k] + line.transmittance[k] * f64::from(b[k])
            });
            if line.transmittance.iter().any(|&t| t < 0.999) {
                out.gas_pixels += 1;
            }
            wanted.push((i, j, want));
        }
    }
    let scale = (wanted.iter())
        .flat_map(|(_, _, w)| w.iter().copied())
        .fold(0.0f64, f64::max);
    let mut failed = Vec::new();
    for (i, j, want) in wanted {
        let got = drawn.pixel(i, j);
        for k in 0..BANDS {
            let off = (f64::from(got[k]) - want[k]).abs() / want[k].max(0.2 * scale);
            out.worst = out.worst.max(off);
            if off > TOLERANCE {
                failed.push(format!(
                    "pixel {i} {j} band {k}: reference {:.4}, GPU {:.4} (without gas {:.4})",
                    want[k],
                    got[k],
                    behind.pixel(i, j)[k]
                ));
            }
        }
        out.compared += 1;
    }
    assert!(
        failed.is_empty(),
        "{name}: {} of {} differ by more than {TOLERANCE} ({edge} on the edge of the matter not judged), largest {:.4}:\n{}",
        failed.len(),
        3 * out.compared,
        out.worst,
        failed.join("\n")
    );
    eprintln!(
        "{name}: {} pixels, {} through gas, {edge} on the edge of the matter not judged, largest error {:.4}",
        out.compared, out.gas_pixels, out.worst
    );
    out
}

fn ball() -> Body {
    Body {
        radius_z: RADIUS,
        top: flat,
        layers: vec![0, 1],
        other: None,
    }
}

/// Two lights of different disc radii and intensities (the second as R8
/// gives a reflected light: a share of it, its own disc radius), from
/// outside through the rim on the side the first light does not reach
/// (the body hides it): the second alone lights the gas there.
#[test]
fn a_second_light_alone_lights_the_rim_and_matches_the_reference() {
    let center = [0.0, 0.0, -3.0 * RADIUS];
    let rim = [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS];
    let view = View {
        center,
        forward: rim,
        light: norm([-1.0, 0.1, 0.3]),
    };
    let second = Second {
        dir: norm([1.0, 0.1, -3.0]),
        distance: 4.0e10,
        radius: 2.0e8,
        intensity: [1.0e25, 0.8e25, 0.5e25],
        share: 0.6,
    };
    let mut pixels = Vec::new();
    for j in (4..SIZE).step_by(8) {
        for i in (4..SIZE).step_by(8) {
            pixels.push((i, j));
        }
    }
    let c = compare_with(
        "a second light alone",
        &ball(),
        &view,
        &pixels,
        &[second],
        false,
    );
    assert!(c.gas_pixels > 0);
}

/// Seven further lights, as R8 gives reflected lights, of very different
/// strengths: what each delivers to the body, beside the first light's,
/// `fractions`; their own directions, disc radii, and shares.
fn weaker_lights(fractions: &[f64]) -> Vec<Second> {
    // The first light delivers INTENSITY / LIGHT_DISTANCE^2.
    let distance = 3.0e10;
    let scale = (distance / LIGHT_DISTANCE).powi(2);
    (fractions.iter().enumerate())
        .map(|(n, &f)| {
            let a = 0.9 * n as f64 + 0.3;
            let share = if n % 2 == 0 { 1.0 } else { 0.5 };
            Second {
                dir: norm([a.cos(), a.sin(), 0.4 - 0.1 * n as f64]),
                distance,
                radius: 1.0e8 * (1.0 + n as f64),
                intensity: INTENSITY.map(|v| v * f * scale / share),
                share: share as f32,
            }
        })
        .collect()
}

/// Eight lights of very different strengths (the first, then seven as R8
/// gives reflected lights delivering 0.3 of it down to a millionth), the
/// whole frame in view with the first light across, so it is hidden over
/// the side turned from it: lights are taken strongest first and the rest
/// skipped only where they cannot matter (`render::gas_pass`, "Many
/// lights"), against the reference given all eight.
#[test]
fn eight_lights_of_very_different_strengths_match_the_reference() {
    let far = [0.0, -4.0 * RADIUS, 0.0];
    let view = View {
        center: far,
        forward: far,
        light: norm([1.0, 0.0, 0.2]),
    };
    let more = weaker_lights(&[0.3, 0.05, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6]);
    let mut pixels = Vec::new();
    for j in (2..SIZE).step_by(4) {
        for i in (2..SIZE).step_by(4) {
            pixels.push((i, j));
        }
    }
    let c = compare_with("eight lights", &ball(), &view, &pixels, &more, false);
    assert!(c.gas_pixels > 0);
}

/// Light scattered more than once (`rendering.md` section 9 items 1 and 6)
/// in the picture: from inside the gas looking level, the rim from outside
/// (away from the light: toward it, M brightens the limb past what the
/// radiance target holds at the exposure of a view mostly of empty space,
/// 60000 pre-exposed, and the pixel is clipped there), and the side turned
/// from the light, each against
/// `reference::march_line_with` given the GPU's own table of `M` (checked
/// against the CPU's in `the_table_of_m_matches_the_cpu_on_the_ball`).
#[test]
fn pictures_with_light_scattered_more_than_once_match_the_reference() {
    let inside = [-(RADIUS + 1.0e3), 0.0, 0.0];
    let center = [0.0, 0.0, -3.0 * RADIUS];
    let rim = [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS];
    let far = [0.0, -4.0 * RADIUS, 0.0];
    let views = [
        (
            "with M, level from inside",
            inside,
            [0.0, 1.0, 0.0],
            norm([0.5, 1.0, 0.3]),
        ),
        (
            "with M, the rim away from the light",
            center,
            rim,
            norm([0.3, 1.0, 0.5]),
        ),
        (
            "with M, the side turned from the light",
            far,
            far,
            norm([1.0, 0.0, 0.2]),
        ),
    ];
    // M is there: the level view from inside is brighter with it.
    {
        let view = View {
            center: inside,
            forward: [0.0, 1.0, 0.0],
            light: norm([0.5, 1.0, 0.3]),
        };
        let d = build(&ball(), &view, true);
        let mut lit = Vec::new();
        for more in [true, false] {
            let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
            gpu.set_more(more);
            settled(&mut gpu, &d.scene);
            lit.push(gpu.read_radiance().unwrap().pixel(SIZE / 2, SIZE / 2));
        }
        eprintln!(
            "level from inside, the middle pixel: with M {:?}, without {:?}",
            lit[0], lit[1]
        );
        assert!(lit[0][2] > 1.05 * lit[1][2], "M adds light");
    }
    let mut failed = Vec::new();
    for (name, center, forward, light) in views {
        let view = View {
            center,
            forward,
            light,
        };
        let mut pixels = Vec::new();
        for j in (4..SIZE).step_by(8) {
            for i in (4..SIZE).step_by(8) {
                pixels.push((i, j));
            }
        }
        let r = std::panic::catch_unwind(|| compare_with(name, &ball(), &view, &pixels, &[], true));
        if r.is_err() {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Gas that scatters nothing (albedo 0): its `M` is 0, and the picture
/// with `M` is bit for bit the picture with it left out.
#[test]
fn gas_that_scatters_nothing_draws_the_same_with_m() {
    let body = ball();
    let mut t = Tops::new(BODY, RADIUS, body.radius_z);
    for face in 0..SURFACE_FACES {
        t.insert_grid(
            SurfaceKey::new(BODY, face, 0, 0, 0).unwrap(),
            grid(body.top, face),
        );
    }
    let tops = Arc::new(t);
    let dark = Arc::new(GasGpu::pack(&field_with(&body, &tops, Some([0.0; 3]))).unwrap());
    let view = View {
        center: [-(RADIUS + 1.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([0.5, 1.0, 0.3]),
    };
    let mut d = build(&body, &view, true);
    d.scene.gas[0].gas = Arc::clone(&dark);
    let mut pictures = Vec::new();
    for more in [true, false] {
        let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
        gpu.set_more(more);
        settled(&mut gpu, &d.scene);
        if more {
            let table = gpu.read_more_table(BODY).unwrap().expect("made");
            assert!(table.iter().all(|v| v.iter().all(|&m| m == 0.0)), "M is 0");
        }
        pictures.push(gpu.read_radiance().unwrap());
    }
    for j in 0..SIZE {
        for i in 0..SIZE {
            assert_eq!(
                pictures[0].pixel(i, j),
                pictures[1].pixel(i, j),
                "pixel {i} {j}"
            );
        }
    }
}

/// Lines through the rim from outside, toward the light and away from it.
#[test]
fn lines_through_the_rim_from_outside_match_the_reference() {
    let center = [0.0, 0.0, -3.0 * RADIUS];
    let rim = [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS];
    for (name, light) in [
        ("rim toward the light", norm([1.0, 0.1, -3.0])),
        ("rim away from the light", norm([0.3, 1.0, 0.5])),
    ] {
        let c = compare(
            name,
            &ball(),
            &View {
                center,
                forward: rim,
                light,
            },
            8,
        );
        assert!(c.gas_pixels > 0, "{name}: some lines cross the gas");
    }
}

/// From inside the gas near the surface: looking up, level, and down to
/// the surface, with the light ahead and behind.
#[test]
fn lines_from_inside_the_gas_match_the_reference() {
    // The camera 2 km above the top, over the body's +x side.
    let center = [-(RADIUS + 2.0e3), 0.0, 0.0];
    for (name, forward) in [
        ("up", [0.4, 0.0, 1.0]),
        ("level", [0.0, 1.0, 0.0]),
        ("down", [0.6, 1.0, 0.0]),
    ] {
        for (side, light) in [
            ("light ahead", norm([0.5, 1.0, 0.3])),
            ("light behind", norm([0.6, -1.0, -0.2])),
        ] {
            let c = compare(
                &format!("{name}, {side}"),
                &ball(),
                &View {
                    center,
                    forward,
                    light,
                },
                12,
            );
            assert!(c.gas_pixels > 0);
        }
    }
}

/// A flattened body with uneven tops, from outside, with the light low
/// over the rim: the side turned from the light and the band where its
/// disc is partly hidden.
#[test]
fn a_flattened_body_with_uneven_tops_matches_the_reference() {
    let body = Body {
        radius_z: 0.8 * RADIUS,
        top: uneven,
        layers: vec![0, 1],
        other: None,
    };
    let center = [0.0, -0.5 * RADIUS, -2.6 * RADIUS];
    let c = compare(
        "flattened, terminator",
        &body,
        &View {
            center,
            forward: center,
            light: norm([1.0, 0.0, -0.1]),
        },
        6,
    );
    assert!(c.gas_pixels > 0);
}

/// Hiding a gas layer: the other alone is drawn, as the reference with
/// that layer alone; with both hidden nothing is drawn and the picture is
/// the one without gas.
#[test]
fn a_hidden_gas_layer_is_not_drawn() {
    let view = View {
        center: [0.0, 0.0, -3.0 * RADIUS],
        forward: [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS],
        light: norm([0.3, 1.0, 0.5]),
    };
    for layers in [vec![0], vec![1]] {
        let body = Body {
            radius_z: RADIUS,
            top: flat,
            layers,
            other: None,
        };
        compare("one layer shown", &body, &view, 12);
    }
    let none = Body {
        radius_z: RADIUS,
        top: flat,
        layers: Vec::new(),
        other: None,
    };
    let c = compare("no layer shown", &none, &view, 12);
    assert_eq!(c.gas_pixels, 0);
}

/// A frame without gas draws as before: no gas pass is begun, and the
/// radiance is the same as with the pass never built into the frame.
#[test]
fn a_frame_without_gas_draws_as_before() {
    let view = View {
        center: [0.0, 0.0, -3.0 * RADIUS],
        forward: [0.0, 0.0, -1.0],
        light: norm([0.3, 1.0, 0.5]),
    };
    let d = build(&ball(), &view, false);
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    // Single scattering, as the reference `march_line` gives it.
    gpu.set_more(false);
    settled(&mut gpu, &d.scene);
    let a = gpu.read_radiance().unwrap();
    assert_eq!(gpu.stats().gas, 0);
    settled(&mut gpu, &d.scene);
    let b = gpu.read_radiance().unwrap();
    for j in 0..SIZE {
        for i in 0..SIZE {
            assert_eq!(a.pixel(i, j), b.pixel(i, j));
        }
    }
}

/// The GPU time of the gas pass at 1280 x 720 (`rendering.md` section 5,
/// target 4 ms) from five places: near the surface looking level, looking
/// down, several radii away with the whole frame in the picture, with the
/// rim against empty space, and inside the gas at mid height looking
/// toward a light at the horizon. Each place is drawn with and without
/// its gas; the difference of the 95th percentiles is the pass's time.
#[test]
fn the_gpu_time_of_the_gas_pass_is_measured() {
    let near = [-(RADIUS + 2.0e3), 0.0, 0.0];
    // Off the frame's z axis: the test's view takes its right from the
    // forward and frame z, which must not be parallel.
    let far = [0.0, -4.0 * RADIUS, 0.0];
    let light = norm([0.5, 1.0, 0.3]);
    // Inside the gas at half its highest height, looking level toward a
    // light at the dip of the horizon there: the edge of the lit side and
    // the band where the disc is partly hidden fill the view, so most
    // step samples evaluate V themselves.
    let mid = 2.0e4;
    let dip = (2.0 * mid / RADIUS).sqrt();
    let places = [
        ("near, level", near, [0.0, 1.0, 0.0], light),
        ("near, down", near, [0.6, 1.0, 0.0], light),
        ("whole frame", far, far, light),
        (
            "rim",
            [0.0, 0.0, -3.0 * RADIUS],
            [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS],
            light,
        ),
        (
            "mid height, toward the edge of the lit side",
            [-(RADIUS + mid), 0.0, 0.0],
            [0.0, 1.0, 0.0],
            norm([-dip, 1.0, 0.0]),
        ),
    ];
    for (name, center, forward, light) in places {
        let view = View {
            center,
            forward,
            light,
        };
        let mut times = Vec::new();
        let mut turning = (None, None);
        // With the gas and M, with the gas and M left out, without the gas.
        for (with_gas, more) in [(true, true), (true, false), (false, true)] {
            let d = build(&ball(), &view, with_gas);
            if with_gas && more {
                // A light turning by 3/512 rad about the frame's z axis and
                // back on every other render, so the light grid is always
                // being made again (over several frames, the old one
                // serving) under the same light:
                // the worst single frame of the latest TURNING_FRAMES, after
                // the grid was first made whole outside them.
                let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
                let packed = Arc::clone(&d.scene.gas[0].gas);
                // The table of M made first (it is not made again when a
                // light turns).
                settled(&mut gpu, &d.scene);
                for n in 0..TURNING_FRAMES / 2 + 4 {
                    let (sn, cs) = ((n % 2) as f64 * 3.0 / 512.0).sin_cos();
                    let turned = View {
                        center,
                        forward,
                        light: [
                            light[0] * cs - light[1] * sn,
                            light[0] * sn + light[1] * cs,
                            light[2],
                        ],
                    };
                    let mut t = build(&ball(), &turned, true);
                    t.scene.gas[0].gas = Arc::clone(&packed);
                    gpu.render(&t.scene, None).unwrap();
                }
                turning = (gpu.frame_times().gpu_p95_ms, gpu.gpu_worst_ms());
            }
            let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
            gpu.set_more(more);
            // The steady cost, once everything made a part a frame is made:
            // enough frames that the 95th percentile is not the first
            // frame's (each render draws two frames).
            settled(&mut gpu, &d.scene);
            for _ in 0..STEADY_RENDERS {
                gpu.render(&d.scene, None).unwrap();
            }
            if with_gas && more {
                let w = gpu.stats().gas_work;
                eprintln!(
                    "1280x720 {name}: lattice cell {} px, {} slices, {} cells, {} marched, {} step samples, {} reads per step sample",
                    w.cell, w.slices, w.cells, w.marched, w.step_samples, w.reads_per_sample
                );
                assert!(w.step_samples <= renderer::render::gas_pass::STEP_LIMIT);
            }
            times.push(gpu.frame_times());
        }
        eprintln!(
            "1280x720 {name}: GPU p95 with gas {:?} ms (M left out {:?} ms), without {:?} ms; a light turning: p95 {:?} ms, worst frame {:?} ms (timed: {}, adapter: {})",
            times[0].gpu_p95_ms,
            times[1].gpu_p95_ms,
            times[2].gpu_p95_ms,
            turning.0,
            turning.1,
            times[0].gpu_timed,
            Headless::new(4, 4, None)
                .expect("a GPU adapter")
                .adapter_name()
        );
    }
}

/// The GPU time of the gas pass at 1280 x 720 with 1, 2, and 8 lights in
/// use (the further ones as R8 gives reflected lights: their own disc
/// radii, half their intensity received), near the surface looking level
/// and with the whole frame in the picture: each drawn with and without
/// its gas once its clearance map and surface lookup are made, the 95th
/// percentiles.
#[test]
fn the_gpu_time_with_more_lights_is_measured() {
    let near = [-(RADIUS + 2.0e3), 0.0, 0.0];
    let far = [0.0, -4.0 * RADIUS, 0.0];
    let light = norm([0.5, 1.0, 0.3]);
    let more: Vec<Second> = (0..7)
        .map(|n| {
            let a = 0.9 * f64::from(n);
            Second {
                dir: norm([a.cos(), a.sin(), 0.4 - 0.1 * f64::from(n)]),
                distance: 3.0e10,
                radius: 1.0e8,
                intensity: [1.0e25, 1.1e25, 1.2e25],
                share: 0.5,
            }
        })
        .collect();
    for (name, center, forward) in [
        ("near, level", near, [0.0, 1.0, 0.0]),
        ("whole frame", far, far),
    ] {
        let view = View {
            center,
            forward,
            light,
        };
        // Eight, of which the first delivers a million times the others'
        // sum and is in view.
        let faint = weaker_lights(&[1.0e-6 / 7.0; 7]);
        for (count, label) in [
            (1usize, ""),
            (2, ""),
            (8, ""),
            (8, ", the first a million times the rest"),
        ] {
            let extra: &[Second] = if label.is_empty() {
                &more[..count - 1]
            } else {
                &faint
            };
            let mut times = Vec::new();
            for with_gas in [true, false] {
                let d = build_with(&ball(), &view, with_gas, extra);
                let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
                settled(&mut gpu, &d.scene);
                for _ in 0..STEADY_RENDERS {
                    gpu.render(&d.scene, None).unwrap();
                }
                times.push(gpu.frame_times().gpu_p95_ms);
            }
            eprintln!(
                "1280x720 {name}, {count} lights{label}: GPU p95 with gas {:?} ms, without {:?} ms",
                times[0], times[1]
            );
        }
    }
}

/// The table of light scattered more than once (`render::gas_pass`,
/// "Light scattered more than once") at 1280 x 720 near the surface
/// looking level: the frames while it is made a part a frame (the
/// median, 95th percentile, and longest of their GPU time) and how many,
/// then the steady frame with `M` and with it left out.
#[test]
fn the_table_of_light_scattered_more_than_once_is_timed() {
    let view = View {
        center: [-(RADIUS + 2.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([0.5, 1.0, 0.3]),
    };
    let d = build(&ball(), &view, true);
    let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
    // The first frames make the optical depth table, the clearance map and
    // the surface lookup; then the table's parts alone.
    for _ in 0..4 {
        gpu.render(&d.scene, None).unwrap();
    }
    let making = gpu.time_frames(&d.scene, renderer::render::gpu::Exposure::default(), 10);
    eprintln!(
        "1280x720 near, level: while the table of M is made p50 {:?} p95 {:?} max {:?} ms",
        making.frame_p50_ms, making.frame_p95_ms, making.frame_max_ms
    );
    if std::env::var("GX_MORE_PART_ONLY").is_ok() {
        return;
    }
    let mut renders = 40 + 10;
    while gpu.gas_pending() {
        gpu.render(&d.scene, None).unwrap();
        renders += 1;
        assert!(renders < 20000);
    }
    let with = gpu.time_frames(&d.scene, renderer::render::gpu::Exposure::default(), 60);
    gpu.set_more(false);
    let without = gpu.time_frames(&d.scene, renderer::render::gpu::Exposure::default(), 60);
    eprintln!(
        "1280x720 near, level: while the table of M is made p50 {:?} p95 {:?} max {:?} ms; made in {renders} renders; then p50 with M {:?} ms, without {:?} ms",
        making.frame_p50_ms, making.frame_p95_ms, making.frame_max_ms, with.frame_p50_ms, without.frame_p50_ms
    );
}

/// The GPU time near the surface looking level and looking down at
/// 1280 x 720 and at 2880 x 1479 (a large window), with M, once everything
/// made a part a frame is made: the whole frame's 95th percentile with
/// the gas and without it, the medians of the gas and surface scopes
/// (`render::gpu_timer`), and the share of the picture's pixels that
/// march their own line.
#[test]
fn the_gpu_time_at_two_picture_sizes_is_measured() {
    let near = [-(RADIUS + 2.0e3), 0.0, 0.0];
    let light = norm([0.5, 1.0, 0.3]);
    for (name, forward) in [
        ("near, level", [0.0, 1.0, 0.0]),
        ("near, down", [0.6, 1.0, 0.0]),
    ] {
        let view = View {
            center: near,
            forward,
            light,
        };
        for (w, h) in [(1280u32, 720u32), (2880, 1479)] {
            let mut rows = Vec::new();
            for with_gas in [true, false] {
                let d = build(&ball(), &view, with_gas);
                let mut gpu = Headless::new(w, h, None).expect("a GPU adapter");
                settled(&mut gpu, &d.scene);
                let r = gpu.time_frames(&d.scene, renderer::render::gpu::Exposure::default(), 30);
                let marched = if with_gas {
                    gpu.read_marched_pixels().unwrap()
                } else {
                    0
                };
                rows.push((
                    r.frame_p95_ms,
                    r.scope(renderer::render::gpu_timer::Scope::Gas).p50_ms,
                    r.scope(renderer::render::gpu_timer::Scope::Surface).p50_ms,
                    marched,
                ));
            }
            eprintln!(
                "{w}x{h} {name}: GPU p95 with gas {:?} ms, without {:?} ms; scopes with gas: gas {:?} ms, surface {:?} ms (without gas: surface {:?} ms); pixels marched {} ({:.4} of the picture)",
                rows[0].0,
                rows[1].0,
                rows[0].1,
                rows[0].2,
                rows[1].2,
                rows[0].3,
                f64::from(rows[0].3) / f64::from(w * h)
            );
        }
    }
}

/// A change of the frame's gas (a new pack, as when gas tiles arrive)
/// after everything is made: the GPU time of the frames around it (the
/// longest of the 6 renders after it and the median before), at
/// 1280 x 720 near the surface looking level. Nothing made over several
/// frames may be made whole in one.
#[test]
fn a_change_of_gas_is_timed() {
    let view = View {
        center: [-(RADIUS + 2.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([0.5, 1.0, 0.3]),
    };
    let d = build(&ball(), &view, true);
    let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
    settled(&mut gpu, &d.scene);
    let before = gpu.time_frames(&d.scene, renderer::render::gpu::Exposure::default(), 10);
    // The same gas packed again: a new pack to the pass.
    let mut changed = build(&ball(), &view, true);
    changed.scene.gas[0].gas = Arc::new((*d.scene.gas[0].gas).clone());
    let after = gpu.time_frames(
        &changed.scene,
        renderer::render::gpu::Exposure::default(),
        6,
    );
    eprintln!(
        "1280x720 near, level: a change of gas: frames before p50 {:?} ms; the longest of the 6 after {:?} ms",
        before.frame_p50_ms, after.frame_max_ms
    );
}

/// The first render of a frame with gas makes its optical depth table and
/// its clearance map whole: its GPU time is reported beside a later
/// render's (`rendering.md` section 5.2 counts a frame, whatever it makes).
#[test]
fn the_gpu_time_of_the_first_frame_with_gas_is_measured() {
    let view = View {
        center: [-(RADIUS + 2.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([0.5, 1.0, 0.3]),
    };
    let d = build(&ball(), &view, true);
    let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
    // A frame's GPU time is read back a few frames later: the worst of
    // the first renders is the first frame's.
    for _ in 0..4 {
        gpu.render(&d.scene, None).unwrap();
    }
    let first = gpu.gpu_worst_ms();
    let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
    for _ in 0..STEADY_RENDERS {
        gpu.render(&d.scene, None).unwrap();
    }
    eprintln!(
        "1280x720 near, level: the worst of the first frames {:?} ms, a later frame's p95 {:?} ms",
        first,
        gpu.frame_times().gpu_p95_ms
    );
}

/// A second frame between the light and the gas (`rendering.md` section 9
/// item 3: any frame's coarse matter hides a light): a ball of half the
/// body's radius, 33 body radii toward the light, hides the light wholly
/// over a disc of a third of the body's radius around the point under it
/// and partly out to two thirds. The whole body is in view, so the
/// picture holds gas in the hidden disc, in the partly hidden ring, and
/// in full light.
/// The whole body seen from four radii with the light behind the camera,
/// every third pixel against the reference: the same view as the test of
/// a second frame below, without it.
#[test]
fn the_whole_body_from_four_radii_matches_the_reference() {
    let center = [0.0, -4.0 * RADIUS, 0.0];
    let view = View {
        center,
        forward: center,
        light: norm([0.5, 1.0, 0.3]),
    };
    compare("the same view, no second frame", &ball(), &view, 3);
}

#[test]
fn a_second_frame_between_the_light_and_the_gas_matches_the_reference() {
    let center = [0.0, -4.0 * RADIUS, 0.0];
    let light = norm([0.5, 1.0, 0.3]);
    let body = Body {
        other: Some((light.map(|v| v * 2.0e7), 3.0e5)),
        ..ball()
    };
    let view = View {
        center,
        forward: center,
        light,
    };
    let c = compare("a second frame in line with the light", &body, &view, 3);
    assert!(c.gas_pixels > 200, "{} pixels through gas", c.gas_pixels);
    // The second frame does hide the light: the same view without it is
    // brighter where the light is hidden.
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    // Single scattering, as the reference `march_line` gives it.
    gpu.set_more(false);
    settled(&mut gpu, &build(&body, &view, true).scene);
    let hidden = gpu.read_radiance().unwrap();
    settled(&mut gpu, &build(&ball(), &view, true).scene);
    let open = gpu.read_radiance().unwrap();
    let mut darker = 0;
    for j in 0..SIZE {
        for i in 0..SIZE {
            if hidden.pixel(i, j)[1] < 0.5 * open.pixel(i, j)[1] {
                darker += 1;
            }
        }
    }
    assert!(darker > 50, "{darker} pixels at less than half the light");
}

/// The reference steps a line that enters the gas from outside by its
/// step rule: its share let through equals a direct sum of the field's
/// extinction over fine steps. (A point where a line enters a shell lies
/// on it up to rounding; taken as outside, the whole line was one step.)
#[test]
fn the_reference_steps_a_line_entering_the_gas_from_outside() {
    let view = View {
        center: [0.0, 0.0, -3.0 * RADIUS],
        forward: [RADIUS + 1.5e4, 0.0, -3.0 * RADIUS],
        light: norm([0.3, 1.0, 0.5]),
    };
    let d = build(&ball(), &view, true);
    let quality = Quality {
        step_scale: 1.0,
        disc_points: 16,
    };
    let dir = pixel_dir(&d, view.forward, 18, 66);
    let len = reference::first_matter(&d.reference, [0.0; 3], dir, quality);
    assert!(len.is_finite(), "the line meets the body");
    let end: V3 = dir.map(|v| v * len);
    let got = reference::transmittance(&d.reference, [0.0; 3], end, quality);
    let field = &d.reference.gas[0].field;
    let (start, n) = (2.0 * RADIUS, 20_000);
    let ds = (len - start) / f64::from(n);
    let mut tau = [0.0; BANDS];
    for s in 0..n {
        let t = start + (f64::from(s) + 0.5) * ds;
        let p: V3 = core::array::from_fn(|k| dir[k] * t - view.center[k]);
        let g = field.sample(p);
        for (t, k) in tau.iter_mut().zip(g.extinction) {
            *t += k * ds;
        }
    }
    for b in 0..BANDS {
        let want = (-tau[b]).exp();
        assert!(want < 0.95, "the line crosses gas: {want}");
        assert!(
            (got[b] - want).abs() < 2.0e-3,
            "band {b}: {} against {want}",
            got[b]
        );
    }
}

/// The light grid is made once and again only when the light has turned
/// by more than 1/512 rad as seen from the frame (`rendering.md` section
/// 4); the camera moving alone does not make it again. Made again, it is
/// made over several frames and frames are asked for until it is in.
#[test]
fn the_light_grid_is_made_again_only_when_the_light_turns() {
    let view = |light: V3, center: V3| View {
        center,
        forward: [0.0, 0.0, -1.0],
        light,
    };
    let center = [0.0, 0.0, -3.0 * RADIUS];
    let base = norm([0.3, 1.0, 0.5]);
    let turned = |a: f64| {
        let (s, c) = a.sin_cos();
        norm([
            base[0] * c - base[1] * s,
            base[0] * s + base[1] * c,
            base[2],
        ])
    };
    let mut gpu = Headless::new(32, 32, None).expect("a GPU adapter");
    let mut grids = Vec::new();
    // The same packed gas each time, as the world keeps it while its
    // tiles do not change.
    let mut packed: Option<Arc<GasGpu>> = None;
    for (light, at) in [
        (base, center),
        (base, center),
        (base, [1.0e3, 0.0, -3.0 * RADIUS]),
        (turned(0.5 / 512.0), center),
        (turned(3.0 / 512.0), center),
    ] {
        let mut d = build(&ball(), &view(light, at), true);
        let shared = packed.get_or_insert_with(|| Arc::clone(&d.scene.gas[0].gas));
        d.scene.gas[0].gas = Arc::clone(shared);
        if grids.is_empty() {
            // The first surface lookup is made a part a frame too.
            settled(&mut gpu, &d.scene);
        } else {
            gpu.render(&d.scene, None).unwrap();
        }
        assert_eq!(gpu.stats().gas, 1);
        grids.push(gpu.stats().gas_grids);
    }
    assert_eq!(grids, vec![1, 1, 1, 1, 2]);
    // The grid made again over several frames while the old one serves,
    // then the surface lookup made again from it over several more (module
    // docs of `render::gas_pass`, "Surfaces under gas"): frames are asked
    // for until both are swapped in, and then no more.
    assert!(gpu.gas_pending());
    let lookups = gpu.stats().gas_lookups;
    let d = build(&ball(), &view(turned(3.0 / 512.0), center), true);
    let mut d = d;
    d.scene.gas[0].gas = Arc::clone(packed.as_ref().unwrap());
    use renderer::render::gas_pass::{MAP_PART, MAP_SIDE, SL_E_PART, SL_E_SIDE};
    // One more: a part does not cross from the even places to the others.
    let parts = MAP_SIDE.div_ceil(MAP_PART) + (6 * SL_E_SIDE * SL_E_SIDE).div_ceil(SL_E_PART) + 1;
    for _ in 0..parts {
        if !gpu.gas_pending() {
            break;
        }
        gpu.render(&d.scene, None).unwrap();
    }
    assert!(!gpu.gas_pending());
    assert_eq!(gpu.stats().gas_grids, 2);
    assert_eq!(gpu.stats().gas_lookups, lookups + 1);
}

/// A surface edge in front of gas: from inside the gas looking level, the
/// horizon divides the picture into surface and gas; every second pixel
/// on both sides of the edge, line by line, against the reference.
#[test]
fn a_surface_edge_in_front_of_gas_stays_sharp() {
    let c = compare(
        "surface edge",
        &ball(),
        &View {
            center: [-(RADIUS + 2.0e3), 0.0, 0.0],
            forward: [0.05, 1.0, 0.0],
            light: norm([0.5, 1.0, 0.3]),
        },
        2,
    );
    assert!(c.gas_pixels > 0);
}

/// The band in the gas where the light's disc is partly hidden: the light
/// low, at the dip of the horizon seen from the camera, so the gas around
/// it sees part of the disc.
#[test]
fn the_band_where_the_light_is_partly_hidden_matches_the_reference() {
    let dip = (2.0 * 2.0e3 / RADIUS).sqrt();
    let c = compare(
        "light partly hidden",
        &ball(),
        &View {
            center: [-(RADIUS + 2.0e3), 0.0, 0.0],
            forward: [0.0, 1.0, 0.0],
            light: norm([-dip, 1.0, 0.0]),
        },
        6,
    );
    assert!(c.gas_pixels > 0);
}

/// The camera turned by a pixel's width: the same lines are read from
/// another place in the lattice, and the pixels that see them differ by
/// less than the limit (no shimmer). Near the picture's center a turn of
/// one pixel's angle moves every line by one pixel.
#[test]
fn turning_by_a_pixel_does_not_shimmer() {
    let center = [-(RADIUS + 2.0e3), 0.0, 0.0];
    let light = norm([0.5, 1.0, 0.3]);
    let pixel = 2.0 * f64::from(0.5 * FOV).tan() / f64::from(SIZE);
    let forward = [0.05, 1.0, 0.0];
    let (s, c) = pixel.sin_cos();
    // Turned about the picture's up (frame z) by one pixel's angle.
    let turned = [
        forward[0] * c + forward[1] * s,
        -forward[0] * s + forward[1] * c,
        0.0,
    ];
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    // Single scattering, as the reference `march_line` gives it.
    gpu.set_more(false);
    let mut pictures = Vec::new();
    for f in [forward, turned] {
        let d = build(
            &ball(),
            &View {
                center,
                forward: f,
                light,
            },
            true,
        );
        settled(&mut gpu, &d.scene);
        pictures.push(gpu.read_radiance().unwrap());
    }
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for j in 0..SIZE {
        for i in SIZE / 2 - 8..SIZE / 2 + 8 {
            scale = scale.max(f64::from(pictures[0].pixel(i, j)[1]));
        }
    }
    for j in 0..SIZE {
        for i in SIZE / 2 - 8..SIZE / 2 + 8 {
            // Turned toward the right: a line seen at i is seen at i - 1.
            let (a, b) = (pictures[0].pixel(i, j), pictures[1].pixel(i - 1, j));
            for k in 0..BANDS {
                let off =
                    (f64::from(a[k]) - f64::from(b[k])).abs() / f64::from(a[k]).max(0.2 * scale);
                worst = worst.max(off);
            }
        }
    }
    eprintln!("turned by a pixel: largest difference {worst:.4}");
    assert!(worst < TOLERANCE, "largest difference {worst:.4}");
}

/// The pixels right above the edge of the matter toward a light low over
/// it: the view of the band where the light is partly hidden, every pixel
/// of the five just past the edge (the picture's horizontal is the
/// frame's outward direction there) on several lines across, against the
/// reference. The lines from them toward the light graze the matter far
/// ahead, so the light reaching them is the most sensitive to the light
/// grid of any in the picture.
#[test]
fn the_pixels_just_above_the_edge_toward_a_low_light_match_the_reference() {
    let dip = (2.0 * 2.0e3 / RADIUS).sqrt();
    let view = View {
        center: [-(RADIUS + 2.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([-dip, 1.0, 0.0]),
    };
    // The edge: the first pixel along the middle line whose line misses
    // the matter.
    let d = build(&ball(), &view, true);
    let quality = Quality {
        step_scale: 1.0,
        disc_points: 64,
    };
    let edge = (0..SIZE)
        .find(|&i| {
            let dir = pixel_dir(&d, view.forward, i, SIZE / 2);
            !reference::first_matter(&d.reference, [0.0; 3], dir, quality).is_finite()
        })
        .expect("the edge is in the picture");
    let mut pixels = Vec::new();
    for j in (3..SIZE).step_by(12) {
        for i in edge..(edge + 5).min(SIZE) {
            pixels.push((i, j));
        }
    }
    let c = compare_at("just above the edge, low light", &ball(), &view, &pixels);
    assert!(c.gas_pixels > 0);
}

/// The GPU's table of light scattered more than once against
/// `renderer::multiple::Table` (the CPU's estimate, the same size) at 96
/// of its values spread over every axis, on the scale the gas pictures are
/// judged on (a value's difference over the larger of its CPU value and
/// 0.2 of the largest CPU value among them, per band): within 2 percent.
fn the_gpu_table_matches(scene: &Scene, field: &GasField, tops: &Arc<Tops>, frame: u64) {
    use renderer::multiple::{Table, GPU_SIZE};
    let mut gpu = Headless::new(16, 16, None).expect("a GPU adapter");
    settled(&mut gpu, scene);
    let made = gpu
        .read_more_table(frame)
        .unwrap()
        .expect("the table is made");
    let mut cpu = Table::new(field, Some(tops), GPU_SIZE).expect("gas");
    let n = made.len();
    let picks: Vec<usize> = (0..96).map(|i| (i * 7919 + 13) % n).collect();
    for &p in &picks {
        cpu.make_part(field, Some(tops), p..p + 1);
    }
    let scale: [f64; BANDS] =
        core::array::from_fn(|b| picks.iter().map(|&p| cpu.value(p)[b]).fold(0.0, f64::max));
    let mut worst = 0.0f64;
    let mut failed = Vec::new();
    for &p in &picks {
        let (g, c) = (made[p], cpu.value(p));
        for b in 0..BANDS {
            let off = (f64::from(g[b]) - c[b]).abs() / c[b].max(0.2 * scale[b]).max(1.0e-30);
            worst = worst.max(off);
            if off > 0.02 {
                failed.push(format!(
                    "value {p} band {b}: GPU {:.4e}, CPU {:.4e}, off {off:.4}",
                    g[b], c[b]
                ));
            }
        }
    }
    eprintln!(
        "the table of M, {} values: largest {worst:.4}, {} beyond 0.02",
        picks.len(),
        failed.len()
    );
    assert!(failed.is_empty(), "{failed:#?}");
}

/// [`the_gpu_table_matches`] on the ball's gas.
#[test]
fn the_table_of_m_matches_the_cpu_on_the_ball() {
    let body = ball();
    let mut t = Tops::new(BODY, RADIUS, body.radius_z);
    for face in 0..SURFACE_FACES {
        t.insert_grid(
            SurfaceKey::new(BODY, face, 0, 0, 0).unwrap(),
            grid(body.top, face),
        );
    }
    let tops = Arc::new(t);
    let field = field(&body, &tops);
    let view = View {
        center: [-(RADIUS + 2.0e3), 0.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        light: norm([0.5, 1.0, 0.3]),
    };
    let d = build(&body, &view, true);
    the_gpu_table_matches(&d.scene, &field, &tops, BODY);
}
