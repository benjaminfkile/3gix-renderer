//! Gas tiles drawn on the GPU along the whole path (`rendering.md`
//! section 9 items 1 to 3): the mock hub serves a frame with surface tiles,
//! the core library's example sheet module, and the two example gas
//! modules (as `tests/gas.rs`); the renderer streams them, builds the
//! frame's coarse matter ([`CoarseMatter::tops`] of
//! [`Surfaces::coarse_tops`]), packs its gas field
//! ([`Surfaces::gas_field`]), and draws. The reference `Scene` is made from
//! the same data: the coarse matter's tops for the blockers and as the top
//! the gas lies over, the gas field for the gas.
//!
//! The surface pass draws a mesh of those tops (the gas pass's lines end
//! at its depth), as `tests/gas_drawn.rs` does, so the comparison is of
//! what the gas pass adds and takes away, and of R3's `V` on the frame's
//! real tiles. Every value is made up.

mod common;

use gx_core::gas::BANDS;
use gx_core::key::{CellKey, SurfaceKey, SURFACE_FACES};
use gx_core::matter::Compression;
use gx_core::surface::{SurfaceTile, HEIGHT_SIDE, PARENT_SIDE, VERTEX_COUNT};
use gx_core::units::Vec3;
use renderer::blockers::{choose, CoarseMatter, LitFrame, Placed};
use renderer::config::ApiKey;
use renderer::extract::{SurfaceMesh, SurfaceVertex};
use renderer::gas::{GasField, GasGpu};
use renderer::hub::HubClient;
use renderer::light::{PointLight, MAX_LIGHTS};
use renderer::mock_hub::{
    registry_layer, stored_layer, MockHub, MockHubOptions, MockLayer, SectionMaker, SurfaceMaker,
    MOCK_API_KEY, MOCK_SPACE_ID,
};
use renderer::protocol::{Attachment, Routes};
use renderer::reference::{
    self, GasFrame, Light, Matter, Placement, Quality, Scene as RefScene, Tops,
};
use renderer::render::headless::Headless;
use renderer::render::scene::{GasDraw, MeshMode, Scene, SurfaceDraw, TileDraw};
use renderer::stream::{FetchEvent, Fetcher, FetcherOptions};
use renderer::tiles::{Anchor, Surfaces, TileDrawInfo, TileGeometry, WHOLE_INDICES};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SHEET_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-sheet/module.wasm"
));
const GAS_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-gas/module.wasm"
));
const UNEVEN_GAS_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-gas-uneven/module.wasm"
));

/// The frame with surface tiles.
const FRAME: u64 = common::ROOT;
/// The light's frame (no matter of it is held).
const LIGHT_FRAME: u64 = 9;
/// Layer indices (the build orders layers by id).
const SHEET: usize = 2;
const GAS_A: usize = 3;
const GAS_B: usize = 4;
/// Pixels a side.
const SIZE: u32 = 96;
/// Vertical field of view, radians.
const FOV: f32 = 0.9;
/// The light's distance, meters, disc radius, and intensity per band.
const LIGHT_DISTANCE: f64 = 1.0e11;
const LIGHT_RADIUS: f64 = 5.0e8;
const INTENSITY: [f64; 3] = [2.0e25, 2.2e25, 2.4e25];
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

/// A rough tile of `key` with a uniform material: made-up values.
fn base_tile(key: &SurfaceKey) -> Vec<u8> {
    let heights = (0..HEIGHT_SIDE * HEIGHT_SIDE)
        .map(|n| ((n * 37) % 101) as f32 - 50.0)
        .collect();
    let parent_heights = (0..PARENT_SIDE * PARENT_SIDE)
        .map(|n| ((n * 53) % 89) as f32 - 40.0)
        .collect();
    let tile = SurfaceTile {
        key: *key,
        radius_xy: 3.9e6,
        radius_z: 3.7e6,
        height_floor: -60.0,
        heights,
        parent_heights,
        albedo: vec![[70, 60, 50]; VERTEX_COUNT],
        roughness: vec![180; VERTEX_COUNT],
        temperature: vec![271.0; VERTEX_COUNT],
    };
    gx_core::surface::encode(&tile, Compression::None)
}

/// A sheet layer computed by the client from `module`, on every frame.
fn module_layer(id: &str, module: &[u8]) -> MockLayer {
    MockLayer {
        id: id.into(),
        module: module.to_vec(),
        manifest: None,
        attachment: Attachment::All,
        exclusive: false,
        overlay: false,
        sheet: true,
        target: None,
        shown: true,
        stored_surfaces: None,
        max_depth: [("*".to_string(), 4)].into(),
        span_seconds: 0,
        uses_origin: false,
        stored: None,
        shared: true,
        inputs: Vec::new(),
    }
}

/// The space: surface tiles on [`FRAME`], the sheet layer, both gases.
fn space() -> MockHubOptions {
    let mut main = stored_layer("main", 4, SectionMaker(Arc::new(|_| Vec::new())));
    main.stored_surfaces = Some(SurfaceMaker(Arc::new(base_tile)));
    main.attachment = Attachment::Frames(vec![FRAME]);
    let layers = vec![
        registry_layer("frames", &common::registry_bytes()),
        main,
        module_layer("sheet-a", SHEET_MODULE),
        module_layer("zgas-a", GAS_MODULE),
        module_layer("zgas-b", UNEVEN_GAS_MODULE),
    ];
    MockHubOptions::new(layers, Vec::new())
}

/// What the renderer holds of [`FRAME`] once its level-0 tiles have
/// arrived and are built.
struct Streamed {
    field: GasField,
    matter: Arc<CoarseMatter>,
    tops: Arc<Tops>,
    /// The lowest coarse top, as `render::scene` gives the gas pass.
    low: f64,
    radius_xy: f64,
    radius_z: f64,
    /// [`mesh`] of the tops.
    mesh: Option<Arc<SurfaceMesh>>,
    /// The level-0 tiles as built.
    tiles: Vec<Arc<TileGeometry>>,
}

/// Streams the level-0 tiles of [`FRAME`] from a fresh mock hub with the
/// layers `hidden` hidden, builds them, and returns the frame's coarse
/// matter and gas field as the world makes them.
fn stream(hidden: &[usize]) -> Streamed {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let client = rt
        .block_on(HubClient::open(
            Routes::new(&hub.url(), None, MOCK_SPACE_ID),
            ApiKey::new(MOCK_API_KEY),
            None,
        ))
        .expect("the mock hub answers");
    client.set_read_hint(hub.read_hint());
    let mut fetcher = Fetcher::new(
        rt.handle().clone(),
        Arc::new(client),
        FetcherOptions {
            cache: None,
            worker_threads: 2,
            ..FetcherOptions::default()
        },
    )
    .unwrap();
    fetcher.load_registry(Duration::from_secs(60)).unwrap();
    let mut surfaces = Surfaces::new();
    surfaces.set_sheet_layers(fetcher.build().sheet_layers());
    let hidden: BTreeSet<usize> = hidden.iter().copied().collect();
    fetcher.set_hidden_layers(hidden.clone());
    surfaces.set_hidden_layers(hidden);
    let keys: Vec<SurfaceKey> = (0..SURFACE_FACES)
        .map(|face| SurfaceKey::new(FRAME, face, 0, 0, 0).unwrap())
        .collect();
    for k in &keys {
        fetcher.request_surface(*k);
    }
    let mut left: BTreeSet<SurfaceKey> = keys.iter().copied().collect();
    let start = Instant::now();
    while !left.is_empty() {
        assert!(start.elapsed() < Duration::from_secs(180), "the tiles hang");
        for e in fetcher.wait(Duration::from_millis(50)) {
            let FetchEvent::Surface {
                key,
                outcome,
                partial,
                ..
            } = e
            else {
                continue;
            };
            let tile = outcome.expect("a valid tile");
            surfaces.complete_layers(key, Ok(tile), partial);
            if !partial {
                left.remove(&key);
            }
        }
    }
    loop {
        let builds = surfaces.take_builds();
        if builds.is_empty() {
            break;
        }
        for req in builds {
            let out = renderer::tiles::build_tile(&req);
            surfaces.complete_build(req.key, out);
        }
    }
    let shape = surfaces.shape(FRAME).expect("the frame's shape");
    let coarse = surfaces.coarse_tops(FRAME);
    let low = (coarse.iter().flatten().flatten())
        .map(|&v| f64::from(v))
        .reduce(f64::min)
        .unwrap_or(0.0);
    let matter = Arc::new(
        CoarseMatter::tops(FRAME, shape.radius_xy, shape.radius_z, &coarse)
            .expect("the frame's coarse matter"),
    );
    let Matter::Surface(tops) = matter.matter() else {
        panic!("a frame with surface tiles has tops");
    };
    let field = surfaces
        .gas_field(FRAME)
        .expect("a frame with surface tiles");
    let mut s = Streamed {
        field,
        matter,
        tops,
        low,
        radius_xy: shape.radius_xy,
        radius_z: shape.radius_z,
        mesh: None,
        tiles: (keys.iter())
            .map(|k| Arc::clone(surfaces.drawn_geometry(k).expect("built")))
            .collect(),
    };
    let t = Instant::now();
    s.mesh = Some(mesh(&s));
    eprintln!("mesh of the tops: {:.1} s", t.elapsed().as_secs_f64());
    s
}

/// The point of the frame's tops in direction `u` (frame axes) from its
/// center, found by bisection on the tops.
fn top_point(s: &Streamed, u: V3) -> V3 {
    let (mut lo, mut hi) = (0.5 * s.radius_xy.min(s.radius_z), 2.0 * s.radius_xy);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let p = u.map(|x| x * mid);
        let (face, a, b, h) = renderer::gas::place(p, s.radius_xy, s.radius_z).unwrap();
        let top = s.tops.finest_top(face, a, b).unwrap();
        if h > top {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    u.map(|x| x * 0.5 * (lo + hi))
}

/// The frame's tops as a mesh (frame coordinates), fine enough that its
/// chords lie within about 30 m of the tops.
fn mesh(s: &Streamed) -> Arc<SurfaceMesh> {
    let (nu, nv) = (768usize, 384usize);
    let mut positions = Vec::new();
    let mut vertices = Vec::new();
    for j in 0..=nv {
        let lat = std::f64::consts::PI * (j as f64 / nv as f64 - 0.5);
        for i in 0..=nu {
            let lon = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            let u = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
            let p = top_point(s, u);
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
    let r = 2.0 * s.radius_xy;
    Arc::new(SurfaceMesh {
        key: CellKey::new(FRAME, 0, 0, 0, 0).unwrap(),
        origin: Vec3::zero(),
        positions,
        vertices,
        indices,
        bounds_min: [-r, -r, -r],
        bounds_max: [r, r, r],
    })
}

/// A camera at the scene's origin looking along `forward`, the frame's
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

fn build(s: &Streamed, mesh: &Arc<SurfaceMesh>, view: &View, with_gas: bool) -> Drawn {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let light = view.light.map(|v| v * LIGHT_DISTANCE);
    let l32 = light.map(|v| v as f32);
    let mut lights = [[0.0; 3]; MAX_LIGHTS];
    lights[0] = l32;
    let placed = Placed {
        matter: Arc::clone(&s.matter),
        origin: view.center,
        rotation: identity,
    };
    let lit = LitFrame {
        frame_id: FRAME,
        center: view.center,
        radius: s.radius_xy * 1.1,
        rotation: identity,
        lights: vec![light],
    };
    let shade = choose(&[placed], &[lit], &[LIGHT_FRAME], &[LIGHT_RADIUS]);
    // Packed as the world packs it (`World::gas_matter`), without the
    // tops; the reference's field lies over them.
    let packed = GasGpu::pack(&s.field);
    let mut field = s.field.clone();
    field.set_tops(Arc::clone(&s.tops));
    let gas = match (with_gas, packed) {
        (true, Some(g)) => vec![GasDraw {
            gas: Arc::new(g),
            origin: view.center,
            rotation: identity,
            lights,
            low: s.low,
        }],
        _ => Vec::new(),
    };
    let forward = norm(view.forward);
    let right = norm(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let mut view_rotation = [[0.0f32; 4]; 4];
    for (c, col) in view_rotation.iter_mut().take(3).enumerate() {
        *col = [right[c] as f32, up[c] as f32, -forward[c] as f32, 0.0];
    }
    view_rotation[3][3] = 1.0;
    let reference = RefScene {
        blockers: shade.reference_blockers(),
        gas: if field.is_empty() {
            Vec::new()
        } else {
            vec![GasFrame {
                placement: Placement::at(view.center),
                field,
            }]
        },
        lights: vec![Light {
            position: light,
            radius: LIGHT_RADIUS,
            intensity: INTENSITY,
        }],
    };
    let scene = Scene {
        light_shares: Default::default(),
        mesh_mode: MeshMode::Surfaces,
        markers: Vec::new(),
        lines: Vec::new(),
        surfaces: vec![SurfaceDraw {
            mesh: Arc::clone(mesh),
            offset: view.center.map(|v| v as f32),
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
            intensity: INTENSITY.map(|v| v as f32),
        }],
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

/// The worst difference of a view, the pixels compared, and those whose
/// lines cross the gas.
struct Compared {
    worst: f64,
    compared: usize,
    gas_pixels: usize,
}

/// True when the edge of the matter crosses pixel `(i, j)`
/// (`tests/gas_drawn.rs`, `on_the_edge`).
fn on_the_edge(d: &Drawn, forward: V3, i: u32, j: u32, quality: Quality) -> bool {
    let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    let hits = corners.map(|(x, y)| {
        let dir = picture_dir(d, forward, f64::from(i) + x, f64::from(j) + y);
        reference::first_matter(&d.reference, [0.0; 3], dir, quality).is_finite()
    });
    hits.iter().any(|&h| h) && !hits.iter().all(|&h| h)
}

/// Draws the streamed frame from `view` with and without gas and compares
/// every `stride`-th pixel's `L + T_v L_behind` with the reference, but
/// for the pixels the edge of the matter crosses. Prints the result and
/// returns it with the list of pixels beyond [`TOLERANCE`].
fn compare(name: &str, s: &Streamed, view: &View, stride: u32) -> (Compared, Vec<String>) {
    let started = Instant::now();
    let mesh = s.mesh.as_ref().expect("made by stream");
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let with = build(s, mesh, view, true);
    let without = build(s, mesh, view, false);
    gpu.render(&without.scene, None).unwrap();
    let behind = gpu.read_radiance().unwrap();
    gpu.render(&with.scene, None).unwrap();
    assert_eq!(gpu.stats().gas, with.scene.gas.len());
    let drawn = gpu.read_radiance().unwrap();
    let quality = Quality {
        step_scale: 1.0,
        disc_points: 64,
    };
    let mut out = Compared {
        worst: 0.0,
        compared: 0,
        gas_pixels: 0,
    };
    let mut wanted = Vec::new();
    let mut edge = 0;
    // The brightest radiance the reference gives in the picture, the
    // pixels on the edge of the matter included: they are not judged, but
    // they are in the picture, and where the lit gas is a pixel thick
    // (the rim of a frame seen from afar with the light behind it) they
    // are all of its light. Without them the floor below fell to the
    // gas's thermal emission (about 1e-33 W m^-2 sr^-1, below what the
    // half-precision target holds) and judged that against 0.
    let mut scale = 0.0f64;
    for j in (stride / 2..SIZE).step_by(stride as usize) {
        for i in (stride / 2..SIZE).step_by(stride as usize) {
            let dir = picture_dir(&with, view.forward, f64::from(i) + 0.5, f64::from(j) + 0.5);
            let len = reference::first_matter(&with.reference, [0.0; 3], dir, quality);
            let line = reference::march_line(&with.reference, [0.0; 3], dir, len, quality);
            let b = behind.pixel(i, j);
            let want: [f64; BANDS] = core::array::from_fn(|k| {
                line.radiance[k] + line.transmittance[k] * f64::from(b[k])
            });
            scale = want.iter().copied().fold(scale, f64::max);
            if on_the_edge(&with, view.forward, i, j, quality) {
                edge += 1;
                continue;
            }
            if line.transmittance.iter().any(|&t| t < 0.999) {
                out.gas_pixels += 1;
            }
            wanted.push((i, j, want));
        }
    }
    // A floor of the bound, as in `tests/gas_drawn.rs`: 5 percent of the
    // brightest radiance the reference gives in the picture (above).
    let mut failed = Vec::new();
    for (i, j, want) in wanted {
        let got = drawn.pixel(i, j);
        for k in 0..BANDS {
            let off = (f64::from(got[k]) - want[k]).abs() / want[k].max(0.2 * scale);
            out.worst = out.worst.max(off);
            if off > TOLERANCE {
                failed.push(format!(
                    "{name}: pixel {i} {j} band {k}: reference {:.4}, GPU {:.4} (without gas {:.4})",
                    want[k],
                    got[k],
                    behind.pixel(i, j)[k]
                ));
            }
        }
        out.compared += 1;
    }
    for line in failed.iter().take(6) {
        eprintln!("{line}");
    }
    eprintln!(
        "{name}: {} pixels, {} through gas, {edge} on the edge of the matter not judged, largest error {:.4} ({:.1} s)",
        out.compared,
        out.gas_pixels,
        out.worst,
        started.elapsed().as_secs_f64()
    );
    (out, failed)
}

/// Asserts that no view of `results` failed, listing every pixel that did.
fn assert_all(results: Vec<(Compared, Vec<String>)>) {
    let failed: Vec<String> = results.into_iter().flat_map(|(_, f)| f).collect();
    assert!(
        failed.is_empty(),
        "{} differ by more than {TOLERANCE}:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

/// The views of the streamed frame: through the rim from outside toward
/// the light and away from it, from inside the gas up, level, and down
/// with the light ahead and behind, the side turned from the light, and
/// the band where the light's disc is partly hidden.
fn views(s: &Streamed) -> Vec<(String, View, u32)> {
    let r = s.radius_xy;
    let high = GasGpu::pack(&s.field).map_or(1.0e4, |g| g.highest);
    let mut out = Vec::new();
    let center = [0.0, 0.0, -3.0 * r];
    let rim = [r + 0.3 * high, 0.0, -3.0 * r];
    for (name, light) in [
        ("rim toward the light", norm([1.0, 0.1, -3.0])),
        ("rim away from the light", norm([0.3, 1.0, 0.5])),
    ] {
        let view = View {
            center,
            forward: rim,
            light,
        };
        out.push((name.to_string(), view, 8));
    }
    // From inside the gas, a twentieth of its height above the top over
    // the frame's +x side (the tops there lie within 60 m of the
    // ellipsoid).
    let above = 0.05 * high;
    let inside = [-(r + above), 0.0, 0.0];
    for (name, forward) in [
        ("up", [0.4, 0.0, 1.0]),
        ("level", [0.0, 1.0, 0.0]),
        ("down", [0.6, 1.0, 0.0]),
    ] {
        for (side, light) in [
            ("light ahead", norm([0.5, 1.0, 0.3])),
            ("light behind", norm([0.6, -1.0, -0.2])),
        ] {
            let view = View {
                center: inside,
                forward,
                light,
            };
            out.push((format!("{name}, {side}"), view, 12));
        }
    }
    let far = [0.0, -0.5 * r, -2.6 * r];
    out.push((
        "the side turned from the light".to_string(),
        View {
            center: far,
            forward: far,
            light: norm([1.0, 0.0, -0.1]),
        },
        6,
    ));
    let dip = (2.0 * above / r).sqrt();
    out.push((
        "light partly hidden".to_string(),
        View {
            center: inside,
            forward: [0.0, 1.0, 0.0],
            light: norm([-dip, 1.0, 0.0]),
        },
        6,
    ));
    out
}

/// The views of the streamed frame whose names start with one of
/// `names`, with both gases (the sheet hidden), against the reference.
fn streamed_views(names: &[&str]) {
    let s = stream(&[SHEET]);
    assert_eq!(s.field.layers(), vec![GAS_A, GAS_B]);
    let results: Vec<_> = (views(&s).into_iter())
        .filter(|(name, _, _)| names.iter().any(|n| name.starts_with(n)))
        .map(|(name, view, stride)| compare(&name, &s, &view, stride))
        .collect();
    assert!(!results.is_empty());
    for (c, _) in &results {
        assert!(c.compared > 0);
        assert!(c.gas_pixels > 0);
    }
    assert_all(results);
}

/// Lines through the rim from outside, toward the light and away from it.
#[test]
fn streamed_lines_through_the_rim_match_the_reference() {
    streamed_views(&["rim"]);
}

/// From inside the gas: up, level, and down to the surface tiles, with
/// the light ahead and behind.
#[test]
fn streamed_lines_from_inside_the_gas_match_the_reference() {
    streamed_views(&["up", "level", "down"]);
}

/// The side turned from the light and the band where the light's disc is
/// partly hidden by the surface tiles (R3's `V` on real tiles).
#[test]
fn streamed_dark_side_and_partly_hidden_band_match_the_reference() {
    streamed_views(&["the side turned", "light partly hidden"]);
}

/// Each gas layer hidden in turn: the other alone is drawn, as the
/// reference with that layer alone; both hidden, nothing is drawn.
#[test]
fn a_hidden_streamed_gas_layer_is_not_drawn() {
    let mut results = Vec::new();
    for (hidden, shown) in [(GAS_A, GAS_B), (GAS_B, GAS_A)] {
        let s = stream(&[SHEET, hidden]);
        assert_eq!(s.field.layers(), vec![shown]);
        let (name, view, stride) = views(&s).swap_remove(1);
        results.push(compare(
            &format!("{name}, layer {shown} alone"),
            &s,
            &view,
            stride,
        ));
    }
    let none = stream(&[SHEET, GAS_A, GAS_B]);
    assert!(none.field.is_empty());
    let (name, view, stride) = views(&none).swap_remove(1);
    let (c, failed) = compare(&format!("{name}, no gas shown"), &none, &view, stride);
    assert_eq!(c.gas_pixels, 0);
    results.push((c, failed));
    assert_all(results);
}

/// With the sheet layer shown over the surface tiles, the coarse tops are
/// the sheet's top where it lies and the gas ends there: the views from
/// inside and from outside against the reference made from the same tops.
#[test]
fn with_a_sheet_the_streamed_gas_ends_at_its_top() {
    let bare = stream(&[]);
    let under = stream(&[SHEET]);
    assert_eq!(bare.field.layers(), vec![GAS_A, GAS_B]);
    // Somewhere the sheet's top lies above the surface tiles.
    let mut raised = 0;
    for face in 0..SURFACE_FACES {
        for n in 0..16 {
            let (a, b) = (
                -0.9 + 0.12 * f64::from(n % 4 * 4),
                -0.9 + 0.12 * f64::from(n),
            );
            let top = |t: &Tops| t.finest_top(face, a, b).unwrap();
            if top(&bare.tops) > top(&under.tops) + 1.0 {
                raised += 1;
            }
        }
    }
    assert!(
        raised > 0,
        "the sheet lies somewhere over the surface tiles"
    );
    let results: Vec<_> = (views(&bare).into_iter())
        .filter(|(name, _, _)| name.starts_with("rim") || name.starts_with("level"))
        .map(|(name, view, stride)| {
            compare(&format!("{name}, with the sheet"), &bare, &view, stride)
        })
        .collect();
    assert_all(results);
}

/// The GPU time of the gas pass over the streamed tiles and the example
/// gases at 1280 x 720 (`rendering.md` section 5, target 4 ms), from the
/// views above that differ from `tests/gas_drawn.rs`'s places: from
/// inside the gas level with the light ahead, through the rim away from
/// the light, the side turned from the light, and the band where the
/// light is partly hidden. Each is drawn with and without its gas; the
/// difference of the 95th percentiles is the pass's time.
#[test]
fn the_gpu_time_over_the_streamed_tiles_is_measured() {
    let s = stream(&[SHEET]);
    let mesh = s.mesh.as_ref().expect("made by stream");
    for (name, view, _) in views(&s) {
        if ![
            "level, light ahead",
            "rim away",
            "the side turned",
            "light partly",
        ]
        .iter()
        .any(|n| name.starts_with(n))
        {
            continue;
        }
        let mut times = Vec::new();
        for with_gas in [true, false] {
            let d = build(&s, mesh, &view, with_gas);
            let mut gpu = Headless::new(1280, 720, None).expect("a GPU adapter");
            for _ in 0..30 {
                gpu.render(&d.scene, None).unwrap();
            }
            times.push(gpu.frame_times().gpu_p95_ms);
        }
        eprintln!(
            "1280x720 streamed {name}: GPU p95 with gas {:?} ms, without {:?} ms",
            times[0], times[1]
        );
    }
}

/// The streamed frame's level-0 tiles drawn as the world draws them, its
/// anchor at its center.
fn tile_draws(s: &Streamed, center: V3, lights: [[f32; 3]; MAX_LIGHTS]) -> Vec<TileDraw> {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    (s.tiles.iter())
        .map(|g| TileDraw {
            tile: TileDrawInfo {
                geometry: Arc::clone(g),
                anchor: Anchor {
                    position: [0.0; 3],
                    generation: 0,
                },
                morph: [f32::INFINITY; 2],
                indices: WHOLE_INDICES,
                rhythms: Vec::new(),
                agitation: None,
            },
            offset: center.map(|v| v as f32),
            rotation: identity,
            weight: 1.0,
            lights,
        })
        .collect()
}

/// What a surface point under the gas is judged by.
struct UnderGas {
    /// The angle from the point straight under the light, radians.
    angle: f64,
    /// The surface's radiance the GPU gives (the gas pass's own light
    /// taken off and its share undone), the light's part of it by the
    /// reference (`T_l` times what the GPU gives without gas), and the
    /// gas's part by the reference (`(albedo / pi) E_g`), per band.
    got: [f64; BANDS],
    light: [f64; BANDS],
    gas: [f64; BANDS],
}

/// The surface tiles of the streamed frame drawn under the gas (sheet
/// hidden), seen straight down from above the gas at points along the
/// circle of the plane z = 0 at `angles` (radians) from the point under the light.
fn surfaces_under_gas(s: &Streamed, angles: &[f64]) -> Vec<UnderGas> {
    let high = GasGpu::pack(&s.field).expect("gas").highest;
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let quality = Quality {
        step_scale: 1.0,
        disc_points: 16,
    };
    let albedo = s.tiles[0].albedo[0].map(f64::from);
    let mut out = Vec::new();
    for &angle in angles {
        let u = [angle.cos(), angle.sin(), 0.0];
        let p = top_point(s, u);
        let n = renderer::gas::ellipsoid_normal(p, s.radius_xy, s.radius_z).expect("a normal");
        let camera: V3 = core::array::from_fn(|k| p[k] + n[k] * 1.5 * high);
        let view = View {
            center: camera.map(|v| -v),
            forward: n.map(|v| -v),
            light: [1.0, 0.0, 0.0],
        };
        let mut with = build(s, s.mesh.as_ref().expect("made"), &view, true);
        let mut without = build(s, s.mesh.as_ref().expect("made"), &view, false);
        for d in [&mut with, &mut without] {
            let lights = d.scene.surfaces[0].lights;
            d.scene.surfaces.clear();
            d.scene.tiles = tile_draws(s, view.center, lights);
        }
        gpu.render(&without.scene, None).unwrap();
        let bare = gpu.read_radiance().unwrap();
        gpu.render(&with.scene, None).unwrap();
        let drawn = gpu.read_radiance().unwrap();
        let (i, j) = (SIZE / 2, SIZE / 2);
        let dir = picture_dir(&with, view.forward, f64::from(i) + 0.5, f64::from(j) + 0.5);
        let r = &with.reference;
        let len = reference::first_matter(r, [0.0; 3], dir, quality);
        assert!(len.is_finite(), "the pixel sees the surface");
        let line = reference::march_line(r, [0.0; 3], dir, len, quality);
        let hit: V3 = dir.map(|v| v * len);
        let t_l = reference::transmittance(r, hit, r.lights[0].position, quality);
        let e_g = reference::gas_irradiance(r, hit, n, 6, 12, quality);
        let (b, g) = (bare.pixel(i, j), drawn.pixel(i, j));
        out.push(UnderGas {
            angle,
            got: core::array::from_fn(|k| {
                (f64::from(g[k]) - line.radiance[k]) / line.transmittance[k]
            }),
            light: core::array::from_fn(|k| f64::from(b[k]) * t_l[k]),
            gas: core::array::from_fn(|k| albedo[k] / std::f64::consts::PI * e_g[k]),
        });
    }
    out
}

/// `rendering.md` section 9 item 4 on surface tiles: a light's irradiance
/// at points near the edge of the lit side, where its path through the
/// gas is long, is `T_l` times what it is without gas within 5 percent
/// per band; `E_g` at points in full light, near the edge, and past it
/// (where only the gas lights the surface) is within 10 percent where it
/// is what lights the surface, and the error is printed everywhere.
#[test]
fn surfaces_under_the_gas_match_the_reference() {
    let s = stream(&[SHEET]);
    let deg = std::f64::consts::PI / 180.0;
    let angles = [
        30.0 * deg,
        80.0 * deg,
        86.0 * deg,
        89.0 * deg,
        92.0 * deg,
        95.0 * deg,
    ];
    let mut failed = Vec::new();
    for p in surfaces_under_gas(&s, &angles) {
        for k in 0..BANDS {
            let want = p.light[k] + p.gas[k];
            let whole = (p.got[k] - want).abs() / want.max(1.0e-30);
            let light_off = (p.got[k] - p.gas[k] - p.light[k]).abs() / p.light[k].max(1.0e-30);
            let gas_off = (p.got[k] - p.light[k] - p.gas[k]).abs() / p.gas[k].max(1.0e-30);
            eprintln!(
                "angle {:.1} deg band {k}: GPU {:.4e}, light {:.4e}, gas {:.4e}: off {:.4} of the whole, {:.4} of the light, {:.4} of the gas's light",
                p.angle / deg,
                p.got[k],
                p.light[k],
                p.gas[k],
                whole,
                light_off,
                gas_off
            );
            let lit = p.light[k] > p.gas[k];
            if lit && light_off > TOLERANCE {
                failed.push(format!(
                    "angle {:.1} band {k}: light off {light_off:.4}",
                    p.angle / deg
                ));
            }
            if !lit && gas_off > 0.1 {
                failed.push(format!(
                    "angle {:.1} band {k}: gas off {gas_off:.4}",
                    p.angle / deg
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A frame without gas draws its surface tiles as before and makes no
/// surface lookup; a frame with gas makes one, once while nothing turns.
#[test]
fn surface_tiles_without_gas_are_unchanged_and_pay_nothing() {
    let s = stream(&[SHEET]);
    let r = s.radius_xy;
    let view = View {
        center: [0.0, 0.0, -3.0 * r],
        forward: [0.2, 0.0, 1.0],
        light: norm([1.0, 0.2, -1.0]),
    };
    let mut scenes = Vec::new();
    for with_gas in [false, true] {
        let mut d = build(&s, s.mesh.as_ref().expect("made"), &view, with_gas);
        let lights = d.scene.surfaces[0].lights;
        d.scene.surfaces.clear();
        d.scene.tiles = tile_draws(&s, view.center, lights);
        scenes.push(d.scene);
    }
    let mut fresh = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    fresh.render(&scenes[0], None).unwrap();
    assert_eq!(fresh.stats().gas_lookups, 0);
    let first = fresh.read_radiance().unwrap();
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    gpu.render(&scenes[1], None).unwrap();
    assert_eq!(gpu.stats().gas_lookups, 1);
    gpu.render(&scenes[1], None).unwrap();
    assert_eq!(
        gpu.stats().gas_lookups,
        1,
        "made again while nothing turned"
    );
    gpu.render(&scenes[0], None).unwrap();
    let after = gpu.read_radiance().unwrap();
    for j in 0..SIZE {
        for i in 0..SIZE {
            assert_eq!(first.pixel(i, j), after.pixel(i, j), "pixel {i} {j}");
        }
    }
}
