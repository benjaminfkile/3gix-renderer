//! A sheet that cannot show is not drawn, headless against the mock hub
//! (`rendering.md` section 7 item 9, `crate::sheet_mesh::can_show`).
//!
//! One body with rough made-up heights between -25 and 25 m, lit by one
//! hot frame, under a stored level sheet low in those heights (a top at
//! -18 m, present everywhere), so that many tiles lie entirely above it,
//! and under the core library's example fluid sheet (a level top at 0 m).
//! The picture with the skipping is the picture without it, pixel for
//! pixel, and the triangles drawn fall to the base's plus the sheet
//! meshes that can show. Every value is made up.
//!
//! The skipping is switched for the whole process
//! ([`renderer::sheet_mesh::set_skipping`]), so this file holds one test.

#[path = "common/universe.rs"]
mod universe;

use gx_core::key::SurfaceKey;
use gx_core::matter::Compression;
use gx_core::registry::ROOT_PARENT;
use gx_core::sheet::{self, SheetTile, State};
use gx_core::surface::{TILE_QUADS, VERTEX_COUNT};
use gx_core::units::Vec3;
use renderer::api::Kind;
use renderer::camera::look_rotation;
use renderer::mock_hub::{stored_layer, MockLayer, SectionMaker, SurfaceMaker};
use renderer::protocol::Attachment;
use renderer::render::gpu::FrameStats;
use renderer::render::headless::{Headless, RadianceImage};
use renderer::render::scene::Scene;
use std::sync::Arc;
use universe::{normal_at, unit, Body, Matter, SurfaceSpec, Universe, VIEW};

const SHEET_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-sheet/module.wasm"
));

/// The root frame.
const ROOT: u64 = 1;
/// The body.
const BODY: u64 = 2;
/// Radius of the body's reference ellipsoid, meters.
const RADIUS: f64 = 1500.0;
/// The body's root extent, meters.
const EXTENT: f64 = 5.0e4;
/// The low sheet's top, meters above the reference ellipsoid.
const LOW_TOP: f32 = -18.0;

/// Rough heights between -25 and 25 m.
fn rough() -> SurfaceSpec {
    SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(|n: [f64; 3]| {
            25.0 * (37.0 * n[0]).sin()
                * (31.0 * n[1] + 0.5).cos()
                * (0.6 + 0.4 * (23.0 * n[2]).sin())
        }),
        max_height: 25.0,
        max_level: 4,
        temperature: 250.0,
    }
}

/// The root, the body, and a light.
fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(rough());
    let mut light = Body::new(7, ROOT, 4000.0, 1.0, [9000.0, 2000.0, 9000.0]);
    light.matter = Matter::Hot(1000.0, 7000.0);
    vec![
        Body::new(ROOT, ROOT_PARENT, 10.0 * EXTENT, 0.0, [0.0; 3]),
        body,
        light,
    ]
}

/// The low sheet's tile of `key`: a level fluid top at [`LOW_TOP`],
/// present everywhere, blue, half clear.
fn low_tile(key: &SurfaceKey) -> Vec<u8> {
    let q = TILE_QUADS;
    let tile = SheetTile {
        key: *key,
        state: State::Fluid,
        density: 777.0,
        refractive_index: 1.2,
        rhythm_rates: Vec::new(),
        top: vec![LOW_TOP; gx_core::sheet::TOP_COUNT],
        parent_top: vec![LOW_TOP; gx_core::sheet::PARENT_TOP_COUNT],
        presence: vec![255; VERTEX_COUNT],
        parent_presence: vec![255; (q / 2 + 1) * (q / 2 + 1)],
        albedo: vec![[20, 60, 210].map(sheet::albedo_from_u8); VERTEX_COUNT],
        clarity: vec![[128, 128, 128]; VERTEX_COUNT],
        roughness: vec![60; VERTEX_COUNT],
        temperature: vec![250.0; VERTEX_COUNT],
        rhythm_terms: Vec::new(),
        parent_rhythm_terms: Vec::new(),
    };
    let bytes = gx_core::sheet::encode(&tile, Compression::None);
    gx_core::sheet::validate(key, &bytes).expect("a valid sheet tile");
    bytes
}

/// The low sheet as a stored sheet layer.
fn low_sheet() -> MockLayer {
    let mut l = stored_layer("sheet-low", 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l.stored_surfaces = Some(SurfaceMaker(Arc::new(low_tile)));
    l
}

/// The core library's example fluid sheet, computed by the client.
fn example_sheet() -> MockLayer {
    let mut l = stored_layer("sheet-a", 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.module = SHEET_MODULE.to_vec();
    l.stored = None;
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l
}

/// Puts the camera `height` meters above the reference ellipsoid along `d`,
/// looking straight down.
fn over(u: &mut Universe, d: [f64; 3], height: f64) {
    let n = normal_at(unit(d), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + height) * n[k]);
    let up = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    u.tick();
    let root = u.sim.system().tree().root().frame_id;
    let fwd = (u.api)
        .transform(n.map(|x| -x), BODY, root, Kind::Direction)
        .unwrap();
    let up = u.api.transform(up, BODY, root, Kind::Direction).unwrap();
    u.camera.frame_id = BODY;
    u.camera.position = v(pos);
    u.camera.orientation = look_rotation(v(fwd), v(up));
    u.camera.update_parent(u.sim.system());
}

/// A universe with the sheet layers of `extra`, the camera above the
/// body, settled, and what it draws rendered: the radiance, the frame's
/// stats, and the scene.
fn picture(extra: Vec<MockLayer>, headless: &mut Headless) -> (RadianceImage, FrameStats, Scene) {
    let sheets = !extra.is_empty();
    let mut u = Universe::start_with(bodies(), extra);
    over(&mut u, [1.0, 0.15, 0.1], 600.0);
    u.settle();
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty(), "tiles are drawn");
    if sheets {
        assert!(
            (scene.tiles.iter()).all(|t| !t.tile.geometry.sheets.is_empty()),
            "settled before the sheet arrived"
        );
    }
    headless.render(&scene, None).unwrap();
    let img = headless.read_radiance().unwrap();
    (img, headless.stats(), scene)
}

/// Triangles of the tiles' bases alone, as counted before sheets.
fn base_triangles(scene: &Scene) -> usize {
    (scene.tiles.iter())
        .map(|t| t.tile.indices.len() / 3)
        .sum::<usize>()
        + (scene.surfaces.iter())
            .map(|d| d.mesh.triangle_count())
            .sum::<usize>()
}

/// Triangles of the sheet meshes that can show and are not hidden below
/// another sheet, and how many sheet meshes cannot show.
fn sheet_triangles(scene: &Scene) -> (usize, usize) {
    let mut drawn = 0;
    let mut skipped = 0;
    for t in &scene.tiles {
        for m in &t.tile.geometry.sheets {
            if !m.can_show {
                skipped += 1;
            } else if !m.hidden_below {
                drawn += t.tile.indices.len() / 3;
            }
        }
    }
    (drawn, skipped)
}

/// How many pixels of `a` and `b` differ.
fn differ(a: &RadianceImage, b: &RadianceImage) -> usize {
    let mut n = 0;
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            n += usize::from(a.pixel(x, y) != b.pixel(x, y));
        }
    }
    n
}

#[test]
fn a_sheet_that_cannot_show_is_not_drawn() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let (_, bare, bare_scene) = picture(Vec::new(), &mut headless);
    assert_eq!(bare.triangles, base_triangles(&bare_scene));
    println!("no sheet: {} triangles", bare.triangles);

    for (name, layer, low) in [
        ("the low sheet", low_sheet as fn() -> MockLayer, true),
        ("the example fluid sheet", example_sheet, false),
    ] {
        renderer::sheet_mesh::set_skipping(false);
        let (all_img, all, all_scene) = picture(vec![layer()], &mut headless);
        renderer::sheet_mesh::set_skipping(true);
        let (img, stats, scene) = picture(vec![layer()], &mut headless);
        let (sheet, skipped) = sheet_triangles(&scene);
        let meshes = scene.tiles.len();
        println!(
            "{name}: {} triangles drawn with the skipping, {} without ({} of {meshes} sheet meshes skipped); base alone {}",
            stats.triangles,
            all.triangles,
            skipped,
            base_triangles(&scene)
        );
        assert_eq!(
            sheet_triangles(&all_scene).1,
            0,
            "nothing skipped while off"
        );
        // The base's plus only the sheet meshes that can show.
        assert_eq!(stats.triangles, base_triangles(&scene) + sheet);
        if low {
            // Two universes with the example sheet differ in a few pixels
            // with nothing skipped (54 of 14400 when this was written),
            // so only the low sheet's pictures are compared.
            assert_eq!(
                differ(&img, &all_img),
                0,
                "the picture differs from the one without the skipping"
            );
            // A good share of the drawn entries (15 of 87 when tiles
            // began to split by quarter).
            assert!(skipped > meshes / 8, "{skipped} of {meshes} skipped");
            assert!(stats.triangles < all.triangles);
        }
    }
}
