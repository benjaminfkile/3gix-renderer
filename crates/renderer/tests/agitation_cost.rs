//! The cost of the agitation pattern (`rendering.md` section 7 item 13
//! and section 5), headless against the mock hub: the time of the frame
//! thread's draw list and of one drawn frame for a view full of tiles
//! of a sheet whose top the pattern moves (at least half the sheet
//! meshes drawn displace, the far, coarse ones may not), beside the same view with
//! the agitation hidden and with the sheet hidden. Printed, for the
//! record; the test asserts what is measured (the pattern displaces,
//! the other views carry none), not a time, which
//! depends on the machine. Every value is made up.
//!
//! `cargo test -p renderer --release --test agitation_cost -- --nocapture`

#[path = "common/universe.rs"]
mod universe;

use gx_core::key::{CellKey, SurfaceKey};
use gx_core::matter::{Compression, Section};
use gx_core::overlay::{self, AgitationChannels, OverlayTile};
use gx_core::registry::ROOT_PARENT;
use gx_core::sheet::{self, SheetTile, State};
use gx_core::surface::{TILE_QUADS, VERTEX_COUNT};
use gx_core::units::{Meters, Vec3};
use renderer::api::Kind;
use renderer::camera::look_rotation;
use renderer::mock_hub::{stored_layer, SectionMaker, SurfaceMaker};
use renderer::protocol::Attachment;
use renderer::render::gpu::Exposure;
use renderer::render::headless::{Headless, RadianceImage};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;
use universe::{normal_at, unit, Body, Matter, SurfaceSpec, Universe};

/// The root frame.
const ROOT: u64 = 1;
/// The body.
const BODY: u64 = 2;
/// Radius of the body's reference ellipsoid, meters.
const RADIUS: f64 = 2300.0;
/// The body's root extent, meters.
const EXTENT: f64 = 2.0e7;
/// The camera's height above the reference ellipsoid, meters.
const HEIGHT: f64 = 120.0;
/// The agitation height code: about 0.4 m.
const HEIGHT_CODE: u8 = 180;
/// The agitation length code: about 40 m, long enough for the quads of
/// the tiles drawn to carry its bands.
const LENGTH_CODE: u8 = 130;
/// The layers: `frames`, `main`, `sheet`, `stir`.
const SHEET: usize = 2;
/// The overlay layer's index.
const STIR: usize = 3;
/// Frames timed per view.
const FRAMES: usize = 40;
/// The size of the timed frames, pixels.
const SIZE: (u32, u32) = (1280, 720);

fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 3.1e18, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(|_| -5.0),
        max_height: 5.0,
        max_level: 4,
        temperature: 250.0,
    });
    let mut light = Body::new(7, ROOT, 4000.0, 1.0, [9000.0, 2000.0, 9000.0]);
    light.matter = Matter::Hot(1000.0, 7000.0);
    vec![
        Body::new(ROOT, ROOT_PARENT, 10.0 * EXTENT, 0.0, [0.0; 3]),
        body,
        light,
    ]
}

/// A level, fluid, half clear sheet tile present everywhere.
fn sheet_tile(key: &SurfaceKey) -> Vec<u8> {
    let tile = SheetTile {
        key: *key,
        state: State::Fluid,
        density: 777.0,
        refractive_index: 1.4,
        rhythm_rates: Vec::new(),
        top: vec![12.0; sheet::TOP_COUNT],
        parent_top: vec![12.0; sheet::PARENT_TOP_COUNT],
        presence: vec![255; VERTEX_COUNT],
        parent_presence: vec![255; (TILE_QUADS / 2 + 1) * (TILE_QUADS / 2 + 1)],
        albedo: vec![[30; 3].map(sheet::albedo_from_u8); VERTEX_COUNT],
        clarity: vec![[128; 3]; VERTEX_COUNT],
        roughness: vec![60; VERTEX_COUNT],
        temperature: vec![250.0; VERTEX_COUNT],
        rhythm_terms: Vec::new(),
        parent_rhythm_terms: Vec::new(),
    };
    sheet::encode(&tile, Compression::None)
}

/// Agitation only, everywhere, travelling along one made-up direction.
fn stir_tile(key: &SurfaceKey) -> Vec<u8> {
    let tile = OverlayTile {
        key: *key,
        coverage: vec![255; VERTEX_COUNT],
        albedo: vec![[0; 3]; VERTEX_COUNT],
        roughness: vec![0; VERTEX_COUNT],
        parent_coverage: vec![255; overlay::PARENT_COUNT],
        parent_albedo: vec![[0; 3]; overlay::PARENT_COUNT],
        parent_roughness: vec![0; overlay::PARENT_COUNT],
        agitation: Some(Box::new(AgitationChannels {
            only: true,
            height: vec![HEIGHT_CODE; VERTEX_COUNT],
            length: vec![LENGTH_CODE; VERTEX_COUNT],
            direction: vec![[70, 50, -20]; VERTEX_COUNT],
        })),
    };
    overlay::encode(&tile, Compression::None)
}

fn empty_cell(key: &CellKey) -> Vec<u8> {
    let g = key.geometry(Meters::new(EXTENT));
    let s = Section::empty(*key, g.origin, g.edge).expect("an empty section");
    gx_core::matter::encode(&s, Compression::None)
}

/// The universe with the sheet and the overlay targeting it, `hidden`
/// hidden, the camera [`HEIGHT`] m up looking along the top at a slant.
fn start(hidden: &[usize]) -> Universe {
    let mut sheet_layer = stored_layer("sheet", 4, SectionMaker(Arc::new(empty_cell)));
    sheet_layer.sheet = true;
    sheet_layer.attachment = Attachment::Frames(vec![BODY]);
    sheet_layer.stored_surfaces = Some(SurfaceMaker(Arc::new(sheet_tile)));
    let mut stir = stored_layer("stir", 4, SectionMaker(Arc::new(empty_cell)));
    stir.overlay = true;
    stir.target = Some("sheet".into());
    stir.attachment = Attachment::Frames(vec![BODY]);
    stir.stored_surfaces = Some(SurfaceMaker(Arc::new(stir_tile)));
    let mut u = Universe::start_with(bodies(), vec![sheet_layer, stir]);
    let hidden: BTreeSet<usize> = hidden.iter().copied().collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
    let n = normal_at(unit([0.3, 0.5, 0.8]), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + HEIGHT) * n[k]);
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    u.tick();
    let root = u.sim.system().tree().root().frame_id;
    // Down at a slant: most of the view is the sheet, near and far.
    let side = unit([n[1], -n[0], 0.0]);
    let look: [f64; 3] = std::array::from_fn(|k| -0.8 * n[k] + 0.6 * side[k]);
    let fwd = (u.api)
        .transform(look, BODY, root, Kind::Direction)
        .unwrap();
    let up = (u.api).transform(n, BODY, root, Kind::Direction).unwrap();
    u.camera.frame_id = BODY;
    u.camera.position = v(pos);
    u.camera.orientation = look_rotation(v(fwd), v(up));
    u.camera.update_parent(u.sim.system());
    u.settle();
    u
}

/// The median of `v`, milliseconds.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Times [`FRAMES`] frames of the view with `hidden` hidden, the time
/// running: the frame thread's draw list and scene, and the frame drawn
/// and read back. Returns the medians, milliseconds, the scene's tiles,
/// sheet meshes, and displacing meshes, and the last frame's radiance.
fn measure(headless: &mut Headless, hidden: &[usize]) -> (f64, f64, [usize; 3], RadianceImage) {
    let mut u = start(hidden);
    let exposure = Exposure {
        bias_stops: 0.0,
        fixed_stops: Some(0.0),
        adapt_seconds: Some(0.5),
    };
    let (mut list, mut frame) = (Vec::new(), Vec::new());
    let mut counts = [0; 3];
    for n in 0..FRAMES + 3 {
        u.tick();
        let t0 = Instant::now();
        let (_, _, scene) = u.drawn();
        let t1 = Instant::now();
        headless.render_with(&scene, None, exposure).unwrap();
        let t2 = Instant::now();
        // The first frames upload the tiles: not timed.
        if n >= 3 {
            list.push((t1 - t0).as_secs_f64() * 1e3);
            frame.push((t2 - t1).as_secs_f64() * 1e3);
        }
        let sheets = scene
            .tiles
            .iter()
            .flat_map(|t| t.tile.geometry.sheets.iter());
        counts = [
            scene.tiles.len(),
            sheets.clone().count(),
            sheets.filter(|m| m.displaces()).count(),
        ];
        if counts[2] > 0 {
            assert!(scene.tiles.iter().any(|t| t.tile.agitation.is_some()));
        } else {
            assert!(scene.tiles.iter().all(|t| t.tile.agitation.is_none()));
        }
    }
    let radiance = headless.read_radiance().unwrap();
    (median(list), median(frame), counts, radiance)
}

#[test]
fn the_cost_of_an_agitated_view() {
    let mut headless = Headless::new(SIZE.0, SIZE.1, None).expect("a headless renderer");
    let agitated = measure(&mut headless, &[]);
    let calm = measure(&mut headless, &[STIR]);
    let bare = measure(&mut headless, &[SHEET, STIR]);
    println!("adapter: {}", headless.adapter_name());
    for (what, (list, frame, [tiles, sheets, displaced], _)) in [
        ("agitated", &agitated),
        ("calm", &calm),
        ("no sheet", &bare),
    ] {
        println!(
            "{what}: draw list {list:.3} ms, frame {frame:.3} ms ({}x{}), \
             {tiles} tiles, {sheets} sheet meshes, {displaced} displaced",
            SIZE.0, SIZE.1
        );
    }
    // The view is full of agitated, displaced tiles; the others carry
    // no pattern.
    assert!(agitated.2[2] > 0 && 2 * agitated.2[2] >= agitated.2[1]);
    assert!(calm.2[1] > 0 && calm.2[2] == 0);
    assert_eq!(bare.2[1], 0);
    // The moved top is drawn: the agitated picture is not the calm one.
    let (a, c) = (&agitated.3, &calm.3);
    let differ = (0..SIZE.1)
        .flat_map(|y| (0..SIZE.0).map(move |x| (x, y)))
        .filter(|&(x, y)| a.pixel(x, y) != c.pixel(x, y))
        .count();
    println!("{differ} pixels differ from the calm view");
    assert!(differ * 10 > (SIZE.0 * SIZE.1) as usize);
}
