//! Overlays on a sheet and agitation where the shape cannot show,
//! headless against the mock hub (`rendering.md` section 7 item 13).
//!
//! One body with a level base, lit by one hot frame straight above the
//! point under the camera, a sheet layer with a level, opaque, dark top
//! at [`TOP`] m present everywhere, and an overlay layer targeting it that
//! carries only agitation (AGITATION_ONLY). The mirror reflection of the
//! light under the camera is compared with and without the overlay shown:
//! agitation widens the GGX lobe by `crate::sheet_mesh::mirror_roughness`,
//! so the highlight's peak falls by `(alpha / alpha')^2` and its area grows
//! by about the inverse. Every value is made up.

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
use renderer::render::headless::{Headless, RadianceImage};
use renderer::sheet_mesh::mirror_roughness;
use std::collections::BTreeSet;
use std::sync::Arc;
use universe::{normal_at, unit, Body, Matter, SurfaceSpec, Universe, VIEW};

/// The root frame.
const ROOT: u64 = 1;
/// The body.
const BODY: u64 = 2;
/// Radius of the body's reference ellipsoid, meters.
const RADIUS: f64 = 1500.0;
/// The body's root extent, meters.
const EXTENT: f64 = 2.0e7;
/// The light's position in the root frame, meters.
const LIGHT: [f64; 3] = [9000.0, 2000.0, 9000.0];
/// The sheet's top, meters above the reference ellipsoid.
const TOP: f32 = 10.0;
/// The camera's height above the reference ellipsoid, meters.
const HEIGHT: f64 = 600.0;
/// The sheet's roughness code.
const ROUGHNESS: u8 = 80;
/// The overlay's agitation height code: about 0.01 m.
const HEIGHT_CODE: u8 = 101;
/// The overlay's agitation length code: about 0.5 m, too short for the
/// quads of the tiles drawn to carry (none of its bands is displaced).
const LENGTH_CODE: u8 = 35;
/// The overlay layer's index (the build orders layers by id: `frames`,
/// `main`, `sheet`, then `stir`).
const STIR: usize = 3;

fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(|_| -5.0),
        max_height: 5.0,
        max_level: 4,
        temperature: 250.0,
    });
    let mut light = Body::new(7, ROOT, 4000.0, 1.0, LIGHT);
    light.matter = Matter::Hot(1000.0, 7000.0);
    vec![
        Body::new(ROOT, ROOT_PARENT, 10.0 * EXTENT, 0.0, [0.0; 3]),
        body,
        light,
    ]
}

/// The sheet tile of `key`: a level top at [`TOP`], present everywhere,
/// opaque and dark, of `state`.
fn sheet_tile(key: &SurfaceKey, state: State) -> Vec<u8> {
    let tile = SheetTile {
        key: *key,
        state,
        density: 777.0,
        refractive_index: 1.5,
        rhythm_rates: Vec::new(),
        top: vec![TOP; sheet::TOP_COUNT],
        parent_top: vec![TOP; sheet::PARENT_TOP_COUNT],
        presence: vec![255; VERTEX_COUNT],
        parent_presence: vec![255; (TILE_QUADS / 2 + 1) * (TILE_QUADS / 2 + 1)],
        albedo: vec![[0; 3]; VERTEX_COUNT],
        clarity: vec![[255; 3]; VERTEX_COUNT],
        roughness: vec![ROUGHNESS; VERTEX_COUNT],
        temperature: vec![250.0; VERTEX_COUNT],
        rhythm_terms: Vec::new(),
        parent_rhythm_terms: Vec::new(),
    };
    let bytes = sheet::encode(&tile, Compression::None);
    sheet::validate(key, &bytes).expect("a valid sheet tile");
    bytes
}

/// The overlay tile of `key`: full coverage, a bright made-up material it
/// leaves alone (AGITATION_ONLY), and agitation of [`HEIGHT_CODE`] and
/// [`LENGTH_CODE`].
fn stir_tile(key: &SurfaceKey) -> Vec<u8> {
    let tile = OverlayTile {
        key: *key,
        coverage: vec![255; VERTEX_COUNT],
        albedo: vec![[240; 3]; VERTEX_COUNT],
        roughness: vec![255; VERTEX_COUNT],
        parent_coverage: vec![255; overlay::PARENT_COUNT],
        parent_albedo: vec![[240; 3]; overlay::PARENT_COUNT],
        parent_roughness: vec![255; overlay::PARENT_COUNT],
        agitation: Some(Box::new(AgitationChannels {
            only: true,
            height: vec![HEIGHT_CODE; VERTEX_COUNT],
            length: vec![LENGTH_CODE; VERTEX_COUNT],
            direction: vec![[90, -30, 0]; VERTEX_COUNT],
        })),
    };
    let bytes = overlay::encode(&tile, Compression::None);
    overlay::validate(key, &bytes).expect("a valid overlay tile");
    bytes
}

/// The empty matter section of `key` under the body's extent.
fn empty_cell(key: &CellKey) -> Vec<u8> {
    let g = key.geometry(Meters::new(EXTENT));
    let s = Section::empty(*key, g.origin, g.edge).expect("an empty section");
    gx_core::matter::encode(&s, Compression::None)
}

/// The universe with a sheet of `state` and, when `stir`, the overlay
/// layer targeting it.
fn start(state: State, stir: bool) -> Universe {
    let mut sheet_layer = stored_layer("sheet", 4, SectionMaker(Arc::new(empty_cell)));
    sheet_layer.sheet = true;
    sheet_layer.attachment = Attachment::Frames(vec![BODY]);
    sheet_layer.stored_surfaces = Some(SurfaceMaker(Arc::new(move |k| sheet_tile(k, state))));
    let mut layers = vec![sheet_layer];
    if stir {
        let mut l = stored_layer("stir", 4, SectionMaker(Arc::new(empty_cell)));
        l.overlay = true;
        l.target = Some("sheet".into());
        l.attachment = Attachment::Frames(vec![BODY]);
        l.stored_surfaces = Some(SurfaceMaker(Arc::new(stir_tile)));
        layers.push(l);
    }
    Universe::start_with(bodies(), layers)
}

/// Puts the camera [`HEIGHT`] m above the reference ellipsoid toward the
/// light, looking straight down.
fn over_the_light(u: &mut Universe) {
    let n = normal_at(unit(LIGHT), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + HEIGHT) * n[k]);
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    u.tick();
    let root = u.sim.system().tree().root().frame_id;
    let fwd = (u.api)
        .transform(n.map(|x| -x), BODY, root, Kind::Direction)
        .unwrap();
    let up = (u.api)
        .transform([0.0, 0.0, 1.0], BODY, root, Kind::Direction)
        .unwrap();
    u.camera.frame_id = BODY;
    u.camera.position = v(pos);
    u.camera.orientation = look_rotation(v(fwd), v(up));
    u.camera.update_parent(u.sim.system());
}

/// The radiance of the view, settled, in a universe started for it (as
/// `sheets_seen_through.rs`), with `hidden` hidden.
fn picture(headless: &mut Headless, state: State, stir: bool, hidden: &[usize]) -> RadianceImage {
    let mut u = start(state, stir);
    let hidden: BTreeSet<usize> = hidden.iter().copied().collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
    over_the_light(&mut u);
    u.settle();
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty(), "tiles are drawn");
    assert!(
        (scene.tiles.iter()).any(|t| !t.tile.geometry.sheets.is_empty()),
        "the sheet is drawn"
    );
    // Where the shape cannot show: no band of the pattern moves the top.
    assert!(
        (scene.tiles.iter()).all(|t| t.tile.geometry.sheets.iter().all(|m| !m.displaces())),
        "no band is displaced"
    );
    headless.render(&scene, None).unwrap();
    headless.read_radiance().unwrap()
}

/// The sum of the bands of pixel `(x, y)`.
fn brightness(img: &RadianceImage, x: u32, y: u32) -> f64 {
    img.pixel(x, y).iter().map(|&b| f64::from(b)).sum()
}

/// The mean brightness of the four pixels around the center: the point
/// straight under the camera, where the highlight peaks.
fn peak(img: &RadianceImage) -> f64 {
    let (x, y) = (VIEW.0 / 2, VIEW.1 / 2);
    [(x - 1, y - 1), (x, y - 1), (x - 1, y), (x, y)]
        .iter()
        .map(|&(px, py)| brightness(img, px, py) / 4.0)
        .sum()
}

/// Pixels at least half the peak bright: the highlight's area.
fn half_area(img: &RadianceImage) -> usize {
    let half = 0.5 * peak(img);
    (0..VIEW.1)
        .flat_map(|y| (0..VIEW.0).map(move |x| (x, y)))
        .filter(|&(x, y)| brightness(img, x, y) >= half)
        .count()
}

fn same(a: &RadianceImage, b: &RadianceImage, what: &str) {
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            assert_eq!(a.pixel(x, y), b.pixel(x, y), "{what} at ({x}, {y})");
        }
    }
}

/// On a fluid sheet the agitated highlight is wider and dimmer at its
/// peak by what [`mirror_roughness`] says; hiding the overlay gives the
/// calm picture of a universe without it.
#[test]
fn agitation_widens_and_dims_the_mirror_reflection() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let calm = picture(&mut headless, State::Fluid, true, &[STIR]);
    let stirred = picture(&mut headless, State::Fluid, true, &[]);
    let r = f32::from(ROUGHNESS) / 255.0;
    let g = overlay::Agitation {
        height: overlay::agitation_height(HEIGHT_CODE),
        length: overlay::agitation_length(LENGTH_CODE),
        direction: [0.0; 3],
    };
    let r2 = mirror_roughness(r, &g);
    let (alpha, alpha2) = (f64::from(r * r), f64::from(r2 * r2));
    // At the peak n . h = 1 and n . v = n . l = 1: GGX gives
    // D = 1 / (pi alpha^2) and G = 1, F alike in both.
    let want = (alpha / alpha2).powi(2);
    let (p0, p1) = (peak(&calm), peak(&stirred));
    let (a0, a1) = (half_area(&calm), half_area(&stirred));
    println!("alpha {alpha} -> {alpha2}: peak {p0} -> {p1} (want x{want}), area {a0} -> {a1}");
    assert!(p0 > 0.0 && p1 > 0.0);
    let got = p1 / p0;
    assert!(
        (got - want).abs() <= 0.05 * want,
        "peak ratio {got}, want {want}"
    );
    // Near its peak the lobe's half width grows as alpha, so its area as
    // alpha^2, to within the perspective of the small view.
    let area = a1 as f64 / a0 as f64;
    let wide = (alpha2 / alpha).powi(2);
    assert!(a0 >= 20, "the calm highlight covers {a0} pixels");
    assert!(
        (area - wide).abs() <= 0.2 * wide,
        "area ratio {area}, want about {wide}"
    );
    // Hidden: the calm picture of a universe without the overlay.
    let without = picture(&mut headless, State::Fluid, false, &[]);
    same(&calm, &without, "hidden overlay");
}

/// A solid sheet ignores agitation: the same picture with the overlay
/// shown or hidden.
#[test]
fn a_solid_sheet_ignores_agitation() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let calm = picture(&mut headless, State::Solid, true, &[STIR]);
    let stirred = picture(&mut headless, State::Solid, true, &[]);
    assert!(peak(&calm) > 0.0);
    same(&calm, &stirred, "solid sheet");
}
