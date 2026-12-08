//! Sheets overhead seen from inside a lower sheet, headless against the
//! mock hub (`rendering.md` section 7 item 14).
//!
//! One body with a level base, lit by one hot frame straight above the
//! point under the camera, and stored sheet layers, each level and with its
//! own made-up material: a lower clear sheet with a top at [`LOW`] m, and
//! three higher sheets with a top at [`HIGH`] m: an opaque one, a clear
//! one, and a clear one with a wide hole around the camera. The camera is
//! inside the lower sheet looking up at the light.

#[path = "common/universe.rs"]
mod universe;

use gx_core::key::SurfaceKey;
use gx_core::matter::Compression;
use gx_core::registry::ROOT_PARENT;
use gx_core::sheet::{self, SheetTile, State};
use gx_core::surface::{vertex_direction, TILE_QUADS, VERTEX_COUNT};
use gx_core::units::Vec3;
use renderer::api::Kind;
use renderer::camera::look_rotation;
use renderer::inside::InsideView;
use renderer::mock_hub::{stored_layer, MockLayer, SectionMaker, SurfaceMaker};
use renderer::protocol::Attachment;
use renderer::render::headless::{Headless, RadianceImage};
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
const EXTENT: f64 = 7.0e4;
/// The light's position in the root frame, meters.
const LIGHT: [f64; 3] = [9000.0, 2000.0, 9000.0];
/// The lower sheet's top, meters above the reference ellipsoid (the base
/// is level at 0).
const LOW: f32 = 40.0;
/// The higher sheets' top, meters.
const HIGH: f32 = 65.0;
/// Clarity codes of the lower sheet, per band.
const LOW_CLARITY: [u8; 3] = [128, 112, 96];
/// Clarity codes of the clear higher sheets, per band.
const HIGH_CLARITY: [u8; 3] = [96, 112, 104];
/// A clarity that lets nothing through at any depth used here.
const OPAQUE: [u8; 3] = [255; 3];

/// The sheet layers, in layer order (`frames`, `main`, then these).
const LOWER: usize = 2;
const OPAQUE_ABOVE: usize = 3;
const CLEAR_ABOVE: usize = 4;
const HOLED_ABOVE: usize = 5;
const SHEETS: [usize; 4] = [LOWER, OPAQUE_ABOVE, CLEAR_ABOVE, HOLED_ABOVE];

/// The direction from the body's center toward the light.
fn up() -> [f64; 3] {
    unit(LIGHT)
}

fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(|_| 0.0),
        max_height: 1.0,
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

/// Whether a holed sheet is present along unit direction `d`: not within
/// a wide cap around [`up`], far wider than the view from under it.
fn holed_present(d: [f64; 3]) -> bool {
    let u = up();
    d[0] * u[0] + d[1] * u[1] + d[2] * u[2] < 0.9
}

/// The sheet tile of `key`: a level top at `top`, of `clarity` and
/// `albedo`, a refractive index of 1 (no mirror term at normal
/// incidence), present everywhere, or by [`holed_present`] when `holed`.
fn sheet_tile(
    key: &SurfaceKey,
    top: f32,
    clarity: [u8; 3],
    albedo: [u8; 3],
    holed: bool,
) -> Vec<u8> {
    let q = TILE_QUADS as i64;
    let present = |i: i64, j: i64| {
        let p = !holed || holed_present(unit(vertex_direction(key, i, j)));
        if p {
            255u8
        } else {
            0
        }
    };
    let inner = (0..=q).flat_map(|j| (0..=q).map(move |i| (i, j)));
    let parents = (0..=q / 2).flat_map(|m| (0..=q / 2).map(move |k| (k, m)));
    let tile = SheetTile {
        key: *key,
        state: State::Fluid,
        density: 777.0,
        refractive_index: 1.0,
        rhythm_rates: Vec::new(),
        top: vec![top; sheet::TOP_COUNT],
        parent_top: vec![top; sheet::PARENT_TOP_COUNT],
        presence: inner.map(|(i, j)| present(i, j)).collect(),
        parent_presence: parents.map(|(k, m)| present(2 * k, 2 * m)).collect(),
        albedo: vec![albedo.map(sheet::albedo_from_u8); VERTEX_COUNT],
        clarity: vec![clarity; VERTEX_COUNT],
        roughness: vec![140; VERTEX_COUNT],
        temperature: vec![250.0; VERTEX_COUNT],
        rhythm_terms: Vec::new(),
        parent_rhythm_terms: Vec::new(),
    };
    let bytes = sheet::encode(&tile, Compression::None);
    sheet::validate(key, &bytes).expect("a valid sheet tile");
    bytes
}

fn sheet_layer(id: &str, top: f32, clarity: [u8; 3], albedo: [u8; 3], holed: bool) -> MockLayer {
    // No cell key is asked of a sheet layer (`client-compute.md` 2.4).
    let mut l = stored_layer(id, 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l.stored_surfaces = Some(SurfaceMaker(Arc::new(move |k| {
        sheet_tile(k, top, clarity, albedo, holed)
    })));
    l
}

/// A universe showing only the sheet layers `shown`.
fn start(shown: &[usize]) -> Universe {
    let mut u = Universe::start_with(
        bodies(),
        vec![
            sheet_layer("sheet-a", LOW, LOW_CLARITY, [0; 3], false),
            sheet_layer("sheet-b", HIGH, OPAQUE, [200, 120, 60], false),
            sheet_layer("sheet-c", HIGH, HIGH_CLARITY, [0; 3], false),
            sheet_layer("sheet-d", HIGH, HIGH_CLARITY, [200, 120, 60], true),
        ],
    );
    let hidden: BTreeSet<usize> = SHEETS.into_iter().filter(|l| !shown.contains(l)).collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
    u
}

/// Puts the camera `height` m above the reference ellipsoid under the
/// light, looking straight up.
fn place(u: &mut Universe, height: f64) {
    let n = normal_at(up(), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + height) * n[k]);
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    u.tick();
    let root = u.sim.system().tree().root().frame_id;
    let fwd = u.api.transform(n, BODY, root, Kind::Direction).unwrap();
    let side = (u.api)
        .transform([0.0, 0.0, 1.0], BODY, root, Kind::Direction)
        .unwrap();
    u.camera.frame_id = BODY;
    u.camera.position = v(pos);
    u.camera.orientation = look_rotation(v(fwd), v(side));
    u.camera.update_parent(u.sim.system());
}

/// The picture looking up from `height` m with the sheet layers `shown`,
/// and where the camera is in a sheet.
fn view(
    headless: &mut Headless,
    shown: &[usize],
    height: f64,
) -> (RadianceImage, Option<InsideView>) {
    let mut u = start(shown);
    place(&mut u, height);
    u.settle();
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty(), "tiles are drawn");
    for l in shown {
        assert!(
            (scene.tiles.iter()).any(|t| (t.tile.geometry.sheets.iter()).any(|m| m.layer == *l)),
            "sheet layer {l} is drawn"
        );
    }
    headless.render(&scene, None).unwrap();
    (headless.read_radiance().unwrap(), scene.inside.clone())
}

/// The mean of the four pixels around the picture's center.
fn center(img: &RadianceImage) -> [f64; 3] {
    let (x, y) = (VIEW.0 / 2, VIEW.1 / 2);
    let mut s = [0.0; 3];
    for (px, py) in [(x - 1, y - 1), (x, y - 1), (x - 1, y), (x, y)] {
        let p = img.pixel(px, py);
        for b in 0..3 {
            s[b] += f64::from(p[b]) / 4.0;
        }
    }
    s
}

/// The brightest value of any pixel and band.
fn brightest(img: &RadianceImage) -> f64 {
    let mut m = 0.0f64;
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            for v in img.pixel(x, y).iter().take(3) {
                m = m.max(f64::from(*v));
            }
        }
    }
    m
}

fn extinction(c: [u8; 3]) -> [f64; 3] {
    c.map(|v| f64::from(sheet::extinction(v)))
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs() + 1.0e-6,
        "{what}: got {got}, want {want}"
    );
}

/// The camera's depth below the lower sheet's top.
const DEPTH: f64 = 3.0;

#[test]
fn under_an_opaque_sheet_overhead_the_light_is_hidden() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let h = f64::from(LOW) - DEPTH;
    // The lower sheet alone: the light shows, dimmed by the path to the top.
    let (alone, inside) = view(&mut headless, &[LOWER], h);
    assert_eq!(inside.expect("inside the lower sheet").layer, LOWER);
    let lit = center(&alone);
    assert!(
        lit.iter().all(|&v| v > 0.0),
        "the light is in view: {lit:?}"
    );
    // The opaque sheet overhead hides it, and shows dark: no light crosses
    // it from the lights' side.
    let (under, inside) = view(&mut headless, &[LOWER, OPAQUE_ABOVE], h);
    assert_eq!(inside.expect("inside the lower sheet").layer, LOWER);
    let dark = center(&under);
    println!("light alone {lit:?}, under the opaque sheet {dark:?}");
    for b in 0..3 {
        assert!(dark[b] < 1.0e-4 * lit[b], "band {b}: {dark:?} {lit:?}");
    }
    let m = brightest(&under);
    assert!(m < 1.0e-4 * lit[2].max(lit[0]), "every pixel is dark: {m}");
}

#[test]
fn under_a_clear_sheet_overhead_the_light_is_dimmed_by_both_paths() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    // Above every sheet, outside them: the light as it is.
    let (above, inside) = view(&mut headless, &[LOWER, CLEAR_ABOVE], f64::from(HIGH) + 0.5);
    assert!(inside.is_none(), "above the tops is outside");
    let (under, inside) = view(&mut headless, &[LOWER, CLEAR_ABOVE], f64::from(LOW) - DEPTH);
    let inside = inside.expect("inside the lower sheet");
    assert_eq!(inside.layer, LOWER);
    let (o, i) = (center(&above), center(&under));
    println!("light from above {o:?}, from inside under a clear sheet {i:?}");
    // Both sheets' albedo is 0: the light crosses the higher sheet's
    // thickness along its normal, then the camera's depth in the lower one.
    let (kl, kh) = (extinction(LOW_CLARITY), extinction(HIGH_CLARITY));
    let thick = f64::from(HIGH - LOW);
    for b in 0..3 {
        assert!(o[b] > 0.0, "the light is in view");
        close(
            i[b] / o[b],
            (-kl[b] * DEPTH - kh[b] * thick).exp(),
            0.03,
            &format!("band {b}"),
        );
    }
}

#[test]
fn beside_the_edge_of_a_sheet_overhead_the_picture_is_unchanged() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let h = f64::from(LOW) - DEPTH;
    let (alone, _) = view(&mut headless, &[LOWER], h);
    let (holed, inside) = view(&mut headless, &[LOWER, HOLED_ABOVE], h);
    assert_eq!(inside.expect("inside the lower sheet").layer, LOWER);
    let mut differ = 0;
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            let (a, b) = (alone.pixel(x, y), holed.pixel(x, y));
            for c in 0..3 {
                let (a, b) = (f64::from(a[c]), f64::from(b[c]));
                differ += usize::from((a - b).abs() > 1.0e-3 * a.abs() + 1.0e-9);
            }
        }
    }
    assert_eq!(differ, 0, "pixels differ from the view without the sheet");
}
