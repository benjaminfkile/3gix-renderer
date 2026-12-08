//! The view from inside a sheet, headless against the mock hub
//! (`rendering.md` section 7 item 14, section 8 rule 3).
//!
//! One body with a level base, lit by one hot frame straight above the
//! point under the camera, and stored sheet layers with a level top at
//! [`TOP`] m, present everywhere, each with its own made-up material.
//! Values are checked against the formulas of item 14 computed here, from
//! pictures of the same view with and without a sheet.

#[path = "common/universe.rs"]
mod universe;

use gx_core::key::CellKey;
use gx_core::key::SurfaceKey;
use gx_core::matter::{Compression, Section};
use gx_core::registry::ROOT_PARENT;
use gx_core::sheet::{self, SheetTile, State};
use gx_core::surface::{TILE_QUADS, VERTEX_COUNT};
use gx_core::units::Meters;
use gx_core::units::Vec3;
use renderer::api::{FlightInput, Kind};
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
const EXTENT: f64 = 2.0e7;
/// The light's position in the root frame, meters.
const LIGHT: [f64; 3] = [9000.0, 2000.0, 9000.0];
/// The sheets' top, meters above the reference ellipsoid (the base is
/// level at 0).
const TOP: f32 = 40.0;
/// Clarity codes of the partly clear sheets, per band.
const CLEAR: [u8; 3] = [128, 112, 96];
/// A clarity that lets nothing through at any depth used here.
const OPAQUE: [u8; 3] = [255; 3];

/// The sheet layers, in layer order (`frames`, `main`, then these).
const CLEAR_DARK: usize = 2;
const CLEAR_BRIGHT: usize = 3;
const OPAQUE_BRIGHT: usize = 4;
const SHEETS: [usize; 3] = [CLEAR_DARK, CLEAR_BRIGHT, OPAQUE_BRIGHT];

/// The direction from the body's center toward the light.
fn up() -> [f64; 3] {
    unit(LIGHT)
}

fn level_surface() -> SurfaceSpec {
    SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(|_| 0.0),
        max_height: 1.0,
        max_level: 4,
        temperature: 250.0,
    }
}

fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(level_surface());
    let mut light = Body::new(7, ROOT, 4000.0, 1.0, LIGHT);
    light.matter = Matter::Hot(1000.0, 7000.0);
    vec![
        Body::new(ROOT, ROOT_PARENT, 10.0 * EXTENT, 0.0, [0.0; 3]),
        body,
        light,
    ]
}

/// The sheet tile of `key` with a level top at [`TOP`], present
/// everywhere, of `clarity` and `albedo`, with a refractive index of 1 (no
/// mirror term at normal incidence).
fn sheet_tile(key: &SurfaceKey, clarity: [u8; 3], albedo: [u8; 3]) -> Vec<u8> {
    let tile = SheetTile {
        key: *key,
        state: State::Fluid,
        density: 777.0,
        refractive_index: 1.0,
        rhythm_rates: Vec::new(),
        top: vec![TOP; sheet::TOP_COUNT],
        parent_top: vec![TOP; sheet::PARENT_TOP_COUNT],
        presence: vec![255; VERTEX_COUNT],
        parent_presence: vec![255; (TILE_QUADS / 2 + 1) * (TILE_QUADS / 2 + 1)],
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

/// The empty matter section of `key` under the body's extent.
fn empty_cell(key: &CellKey) -> Vec<u8> {
    let g = key.geometry(Meters::new(EXTENT));
    let s = Section::empty(*key, g.origin, g.edge).expect("an empty section");
    gx_core::matter::encode(&s, Compression::None)
}

fn sheet_layer(id: &str, clarity: [u8; 3], albedo: [u8; 3]) -> MockLayer {
    let mut l = stored_layer(id, 4, SectionMaker(Arc::new(empty_cell)));
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l.stored_surfaces = Some(SurfaceMaker(Arc::new(move |k| {
        sheet_tile(k, clarity, albedo)
    })));
    l
}

/// A universe showing only the sheet layer `shown`, or none.
fn start(shown: Option<usize>) -> Universe {
    let mut u = Universe::start_with(
        bodies(),
        vec![
            sheet_layer("sheet-a", CLEAR, [0; 3]),
            sheet_layer("sheet-b", CLEAR, [200, 120, 60]),
            sheet_layer("sheet-c", OPAQUE, [200, 120, 60]),
        ],
    );
    let hidden: BTreeSet<usize> = SHEETS.into_iter().filter(|&l| Some(l) != shown).collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
    u
}

/// Puts the camera `height` m above the reference ellipsoid under the
/// light, looking straight down, or straight up when `looking_up`.
fn place(u: &mut Universe, height: f64, looking_up: bool) {
    let n = normal_at(up(), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + height) * n[k]);
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    u.tick();
    let root = u.sim.system().tree().root().frame_id;
    let look = if looking_up { n } else { n.map(|x| -x) };
    let fwd = (u.api)
        .transform(look, BODY, root, Kind::Direction)
        .unwrap();
    let side = (u.api)
        .transform([0.0, 0.0, 1.0], BODY, root, Kind::Direction)
        .unwrap();
    u.camera.frame_id = BODY;
    u.camera.position = v(pos);
    u.camera.orientation = look_rotation(v(fwd), v(side));
    u.camera.update_parent(u.sim.system());
}

/// A view from `height` m above the reference ellipsoid with only the
/// sheet layer `shown`: its radiance, where the camera is in a sheet, the
/// distance to the base under the camera along each pixel of the middle
/// row (looking down), and the light's intensity and distance.
struct View {
    img: RadianceImage,
    inside: Option<InsideView>,
    base: Vec<Option<f64>>,
    light: ([f32; 3], f64),
}

fn view(headless: &mut Headless, shown: Option<usize>, height: f64, looking_up: bool) -> View {
    let mut u = start(shown);
    place(&mut u, height, looking_up);
    u.settle();
    let (_, picture, scene) = u.drawn();
    assert!(!scene.tiles.is_empty(), "tiles are drawn");
    if let Some(l) = shown {
        assert!(
            (scene.tiles.iter()).any(|t| (t.tile.geometry.sheets.iter()).any(|m| m.layer == l)),
            "sheet layer {l} is drawn"
        );
    }
    headless.render(&scene, None).unwrap();
    let y = f64::from(VIEW.1) / 2.0;
    let base = (0..VIEW.0)
        .map(|x| picture.raycast(f64::from(x) + 0.5, y).map(|h| h.distance))
        .collect();
    let l = &scene.lights[0];
    let p = l.position.map(f64::from);
    View {
        img: headless.read_radiance().unwrap(),
        inside: scene.inside.clone(),
        base,
        light: (
            l.intensity,
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt(),
        ),
    }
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

/// The middle row's pixel `x` in band `b`, averaged over the two rows
/// around the center.
fn at(img: &RadianceImage, x: u32, b: usize) -> f64 {
    let y = VIEW.1 / 2;
    0.5 * (f64::from(img.pixel(x, y - 1)[b]) + f64::from(img.pixel(x, y)[b]))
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

/// `E` at the top above a camera `depth` m below it, straight under the
/// light: the light's irradiance through the depth (item 14).
fn irradiance(light: ([f32; 3], f64), k: [f64; 3], depth: f64) -> [f64; 3] {
    let (i, d) = light;
    std::array::from_fn(|b| f64::from(i[b]) / (d * d) * (-k[b] * depth).exp())
}

#[test]
fn looking_down_from_just_under_the_top_the_base_dims_band_by_band() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let h = f64::from(TOP) - 0.5;
    let bare = view(&mut headless, None, h, false);
    assert!(bare.inside.is_none(), "no sheet, nothing to be inside");
    let dark = view(&mut headless, Some(CLEAR_DARK), h, false);
    let inside = dark
        .inside
        .as_ref()
        .expect("the camera is inside the sheet");
    assert_eq!(inside.layer, CLEAR_DARK);
    close(inside.depth, 0.5, 1.0e-3, "depth below the top");
    let k = extinction(CLEAR);
    for (got, want) in inside.extinction.iter().zip(k) {
        close(f64::from(*got), want, 1.0e-4, "extinction");
    }
    // A dark sheet adds nothing: each pixel of the base is what it is
    // without the sheet, lit through the whole thickness, times T(s) along
    // the line from the camera.
    let mut checked = 0;
    for x in 0..VIEW.0 {
        let Some(s) = dark.base[x as usize] else {
            continue;
        };
        for (b, k) in k.iter().enumerate() {
            let (got, bare) = (at(&dark.img, x, b), at(&bare.img, x, b));
            if bare <= 0.0 {
                continue;
            }
            let want = bare * (-k * s).exp() * (-k * f64::from(TOP)).exp();
            close(got, want, 0.03, &format!("pixel {x} band {b}, s {s}"));
            checked += 1;
        }
    }
    assert!(checked > 100, "the base fills the middle row: {checked}");
    // Farther along the row, the line is longer and the base darker; red,
    // the least clear band, falls fastest.
    let (mid, edge) = (VIEW.0 / 2, 2);
    let s = (
        dark.base[mid as usize].unwrap(),
        dark.base[edge as usize].unwrap(),
    );
    assert!(s.1 > s.0 + 1.0, "longer toward the edge: {s:?}");
    let ratio = |x: u32, b: usize| at(&dark.img, x, b) / at(&bare.img, x, b);
    for b in 0..3 {
        assert!(
            ratio(edge, b) < ratio(mid, b),
            "dims with distance, band {b}"
        );
    }
    assert!(ratio(edge, 0) < ratio(edge, 1) && ratio(edge, 1) < ratio(edge, 2));
}

#[test]
fn looking_up_the_light_beyond_the_top_is_dimmed_by_the_path_to_the_top() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let depth = 3.0;
    let outside = view(&mut headless, Some(CLEAR_DARK), f64::from(TOP) + 0.5, true);
    assert!(outside.inside.is_none(), "above the top is outside");
    let inside = view(
        &mut headless,
        Some(CLEAR_DARK),
        f64::from(TOP) - depth,
        true,
    );
    let v = inside
        .inside
        .as_ref()
        .expect("the camera is inside the sheet");
    close(v.depth, depth, 1.0e-3, "depth below the top");
    let (o, i) = (center(&outside.img), center(&inside.img));
    println!("light from outside {o:?}, from {depth} m inside {i:?}");
    let k = extinction(CLEAR);
    for b in 0..3 {
        assert!(o[b] > 0.0, "the light is in view");
        close(
            i[b] / o[b],
            (-k[b] * depth).exp(),
            0.02,
            &format!("band {b}"),
        );
    }
}

#[test]
fn deeper_the_added_light_falls_with_the_depth() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let k = extinction(CLEAR);
    let albedo = [200.0, 120.0, 60.0].map(|a: f64| a / 255.0);
    let bare = view(&mut headless, None, 1.0, false);
    let mut glows = Vec::new();
    for depth in [1.0, 8.0] {
        let h = f64::from(TOP) - depth;
        let bright = view(&mut headless, Some(CLEAR_BRIGHT), h, false);
        let v = bright
            .inside
            .as_ref()
            .expect("the camera is inside the sheet");
        let e = irradiance(bright.light, k, depth);
        for b in 0..3 {
            close(f64::from(v.irradiance[b]), e[b], 0.005, "E at the camera");
            close(
                f64::from(v.albedo[b]),
                albedo[b],
                0.01,
                "albedo at the camera",
            );
        }
        // Straight down, the base is h away: what the bare view shows,
        // lit through the sheet and dimmed by T(h), plus the matter's
        // light (1 - T(h)) (albedo / pi) E.
        let c = center(&bright.img);
        let b0 = center(&bare.img);
        for b in 0..3 {
            let t = (-k[b] * h).exp();
            let glow = albedo[b] / std::f64::consts::PI * e[b];
            let want = t * b0[b] * (-k[b] * f64::from(TOP)).exp() + (1.0 - t) * glow;
            close(c[b], want, 0.03, &format!("{depth} m deep, band {b}"));
        }
        glows.push(v.glow());
    }
    for b in 0..3 {
        let want = (-k[b] * 7.0).exp();
        close(
            f64::from(glows[1][b] / glows[0][b]),
            want,
            1.0e-3,
            &format!("band {b} falls with depth"),
        );
        assert!(glows[1][b] < glows[0][b]);
    }
}

#[test]
fn crossing_the_top_changes_the_picture_continuously() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let e = 0.02;
    let above = view(&mut headless, Some(CLEAR_BRIGHT), f64::from(TOP) + e, false);
    let below = view(&mut headless, Some(CLEAR_BRIGHT), f64::from(TOP) - e, false);
    assert!(above.inside.is_none());
    assert!(below.inside.is_some());
    // At an index of 1 the mirror term is (1 - n . v)^5, below 1e-4 in
    // the middle of the view: there the two pictures agree.
    let mut checked = 0;
    for y in VIEW.1 / 2 - 15..VIEW.1 / 2 + 15 {
        for x in VIEW.0 / 2 - 25..VIEW.0 / 2 + 25 {
            let (p, q) = (above.img.pixel(x, y), below.img.pixel(x, y));
            for b in 0..3 {
                close(
                    f64::from(q[b]),
                    f64::from(p[b]),
                    0.02,
                    &format!("({x}, {y}) band {b}"),
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn inside_the_opaque_sheet_the_view_is_its_dark_matter() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let outside = view(
        &mut headless,
        Some(OPAQUE_BRIGHT),
        f64::from(TOP) + 1.0,
        false,
    );
    let inside = view(
        &mut headless,
        Some(OPAQUE_BRIGHT),
        f64::from(TOP) - 1.0,
        false,
    );
    let v = inside
        .inside
        .as_ref()
        .expect("the camera is inside the sheet");
    assert_eq!(v.layer, OPAQUE_BRIGHT);
    let lit = center(&outside.img);
    assert!(lit.iter().all(|&c| c > 0.0), "the top is lit from outside");
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            let p = inside.img.pixel(x, y);
            for b in 0..3 {
                let p = f64::from(p[b]);
                assert!(p.is_finite() && p <= 1.0e-6 * lit[b], "({x}, {y}): {p}");
            }
        }
    }
}

/// The camera's positions over `ticks` ticks flying straight down through
/// the sheet layer `shown` (or none) from just above its top.
fn path(shown: Option<usize>, ticks: usize) -> Vec<[f64; 3]> {
    let mut u = start(shown);
    place(&mut u, f64::from(TOP) + 4.0, false);
    u.settle();
    // A steady speed from the first tick: the cruise speed glides toward
    // the set speed, so both start there.
    u.camera.speed = 2.0;
    u.camera.cruise = 2.0;
    u.api.set_flight_input(Some(FlightInput {
        r#move: [0.0, 0.0, -1.0],
        ..FlightInput::default()
    }));
    (0..ticks)
        .map(|_| {
            u.tick();
            // The camera from the body's origin, root axes.
            let o = u.camera.relative(u.sim.system(), Vec3::zero(), BODY);
            [-o.x, -o.y, -o.z]
        })
        .collect()
}

#[test]
fn the_camera_flies_straight_through_a_sheet() {
    let ticks = 300;
    let through = path(Some(CLEAR_BRIGHT), ticks);
    let bare = path(None, ticks);
    // The sheet changes nothing about the camera's movement.
    assert_eq!(through, bare, "the same path with and without the sheet");
    // The path is the straight line the input gives, and it crosses the
    // top.
    let (a, z) = (through[0], through[ticks - 1]);
    let d: [f64; 3] = std::array::from_fn(|k| z[k] - a[k]);
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let r = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - RADIUS;
    assert!(
        r(a) > f64::from(TOP) && r(z) < f64::from(TOP),
        "crosses the top: from {} to {} m",
        r(a),
        r(z)
    );
    let step = len / (ticks - 1) as f64;
    for (n, p) in through.iter().enumerate() {
        let off: [f64; 3] = std::array::from_fn(|k| p[k] - a[k]);
        let along = (off[0] * d[0] + off[1] * d[1] + off[2] * d[2]) / len;
        let across = ((off[0] * off[0] + off[1] * off[1] + off[2] * off[2]) - along * along)
            .max(0.0)
            .sqrt();
        assert!(across < 1.0e-6, "on the line at {n}: {across}");
        close(
            along,
            step * n as f64,
            1.0e-6,
            &format!("even steps at {n}"),
        );
    }
}
