//! Seeing through a sheet, headless against the mock hub (`rendering.md`
//! section 7 items 10 and 11).
//!
//! One body whose base slopes down across the view, lit by one hot frame
//! straight above the point under the camera, and stored sheet layers
//! with a level top at [`TOP`] m, present everywhere, each with its own
//! made-up material. Values are checked against the formulas of item 10
//! computed here, from pictures of the same view with and without a sheet.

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
use renderer::api::Kind;
use renderer::camera::look_rotation;
use renderer::mock_hub::{stored_layer, MockLayer, SectionMaker, SurfaceMaker};
use renderer::protocol::Attachment;
use renderer::render::headless::{Headless, RadianceImage};
use renderer::sheet_mesh::COSINE_FLOOR;
use std::collections::BTreeSet;
use std::sync::Arc;
use universe::{normal_at, unit, Body, Matter, SurfaceSpec, Universe, VIEW};

/// The root frame.
const ROOT: u64 = 1;
/// The body.
const BODY: u64 = 2;
/// Radius of the body's reference ellipsoid, meters.
const RADIUS: f64 = 1500.0;
/// The body's root extent, meters (as in `sheets_drawn.rs`: the extent the
/// empty cell sections of a sheet layer are placed under).
const EXTENT: f64 = 2.0e7;
/// The light's position in the root frame, meters.
const LIGHT: [f64; 3] = [9000.0, 2000.0, 9000.0];
/// How fast the base's height changes across the view, meters per unit
/// of direction.
const SLOPE: f64 = 150.0;
/// The sheets' top, meters above the reference ellipsoid.
const TOP: f32 = 10.0;
/// The camera's height above the reference ellipsoid, meters.
const HEIGHT: f64 = 600.0;
/// Clarity codes of the partly clear sheets, per band: extinctions of
/// 0.1, about 0.03, and 0.01 per meter.
const CLEAR: [u8; 3] = [128, 112, 96];
/// A clarity that hides what is below at any thickness drawn here.
const OPAQUE: [u8; 3] = [255; 3];

/// The sheet layers, in layer order (the build orders layers by id:
/// `frames`, `main`, then these).
const CLEAR_DARK: usize = 2;
const NO_EXTINCTION: usize = 3;
const CLEAR_BRIGHT: usize = 4;
const OPAQUE_BRIGHT: usize = 5;
const MIRROR_LOW: usize = 6;
const MIRROR_HIGH: usize = 7;
/// The opaque bright sheet again, present over a part of the body only
/// ([`covers`]).
const OPAQUE_PART: usize = 8;
const SHEETS: [usize; 7] = [
    CLEAR_DARK,
    NO_EXTINCTION,
    CLEAR_BRIGHT,
    OPAQUE_BRIGHT,
    MIRROR_LOW,
    MIRROR_HIGH,
    OPAQUE_PART,
];

/// Where the sheet of [`OPAQUE_PART`] is present, by the unit direction
/// from the body's center: on the low side of the slope up to a line
/// 3 m past the point under the camera, where the base is still nearly
/// [`TOP`] below the sheet's top.
fn covers(n: [f64; 3]) -> bool {
    dot(n, across()) < 0.002
}

/// The camera's height for the view of that sheet's edge, meters: low,
/// so that half a quad of the finest tiles is several pixels wide.
const EDGE_HEIGHT: f64 = 30.0;

/// The direction from the body's center toward the light.
fn up() -> [f64; 3] {
    unit(LIGHT)
}

/// The direction the base slopes along: across the view.
fn across() -> [f64; 3] {
    let n = up();
    unit([n[1], -n[0], 0.0])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The base's height along unit direction `n`.
fn base_height(n: [f64; 3]) -> f64 {
    SLOPE * dot(n, across())
}

fn slope_surface() -> SurfaceSpec {
    SurfaceSpec {
        radius_xy: RADIUS,
        radius_z: RADIUS,
        height: Arc::new(base_height),
        max_height: SLOPE,
        max_level: 4,
        temperature: 250.0,
    }
}

fn bodies() -> Vec<Body> {
    let mut body = Body::new(BODY, ROOT, EXTENT, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * RADIUS);
    body.surface = Some(slope_surface());
    let mut light = Body::new(7, ROOT, 4000.0, 1.0, LIGHT);
    light.matter = Matter::Hot(1000.0, 7000.0);
    vec![
        Body::new(ROOT, ROOT_PARENT, 10.0 * EXTENT, 0.0, [0.0; 3]),
        body,
        light,
    ]
}

/// One sheet's made-up material.
#[derive(Clone, Copy)]
struct Material {
    clarity: [u8; 3],
    albedo: [u8; 3],
    roughness: u8,
    refractive_index: f32,
}

/// The sheet tile of `key` with a level top at [`TOP`], of material `m`,
/// present everywhere, or where [`covers`] says when `part`.
fn sheet_tile(key: &SurfaceKey, m: Material, part: bool) -> Vec<u8> {
    let at = |i: usize, j: usize| -> u8 {
        let p = gx_core::surface::vertex_position(key, i as i64, j as i64, 0.0, RADIUS, RADIUS);
        if !part || covers(unit(p)) {
            255
        } else {
            0
        }
    };
    let side = TILE_QUADS + 1;
    let half = TILE_QUADS / 2 + 1;
    let tile = SheetTile {
        key: *key,
        state: State::Fluid,
        density: 777.0,
        refractive_index: m.refractive_index,
        rhythm_rates: Vec::new(),
        top: vec![TOP; sheet::TOP_COUNT],
        parent_top: vec![TOP; sheet::PARENT_TOP_COUNT],
        presence: (0..VERTEX_COUNT).map(|v| at(v % side, v / side)).collect(),
        parent_presence: (0..half * half)
            .map(|p| at(2 * (p % half), 2 * (p / half)))
            .collect(),
        albedo: vec![m.albedo.map(sheet::albedo_from_u8); VERTEX_COUNT],
        clarity: vec![m.clarity; VERTEX_COUNT],
        roughness: vec![m.roughness; VERTEX_COUNT],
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

/// A stored sheet layer on the body of material `m`, present everywhere,
/// or where [`covers`] says when `part`.
fn sheet_layer(id: &str, m: Material, part: bool) -> MockLayer {
    let mut l = stored_layer(id, 4, SectionMaker(Arc::new(empty_cell)));
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l.stored_surfaces = Some(SurfaceMaker(Arc::new(move |k| sheet_tile(k, m, part))));
    l
}

fn start() -> Universe {
    let m = |clarity, albedo, roughness, refractive_index| Material {
        clarity,
        albedo,
        roughness,
        refractive_index,
    };
    Universe::start_with(
        bodies(),
        vec![
            sheet_layer("sheet-a", m(CLEAR, [0; 3], 140, 1.0), false),
            sheet_layer("sheet-b", m([0; 3], [0; 3], 140, 1.0), false),
            sheet_layer("sheet-c", m(CLEAR, [200, 120, 60], 140, 1.0), false),
            sheet_layer("sheet-d", m(OPAQUE, [200, 120, 60], 140, 1.0), false),
            sheet_layer("sheet-e", m(OPAQUE, [0; 3], 50, 1.5), false),
            sheet_layer("sheet-f", m(OPAQUE, [0; 3], 50, 2.0), false),
            sheet_layer("sheet-g", m(OPAQUE, [200, 120, 60], 140, 1.0), true),
        ],
    )
}

/// Shows only the sheet layer `shown`, or none.
fn show(u: &mut Universe, shown: Option<usize>) {
    let hidden: BTreeSet<usize> = SHEETS.into_iter().filter(|&l| Some(l) != shown).collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
}

/// Puts the camera `height` m above the reference ellipsoid along `d`,
/// looking straight down.
fn over(u: &mut Universe, d: [f64; 3], height: f64) {
    let n = normal_at(unit(d), RADIUS, RADIUS);
    let pos: [f64; 3] = std::array::from_fn(|k| (RADIUS + height) * n[k]);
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

/// The radiance of the view from above `d` with only the sheet layer
/// `shown`, settled, in a universe started for it (a layer shown over
/// tiles already drawn is not fetched by this harness: noted for the next
/// task), and that universe.
fn picture(
    headless: &mut Headless,
    d: [f64; 3],
    shown: Option<usize>,
) -> (RadianceImage, Universe) {
    picture_from(headless, d, shown, HEIGHT)
}

/// [`picture`] from `height` m above the reference ellipsoid.
fn picture_from(
    headless: &mut Headless,
    d: [f64; 3],
    shown: Option<usize>,
    height: f64,
) -> (RadianceImage, Universe) {
    let mut u = start();
    show(&mut u, shown);
    over(&mut u, d, height);
    u.settle();
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty(), "tiles are drawn");
    if let Some(l) = shown {
        assert!(
            (scene.tiles.iter())
                .all(|t| (u.world.surfaces().sheets(&t.tile.geometry.key).iter())
                    .any(|(h, _)| *h == l)),
            "sheet layer {l} arrived for every drawn tile"
        );
        assert!(
            (scene.tiles.iter()).any(|t| (t.tile.geometry.sheets.iter()).any(|m| m.layer == l)),
            "sheet layer {l} is drawn"
        );
    }
    // Nothing of a hidden sheet layer is drawn, as a mesh or as optical
    // depth over the base.
    for t in &scene.tiles {
        let g = &t.tile.geometry;
        assert!(
            g.sheets.iter().all(|m| Some(m.layer) == shown),
            "{}: a hidden sheet layer is drawn",
            g.key
        );
        assert!(
            shown.is_some() || g.depth_above.is_empty(),
            "{}: optical depth over the base without a shown sheet",
            g.key
        );
    }
    headless.render(&scene, None).unwrap();
    (headless.read_radiance().unwrap(), u)
}

/// The mean of the four pixels around the picture's center: the point
/// straight under the camera.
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

/// Extinction per band of clarity codes `c`, per meter.
fn extinction(c: [u8; 3]) -> [f64; 3] {
    c.map(|v| f64::from(sheet::extinction(v)))
}

/// Under the camera, looking straight down: the sheet's thickness, and
/// the cosines `n . v` at the sheet's level top and `n . l` at the
/// sloping base.
fn under_camera() -> (f64, f64, f64) {
    let d = f64::from(TOP) - base_height(up());
    // The base rises SLOPE / RADIUS per meter across, along the light.
    let ndl = 1.0 / (1.0 + (SLOPE / RADIUS).powi(2)).sqrt();
    (d, 1.0, ndl)
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs() + 1.0e-6,
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn seeing_through_a_sheet_follows_the_rule() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let (base, _) = picture(&mut headless, up(), None);
    let (d, ndv, ndl) = under_camera();
    assert!(f64::from(COSINE_FLOOR) < ndl);
    let k = extinction(CLEAR);

    // A clear, dark sheet without mirror: what is below times T(s_v),
    // lit through T(s_l).
    let dark = picture(&mut headless, up(), Some(CLEAR_DARK)).0;
    let (b, s) = (center(&base), center(&dark));
    println!("base {b:?}, through a dark sheet {s:?}, d {d}");
    for n in 0..3 {
        let t_v = (-k[n] * d / ndv).exp();
        let t_l = (-k[n] * d / ndl).exp();
        close(s[n] / b[n], t_v * t_l, 0.03, &format!("band {n} through"));
        // The light on the base under the sheet falls with thickness.
        assert!(s[n] / b[n] < 0.99 * t_v || k[n] * d < 0.05);
    }
    // Along the slope: where the sheet covers the base, the base shows
    // through near the edge and fades with thickness, band by band in the
    // order the clarity gives (red is least clear).
    let y = VIEW.1 / 2;
    let ratios: Vec<[f64; 3]> = (0..VIEW.0)
        .map(|x| {
            let (p, q) = (dark.pixel(x, y), base.pixel(x, y));
            std::array::from_fn(|n| f64::from(p[n]) / f64::from(q[n]).max(1.0e-9))
        })
        .collect();
    let covered: Vec<usize> = (0..ratios.len())
        .filter(|&x| ratios[x][0] < 0.995)
        .collect();
    assert!(covered.len() > 20, "the sheet covers part of the view");
    for &x in &covered {
        let r = ratios[x];
        assert!(r[0] <= r[1] + 1.0e-3 && r[1] <= r[2] + 1.0e-3, "{x}: {r:?}");
    }
    let (first, last) = (covered[0], *covered.last().unwrap());
    let (edge, deep) = if ratios[first][0] > ratios[last][0] {
        (first, last)
    } else {
        (last, first)
    };
    assert!(ratios[edge][0] > 0.7, "near the edge: {:?}", ratios[edge]);
    assert!(ratios[deep][0] < 0.02, "where thick: {:?}", ratios[deep]);
    let step = if edge < deep { 1 } else { -1 };
    let mut x = edge as i64;
    while x != deep as i64 {
        let next = x + step;
        assert!(
            ratios[next as usize][0] <= ratios[x as usize][0] + 2.0e-3,
            "fades with thickness at {next}"
        );
        x = next;
    }

    // No extinction: the base unchanged (no mirror term at an index of 1).
    let none = picture(&mut headless, up(), Some(NO_EXTINCTION)).0;
    // Schlick's F at an index of 1 is (1 - n . v)^5: below 1e-4 in the
    // middle of the view, where the base must show unchanged to the float
    // target's precision; toward the edges the base only darkens by it.
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            let (p, q) = (none.pixel(x, y), base.pixel(x, y));
            if q[3] == 0.0 {
                continue;
            }
            let middle = x.abs_diff(VIEW.0 / 2) < 30 && y.abs_diff(VIEW.1 / 2) < 20;
            for n in 0..3 {
                let (p, q) = (f64::from(p[n]), f64::from(q[n]));
                if middle {
                    close(p, q, 2.0e-3, "no extinction");
                } else {
                    // Toward the edge of the body `n . v` falls to 0 and
                    // `1 - F` with it, so a pixel on the very edge may be
                    // nearly dark: only the inner part has a lower bound.
                    let inner =
                        x.abs_diff(VIEW.0 / 2) < VIEW.0 / 4 && y.abs_diff(VIEW.1 / 2) < VIEW.1 / 4;
                    assert!(p <= q * 1.002, "({x}, {y}): {p} {q}");
                    assert!(!inner || p >= 0.7 * q, "({x}, {y}): {p} {q}");
                }
            }
        }
    }

    // A bright sheet: (1 - T(s_v)) times what the opaque sheet of the
    // same albedo returns, plus what is below as above; where it is thick
    // it returns the whole albedo.
    let opaque = picture(&mut headless, up(), Some(OPAQUE_BRIGHT)).0;
    let bright = picture(&mut headless, up(), Some(CLEAR_BRIGHT)).0;
    let (o, s) = (center(&opaque), center(&bright));
    for n in 0..3 {
        let t_v = (-k[n] * d / ndv).exp();
        let t_l = (-k[n] * d / ndl).exp();
        let want = (1.0 - t_v) * o[n] + t_v * t_l * b[n];
        close(s[n], want, 0.03, &format!("band {n} bright"));
    }
    let (p, q) = (bright.pixel(deep as u32, y), opaque.pixel(deep as u32, y));
    close(
        f64::from(p[0]),
        f64::from(q[0]),
        0.03,
        "thick returns albedo",
    );
    // The opaque sheet hides the base and returns its albedo: its bands
    // keep the albedo's ratios against the grey base's.
    close(
        o[0] / o[2],
        200.0 / 60.0 * b[0] / b[2],
        0.03,
        "opaque albedo",
    );
}

#[test]
fn the_mirror_reflection_follows_the_half_vector_and_the_index() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    // Camera and light along one line: the highlight under the camera,
    // with F the reflectance at normal incidence there.
    let low = picture(&mut headless, up(), Some(MIRROR_LOW)).0;
    let high = picture(&mut headless, up(), Some(MIRROR_HIGH)).0;
    let (l, h) = (center(&low), center(&high));
    println!("mirror: index 1.5 {l:?}, index 2 {h:?}");
    let want = f64::from(sheet::mirror_reflectance(2.0) / sheet::mirror_reflectance(1.5));
    for n in 0..3 {
        assert!(l[n] > 0.0);
        close(h[n] / l[n], want, 0.03, &format!("band {n} index"));
    }
    let brightest = |img: &RadianceImage| {
        let mut best = (0, 0, f32::MIN);
        for y in 0..VIEW.1 {
            for x in 0..VIEW.0 {
                let p = img.pixel(x, y);
                let s = p[0] + p[1] + p[2];
                if s > best.2 {
                    best = (x, y, s);
                }
            }
        }
        (f64::from(best.0) + 0.5, f64::from(best.1) + 0.5)
    };
    let (x, y) = brightest(&low);
    assert!((x - f64::from(VIEW.0) / 2.0).abs() <= 2.0, "{x}");
    assert!((y - f64::from(VIEW.1) / 2.0).abs() <= 2.0, "{y}");

    // The camera to one side, over the deeper part of the sheet: the
    // highlight is where the top's normal
    // halves the directions to the camera and to the light.
    let a = 0.08;
    let (n, e) = (up(), across());
    let side = unit(std::array::from_fn(|k| n[k] - a * e[k]));
    let (img, mut u) = picture(&mut headless, side, Some(MIRROR_LOW));
    let cam: [f64; 3] = side.map(|x| (RADIUS + HEIGHT) * x);
    let r = RADIUS + f64::from(TOP);
    // Search the top near the camera for where n . h is largest.
    let f = unit([
        side[1] * e[2] - side[2] * e[1],
        side[2] * e[0] - side[0] * e[2],
        side[0] * e[1] - side[1] * e[0],
    ]);
    let along = |s: f64, t: f64| unit(std::array::from_fn(|k| side[k] + s * e[k] + t * f[k]));
    let score = |q: [f64; 3]| {
        let at = q.map(|x| r * x);
        let to = |o: [f64; 3]| unit(std::array::from_fn(|k| o[k] - at[k]));
        let (v, l) = (to(cam), to(LIGHT));
        dot(q, unit(std::array::from_fn(|k| v[k] + l[k])))
    };
    let (mut s0, mut t0, mut step) = (0.0, 0.0, 0.05);
    for _ in 0..40 {
        let mut best = (score(along(s0, t0)), s0, t0);
        for (ds, dt) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let (s1, t1) = (s0 + ds * step, t0 + dt * step);
            let c = score(along(s1, t1));
            if c > best.0 {
                best = (c, s1, t1);
            }
        }
        if (best.1, best.2) == (s0, t0) {
            step *= 0.5;
        }
        (s0, t0) = (best.1, best.2);
    }
    let p = along(s0, t0);
    u.tick();
    let at = (u.api).project(BODY, p.map(|x| r * x)).unwrap().unwrap();
    let (x, y) = brightest(&img);
    println!(
        "highlight at ({x}, {y}), the half vector says ({}, {})",
        at.x, at.y
    );
    assert!(
        (x - at.x).abs() <= 2.5 && (y - at.y).abs() <= 2.5,
        "highlight at ({x}, {y}), the half vector says ({}, {})",
        at.x,
        at.y
    );
}

/// A place a sheet does not cover is not darkened by it (`rendering.md`
/// section 7 item 10: the light on what is below is dimmed along the
/// line through the sheet; item 9: a sheet is drawn only where it is
/// present). An opaque sheet present over a part of the body: every
/// pixel shows either the sheet, as where it is present everywhere, or
/// the base exactly as without any sheet, up to the sheet's very edge.
#[test]
fn beside_the_edge_of_a_sheet_the_base_is_lit_as_without_it() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let (base, _) = picture_from(&mut headless, up(), None, EDGE_HEIGHT);
    let whole = picture_from(&mut headless, up(), Some(OPAQUE_BRIGHT), EDGE_HEIGHT).0;
    let part = picture_from(&mut headless, up(), Some(OPAQUE_PART), EDGE_HEIGHT).0;
    let near = |p: [f32; 4], q: [f32; 4], rel: f64| {
        (0..3).all(|n| {
            let (p, q) = (f64::from(p[n]), f64::from(q[n]));
            (p - q).abs() <= rel * q.abs() + 1.0e-6
        })
    };
    let (mut bare, mut covered) = (0usize, 0usize);
    for y in VIEW.1 / 4..3 * VIEW.1 / 4 {
        for x in VIEW.0 / 4..3 * VIEW.0 / 4 {
            let (p, b, w) = (part.pixel(x, y), base.pixel(x, y), whole.pixel(x, y));
            if b[3] == 0.0 {
                continue;
            }
            // Where the base rises above the level top the whole sheet's
            // picture shows the base too: counted as bare.
            if near(p, b, 0.02) {
                bare += 1;
            } else if near(p, w, 0.02) {
                covered += 1;
            }
            // No pixel is darker than both: a pixel the edge crosses
            // shows one or the other (or between them), never the base
            // lit through a sheet that is not over it.
            for n in 0..3 {
                let (p, lo) = (f64::from(p[n]), f64::from(b[n].min(w[n])));
                assert!(p >= 0.97 * lo, "({x}, {y}) band {n}: {p} below {lo}");
            }
        }
    }
    println!("bare {bare}, covered {covered}");
    assert!(bare > 300 && covered > 300, "both sides are in view");
}
