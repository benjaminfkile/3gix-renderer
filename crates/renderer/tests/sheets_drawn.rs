//! Sheets drawn as opaque surfaces over surface tiles, headless against
//! the mock hub (`rendering.md` section 7 items 9 and 11, `matter-format.md`
//! sections 13.1 and 13.3).
//!
//! One body with rough made-up heights above and below its reference
//! ellipsoid, lit by one hot frame. Its sheet layers: the core library's
//! example fluid sheet (`sheet-a`, a level top at 0 m), its example solid
//! sheet in two caps about the frame's z axis (`sheet-b`, a level top at
//! 40 m), and a stored sheet with a hole (`sheet-c`, a top above every
//! base height, not present in a band of directions). Every value is made
//! up. Pixels are told apart by their bands: the fluid sheet is far bluer
//! than the base, the holed sheet far redder.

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
use renderer::mock_hub::{stored_layer, MockLayer, SectionMaker, SurfaceMaker};
use renderer::protocol::Attachment;
use renderer::render::gpu::FrameStats;
use renderer::render::headless::{Headless, RadianceImage};
use renderer::render::scene::Scene;
use std::collections::BTreeSet;
use std::sync::Arc;
use universe::{normal_at, unit, Body, Matter, SurfaceSpec, Universe, VIEW};

const SHEET_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-sheet/module.wasm"
));
const SOLID_SHEET_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-sheet-solid/module.wasm"
));
const AGITATION_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-agitation/module.wasm"
));

/// The root frame.
const ROOT: u64 = 1;
/// The body.
const BODY: u64 = 2;
/// Layer indices (the build orders layers by id: `frames`, `main`, then
/// the sheet layers).
const FLUID: usize = 2;
const SOLID: usize = 3;
const HOLED: usize = 4;
/// Radius of the body's reference ellipsoid, meters.
const RADIUS: f64 = 1500.0;
/// The body's root extent, meters: not the one the core library's example
/// sheet and agitation modules place their empty cell sections under. No
/// cell key is asked of a sheet or an overlay layer (`client-compute.md`
/// section 2.4), so those sections never reach the client.
const EXTENT: f64 = 5.0e4;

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

/// A sheet layer computed by the client from `module`, on the body.
fn module_sheet(id: &str, module: &[u8]) -> MockLayer {
    let mut l = stored_layer(id, 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.module = module.to_vec();
    l.stored = None;
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l
}

/// Whether the holed sheet is present along unit direction `d`.
fn holed_present(d: [f64; 3]) -> bool {
    d[1] < 0.05 || d[1] > 0.25
}

/// The holed sheet's tile of `key`: a top at 60 m, red, opaque, present
/// by [`holed_present`].
fn holed_tile(key: &SurfaceKey) -> Vec<u8> {
    let q = TILE_QUADS as i64;
    let dir = |i: i64, j: i64| unit(vertex_direction(key, i, j));
    let byte = |b: bool| if b { 255u8 } else { 0 };
    let inner = (0..=q).flat_map(|j| (0..=q).map(move |i| (i, j)));
    let parents = (0..=q / 2).flat_map(|m| (0..=q / 2).map(move |k| (k, m)));
    let tile = SheetTile {
        key: *key,
        state: State::Solid,
        density: 333.0,
        refractive_index: 1.4,
        rhythm_rates: Vec::new(),
        top: vec![60.0; gx_core::sheet::TOP_COUNT],
        parent_top: vec![60.0; gx_core::sheet::PARENT_TOP_COUNT],
        presence: inner.map(|(i, j)| byte(holed_present(dir(i, j)))).collect(),
        parent_presence: parents
            .map(|(k, m)| byte(holed_present(dir(2 * k, 2 * m))))
            .collect(),
        albedo: vec![[220, 40, 20].map(sheet::albedo_from_u8); VERTEX_COUNT],
        clarity: vec![[255, 255, 255]; VERTEX_COUNT],
        roughness: vec![140; VERTEX_COUNT],
        temperature: vec![250.0; VERTEX_COUNT],
        rhythm_terms: Vec::new(),
        parent_rhythm_terms: Vec::new(),
    };
    let bytes = gx_core::sheet::encode(&tile, Compression::None);
    gx_core::sheet::validate(key, &bytes).expect("a valid sheet tile");
    bytes
}

/// The holed sheet as a stored sheet layer.
fn holed_sheet() -> MockLayer {
    let mut l = stored_layer("sheet-c", 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.sheet = true;
    l.attachment = Attachment::Frames(vec![BODY]);
    l.stored_surfaces = Some(SurfaceMaker(Arc::new(holed_tile)));
    l
}

/// A universe with the three sheet layers, or none.
fn start(sheets: bool) -> Universe {
    let extra = if sheets {
        vec![
            module_sheet("sheet-a", SHEET_MODULE),
            module_sheet("sheet-b", SOLID_SHEET_MODULE),
            holed_sheet(),
        ]
    } else {
        Vec::new()
    };
    Universe::start_with(bodies(), extra)
}

/// The example agitation module as an overlay layer targeting the fluid
/// sheet, computed by the client. Its id sorts after every other layer's.
fn agitation_overlay() -> MockLayer {
    let mut l = stored_layer("z-agitation", 4, SectionMaker(Arc::new(|_| Vec::new())));
    l.module = AGITATION_MODULE.to_vec();
    l.stored = None;
    l.overlay = true;
    l.target = Some("sheet-a".into());
    l.attachment = Attachment::Frames(vec![BODY]);
    l
}

/// Shows only the sheet layers of `shown`.
fn show(u: &mut Universe, shown: &[usize]) {
    let hidden: BTreeSet<usize> = [FLUID, SOLID, HOLED]
        .into_iter()
        .filter(|l| !shown.contains(l))
        .collect();
    u.world.set_hidden_layers(hidden.clone());
    u.fetcher.set_hidden_layers(hidden);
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

/// Counts of the picture's lit pixels: the fluid sheet's (far bluer than
/// red), the holed sheet's (far redder than blue), and the rest.
#[derive(Debug, Default)]
struct Kinds {
    fluid: usize,
    holed: usize,
    other: usize,
}

fn kinds(img: &RadianceImage) -> Kinds {
    let mut k = Kinds::default();
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            let p = img.pixel(x, y);
            if p[..3].iter().all(|v| *v <= 0.0) {
                continue;
            }
            if p[2] > 3.0 * p[0] {
                k.fluid += 1;
            } else if p[0] > 3.0 * p[2] {
                k.holed += 1;
            } else {
                k.other += 1;
            }
        }
    }
    k
}

/// Whether every drawn tile of `u` holds the tiles of the sheet layers
/// `shown`, empty or not.
fn sheets_in(u: &mut Universe, shown: &[usize]) -> bool {
    let (_, _, scene) = u.drawn();
    (scene.tiles.iter()).all(|t| {
        let held = u.world.surfaces().sheets(&t.tile.geometry.key);
        shown.iter().all(|l| held.iter().any(|(h, _)| h == l))
    })
}

/// Settles `u` ([`Universe::settle`]: the view's `settled`, which waits
/// for every wanted tile's shown sheet tiles), checks that the sheet
/// layers `shown` arrived for every drawn tile, and renders what it
/// draws: the radiance, the frame's stats, and the scene.
fn picture(
    u: &mut Universe,
    headless: &mut Headless,
    shown: &[usize],
) -> (RadianceImage, FrameStats, Scene) {
    u.settle();
    assert!(sheets_in(u, shown), "settled before the sheets arrived");
    let (_, _, scene) = u.drawn();
    assert!(
        !scene.tiles.is_empty(),
        "tiles are drawn: surface {}, cells {}, camera {:?} in {}",
        u.world.surfaces().has_surface(BODY),
        scene.surfaces.len(),
        u.camera.position,
        u.camera.frame_id
    );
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

#[test]
fn sheets_draw_opaque_over_the_base() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    // Away from the solid caps.
    let side = [1.0, 0.15, 0.1];

    // Without sheet layers: as before, the same triangles.
    let mut bare = start(false);
    over(&mut bare, side, 600.0);
    let (bare_img, bare_stats, bare_scene) = picture(&mut bare, &mut headless, &[]);
    let bare_kinds = kinds(&bare_img);
    println!("no sheets: {bare_kinds:?}, {bare_stats:?}");
    assert_eq!(bare_stats.triangles, base_triangles(&bare_scene));
    assert_eq!(bare_stats.hidden_below, 0);
    assert!(bare_scene
        .tiles
        .iter()
        .all(|t| t.tile.geometry.sheets.is_empty()));
    assert!(bare_kinds.other > VIEW.0 as usize * VIEW.1 as usize / 2);
    assert_eq!(bare_kinds.fluid + bare_kinds.holed, 0);

    // The level fluid sheet: it shows where the base is lower, the base
    // where it is higher.
    let mut u = start(true);
    show(&mut u, &[FLUID]);
    over(&mut u, side, 600.0);
    let (img, stats, scene) = picture(&mut u, &mut headless, &[FLUID]);
    let k = kinds(&img);
    println!("level sheet: {k:?}, {stats:?}");
    let all = VIEW.0 as usize * VIEW.1 as usize;
    assert!(k.fluid > all / 10, "the sheet shows: {k:?}");
    assert!(k.other > all / 10, "the base shows above it: {k:?}");
    assert!(
        stats.triangles > base_triangles(&scene),
        "sheet triangles count"
    );

    // Every sheet layer hidden: the picture without sheets, and the same
    // triangles.
    show(&mut u, &[]);
    let (img, stats, _) = picture(&mut u, &mut headless, &[]);
    println!("sheets hidden: {stats:?}");
    assert_eq!(stats.triangles, bare_stats.triangles);
    let mut differ = 0;
    for y in 0..VIEW.1 {
        for x in 0..VIEW.0 {
            differ += usize::from(img.pixel(x, y) != bare_img.pixel(x, y));
        }
    }
    assert_eq!(differ, 0, "pixels differ from the picture without sheets");
}

#[test]
fn a_hole_in_a_sheet_shows_the_base() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let mut u = start(true);
    show(&mut u, &[HOLED]);
    over(&mut u, [1.0, 0.15, 0.1], 600.0);
    let all = VIEW.0 as usize * VIEW.1 as usize;
    // The holed sheet over everything: the base shows through its hole.
    show(&mut u, &[HOLED]);
    let (img, stats, _) = picture(&mut u, &mut headless, &[HOLED]);
    let k = kinds(&img);
    println!("holed sheet: {k:?}, {stats:?}");
    assert!(k.holed > all / 10, "the sheet shows: {k:?}");
    assert!(k.other > all / 20, "the base shows in the hole: {k:?}");
    assert_eq!(k.fluid, 0);
}

#[test]
fn the_solid_sheet_lies_over_the_fluid_one() {
    let mut headless = Headless::new(VIEW.0, VIEW.1, None).expect("a wgpu adapter");
    let mut u = start(true);
    show(&mut u, &[FLUID, SOLID]);
    // Over a cap: the solid sheet is present at every vertex there.
    over(&mut u, [0.12, 0.05, 1.0], 300.0);
    let (img, stats, _) = picture(&mut u, &mut headless, &[FLUID, SOLID]);
    let k = kinds(&img);
    println!("solid over fluid: {k:?}, {stats:?}");
    let all = VIEW.0 as usize * VIEW.1 as usize;
    assert!(k.other > all / 2, "the solid sheet shows: {k:?}");
    assert_eq!(k.fluid, 0, "the fluid sheet is under the solid one: {k:?}");
    // The solid sheet lets no light through: the base and the fluid
    // sheet under it are left out.
    assert!(stats.hidden_below > 0, "{stats:?}");
}

#[test]
fn a_view_with_sheets_settles() {
    // Computed sheets (the two example modules) and a stored one, all
    // shown: the view settles once every drawn tile holds all three.
    let mut u = start(true);
    show(&mut u, &[FLUID, SOLID, HOLED]);
    over(&mut u, [1.0, 0.15, 0.1], 600.0);
    u.settle();
    assert!(sheets_in(&mut u, &[FLUID, SOLID, HOLED]));
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty());
    // A computed sheet shows.
    assert!(scene
        .tiles
        .iter()
        .any(|t| (t.tile.geometry.sheets.iter()).any(|m| m.layer == FLUID)));
    // The stored sheet shows.
    assert!(scene
        .tiles
        .iter()
        .any(|t| (t.tile.geometry.sheets.iter()).any(|m| m.layer == HOLED)));
}

#[test]
fn cells_of_sheet_and_overlay_layers_are_never_asked() {
    // The example sheet and agitation modules place their empty cell
    // sections under an extent other than the body's: were a cell key asked
    // of them, every cell of the body would be refused and the view would
    // never settle (`client-compute.md` section 2.4).
    let mut layers = vec![
        module_sheet("sheet-a", SHEET_MODULE),
        module_sheet("sheet-b", SOLID_SHEET_MODULE),
        holed_sheet(),
    ];
    layers.push(agitation_overlay());
    let mut u = Universe::start_with(bodies(), layers);
    show(&mut u, &[FLUID, SOLID, HOLED]);
    over(&mut u, [1.0, 0.15, 0.1], 600.0);
    u.settle();
    assert!(sheets_in(&mut u, &[FLUID, SOLID, HOLED]));
    // The body's cells arrived.
    let cells = (u.world.cache().ready_cells())
        .filter(|(k, _)| k.frame_id == BODY)
        .count();
    assert!(cells > 0, "the body's cells arrived");
    let (_, _, scene) = u.drawn();
    assert!(!scene.tiles.is_empty());

    // No cell key was read for a sheet or an overlay layer, and nothing was
    // refused an upload. A plain layer's cells were read as before.
    let build = u.hub.build();
    let plan = renderer::plan::Plan::new(build.clone(), u.hub.origin_utc_ms().unwrap_or(0));
    let hinted = u.hub.hinted();
    let mut plain = 0;
    for (address, key) in &hinted {
        if !matches!(key, gx_core::key::ChunkKey::Cell(_)) {
            continue;
        }
        for l in &build.layers {
            let a = gx_core::address::to_hex(&plan.job(l, *key).unwrap().address);
            if a != *address {
                continue;
            }
            assert!(
                !l.sheet && !l.overlay,
                "cell {key} read for layer {:?}",
                l.layer
            );
            plain += 1;
        }
    }
    assert!(plain > 0, "a plain layer's cells are read");
    assert_eq!(u.hub.counts().uploads_refused, 0);
}
