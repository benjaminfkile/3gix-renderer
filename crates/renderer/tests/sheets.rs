//! Sheet tiles arriving against the mock hub (`rendering.md` section 7
//! item 9, `matter-format.md` section 13, `client-compute.md` section 2.2).
//!
//! The space has the shared scene's registry layer (`frames`), a base
//! layer whose surface tiles are stored on the hub and which owns frame
//! [`FRAME`] exclusively (`main`), the core library's example sheet
//! modules as two sheet layers computed by the client (`sheet-a`, a fluid
//! sheet, and `sheet-b`, a solid sheet in two caps), the core library's
//! example agitation module as an overlay layer targeting `sheet-a`
//! (`stir`), and a plain layer stored on the hub that the exclusive
//! layer empties (`zplain`). Every value is made up. Nothing is drawn of
//! the sheets yet: each tile holds them, in layer order.

mod common;

use gx_core::key::SurfaceKey;
use gx_core::matter::Compression;
use gx_core::sheet::{Sheet, State};
use gx_core::surface::{SurfaceTile, HEIGHT_SIDE, PARENT_SIDE, VERTEX_COUNT};
use renderer::config::ApiKey;
use renderer::hub::HubClient;
use renderer::mock_hub::{
    registry_layer, stored_layer, MockHub, MockHubOptions, MockLayer, SectionMaker, SurfaceMaker,
    MOCK_API_KEY, MOCK_SPACE_ID,
};
use renderer::protocol::{Attachment, Routes};
use renderer::stream::{FetchEvent, Fetcher, FetcherOptions};
use renderer::tiles::{DecodedTile, Surfaces};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// The frame the tiles are asked for.
const FRAME: u64 = 1;

/// Layer indices (the build orders layers by id).
const MAIN: usize = 1;
const FLUID: usize = 2;
const SOLID: usize = 3;
const STIR: usize = 4;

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
        radius_z: 3.9e6,
        height_floor: -60.0,
        heights,
        parent_heights,
        albedo: vec![[70, 60, 50]; VERTEX_COUNT],
        roughness: vec![180; VERTEX_COUNT],
        temperature: vec![271.0; VERTEX_COUNT],
    };
    gx_core::surface::encode(&tile, Compression::None)
}

/// A layer computed by the client from `module`, on every frame.
fn module_layer(id: &str, module: &[u8]) -> MockLayer {
    MockLayer {
        id: id.into(),
        module: module.to_vec(),
        manifest: None,
        attachment: Attachment::All,
        exclusive: false,
        overlay: false,
        sheet: false,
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

fn space() -> MockHubOptions {
    let mut main = stored_layer("main", 4, SectionMaker(Arc::new(|_| Vec::new())));
    main.stored_surfaces = Some(SurfaceMaker(Arc::new(base_tile)));
    main.attachment = Attachment::Frames(vec![FRAME]);
    main.exclusive = true;
    let mut fluid = module_layer("sheet-a", SHEET_MODULE);
    fluid.sheet = true;
    let mut solid = module_layer("sheet-b", SOLID_SHEET_MODULE);
    solid.sheet = true;
    let mut stir = module_layer("stir", AGITATION_MODULE);
    stir.overlay = true;
    stir.target = Some("sheet-a".into());
    let mut plain = stored_layer("zplain", 4, SectionMaker(Arc::new(|_| Vec::new())));
    // A custom section makes the module, and so every address of the
    // layer, differ from `main`'s.
    (plain.module).extend_from_slice(&[0, 6, 5, b'p', b'l', b'a', b'i', b'n']);
    plain.stored_surfaces = Some(SurfaceMaker(Arc::new(base_tile)));
    let layers = vec![
        registry_layer("frames", &common::registry_bytes()),
        main,
        fluid,
        solid,
        stir,
        plain,
    ];
    MockHubOptions::new(layers, Vec::new())
}

fn connect(rt: &tokio::runtime::Runtime, hub: &MockHub) -> Fetcher {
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
    fetcher
}

/// Requests `keys` and applies every completion to `surfaces` until each
/// key's last one. Returns each key's last completion.
fn fetch(
    fetcher: &mut Fetcher,
    surfaces: &mut Surfaces,
    keys: &[SurfaceKey],
) -> BTreeMap<SurfaceKey, DecodedTile> {
    for k in keys {
        fetcher.request_surface(*k);
    }
    let mut left: BTreeSet<SurfaceKey> = keys.iter().copied().collect();
    let mut out = BTreeMap::new();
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
            assert!(tile.base().is_some(), "the base came first");
            surfaces.complete_layers(key, Ok(tile.clone()), partial);
            assert!(
                key.level > 0 || surfaces.drawn_geometry(&key).is_some(),
                "a level-0 tile is drawn at once"
            );
            if !partial && left.remove(&key) {
                out.insert(key, tile);
            }
        }
    }
    out
}

/// The level-0 tile of face 0 and its four children.
fn keys() -> Vec<SurfaceKey> {
    let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
    let mut keys = vec![root];
    keys.extend(root.children().unwrap());
    keys
}

#[test]
fn every_tile_holds_its_sheets_in_layer_order() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut fetcher = connect(&rt, &hub);
    let build = fetcher.build().clone();
    assert_eq!(build.sheet_layers(), [FLUID, SOLID].into());
    let mut surfaces = Surfaces::new();
    surfaces.set_sheet_layers(build.sheet_layers());
    let done = fetch(&mut fetcher, &mut surfaces, &keys());
    let mut fluid_tiles = 0;
    for (key, tile) in &done {
        // The exclusive base layer empties the plain layer, and neither
        // the sheet layers nor the overlay.
        let bases: Vec<usize> = tile.bases.iter().map(|(l, _)| *l).collect();
        assert_eq!(bases, vec![MAIN], "{key}");
        let sheets: Vec<usize> = tile.sheets.iter().map(|(l, _)| *l).collect();
        assert_eq!(sheets, vec![FLUID, SOLID], "{key}");
        assert!(tile.failed.is_empty() && tile.waiting.is_empty(), "{key}");
        match tile.sheets[0].1.as_ref() {
            Sheet::Tile(t) => {
                assert_eq!(t.state, State::Fluid);
                fluid_tiles += 1;
            }
            Sheet::Empty(_) => panic!("{key}: the fluid example sheet covers every tile"),
        }
        if let Sheet::Tile(t) = tile.sheets[1].1.as_ref() {
            assert_eq!(t.state, State::Solid);
        }
        // The targeted overlay is held and marked with its sheet.
        for (l, _) in &tile.overlays {
            assert_eq!(*l, STIR);
        }
        if !tile.overlays.is_empty() {
            assert_eq!(tile.targets, vec![(STIR, FLUID)], "{key}");
        }
        // The tile holds them in layer order, and the targeted overlay
        // changes nothing on the base material.
        // A built tile holds every sheet decoded; a compact one (the
        // level-1 tiles, which no selection wants built here) keeps only
        // its empty ones decoded and the others as sections.
        let built = surfaces.drawn_geometry(key).is_some();
        let want: Vec<_> = (tile.sheets.iter())
            .filter(|(_, t)| built || matches!(t.as_ref(), Sheet::Empty(_)))
            .cloned()
            .collect();
        assert_eq!(surfaces.sheets(key), want, "{key}");
        assert_eq!(built, key.level == 0, "{key}");
        if let Some(drawn) = surfaces.drawn_geometry(key) {
            let base = tile.base().unwrap();
            assert_eq!(drawn.albedo, base.albedo);
            assert_eq!(drawn.roughness, base.roughness);
        }
    }
    assert_eq!(fluid_tiles, 5);
    assert!(
        done.values().any(|t| !t.targets.is_empty()),
        "agitation on face 0"
    );
    let counts = surfaces.sheet_counts();
    assert_eq!((counts.arrived, counts.failed), (10, 0));
    assert!(counts.bytes > 0);
}

#[test]
fn a_hidden_sheet_layer_is_not_fetched_nor_waited_for() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space())).unwrap();
    let mut fetcher = connect(&rt, &hub);
    let mut surfaces = Surfaces::new();
    surfaces.set_sheet_layers(fetcher.build().sheet_layers());
    fetcher.set_hidden_layers([FLUID].into());
    surfaces.set_hidden_layers([FLUID].into());
    let done = fetch(&mut fetcher, &mut surfaces, &keys());
    for (key, tile) in &done {
        let sheets: Vec<usize> = tile.sheets.iter().map(|(l, _)| *l).collect();
        assert_eq!(sheets, vec![SOLID], "{key}");
    }
}
