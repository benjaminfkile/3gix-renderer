//! Gas tiles arriving against the mock hub (`matter-format.md` section 14,
//! `rendering.md` section 9 items 2 and 7, `client-compute.md` section
//! 2.2). Nothing is drawn of the gas yet.
//!
//! The space has the shared scene's registry layer (`frames`), a base
//! layer whose surface tiles are stored on the hub and which covers frame
//! [`FRAME`] only (`main`), the core library's example sheet module as a
//! sheet layer (`sheet-a`), and the core library's two example gas
//! modules as sheet layers that answer with gas tiles (`zgas-a`, the same
//! gas over the whole frame, and `zgas-b`, an uneven gas with tiles down
//! to level 2). Every value is made up.

mod common;

use gx_core::gas::{self, GasTile, BANDS};
use gx_core::key::{SurfaceKey, SURFACE_FACES};
use gx_core::matter::Compression;
use gx_core::surface::{SurfaceTile, HEIGHT_SIDE, PARENT_SIDE, TILE_QUADS, VERTEX_COUNT};
use renderer::config::ApiKey;
use renderer::gas::{GasField, GAS_LEVEL};
use renderer::hub::HubClient;
use renderer::mock_hub::{
    registry_layer, stored_layer, MockHub, MockHubOptions, MockLayer, SectionMaker, SurfaceMaker,
    MOCK_API_KEY, MOCK_SPACE_ID,
};
use renderer::protocol::{Attachment, Routes};
use renderer::stream::{FetchEvent, Fetcher, FetcherOptions};
use renderer::tiles::{DecodedTile, GasCounts, Surfaces};
use std::collections::{BTreeMap, BTreeSet};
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
/// A frame without surface tiles.
const BARE: u64 = common::CHILD;

/// Layer indices (the build orders layers by id).
const SHEET: usize = 2;
const GAS_A: usize = 3;
const GAS_B: usize = 4;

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

/// The space, with the gas layers or without.
fn space(with_gas: bool) -> MockHubOptions {
    let mut main = stored_layer("main", 4, SectionMaker(Arc::new(|_| Vec::new())));
    main.stored_surfaces = Some(SurfaceMaker(Arc::new(base_tile)));
    main.attachment = Attachment::Frames(vec![FRAME]);
    let mut layers = vec![
        registry_layer("frames", &common::registry_bytes()),
        main,
        module_layer("sheet-a", SHEET_MODULE),
    ];
    if with_gas {
        layers.push(module_layer("zgas-a", GAS_MODULE));
        layers.push(module_layer("zgas-b", UNEVEN_GAS_MODULE));
    }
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
/// key's last one. Returns each key's last completion (`None` for a key
/// without a surface tile).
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
            surfaces.complete_layers(key, Ok(tile.clone()), partial);
            if !partial && left.remove(&key) {
                out.insert(key, tile);
            }
        }
    }
    out
}

/// Builds every tile `surfaces` wants built, as the fetcher does off the
/// frame thread.
fn build_all(surfaces: &mut Surfaces) {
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
}

/// The six level-0 keys of `frame`.
fn roots(frame: u64) -> Vec<SurfaceKey> {
    (0..SURFACE_FACES)
        .map(|face| SurfaceKey::new(frame, face, 0, 0, 0).unwrap())
        .collect()
}

/// A fetcher and tile store for `space`, with the build's sheet layers set.
fn start(rt: &tokio::runtime::Runtime, hub: &MockHub) -> (Fetcher, Surfaces) {
    let fetcher = connect(rt, hub);
    let mut surfaces = Surfaces::new();
    surfaces.set_sheet_layers(fetcher.build().sheet_layers());
    (fetcher, surfaces)
}

/// The place of `p` over the frame as the field finds it, worked out here
/// in the level-0 grid of its face, and the core's density there.
fn core_density(field: &GasField, tile: &GasTile, p: [f64; 3]) -> f64 {
    let (face, s, t, h) = field.place(p).unwrap();
    assert_eq!(face, tile.key.face);
    let grid = |c: f64| 0.5 * (c + 1.0) * TILE_QUADS as f64;
    gas::density_at(tile, grid(s), grid(t), h)
}

#[test]
fn both_gas_layers_arrive_and_the_field_reads_them_by_the_core_rule() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space(true))).unwrap();
    let (mut fetcher, mut surfaces) = start(&rt, &hub);
    let done = fetch(&mut fetcher, &mut surfaces, &roots(FRAME));
    for (key, tile) in &done {
        let gas: Vec<usize> = tile.gas.iter().map(|(l, _)| *l).collect();
        assert_eq!(gas, vec![GAS_A, GAS_B], "{key}");
        assert!(tile.failed.is_empty(), "{key}: {:?}", tile.failed);
        // A gas layer is not a sheet.
        let sheets: Vec<usize> = tile.sheets.iter().map(|(l, _)| *l).collect();
        assert_eq!(sheets, vec![SHEET], "{key}");
    }
    assert_eq!(*surfaces.gas_layers(), [GAS_A, GAS_B].into());
    let counts = surfaces.gas_counts();
    assert_eq!((counts.arrived, counts.failed), (12, 0));
    let held: u64 = (roots(FRAME).iter())
        .flat_map(|k| surfaces.gas(k))
        .map(|(_, t)| renderer::gas::gas_heap_bytes(&t))
        .sum();
    assert!(held > 0);
    assert!(counts.bytes >= held, "{} < {held}", counts.bytes);
    assert_eq!(surfaces.sheet_counts().arrived, 6);

    let field = surfaces
        .gas_field(FRAME)
        .expect("a frame with surface tiles");
    assert_eq!(field.layers(), vec![GAS_A, GAS_B]);
    let mut compared = 0;
    let mut with_gas_b = 0;
    for key in roots(FRAME) {
        let tiles = surfaces.gas(&key);
        // Over several places of the face, at each stored height and
        // halfway between, of each layer's tile.
        for (fi, fj) in [(0.5, 0.5), (0.2, 0.7), (0.9, 0.1), (0.35, 0.35)] {
            for (layer, tile) in &tiles {
                let hs = &tile.heights;
                let mut heights: Vec<f64> = hs.iter().map(|&h| f64::from(h)).collect();
                heights.extend(hs.windows(2).map(|w| 0.5 * f64::from(w[0] + w[1])));
                for h in heights {
                    let p = gx_core::surface::vertex_position(
                        &key,
                        (fi * TILE_QUADS as f64) as i64,
                        (fj * TILE_QUADS as f64) as i64,
                        h,
                        field.radius_xy,
                        field.radius_z,
                    );
                    let want = core_density(&field, tile, p);
                    let got = field.sample(p);
                    let mine = got.layers.iter().find(|l| l.layer == *layer);
                    let Some(mine) = mine else {
                        assert_eq!(want, 0.0, "{key} layer {layer} at {h} m");
                        continue;
                    };
                    if *layer == GAS_B {
                        with_gas_b += 1;
                    }
                    let tol = 1e-9 * want.abs().max(1e-30);
                    assert!((mine.density - want).abs() <= tol, "{key} {layer} {h}");
                    for b in 0..BANDS {
                        let k = want * f64::from(tile.attenuation[b]);
                        let ks = k * f64::from(tile.albedo[b]);
                        assert!((mine.extinction[b] - k).abs() <= 1e-9 * k.max(1e-30));
                        assert!((mine.scattering[b] - ks).abs() <= 1e-9 * k.max(1e-30));
                    }
                    assert_eq!(mine.forward, f64::from(tile.forward));
                    assert_eq!(mine.temperature, f64::from(tile.temperature));
                    let sum: f64 = got.layers.iter().map(|l| l.extinction[0]).sum();
                    assert_eq!(got.extinction[0], sum);
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 100, "{compared}");
    assert!(with_gas_b > 0, "the uneven gas is somewhere");
}

#[test]
fn keys_finer_than_the_gas_level_are_never_asked_for_and_nothing_waits() {
    assert_eq!(GAS_LEVEL, 0);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space(true))).unwrap();
    let (mut fetcher, mut surfaces) = start(&rt, &hub);
    let root = SurfaceKey::new(FRAME, 0, 0, 0, 0).unwrap();
    fetch(&mut fetcher, &mut surfaces, &[root]);
    let before = fetcher.stats();
    let children = root.children().unwrap();
    let done = fetch(&mut fetcher, &mut surfaces, &children);
    let after = fetcher.stats();
    for (key, tile) in &done {
        // Both gas layers' tiles are taken as arrived and empty.
        assert_eq!(tile.gas, vec![(GAS_A, None), (GAS_B, None)], "{key}");
        assert!(tile.waiting.is_empty() && tile.failed.is_empty(), "{key}");
        assert!(surfaces.gas(key).is_empty(), "{key}");
    }
    assert_eq!(
        after.directions.layers_ended - before.directions.layers_ended,
        2 * children.len() as u64
    );
    // Nothing waits on the gas: once built, the store has nothing
    // outstanding.
    build_all(&mut surfaces);
    assert!(surfaces.settled());
}

#[test]
fn a_gas_layer_changes_nothing_of_the_sheets() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut held = Vec::new();
    for with_gas in [false, true] {
        let hub = rt.block_on(MockHub::start(space(with_gas))).unwrap();
        let (mut fetcher, mut surfaces) = start(&rt, &hub);
        let done = fetch(&mut fetcher, &mut surfaces, &roots(FRAME));
        build_all(&mut surfaces);
        let sheets: Vec<_> = (roots(FRAME).iter())
            .map(|k| {
                (
                    surfaces.sheets(k),
                    done[k].sheet_bounds.clone(),
                    surfaces
                        .drawn_geometry(k)
                        .map(|g| (g.sheets.clone(), g.drawn_bounds())),
                )
            })
            .collect();
        let mut counts = surfaces.sheet_counts();
        if with_gas {
            assert!(surfaces.gas_counts().arrived > 0);
        } else {
            // A frame without gas layers holds nothing new.
            assert_eq!(surfaces.gas_counts(), GasCounts::default());
            assert!(surfaces.gas_layers().is_empty());
            assert!(surfaces.gas_field(FRAME).unwrap().is_empty());
        }
        counts.bytes = 0;
        held.push((sheets, counts));
    }
    assert_eq!(held[0].1, held[1].1, "the sheet counts");
    for (n, (a, b)) in held[0].0.iter().zip(&held[1].0).enumerate() {
        assert!(a.0 == b.0, "face {n}: the sheets held");
        assert!(a.1 == b.1, "face {n}: the sheet bounds");
        let (ga, gb) = (a.2.as_ref().unwrap(), b.2.as_ref().unwrap());
        assert!(ga.1 == gb.1, "face {n}: the drawn bounds");
        // Compared by their printed values: a NaN field is never equal
        // to itself.
        assert!(
            format!("{:?}", ga.0) == format!("{:?}", gb.0),
            "face {n}: the sheet meshes"
        );
    }
}

#[test]
fn a_hidden_gas_layer_is_not_fetched_nor_in_the_field() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space(true))).unwrap();
    let (mut fetcher, mut surfaces) = start(&rt, &hub);
    fetcher.set_hidden_layers([GAS_B].into());
    surfaces.set_hidden_layers([GAS_B].into());
    let done = fetch(&mut fetcher, &mut surfaces, &roots(FRAME));
    for (key, tile) in &done {
        let gas: Vec<usize> = tile.gas.iter().map(|(l, _)| *l).collect();
        assert_eq!(gas, vec![GAS_A], "{key}");
    }
    let field = surfaces.gas_field(FRAME).unwrap();
    assert_eq!(field.layers(), vec![GAS_A]);
}

#[test]
fn a_frame_without_surface_tiles_ignores_gas_tiles() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let hub = rt.block_on(MockHub::start(space(true))).unwrap();
    let (mut fetcher, mut surfaces) = start(&rt, &hub);
    let done = fetch(&mut fetcher, &mut surfaces, &roots(BARE));
    for (key, tile) in &done {
        assert!(tile.base().is_none(), "{key}");
        assert!(surfaces.gas(key).is_empty(), "{key}");
    }
    assert!(surfaces.gas_field(BARE).is_none());
    assert_eq!(surfaces.gas_counts(), GasCounts::default());
}
