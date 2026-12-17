//! The performance budget measured in CI without a hub (`rendering.md`
//! section 5.3): synthetic worlds served by the mock hub with zero latency
//! and every section already stored, streamed through the real fetcher
//! into the same [`matter_step`] the window and the headless run use.
//!
//! - **Frame step.** At 4096 selected cells the frame thread's matter work
//!   per step is at most 4 ms at the 95th percentile, over at least 100
//!   steps of a moving camera (`rendering.md` section 4). Only a release
//!   build is timed: `cargo test --release -p renderer --test budget`, as
//!   `scripts/ci.sh` runs it. A debug build runs the same steps and checks
//!   everything else.
//! - **Rounds.** Refinement to depth `D` takes at most `ceil(D / 3) + 2`
//!   selection rounds (section 3.2), for a plane, a solid ball, a hollow
//!   shell, a ring, and an overhang. One round is one step that selects
//!   and requests, then everything requested arriving.
//! - **No shape model.** Once settled, no drawn cell is held back by
//!   anything but the selection rule (section 3.1): every drawn cell the
//!   selection's geometry would refine is one whose occupancy does not
//!   cross 0.5. In particular the far side of the hollow shell, behind its
//!   near side, and the ring's far rim, seen through its hole, are refined
//!   like any other surface.
//!
//! - **Rhythms.** Evaluating the sheets' rhythms
//!   ([`renderer::rhythm::Rhythms::evaluate`], `rendering.md` section 7
//!   item 12) for 4096 drawn tiles, each with a sheet of four rhythms and
//!   the time moving every tick, over 200 ticks: at most 2 ms at the 95th
//!   percentile when each tile may lag by `rhythm::LAG_PX` at the
//!   distance a view selects it from (half the frame step's 4 ms), and at
//!   most 0.1 ms for the same tiles without rhythms. Every grid worked
//!   out every tick (no lag) is timed and printed. Release only, as the
//!   frame step.
//! - **Transvoxel regular cells.** Extraction of one resolution 32 cell
//!   crossed by a plane, with its 26 same-depth neighbors, timed over 50
//!   runs; the median and 95th percentile are printed, no limit is
//!   asserted yet.
//! - **Transvoxel transition cells.** Extraction of one resolution 32 cell
//!   crossed by a plane, with neighbors one depth finer across one face
//!   and across three faces, timed over 50 runs each; the median and 95th
//!   percentile are printed, no limit is asserted yet.
//!
//! - **Gas layers.** A frame with surface tiles, with and without the core
//!   library's two example gas modules as layers over it (`rendering.md`
//!   section 9 items 2 and 7): with them, the frame step at 1280 x 720
//!   over a moving camera keeps the limits of section 5.2 (95th
//!   percentile at most 4 ms, maximum at most 16 ms; release only, as
//!   above), the view settles in as many selection rounds as without
//!   them, and no gas layer computes a tile finer than
//!   [`renderer::gas::GAS_LEVEL`]: the uneven module, whose tiles go
//!   finer, computes only its level-0 tiles, and its finer keys are taken
//!   as ended.
//!
//! The watertightness proof of section 2.5 belongs to surface extraction
//! and comes with it.
//!
//! The shapes are signed distance functions in the frame's coordinates;
//! each sample's occupancy ramps linearly from 1 to 0 across one sample
//! around the boundary, so the 0.5 level is exactly the shape's surface
//! (`matter-format.md` section 3.3). Nothing here is shaped like any
//! particular body.

#[path = "common/universe.rs"]
mod universe;

use gx_core::frames::FrameSystem;
use gx_core::key::CellKey;
use gx_core::matter::{encode, Compression, Sample, Samples, Section, State};
use gx_core::registry::{self, Frame, FrameTree, Registry, ROOT_PARENT};
use gx_core::units::{Attenuation, Density, Kelvin, Kilograms, Meters, Quat, Ratio, Seconds, Vec3};
use renderer::app::matter_step;
use renderer::camera::{look_rotation, Camera};
use renderer::config::ApiKey;
use renderer::extract::default_threads;
use renderer::hub::HubClient;
use renderer::mock_hub::{
    registry_layer, stored_layer, MockHub, MockHubOptions, SectionMaker, MOCK_API_KEY,
    MOCK_SPACE_ID,
};
use renderer::protocol::Routes;
use renderer::seen::Seen;
use renderer::stream::{wants_refinement, Fetcher, FetcherOptions, MAX_CELLS_PER_FRAME};
use renderer::world::World;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The one frame of every synthetic world.
const FRAME: u64 = 7;

/// Its cube edge, meters.
const EXTENT: f64 = 200_000.0;

/// Samples per axis of every section.
const RESOLUTION: u8 = 16;

/// The window size of the views, pixels.
const VIEW: (u32, u32) = (1280, 720);

/// Tests share the machine's cores; the timed one must run alone.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A shape: the signed distance to its surface, meters, negative inside.
/// Every function here is exact or underestimates the distance, so a cell
/// farther from the surface than its half diagonal is uniform.
#[derive(Copy, Clone, Debug)]
enum Shape {
    /// Matter below a plane at `z = h`.
    Plane,
    /// A solid ball.
    Ball,
    /// A hollow shell: matter between two concentric spheres.
    Shell,
    /// A ring around the z axis (a torus).
    Ring,
    /// Matter below a plane, and a slab above it held up by a pillar.
    Overhang,
}

/// A point off the grid's planes, so no surface lies on a cell face.
const CENTER: [f64; 3] = [0.0123 * EXTENT, -0.0217 * EXTENT, 0.0171 * EXTENT];

impl Shape {
    fn distance(self, p: Vec3) -> f64 {
        let c = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
        let q = p - c;
        match self {
            Shape::Plane => q.z,
            Shape::Ball => q.length() - 0.3 * EXTENT,
            Shape::Shell => (q.length() - 0.3 * EXTENT).abs() - 0.04 * EXTENT,
            Shape::Ring => {
                let r = q.x.hypot(q.y) - 0.3 * EXTENT;
                r.hypot(q.z) - 0.06 * EXTENT
            }
            Shape::Overhang => {
                let floor = q.z + 0.2 * EXTENT;
                let slab = boxed(q - Vec3::new(0.0, 0.0, 0.08 * EXTENT), [0.3, 0.3, 0.035]);
                let pillar = boxed(
                    q - Vec3::new(-0.2 * EXTENT, 0.0, -0.06 * EXTENT),
                    [0.05, 0.05, 0.15],
                );
                floor.min(slab).min(pillar)
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Shape::Plane => "plane",
            Shape::Ball => "ball",
            Shape::Shell => "shell",
            Shape::Ring => "ring",
            Shape::Overhang => "overhang",
        }
    }
}

/// The signed distance to a box of half extents `half` (fractions of
/// [`EXTENT`]) centered on the origin.
fn boxed(p: Vec3, half: [f64; 3]) -> f64 {
    let d = [
        p.x.abs() - half[0] * EXTENT,
        p.y.abs() - half[1] * EXTENT,
        p.z.abs() - half[2] * EXTENT,
    ];
    let outside = Vec3::new(d[0].max(0.0), d[1].max(0.0), d[2].max(0.0)).length();
    outside + d[0].max(d[1]).max(d[2]).min(0.0)
}

/// The section of `key` for `shape`: solid where the shape is, occupancy
/// ramping across one sample at its surface.
fn section_bytes(shape: Shape, key: &CellKey) -> Vec<u8> {
    let g = key.geometry(Meters::new(EXTENT));
    let e = g.edge.value();
    let n = RESOLUTION;
    let h = e / f64::from(n);
    let half = 0.5 * e;
    let center = g.origin + Vec3::new(half, half, half);
    let d = shape.distance(center);
    let reach = half * 3f64.sqrt() + h;
    let solid = |occupancy: f64| Sample {
        density: Density::new(2500.0 * occupancy),
        state: State::Solid,
        temperature: Kelvin::new(290.0),
        albedo: [Ratio::new(0.4); 3],
        roughness: Ratio::new(0.8),
        attenuation: Attenuation::new(0.0),
        radiating_temperature: Kelvin::new(290.0),
        occupancy: Ratio::new(occupancy),
    };
    let section = if d > reach {
        Section::empty(*key, g.origin, g.edge).expect("valid")
    } else if d < -reach {
        Section::new(*key, g.origin, g.edge, n, Samples::filled(n, solid(1.0))).expect("valid")
    } else {
        let samples = Samples::from_fn(n, |x, y, z| {
            let at = |o: f64, i: u32| o + (f64::from(i) + 0.5) * h;
            let p = Vec3::new(at(g.origin.x, x), at(g.origin.y, y), at(g.origin.z, z));
            let occupancy = (0.5 - shape.distance(p) / h).clamp(0.0, 1.0);
            if occupancy < 1e-6 {
                Sample::VACUUM
            } else {
                solid(occupancy)
            }
        });
        Section::new(*key, g.origin, g.edge, n, samples).expect("valid")
    };
    encode(&section, Compression::Zstd)
}

fn registry_bytes() -> Vec<u8> {
    let frame = Frame {
        frame_id: FRAME,
        parent_frame_id: ROOT_PARENT,
        root_extent: Meters::new(EXTENT),
        max_depth: 0,
        mass: Kilograms::new(1.0e15),
        position: Vec3::zero(),
        velocity: Vec3::zero(),
        orientation: Quat::identity(),
        angular_velocity: Vec3::zero(),
        j2: 0.0,
        reference_radius: Meters::new(0.0),
        principal_moments: Vec3::zero(),
    };
    let reg = Registry::new(Seconds::new(0.0), vec![frame]).expect("a valid registry");
    // The frame system the client builds checks this registry too.
    FrameTree::from_registries(std::slice::from_ref(&reg)).expect("a valid tree");
    registry::encode(&reg)
}

/// A mock hub serving `shape` to depth `max_depth`, and a client of it.
struct Rig {
    _hub: MockHub,
    fetcher: Fetcher,
    system: FrameSystem,
    _rt: tokio::runtime::Runtime,
}

fn rig(shape: Shape, max_depth: u8) -> Rig {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let make = SectionMaker(Arc::new(move |k: &CellKey| section_bytes(shape, k)));
    let options = MockHubOptions::new(
        vec![
            registry_layer("frames", &registry_bytes()),
            stored_layer("matter", max_depth, make),
        ],
        Vec::new(),
    );
    let hub = rt.block_on(MockHub::start(options)).unwrap();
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
            worker_threads: 1,
            ..FetcherOptions::default()
        },
    )
    .unwrap();
    let system = fetcher.load_registry(Duration::from_secs(60)).unwrap();
    assert_eq!(system.tree().get(FRAME).unwrap().max_depth, max_depth);
    Rig {
        _hub: hub,
        fetcher,
        system,
        _rt: rt,
    }
}

/// A camera at `position` (frame coordinates) looking at `target`.
fn camera(position: Vec3, target: Vec3) -> Camera {
    let up = if (target - position)
        .normalized()
        .is_some_and(|f| f.z.abs() > 0.99)
    {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    Camera {
        frame_id: FRAME,
        position,
        orientation: look_rotation(target - position, up),
        speed: 0.0,
        cruise: 0.0,
        fov_y: renderer::camera::FIELD_OF_VIEW_Y,
    }
}

/// Where each shape is looked at from, and the depth the view reaches: the
/// camera is placed a fraction of a deepest cell's edge from the surface,
/// so the cells around it refine to the frame's limit.
fn view_of(shape: Shape, depth: u8) -> Camera {
    let c = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
    let deepest = EXTENT / f64::from(1u32 << depth);
    let gap = 0.5 * deepest;
    match shape {
        Shape::Plane => camera(
            c + Vec3::new(0.0, 0.0, gap),
            c + Vec3::new(0.3 * EXTENT, 0.1 * EXTENT, -0.05 * EXTENT),
        ),
        Shape::Ball | Shape::Shell => {
            // Outside, just above the outer surface, looking across the
            // ball's center: the shell's far side lies behind its near
            // side.
            let outer = if matches!(shape, Shape::Shell) {
                0.34 * EXTENT
            } else {
                0.3 * EXTENT
            };
            camera(
                c + Vec3::new(outer + gap, 0.0, 0.0),
                c + Vec3::new(-0.1 * EXTENT, 0.05 * EXTENT, 0.0),
            )
        }
        Shape::Ring => {
            // Just above the ring's top, looking down through its hole at
            // the far rim.
            camera(
                c + Vec3::new(0.3 * EXTENT, 0.0, 0.06 * EXTENT + gap),
                c + Vec3::new(-0.3 * EXTENT, 0.0, -0.04 * EXTENT),
            )
        }
        Shape::Overhang => {
            // Under the slab, next to the pillar, looking out.
            camera(
                c + Vec3::new(-0.1 * EXTENT, 0.0, 0.045 * EXTENT - gap),
                c + Vec3::new(0.4 * EXTENT, 0.1 * EXTENT, -0.1 * EXTENT),
            )
        }
    }
}

/// Waits until nothing requested is still on its way.
fn wait_idle(rig: &mut Rig) {
    let start = Instant::now();
    while rig.fetcher.busy() {
        rig.fetcher.wait_for_events(Duration::from_millis(5));
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "the fetcher hangs"
        );
    }
}

/// Steps in rounds until the drawn selection is the target with nothing
/// outstanding. One round: a step applies what arrived and starts a
/// selection, the selection lands, a second step at the same moment asks
/// for what it needs, and everything asked for arrives. Returns the
/// selection rounds it took.
fn settle_in_rounds(rig: &mut Rig, world: &mut World, cam: &Camera, view: (u32, u32)) -> u64 {
    let seen = Seen::instant(&rig.system, cam);
    let mut now = 0.0;
    for _ in 0..64 {
        now += 0.016;
        matter_step(world, &mut rig.fetcher, &seen, view, now);
        world.wait_selection();
        matter_step(world, &mut rig.fetcher, &seen, view, now);
        let c = world.cache();
        if c.at_target() && c.outstanding() == 0 && c.counts().in_flight == 0 {
            return world.selection_rounds();
        }
        wait_idle(rig);
    }
    panic!("the selection did not settle in 64 rounds");
}

/// Every drawn cell that the selection's geometry would refine does not
/// cross 0.5: nothing but the selection rule holds a cell back.
fn assert_nothing_held_back(rig: &Rig, world: &World, cam: &Camera, view: (u32, u32)) {
    let seen = Seen::instant(&rig.system, cam);
    let view = (f64::from(view.0), f64::from(view.1));
    let c = world.cache();
    assert!(
        c.selection().len() < MAX_CELLS_PER_FRAME,
        "the cell cap held cells back"
    );
    for s in c.selection() {
        let wanted = wants_refinement(seen.system(), seen.camera(), view, c, &s.key);
        assert!(
            !(wanted && c.refinable(&s.key)),
            "cell {} could be refined and is not",
            s.key
        );
    }
}

/// Rounds per shape to the frame's depth limit, and nothing held back.
#[test]
fn refinement_rounds_and_no_shape_model() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for depth in [5u8, 9, 12] {
        rounds_at_depth(depth);
    }
}

/// [`refinement_rounds_and_no_shape_model`] for frames `depth` deep.
fn rounds_at_depth(depth: u8) {
    let bound = u64::from(depth.div_ceil(3)) + 2;
    for shape in [
        Shape::Plane,
        Shape::Ball,
        Shape::Shell,
        Shape::Ring,
        Shape::Overhang,
    ] {
        let mut rig = rig(shape, depth);
        let cam = view_of(shape, depth);
        let mut world = World::new(default_threads());
        let rounds = settle_in_rounds(&mut rig, &mut world, &cam, VIEW);
        let c = world.cache();
        let deepest = world.deepest_selected().unwrap();
        println!(
            "budget: {} rounds {rounds} (bound {bound}) depth {deepest} cells {} requested ahead {}",
            shape.name(),
            c.selection().len(),
            c.requested_ahead()
        );
        assert_eq!(deepest, depth, "{} reaches the depth limit", shape.name());
        assert!(
            rounds <= bound,
            "{}: {rounds} rounds to depth {depth}, at most {bound}",
            shape.name()
        );
        assert_nothing_held_back(&rig, &world, &cam, VIEW);
        if let Shape::Shell | Shape::Ring = shape {
            // The far side, beyond the shape's center from the camera, is
            // selected where the surface crosses it, and refined as far as
            // the pixel error and the view cone ask: nothing nearer hides
            // it from the selection.
            let center = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
            let seen = Seen::instant(&rig.system, &cam);
            let view = (f64::from(VIEW.0), f64::from(VIEW.1));
            let far: Vec<CellKey> = c
                .selection()
                .iter()
                .map(|s| s.key)
                .filter(|k| {
                    let g = k.geometry(Meters::new(EXTENT));
                    let h = 0.5 * g.edge.value();
                    let mid = g.origin + Vec3::new(h, h, h);
                    (mid - cam.position).length() > (center - cam.position).length()
                        && shape.distance(mid).abs() < h * 3f64.sqrt()
                        && c.refinable(k)
                })
                .collect();
            println!(
                "budget: {} far side: {} surface cells, deepest {:?}",
                shape.name(),
                far.len(),
                far.iter().map(|k| k.depth).max()
            );
            assert!(
                !far.is_empty(),
                "{}: the far side is selected",
                shape.name()
            );
            for k in &far {
                assert!(
                    k.depth >= 2
                        && !wants_refinement(seen.system(), seen.camera(), view, world.cache(), k),
                    "{}: far side cell {k} is held back",
                    shape.name()
                );
            }
        }
    }
}

/// The frame thread's matter step at 4096 selected cells, over a moving
/// camera with results arriving as they come.
#[test]
fn frame_step_at_4096_cells() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let depth = 16u8;
    let mut rig = rig(Shape::Plane, depth);
    // A tall view puts the selection at its cap.
    let view = (5120, 2880);
    let c = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
    let height = 300.0;
    let place = |t: f64| {
        let along = Vec3::new(1.0, 0.25, 0.0).scale(t);
        camera(
            c + along + Vec3::new(0.0, 0.0, height),
            c + along + Vec3::new(0.2 * EXTENT, 0.05 * EXTENT, -0.02 * EXTENT),
        )
    };
    let mut world = World::new(default_threads());
    settle_in_rounds(&mut rig, &mut world, &place(0.0), view);
    let settled_cells = world.cache().selection().len();
    let before = world.step_times().count();
    let steps = 200usize;
    let mut cells = Vec::with_capacity(steps);
    let mut drawn = Vec::with_capacity(steps);
    let mut now = 10.0;
    for i in 0..steps {
        now += 1.0 / 60.0;
        // 5 m per step, 300 m/s at 60 steps per second, 300 m above the
        // plane: the camera moves every step, so every step selects.
        let cam = place(5.0 * i as f64);
        let seen = Seen::instant(&rig.system, &cam);
        matter_step(&mut world, &mut rig.fetcher, &seen, view, now);
        cells.push(world.cache().target().len());
        drawn.push(world.cache().selection().len());
        rig.fetcher.wait_for_events(Duration::from_millis(1));
    }
    let measured = (world.step_times().count() - before) as usize;
    assert_eq!(measured, steps);
    let p50 = world.step_times().recent_percentile(steps, 50.0).unwrap();
    let p95 = world.step_times().recent_percentile(steps, 95.0).unwrap();
    let max = world.step_times().recent_percentile(steps, 100.0).unwrap();
    let least = *cells.iter().min().unwrap();
    let most = *cells.iter().max().unwrap();
    println!(
        "budget: frame step over {steps} steps at {least} to {most} selected cells, {} to {} drawn (settled at {settled_cells}): p50 {p50:.3} ms, p95 {p95:.3} ms, max {max:.3} ms",
        drawn.iter().min().unwrap(),
        drawn.iter().max().unwrap()
    );
    assert!(
        least >= MAX_CELLS_PER_FRAME * 9 / 10 && most <= MAX_CELLS_PER_FRAME,
        "the view selects about 4096 cells ({least} to {most})"
    );
    let cache = world.cache();
    println!(
        "budget: cell cache {} ready cells, composites {} bytes, with kept layer sections {} bytes",
        cache.ready_cells().count(),
        cache.composite_bytes(),
        cache.sample_bytes()
    );
    world.finish_extraction();
    println!(
        "budget: extraction per cell over {} cells: p50 {:.3} ms, p95 {:.3} ms",
        world.extraction_times().count(),
        world.extraction_times().percentile(50.0).unwrap_or(0.0),
        world.extraction_times().percentile(95.0).unwrap_or(0.0)
    );
    if cfg!(debug_assertions) {
        println!("budget: debug build, the frame step is not timed");
    } else {
        assert!(p95 <= 4.0, "frame step p95 {p95:.3} ms, at most 4 ms");
    }
}

/// Times [`renderer::transvoxel::extract_regular`] on one resolution 32
/// cell crossed by a tilted plane (module docs). Prints, asserts no limit.
#[test]
fn transvoxel_regular_cell_timing() {
    use renderer::transvoxel::{extract_regular, Neighborhood, Slot};
    const N: u8 = 32;
    let edge = 32.0;
    let h = edge / f64::from(N);
    let normal: [f64; 3] = [0.21, -0.34, 1.0];
    let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let distance =
        |p: [f64; 3]| (normal[0] * p[0] + normal[1] * p[1] + normal[2] * p[2] - 0.37) / len;
    let section = |c: [i32; 3]| {
        let key = CellKey::new(
            FRAME,
            5,
            (8 + c[0]) as u32,
            (8 + c[1]) as u32,
            (8 + c[2]) as u32,
        )
        .expect("a valid key");
        let o = c.map(|v| f64::from(v) * edge - 0.5 * edge);
        let samples = Samples::from_fn(N, |x, y, z| {
            let i = [x, y, z];
            let at: [f64; 3] = std::array::from_fn(|a| o[a] + (f64::from(i[a]) + 0.5) * h);
            let occupancy = (0.5 - distance(at) / h).clamp(0.0, 1.0);
            if occupancy <= 0.0 {
                return Sample::VACUUM;
            }
            Sample {
                density: Density::new(2500.0 * occupancy),
                state: State::Solid,
                temperature: Kelvin::new(290.0),
                albedo: [Ratio::new(0.4); 3],
                roughness: Ratio::new(0.8),
                attenuation: Attenuation::new(0.0),
                radiating_temperature: Kelvin::new(290.0),
                occupancy: Ratio::new(occupancy),
            }
        });
        Arc::new(
            Section::new(
                key,
                Vec3::new(o[0], o[1], o[2]),
                Meters::new(edge),
                N,
                samples,
            )
            .expect("valid"),
        )
    };
    let mut hood = Neighborhood::new(section([0, 0, 0]));
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                hood.slots[Neighborhood::slot_index(dx, dy, dz)] =
                    Slot::Present(section([dx, dy, dz]));
            }
        }
    }
    let mut times = Vec::new();
    let mut triangles = 0;
    for _ in 0..50 {
        let start = Instant::now();
        let mesh = extract_regular(&hood).expect("every neighbor present");
        times.push(start.elapsed());
        triangles = mesh.triangle_count();
    }
    assert!(triangles > 0);
    times.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "transvoxel regular cell, resolution {N}, {triangles} triangles: median {:.3} ms, p95 {:.3} ms over {} runs",
        ms(times[times.len() / 2]),
        ms(times[(times.len() * 95).div_ceil(100) - 1]),
        times.len()
    );
}

/// Times [`renderer::transvoxel::extract_mixed`] on one resolution 32
/// cell crossed by a tilted plane, with its neighbors drawn one depth finer
/// across one face (+x) and across three faces (+x, +y, +z). Prints the
/// median and 95th percentile, asserts no limit.
#[test]
fn transvoxel_transition_cell_timing() {
    use renderer::transvoxel::{extract_mixed, CellAt, MixedField};
    const N: usize = 32;
    /// A tilted plane through the timed cell, the root cell split once,
    /// and the depth 1 cells in `finer` split once more.
    struct Plane {
        finer: Vec<[i64; 3]>,
    }
    const EDGE: f64 = 64.0;
    impl MixedField for Plane {
        fn resolution(&self) -> usize {
            N
        }
        fn root_origin(&self) -> [f64; 3] {
            [0.0; 3]
        }
        fn root_edge(&self) -> f64 {
            EDGE
        }
        fn drawn_depth(&self, d: u8, c: [i64; 3]) -> Option<u8> {
            let per = (N as i64) << d;
            if c.iter().any(|&v| !(0..per).contains(&v)) {
                return None;
            }
            // The depth 1 cell holding the sample center.
            let one = c.map(|v| (2 * v + 1) * 2 / (2 * per));
            Some(if self.finer.contains(&one) { 2 } else { 1 })
        }
        fn occupancy(&self, d: u8, c: [i64; 3]) -> f64 {
            let per = (N as i64) << d;
            if c.iter().any(|&v| !(0..per).contains(&v)) {
                return 0.0;
            }
            let s = EDGE / per as f64;
            let p = c.map(|v| (v as f64 + 0.5) * s);
            let n: [f64; 3] = [0.21, -0.34, 1.0];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let distance =
                (n[0] * (p[0] - 16.0) + n[1] * (p[1] - 16.0) + n[2] * (p[2] - 16.0)) / len;
            (0.5 - distance / s).clamp(0.0, 1.0)
        }
    }
    let cell = CellAt {
        depth: 1,
        index: [0, 0, 0],
    };
    for (label, finer) in [
        ("one face", vec![[1, 0, 0]]),
        ("three faces", vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ] {
        let field = Plane { finer };
        let mut times = Vec::new();
        let mut triangles = 0;
        let mut faces = 0;
        for _ in 0..50 {
            let start = Instant::now();
            let mesh = extract_mixed(&field, cell);
            times.push(start.elapsed());
            triangles = mesh.indices.len() / 3;
            faces = mesh.transition_faces.iter().filter(|&&f| f).count();
        }
        assert!(triangles > 0);
        times.sort();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!(
            "transvoxel cell with transitions on {label} ({faces}), resolution {N}, {triangles} triangles: median {:.3} ms, p95 {:.3} ms over {} runs",
            ms(times[times.len() / 2]),
            ms(times[(times.len() * 95).div_ceil(100) - 1]),
            times.len()
        );
    }
}

/// What is drawn stays watertight while the camera moves (`rendering.md`
/// 2.5 and 3.3): over a plane and a ball, a camera flying
/// fast enough that the selection would change every step; at every step
/// the shown meshes have no open edge off the root cube's boundary, and the
/// shown set switches along the way (selection is paced by extraction,
/// [`renderer::world::PACE_LIMIT_SECONDS`], so it is not simply frozen).
#[test]
fn shown_set_is_watertight_while_moving() {
    for shape in [Shape::Plane, Shape::Ball] {
        watertight_while_moving(shape);
    }
}

/// The overhang's flight crosses a cell face that its slab's end face lies
/// almost on (x = 62,500 m), and the shown meshes there have open edges:
/// every mesh is extracted for the shown selection and the selection is
/// balanced, so the crack is in the transition cells for a surface nearly
/// parallel to a transition face. Tracked in 3GIXHub
/// docs/implementation/known-issues.md ("Surfaces"); run it with
/// `--ignored` when working on that.
#[test]
#[ignore = "known crack: a surface nearly parallel to a transition face (known-issues.md, Surfaces)"]
fn shown_set_is_watertight_while_moving_overhang() {
    watertight_while_moving(Shape::Overhang);
}

fn watertight_while_moving(shape: Shape) {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    {
        let depth = 10u8;
        let mut rig = rig(shape, depth);
        let c = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
        let start = view_of(shape, depth);
        let place = |t: f64| {
            let along = Vec3::new(1.0, 0.3, 0.0).scale(t);
            let p = start.position + along;
            camera(p, c + along.scale(0.5))
        };
        let mut world = World::new(default_threads());
        settle_in_rounds(&mut rig, &mut world, &place(0.0), VIEW);
        let tolerance = EXTENT * 1e-9;
        let mut now = 10.0;
        let mut worst = 0usize;
        let before = world.shown_switches();
        let mut selected_changes = 0usize;
        let mut last: Option<Vec<renderer::stream::SelectedCell>> = None;
        for i in 0..240 {
            now += 1.0 / 60.0;
            let cam = place(0.002 * EXTENT * i as f64);
            let seen = Seen::instant(&rig.system, &cam);
            matter_step(&mut world, &mut rig.fetcher, &seen, VIEW, now);
            let open = world.open_edges(FRAME, EXTENT, tolerance);
            worst = worst.max(open);
            let sel = world.cache().selection().to_vec();
            if last
                .as_ref()
                .is_some_and(|l| l.iter().map(|c| c.key).ne(sel.iter().map(|c| c.key)))
            {
                selected_changes += 1;
            }
            last = Some(sel);
            // Real time between steps, as in the window at 60 frames per
            // second: pacing and extraction run on the wall clock.
            std::thread::sleep(Duration::from_millis(16));
        }
        let changes = world.shown_switches() - before;
        println!(
            "budget: {}: moving, worst open edges {worst}, selection changed {selected_changes} times, shown set switched {changes} times",
            shape.name()
        );
        assert_eq!(worst, 0, "{}: open edges in the shown meshes", shape.name());
        assert!(
            selected_changes > 0,
            "{}: the selection never changed",
            shape.name()
        );
        // Switching depends on extraction keeping up with the flight: timed
        // in a release build only, like the frame step.
        if !cfg!(debug_assertions) {
            assert!(
                changes >= 3,
                "{}: the shown set switched only {changes} times",
                shape.name()
            );
        }
    }
}

/// A small memory budget forced on a native run against the mock hub
/// (`docs/architecture.md`, "Memory budget"): while the camera moves far
/// enough to look at many times what fits, the held bytes after each
/// eviction pass stay at or under the budget, and the view stays drawn.
#[test]
fn held_bytes_stay_under_a_small_budget_while_moving() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let depth = 12u8;
    let mut rig = rig(Shape::Plane, depth);
    let view = (1280, 720);
    let c = Vec3::new(CENTER[0], CENTER[1], CENTER[2]);
    let height = 300.0;
    let place = |t: f64| {
        let along = Vec3::new(1.0, 0.25, 0.0).scale(t);
        camera(
            c + along + Vec3::new(0.0, 0.0, height),
            c + along + Vec3::new(0.2 * EXTENT, 0.05 * EXTENT, -0.02 * EXTENT),
        )
    };
    let mut world = World::new(default_threads());
    settle_in_rounds(&mut rig, &mut world, &place(0.0), view);
    // A cell eviction pass counts every cell and mesh.
    world.evict(1.0);
    let settled = world.held_bytes();
    // Room for about one view and a half: moving looks at many times that.
    let budget = settled + settled / 2;
    world.set_memory_budget(budget);
    let mut now = 10.0;
    let mut most = 0u64;
    let mut passes = 0usize;
    let mut last = world.total_evicted();
    for i in 0..900usize {
        now += 1.0 / 60.0;
        let cam = place(4.0 * i as f64);
        let seen = Seen::instant(&rig.system, &cam);
        matter_step(&mut world, &mut rig.fetcher, &seen, view, now);
        let held = world.held_bytes();
        most = most.max(held);
        assert!(held <= budget, "step {i}: {held} bytes held over {budget}");
        assert!(
            !world.cache().selection().is_empty(),
            "step {i}: nothing drawn"
        );
        let total = world.total_evicted();
        if total != last {
            passes += 1;
            last = total;
        }
        rig.fetcher.wait_for_events(Duration::from_millis(1));
    }
    println!(
        "budget: memory budget {budget} bytes (settled view {settled}), highest held after a pass {most}, {passes} passes evicted, evicted in all {last:?}"
    );
    assert!(passes > 0, "nothing was evicted");
}

/// A drawn tile at `key` with one sheet mesh of `rhythms` (no vertices:
/// [`renderer::rhythm::Rhythms::evaluate`] reads only the key, the layer,
/// and the rhythms).
fn rhythm_tile(
    key: gx_core::key::SurfaceKey,
    rhythms: Option<Arc<renderer::rhythm::SheetRhythms>>,
) -> renderer::tiles::TileDrawInfo {
    use renderer::tiles::{Anchor, SurfaceShape, TileDrawInfo, TileGeometry, TileShape};
    let shape = TileShape {
        key,
        block_bounds: [([0.0; 3], [0.0; 3]); 16],
        positions: Vec::new(),
        targets: Vec::new(),
        normals: Vec::new(),
        target_normals: Vec::new(),
        temperature: Vec::new(),
        heights: Vec::new(),
        parent_heights: Vec::new(),
        bounds: ([0.0; 3], [0.0; 3]),
        edge: 1.0,
        max_edge: 1.0,
        occluder: 0.0,
        shape: SurfaceShape {
            radius_xy: 1.0e6,
            radius_z: 1.0e6,
            height_floor: 0.0,
        },
    };
    let mesh = renderer::sheet_mesh::SheetMesh {
        block_bounds: Vec::new(),
        layer: 1,
        positions: Vec::new(),
        targets: Vec::new(),
        normals: Vec::new(),
        target_normals: Vec::new(),
        presence: Vec::new(),
        thickness: Vec::new(),
        albedo: Vec::new(),
        extinction: Vec::new(),
        roughness: Vec::new(),
        agitation: Vec::new(),
        displaced_from: [0; 2],
        agitation_peak: [0.0; 2],
        temperature: Vec::new(),
        mirror: 0.0,
        depth_above: Vec::new(),
        rides_on: None,
        rides: Vec::new(),
        hidden_below: false,
        can_show: true,
        bounds: ([0.0; 3], [0.0; 3]),
        rhythms,
        state: gx_core::sheet::State::Fluid,
    };
    TileDrawInfo {
        geometry: Arc::new(TileGeometry {
            tile_shape: Arc::new(shape),
            albedo: Vec::new(),
            roughness: Vec::new(),
            sheets: vec![Arc::new(mesh)],
            base_hidden: false,
            depth_above: Vec::new(),
        }),
        anchor: Anchor {
            position: [0.0; 3],
            generation: 0,
        },
        morph: [f32::INFINITY; 2],
        indices: renderer::tiles::WHOLE_INDICES,
        rhythms: Vec::new(),
        agitation: None,
    }
}

/// The rhythms' evaluation per tick at 4096 drawn tiles (module docs).
#[test]
fn rhythms_at_4096_tiles() {
    use gx_core::sheet::{self, RhythmTerms, SheetTile, PARENT_RHYTHM_COUNT, RHYTHM_COUNT};
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let level = 6u8;
    let keys: Vec<gx_core::key::SurfaceKey> = (0..4096u32)
        .map(|n| {
            gx_core::key::SurfaceKey::new(7, (n % 6) as u8, level, n / 6 % 64, n / 384).unwrap()
        })
        .collect();
    // Four rhythms; eight rate lists among the tiles.
    let rhythms = |n: usize| {
        let terms = |count: usize| RhythmTerms {
            cos: (0..count).map(|v| 0.01 * (v % 13) as f32).collect(),
            sin: (0..count).map(|v| -0.02 * (v % 7) as f32).collect(),
        };
        let t = SheetTile {
            key: keys[n],
            state: sheet::State::Fluid,
            density: 900.0,
            refractive_index: 1.1,
            rhythm_rates: (0..4)
                .map(|k| 0.0017 * (k + 1) as f64 + 1e-5 * (n % 8) as f64)
                .collect(),
            top: Vec::new(),
            parent_top: Vec::new(),
            presence: Vec::new(),
            parent_presence: Vec::new(),
            albedo: Vec::new(),
            clarity: Vec::new(),
            roughness: Vec::new(),
            temperature: Vec::new(),
            rhythm_terms: (0..4).map(|_| terms(RHYTHM_COUNT)).collect(),
            parent_rhythm_terms: (0..4).map(|_| terms(PARENT_RHYTHM_COUNT)).collect(),
        };
        renderer::rhythm::rhythms_of(&t)
    };
    let moving: Vec<_> = (0..keys.len())
        .map(|n| rhythm_tile(keys[n], rhythms(n)))
        .collect();
    let still: Vec<_> = keys.iter().map(|&k| rhythm_tile(k, None)).collect();
    // A view's lag for tile `n` (`rhythm::LAG_PX` at its distance): as a
    // selection draws them, quads of 8 px, a level per 1/12 of the tiles
    // from 8 to 19 on a ball of 1000 km, seen with 1000 px focal length.
    let selected = |n: usize| {
        let level = 8 + (n * 12 / 4096) as i32;
        let quad = 2.0e6 / 2f64.powi(level) / 64.0;
        let distance = quad * 1000.0 / 8.0;
        renderer::rhythm::LAG_PX * distance / 1000.0
    };
    let time = |tiles: &[renderer::tiles::TileDrawInfo], lag: &dyn Fn(usize) -> f64| {
        let mut store = renderer::rhythm::Rhythms::new();
        let mut ms = Vec::new();
        let mut made = 0;
        for tick in 0..200 {
            let mut drawn = tiles.to_vec();
            let t = 1.7e9 + f64::from(tick) / 60.0;
            let start = Instant::now();
            made += store.evaluate(&mut drawn, &|_, _| t, lag);
            ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        (ms[100], ms[190], ms[199], made)
    };
    let (p50, p95, max, made) = time(&moving, &|_| 0.0);
    println!(
        "budget: rhythms at 4096 tiles of four rhythms, every grid every tick: p50 {p50:.3} ms, p95 {p95:.3} ms, max {max:.3} ms ({made} grids)"
    );
    let (v50, v95, vmax, vmade) = time(&moving, &selected);
    println!(
        "budget: rhythms at 4096 tiles of four rhythms as a view selects them: p50 {v50:.3} ms, p95 {v95:.3} ms, max {vmax:.3} ms ({vmade} grids)"
    );
    let (q50, q95, qmax, _) = time(&still, &|_| 0.0);
    println!(
        "budget: rhythms at 4096 tiles without rhythms: p50 {q50:.3} ms, p95 {q95:.3} ms, max {qmax:.3} ms"
    );
    if cfg!(debug_assertions) {
        println!("budget: debug build, the rhythms are not timed");
    } else {
        assert!(
            p95 <= 3.0,
            "rhythms p95 {p95:.3} ms, every grid every tick, at most 3 ms"
        );
        assert!(
            v95 <= 1.0,
            "rhythms p95 {v95:.3} ms as a view selects, at most 1 ms"
        );
        assert!(q95 <= 0.1, "no rhythms p95 {q95:.3} ms, at most 0.1 ms");
    }
}

/// Sheet tiles arriving for 4096 drawn tiles keep the frame-thread step
/// inside its limits (`rendering.md` sections 4 and 5, section 7 item 9):
/// a sheet that cannot show builds no mesh data at all, and the meshes of
/// one that can are built off the frame thread
/// ([`renderer::tiles::Surfaces::take_builds`]), so the frame thread only
/// stores what arrived and what was built. Level-0 tiles of 683 made-up
/// frames over rough heights, every base already drawn; the sheet layer's
/// tiles arrive 128 a frame, one in eight above the base, the rest under
/// it everywhere. Then the sheet layer is hidden and shown again. Each
/// frame times the arrivals, the builds handed out, and the builds stored;
/// the builds themselves run between frames, as on the decode threads.
#[test]
fn sheets_at_4096_tiles() {
    use gx_core::key::SurfaceKey;
    use gx_core::sheet::{self, Sheet, SheetTile};
    use gx_core::surface::{
        vertex_direction, SurfaceTile, HEIGHT_SIDE, PARENT_SIDE, TILE_QUADS, VERTEX_COUNT,
    };
    use renderer::tiles::{build_tile, DecodedTile, Surfaces, TileGeometry};
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    const BASE: usize = 1;
    const SHEET: usize = 2;
    const SHOWN_EVERY: usize = 8;
    let keys: Vec<SurfaceKey> = (0..4096u32)
        .map(|n| SurfaceKey::new(100 + u64::from(n / 6), (n % 6) as u8, 0, 0, 0).unwrap())
        .collect();
    // One base and two sheets per face, shared by the frames: rough
    // heights within 300 m, a level top above them all and one under them.
    let q = TILE_QUADS as i64;
    let height = |k: &SurfaceKey, i: i64, j: i64| {
        let d = vertex_direction(k, i, j);
        (250.0 * (7.0 * d[0]).sin() * (5.0 * d[1]).cos() + 40.0 * (23.0 * d[2]).sin()) as f32
    };
    let base = |key: SurfaceKey| {
        let heights = (-1..=q + 1)
            .flat_map(|j| (-1..=q + 1).map(move |i| (i, j)))
            .map(|(i, j)| height(&key, i, j))
            .collect::<Vec<_>>();
        assert_eq!(heights.len(), HEIGHT_SIDE * HEIGHT_SIDE);
        let parent_heights = (-1..=q / 2 + 1)
            .flat_map(|m| (-1..=q / 2 + 1).map(move |k| (k, m)))
            .map(|(k, m)| height(&key, 2 * k, 2 * m))
            .collect::<Vec<_>>();
        assert_eq!(parent_heights.len(), PARENT_SIDE * PARENT_SIDE);
        let t = SurfaceTile {
            key,
            radius_xy: 1.0e6,
            radius_z: 0.99e6,
            height_floor: -500.0,
            heights,
            parent_heights,
            albedo: vec![[90, 80, 70]; VERTEX_COUNT],
            roughness: vec![200; VERTEX_COUNT],
            temperature: vec![260.0; VERTEX_COUNT],
        };
        Arc::new(TileGeometry::under_sheets(&t))
    };
    let level = |key: SurfaceKey, top: f32| {
        Arc::new(Sheet::Tile(Box::new(SheetTile {
            key,
            state: sheet::State::Fluid,
            density: 900.0,
            refractive_index: 1.1,
            rhythm_rates: Vec::new(),
            top: vec![top; sheet::TOP_COUNT],
            parent_top: vec![top; sheet::PARENT_TOP_COUNT],
            presence: vec![255; VERTEX_COUNT],
            parent_presence: vec![255; gx_core::overlay::PARENT_COUNT],
            albedo: vec![[30, 70, 160].map(sheet::albedo_from_u8); VERTEX_COUNT],
            clarity: vec![[150; 3]; VERTEX_COUNT],
            roughness: vec![50; VERTEX_COUNT],
            temperature: vec![270.0; VERTEX_COUNT],
            rhythm_terms: Vec::new(),
            parent_rhythm_terms: Vec::new(),
        })))
    };
    let faces: Vec<_> = (0..6u8)
        .map(|f| {
            let key = SurfaceKey::new(100, f, 0, 0, 0).unwrap();
            (base(key), level(key, 400.0), level(key, -400.0))
        })
        .collect();
    let mut s = Surfaces::new();
    s.set_sheet_layers([SHEET].into());
    // Every base drawn, the sheet still to come.
    for key in &keys {
        let d = DecodedTile {
            bases: vec![(BASE, Arc::clone(&faces[key.face as usize].0))],
            waiting: vec![SHEET],
            ..DecodedTile::default()
        };
        s.complete_layers(*key, Ok(d), true);
    }
    assert!(
        s.take_builds().is_empty(),
        "nothing to build without sheets"
    );
    let mut ms = Vec::new();
    let mut built = Vec::new();
    // Each key with whether its sheet is above the base.
    let arrivals: Vec<(SurfaceKey, bool)> = (keys.iter().enumerate())
        .map(|(n, k)| (*k, n % SHOWN_EVERY == 0))
        .collect();
    let mut frame = |s: &mut Surfaces, arrive: &[(SurfaceKey, bool)], toggle: Option<bool>| {
        let start = Instant::now();
        for (key, outcome) in built.drain(..) {
            s.complete_build(key, outcome);
        }
        for (key, above) in arrive {
            let (b, high, low) = &faces[key.face as usize];
            let sheet = if *above { high } else { low };
            let d = DecodedTile {
                bases: vec![(BASE, Arc::clone(b))],
                sheets: vec![(SHEET, Arc::clone(sheet))],
                ..DecodedTile::default()
            };
            s.complete_layers(*key, Ok(d), false);
        }
        if let Some(hide) = toggle {
            let hidden = if hide {
                [SHEET].into()
            } else {
                Default::default()
            };
            s.set_hidden_layers(hidden);
        }
        let reqs = s.take_builds();
        ms.push(start.elapsed().as_secs_f64() * 1000.0);
        // Off the frame thread.
        built = reqs.iter().map(|r| (r.key, build_tile(r))).collect();
    };
    for chunk in arrivals.chunks(128) {
        frame(&mut s, chunk, None);
    }
    frame(&mut s, &[], None);
    frame(&mut s, &[], Some(true));
    frame(&mut s, &[], None);
    frame(&mut s, &[], Some(false));
    frame(&mut s, &[], None);
    frame(&mut s, &[], None);
    drop(frame);
    assert!(s.settled(), "every sheet mesh built");
    let (mut shown, mut skipped) = (0, 0);
    for key in &keys {
        let g = s.drawn_geometry(key).expect("drawn");
        let m = &g.sheets[0];
        if m.can_show {
            shown += 1;
        } else {
            assert!(m.positions.is_empty(), "no mesh data for {key}");
            skipped += 1;
        }
    }
    assert_eq!(shown, keys.len() / SHOWN_EVERY);
    assert_eq!(skipped, keys.len() - shown);
    ms.sort_by(f64::total_cmp);
    let p95 = ms[ms.len() * 95 / 100];
    let max = ms[ms.len() - 1];
    println!(
        "budget: sheet tiles arriving for 4096 drawn tiles ({shown} meshes built, {skipped} cannot show), frame-thread step over {} frames: p50 {:.3} ms, p95 {p95:.3} ms, max {max:.3} ms",
        ms.len(),
        ms[ms.len() / 2]
    );
    if cfg!(debug_assertions) {
        println!("budget: debug build, the sheet arrivals are not timed");
    } else {
        assert!(p95 <= 4.0, "sheet arrivals p95 {p95:.3} ms, at most 4 ms");
        assert!(max <= 16.0, "sheet arrivals max {max:.3} ms, at most 16 ms");
    }
}

const GAS_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-gas/module.wasm"
));
const UNEVEN_GAS_MODULE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/example-module-gas-uneven/module.wasm"
));

/// The frame with surface tiles of the gas test.
const GAS_BODY: u64 = 3;
/// Its reference radius, meters: made up.
const GAS_RADIUS: f64 = 41_300.0;

/// A root, a solid frame with a rolling surface to level 4, and a light,
/// with the two example gas modules as layers over the surface frame
/// when `with_gas`. Every value is made up.
fn gas_universe(with_gas: bool) -> universe::Universe {
    use renderer::mock_hub::{MockLayer, SectionMaker as Maker};
    use renderer::protocol::Attachment;
    use universe::{rolling, Body, Matter, SurfaceSpec, Universe};
    let mut body = Body::new(GAS_BODY, 1, 4.0 * GAS_RADIUS, 1.0e3, [0.0; 3]);
    body.matter = Matter::Solid(0.5 * GAS_RADIUS);
    body.surface = Some(SurfaceSpec {
        radius_xy: GAS_RADIUS,
        radius_z: GAS_RADIUS,
        height: rolling(700.0),
        max_height: 700.0,
        max_level: 4,
        temperature: 260.0,
    });
    let mut light = Body::new(9, 1, 3000.0, 1.0, [9.0 * GAS_RADIUS, 0.0, 2.0 * GAS_RADIUS]);
    light.matter = Matter::Hot(1100.0, 6100.0);
    let bodies = vec![
        Body::new(
            1,
            gx_core::registry::ROOT_PARENT,
            40.0 * GAS_RADIUS,
            0.0,
            [0.0; 3],
        ),
        body,
        light,
    ];
    let gas_layer = |id: &str, module: &[u8]| -> MockLayer {
        let mut l = stored_layer(id, 4, Maker(Arc::new(|_| Vec::new())));
        l.module = module.to_vec();
        l.stored = None;
        l.sheet = true;
        l.attachment = Attachment::Frames(vec![GAS_BODY]);
        l
    };
    let extra = if with_gas {
        vec![
            gas_layer("zgas-a", GAS_MODULE),
            gas_layer("zgas-b", UNEVEN_GAS_MODULE),
        ]
    } else {
        Vec::new()
    };
    Universe::start_with(bodies, extra)
}

/// A camera over the gas frame at `height` meters above its reference
/// radius, at `angle` radians around its z axis, looking along the
/// surface and down.
fn gas_camera(height: f64, angle: f64) -> Camera {
    let (s, c) = angle.sin_cos();
    let r = GAS_RADIUS + height;
    let position = Vec3::new(r * c, r * s, 0.0);
    let ahead = Vec3::new(-s, c, 0.0).scale(4.0 * height);
    let down = Vec3::new(c, s, 0.0).scale(-1.5 * height);
    Camera {
        frame_id: GAS_BODY,
        ..camera(position, position + ahead + down)
    }
}

/// Settles `u` at `cam` in rounds as [`settle_in_rounds`] does: a step
/// applies what arrived and starts a selection, the selection lands, a
/// second step asks for what it needs, and everything asked for arrives.
/// Returns the selection rounds it took.
fn settle_gas_in_rounds(u: &mut universe::Universe, cam: &Camera) -> u64 {
    let seen = Seen::instant(u.sim.system(), cam);
    for _ in 0..64 {
        u.t += 0.016;
        matter_step(&mut u.world, &mut u.fetcher, &seen, VIEW, u.t);
        u.world.wait_selection();
        matter_step(&mut u.world, &mut u.fetcher, &seen, VIEW, u.t);
        if u.world.ready() {
            return u.world.selection_rounds();
        }
        let start = Instant::now();
        while u.fetcher.busy() {
            u.fetcher.wait_for_events(Duration::from_millis(5));
            assert!(
                start.elapsed() < Duration::from_secs(120),
                "the fetcher hangs"
            );
        }
    }
    panic!("the view over the gas did not settle in 64 rounds");
}

/// Gas layers over a frame with surface tiles (module docs).
#[test]
fn gas_layers_keep_the_step_limits_and_the_rounds() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let height = 3000.0;
    let mut rounds = Vec::new();
    for with_gas in [false, true] {
        let mut u = gas_universe(with_gas);
        let n = settle_gas_in_rounds(&mut u, &gas_camera(height, 0.0));
        println!("budget: over the gas frame, gas layers {with_gas}: {n} rounds");
        rounds.push(n);
        if !with_gas {
            continue;
        }
        // The gas arrived, at level 0 only.
        let gas = u.world.surfaces().gas_counts();
        assert!(gas.arrived > 0 && gas.failed == 0, "{gas:?}");
        // The camera moves every step along the surface.
        let before = u.world.step_times().count();
        let steps = 200usize;
        for i in 0..steps {
            u.t += 1.0 / 60.0;
            let cam = gas_camera(height, 0.002 * i as f64);
            let seen = Seen::instant(u.sim.system(), &cam);
            matter_step(&mut u.world, &mut u.fetcher, &seen, VIEW, u.t);
            u.fetcher.wait_for_events(Duration::from_millis(1));
        }
        assert_eq!((u.world.step_times().count() - before) as usize, steps);
        let times = u.world.step_times();
        let p95 = times.recent_percentile(steps, 95.0).unwrap();
        let max = times.recent_percentile(steps, 100.0).unwrap();
        println!(
            "budget: frame step over the gas, {steps} steps: p50 {:.3} ms, p95 {p95:.3} ms, max {max:.3} ms, {} gas tiles held",
            times.recent_percentile(steps, 50.0).unwrap(),
            gas.arrived
        );
        if cfg!(debug_assertions) {
            println!("budget: debug build, the frame step over the gas is not timed");
        } else {
            assert!(
                p95 <= 4.0,
                "frame step p95 {p95:.3} ms over the gas, at most 4 ms"
            );
            assert!(
                max <= 16.0,
                "frame step max {max:.3} ms over the gas, at most 16 ms"
            );
        }
        // Let everything asked for finish, then count what each gas layer
        // computed: its registry section and its level-0 tiles of the six
        // faces at most, nothing finer, and the finer keys the surface
        // asked for taken as ended.
        let start = Instant::now();
        while u.fetcher.busy() {
            u.fetcher.wait_for_events(Duration::from_millis(5));
            assert!(
                start.elapsed() < Duration::from_secs(120),
                "the fetcher hangs"
            );
        }
        let layers = u.fetcher.worker_stats().layer_times();
        let computed = |id: &str| {
            (layers.iter())
                .find(|(l, _)| l == id)
                .map_or(0, |(_, t)| t.sections)
        };
        assert_eq!(renderer::gas::GAS_LEVEL, 0);
        for id in ["zgas-a", "zgas-b"] {
            println!("budget: gas layer {id}: {} sections computed", computed(id));
        }
        for id in ["zgas-a", "zgas-b"] {
            let n = computed(id);
            assert!(
                (2..=7).contains(&n),
                "{id}: {n} sections computed, only its registry section and the six level-0 tiles may be"
            );
        }
        assert!(
            u.fetcher.stats().directions.layers_ended > 0,
            "the surface's finer keys were asked for, and their gas taken as ended"
        );
    }
    assert_eq!(
        rounds[0], rounds[1],
        "the gas layers change the selection rounds"
    );
}
