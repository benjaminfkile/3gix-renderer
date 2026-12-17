//! The share of a light's disc as the shaders compute it
//! (`renderer::blockers`, `rendering.md` section 9 item 3) against the
//! reference computation (`renderer::reference::visibility`), on synthetic
//! matter of several shapes: two frames in line with a light, a body with
//! a hole, and a frame with surface tiles over a ball and over a flattened
//! body. Every value is made up.

use gx_core::key::{CellKey, SURFACE_FACES};
use gx_core::matter::{Sample, Samples, Section, State};
use gx_core::surface::{TILE_VERTICES, VERTEX_COUNT};
use gx_core::units::{Attenuation, Density, Kelvin, Meters, Ratio, Vec3};
use renderer::blockers::{choose, visibility, CoarseMatter, LitFrame, Placed};
use renderer::reference::{self, Light, Quality, Scene};
use std::sync::Arc;

/// The most the shader's share may differ from the reference's where it
/// is neither 0 nor 1 (the reference's own error is
/// `reference::DISC_ERROR`).
const SHARE_TOLERANCE: f64 = 0.05;

const NEAR: u64 = 5;
const FAR: u64 = 6;
const BODY: u64 = 7;

fn solid() -> Sample {
    Sample {
        density: Density::new(2.0e3),
        state: State::Solid,
        temperature: Kelvin::new(10.0),
        albedo: [Ratio::new(0.5); 3],
        roughness: Ratio::new(0.5),
        attenuation: Attenuation::new(0.0),
        radiating_temperature: Kelvin::new(10.0),
        occupancy: Ratio::new(1.0),
    }
}

/// A depth-0 cell of `frame`, `edge` meters across around the frame's
/// origin, `res` samples a side, solid where `filled` says so at the
/// sample's center.
fn cell(frame: u64, edge: f64, res: u8, filled: impl Fn([f64; 3]) -> bool) -> Arc<Section> {
    let step = edge / f64::from(res);
    Arc::new(
        Section::new(
            CellKey::new(frame, 0, 0, 0, 0).unwrap(),
            Vec3::new(-0.5 * edge, -0.5 * edge, -0.5 * edge),
            Meters::new(edge),
            res,
            Samples::from_fn(res, |x, y, z| {
                let c = [x, y, z].map(|i| -0.5 * edge + (f64::from(i) + 0.5) * step);
                if filled(c) {
                    solid()
                } else {
                    Sample::VACUUM
                }
            }),
        )
        .unwrap(),
    )
}

fn placed(matter: CoarseMatter, origin: [f64; 3]) -> Placed {
    Placed {
        matter: Arc::new(matter),
        origin,
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn reference_share(blockers: &[Placed], p: [f64; 3], light: [f64; 3], radius: f64) -> f64 {
    let scene = Scene {
        blockers: blockers.iter().map(Placed::blocker).collect(),
        ..Scene::default()
    };
    let light = Light {
        position: light,
        radius,
        intensity: [1.0; 3],
    };
    reference::visibility(&scene, p, &light, Quality::default())
}

/// Compares the two at `points`: exactly 0 where the reference is 0, 1
/// where it is 1, and within [`SHARE_TOLERANCE`] between. Returns the
/// largest difference and how many points were partly lit.
fn compare(blockers: &[Placed], points: &[[f64; 3]], light: [f64; 3], radius: f64) -> (f64, usize) {
    let mut worst: f64 = 0.0;
    let mut partial = 0;
    for &p in points {
        let want = reference_share(blockers, p, light, radius);
        let got = visibility(blockers, 1, p, light, radius);
        if want == 0.0 {
            assert_eq!(got, 0.0, "{p:?}: reference 0");
        } else if want == 1.0 {
            assert_eq!(got, 1.0, "{p:?}: reference 1");
        } else {
            partial += 1;
            assert!(
                (got - want).abs() <= SHARE_TOLERANCE,
                "{p:?}: reference {want}, shader {got}"
            );
        }
        worst = worst.max((got - want).abs());
    }
    (worst, partial)
}

#[test]
fn the_farther_frame_shows_the_nearer_ones_shade_with_the_band_between() {
    // A ball of cells 6 km across 50 km from a light 4 km across; points
    // 150 km from the light across the shadow.
    let ball = cell(NEAR, 1.6e4, 16, |c| {
        (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() < 6.0e3
    });
    let blockers = vec![placed(
        CoarseMatter::cell(NEAR, ball).unwrap(),
        [5.0e4, 0.0, 0.0],
    )];
    let light = [0.0; 3];
    let points: Vec<[f64; 3]> = (0..=60)
        .map(|k| [1.5e5, 0.0, f64::from(k) * 500.0])
        .collect();
    let (worst, partial) = compare(&blockers, &points, light, 4.0e3);
    eprintln!("two frames in line: largest difference {worst}, {partial} points partly lit");
    assert!(partial >= 5, "the band between is crossed");
    // The middle of the shadow is dark, far off it is lit.
    assert_eq!(visibility(&blockers, 1, points[0], light, 4.0e3), 0.0);
    assert_eq!(visibility(&blockers, 1, points[60], light, 4.0e3), 1.0);
}

#[test]
fn light_passes_the_hole_of_a_body() {
    let (major, minor) = (6.0e5, 2.5e5);
    let ring = cell(NEAR, 2.0e6, 32, |c| {
        let rho = (c[0] * c[0] + c[1] * c[1]).sqrt();
        (rho - major).powi(2) + c[2] * c[2] < minor * minor
    });
    let ring_at = [0.0, 0.0, 3.0e6];
    let blockers = vec![placed(CoarseMatter::cell(NEAR, ring).unwrap(), ring_at)];
    let light = [0.0, 0.0, 5.0e10];
    let radius = 1.0e6;
    let behind_hole = [0.0, 0.0, 0.0];
    assert_eq!(visibility(&blockers, 1, behind_hole, light, radius), 1.0);
    let behind_ring = [major, 0.0, 0.0];
    assert_eq!(visibility(&blockers, 1, behind_ring, light, radius), 0.0);
    let points: Vec<[f64; 3]> = (0..=40).map(|k| [f64::from(k) * 2.5e4, 0.0, 0.0]).collect();
    let (worst, partial) = compare(&blockers, &points, light, radius);
    eprintln!("a body with a hole: largest difference {worst}, {partial} points partly lit");
}

/// A frame with surface tiles over the ellipsoid of radii `a` and `c`,
/// level 0 on every face, `top(face, i, j)` meters at each vertex.
fn tops(frame: u64, a: f64, c: f64, top: impl Fn(u8, usize, usize) -> f32) -> CoarseMatter {
    let faces: [Option<Vec<f32>>; 6] = core::array::from_fn(|f| {
        let f = f as u8;
        (f < SURFACE_FACES).then(|| {
            (0..VERTEX_COUNT)
                .map(|n| top(f, n % TILE_VERTICES, n / TILE_VERTICES))
                .collect()
        })
    });
    CoarseMatter::tops(frame, a, c, &faces).unwrap()
}

#[test]
fn a_frame_with_surface_tiles_hides_its_side_turned_away_and_follows_the_reference_at_the_edge() {
    let light = [6.0e9, 0.0, 0.0];
    let radius = 5.0e7;
    for (a, c) in [(2.6e6, 2.6e6), (2.6e6, 2.3e6)] {
        let body = tops(BODY, a, c, |f, i, j| {
            (40 * ((i * 7 + j * 13 + usize::from(f)) % 11)) as f32
        });
        let blockers = vec![placed(body, [0.0; 3])];
        // Points on the ellipsoid in the x-z plane, around the edge of the
        // lit side, lifted onto the top by both.
        let points: Vec<[f64; 3]> = (0..=80)
            .map(|k| {
                let t = std::f64::consts::FRAC_PI_2 + (f64::from(k) - 40.0) * 2.0e-3;
                [a * t.cos(), 0.0, c * t.sin()]
            })
            .collect();
        let (worst, partial) = compare(&blockers, &points, light, radius);
        eprintln!("surface tiles {a} {c}: largest difference {worst}, {partial} partly lit");
        // The far side stays dark.
        assert_eq!(visibility(&blockers, 1, [-a, 0.0, 0.0], light, radius), 0.0);
        assert_eq!(
            visibility(&blockers, 1, [a + 500.0, 0.0, 0.0], light, radius),
            1.0
        );
    }
}

#[test]
fn only_frames_near_the_line_are_candidates() {
    let ball = cell(NEAR, 1.6e4, 16, |c| {
        (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() < 6.0e3
    });
    let other = cell(FAR, 1.6e4, 16, |c| {
        (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() < 6.0e3
    });
    let matter = vec![
        placed(CoarseMatter::cell(NEAR, ball).unwrap(), [5.0e4, 0.0, 0.0]),
        placed(CoarseMatter::cell(FAR, other).unwrap(), [1.5e5, 0.0, 0.0]),
    ];
    let lit = |frame: u64, center: [f64; 3]| LitFrame {
        frame_id: frame,
        center,
        radius: 1.4e4,
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        lights: vec![[0.0; 3]],
    };
    let shade = choose(
        &matter,
        &[lit(FAR, [1.5e5, 0.0, 0.0]), lit(NEAR, [5.0e4, 0.0, 0.0])],
        &[99],
        &[4.0e3],
    );
    assert_eq!(shade.blockers.len(), 2);
    // The far frame tests the near one and itself; the near one only
    // itself.
    assert_eq!(shade.frames[&FAR].masks[0], 0b11);
    assert_eq!(shade.frames[&NEAR].masks[0], 0b01);
    assert!(shade.frames[&FAR].between[0][0].abs() < 1e-9);
}
