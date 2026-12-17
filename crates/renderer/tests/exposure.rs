//! The exposure of dark scenes (`rendering.md` section 10), headless on a
//! synthetic scene built here: a flat surface lit by one light, the
//! light's intensity scaled to make the scene brighter or darker. Every
//! value is made up.
//!
//! The adapted photopic luminance `L_v` is worked out here from the
//! radiance target the GPU read (every second pixel each way, the pixels
//! the exposure pass reads), and the key the GPU used is compared with
//! [`exposure_key`] of it.

use gx_core::key::CellKey;
use gx_core::units::Vec3;
use renderer::extract::{SurfaceMesh, SurfaceVertex};
use renderer::light::{PointLight, MAX_LIGHTS};
use renderer::render::gpu::{
    exposure_key, photopic_luminance, Exposure, ExposureState, ADAPTATION_SECONDS, EXPOSURE_KEY,
    PHOTOPIC_LUMINANCE,
};
use renderer::render::headless::{Headless, RadianceImage};
use renderer::render::scene::{MeshMode, Scene, SurfaceDraw};
use std::sync::Arc;

/// The lit frame.
const FLAT: u64 = 3;
/// The light's frame.
const LIGHT_FRAME: u64 = 9;
/// Pixels a side.
const SIZE: u32 = 128;
/// The surface lies this far in front of the camera, meters.
const DEPTH: f64 = 4.0e4;
/// The light's intensity per band of the bright scene, W sr^-1: its `L_v`
/// is far above `L_p`.
const BRIGHT: [f32; 3] = [8.0e9, 6.0e9, 4.0e9];

/// A square `half` meters from its center each way in the frame's x-y
/// plane, facing +z.
fn square(half: f64) -> Arc<SurfaceMesh> {
    let vertex = SurfaceVertex {
        normal: [0.0, 0.0, 1.0],
        albedo: [0.5, 0.4, 0.3],
        roughness: 0.9,
        temperature: 0.0,
        state: 1,
        density: 1.0e3,
    };
    Arc::new(SurfaceMesh {
        key: CellKey::new(FLAT, 0, 0, 0, 0).unwrap(),
        origin: Vec3::zero(),
        positions: vec![
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        vertices: vec![vertex; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: [-half, -half, 0.0],
        bounds_max: [half, half, 0.0],
    })
}

/// The flat surface filling the view, lit by a light `1e4` meters above
/// its center with `scale` times [`BRIGHT`].
fn scene(scale: f32) -> Scene {
    let identity = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let light = [0.0f32, 0.0, (-DEPTH + 1.0e4) as f32];
    let mut lights = [[0.0; 3]; MAX_LIGHTS];
    lights[0] = light;
    Scene {
        mesh_mode: MeshMode::Surfaces,
        markers: Vec::new(),
        lines: Vec::new(),
        surfaces: vec![SurfaceDraw {
            mesh: square(6.0e4),
            offset: [0.0, 0.0, -DEPTH as f32],
            rotation: identity,
            weight: 1.0,
            lights,
        }],
        tiles: Vec::new(),
        volumes: Vec::new(),
        sprites: Vec::new(),
        lights: vec![PointLight {
            frame_id: LIGHT_FRAME,
            position: light,
            intensity: BRIGHT.map(|i| i * scale),
        }],
        view_rotation: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        near: 1.0,
        fov_y: 1.4,
        inside: None,
        light_shares: Default::default(),
        shade: Default::default(),
        gas: Vec::new(),
    }
}

/// The log-average of the photopic luminance over the pixels the exposure
/// pass reads (every second pixel each way, covered and lit), cd m^-2.
fn log_average_l_v(image: &RadianceImage) -> f64 {
    let (mut sum, mut count) = (0.0, 0.0);
    for j in (0..SIZE).step_by(2) {
        for i in (0..SIZE).step_by(2) {
            let p = image.pixel(i, j);
            let rec709 = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if p[3] > 0.0 && rec709 > 1.0e-12 {
                let rgb = [p[0], p[1], p[2]].map(f64::from);
                sum += photopic_luminance(rgb).ln();
                count += 1.0;
            }
        }
    }
    assert!(count > 0.0, "no lit pixel");
    (sum / count).exp()
}

/// Renders `scene` with the exposure jumping straight to it and returns
/// the exposure state and the radiance read back.
fn draw(gpu: &mut Headless, scene: &Scene, exposure: Exposure) -> (ExposureState, RadianceImage) {
    gpu.render_with(scene, None, exposure).unwrap();
    let state = gpu.exposure_state().expect("an exposure state");
    (state, gpu.read_radiance().unwrap())
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs()
}

#[test]
fn a_bright_scene_is_exposed_exactly_as_before() {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let (state, radiance) = draw(&mut gpu, &scene(1.0), Exposure::default());
    let l_v = log_average_l_v(&radiance);
    assert!(l_v > 4.0 * PHOTOPIC_LUMINANCE, "bright: L_v {l_v}");
    assert!(
        close(f64::from(state.adapted_v), l_v, 1.0e-3),
        "{state:?} {l_v}"
    );
    // At and above L_p the key is the f32 0.18 the pass always used, and
    // the exposure is the formula of before, 0.18 * 2^0 / adapted, on the
    // same adapted luminance (computed by the unchanged reduction): equal
    // to the last float step (the GPU's division may round either way).
    assert_eq!(state.key, 0.18f32);
    let before = 0.18f32 * 1.0 / state.adapted;
    let steps = (state.exposure.to_bits() as i64 - before.to_bits() as i64).abs();
    assert!(steps <= 1, "exposure {} before {before}", state.exposure);
    // A scene four times brighter, still above L_p, is the same picture,
    // as every scene was before.
    let a = gpu.render(&scene(1.0), None).unwrap();
    let b = gpu.render(&scene(4.0), None).unwrap();
    let worst = a
        .rgba
        .iter()
        .zip(&b.rgba)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap();
    assert!(worst <= 1, "pictures differ by {worst} levels");
}

#[test]
fn a_million_times_weaker_scene_is_darker_by_the_ratio_of_the_keys() {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let (bright, bright_radiance) = draw(&mut gpu, &scene(1.0), Exposure::default());
    let (dark, dark_radiance) = draw(&mut gpu, &scene(1.0e-6), Exposure::default());
    let (l_bright, l_dark) = (
        log_average_l_v(&bright_radiance),
        log_average_l_v(&dark_radiance),
    );
    assert!(l_bright >= PHOTOPIC_LUMINANCE, "{l_bright}");
    assert!(
        close(l_dark, l_bright * 1.0e-6, 1.0e-2),
        "{l_dark} {l_bright}"
    );
    assert!(
        close(f64::from(dark.adapted_v), l_dark, 1.0e-3),
        "{dark:?} {l_dark}"
    );
    let key = exposure_key(l_dark);
    assert!(close(f64::from(dark.key), key, 1.0e-4), "{dark:?} {key}");
    assert_eq!(bright.key, 0.18f32);
    // What reaches the tone curve is radiance times exposure: the dark
    // scene's radiance is 1e-6 of the bright one's, its exposure larger
    // by 1e6 times key / 0.18 (the Rec. 709 luminances are in the same
    // ratio as the radiance).
    let ratio = f64::from(dark.exposure) / f64::from(bright.exposure)
        * (f64::from(dark.adapted) / f64::from(bright.adapted));
    let want = key / EXPOSURE_KEY;
    assert!(
        close(ratio, want, 1.0e-3),
        "shown {ratio} of bright, want {want}"
    );
    assert!(want < 0.2, "the dark scene is shown darker: {want}");
    // Pixel by pixel, before the tone curve.
    for (i, j) in [(10, 10), (64, 64), (100, 30)] {
        let (b, d) = (bright_radiance.pixel(i, j), dark_radiance.pixel(i, j));
        let shown = f64::from(d[1] * dark.exposure) / f64::from(b[1] * bright.exposure);
        assert!(close(shown, want, 5.0e-3), "{i} {j}: {shown} {want}");
    }
    // The pictures: the dark one is darker, not equally bright.
    let a = gpu.render(&scene(1.0), None).unwrap();
    let b = gpu.render(&scene(1.0e-6), None).unwrap();
    let (pa, pb) = (a.pixel(64, 64), b.pixel(64, 64));
    assert!(pb[1] + 20 < pa[1], "bright {pa:?} dark {pb:?}");
}

#[test]
fn a_fixed_exposure_is_unchanged() {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    for scale in [1.0, 1.0e-6] {
        let (state, _) = draw(
            &mut gpu,
            &scene(scale),
            Exposure {
                fixed_stops: Some(0.0),
                ..Exposure::default()
            },
        );
        // KEY * 2^0 / REFERENCE_LUMINANCE, whatever the scene.
        assert_eq!(state.exposure, 0.18f32, "{scale}: {state:?}");
        assert_eq!(state.key, 0.18f32);
    }
}

#[test]
fn the_exposure_still_adapts_over_time() {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    // The ends: a scene above L_p and one a hundred times weaker, below.
    let (dim, _) = draw(&mut gpu, &scene(1.0e-2), Exposure::default());
    let (bright, _) = draw(&mut gpu, &scene(1.0), Exposure::default());
    assert!(f64::from(dim.adapted_v) < PHOTOPIC_LUMINANCE, "{dim:?}");
    // From the bright scene, frames of the dim one 0.1 s apart move both
    // adapted luminances toward the dim one's in log space by
    // 1 - exp(-0.1 / 0.5) each.
    let dt = 0.1;
    let alpha = 1.0 - (-dt / ADAPTATION_SECONDS).exp();
    let exposure = Exposure {
        adapt_seconds: Some(dt),
        ..Exposure::default()
    };
    let lerp = |from: f32, to: f32, n: i32| -> f64 {
        let t = 1.0 - (1.0 - alpha).powi(n);
        (f64::from(from).ln() * (1.0 - t) + f64::from(to).ln() * t).exp()
    };
    for n in 1..=12 {
        gpu.render_with(&scene(1.0e-2), None, exposure).unwrap();
        let s = gpu.exposure_state().unwrap();
        let (a, v) = (
            lerp(bright.adapted, dim.adapted, n),
            lerp(bright.adapted_v, dim.adapted_v, n),
        );
        assert!(close(f64::from(s.adapted), a, 1.0e-2), "{n}: {s:?} {a}");
        assert!(close(f64::from(s.adapted_v), v, 1.0e-2), "{n}: {s:?} {v}");
        let key = exposure_key(f64::from(s.adapted_v));
        assert!(close(f64::from(s.key), key, 1.0e-4), "{n}: {s:?} {key}");
        assert!(
            close(f64::from(s.exposure), key / f64::from(s.adapted), 1.0e-5),
            "{n}: {s:?}"
        );
    }
}

#[test]
fn the_same_picture_gives_the_same_exposure() {
    let mut gpu = Headless::new(SIZE, SIZE, None).expect("a GPU adapter");
    let (a, _) = draw(&mut gpu, &scene(1.0e-6), Exposure::default());
    let first = gpu.render(&scene(1.0e-6), None).unwrap();
    let (b, _) = draw(&mut gpu, &scene(1.0e-6), Exposure::default());
    let second = gpu.render(&scene(1.0e-6), None).unwrap();
    assert_eq!(a.exposure.to_bits(), b.exposure.to_bits());
    assert_eq!(a.key.to_bits(), b.key.to_bits());
    assert_eq!(a.adapted_v.to_bits(), b.adapted_v.to_bits());
    assert!(first.rgba == second.rgba, "the pictures differ");
}
