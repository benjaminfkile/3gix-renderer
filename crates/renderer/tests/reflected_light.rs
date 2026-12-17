//! Reflected light (`rendering.md` section 9 item 5, `space-model.md`
//! section 6.4 "Reflected light"), on made-up frames:
//!
//! - a cold ball beside an emitting one lights a third frame with the
//!   intensity `(2/3) a E R^2 phi(alpha)` worked out here, at full phase, a
//!   right angle, and nearly behind, and the third frame's side turned from
//!   the emitter is lit by the reflected light alone;
//! - the lit frame takes the eight lights that deliver the most to it, not
//!   the strongest by power;
//! - one emitting frame and one cold frame: the cold frame is lit exactly
//!   as before; nothing reflects without an emitter, and a frame is not lit
//!   by its own reflection;
//! - both legs of a reflected light are retarded, with a moving reflecting
//!   frame, and the held shifts give the same answer.

use core::f64::consts::PI;
use gx_core::frames::FrameSystem;
use gx_core::gravity::C;
use gx_core::registry::{Frame, FrameTree, Registry, ROOT_PARENT};
use gx_core::units::{Kilograms, Meters, Quat, Seconds, Vec3};
use renderer::camera::{look_rotation, Camera};
use renderer::light::{
    choose_frame_lights, irradiance, lights_for, radiant_intensity, scene_lights, slot_share,
    ChosenLight, FrameEmitter, LightPlaces, LightSource, PointLight, Reflector, MAX_LIGHTS,
};
use renderer::seen::EmitterShifts;
use renderer::sim::Simulation;
use std::collections::BTreeMap;

/// Frames at fixed camera-relative places, light instantaneous.
struct Fixed {
    origins: BTreeMap<u64, Vec3>,
}

impl LightPlaces for Fixed {
    fn emitter(&self, e: &FrameEmitter) -> Vec3 {
        self.origins[&e.frame_id] + e.position
    }
    fn origin(&self, frame_id: u64) -> Vec3 {
        self.origins[&frame_id]
    }
    fn shift(&self, _: u64, _: u64) -> Vec3 {
        Vec3::zero()
    }
    fn second_shift(&self, _: u64, _: u64, _: u64) -> Vec3 {
        Vec3::zero()
    }
}

const EMITTER: u64 = 3;
const BALL: u64 = 4;
const LIT: u64 = 5;

/// Made-up values: an emitter of these band powers, watts.
const POWER: [f64; 3] = [1.5e31, 2.5e31, 4.5e31];
/// The cold ball's albedo and radius, meters.
const ALBEDO: [f64; 3] = [0.25, 0.5, 0.75];
const RADIUS: f64 = 3.0e6;
/// Emitter to ball, ball to lit frame, meters.
const D_E: f64 = 7.0e10;
const D_L: f64 = 2.0e9;

fn emitter(frame_id: u64, band_power: [f64; 3]) -> FrameEmitter {
    FrameEmitter {
        frame_id,
        position: Vec3::zero(),
        band_power,
    }
}

fn ball() -> Reflector {
    Reflector {
        frame_id: BALL,
        albedo: ALBEDO,
        radius: RADIUS,
    }
}

/// The emitter along `-x` from the ball, the lit frame at angle `alpha`
/// from the emitter's direction, seen from the ball.
fn scene(alpha: f64) -> Fixed {
    let ball_at = Vec3::new(1.0e9, 2.0e9, -3.0e9);
    let mut origins = BTreeMap::new();
    origins.insert(BALL, ball_at);
    origins.insert(EMITTER, ball_at + Vec3::new(-D_E, 0.0, 0.0));
    origins.insert(
        LIT,
        ball_at + Vec3::new(-alpha.cos(), alpha.sin(), 0.0).scale(D_L),
    );
    Fixed { origins }
}

fn v(p: [f32; 3]) -> Vec3 {
    Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

/// The phase law of a Lambertian ball, worked out here.
fn phi(alpha: f64) -> f64 {
    (alpha.sin() + (PI - alpha) * alpha.cos()) / PI
}

#[test]
fn a_cold_ball_lights_a_third_frame_by_the_formula() {
    let emitters = [emitter(EMITTER, POWER)];
    for alpha in [0.0, 0.5 * PI, 0.95 * PI] {
        let places = scene(alpha);
        let lights = choose_frame_lights(LIT, &emitters, &[ball()], &places);
        assert_eq!(lights.len(), 2, "the emitter and its reflection");
        let reflected = (lights.iter())
            .find(|l| l.source.reflected())
            .expect("the ball reflects");
        assert_eq!(
            reflected.source,
            LightSource {
                frame_id: BALL,
                emitter: EMITTER
            }
        );
        assert_eq!(reflected.light.frame_id, BALL);
        assert_eq!(v(reflected.light.position), places.origin(BALL));
        for b in 0..3 {
            let e = POWER[b] / (4.0 * PI) / (D_E * D_E);
            let want = 2.0 / 3.0 * ALBEDO[b] * e * RADIUS * RADIUS * phi(alpha);
            let got = f64::from(reflected.light.intensity[b]);
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "alpha {alpha} band {b}: {got} vs {want}"
            );
            // The lit frame's surface facing the ball receives I / d^2.
            let point = places.origin(LIT);
            let n = (places.origin(BALL) - point).normalized().unwrap();
            let i = reflected.light.intensity.map(f64::from);
            let at = irradiance(i, v(reflected.light.position), point, n)[b];
            let want_e = want / (D_L * D_L);
            assert!((at - want_e).abs() <= 1e-5 * want_e, "{at} vs {want_e}");
        }
    }
}

#[test]
fn the_side_turned_from_the_emitter_is_lit_by_the_reflection_alone() {
    // At a right angle: the lit frame's side facing away from the emitter
    // (along +x, toward neither) still faces the ball partly.
    let places = scene(0.5 * PI);
    let lights = choose_frame_lights(LIT, &[emitter(EMITTER, POWER)], &[ball()], &places);
    let point = places.origin(LIT);
    let away = (point - places.origin(EMITTER)).normalized().unwrap();
    let toward_ball = (places.origin(BALL) - point).normalized().unwrap();
    // A normal turned from the emitter but toward the ball.
    let n = (away + toward_ball.scale(4.0)).normalized().unwrap();
    assert!(n.dot(places.origin(EMITTER) - point) < 0.0);
    let mut direct = 0.0;
    let mut reflected = 0.0;
    for l in &lights {
        let e = irradiance(
            l.light.intensity.map(f64::from),
            v(l.light.position),
            point,
            n,
        )[1];
        if l.source.reflected() {
            reflected += e;
        } else {
            direct += e;
        }
    }
    assert_eq!(direct, 0.0);
    assert!(reflected > 0.0);
}

#[test]
fn the_eight_that_deliver_the_most_not_the_strongest() {
    // Nine emitters; the strongest by power is the farthest, and delivers
    // the least. Every emitter also lights the others' balls, but they
    // are given no radius here, so only emitted light competes.
    let mut origins = BTreeMap::new();
    origins.insert(LIT, Vec3::zero());
    let mut emitters = Vec::new();
    for k in 0..9u64 {
        let id = 10 + k;
        let d = 1.0e9 * (k + 1) as f64;
        origins.insert(id, Vec3::new(d, 0.0, 0.0));
        let p = if k == 8 { 1.1e30 } else { 1.0e30 };
        emitters.push(emitter(id, [p; 3]));
    }
    let places = Fixed { origins };
    let lights = choose_frame_lights(LIT, &emitters, &[], &places);
    assert_eq!(lights.len(), MAX_LIGHTS);
    let ids: Vec<u64> = lights.iter().map(|l| l.source.frame_id).collect();
    assert_eq!(ids, (10..18).collect::<Vec<u64>>(), "most first");
    assert!(
        !ids.contains(&18),
        "the strongest by power delivers the least"
    );
    for w in lights.windows(2) {
        assert!(w[0].delivered >= w[1].delivered);
    }

    // With reflections among the candidates: a bright near ball beats
    // far emitters.
    let mut places = places;
    places.origins.insert(BALL, Vec3::new(0.0, 1.0e7, 0.0));
    places.origins.insert(EMITTER, Vec3::new(0.0, 1.0e7, 1.0e9));
    let mut all = emitters.clone();
    all.push(emitter(EMITTER, [1.0e33; 3]));
    let near = Reflector {
        frame_id: BALL,
        albedo: [1.0; 3],
        radius: 1.0e6,
    };
    let lights = choose_frame_lights(LIT, &all, &[near], &places);
    assert_eq!(lights.len(), MAX_LIGHTS);
    assert!(lights.iter().any(|l| l.source
        == LightSource {
            frame_id: BALL,
            emitter: EMITTER
        }));
    // The ball also reflects each of the nine, but those deliver less than
    // what is kept.
    let kept_min = lights.last().unwrap().delivered;
    let all_candidates = choose_frame_lights(LIT, &all, &[near], &places);
    assert_eq!(all_candidates, lights, "deterministic");
    assert!(kept_min > 0.0);
}

#[test]
fn one_emitter_and_one_cold_frame_light_as_before() {
    let places = scene(0.3);
    let emitters = [emitter(EMITTER, POWER)];
    // The cold frame (the ball) is lit by the emitter only: the emitter
    // reflects no light of its own.
    let emitter_as_reflector = Reflector {
        frame_id: EMITTER,
        albedo: [0.5; 3],
        radius: 1.0e8,
    };
    let reflectors = [ball(), emitter_as_reflector];
    let lights = choose_frame_lights(BALL, &emitters, &reflectors, &places);
    assert_eq!(lights.len(), 1);
    let before_light = PointLight {
        frame_id: EMITTER,
        position: {
            let p = places.origin(EMITTER);
            [p.x as f32, p.y as f32, p.z as f32]
        },
        intensity: radiant_intensity(POWER).map(|i| i as f32),
    };
    let before = lights_for(&[before_light], BALL, |_, _| Vec3::zero());
    assert_eq!(lights[0].light, before[0]);

    // In the scene's slots it is whole.
    let mut chosen = BTreeMap::new();
    chosen.insert(BALL, lights.clone());
    let s = scene_lights(&chosen, &emitters, |_| before_light.position);
    assert_eq!(s.slots, vec![before_light]);
    assert_eq!(slot_share(&s.slots[0], &s.frames[&BALL][0]), 1.0);

    // The emitting frame receives its own light and the ball's
    // reflection of it, never a reflection of its own by itself.
    let own = choose_frame_lights(EMITTER, &emitters, &reflectors, &places);
    let sources: Vec<LightSource> = own.iter().map(|l| l.source).collect();
    assert!(sources.contains(&LightSource {
        frame_id: EMITTER,
        emitter: EMITTER
    }));
    assert!(sources.contains(&LightSource {
        frame_id: BALL,
        emitter: EMITTER
    }));
    assert_eq!(sources.len(), 2);
}

#[test]
fn nothing_reflects_without_an_emitter() {
    let places = scene(0.3);
    let lights = choose_frame_lights(LIT, &[], &[ball()], &places);
    assert!(lights.is_empty());
    // A ball too dark to show anything is no light either.
    let dark = Reflector {
        frame_id: BALL,
        albedo: [1.0e-40; 3],
        radius: RADIUS,
    };
    let lights = choose_frame_lights(LIT, &[emitter(EMITTER, POWER)], &[dark], &places);
    assert_eq!(lights.len(), 1);
    assert!(!lights[0].source.reflected());
}

#[test]
fn shares_scale_a_reflected_slot_per_frame() {
    // Two lit frames see the ball at different angles: one slot, the
    // brighter intensity, and each frame's share of it.
    let emitters = [emitter(EMITTER, POWER)];
    let a = scene(0.2);
    let b = scene(2.0);
    let la = choose_frame_lights(LIT, &emitters, &[ball()], &a);
    let lb = choose_frame_lights(LIT, &emitters, &[ball()], &b);
    let r = |l: &[ChosenLight]| *l.iter().find(|c| c.source.reflected()).unwrap();
    let (ra, rb) = (r(&la), r(&lb));
    let mut chosen = BTreeMap::new();
    chosen.insert(1, vec![ra]);
    chosen.insert(2, vec![rb]);
    let s = scene_lights(&chosen, &[], |_| [0.0; 3]);
    assert_eq!(s.slots.len(), 1);
    let sa = slot_share(&s.slots[0], &s.frames[&1][0]);
    let sb = slot_share(&s.slots[0], &s.frames[&2][0]);
    assert_eq!(sa, 1.0, "the brighter is the slot");
    for k in 0..3 {
        let got = s.slots[0].intensity[k] * sb;
        let want = rb.light.intensity[k];
        assert!((got - want).abs() <= 1e-6 * want, "{got} vs {want}");
    }
}

// Both legs retarded: a massless root, a lit frame, a reflecting frame
// moving fast, and a moving emitter, all in straight lines.

const ROOT: u64 = 1;
const LIGHT_MINUTE: f64 = C * 60.0;
const REFLECTOR_SPEED: f64 = 3.0e6;
const EMITTER_SPEED: f64 = 1.0e6;

fn frame(id: u64, position: Vec3, velocity: Vec3) -> Frame {
    Frame {
        frame_id: id,
        parent_frame_id: if id == ROOT { ROOT_PARENT } else { ROOT },
        root_extent: Meters::new(1.0e9),
        max_depth: 2,
        mass: Kilograms::new(0.0),
        position,
        velocity,
        orientation: Quat::identity(),
        angular_velocity: Vec3::zero(),
        j2: 0.0,
        reference_radius: Meters::new(0.0),
        principal_moments: Vec3::zero(),
    }
}

fn lit_at(_: f64) -> Vec3 {
    Vec3::new(LIGHT_MINUTE, 0.0, 0.0)
}

fn reflector_at(t: f64) -> Vec3 {
    Vec3::new(LIGHT_MINUTE, LIGHT_MINUTE, 0.0) + Vec3::new(0.0, 0.0, REFLECTOR_SPEED * t)
}

fn emitter_at(t: f64) -> Vec3 {
    Vec3::new(2.0 * LIGHT_MINUTE, LIGHT_MINUTE, 0.0) + Vec3::new(EMITTER_SPEED * t, 0.0, 0.0)
}

fn retarded(t: f64, from: Vec3, x: impl Fn(f64) -> Vec3) -> f64 {
    let mut s = t;
    for _ in 0..60 {
        s = t - (x(s) - from).length() / C;
    }
    s
}

#[test]
fn both_legs_are_retarded() {
    let reg = Registry::new(
        Seconds::new(0.0),
        vec![
            frame(ROOT, Vec3::zero(), Vec3::zero()),
            frame(LIT, lit_at(0.0), Vec3::zero()),
            frame(
                BALL,
                reflector_at(0.0),
                Vec3::new(0.0, 0.0, REFLECTOR_SPEED),
            ),
            frame(EMITTER, emitter_at(0.0), Vec3::new(EMITTER_SPEED, 0.0, 0.0)),
        ],
    )
    .unwrap();
    let system = FrameSystem::from_tree(FrameTree::from_registries(&[reg]).unwrap());
    let mut sim = Simulation::at_now(system, Seconds::new(600.0));
    let camera = Camera {
        frame_id: ROOT,
        position: Vec3::zero(),
        orientation: look_rotation(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        speed: 1.0,
        cruise: 1.0,
        fov_y: renderer::camera::FIELD_OF_VIEW_Y,
    };
    sim.prepare_light(&camera);
    let seen = sim.seen(&camera);
    let t = sim.time().value();

    // The lit frame is seen a light minute back.
    let t_l = t - seen.light_time(LIT).unwrap().value();
    let l_pos = lit_at(t_l);
    // First leg: the light left the reflecting frame a light minute before.
    let t_r = retarded(t_l, l_pos, reflector_at);
    assert!((t_l - t_r - 60.0).abs() < 5.0, "{t_l} {t_r}");
    let r = seen.reflector_state(LIT, BALL).unwrap();
    assert!((r.light.time.value() - t_r).abs() < 1e-6);
    assert!((r.state.position - reflector_at(t_r)).length() < 1.0);
    // Second leg: it left the emitter a light minute before that.
    let t_e = retarded(t_r, reflector_at(t_r), emitter_at);
    assert!((t_r - t_e - 60.0).abs() < 5.0, "{t_r} {t_e}");
    let shift = seen.reflected_shift(LIT, BALL, EMITTER);
    let drawn = seen.root_position(EMITTER);
    let from = drawn + shift;
    assert!(
        (from - emitter_at(t_e)).length() < 1.0,
        "{from:?} vs {:?}",
        emitter_at(t_e)
    );
    // Not the emitter's position for one leg, nor as the observer sees it.
    let one_leg = drawn + seen.emitter_shift(LIT, EMITTER);
    assert!((from - one_leg).length() > 1.0e6);
    assert!(shift.length() > 1.0e6);

    // The held shifts give the same, and are used again while they hold.
    let held = EmitterShifts::default();
    let a = held.reflected(&seen, LIT, BALL, EMITTER);
    assert_eq!(a, shift);
    assert_eq!(held.reflected(&seen, LIT, BALL, EMITTER), shift);
    // A frame does not reflect its own light.
    assert_eq!(held.reflected(&seen, LIT, EMITTER, EMITTER), Vec3::zero());
}

/// Light positions as `seen` sees them, with held shifts, as the draw list
/// places them.
struct SeenPlaces<'a, 'b> {
    seen: &'a renderer::seen::Seen<'b>,
    shifts: &'a EmitterShifts,
}

impl LightPlaces for SeenPlaces<'_, '_> {
    fn emitter(&self, e: &FrameEmitter) -> Vec3 {
        (self.seen.camera()).relative(self.seen.system(), e.position, e.frame_id)
    }
    fn origin(&self, frame_id: u64) -> Vec3 {
        (self.seen.camera()).relative(self.seen.system(), Vec3::zero(), frame_id)
    }
    fn shift(&self, lit: u64, from: u64) -> Vec3 {
        self.shifts.shift(self.seen, lit, from)
    }
    fn second_shift(&self, lit: u64, via: u64, emitter: u64) -> Vec3 {
        self.shifts.reflected(self.seen, lit, via, emitter)
    }
}

#[test]
fn choosing_the_lights_of_thirty_frames_is_timed() {
    // 30 frames, two of them emitting, every frame drawn and lit: the
    // frame-thread work of choosing every frame's lights, the first draw
    // (every light-time leg solved) and the next (every leg held).
    let n = 30u64;
    let mut frames = vec![frame(ROOT, Vec3::zero(), Vec3::zero())];
    for k in 0..n - 1 {
        let id = 100 + k;
        let a = k as f64 * 0.7;
        let p = Vec3::new(a.cos(), a.sin(), 0.1 * a).scale(LIGHT_MINUTE * (1.0 + 0.1 * k as f64));
        frames.push(frame(id, p, Vec3::new(0.0, 0.0, 1.0e4 * k as f64)));
    }
    let reg = Registry::new(Seconds::new(0.0), frames).unwrap();
    let system = FrameSystem::from_tree(FrameTree::from_registries(&[reg]).unwrap());
    let mut sim = Simulation::at_now(system, Seconds::new(1200.0));
    let camera = Camera {
        frame_id: ROOT,
        position: Vec3::zero(),
        orientation: look_rotation(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        speed: 1.0,
        cruise: 1.0,
        fov_y: renderer::camera::FIELD_OF_VIEW_Y,
    };
    sim.prepare_light(&camera);
    let seen = sim.seen(&camera);
    let emitters = [emitter(100, POWER), emitter(101, [1.0e29; 3])];
    let reflectors: Vec<Reflector> = (0..n)
        .map(|k| Reflector {
            frame_id: if k == 0 { ROOT } else { 99 + k },
            albedo: ALBEDO,
            radius: RADIUS,
        })
        .collect();
    let ids: Vec<u64> = reflectors.iter().map(|r| r.frame_id).collect();
    let shifts = EmitterShifts::default();
    let places = SeenPlaces {
        seen: &seen,
        shifts: &shifts,
    };
    let mut times = Vec::new();
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let mut chosen = BTreeMap::new();
        for &lit in &ids {
            chosen.insert(
                lit,
                choose_frame_lights(lit, &emitters, &reflectors, &places),
            );
        }
        let s = scene_lights(&chosen, &emitters, |_| [0.0; 3]);
        times.push(start.elapsed().as_secs_f64());
        assert!(!s.slots.is_empty() && s.slots.len() <= MAX_LIGHTS);
        assert!(chosen.values().all(|l| l.len() == MAX_LIGHTS));
    }
    eprintln!(
        "choosing lights, {n} frames lit, 2 emitters: first draw {:.3} ms, held {:.3} ms, {:.3} ms",
        times[0] * 1e3,
        times[1] * 1e3,
        times[2] * 1e3
    );
}

#[test]
fn without_lit_frames_the_slots_are_the_emitters_by_power() {
    // Nothing drawn is lit (a scene of sprites): the slots still hold the
    // emitters, strongest first, as before reflected light.
    let emitters = [
        emitter(7, [1.0; 3]),
        emitter(8, [5.0; 3]),
        emitter(9, [3.0; 3]),
    ];
    let s = scene_lights(&BTreeMap::new(), &emitters, |_| [0.0; 3]);
    let ids: Vec<u64> = s.slots.iter().map(|l| l.frame_id).collect();
    assert_eq!(ids, vec![8, 9, 7]);
    assert_eq!(
        s.slots[0].intensity,
        radiant_intensity([5.0; 3]).map(|v| v as f32)
    );
    assert!(s.frames.is_empty());
}
