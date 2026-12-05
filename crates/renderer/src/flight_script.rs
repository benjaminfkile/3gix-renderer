//! A scripted flight: the camera flown by a list of steps instead of the
//! keys (`--flight-script`, `README.md`), so a flight can be repeated
//! exactly, on any machine, with nobody at the controls. With
//! `--flight-report` it is how a change's effect on a flight is measured.
//!
//! The script is steps separated by commas, each
//! `<seconds>:<direction>[@<speed>][^<pitch>][~<yaw>]`:
//!
//! - `<seconds>`: how long the step lasts.
//! - `<direction>`: `forward`, `back`, `left`, `right`, `up`, `down`
//!   (along the camera's axes), or `hold` (no movement).
//! - `<speed>`: the flight speed set as the step starts, meters per
//!   second; without it the speed stays as it was.
//! - `<pitch>`: the camera pitches up this many degrees per second
//!   through the step (negative: down). A flight ahead leaves a round
//!   surface behind unless it pitches down by its speed over its
//!   distance from the center, in radians per second.
//! - `<yaw>`: the camera turns left this many degrees per second through
//!   the step (negative: right); `10:hold~36` looks all the way around.
//!
//! `5:hold,20:up@5000,60:forward@100000` waits five seconds, climbs for
//! twenty at 5 km/s, then flies ahead for a minute at 100 km/s. The run
//! ends (the window closes) when the last step does.

use crate::api::{Api, Consumer, FlightInput};
use std::time::Instant;

/// One step of a script.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Step {
    /// How long it lasts, seconds.
    pub seconds: f64,
    /// Movement along the camera axes `[x right, y up, z back]`.
    pub axes: [f64; 3],
    /// The flight speed set as it starts, meters per second, if any.
    pub speed: Option<f64>,
    /// Pitch up, radians per second.
    pub pitch: f64,
    /// Yaw left, radians per second.
    pub yaw: f64,
}

/// Parses a script (module docs).
pub fn parse(text: &str) -> Result<Vec<Step>, String> {
    let steps: Vec<Step> = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let bad = || format!("{s:?} is not <seconds>:<direction>[@<speed>][^<pitch>][~<yaw>]");
            let (seconds, rest) = s.split_once(':').ok_or_else(bad)?;
            let (rest, yaw) = match rest.split_once('~') {
                Some((r, y)) => {
                    let y: f64 = y.trim().parse().map_err(|_| bad())?;
                    if !y.is_finite() {
                        return Err(format!("{s:?}: the yaw must be finite"));
                    }
                    (r, y.to_radians())
                }
                None => (rest, 0.0),
            };
            let (rest, pitch) = match rest.split_once('^') {
                Some((r, p)) => {
                    let p: f64 = p.trim().parse().map_err(|_| bad())?;
                    if !p.is_finite() {
                        return Err(format!("{s:?}: the pitch must be finite"));
                    }
                    (r, p.to_radians())
                }
                None => (rest, 0.0),
            };
            let (direction, speed) = match rest.split_once('@') {
                Some((d, v)) => (d, Some(v)),
                None => (rest, None),
            };
            let seconds: f64 = seconds.trim().parse().map_err(|_| bad())?;
            if !seconds.is_finite() || seconds < 0.0 {
                return Err(format!(
                    "{s:?}: the seconds must be finite and not negative"
                ));
            }
            let speed = match speed {
                Some(v) => {
                    let v: f64 = v.trim().parse().map_err(|_| bad())?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err(format!("{s:?}: the speed must be finite and above 0"));
                    }
                    Some(v)
                }
                None => None,
            };
            let axes = match direction.trim() {
                "forward" => [0.0, 0.0, -1.0],
                "back" => [0.0, 0.0, 1.0],
                "left" => [-1.0, 0.0, 0.0],
                "right" => [1.0, 0.0, 0.0],
                "up" => [0.0, 1.0, 0.0],
                "down" => [0.0, -1.0, 0.0],
                "hold" => [0.0; 3],
                other => return Err(format!("{s:?}: {other:?} is not a direction")),
            };
            Ok(Step {
                seconds,
                axes,
                speed,
                pitch,
                yaw,
            })
        })
        .collect::<Result<_, _>>()?;
    if steps.is_empty() {
        return Err("the script has no steps".to_string());
    }
    Ok(steps)
}

/// The step of `steps` that `elapsed` seconds into the script falls in,
/// or `None` once the script is over.
pub fn step_at(steps: &[Step], elapsed: f64) -> Option<usize> {
    let mut end = 0.0;
    steps.iter().position(|s| {
        end += s.seconds;
        elapsed < end
    })
}

/// Flies a script through the API (module docs).
pub struct Script {
    steps: Vec<Step>,
    started: Option<Instant>,
    current: Option<usize>,
    last_tick: Option<Instant>,
}

impl Script {
    /// A script of `steps`, started at its first tick.
    pub fn new(steps: Vec<Step>) -> Script {
        Script {
            steps,
            started: None,
            current: None,
            last_tick: None,
        }
    }
}

impl Consumer for Script {
    fn tick(&mut self, api: &mut Api) {
        let now = Instant::now();
        let started = *self.started.get_or_insert(now);
        let dt = self.last_tick.map_or(0.0, |t| (now - t).as_secs_f64());
        self.last_tick = Some(now);
        match step_at(&self.steps, (now - started).as_secs_f64()) {
            Some(i) => {
                let step = self.steps[i];
                if self.current != Some(i) {
                    self.current = Some(i);
                    if let Some(speed) = step.speed {
                        let _ = api.set_speed(speed);
                    }
                }
                // The look is a turn per tick, so it is set every tick.
                api.set_flight_input(Some(FlightInput {
                    r#move: step.axes,
                    look: [step.yaw * dt, step.pitch * dt, 0.0],
                    ..FlightInput::default()
                }));
            }
            None => {
                let _ = api.destroy();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_parses_into_its_steps() {
        let steps = parse("5:hold~36, 20:up@5000,60:forward@1e5^-0.9").unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].axes, [0.0; 3]);
        assert_eq!(steps[0].speed, None);
        assert_eq!(steps[1].axes, [0.0, 1.0, 0.0]);
        assert_eq!(steps[1].speed, Some(5000.0));
        assert_eq!(steps[2].seconds, 60.0);
        assert_eq!(steps[2].speed, Some(1e5));
        assert_eq!(steps[1].pitch, 0.0);
        assert!((steps[0].yaw - 36f64.to_radians()).abs() < 1e-12);
        assert_eq!(steps[2].yaw, 0.0);
        assert!((steps[2].pitch + 0.9f64.to_radians()).abs() < 1e-12);
        for bad in [
            "",
            "5",
            "x:up",
            "5:sideways",
            "5:up@0",
            "-1:up",
            "5:up@fast",
        ] {
            assert!(parse(bad).is_err(), "{bad:?} parsed");
        }
    }

    #[test]
    fn the_step_follows_the_time() {
        let steps = parse("5:hold,20:up,60:forward").unwrap();
        assert_eq!(step_at(&steps, 0.0), Some(0));
        assert_eq!(step_at(&steps, 4.9), Some(0));
        assert_eq!(step_at(&steps, 5.0), Some(1));
        assert_eq!(step_at(&steps, 84.9), Some(2));
        assert_eq!(step_at(&steps, 85.0), None);
    }
}
