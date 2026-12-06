//! The settings file (`--settings <path>`): the machine's tuning, kept in
//! one place instead of on the command line.
//!
//! A JSON object; every key is optional, and a key left out keeps its
//! default. Each key is also a flag (`maxFps` is `--max-fps`), and a flag
//! given on the command line wins over the file ([`crate::config`]).
//!
//! ```json
//! {
//!   "preset": "high",
//!   "maxFps": 60,
//!   "width": 1280,
//!   "height": 720,
//!   "adapter": "part of the adapter's name",
//!   "workers": 6,
//!   "computeBudget": 4,
//!   "memoryBudget": 1073741824,
//!   "cacheDir": "path",
//!   "cacheMaxBytes": 20000000000,
//!   "detailScale": 1.0,
//!   "renderScale": 1.0,
//!   "maxStreams": 16,
//!   "compactPerPass": 64
//! }
//! ```
//!
//! `preset` sets several keys at once ([`Preset`]); a key given beside it
//! wins over the preset's value.
//!
//! A key the renderer does not know, or a value out of range, is an error
//! naming it: a misspelled setting never silently keeps its default. The
//! file is read once at launch.

use crate::config::ConfigError;
use serde::Deserialize;
use std::path::PathBuf;

/// The least and the greatest `detailScale`: below a quarter the surface
/// is a few tiles; above 2 the quads are smaller than the 8 pixels
/// measured as mostly wasted ([`crate::tiles::PIXELS_PER_QUAD`]).
pub const DETAIL_SCALE_LIMITS: (f64, f64) = (0.25, 2.0);

/// The least and the greatest `renderScale`
/// ([`crate::render::gpu::RENDER_SCALE_MIN`]).
pub const RENDER_SCALE_LIMITS: (f64, f64) = (crate::render::gpu::RENDER_SCALE_MIN, 1.0);

/// The greatest `maxStreams`.
pub const MAX_STREAMS_LIMIT: usize = 64;

/// The greatest `compactPerPass`.
pub const COMPACT_PER_PASS_LIMIT: usize = 4096;

/// The tuning the loop runs under: the settings that are neither a
/// connection nor a view.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tuning {
    /// Factor on every surface tile's split distance: 1 splits where a
    /// quad reaches [`crate::tiles::PIXELS_PER_QUAD`] pixels, 0.5 at half
    /// that distance (about a quarter of the triangles).
    pub detail_scale: f64,
    /// The fraction of the picture's width and height matter is drawn
    /// at before it is stretched over the picture
    /// ([`crate::render::gpu::Renderer::set_render_scale`]): 0.75 shades
    /// a little over half the pixels.
    pub render_scale: f64,
    /// Most section streams in flight at once.
    pub max_streams: usize,
    /// Most built tiles one selection returns to compact.
    pub compact_per_pass: usize,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning {
            detail_scale: 1.0,
            render_scale: 1.0,
            max_streams: crate::directions::MAX_STREAMS_IN_FLIGHT,
            compact_per_pass: crate::tiles::COMPACT_PER_PASS,
        }
    }
}

/// A named set of values for the settings that trade the picture for
/// load: `low`, `medium`, or `high`. `high` is the defaults.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// Half the detail distance, half the render scale, 30 frames a
    /// second.
    Low,
    /// Three quarters of the detail distance and of the render scale.
    Medium,
    /// The defaults.
    High,
}

impl Preset {
    /// Parses `low`, `medium`, or `high`.
    pub fn parse(name: &str, v: &str) -> Result<Preset, ConfigError> {
        match v.trim() {
            "low" => Ok(Preset::Low),
            "medium" => Ok(Preset::Medium),
            "high" => Ok(Preset::High),
            _ => Err(err(format!("{name}: {v:?} is not low, medium, or high"))),
        }
    }

    /// The preset's detail scale, render scale, and frame rate cap.
    pub fn values(self) -> (f64, f64, u32) {
        match self {
            Preset::Low => (0.5, 0.5, 30),
            Preset::Medium => (0.75, 0.75, crate::config::DEFAULT_MAX_FPS),
            Preset::High => (1.0, 1.0, crate::config::DEFAULT_MAX_FPS),
        }
    }
}

/// The settings file's keys, each `None` when left out.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Settings {
    /// `preset`: [`Preset`].
    pub preset: Option<Preset>,
    /// `maxFps`: the window's frame rate cap; 0 is one frame per display
    /// refresh.
    pub max_fps: Option<u32>,
    /// `width`: render width, pixels.
    pub width: Option<u32>,
    /// `height`: render height, pixels.
    pub height: Option<u32>,
    /// `adapter`: a part of the graphics adapter's name.
    pub adapter: Option<String>,
    /// `workers`: threads that run modules.
    pub workers: Option<u32>,
    /// `computeBudget`: module workers this client may run, 0 for none.
    pub compute_budget: Option<usize>,
    /// `memoryBudget`: the window's memory budget, bytes.
    pub memory_budget: Option<u64>,
    /// `cacheDir`: the local cache directory.
    pub cache_dir: Option<PathBuf>,
    /// `cacheMaxBytes`: the local cache size limit, bytes.
    pub cache_max_bytes: Option<u64>,
    /// `detailScale`: [`Tuning::detail_scale`].
    pub detail_scale: Option<f64>,
    /// `renderScale`: [`Tuning::render_scale`].
    pub render_scale: Option<f64>,
    /// `maxStreams`: [`Tuning::max_streams`].
    pub max_streams: Option<usize>,
    /// `compactPerPass`: [`Tuning::compact_per_pass`].
    pub compact_per_pass: Option<usize>,
}

fn err(msg: impl Into<String>) -> ConfigError {
    ConfigError(msg.into())
}

/// Checks a detail scale given as `name`.
pub fn check_detail_scale(name: &str, x: f64) -> Result<f64, ConfigError> {
    let (lo, hi) = DETAIL_SCALE_LIMITS;
    if x.is_finite() && (lo..=hi).contains(&x) {
        Ok(x)
    } else {
        Err(err(format!("{name}: must be between {lo} and {hi}")))
    }
}

/// Checks a render scale given as `name`.
pub fn check_render_scale(name: &str, x: f64) -> Result<f64, ConfigError> {
    let (lo, hi) = RENDER_SCALE_LIMITS;
    if x.is_finite() && (lo..=hi).contains(&x) {
        Ok(x)
    } else {
        Err(err(format!("{name}: must be between {lo} and {hi}")))
    }
}

/// Checks a count given as `name`: 1 to `most`.
pub fn check_count(name: &str, n: usize, most: usize) -> Result<usize, ConfigError> {
    if (1..=most).contains(&n) {
        Ok(n)
    } else {
        Err(err(format!("{name}: must be between 1 and {most}")))
    }
}

impl Settings {
    /// Parses the text of a settings file and checks every value.
    pub fn parse(text: &str) -> Result<Settings, ConfigError> {
        let s: Settings = serde_json::from_str(text).map_err(|e| err(e.to_string()))?;
        for (name, v) in [
            ("width", s.width),
            ("height", s.height),
            ("workers", s.workers),
        ] {
            if v == Some(0) {
                return Err(err(format!("{name}: must be above zero")));
            }
        }
        if s.memory_budget == Some(0) {
            return Err(err("memoryBudget: must be above zero"));
        }
        if let Some(x) = s.detail_scale {
            check_detail_scale("detailScale", x)?;
        }
        if let Some(x) = s.render_scale {
            check_render_scale("renderScale", x)?;
        }
        if let Some(n) = s.max_streams {
            check_count("maxStreams", n, MAX_STREAMS_LIMIT)?;
        }
        if let Some(n) = s.compact_per_pass {
            check_count("compactPerPass", n, COMPACT_PER_PASS_LIMIT)?;
        }
        Ok(s)
    }

    /// Reads and parses the settings file at `path`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &std::path::Path) -> Result<Settings, ConfigError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| err(format!("--settings {}: {e}", path.display())))?;
        Settings::parse(&text).map_err(|e| err(format!("--settings {}: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_file_sets_nothing() {
        assert_eq!(Settings::parse("{}").unwrap(), Settings::default());
    }

    #[test]
    fn every_key_is_read() {
        let s = Settings::parse(
            r#"{"preset": "low", "maxFps": 0, "width": 800, "height": 600, "adapter": "a",
                "workers": 3, "computeBudget": 0, "memoryBudget": 600000000,
                "cacheDir": "c", "cacheMaxBytes": 5, "detailScale": 0.5,
                "renderScale": 0.75, "maxStreams": 8, "compactPerPass": 32}"#,
        )
        .unwrap();
        assert_eq!(
            s,
            Settings {
                preset: Some(Preset::Low),
                max_fps: Some(0),
                width: Some(800),
                height: Some(600),
                adapter: Some("a".into()),
                workers: Some(3),
                compute_budget: Some(0),
                memory_budget: Some(600_000_000),
                cache_dir: Some(PathBuf::from("c")),
                cache_max_bytes: Some(5),
                detail_scale: Some(0.5),
                render_scale: Some(0.75),
                max_streams: Some(8),
                compact_per_pass: Some(32),
            }
        );
    }

    #[test]
    fn an_unknown_key_is_named() {
        let e = Settings::parse(r#"{"maxFsp": 30}"#).unwrap_err();
        assert!(e.0.contains("maxFsp"), "{e}");
    }

    #[test]
    fn values_out_of_range_are_refused() {
        for text in [
            r#"{"width": 0}"#,
            r#"{"workers": 0}"#,
            r#"{"memoryBudget": 0}"#,
            r#"{"detailScale": 0.1}"#,
            r#"{"detailScale": 3}"#,
            r#"{"renderScale": 0.1}"#,
            r#"{"preset": "ultra"}"#,
            r#"{"renderScale": 1.5}"#,
            r#"{"maxStreams": 0}"#,
            r#"{"maxStreams": 65}"#,
            r#"{"compactPerPass": 0}"#,
            r#"{"maxFps": -1}"#,
            r#"{"maxFps": "fast"}"#,
            "[]",
        ] {
            assert!(Settings::parse(text).is_err(), "{text}");
        }
    }
}
