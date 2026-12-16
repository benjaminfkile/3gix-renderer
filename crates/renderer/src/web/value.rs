//! Values across the web binding (`docs/api.md` section 2): plain JS
//! objects and arrays to and from the [`crate::api`] types, shaped as the
//! contract says. Only conversion and shape checks live here; every rule
//! about the values themselves (known frames, unit quaternions, limits) is
//! [`crate::api::Api`]'s.

use crate::api::{Exposure, FlightInput, FrameInfo, Hit, HitKind, Layer, Pose, Projected};
use crate::api::{Kind, LayerKind, MeshMode, SheetTop, Stats, Surface, SurfaceHeight, Time};
use js_sys::{Array, Object, Reflect};
use wasm_bindgen::prelude::*;

/// The first integer JS numbers cannot all hold: 2^53. A frame id at or
/// above it is an error in both directions.
pub const MAX_SAFE_ID: f64 = 9_007_199_254_740_992.0;

/// A JS `Error` with `message`, as every method of the binding throws.
pub fn js_error(message: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}

fn get(value: &JsValue, key: &str) -> Result<JsValue, JsValue> {
    if !value.is_object() {
        return Err(js_error(format!("expected an object with {key}")));
    }
    Reflect::get(value, &JsValue::from_str(key))
}

fn set(object: &Object, key: &str, value: impl Into<JsValue>) {
    // Setting a plain property on a fresh object cannot fail.
    let _ = Reflect::set(object, &JsValue::from_str(key), &value.into());
}

/// A JS number as `f64`; `what` names it in the error.
pub fn number(value: &JsValue, what: &str) -> Result<f64, JsValue> {
    value
        .as_f64()
        .ok_or_else(|| js_error(format!("{what} is not a number")))
}

/// A frame id from a JS number: a whole number from 0 to below 2^53.
pub fn frame_id(value: &JsValue) -> Result<u64, JsValue> {
    let v = number(value, "the frame id")?;
    if !(v.is_finite() && v >= 0.0 && v.fract() == 0.0) {
        return Err(js_error(format!("frame id {v} is not a whole number")));
    }
    if v >= MAX_SAFE_ID {
        return Err(js_error(format!("frame id {v} is at or above 2^53")));
    }
    Ok(v as u64)
}

/// A frame id as a JS number; an error at or above 2^53.
pub fn id_to_js(id: u64) -> Result<JsValue, JsValue> {
    if id as f64 >= MAX_SAFE_ID {
        return Err(js_error(format!("frame id {id} is at or above 2^53")));
    }
    Ok(JsValue::from_f64(id as f64))
}

/// A JS array of `N` numbers.
pub fn numbers<const N: usize>(value: &JsValue, what: &str) -> Result<[f64; N], JsValue> {
    if !Array::is_array(value) {
        return Err(js_error(format!("{what} is not an array of {N} numbers")));
    }
    let a = Array::from(value);
    if a.length() as usize != N {
        return Err(js_error(format!("{what} is not an array of {N} numbers")));
    }
    let mut out = [0.0; N];
    for (i, v) in out.iter_mut().enumerate() {
        *v = number(&a.get(i as u32), what)?;
    }
    Ok(out)
}

fn array(values: &[f64]) -> Array {
    values.iter().map(|&v| JsValue::from_f64(v)).collect()
}

/// A pose from `{ frameId, position, orientation, speed }`.
pub fn pose(value: &JsValue) -> Result<Pose, JsValue> {
    Ok(Pose {
        frame_id: frame_id(&get(value, "frameId")?)?,
        position: numbers(&get(value, "position")?, "position")?,
        orientation: numbers(&get(value, "orientation")?, "orientation")?,
        speed: number(&get(value, "speed")?, "speed")?,
    })
}

/// A pose as `{ frameId, position, orientation, speed }`.
pub fn pose_to_js(p: &Pose) -> Result<JsValue, JsValue> {
    let o = Object::new();
    set(&o, "frameId", id_to_js(p.frame_id)?);
    set(&o, "position", array(&p.position));
    set(&o, "orientation", array(&p.orientation));
    set(&o, "speed", p.speed);
    Ok(o.into())
}

/// A flight input from `{ move, look, boost }`, or `None` for null or
/// undefined.
pub fn flight_input(value: &JsValue) -> Result<Option<FlightInput>, JsValue> {
    if value.is_null() || value.is_undefined() {
        return Ok(None);
    }
    Ok(Some(FlightInput {
        r#move: numbers(&get(value, "move")?, "move")?,
        look: numbers(&get(value, "look")?, "look")?,
        boost: get(value, "boost")?.is_truthy(),
    }))
}

/// The `ride` of `setCamera`'s options `{ ride }`: false for null,
/// undefined, or a missing field.
pub fn ride(options: &JsValue) -> Result<bool, JsValue> {
    if options.is_null() || options.is_undefined() {
        return Ok(false);
    }
    Ok(get(options, "ride")?.is_truthy())
}

/// The clearance of `setSurfaceClearance(meters, { hold, solidSheets })`:
/// `None` for a null or undefined `meters`; `hold` and `solidSheets`
/// false for null, undefined, or a missing field.
pub fn surface_clearance(
    meters: &JsValue,
    options: &JsValue,
) -> Result<Option<crate::api::SurfaceClearance>, JsValue> {
    if meters.is_null() || meters.is_undefined() {
        return Ok(None);
    }
    let Some(meters) = meters.as_f64() else {
        return Err(JsValue::from_str("the clearance is not a number"));
    };
    let given = !(options.is_null() || options.is_undefined());
    Ok(Some(crate::api::SurfaceClearance {
        meters,
        hold: given && get(options, "hold")?.is_truthy(),
        solid_sheets: given && get(options, "solidSheets")?.is_truthy(),
    }))
}

/// An exposure from `{ mode: "auto", biasStops }` or `{ mode: "fixed",
/// stops }`.
pub fn exposure(value: &JsValue) -> Result<Exposure, JsValue> {
    match get(value, "mode")?.as_string().as_deref() {
        Some("auto") => Ok(Exposure::Auto {
            bias_stops: number(&get(value, "biasStops")?, "biasStops")?,
        }),
        Some("fixed") => Ok(Exposure::Fixed {
            stops: number(&get(value, "stops")?, "stops")?,
        }),
        _ => Err(js_error("the exposure mode is not \"auto\" or \"fixed\"")),
    }
}

/// A mesh mode from `"surfaces"`, `"vertices"`, or `"edges"`.
pub fn mesh_mode(value: &str) -> Result<MeshMode, JsValue> {
    crate::options::parse_mesh_mode("meshMode", value).map_err(js_error)
}

/// A transform kind from `"point"` or `"direction"`.
pub fn kind(value: &str) -> Result<Kind, JsValue> {
    match value {
        "point" => Ok(Kind::Point),
        "direction" => Ok(Kind::Direction),
        _ => Err(js_error(format!(
            "kind {value:?} is not \"point\" or \"direction\""
        ))),
    }
}

/// A UTC instant, milliseconds, from a JS number: finite, rounded to
/// the millisecond.
pub fn utc_ms(value: f64) -> Result<i64, JsValue> {
    if !value.is_finite() || value.abs() >= MAX_SAFE_ID {
        return Err(js_error("the time is not a finite number of milliseconds"));
    }
    Ok(value.round() as i64)
}

/// A count from a JS number: a whole number from 0 below 2^32.
pub fn count(value: f64, what: &str) -> Result<u32, JsValue> {
    if !(value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < 4_294_967_296.0) {
        return Err(js_error(format!("{what} {value} is not a whole number")));
    }
    Ok(value as u32)
}

/// The time as `{ utcMs, originUtcMs, nowUtcMs, timeScale }`.
pub fn time_to_js(t: &Time) -> JsValue {
    let o = Object::new();
    set(&o, "utcMs", t.utc_ms as f64);
    set(&o, "originUtcMs", t.origin_utc_ms as f64);
    set(&o, "nowUtcMs", t.now_utc_ms as f64);
    set(&o, "timeScale", t.time_scale);
    o.into()
}

/// A frame as `{ id, parentId, mass, angularVelocity, hasSurface, surface }`.
pub fn frame_to_js(f: &FrameInfo) -> Result<JsValue, JsValue> {
    let o = Object::new();
    set(&o, "id", id_to_js(f.id)?);
    set(
        &o,
        "parentId",
        f.parent_id
            .map(id_to_js)
            .transpose()?
            .unwrap_or(JsValue::NULL),
    );
    set(&o, "mass", f.mass);
    set(&o, "angularVelocity", array(&f.angular_velocity));
    set(&o, "hasSurface", f.has_surface);
    let surface = f.surface.as_ref().map_or(JsValue::NULL, surface_to_js);
    set(&o, "surface", surface);
    Ok(o.into())
}

/// A frame's surface shape as `{ radiusXy, radiusZ, heightFloor }`.
pub fn surface_to_js(s: &Surface) -> JsValue {
    let o = Object::new();
    set(&o, "radiusXy", s.radius_xy);
    set(&o, "radiusZ", s.radius_z);
    set(&o, "heightFloor", s.height_floor);
    o.into()
}

/// A layer as `{ id, overlay, exclusive, kind, target, shown }`, `kind`
/// `"plain"`, `"overlay"`, or `"sheet"` and `target` an overlay's sheet
/// layer id or null.
pub fn layer_to_js(l: &Layer) -> JsValue {
    let o = Object::new();
    set(&o, "id", l.id.as_str());
    set(&o, "overlay", l.overlay);
    set(&o, "exclusive", l.exclusive);
    set(&o, "kind", l.kind.name());
    let target = l.target.as_deref().map_or(JsValue::NULL, JsValue::from_str);
    set(&o, "target", target);
    set(&o, "shown", l.shown);
    o.into()
}

/// A sheet top as `{ height, thickness, state, level, finer }`, `state`
/// `"solid"` or `"fluid"`, or null.
pub fn sheet_top_to_js(t: Option<SheetTop>) -> JsValue {
    let Some(t) = t else {
        return JsValue::NULL;
    };
    let o = Object::new();
    set(&o, "height", t.height);
    set(&o, "thickness", t.thickness);
    let state = match t.state {
        gx_core::sheet::State::Solid => "solid",
        gx_core::sheet::State::Fluid => "fluid",
    };
    set(&o, "state", state);
    set(&o, "level", t.level);
    set(&o, "finer", t.finer);
    o.into()
}

/// A surface height as `{ height, level, finer }`, or null.
pub fn surface_height_to_js(h: Option<SurfaceHeight>) -> JsValue {
    let Some(h) = h else {
        return JsValue::NULL;
    };
    let o = Object::new();
    set(&o, "height", h.height);
    set(&o, "level", h.level);
    set(&o, "finer", h.finer);
    o.into()
}

/// A raycast hit as `{ frameId, position, distance, kind }`, with
/// `layer` beside them for a sheet, or null.
pub fn hit_to_js(h: Option<Hit>) -> Result<JsValue, JsValue> {
    let Some(h) = h else {
        return Ok(JsValue::NULL);
    };
    let o = Object::new();
    set(&o, "frameId", id_to_js(h.frame_id)?);
    set(&o, "position", array(&h.position));
    set(&o, "distance", h.distance);
    let kind = match h.kind {
        HitKind::Surface => "surface",
        HitKind::Cells => "cells",
        HitKind::Sheet => "sheet",
    };
    set(&o, "kind", kind);
    if let Some(layer) = &h.layer {
        set(&o, "layer", layer.as_str());
    }
    Ok(o.into())
}

/// A projected point as `{ x, y, depth }`, or null; `scale` divides the
/// pixels (physical to CSS).
pub fn projected_to_js(p: Option<Projected>, scale: f64) -> JsValue {
    let Some(p) = p else {
        return JsValue::NULL;
    };
    let o = Object::new();
    set(&o, "x", p.x / scale);
    set(&o, "y", p.y / scale);
    set(&o, "depth", p.depth);
    o.into()
}

/// The stats as `{ fps, tilesDrawn, triangles, cellsDrawn, streaming,
/// computing, uploading, fromStorage, correctionsApplied, readsFailed,
/// checkTasksReceived, checksReported, checksMatched, checksDisputed,
/// checksFailed }`.
pub fn stats_to_js(s: &Stats) -> JsValue {
    let o = Object::new();
    set(&o, "fps", s.fps);
    set(&o, "tilesDrawn", s.tiles_drawn as f64);
    set(&o, "triangles", s.triangles as f64);
    set(&o, "cellsDrawn", s.cells_drawn as f64);
    set(&o, "streaming", s.streaming as f64);
    set(&o, "computing", s.computing as f64);
    set(&o, "uploading", s.uploading as f64);
    set(&o, "fromStorage", s.from_storage as f64);
    set(&o, "correctionsApplied", s.corrections_applied as f64);
    set(&o, "readsFailed", s.reads_failed as f64);
    set(&o, "checkTasksReceived", s.check_tasks_received as f64);
    set(&o, "checksReported", s.checks_reported as f64);
    set(&o, "checksMatched", s.checks_matched as f64);
    set(&o, "checksDisputed", s.checks_disputed as f64);
    set(&o, "checksFailed", s.checks_failed as f64);
    o.into()
}

/// Checks a pose's shape and frame id as `setCamera` converts it, and
/// returns it as the binding would hand it back. Exported so the
/// conversions can be checked under Node, without a GPU or a hub.
#[wasm_bindgen(js_name = checkPose)]
pub fn check_pose(value: JsValue) -> Result<JsValue, JsValue> {
    pose_to_js(&pose(&value)?)
}

/// A surface shape of radii `radius_xy` and `radius_z` and floor
/// `height_floor`, meters, as `frames()` hands it out. Exported for the
/// Node checks.
#[wasm_bindgen(js_name = checkSurface)]
pub fn check_surface(radius_xy: f64, radius_z: f64, height_floor: f64) -> JsValue {
    surface_to_js(&Surface {
        radius_xy,
        radius_z,
        height_floor,
    })
}

/// A layer of `kind` (`"plain"`, `"overlay"`, or `"sheet"`) with
/// `target`, as `layers()` hands it out. Exported for the Node checks.
#[wasm_bindgen(js_name = checkLayer)]
pub fn check_layer(id: &str, kind: &str, target: Option<String>) -> Result<JsValue, JsValue> {
    let kind = match kind {
        "plain" => LayerKind::Plain,
        "overlay" => LayerKind::Overlay,
        "sheet" => LayerKind::Sheet,
        other => return Err(js_sys::Error::new(&format!("no layer kind {other:?}")).into()),
    };
    Ok(layer_to_js(&Layer {
        id: id.to_string(),
        overlay: kind == LayerKind::Overlay,
        exclusive: false,
        kind,
        target,
        shown: true,
    }))
}

/// A sheet top, as `sheetTop` hands it out, of a solid sheet when `solid`.
/// Exported for the Node checks.
#[wasm_bindgen(js_name = checkSheetTop)]
pub fn check_sheet_top(
    height: f64,
    thickness: f64,
    solid: bool,
    level: u8,
    finer: bool,
) -> JsValue {
    let state = if solid {
        gx_core::sheet::State::Solid
    } else {
        gx_core::sheet::State::Fluid
    };
    sheet_top_to_js(Some(SheetTop {
        height,
        thickness,
        state,
        level,
        finer,
    }))
}

/// A `raycast` hit on the sheet layer `layer`, as `raycast` hands it
/// out. Exported for the Node checks.
#[wasm_bindgen(js_name = checkSheetHit)]
pub fn check_sheet_hit(frame_id: f64, layer: &str) -> Result<JsValue, JsValue> {
    hit_to_js(Some(Hit {
        frame_id: frame_id as u64,
        position: [1.0, 2.0, 3.0],
        distance: 4.0,
        kind: HitKind::Sheet,
        layer: Some(layer.to_string()),
    }))
}

/// Checks a frame id as every method taking one converts it: a whole
/// number from 0 to below 2^53. Exported for the Node checks.
#[wasm_bindgen(js_name = checkFrameId)]
pub fn check_frame_id(value: JsValue) -> Result<f64, JsValue> {
    frame_id(&value).map(|id| id as f64)
}
