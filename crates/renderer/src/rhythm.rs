//! Rhythms: a sheet's top moving at the time the view shows
//! (`rendering.md` section 7 item 12 and section 4, `matter-format.md`
//! 13.4).
//!
//! A sheet layer's time is its span time at the moment the view shows
//! ([`span_seconds`], `client-compute.md` 2.3): counted from the Unix
//! epoch when the layer's `usesOrigin` is false, from the origin when
//! true. The moment is the universe time the frame is seen at (its light
//! time, [`crate::seen`]), so a view of the past or a stopped clock moves
//! the tops with it.
//!
//! Each tick, every drawn sheet mesh with rhythms ([`SheetRhythms`])
//! gets its offset grids ([`RhythmGrids`]): `gx_core::sheet::rhythm_phases`
//! once per distinct rate list and time, then `rhythm_grid` and
//! `parent_rhythm_grid` (81 and 25 values). [`Rhythms::evaluate`] keeps
//! the last grids of every mesh and hands the same ones back while the
//! time has not changed, so a stopped clock costs a lookup and draws
//! nothing new, and while the rhythms cannot have moved the top by more
//! than [`LAG_PX`] at the tile's nearest distance since they were worked
//! out ([`speed`]), so far tiles cost a lookup most ticks. A mesh
//! without rhythms costs nothing.
//!
//! The vertex stage (`vs_sheet` in `shaders/surface.wgsl`) adds the
//! bilinear offset of the own grid at the vertex's `(i, j)` along the
//! reference ellipsoid's normal to the top, and the parent grid's to the
//! morph target ([`displaced`] is its mirror on the CPU, used by the
//! tests): a tile still meets a coarser neighbor, whose own grid is this
//! tile's parent grid along their shared edge.
//!
//! Redraw (section 4): [`largest_change`] bounds how far a rhythm moved
//! any vertex of a tile between two drawn moments; seen from the tile's
//! nearest distance it needs a new frame at a quarter pixel
//! ([`crate::redraw`]).

use crate::sheet_mesh::SheetMesh;
use crate::tiles::TileDrawInfo;
use gx_core::key::SurfaceKey;
use gx_core::sheet::{
    self, SheetTile, PARENT_RHYTHM_COUNT, PARENT_RHYTHM_SIDE, PARENT_RHYTHM_STEP, RHYTHM_COUNT,
    RHYTHM_SIDE, RHYTHM_STEP,
};
use gx_core::surface::TILE_VERTICES;
use std::collections::HashMap;
use std::sync::Arc;

/// A sheet mesh's rhythms: the tile's rates and its own and parent
/// rhythm terms, held as a sheet tile with no other channel, so the core
/// library's evaluation reads it as it reads a decoded tile.
pub type SheetRhythms = SheetTile;

/// The rhythms of `t` alone ([`SheetRhythms`]), or `None` when it has
/// none.
pub fn rhythms_of(t: &SheetTile) -> Option<Arc<SheetRhythms>> {
    if t.rhythm_rates.is_empty() {
        return None;
    }
    Some(Arc::new(SheetTile {
        key: t.key,
        state: t.state,
        density: t.density,
        refractive_index: t.refractive_index,
        rhythm_rates: t.rhythm_rates.clone(),
        top: Vec::new(),
        parent_top: Vec::new(),
        presence: Vec::new(),
        parent_presence: Vec::new(),
        albedo: Vec::new(),
        clarity: Vec::new(),
        roughness: Vec::new(),
        temperature: Vec::new(),
        rhythm_terms: t.rhythm_terms.clone(),
        parent_rhythm_terms: t.parent_rhythm_terms.clone(),
    }))
}

/// The most the rhythms of `t` can add to its top anywhere in the tile,
/// own or the parent's, meters, at any time: for each rhythm the
/// magnitude `sqrt(a^2 + b^2)` of its two coefficients (the largest value
/// of `a cos x + b sin x`), summed over the rhythms, the largest over the
/// stored points of the tile's rhythm grid and the parent's
/// (`matter-format.md` 13.4). Bilinear interpolation between stored
/// points never exceeds them, so no vertex moves farther. Zero without
/// rhythms.
pub fn largest_offset(t: &SheetTile) -> f64 {
    fn largest(terms: &[sheet::RhythmTerms]) -> f64 {
        let n = terms.first().map_or(0, |r| r.cos.len());
        (0..n)
            .map(|p| {
                (terms.iter())
                    .map(|r| {
                        let (a, b) = (f64::from(r.cos[p]), f64::from(r.sin[p]));
                        (a * a + b * b).sqrt()
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }
    largest(&t.rhythm_terms).max(largest(&t.parent_rhythm_terms))
}

/// A layer's span time, seconds, at universe time `universe_seconds`
/// (seconds since the origin) for a space whose origin is
/// `origin_utc_ms` (`matter-format.md` 13.4, `client-compute.md` 2.3):
/// `(tUtcMs - spanStartUtcMs) / 1000`, the span starting at the Unix
/// epoch when `uses_origin` is false and at the origin when true.
pub fn span_seconds(uses_origin: bool, origin_utc_ms: i64, universe_seconds: f64) -> f64 {
    if uses_origin {
        universe_seconds
    } else {
        origin_utc_ms as f64 / 1000.0 + universe_seconds
    }
}

/// The offsets of a sheet's top at one moment, meters
/// (`gx_core::sheet::rhythm_grid` and `parent_rhythm_grid`).
#[derive(Clone, Debug, PartialEq)]
pub struct RhythmGrids {
    /// The span time the grids are for, seconds.
    pub t: f64,
    /// At the tile's vertices `(8p, 8q)`, row major, `q` outer.
    pub own: [f32; RHYTHM_COUNT],
    /// The parent's, at the tile's vertices `(16p, 16q)`.
    pub parent: [f32; PARENT_RHYTHM_COUNT],
}

impl RhythmGrids {
    /// The grids of `r` at span time `t` for the `phases` of its rates.
    fn new(r: &SheetRhythms, t: f64, phases: &[(f64, f64)]) -> RhythmGrids {
        RhythmGrids {
            t,
            own: sheet::rhythm_grid(r, phases),
            parent: sheet::parent_rhythm_grid(r, phases),
        }
    }
}

/// The largest change of any offset between `a` and `b`, meters: every
/// vertex, own or the parent's, is a bilinear mean of stored values, so
/// none moved farther than this (`rendering.md` section 4).
pub fn largest_change(a: &RhythmGrids, b: &RhythmGrids) -> f64 {
    let own = a.own.iter().zip(&b.own);
    let parent = a.parent.iter().zip(&b.parent);
    own.chain(parent)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

/// Bilinear interpolation of a grid stored every `step` vertices, `side`
/// values per side, at vertex `(i, j)`: the vertex stage's rule, in
/// `f32` as it is there.
fn bilinear(grid: &[f32], side: usize, step: usize, i: usize, j: usize) -> f32 {
    let last = side - 2;
    let (p, q) = ((i / step).min(last), (j / step).min(last));
    let s = step as f32;
    let (fx, fy) = ((i - p * step) as f32 / s, (j - q * step) as f32 / s);
    let n = p + side * q;
    let (g00, g10, g01, g11) = (grid[n], grid[n + 1], grid[n + side], grid[n + side + 1]);
    let row0 = (1.0 - fx) * g00 + fx * g10;
    let row1 = (1.0 - fx) * g01 + fx * g11;
    (1.0 - fy) * row0 + fy * row1
}

/// The own and parent offsets at vertex `v` of a tile's grid (row major,
/// `j` outer), meters.
pub fn offsets_at(g: &RhythmGrids, v: usize) -> (f32, f32) {
    let (i, j) = (v % TILE_VERTICES, v / TILE_VERTICES);
    (
        bilinear(&g.own, RHYTHM_SIDE, RHYTHM_STEP, i, j),
        bilinear(&g.parent, PARENT_RHYTHM_SIDE, PARENT_RHYTHM_STEP, i, j),
    )
}

/// How far what is below vertex `v` of sheet mesh `n` of `tile` has
/// moved with the sheet the mesh lies on
/// ([`SheetMesh::rides_on`]), own and the parent's, meters: that sheet's
/// offsets there times the vertex's share ([`SheetMesh::rides_at`]), as
/// the vertex stage takes them from the thickness. Zero when the mesh
/// lies on no moving sheet.
pub fn below_offsets_at(tile: &TileDrawInfo, n: usize, v: usize) -> (f32, f32) {
    let m = &tile.geometry.sheets[n];
    let grids = (m.rides_on).and_then(|r| tile.rhythms.get(r).and_then(Option::as_ref));
    match grids {
        Some(g) => {
            let (own, parent) = offsets_at(g, v);
            let [a, b] = m.rides_at(v);
            (a * own, b * parent)
        }
        None => (0.0, 0.0),
    }
}

/// The unit normal of the reference ellipsoid `(a, c)` through the level
/// surfaces at the frame point `p`: the direction the vertex stage moves
/// a top along.
pub fn up(p: [f64; 3], a: f64, c: f64) -> [f64; 3] {
    let g = [p[0] / a / a, p[1] / a / a, p[2] / c / c];
    let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    g.map(|x| x / n)
}

/// The position and morph target of vertex `v` of `m`, frame coordinates,
/// moved by `g` as the vertex stage moves them (module docs).
pub fn displaced(m: &SheetMesh, g: &RhythmGrids, v: usize, a: f64, c: f64) -> [[f64; 3]; 2] {
    let (own, parent) = offsets_at(g, v);
    let (p, q) = (m.positions[v], m.targets[v]);
    let (up_p, up_q) = (up(p, a, c), up(q, a, c));
    [
        core::array::from_fn(|k| p[k] + f64::from(own) * up_p[k]),
        core::array::from_fn(|k| q[k] + f64::from(parent) * up_q[k]),
    ]
}

/// The grids of the drawn sheet meshes, kept from tick to tick
/// (module docs).
#[derive(Default)]
pub struct Rhythms {
    /// The last grids of each mesh, by tile and sheet layer, with the
    /// tick that last drew it. Never iterated into output.
    last: HashMap<(SurfaceKey, usize), Kept>,
    /// Counts the calls of [`Rhythms::evaluate`].
    tick: u64,
}

impl Rhythms {
    /// An empty store.
    pub fn new() -> Rhythms {
        Rhythms::default()
    }

    /// Whether any mesh's grids are kept (from the last
    /// [`Rhythms::evaluate`]).
    pub fn holds_any(&self) -> bool {
        !self.last.is_empty()
    }

    /// Fills [`TileDrawInfo::rhythms`] of every tile of `tiles` that has
    /// a sheet mesh with rhythms, one entry per sheet mesh, `time(frame,
    /// layer)` giving the layer's span time for the frame. A mesh's grids
    /// are worked out again only when its rhythms could have moved its
    /// top by more than `lag(n)` meters, `n` the tile's index in `tiles`,
    /// since they were (by
    /// [`speed`]); `lag` 0 works them out whenever the time changed, and
    /// the same grids are kept while it has not. Tiles without rhythms
    /// are not touched. Returns how many grids were worked out.
    pub fn evaluate(
        &mut self,
        tiles: &mut [TileDrawInfo],
        time: &dyn Fn(u64, usize) -> f64,
        lag: &dyn Fn(usize) -> f64,
    ) -> usize {
        self.tick += 1;
        let tick = self.tick;
        // Phases worked out this tick, by rate list and time: few lists,
        // so a list searched in order.
        let mut phases: Vec<Phases> = Vec::new();
        let mut computed = 0;
        let mut any = false;
        for (n, t) in tiles.iter_mut().enumerate() {
            // A mesh that cannot show is not drawn and needs no grids,
            // even with rhythms (its rhythms cannot lift it into view).
            if !(t.geometry.sheets.iter()).any(|m| m.can_show && m.rhythms.is_some()) {
                continue;
            }
            let g = Arc::clone(&t.geometry);
            any = true;
            let key = g.key;
            let lag = lag(n);
            // The meshes of one tile are worked out together: when any
            // of them is due, all are, so two sheets of a tile are never
            // drawn at different moments (one lying on the other keeps
            // its thickness, and which is above the other, exact).
            let mut due = false;
            for m in g.sheets.iter() {
                let Some(r) = m.rhythms.as_ref().filter(|_| m.can_show) else {
                    continue;
                };
                let at = time(key.frame_id, m.layer);
                let entry = self.last.entry((key, m.layer)).or_insert_with(|| Kept {
                    seen: tick,
                    rhythms: Arc::clone(r),
                    speed: speed(r),
                    grids: None,
                });
                entry.seen = tick;
                if !Arc::ptr_eq(&entry.rhythms, r) {
                    entry.rhythms = Arc::clone(r);
                    entry.speed = speed(r);
                    entry.grids = None;
                }
                let fresh = entry.grids.as_ref().is_some_and(|g| {
                    g.t == at || (lag > 0.0 && (at - g.t).abs() * entry.speed <= lag)
                });
                due |= !fresh;
            }
            t.rhythms = (g.sheets.iter())
                .map(|m| {
                    let r = m.rhythms.as_ref().filter(|_| m.can_show)?;
                    let at = time(key.frame_id, m.layer);
                    let entry = self.last.get_mut(&(key, m.layer))?;
                    let same = entry.grids.as_ref().is_some_and(|g| g.t == at);
                    if due && !same {
                        entry.grids = Some(Arc::new(grids_at(&mut phases, r, at)));
                        computed += 1;
                    }
                    entry.grids.clone()
                })
                .collect();
        }
        if any || !self.last.is_empty() {
            self.last.retain(|_, k| k.seen == tick);
        }
        computed
    }
}

/// How far, pixels at a tile's nearest distance, a top may lag the time
/// shown before its grids are worked out again
/// ([`Rhythms::evaluate`]): well under the quarter pixel that needs a
/// new frame (`rendering.md` section 4).
pub const LAG_PX: f64 = 1.0 / 16.0;

/// What [`Rhythms`] keeps of one sheet mesh.
struct Kept {
    /// The tick that last drew it.
    seen: u64,
    /// Its rhythms, to notice a new tile under the same key.
    rhythms: Arc<SheetRhythms>,
    /// [`speed`] of its rhythms.
    speed: f64,
    /// Its last grids.
    grids: Option<Arc<RhythmGrids>>,
}

/// The fastest any vertex of `r`'s top, own or the parent's, can move,
/// meters per second: the largest over the stored vertices of the sum of
/// `w_k (|a_k| + |b_k|)` (bilinear means move no faster than their
/// corners).
pub fn speed(r: &SheetRhythms) -> f64 {
    let fastest = |terms: &[sheet::RhythmTerms], n: usize| {
        (0..n)
            .map(|v| {
                (terms.iter().zip(&r.rhythm_rates))
                    .map(|(t, w)| w.abs() * f64::from(t.cos[v].abs() + t.sin[v].abs()))
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    };
    fastest(&r.rhythm_terms, RHYTHM_COUNT).max(fastest(&r.parent_rhythm_terms, PARENT_RHYTHM_COUNT))
}

/// A rate list, a time's bits, and the phases of the list at that time.
type Phases = (Vec<f64>, u64, [(f64, f64); sheet::MAX_RHYTHMS]);

/// The grids of `r` at `at`, its phases from `phases` or worked out and
/// added there.
fn grids_at(phases: &mut Vec<Phases>, r: &SheetRhythms, at: f64) -> RhythmGrids {
    let rates = r.rhythm_rates.as_slice();
    let bits = at.to_bits();
    let n = match phases
        .iter()
        .position(|(w, t, _)| *t == bits && *w == rates)
    {
        Some(n) => n,
        None => {
            phases.push((rates.to_vec(), bits, sheet::rhythm_phases(rates, at)));
            phases.len() - 1
        }
    };
    RhythmGrids::new(r, at, &phases[n].2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redraw::{rhythm_moved, Need, Redraw};
    use crate::render::gpu::Exposure;
    use crate::render::scene::{MeshMode, Scene, TileDraw};
    use crate::tiles::tests::{sheet_tile, tile, SheetShape, FRAME};
    use crate::tiles::{Anchor, TileGeometry, WHOLE_INDICES};
    use gx_core::sheet::Sheet;
    use std::collections::BTreeSet;

    /// A tile of `level` with one sheet: rising across the tile, with one
    /// slow rhythm when `rhythms` (`crate::tiles::tests::sheet_tile`),
    /// level and still otherwise.
    fn sheet_draw(level: u8, rhythms: bool) -> TileDrawInfo {
        let side = 1u32 << level;
        let key = SurfaceKey::new(FRAME, 4, level, side / 3, side / 5).unwrap();
        let shape = if rhythms {
            SheetShape::Slope(40.0)
        } else {
            SheetShape::Level(40.0)
        };
        let t = sheet_tile(key, shape);
        assert_eq!(t.rhythm_rates.is_empty(), !rhythms);
        let sheets = [(1, Arc::new(Sheet::Tile(Box::new(t))))];
        let base = Arc::new(TileGeometry::under_sheets(&tile(key)));
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }
    }

    #[test]
    fn a_tile_without_rhythms_costs_nothing_per_tick() {
        let mut tiles = vec![sheet_draw(9, false); 64];
        let mut r = Rhythms::new();
        for n in 0..10 {
            let asked = std::cell::Cell::new(0);
            let made = r.evaluate(
                &mut tiles,
                &|_, _| {
                    asked.set(asked.get() + 1);
                    f64::from(n)
                },
                &|_| 0.0,
            );
            assert_eq!((made, asked.get()), (0, 0));
            assert!(tiles.iter().all(|t| t.rhythms.is_empty()));
        }
    }

    /// Two sheets of one tile are worked out at the same moment: when
    /// either is due, both are, though one moves much slower.
    #[test]
    fn the_sheets_of_a_tile_are_worked_out_together() {
        let key = SurfaceKey::new(FRAME, 4, 9, 170, 102).unwrap();
        let fast = sheet_tile(key, SheetShape::Slope(40.0));
        let mut slow = sheet_tile(key, SheetShape::Slope(60.0));
        for w in slow.rhythm_rates.iter_mut() {
            *w /= 1000.0;
        }
        assert!(speed(&slow) < speed(&fast) / 100.0);
        let sheets = [
            (1, Arc::new(Sheet::Tile(Box::new(fast)))),
            (2, Arc::new(Sheet::Tile(Box::new(slow)))),
        ];
        let base = Arc::new(TileGeometry::under_sheets(&tile(key)));
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        let fastest = geometry
            .sheets
            .iter()
            .map(|m| speed(m.rhythms.as_ref().unwrap()))
            .fold(0.0, f64::max);
        let mut tiles = vec![TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }];
        let mut r = Rhythms::new();
        let lag = 1.0;
        let times = |tiles: &[TileDrawInfo]| -> Vec<f64> {
            (tiles[0].rhythms.iter())
                .map(|g| g.as_ref().unwrap().t)
                .collect()
        };
        assert_eq!(r.evaluate(&mut tiles, &|_, _| 100.0, &|_| lag), 2);
        assert_eq!(times(&tiles), [100.0, 100.0]);
        // Within the lag of both: kept.
        let soon = 100.0 + 0.5 * lag / fastest;
        assert_eq!(r.evaluate(&mut tiles, &|_, _| soon, &|_| lag), 0);
        assert_eq!(times(&tiles), [100.0, 100.0]);
        // Past the fast one's lag, far within the slow one's: both anew.
        let later = 100.0 + 2.0 * lag / fastest;
        assert_eq!(r.evaluate(&mut tiles, &|_, _| later, &|_| lag), 2);
        assert_eq!(times(&tiles), [later, later]);
    }

    #[test]
    fn a_stopped_clock_reuses_the_grids() {
        let mut tiles = vec![sheet_draw(9, true)];
        let mut r = Rhythms::new();
        assert_eq!(r.evaluate(&mut tiles, &|_, _| 50.0, &|_| 0.0), 1);
        let first = Arc::clone(tiles[0].rhythms[0].as_ref().unwrap());
        assert_eq!(r.evaluate(&mut tiles, &|_, _| 50.0, &|_| 0.0), 0);
        assert!(Arc::ptr_eq(&first, tiles[0].rhythms[0].as_ref().unwrap()));
        // A view of the past moves the top back.
        assert_eq!(r.evaluate(&mut tiles, &|_, _| -900.0, &|_| 0.0), 1);
        let past = tiles[0].rhythms[0].as_ref().unwrap();
        assert!(largest_change(&first, past) > 0.0);
    }

    #[test]
    fn the_redraw_rule_fires_at_a_quarter_pixel_and_not_below() {
        let mut a = vec![sheet_draw(9, true)];
        let mut b = a.clone();
        Rhythms::new().evaluate(&mut a, &|_, _| 10.0, &|_| 0.0);
        Rhythms::new().evaluate(&mut b, &|_, _| 12.5, &|_| 0.0);
        let change = largest_change(
            a[0].rhythms[0].as_ref().unwrap(),
            b[0].rhythms[0].as_ref().unwrap(),
        );
        assert!(change > 0.0);
        let focal = 1500.0;
        // A quarter pixel at this distance.
        let d = change * focal / crate::redraw::MOVE_PX;
        assert!(rhythm_moved(&a[0], &b[0], d * 0.999, focal));
        assert!(!rhythm_moved(&a[0], &b[0], d * 1.001, focal));
        assert!(!rhythm_moved(&a[0], &a[0], 1.0, focal));
    }

    /// Where the sheet's top meets the base along row `j` of `t`, in
    /// vertices from `i = 0`, nearest to `near`: the top and the base as
    /// drawn (the top moved by `g`), compared along the normal.
    fn edge_on_base(t: &TileDrawInfo, g: &RhythmGrids, j: usize, near: f64) -> f64 {
        let geo = &t.geometry;
        let (a, c) = (geo.shape.radius_xy, geo.shape.radius_z);
        let m = &geo.sheets[0];
        let above = |i: usize| {
            let v = i + TILE_VERTICES * j;
            let base = geo.positions[v];
            let [top, _] = displaced(m, g, v, a, c);
            let n = up(base, a, c);
            (0..3).map(|k| (top[k] - base[k]) * n[k]).sum::<f64>()
        };
        (0..TILE_VERTICES - 1)
            .filter_map(|i| {
                let (d0, d1) = (above(i), above(i + 1));
                ((d0 <= 0.0) != (d1 <= 0.0)).then(|| i as f64 + d0 / (d0 - d1))
            })
            .min_by(|x, y| (x - near).abs().total_cmp(&(y - near).abs()))
            .expect("the top meets the base on the row")
    }

    #[test]
    fn a_level_sheet_over_a_sloping_base_moves_its_edge_by_the_offsets() {
        // A level top at the base's height in the middle of the tile, with
        // one rhythm; half a period apart its offset goes from +a to -a.
        let level = 9;
        let side = 1u32 << level;
        let key = SurfaceKey::new(FRAME, 4, level, side / 3, side / 5).unwrap();
        let base = Arc::new(TileGeometry::under_sheets(&tile(key)));
        let (j, mid) = (32usize, 32usize);
        let h = |i: usize| f64::from(base.heights[i + TILE_VERTICES * j]);
        let slope = (h(mid + 1) - h(mid - 1)) / 2.0;
        assert!(
            slope.abs() > 0.05,
            "the base slopes along the row: {slope} m a vertex"
        );
        let mut st = sheet_tile(key, SheetShape::Level(h(mid) as f32));
        let (amplitude, rate) = (0.25f32, 0.0031);
        st.rhythm_rates = vec![rate];
        let terms = |n| sheet::RhythmTerms {
            cos: vec![amplitude; n],
            sin: vec![0.0; n],
        };
        st.rhythm_terms = vec![terms(RHYTHM_COUNT)];
        st.parent_rhythm_terms = vec![terms(PARENT_RHYTHM_COUNT)];
        let sheets = [(1, Arc::new(gx_core::sheet::Sheet::Tile(Box::new(st))))];
        let geometry = crate::sheet_mesh::with_sheets(base, &sheets, &[], &BTreeSet::new());
        let mut tiles = vec![TileDrawInfo {
            anchor: Anchor {
                position: geometry.positions[0],
                generation: 0,
            },
            geometry,
            morph: [f32::INFINITY; 2],
            indices: WHOLE_INDICES,
            rhythms: Vec::new(),
            agitation: None,
        }];
        let half_period = std::f64::consts::PI / rate;
        let mut r = Rhythms::new();
        let mut edges = Vec::new();
        for t in [4.0 * half_period, 5.0 * half_period] {
            r.evaluate(&mut tiles, &|_, _| t, &|_| 0.0);
            let g = tiles[0].rhythms[0].as_ref().unwrap();
            let (own, _) = offsets_at(g, mid + TILE_VERTICES * j);
            assert!((own.abs() - amplitude).abs() < 1e-4, "offset {own}");
            edges.push((edge_on_base(&tiles[0], g, j, mid as f64), f64::from(own)));
        }
        let ((x0, o0), (x1, o1)) = (edges[0], edges[1]);
        // The top fell by 2a: on a base rising by `slope` a vertex, the
        // edge moves by 2a / slope vertices, down the slope.
        let expected = (o1 - o0) / slope;
        assert!(expected.abs() > 1.0, "a visible move: {expected} vertices");
        assert!(
            ((x1 - x0) - expected).abs() < 0.1 * expected.abs(),
            "edge moved {} vertices, the offsets say {expected}",
            x1 - x0
        );
    }

    #[test]
    fn a_still_view_of_slow_rhythms_rests_between_frames() {
        // A tile 2 km away whose sheet moves a few millimeters a second:
        // ticking ten times a second for an hour of universe time, the
        // view draws only when a quarter pixel has built up.
        let tile = sheet_draw(14, true);
        let mut r = Rhythms::new();
        let mut redraw = Redraw::new();
        let exposure = Exposure {
            bias_stops: 0.0,
            fixed_stops: Some(0.0),
            adapt_seconds: None,
        };
        let focal = 1000.0;
        let (mut draws, mut ticks) = (0, 0);
        for n in 0..36_000 {
            let now = f64::from(n) / 10.0;
            let mut tiles = vec![tile.clone()];
            r.evaluate(&mut tiles, &|_, _| 1.0e6 + now, &|_| 0.0);
            let scene = Scene {
                mesh_mode: MeshMode::Surfaces,
                markers: Vec::new(),
                lines: Vec::new(),
                surfaces: Vec::new(),
                tiles: tiles
                    .into_iter()
                    .map(|t| TileDraw {
                        tile: t,
                        offset: [0.0, 0.0, -2000.0],
                        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        weight: 1.0,
                        lights: [[0.0; 3]; crate::light::MAX_LIGHTS],
                    })
                    .collect(),
                volumes: Vec::new(),
                sprites: Vec::new(),
                lights: Vec::new(),
                view_rotation: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                near: 1.0,
                fov_y: 1.0,
                inside: None,
                light_shares: Default::default(),
                shade: Default::default(),
                gas: Vec::new(),
            };
            let need = redraw.decide(&scene, "", &exposure, now, focal, false);
            ticks += 1;
            if need.draw() {
                draws += 1;
                redraw.drawn(scene, String::new(), exposure, now, need);
            } else {
                assert_eq!(need, Need::None);
            }
        }
        // The first frame, and some for the movement, far apart.
        println!("still view: {draws} frames over {ticks} ticks");
        assert!(draws > 1, "the rhythm never drew");
        assert!(draws * 100 < ticks, "{draws} frames over {ticks} ticks");
    }

    #[test]
    fn span_time_counts_from_the_epoch_or_the_origin() {
        assert_eq!(span_seconds(true, 5_000, 12.5), 12.5);
        assert_eq!(span_seconds(false, 5_000, 12.5), 17.5);
        // A view of the past: before the moment, the same rule.
        assert_eq!(span_seconds(false, 5_000, -2.0), 3.0);
    }

    #[test]
    fn the_largest_change_bounds_every_vertex() {
        let mut a = RhythmGrids {
            t: 0.0,
            own: [0.0; RHYTHM_COUNT],
            parent: [0.0; PARENT_RHYTHM_COUNT],
        };
        let mut b = a.clone();
        for (n, x) in b.own.iter_mut().enumerate() {
            *x = 0.01 * (n % 7) as f32;
        }
        b.parent[3] = -0.09;
        a.own[40] = 0.02;
        let d = largest_change(&a, &b);
        assert!((d - 0.09).abs() < 1e-6, "{d}");
        for v in 0..gx_core::surface::VERTEX_COUNT {
            let (oa, pa) = offsets_at(&a, v);
            let (ob, pb) = offsets_at(&b, v);
            assert!(f64::from((oa - ob).abs()) <= d + 1e-6);
            assert!(f64::from((pa - pb).abs()) <= d + 1e-6);
        }
    }
}
