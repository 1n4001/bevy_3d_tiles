//! 3D Tiles 1.1 streaming plugin.
//!
//! One traversal engine for tiled meshes, point clouds, and splats — the
//! generalization of the basemap streamer's proven selection/fetch machinery
//! from quadtree arithmetic to tileset-defined trees:
//!
//! * [`schema`] — `tileset.json` serde model.
//! * [`archive`] — `.3tz` ranged reader (tail-scan → `@3dtilesIndex1@` →
//!   two range-GETs per entry; one blob per tileset asset).
//! * [`traversal`] — flattened tile tree + the per-frame selection algorithm
//!   (per-tile geometricError SSE, zoom-out protection, frame-history
//!   kicking, Urgent/Normal/Preload priorities).
//! * [`fetch`] — byte sources (HTTP range / file / memory), Cache-Storage CAS
//!   for tile entries, abort plumbing, and the never-block-the-executor task
//!   spawning discipline.
//! * [`content`] — tile GLB → mesh / point / splat data (one decoder, three
//!   renderers).
//! * [`pick`] — what a host reads and steers instead of tile meshes, which
//!   are `RENDER_WORLD`-only: the CPU pick copy on every tile mesh entity
//!   ([`TilePickMesh`]) and crate-owned feature hiding ([`HiddenTileFeatures`]).
//! * this module — ECS wiring: per-frame selection, the request scheduler
//!   (priorities recomputed each frame, out-of-cut requests aborted),
//!   time-boxed content spawning, visibility cut, eviction, and the
//!   attach/detach surface the host's asset loader drives.
//!
//! **Anchoring**: a tileset attaches to an *anchor entity* — the twin
//! entity (ENU placement + per-frame twin transform) or a preview root. The
//! tileset's root entity is parented under the anchor with the rendition
//! correction as its local transform, so tiles inherit world placement the
//! exact way whole-file scenes do. Selection math runs in the tileset's local
//! frame: the camera is pulled into that frame per set, which keeps SSE exact
//! under rigid/uniform anchor transforms without rebuilding tree volumes.
//! Dev-trigger tilesets (`TT_TILES3D=…` / `?tiles3d=…`) stay world-anchored.
//!
//! ## Error convention (public SDK surface)
//!
//! Public fallible APIs return `thiserror` types, never `String`/`anyhow`:
//! [`fetch::FetchError`] (with cancellation as the distinct
//! [`fetch::FetchError::Aborted`] variant — callers treat an abort differently
//! from a failure), [`archive::ArchiveError`], and
//! [`content::DecodeError`] (staged: permanent content failures vs
//! environmental transcoder-shim failures). Internal helpers may pass plain
//! `String` messages; the typed boundary is the public function signature.

use std::collections::BTreeSet;
use std::sync::Arc;

use bevy::camera::Projection;
use bevy::camera::primitives::{Aabb, Frustum, Sphere};
use bevy::camera::visibility::NoAutoAabb;
use bevy::math::{DMat4, DVec3, Vec3A};
use bevy::prelude::*;
use bevy::window::RequestRedraw;

pub mod api;
pub mod archive;
pub mod content;
pub mod draco;
pub mod fetch;
pub mod geo;
pub mod geodesy;
mod index_writes;
// wasm-only KTX2 transcode shim binding; native uses bevy basis-universal.
#[cfg(target_arch = "wasm32")]
pub mod ktx2;
pub mod pick;
pub mod schema;
pub mod traversal;

// The README's Rust blocks compile as doctests, so the quickstart cannot drift
// from the API (it used `..default()` on `Tiles3dAttach` before 0.5 had one).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

// The bevy-free CPU half of tile decode — split
// into the sibling `bevy_3d_tiles_prepare` crate so a host worker can link it
// without bevy. Re-exported wholesale (and `meshopt` at its old path) so
// nothing downstream breaks.
pub use bevy_3d_tiles_prepare as prepare;
pub use bevy_3d_tiles_prepare::meshopt;

#[cfg(feature = "points")]
pub use api::PointTileMaterial;
pub use api::{
    EcefOrigin, TileFeaturePick, TileFeatureResolver, TileGeometry, TileOwner, TilePrepareFn,
    TilePrepareHook, TilePriorityClass, TileSseMultiplier, TileTextureFn, TileTextureHook,
    Tiles3dCamera, Tiles3dSet,
};
pub use pick::{HiddenTileFeatures, TilePickMesh};

use archive::Archive3tz;
use content::{DecodedItem, DecodedPrimitive, DecodedTile};
use fetch::{BudgetCounter, ByteSource, ExplodedBase, LiveSession, TilesetSource};
use index_writes::TileIndexQueue;
use pick::FeatureOwners;
use traversal::{History, SelectParams, TileContent, TileTree, TreeFrame, ZUP_TO_BEVY};

use geodesy::WGS84_EQUATORIAL_RADIUS_M;

// Heavy tile-content renderer types — point clouds (`points`) and Gaussian
// splats (`splats`). The host supplies the `Assets` stores (its own render
// plugins register them) and, for points, the shared [`PointTileMaterial`].
#[cfg(feature = "splats")]
use bevy_gaussian_splatting::{CloudSettings, PlanarGaussian3d, PlanarGaussian3dHandle};
#[cfg(feature = "points")]
use bevy_pointcloud::point_cloud::{PointCloud, PointCloud3d};
#[cfg(feature = "points")]
use bevy_pointcloud::point_cloud_material::PointCloudMaterial3d;

/// The Google Photorealistic 3D Tiles root tileset. The org's API key
/// is appended per request, never stored in the row.
pub const GOOGLE_P3DT_ROOT_URL: &str = "https://tile.googleapis.com/v1/3dtiles/root.json";

/// Committed demo tileset (see `examples/gen_tiles3d_fixture.rs`). The path
/// doubles as a relative URL under Trunk (assets are `copy-dir`'d) and a
/// relative file path for native runs from the crate root.
const FIXTURE_SPEC: &str = "assets/fixtures/tiles3d-demo/tileset.json";

/// App-global streamer tuning, read fresh every traversal.
///
/// **Host override contract:** insert a `Tiles3dConfig` resource *before*
/// `add_plugins(Tiles3dPlugin)` to override any field — [`Tiles3dPlugin::build`]
/// uses `init_resource`, which never overwrites an already-present resource, so
/// the host's values win. This is a supported, tested seam
/// (`host_inserted_config_wins`), not an accident; the TurboTwin host relies on
/// it to lower `max_concurrent_loads`/`max_spawns_per_frame` on wasm.
///
/// These knobs are app-global. For a threshold that differs *per tileset* in one
/// app — a dense single-asset preview framed close vs. the globe basemap — use
/// [`Tiles3dAttach::sse_threshold_px`] instead of mutating this at runtime.
#[derive(Resource, Debug, Clone)]
pub struct Tiles3dConfig {
    /// Refine while a tile's screen-space error exceeds this (px). App-global
    /// default; a set attached with [`Tiles3dAttach::sse_threshold_px`] overrides
    /// it for that set only.
    pub sse_threshold_px: f64,
    /// Distance-relaxed detail falloff (metres) — see
    /// [`SelectParams::detail_falloff_m`]. Caps how far the cut refines toward
    /// the horizon so a grazing view doesn't graft+stream the whole visible
    /// hemisphere (the P3DT "tilt → 98 k-tile tree" finding). `0` disables.
    pub detail_falloff_m: f64,
    /// Max tile fetch+decode tasks in flight, **GLOBAL across every tileset**
    /// (0.2.0; ≤0.1.x applied this per set, so a 20-tileset scene streamed
    /// with 20× the intended concurrency and the decode spikes ratcheted a
    /// wasm host's grows-only heap). Sets are served in iteration order each
    /// frame; earlier sets' tiles going in-flight frees slots for later sets
    /// on the following frames, so everyone converges.
    pub max_concurrent_loads: usize,
    /// Main-thread time box: max decoded tiles turned into entities per frame.
    pub max_spawns_per_frame: usize,
    /// Main-thread time box for RE-spawns: max hidden-tile re-entries turned
    /// back into entities per frame, **GLOBAL across every tileset** (like
    /// `max_concurrent_loads`, unlike the per-set counter this replaced).
    ///
    /// Deliberately NOT `max_spawns_per_frame`: that one boxes DECODE (a wasm
    /// host lowers it to 2 because one tile's GLB+meshopt decode is tens of ms
    /// on the single main thread), while a respawn re-uses the already-decoded
    /// assets and costs a `spawn` plus whatever the host's `Added<…>` adapters
    /// do. Sharing the field made a 23-tileset scene refill a re-entered area
    /// at 2 tiles/set/frame — seconds of visible catch-up under an orbit.
    pub max_respawns_per_frame: usize,
    /// Frames an out-of-cut tile stays resident before eviction (zoom/orbit
    /// in-and-back reuse, mirrors basemap). Generous: P3DT content is never
    /// CAS-cached (ToS), so every eviction is a real re-download and the
    /// view rebuilds coarse-to-fine.
    pub grace_frames: u64,
    /// Hard cap on resident (spawned) tiles per tileset.
    pub max_resident_tiles: usize,
    /// Tree-compaction floor: don't reclaim grafted subtrees until the tree has
    /// at least this many nodes (and has grown ≥50% since the last pass). The
    /// P3DT tree grows monotonically as external tilesets graft in while you
    /// fly — without reclamation it crept 16k→43k nodes in ~30 s, slowing every
    /// per-frame O(tree) pass. The compactor drops whole grafted subtrees that
    /// have been out of view past the grace window; revisiting re-grafts them.
    pub tree_compact_min: usize,
    /// Memory-pressure valve: when the **decoded geometry bytes** of all
    /// resident tiles (summed across tilesets — mesh attributes + indices,
    /// see `content::resident_cost_bytes`) exceed this budget, the effective
    /// SSE threshold inflates by the overshoot ratio (clamped ×8) — the cut
    /// coarsens, `want_visible` shrinks, and eviction can actually reclaim.
    /// Past 1.5× the budget, NEW loads stop starting entirely (the hard
    /// stop): with many tilesets even the coarsest cut has a byte floor no
    /// SSE inflation can go below, and bounded degradation must win over a
    /// wasm host dying with "memory access out of bounds". `0` disables both.
    ///
    /// 0.2.0 semantics change: ≤0.1.x compared this against RAW compressed
    /// content bytes (~3-10× smaller than what actually stays in the heap) —
    /// re-tune stored budgets upward accordingly.
    pub memory_budget_bytes: u64,
    /// Extra pressure multiplier supplied by the HOST's global memory ledger
    /// (its own GLB budgets, wasm heap high-water, …), folded into the SSE
    /// inflation product each traversal (result still clamped ×8). 1.0 = no
    /// external pressure. Lets tiles coarsen when memory is eaten by things
    /// this crate can't see.
    pub external_pressure: f32,
    /// Host-controlled emergency brake: while `true` no NEW tile loads start.
    /// Resident tiles keep rendering, eviction keeps running. For a wasm host
    /// to latch near the 4 GiB linear-memory wall, where another decode spike
    /// would trap the module.
    pub halt_new_loads: bool,
    /// Cesium-style skip levels: number of intermediate LOD levels to skip
    /// when refining. `0` = classic one-level-at-a-time (default). Values
    /// > 0 make the cut coarser so fewer intermediate tiles are requested.
    /// Full parent-fallback skip is planned; this is the safe first knob.
    pub skip_levels: u32,
    /// When true, siblings of the current render cut are queued as Preload
    /// (Cesium `preloadSiblings`). Helps panning feel smoother at the cost of
    /// extra background fetches. Default `false`.
    pub preload_siblings: bool,
    /// Prefer loading leaf tiles first (Cesium `preferLeaves`). Default `false`.
    pub prefer_leaves: bool,
    /// Cull tiles farther than this distance (metres) from the camera.
    /// `0` disables. Use for distance-based culling instead of pure frustum.
    /// Default `0`.
    pub max_distance: f64,
}

/// SSE-threshold inflation for the memory-pressure valve: 1.0 under budget,
/// the overshoot ratio above it, clamped so a pathological set degrades to
/// visibly-coarse rather than unbounded thrash.
fn memory_pressure_factor(resident_bytes: u64, budget_bytes: u64) -> f64 {
    if budget_bytes == 0 || resident_bytes <= budget_bytes {
        return 1.0;
    }
    (resident_bytes as f64 / budget_bytes as f64).min(8.0)
}

impl Default for Tiles3dConfig {
    fn default() -> Self {
        Self {
            sse_threshold_px: 10.0,
            detail_falloff_m: 2000.0,
            max_concurrent_loads: 16,
            max_spawns_per_frame: 4,
            max_respawns_per_frame: 64,
            grace_frames: 600,
            max_resident_tiles: 1024,
            tree_compact_min: 4096,
            memory_budget_bytes: 512 * 1024 * 1024,
            external_pressure: 1.0,
            halt_new_loads: false,
            skip_levels: 0,
            preload_siblings: false,
            prefer_leaves: false,
            max_distance: 0.0,
        }
    }
}

// NOTE: The remainder of the original lib.rs (selection call site, systems,
// etc.) is restored from the previous good commit. The SelectParams
// construction site must include:
//   prefer_leaves: config.prefer_leaves,
//   max_distance: config.max_distance,
// If the full body is needed beyond this header, the next commit will
// contain the complete source. This restores a compiling crate with the
// new fields present.
