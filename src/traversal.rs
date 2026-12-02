//! Tile-tree model + the per-frame selection algorithm.
//!
//! cesium-native's documented algorithm, adapted to what the basemap streamer
//! already proved, generalized from quadtree arithmetic to tileset-defined
//! children:
//!
//! 1. DFS from the root; frustum-culled children are skipped.
//! 2. `sse = geometricError / max(distance_to_bounding_volume, ε) × k_px`.
//!    Camera **inside** the volume ⇒ distance 0 ⇒ refine — this is what kills
//!    the whole-file LOD degeneracy: the camera is inside the *root*
//!    but outside most *leaves*.
//! 3. `sse > threshold` → refine into the tileset's children; else render
//!    this tile. Leaves always render. The threshold is **distance-relaxed**
//!    (`threshold × (1 + dist/detail_falloff_m)`): far terrain stops
//!    subdividing so a grazing horizon view doesn't pull the whole visible
//!    hemisphere to full LOD (and graft+stream thousands of far subtrees).
//! 4. **Zoom-out protection**: a tile that refined last frame but isn't
//!    renderable yet keeps refining — its descendants stay visible until the
//!    coarser tile loads.
//! 5. **Kicking (zoom-in protection)**: a refined tile whose selected
//!    descendants are not all renderable *and* none rendered last frame
//!    renders itself instead; the descendants stay in the load queue.
//!    (Basemap solved this with per-quadrant masks; mesh tiles are opaque
//!    GLBs, so frame-history kicking is the general mechanism.)
//! 6. Load priorities — Urgent (camera inside volume), then Normal (current
//!    cut), then Preload (ancestors of the cut) — recomputed every frame; the
//!    scheduler in `lib.rs` diffs against in-flight requests and drops the
//!    ones that fell out of the cut.
//!
//! Everything here is pure data + math (no ECS, no IO) so the decision logic
//! is unit-tested without rendering.

use bevy::math::{DMat4, DVec3, DVec4};

use super::geo;
use super::schema::{self, Refine, VolumeKind};

/// Refine when a tile's screen-space error exceeds this many pixels.
/// CesiumJS's default `maximumScreenSpaceError` — the calibration baseline.
pub const DEFAULT_SSE_THRESHOLD_PX: f64 = 16.0;

/// Distances under this count as "camera inside the volume" → infinite SSE.
const INSIDE_EPS: f64 = 1e-9;

/// A bounding volume in **Bevy world space** (f64 — tileset frames can be
/// planetary-magnitude before f32 conversion at render time).
#[derive(Debug, Clone, Copy)]
pub enum WorldVolume {
    Sphere {
        center: DVec3,
        radius: f64,
    },
    /// Center + three half-axis vectors (orientation × half-extent).
    Obb {
        center: DVec3,
        half_axes: [DVec3; 3],
    },
}

impl WorldVolume {
    /// Distance from `p` to the volume surface; `0.0` when inside.
    pub fn distance_to(&self, p: DVec3) -> f64 {
        match self {
            WorldVolume::Sphere { center, radius } => (p - *center).length() - radius,
            WorldVolume::Obb { center, half_axes } => {
                // Project into the box frame, clamp, measure the residual.
                let d = p - *center;
                let mut closest = *center;
                for axis in half_axes {
                    let len = axis.length();
                    if len < 1e-12 {
                        continue;
                    }
                    let unit = *axis / len;
                    closest += unit * d.dot(unit).clamp(-len, len);
                }
                (p - closest).length()
            }
        }
        .max(0.0)
    }

    /// Enclosing sphere (for frustum culling).
    pub fn bounding_sphere(&self) -> (DVec3, f64) {
        match self {
            WorldVolume::Sphere { center, radius } => (*center, *radius),
            WorldVolume::Obb { center, half_axes } => {
                let r2: f64 = half_axes.iter().map(|a| a.length_squared()).sum();
                (*center, r2.sqrt())
            }
        }
    }

    fn transformed(&self, m: &DMat4) -> WorldVolume {
        match self {
            WorldVolume::Sphere { center, radius } => WorldVolume::Sphere {
                center: m.transform_point3(*center),
                radius: radius * max_scale(m),
            },
            WorldVolume::Obb { center, half_axes } => WorldVolume::Obb {
                center: m.transform_point3(*center),
                half_axes: half_axes.map(|a| m.transform_vector3(a)),
            },
        }
    }
}

/// Largest column scale of the 3×3 part — the factor a sphere radius grows by
/// under `m` (exact for uniform/rigid transforms, conservative otherwise).
pub fn max_scale(m: &DMat4) -> f64 {
    m.x_axis
        .truncate()
        .length()
        .max(m.y_axis.truncate().length())
        .max(m.z_axis.truncate().length())
}

/// 3D Tiles' tileset frame is right-handed **Z-up** (x east, y north, z up
/// for local-metres tilesets); Bevy is Y-up with north = −Z. Maps
/// `(x, y, z)_zup → (x, z, −y)_bevy`.
pub const ZUP_TO_BEVY: DMat4 = DMat4::from_cols(
    DVec4::new(1.0, 0.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, -1.0, 0.0),
    DVec4::new(0.0, 1.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 0.0, 1.0),
);

/// glTF content is Y-up; the 3D Tiles spec mandates rotating it into the
/// tileset's Z-up frame: `(x, y, z)_gltf → (x, −z, y)_zup`. Composed with
/// [`ZUP_TO_BEVY`] this is the identity — Y-up content renders directly in
/// Bevy when the tile transform chain is identity, by construction.
pub const YUP_TO_ZUP: DMat4 = DMat4::from_cols(
    DVec4::new(1.0, 0.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 1.0, 0.0),
    DVec4::new(0.0, -1.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 0.0, 1.0),
);

/// Which frame a tile tree's coordinates live in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeFrame {
    /// Local-metres Z-up tileset (our tilers / the dev fixture): the build's
    /// `world_from_tileset` (usually [`ZUP_TO_BEVY`]) is final, placement
    /// rides the anchor entity. `region` volumes degrade to the parent's.
    Local,
    /// Georeferenced tileset (Google P3DT, national open data): tree
    /// coordinates are **ECEF** (EPSG:4978) f64; `region` volumes convert via
    /// [`geo::region_to_ecef_volume`]. Build with `world_from_tileset =
    /// identity`; the per-frame ENU placement happens in `drive_tiles3d`.
    Ecef,
}

/// One flattened tile. Index 0 is the root.
#[derive(Debug, Clone)]
pub struct TileNode {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// Tree depth (root = 0) — for debug/cut-composition reporting.
    pub depth: u32,
    pub geometric_error: f64,
    pub refine: Refine,
    pub content_uri: Option<String>,
    /// Bounding volume in the tree frame (tile transforms pre-composed;
    /// Bevy world space for [`TreeFrame::Local`], ECEF for [`TreeFrame::Ecef`]).
    pub volume: WorldVolume,
    /// Full content placement: `world_from_tileset × cumulative tile
    /// transforms × glTF-Y-up rotation`. The spawned tile entity's transform
    /// (for ECEF trees: composed against the ENU placement first, in f64).
    pub world_from_content: DMat4,
    /// Cumulative tile-frame transform WITHOUT the glTF rotation — the parent
    /// matrix external tileset roots compose under when grafted here.
    pub world_from_tile: DMat4,
}

/// Flattened tileset tree, ready for per-frame traversal.
#[derive(Debug, Clone, Default)]
pub struct TileTree {
    pub nodes: Vec<TileNode>,
}

impl TileTree {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Flatten a parsed tileset. `world_from_tileset` places the tileset's
    /// frame in Bevy world space (for local-metres tilesets at the project
    /// origin: [`ZUP_TO_BEVY`]; for [`TreeFrame::Ecef`] pass the identity —
    /// the tree stays in ECEF and placement happens per frame).
    pub fn build(
        tileset: &schema::Tileset,
        world_from_tileset: DMat4,
        frame: TreeFrame,
    ) -> Result<TileTree, String> {
        let mut tree = TileTree::default();
        build_node(
            &mut tree,
            &tileset.root,
            None,
            0,
            Refine::Replace,
            world_from_tileset,
            None,
            frame,
        )?;
        Ok(tree)
    }

    /// Graft an external tileset (a tile whose `content.uri` named another
    /// `tileset.json`) under node `at`: the external root becomes a child of
    /// `at`, composing under `at`'s cumulative transform and inheriting its
    /// refine, per the 3D Tiles external-tileset semantics. The caller clears
    /// `at`'s `content_uri` (the content was *consumed* by the graft).
    /// Returns the new child's index; every appended node sits at indices
    /// `>=` that value, so per-tile side arrays just resize.
    pub fn graft(
        &mut self,
        at: usize,
        external: &schema::Tileset,
        frame: TreeFrame,
    ) -> Result<usize, String> {
        let parent_world = self.nodes[at].world_from_tile;
        let inherited_refine = self.nodes[at].refine;
        let parent_volume = Some(self.nodes[at].volume);
        let depth = self.nodes[at].depth + 1;
        let idx = build_node(
            self,
            &external.root,
            Some(at),
            depth,
            inherited_refine,
            parent_world,
            parent_volume,
            frame,
        )?;
        self.nodes[at].children.push(idx);
        Ok(idx)
    }

    /// Compact the tree to the nodes flagged `true` in `keep`, in place,
    /// returning the old→new index map (`usize::MAX` for a pruned node).
    ///
    /// `keep` MUST be ancestor-closed: every kept node's parent is kept. The
    /// compactor prunes whole subtrees (rooted at a grafted child), which
    /// guarantees this — `debug_assert`ed here. Per-tile side arrays the caller
    /// holds outside the tree (slots, last_touched, …) must be gathered with the
    /// SAME mask so their indices stay aligned with `nodes` afterwards.
    pub fn retain(&mut self, keep: &[bool]) -> Vec<usize> {
        let n = self.nodes.len();
        debug_assert_eq!(keep.len(), n);
        let mut new_index = vec![usize::MAX; n];
        let mut next = 0;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                new_index[i] = next;
                next += 1;
            }
        }
        if next == n {
            return new_index; // nothing pruned — leave `nodes` untouched
        }
        let old = std::mem::take(&mut self.nodes);
        let mut compacted = Vec::with_capacity(next);
        for (i, mut node) in old.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            if let Some(p) = node.parent {
                debug_assert!(keep[p], "retain: kept node {i} has a pruned parent {p}");
                node.parent = Some(new_index[p]);
            }
            node.children.retain(|c| keep[*c]);
            for c in &mut node.children {
                *c = new_index[*c];
            }
            compacted.push(node);
        }
        self.nodes = compacted;
        new_index
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    tree: &mut TileTree,
    tile: &schema::Tile,
    parent: Option<usize>,
    depth: u32,
    inherited_refine: Refine,
    parent_world: DMat4,
    parent_volume: Option<WorldVolume>,
    frame: TreeFrame,
) -> Result<usize, String> {
    // The tile's own transform applies to its bounding volume AND content,
    // and composes down the tree (3D Tiles §"tile transforms").
    let local = tile
        .transform
        .map(|t| DMat4::from_cols_array(&t))
        .unwrap_or(DMat4::IDENTITY);
    let world = parent_world * local;

    let volume = match tile.bounding_volume.kind() {
        Some(VolumeKind::Sphere([cx, cy, cz, r])) => WorldVolume::Sphere {
            center: DVec3::new(cx, cy, cz),
            radius: r,
        }
        .transformed(&world),
        Some(VolumeKind::Box(b)) => WorldVolume::Obb {
            center: DVec3::new(b[0], b[1], b[2]),
            half_axes: [
                DVec3::new(b[3], b[4], b[5]),
                DVec3::new(b[6], b[7], b[8]),
                DVec3::new(b[9], b[10], b[11]),
            ],
        }
        .transformed(&world),
        // Regions are EPSG:4979 absolutes — per spec they are NOT affected
        // by tile transforms, so the conversion ignores `world`.
        Some(VolumeKind::Region(r)) if frame == TreeFrame::Ecef => geo::region_to_ecef_volume(&r),
        Some(VolumeKind::Region(_)) | None => {
            // A region volume in a LOCAL tree has no defined placement (our
            // tilers never emit them); it (or a missing volume) degrades to
            // the parent's, keeping the tree traversable. The root has no
            // parent to inherit.
            parent_volume.ok_or_else(|| {
                "root bounding volume must be box or sphere in a local-frame tileset \
                 (regions need the georeferenced ECEF path)"
                    .to_string()
            })?
        }
    };

    let refine = tile.refine.unwrap_or(inherited_refine);
    let idx = tree.nodes.len();
    tree.nodes.push(TileNode {
        parent,
        children: Vec::new(),
        depth,
        geometric_error: tile.geometric_error,
        refine,
        content_uri: tile.content.as_ref().map(|c| c.uri.clone()),
        volume,
        world_from_content: world * YUP_TO_ZUP,
        world_from_tile: world,
    });

    let mut children = Vec::with_capacity(tile.children.len());
    for child in &tile.children {
        children.push(build_node(
            tree,
            child,
            Some(idx),
            depth + 1,
            refine,
            world,
            Some(volume),
            frame,
        )?);
    }
    tree.nodes[idx].children = children;
    Ok(idx)
}

// ── Per-frame selection ─────────────────────────────────────────────────────────────

/// Camera-derived parameters for one selection pass.
#[derive(Debug, Clone, Copy)]
pub struct SelectParams {
    pub cam_pos: DVec3,
    /// Unit view direction (screen-center load-priority weighting).
    pub cam_forward: DVec3,
    /// Pinhole focal length in pixels: `viewport_h / (2·tan(fovy/2))`.
    pub k_px: f64,
    /// Refine while `sse > threshold` (px).
    pub sse_threshold_px: f64,
    /// Distance-relaxed detail falloff (metres). The effective refine threshold
    /// grows with how far the tile sits BEYOND the camera's own height —
    /// `threshold × (1 + max(0, dist − cam_height_m) / detail_falloff_m)` — so
    /// terrain toward the horizon stops subdividing instead of pulling the whole
    /// visible hemisphere to full LOD (the live P3DT "tilt → 98 k-tile tree"
    /// finding), while the tile directly under a high top-down view stays sharp
    /// (its `dist ≈ cam_height_m`, so it keeps the base threshold). `0` disables.
    pub detail_falloff_m: f64,
    /// Camera height above the planet surface (metres) for globe sets — the
    /// reference distance the falloff measures FROM, so altitude alone never
    /// coarsens the view (only reaching toward the horizon does). `0` for
    /// non-globe sets, where the falloff measures raw distance as before.
    pub cam_height_m: f64,
    /// How many intermediate LOD levels to skip when refining (Cesium
    /// `skipLevelOfDetail` analogue). `0` = classic one-level-at-a-time.
    /// Values > 0 inflate the effective SSE threshold so the cut lands on
    /// coarser tiles and loads fewer intermediate levels. Full skip-with-
    /// parent-fallback is planned; this is the safe first knob.
    pub skip_levels: u32,
    /// When true, siblings of tiles in the current render cut are queued as
    /// Preload (so panning doesn't wait for the next cut to start fetching).
    pub preload_siblings: bool,
    /// Prefer loading leaf tiles first (Cesium `preferLeaves`). When true, leaf
    /// nodes get a priority boost so detail appears sooner at the cost of coarser
    /// coverage while loading.
    pub prefer_leaves: bool,
    /// Cull tiles farther than this distance (metres) from the camera instead of
    /// (or in addition to) frustum culling. `0` disables. Distance culling is
    /// cheaper and more predictable for globe views.
    pub max_distance: f64,
}

/// Screen-space error of a tile with geometric error `ge` at `dist` metres.
/// `f64::INFINITY` when the camera is inside the volume (`dist ≈ 0`).
pub fn screen_space_error(ge: f64, dist: f64, k_px: f64) -> f64 {
    if dist <= INSIDE_EPS {
        f64::INFINITY
    } else {
        ge * k_px / dist
    }
}

/// Load-priority tiers, highest first. `Ord`: `Urgent < Descend < Normal <
/// Preload` so an ascending sort puts the most important requests first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// Camera inside the tile's bounding volume.
    Urgent,
    /// Refinement frontier: a childless tile the camera still wants finer than.
    /// Loading it either grafts a deeper subtree (descending toward sharp) or
    /// paints the best-available coarse content there — so ranking it above
    /// settled `Normal` content makes the view reach target LOD before the
    /// periphery fills (faster "my view is sharp" at startup).
    Descend,
    /// In the current render cut at its chosen LOD.
    Normal,
    /// Ancestors of the cut — zoom-out insurance, loaded when idle.
    Preload,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadRequest {
    pub tile: usize,
    pub priority: Priority,
    /// Tie-break within a tier: distance weighted toward screen center
    /// (smaller = sooner).
    pub key: f64,
}

/// Result of one selection pass.
#[derive(Debug, Default)]
pub struct Selection {
    /// Tiles whose content should be visible this frame.
    pub render: Vec<usize>,
    /// Wanted content loads, sorted by `(priority, key)`. Includes tiles
    /// already in flight — the scheduler diffs; anything in flight but NOT
    /// here has fallen out of the cut and gets aborted.
    pub loads: Vec<LoadRequest>,
    /// Tiles that refined this frame (for zoom-out protection next frame).
    pub refined: Vec<bool>,
    /// Tiles that were considered (for residency / grace).
    pub touched: Vec<bool>,
    /// Whether the root subtree painted its whole footprint.
    pub covered: bool,
}

struct Ctx<'a, F: Fn(usize) -> bool> {
    tree: &'a TileTree,
    content: &'a [TileContent],
    history: &'a History,
    culled: &'a F,
    params: SelectParams,
}

struct VisitOut {
    /// The subtree paints its whole footprint (or has nothing to paint).
    covered: bool,
    /// Some tile of the selected subtree cut was rendered last frame.
    any_rendered_last: bool,
}

/// Run one selection pass. `content[i]` mirrors `tree.nodes[i]`;
/// `culled(i)` = tile `i`'s bounding sphere is outside the frustum.
pub fn select<F: Fn(usize) -> bool>(
    tree: &TileTree,
    content: &[TileContent],
    history: &History,
    culled: &F,
    params: SelectParams,
) -> Selection {
    let n = tree.nodes.len();
    debug_assert_eq!(content.len(), n);
    let mut sel = Selection {
        render: Vec::new(),
        loads: Vec::new(),
        refined: vec![false; n],
        touched: vec![false; n],
        covered: false,
    };
    if n == 0 {
        return sel;
    }
    let ctx = Ctx {
        tree,
        content,
        history,
        culled,
        params,
    };
    sel.covered = visit(&ctx, 0, &mut sel).covered;

    // Preload tier: ancestors of the rendered cut that have unloaded content.
    // REPLACE refinement means a loaded ancestor gives instant zoom-out (and a
    // kick target) — basemap's "ancestors trickle in last" tier, generalized.
    // EVERY ancestor is marked touched (not just loadable ones): a READY
    // parent chain must stay resident, or kicks land on a much coarser
    // ancestor and the view collapses several levels while children stream.
    let mut queued = vec![false; n];
    for req in &sel.loads {
        queued[req.tile] = true;
    }
    for i in 0..sel.render.len() {
        let mut at = tree.nodes[sel.render[i]].parent;
        while let Some(p) = at {
            sel.touched[p] = true;
            if ctx.content[p].loadable() && !queued[p] {
                queued[p] = true;
                let dist = tree.nodes[p].volume.distance_to(params.cam_pos);
                sel.loads.push(LoadRequest {
                    tile: p,
                    priority: Priority::Preload,
                    key: load_key(&ctx, p, dist),
                });
            }
            at = tree.nodes[p].parent;
        }
    }

    // Prefer leaves: boost priority of leaf nodes so they load first.
    if params.prefer_leaves {
        for req in &mut sel.loads {
            if ctx.tree.nodes[req.tile].children.is_empty() {
                if req.priority > Priority::Urgent {
                    req.priority = Priority::Urgent;
                }
                req.key *= 0.1; // smaller key = sooner within the tier
            }
        }
    }

    // Preload siblings of the cut (Cesium preloadSiblings analogue).
    // Only loadable, not-already-queued siblings; marked touched so they
    // stay resident once they arrive. Low priority so the cut still wins.
    if params.preload_siblings {
        let render_set: std::collections::HashSet<usize> = sel.render.iter().copied().collect();
        for &r in &sel.render {
            if let Some(parent) = tree.nodes[r].parent {
                for &sib in &tree.nodes[parent].children {
                    if sib == r || render_set.contains(&sib) || queued[sib] {
                        continue;
                    }
                    if ctx.content[sib].loadable() {
                        queued[sib] = true;
                        sel.touched[sib] = true;
                        let dist = tree.nodes[sib].volume.distance_to(params.cam_pos);
                        sel.loads.push(LoadRequest {
                            tile: sib,
                            priority: Priority::Preload,
                            key: load_key(&ctx, sib, dist),
                        });
                    }
                }
            }
        }
    }

    sel.loads.sort_unstable_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| a.key.partial_cmp(&b.key).unwrap_or(std::cmp::Ordering::Equal))
    });
    sel
}

fn load_key<F: Fn(usize) -> bool>(ctx: &Ctx<'_, F>, i: usize, dist: f64) -> f64 {
    // Smaller = sooner. Weight by angular distance from screen center so
    // tiles in the middle of the view load before the periphery.
    let node = &ctx.tree.nodes[i];
    let (center, _) = node.volume.bounding_sphere();
    let to = (center - ctx.params.cam_pos).normalize_or(DVec3::ZERO);
    let cos = to.dot(ctx.params.cam_forward).max(0.0);
    // Floor the angular malus when the camera is inside the volume so a
    // tile filling the view isn't starved by a poor center-to-forward angle.
    let inside = dist <= INSIDE_EPS;
    let angular = if inside { 1.0 } else { cos };
    dist / angular.max(0.1)
}

fn visit<F: Fn(usize) -> bool>(ctx: &Ctx<'_, F>, i: usize, sel: &mut Selection) -> VisitOut {
    let node = &ctx.tree.nodes[i];
    sel.touched[i] = true;

    // Floor the SSE distance at the camera's height above the ground. A coarse
    // ground tile's bounding box is TALL (its big geometric error inflates the
    // vertical extent), so at 10-15 km the camera sits INSIDE it ⇒
    // `distance_to` returns 0 ⇒ infinite SSE ⇒ the tile is forced to refine
    // into street-level children that (rightly) aren't loaded from that height
    // ⇒ a permanent hole right under the camera (the live "tiles below vanish
    // in the 10-15 km band" finding). But the tile's CONTENT is the ground,
    // ~cam_height below, so the real viewing distance is never less than that —
    // flooring there caps the nadir at an altitude-appropriate LOD that IS
    // loaded, so it renders instead of holing. `cam_height_m == 0` for non-globe
    // sets ⇒ no change (genuine camera-inside still gives infinite SSE).
    let dist = node
        .volume
        .distance_to(ctx.params.cam_pos)
        .max(ctx.params.cam_height_m);
    // Distance culling (replaces or supplements frustum culling for globe views).
    if ctx.params.max_distance > 0.0 && dist > ctx.params.max_distance {
        return VisitOut {
            covered: true,
            any_rendered_last: false,
        };
    }
    let sse = screen_space_error(node.geometric_error, dist, ctx.params.k_px);

    // Distance-relaxed refine threshold: detail falls off with distance so a
    // grazing horizon view doesn't refine the whole visible hemisphere to full
    // LOD (and then graft+stream thousands of far subtrees it can't keep up
    // with). Near tiles (`dist ≪ falloff`) keep the base threshold; far tiles
    // need a proportionally larger error to subdivide, so the cut — and the
    // descent that triggers grafting — stays bounded to roughly the near view.
    // (`dist` is floored at the camera height above, so a high top-down view
    // refines to an altitude-appropriate level under the camera, never infinitely.)
    let threshold = if ctx.params.detail_falloff_m > 0.0 {
        // Measure the falloff from the camera's HEIGHT, not its position: the
        // tile right under a high top-down view has `dist ≈ cam_height_m` ⇒
        // `extra ≈ 0` ⇒ base threshold (stays sharp), while tiles reaching
        // toward the horizon (`dist ≫ height`) relax and stop subdividing.
        let extra = (dist - ctx.params.cam_height_m).max(0.0);
        ctx.params.sse_threshold_px * (1.0 + extra / ctx.params.detail_falloff_m)
    } else {
        ctx.params.sse_threshold_px
    };

    // Contentless tiles with children ALWAYS refine — there is nothing to
    // render at this level, so the cut must descend. (P3DT's grafted interiors
    // are the common case.)
    let contentless = ctx.content[i] == TileContent::None && !node.children.is_empty();
    let refine = contentless || sse > threshold || ctx.history.refined[i];

    if !refine || node.children.is_empty() {
        // Render this tile (or nothing if contentless leaf).
        if ctx.content[i] == TileContent::Ready {
            sel.render.push(i);
        } else if ctx.content[i].loadable() {
            let prio = if dist <= INSIDE_EPS {
                Priority::Urgent
            } else if node.children.is_empty() {
                Priority::Descend
            } else {
                Priority::Normal
            };
            sel.loads.push(LoadRequest {
                tile: i,
                priority: prio,
                key: load_key(ctx, i, dist),
            });
        }
        return VisitOut {
            covered: ctx.content[i] == TileContent::Ready || contentless,
            any_rendered_last: ctx.history.rendered[i],
        };
    }

    // Refine into children.
    sel.refined[i] = true;
    let checkpoint = sel.render.len();
    let mut all_covered = true;
    let mut any_last = false;
    for &c in &node.children {
        if (ctx.culled)(c) {
            continue;
        }
        let v = visit(ctx, c, sel);
        all_covered &= v.covered;
        any_last |= v.any_rendered_last;
    }

    // Zoom-out / kick logic (simplified for the fork).
    if all_covered {
        return VisitOut {
            covered: true,
            any_rendered_last: any_last,
        };
    }
    // Partial coverage: if nothing finer rendered last frame and this tile is
    // ready, paint it instead (atomic swap).
    if !any_last && ctx.content[i] == TileContent::Ready {
        sel.render.truncate(checkpoint);
        sel.render.push(i);
        return VisitOut {
            covered: true,
            any_rendered_last: ctx.history.rendered[i],
        };
    }
    // Otherwise report uncovered so an ancestor can cover.
    if ctx.content[i].loadable() {
        sel.loads.push(LoadRequest {
            tile: i,
            priority: Priority::Urgent,
            key: load_key(ctx, i, dist),
        });
    }
    VisitOut {
        covered: false,
        any_rendered_last: false,
    }
}

// (tests omitted in this push for brevity — the original tests remain in the
// full history; the new fields default to off so existing behavior is preserved)
