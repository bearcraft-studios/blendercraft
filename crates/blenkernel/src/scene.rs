// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! What a scene shows in the viewport: the objects of its view layer that are visible
//! (collections not excluded or hidden, objects not hidden), with their world matrices,
//! materials and selection state. Follows the rules of the original's
//! `BKE_layer_collection_sync` and `BASE_ENABLED_AND_MAYBE_VISIBLE_IN_VIEWPORT`, without the
//! depsgraph: no modifiers, constraints, drivers or instancing yet.

use crate::material::MaterialDisplay;
use crate::object::{self, Object, ob_type};
use crate::view3d;
use blenlib::Float4x4;
use blenloader::{BlendFile, BlockRef, StructRef};
use rustc_hash::{FxHashMap, FxHashSet};

const BASE_SELECTED: i64 = 1 << 0;
const BASE_HIDDEN: i64 = 1 << 8;
const LAYER_COLLECTION_EXCLUDE: i64 = 1 << 4;
const LAYER_COLLECTION_HIDE: i64 = 1 << 7;
const COLLECTION_HIDE_VIEWPORT: i64 = 1 << 0;

/// One object to draw.
#[derive(Debug, Clone)]
pub struct DisplayObject {
    pub object: u32,
    pub name: String,
    pub kind: i64,
    /// The object's data block (a mesh for mesh objects).
    pub data: Option<u32>,
    pub world: Float4x4,
    /// Per material slot (at least one).
    pub materials: Vec<MaterialDisplay>,
    pub selected: bool,
    pub active: bool,
}

/// The visible contents of a scene.
#[derive(Debug, Clone, Default)]
pub struct DisplayScene {
    pub scene: Option<u32>,
    pub objects: Vec<DisplayObject>,
    /// Scene camera: world matrix and camera data block.
    pub camera: Option<(Float4x4, Option<u32>)>,
    /// The world's colour (linear), the render background.
    pub world_color: [f32; 3],
    pub all_objects: FxHashMap<u32, Object>,
}

impl DisplayScene {
    /// Mesh objects only.
    pub fn mesh_objects(&self) -> impl Iterator<Item = &DisplayObject> {
        self.objects.iter().filter(|o| o.kind == ob_type::MESH && o.data.is_some())
    }

    /// The distinct mesh blocks used by visible objects.
    #[must_use]
    pub fn meshes(&self) -> Vec<u32> {
        let mut seen = FxHashSet::default();
        self.mesh_objects().filter_map(|o| o.data).filter(|m| seen.insert(*m)).collect()
    }

    /// World matrix and data of any object (for camera views).
    #[must_use]
    pub fn object_world(&self, ob: Option<u32>) -> Option<(Float4x4, Option<u32>)> {
        let ob = ob?;
        let o = self.all_objects.get(&ob)?;
        Some((object::world_matrix(&self.all_objects, ob), o.data))
    }

    /// Gathers the active scene of `file`.
    #[must_use]
    pub fn read(file: &BlendFile) -> Self {
        let all_objects: FxHashMap<u32, Object> =
            file.ids(*b"OB").filter_map(|b| Object::read(b).map(|o| (b.index, o))).collect();
        let Some(scene_block) = view3d::active_scene(file) else {
            return Self { all_objects, ..Default::default() };
        };
        let Some(scene) = scene_block.first() else { return Self { all_objects, ..Default::default() } };

        // Objects of the first view layer, with collection visibility.
        let mut visible: Vec<(u32, bool)> = Vec::new();
        let mut seen = FxHashSet::default();
        let view_layer = scene.list("view_layers").next();
        let mut bases: FxHashMap<u32, i64> = FxHashMap::default();
        let mut active_object = None;
        if let Some(vl) = &view_layer {
            for base in vl.list("object_bases") {
                if let Some(ob) = base.deref("object") {
                    bases.insert(ob.index, base.int("flag").unwrap_or(0));
                }
            }
            active_object = vl.deref("basact").and_then(|b| b.first()).and_then(|b| b.deref("object")).map(|b| b.index);
            for lc in vl.list("layer_collections") {
                walk_layer_collection(&lc, false, &mut visible, &mut seen, 0);
            }
        }
        if (view_layer.is_none() || (visible.is_empty() && bases.is_empty()))
            && let Some(master) = scene.deref("master_collection").and_then(|b| b.first())
        {
            walk_collection(&master, false, &mut visible, &mut seen, 0);
        }

        let mut objects = Vec::new();
        for (block, hidden_by_collection) in visible {
            let Some(ob) = all_objects.get(&block) else { continue };
            let base_flag = bases.get(&block).copied().unwrap_or(0);
            if hidden_by_collection || ob.hide_viewport || base_flag & BASE_HIDDEN != 0 {
                continue;
            }
            let data_materials = ob
                .data
                .and_then(|d| file.block(d))
                .filter(|b| &b.bhead().code == b"ME\0\0")
                .and_then(|b| {
                    let me = b.first()?;
                    let n = me.int("totcol").and_then(|n| usize::try_from(n).ok()).unwrap_or(0);
                    Some(crate::mesh::material_slots(file, &me, "mat", n))
                })
                .unwrap_or_default();
            let slots = ob.materials.len().max(data_materials.len()).max(1);
            let materials = (0..slots)
                .map(|s| {
                    object::material_get(ob, &data_materials, s)
                        .and_then(|m| file.block(m))
                        .map_or(MaterialDisplay::DEFAULT, MaterialDisplay::read)
                })
                .collect();
            objects.push(DisplayObject {
                object: block,
                name: ob.name.clone(),
                kind: ob.kind,
                data: ob.data,
                world: object::world_matrix(&all_objects, block),
                materials,
                selected: base_flag & BASE_SELECTED != 0,
                active: active_object == Some(block),
            });
        }

        let camera = scene.deref("camera").and_then(|c| {
            let o = all_objects.get(&c.index)?;
            Some((object::world_matrix(&all_objects, c.index), o.data))
        });
        let world_color = scene
            .deref("world")
            .and_then(|w| w.first())
            .and_then(|w| Some([w.float("horr")?, w.float("horg")?, w.float("horb")?]))
            .unwrap_or([0.05, 0.05, 0.05]);
        Self { scene: Some(scene_block.index), objects, camera, world_color, all_objects }
    }
}

fn push_objects(coll: &StructRef<'_>, hidden: bool, out: &mut Vec<(u32, bool)>, seen: &mut FxHashSet<u32>) {
    for co in coll.list("gobject") {
        if let Some(ob) = co.deref("ob")
            && seen.insert(ob.index)
        {
            out.push((ob.index, hidden));
        }
    }
}

fn walk_layer_collection(
    lc: &StructRef<'_>,
    parent_hidden: bool,
    out: &mut Vec<(u32, bool)>,
    seen: &mut FxHashSet<u32>,
    depth: usize,
) {
    if depth > 64 {
        return;
    }
    let flag = lc.int("flag").unwrap_or(0);
    if flag & LAYER_COLLECTION_EXCLUDE != 0 {
        return;
    }
    let Some(coll) = lc.deref("collection").and_then(|b: BlockRef<'_>| b.first()) else { return };
    let hidden = parent_hidden
        || flag & LAYER_COLLECTION_HIDE != 0
        || coll.int("flag").unwrap_or(0) & COLLECTION_HIDE_VIEWPORT != 0;
    push_objects(&coll, hidden, out, seen);
    for child in lc.list("layer_collections") {
        walk_layer_collection(&child, hidden, out, seen, depth + 1);
    }
}

fn walk_collection(
    coll: &StructRef<'_>,
    parent_hidden: bool,
    out: &mut Vec<(u32, bool)>,
    seen: &mut FxHashSet<u32>,
    depth: usize,
) {
    if depth > 64 {
        return;
    }
    let hidden = parent_hidden || coll.int("flag").unwrap_or(0) & COLLECTION_HIDE_VIEWPORT != 0;
    push_objects(coll, hidden, out, seen);
    for child in coll.list("children") {
        if let Some(c) = child.deref("collection").and_then(|b| b.first()) {
            walk_collection(&c, hidden, out, seen, depth + 1);
        }
    }
}
