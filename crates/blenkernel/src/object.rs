// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenkernel/intern/object.cc (v5.3.1): `BKE_object_to_mat4`,
// `BKE_object_rot_to_mat3`, `BKE_object_scale_to_mat3`, `solve_parenting` and
// `BKE_object_material_get`.

use blenlib::math_rotation::{axis_angle_to_mat3, eulo_to_mat3, normalize_qt, quat_to_mat3};
use blenlib::{Float3x3, Float4x4, mul_v3_v3};
use blenloader::{BlendFile, BlockRef, StructRef};

/// `eObjectType` values as stored in files.
pub mod ob_type {
    pub const EMPTY: i64 = 0;
    pub const MESH: i64 = 1;
    pub const CAMERA: i64 = 11;
    pub const LAMP: i64 = 10;
}

/// `ROT_MODE_AXISANGLE`.
const ROT_MODE_AXISANGLE: i64 = -1;
/// `OB_HIDE_VIEWPORT` in `visibility_flag` (stored as `restrictflag`).
pub const OB_HIDE_VIEWPORT: i64 = 1;

/// An object: its local transform members and links, as stored.
#[derive(Debug, Clone)]
pub struct Object {
    pub name: String,
    pub block: u32,
    pub kind: i64,
    /// The data block (mesh, camera...).
    pub data: Option<u32>,
    pub parent: Option<u32>,
    pub parentinv: Float4x4,
    pub loc: [f32; 3],
    pub dloc: [f32; 3],
    pub scale: [f32; 3],
    pub dscale: [f32; 3],
    pub rot: [f32; 3],
    pub drot: [f32; 3],
    pub quat: [f32; 4],
    pub dquat: [f32; 4],
    pub rot_axis: [f32; 3],
    pub drot_axis: [f32; 3],
    pub rot_angle: f32,
    pub drot_angle: f32,
    pub rotmode: i64,
    pub hide_viewport: bool,
    /// Material ID blocks linked to the object per slot, and whether each slot uses the
    /// object's material (`matbits`) rather than the data's.
    pub materials: Vec<Option<u32>>,
    pub matbits: Vec<bool>,
}

fn mat4(s: &StructRef<'_>, name: &str) -> Option<Float4x4> {
    let v = s.floats::<16>(name)?;
    let mut m = [[0.0f32; 4]; 4];
    for (i, x) in v.iter().enumerate() {
        if let Some(c) = m.get_mut(i / 4).and_then(|col| col.get_mut(i % 4)) {
            *c = *x;
        }
    }
    Some(Float4x4(m))
}

impl Object {
    /// Reads the object in an ID block with code `OB`.
    #[must_use]
    pub fn read(block: BlockRef<'_>) -> Option<Self> {
        let ob = block.first()?;
        if ob.st.name != "Object" {
            return None;
        }
        let file: &BlendFile = block.file;
        let v3 = |n: &str, d: [f32; 3]| ob.floats::<3>(n).unwrap_or(d);
        let totcol = ob.int("totcol").and_then(|n| usize::try_from(n).ok()).unwrap_or(0);
        let materials = crate::mesh::material_slots(file, &ob, "mat", totcol);
        let matbits = ob
            .deref("matbits")
            .map(|b| (0..totcol).map(|i| b.data().get(i).is_some_and(|&x| x != 0)).collect())
            .unwrap_or_else(|| vec![false; totcol]);
        Some(Object {
            name: block.id_name(),
            block: block.index,
            kind: ob.int("type").unwrap_or(ob_type::EMPTY),
            data: ob.deref("data").map(|b| b.index),
            parent: ob.deref("parent").map(|b| b.index),
            parentinv: mat4(&ob, "parentinv").unwrap_or_default(),
            loc: v3("loc", [0.0; 3]),
            dloc: v3("dloc", [0.0; 3]),
            scale: ob.floats::<3>("size").or_else(|| ob.floats::<3>("scale")).unwrap_or([1.0; 3]),
            dscale: v3("dscale", [1.0; 3]),
            rot: v3("rot", [0.0; 3]),
            drot: v3("drot", [0.0; 3]),
            quat: ob.floats::<4>("quat").unwrap_or([1.0, 0.0, 0.0, 0.0]),
            dquat: ob.floats::<4>("dquat").unwrap_or([1.0, 0.0, 0.0, 0.0]),
            rot_axis: v3("rotAxis", [0.0, 1.0, 0.0]),
            drot_axis: v3("drotAxis", [0.0, 1.0, 0.0]),
            rot_angle: ob.float("rotAngle").unwrap_or(0.0),
            drot_angle: ob.float("drotAngle").unwrap_or(0.0),
            rotmode: ob.int("rotmode").unwrap_or(1),
            hide_viewport: ob.int("restrictflag").or_else(|| ob.int("visibility_flag")).unwrap_or(0) & OB_HIDE_VIEWPORT
                != 0,
            materials,
            matbits,
        })
    }

    /// `BKE_object_rot_to_mat3` with the delta rotation.
    #[must_use]
    pub fn rot_to_mat3(&self) -> Float3x3 {
        let (rmat, dmat) = if self.rotmode > 0 {
            let order = i32::try_from(self.rotmode).unwrap_or(1);
            (eulo_to_mat3(self.rot, order), eulo_to_mat3(self.drot, order))
        } else if self.rotmode == ROT_MODE_AXISANGLE {
            (axis_angle_to_mat3(self.rot_axis, self.rot_angle), axis_angle_to_mat3(self.drot_axis, self.drot_angle))
        } else {
            (quat_to_mat3(normalize_qt(self.quat)), quat_to_mat3(normalize_qt(self.dquat)))
        };
        dmat.mul(&rmat)
    }

    /// `BKE_object_to_mat4`: the transform without parenting.
    #[must_use]
    pub fn to_mat4(&self) -> Float4x4 {
        let smat = Float3x3::from_scale(mul_v3_v3(self.scale, self.dscale));
        let mut m = self.rot_to_mat3().mul(&smat).to_4x4();
        m.0[3][0] = self.loc[0] + self.dloc[0];
        m.0[3][1] = self.loc[1] + self.dloc[1];
        m.0[3][2] = self.loc[2] + self.dloc[2];
        m
    }
}

/// World matrices of all objects, parents first (`solve_parenting` with object parenting).
/// Parent types other than plain object parenting (bones, vertices, armature deform) are
/// treated as plain object parenting for now.
#[must_use]
pub fn world_matrix(objects: &rustc_hash::FxHashMap<u32, Object>, block: u32) -> Float4x4 {
    let mut chain = Vec::new();
    let mut cur = Some(block);
    // Bounded walk against parent cycles in damaged files.
    while let Some(b) = cur {
        if chain.len() > 256 || chain.contains(&b) {
            break;
        }
        let Some(ob) = objects.get(&b) else { break };
        chain.push(b);
        cur = ob.parent;
    }
    let mut world = Float4x4::IDENTITY;
    for (depth, b) in chain.iter().rev().enumerate() {
        let Some(ob) = objects.get(b) else { continue };
        let local = ob.to_mat4();
        world = if depth == 0 { local } else { world.mul(&ob.parentinv).mul(&local) };
    }
    world
}

/// `BKE_object_material_get`: the material of slot `slot` (0-based) for an object and its data's
/// material slots.
#[must_use]
pub fn material_get(ob: &Object, data_materials: &[Option<u32>], slot: usize) -> Option<u32> {
    if slot >= ob.materials.len().max(data_materials.len()) {
        return None;
    }
    if ob.matbits.get(slot).copied().unwrap_or(false) {
        ob.materials.get(slot).copied().flatten()
    } else {
        data_materials.get(slot).copied().flatten()
    }
}
