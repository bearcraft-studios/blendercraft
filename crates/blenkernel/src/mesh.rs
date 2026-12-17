// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenkernel/intern/mesh.cc (`mesh_blend_read_data`) and the legacy
// conversions of source/blender/blenkernel/intern/mesh_legacy_convert.cc (v5.3.1): where each
// version of the file format keeps a mesh's positions, edges, faces and corners.

//! Meshes in the original's struct-of-arrays layout (positions, edges, face offsets, corner
//! vertices and edges, then named attributes), read from any file from 2.80 on.
//!
//! Files from 4.0 on store exactly this layout, so the arrays are borrowed straight from the
//! file buffer (no copy). Older files store `MVert`/`MEdge`/`MPoly`/`MLoop` structs, which are
//! converted.

use crate::customdata::{self, cd};
use blenloader::{BlendFile, BlockRef, StructRef, cast_slice};
use std::borrow::Cow;

/// Where the mesh's topology came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFormat {
    /// Generic attributes and face offsets (3.6/4.0 on).
    Attributes,
    /// `MVert`/`MEdge`/`MPoly`/`MLoop` structs (2.80 to 3.x), converted on read.
    Legacy,
    /// Some arrays of each kind.
    Mixed,
}

/// A mesh. Arrays borrow from the file where its layout already matches.
#[derive(Debug, Clone)]
pub struct Mesh<'a> {
    pub name: String,
    /// Block index of the mesh ID in the file.
    pub block: u32,
    pub positions: Cow<'a, [[f32; 3]]>,
    pub edges: Cow<'a, [[i32; 2]]>,
    /// `faces_num + 1` offsets into the corner arrays.
    pub face_offsets: Cow<'a, [i32]>,
    pub corner_verts: Cow<'a, [i32]>,
    pub corner_edges: Cow<'a, [i32]>,
    /// Per face: flat shaded. `None` means every face is smooth.
    pub sharp_faces: Option<Vec<bool>>,
    /// Per face: material slot. `None` means slot 0 everywhere.
    pub material_indices: Option<Cow<'a, [i32]>>,
    /// Material ID blocks per slot (`None` for an empty slot).
    pub materials: Vec<Option<u32>>,
    pub format: MeshFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshError(pub String);

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mesh: {}", self.0)
    }
}

impl std::error::Error for MeshError {}

fn count(me: &StructRef<'_>, name: &str) -> usize {
    me.int(name).and_then(|n| usize::try_from(n).ok()).unwrap_or(0)
}

/// Reads member `field` of every struct in a legacy struct-array block, as `N` plain values
/// of 4 bytes each (`f32` or `u32`/`i32` bit patterns).
fn legacy_field<const N: usize>(block: &BlockRef<'_>, field: &str, n: usize) -> Option<Vec<[u32; N]>> {
    let st = block.sdna_struct()?;
    let m = st.member(field)?;
    if m.elem_size != 4 || m.array_len < N {
        return None;
    }
    let data = block.data();
    let mut out = Vec::with_capacity(n);
    for i in 0..n.min(block.count()) {
        let at = i * st.size + m.offset;
        let mut v = [0u32; N];
        for (k, x) in v.iter_mut().enumerate() {
            let b: [u8; 4] = data.get(at + 4 * k..at + 4 * k + 4)?.try_into().ok()?;
            *x = u32::from_le_bytes(b);
        }
        out.push(v);
    }
    Some(out)
}

/// Reads a small integer member (char/short/int) of every struct in a legacy block.
fn legacy_int(block: &BlockRef<'_>, field: &str, n: usize) -> Option<Vec<i64>> {
    (0..n.min(block.count())).map(|i| block.get(i).and_then(|s| s.int(field))).collect()
}

fn truncated<T: Clone>(c: Cow<'_, [T]>, n: usize) -> Cow<'_, [T]> {
    match c {
        Cow::Borrowed(s) => Cow::Borrowed(s.get(..n.min(s.len())).unwrap_or(s)),
        Cow::Owned(mut v) => {
            v.truncate(n);
            Cow::Owned(v)
        }
    }
}

impl<'a> Mesh<'a> {
    /// Reads the mesh in the ID block `block` (code `ME`).
    pub fn read(block: BlockRef<'a>) -> Result<Self, MeshError> {
        let file: &'a BlendFile = block.file;
        let me = block.first().ok_or_else(|| MeshError("not a mesh block".into()))?;
        if me.st.name != "Mesh" {
            return Err(MeshError(format!("block holds {}, not Mesh", me.st.name)));
        }
        let name = block.id_name();
        let verts_num = count(&me, "totvert");
        let edges_num = count(&me, "totedge");
        let faces_num = count(&me, "totpoly");
        let corners_num = count(&me, "totloop");
        let mut legacy = 0;
        let mut modern = 0;

        // Positions: the "position" attribute (3.5 on), else MVert.co.
        let positions: Cow<'a, [[f32; 3]]> =
            if let Some(l) = customdata::find_layer(&me, "vdata", cd::PROP_FLOAT3, Some("position")) {
                modern += 1;
                truncated(cast_slice(l.block.data()), verts_num)
            } else if let Some(b) = customdata::find_attribute(&me, "position") {
                modern += 1;
                truncated(cast_slice(b.data()), verts_num)
            } else if let Some(b) =
                customdata::find_layer(&me, "vdata", cd::MVERT, None).map(|l| l.block).or_else(|| me.deref("mvert"))
            {
                legacy += 1;
                let co = legacy_field::<3>(&b, "co", verts_num).ok_or_else(|| MeshError("bad MVert".into()))?;
                Cow::Owned(co.into_iter().map(|c| c.map(f32::from_bits)).collect())
            } else if verts_num == 0 {
                Cow::Owned(Vec::new())
            } else {
                return Err(MeshError(format!("{name}: no vertex positions")));
            };

        // Edges: ".edge_verts" (4.0 on), else MEdge.v1/v2.
        let edges: Cow<'a, [[i32; 2]]> =
            if let Some(l) = customdata::find_layer(&me, "edata", cd::PROP_INT32_2D, Some(".edge_verts")) {
                modern += 1;
                truncated(cast_slice(l.block.data()), edges_num)
            } else if let Some(b) =
                customdata::find_layer(&me, "edata", cd::MEDGE, None).map(|l| l.block).or_else(|| me.deref("medge"))
            {
                legacy += 1;
                let v1 = legacy_field::<1>(&b, "v1", edges_num).ok_or_else(|| MeshError("bad MEdge".into()))?;
                let v2 = legacy_field::<1>(&b, "v2", edges_num).ok_or_else(|| MeshError("bad MEdge".into()))?;
                Cow::Owned(v1.iter().zip(&v2).map(|(a, b)| [a[0] as i32, b[0] as i32]).collect())
            } else {
                Cow::Owned(Vec::new())
            };

        // Corners: ".corner_vert"/".corner_edge" (3.6 on), else MLoop.v/e.
        let (corner_verts, corner_edges): (Cow<'a, [i32]>, Cow<'a, [i32]>) =
            if let Some(l) = customdata::find_layer(&me, "ldata", cd::PROP_INT32, Some(".corner_vert")) {
                modern += 1;
                let cv = truncated(cast_slice(l.block.data()), corners_num);
                let ce = customdata::find_layer(&me, "ldata", cd::PROP_INT32, Some(".corner_edge"))
                    .map(|l| truncated(cast_slice(l.block.data()), corners_num))
                    .unwrap_or(Cow::Owned(Vec::new()));
                (cv, ce)
            } else if let Some(b) =
                customdata::find_layer(&me, "ldata", cd::MLOOP, None).map(|l| l.block).or_else(|| me.deref("mloop"))
            {
                legacy += 1;
                let v = legacy_field::<1>(&b, "v", corners_num).ok_or_else(|| MeshError("bad MLoop".into()))?;
                let e = legacy_field::<1>(&b, "e", corners_num).ok_or_else(|| MeshError("bad MLoop".into()))?;
                (
                    Cow::Owned(v.into_iter().map(|x| x[0] as i32).collect()),
                    Cow::Owned(e.into_iter().map(|x| x[0] as i32).collect()),
                )
            } else {
                (Cow::Owned(Vec::new()), Cow::Owned(Vec::new()))
            };

        // Faces: the offsets array (3.6 on), else MPoly.loopstart/totloop.
        let mpoly =
            customdata::find_layer(&me, "pdata", cd::MPOLY, None).map(|l| l.block).or_else(|| me.deref("mpoly"));
        let face_offsets: Cow<'a, [i32]> = if let Some(b) = me.deref("poly_offset_indices") {
            modern += 1;
            truncated(cast_slice(b.data()), faces_num + 1)
        } else if let Some(b) = &mpoly {
            legacy += 1;
            let start = legacy_field::<1>(b, "loopstart", faces_num).ok_or_else(|| MeshError("bad MPoly".into()))?;
            let total = legacy_field::<1>(b, "totloop", faces_num).ok_or_else(|| MeshError("bad MPoly".into()))?;
            let mut offs: Vec<i32> = start.iter().map(|s| s[0] as i32).collect();
            let end = start.last().zip(total.last()).map_or(0, |(s, t)| s[0] as i32 + t[0] as i32);
            offs.push(end);
            Cow::Owned(offs)
        } else if faces_num == 0 {
            Cow::Owned(vec![0])
        } else {
            return Err(MeshError(format!("{name}: no face offsets")));
        };

        // Flat/smooth: "sharp_face" (3.6/4.0 on), else MPoly.flag's smooth bit, else all smooth.
        let sharp_faces = if let Some(l) = customdata::find_layer(&me, "pdata", cd::PROP_BOOL, Some("sharp_face")) {
            let d = l.block.data();
            // A single stored value stands for every face.
            if d.len() < faces_num {
                Some(vec![d.first().is_some_and(|&b| b != 0); faces_num])
            } else {
                Some(d.iter().take(faces_num).map(|&b| b != 0).collect())
            }
        } else if let Some(b) = &mpoly {
            const ME_SMOOTH: i64 = 1;
            legacy_int(b, "flag", faces_num).map(|f| f.into_iter().map(|x| x & ME_SMOOTH == 0).collect())
        } else {
            None
        };

        // Material slots: "material_index" (3.4 on), else MPoly.mat_nr.
        let material_indices =
            if let Some(l) = customdata::find_layer(&me, "pdata", cd::PROP_INT32, Some("material_index")) {
                let v: Cow<'a, [i32]> = cast_slice(l.block.data());
                // A single stored value stands for every face.
                if v.len() < faces_num {
                    Some(Cow::Owned(vec![v.first().copied().unwrap_or(0); faces_num]))
                } else {
                    Some(truncated(v, faces_num))
                }
            } else if let Some(b) = &mpoly {
                legacy_int(b, "mat_nr", faces_num).map(|v| Cow::Owned(v.into_iter().map(|x| x as i32).collect()))
            } else {
                None
            };

        let materials = material_slots(file, &me, "mat", count(&me, "totcol"));
        let format = match (modern, legacy) {
            (_, 0) => MeshFormat::Attributes,
            (0, _) => MeshFormat::Legacy,
            _ => MeshFormat::Mixed,
        };
        let mesh = Mesh {
            name,
            block: block.index,
            positions,
            edges,
            face_offsets,
            corner_verts,
            corner_edges,
            sharp_faces,
            material_indices,
            materials,
            format,
        };
        mesh.check_counts(verts_num, edges_num, faces_num, corners_num)?;
        Ok(mesh)
    }

    fn check_counts(&self, verts: usize, edges: usize, faces: usize, corners: usize) -> Result<(), MeshError> {
        let short = |what: &str, got: usize, want: usize| {
            Err(MeshError(format!("{}: {what} has {got} entries, header says {want}", self.name)))
        };
        if self.positions.len() != verts {
            return short("positions", self.positions.len(), verts);
        }
        if !self.edges.is_empty() && self.edges.len() != edges {
            return short("edges", self.edges.len(), edges);
        }
        if self.face_offsets.len() != faces + 1 {
            return short("face offsets", self.face_offsets.len(), faces + 1);
        }
        if self.corner_verts.len() != corners {
            return short("corner verts", self.corner_verts.len(), corners);
        }
        Ok(())
    }

    #[must_use]
    pub fn verts_num(&self) -> usize {
        self.positions.len()
    }

    #[must_use]
    pub fn faces_num(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    #[must_use]
    pub fn corners_num(&self) -> usize {
        self.corner_verts.len()
    }

    /// The corner range of face `f`, clamped to the corner arrays.
    #[must_use]
    pub fn face(&self, f: usize) -> std::ops::Range<usize> {
        let n = self.corner_verts.len();
        let a = self.face_offsets.get(f).map_or(0, |&x| (x.max(0) as usize).min(n));
        let b = self.face_offsets.get(f + 1).map_or(a, |&x| (x.max(0) as usize).min(n));
        a..b.max(a)
    }

    /// The position of vertex `v` (the origin for a bad index).
    #[inline]
    #[must_use]
    pub fn position(&self, v: i32) -> [f32; 3] {
        usize::try_from(v).ok().and_then(|v| self.positions.get(v)).copied().unwrap_or([0.0; 3])
    }

    #[must_use]
    pub fn is_sharp(&self, f: usize) -> bool {
        self.sharp_faces.as_ref().is_some_and(|s| s.get(f).copied().unwrap_or(false))
    }

    #[must_use]
    pub fn material_index(&self, f: usize) -> i32 {
        self.material_indices.as_ref().and_then(|m| m.get(f).copied()).unwrap_or(0)
    }
}

/// The material ID blocks of a `Material **` array member with `n` slots.
#[must_use]
pub fn material_slots(file: &BlendFile, owner: &StructRef<'_>, member: &str, n: usize) -> Vec<Option<u32>> {
    let Some(arr) = owner.deref(member) else { return vec![None; n] };
    let ps = file.header.pointer_size;
    let data = arr.data();
    (0..n)
        .map(|i| {
            let at = i * ps;
            let ptr = if ps == 8 {
                u64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?)
            } else {
                u64::from(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
            };
            file.resolve(arr.scope(), ptr).map(|b| b.index)
        })
        .collect()
}
