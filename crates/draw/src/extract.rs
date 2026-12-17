// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Turning a mesh into GPU-ready vertex and index arrays for the solid view (the job of the
//! original's `draw_cache_extract_mesh`), in parallel.
//!
//! Like the original, flat-shaded faces get one vertex per corner carrying the face normal, and
//! normals are quantized to the original's default 10-bit precision so shading matches. Unlike
//! the original, a mesh whose faces are all smooth gets one vertex per *vertex* (shared through
//! the index buffer), which cuts vertex memory by about 4x on quad meshes.

use blenkernel::Mesh;
use blenkernel::mesh_normals::{face_normals, vert_normals};
use blenkernel::mesh_tessellate::{corner_tris, tri_offsets};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::ops::Range;
use std::time::{Duration, Instant};

/// One vertex: position and normal (snorm16 holding a 10-bit-quantized unit vector).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nor: [i16; 4],
}

/// The original's default 10-bit normal (`int1010102_norm`), stored as snorm16.
#[inline]
#[must_use]
pub fn pack_normal(n: [f32; 3]) -> [i16; 4] {
    let q = |x: f32| {
        // The original converts by truncation, not rounding (`NormalizedIntVecBase`).
        let i10 = (x * 511.0).clamp(-512.0, 511.0).trunc();
        (i10 / 511.0 * 32767.0).round() as i16
    };
    [q(n[0]), q(n[1]), q(n[2]), 0]
}

/// The arrays for one mesh.
#[derive(Debug, Default, Clone)]
pub struct MeshBatch {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Index ranges per material slot.
    pub material_ranges: Vec<Range<u32>>,
    /// Whether vertices are per mesh vertex (all faces smooth) rather than per corner.
    pub shared_vertices: bool,
    pub timings: ExtractTimings,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ExtractTimings {
    pub normals: Duration,
    pub tessellate: Duration,
    pub buffers: Duration,
}

/// Builds the batch for `mesh` with `slots` material slots (at least 1).
#[must_use]
pub fn extract(mesh: &Mesh<'_>, slots: usize) -> MeshBatch {
    let slots = slots.max(1);
    let t0 = Instant::now();
    let fnor = face_normals(mesh);
    let all_smooth = mesh.sharp_faces.as_ref().is_none_or(|s| s.iter().all(|&x| !x));
    let any_smooth = mesh.sharp_faces.as_ref().is_none_or(|s| s.iter().any(|&x| !x));
    let vnor = if any_smooth { vert_normals(mesh, &fnor) } else { Vec::new() };
    let normals = t0.elapsed();

    let t1 = Instant::now();
    let tris = corner_tris(mesh, &fnor);
    let tessellate = t1.elapsed();

    let t2 = Instant::now();
    let vertices: Vec<Vertex> = if all_smooth {
        mesh.positions.par_iter().zip(vnor.par_iter()).map(|(p, n)| Vertex { pos: *p, nor: pack_normal(*n) }).collect()
    } else {
        let c2f = blenkernel::mesh_normals::corner_to_face(mesh);
        (0..mesh.corners_num())
            .into_par_iter()
            .map(|c| {
                let v = mesh.corner_verts.get(c).copied().unwrap_or(0);
                let f = c2f.get(c).copied().unwrap_or(0) as usize;
                let n = if mesh.is_sharp(f) {
                    fnor.get(f).copied().unwrap_or([0.0, 0.0, 1.0])
                } else {
                    usize::try_from(v).ok().and_then(|v| vnor.get(v)).copied().unwrap_or([0.0, 0.0, 1.0])
                };
                Vertex { pos: mesh.position(v), nor: pack_normal(n) }
            })
            .collect()
    };
    let corner_index = |c: u32| -> u32 {
        if all_smooth { mesh.corner_verts.get(c as usize).map_or(0, |&v| v.max(0) as u32) } else { c }
    };

    // Sort triangles into material slots (stable, so each slot keeps face order). Face `f`'s
    // triangles are `tri_offsets[f]..tri_offsets[f + 1]`.
    let slot_of_face = |f: usize| (mesh.material_index(f).max(0) as usize).min(slots - 1);
    let mut counts = vec![0u32; slots];
    let offs = if slots > 1 { tri_offsets(mesh) } else { Vec::new() };
    if slots > 1 {
        for (f, w) in offs.windows(2).enumerate() {
            if let [a, b] = *w
                && let Some(c) = counts.get_mut(slot_of_face(f))
            {
                *c += b - a;
            }
        }
    } else if let Some(c) = counts.first_mut() {
        *c = tris.len() as u32;
    }
    let mut starts = Vec::with_capacity(slots);
    let mut acc = 0u32;
    for c in &counts {
        starts.push(acc);
        acc += c;
    }
    let material_ranges: Vec<Range<u32>> = starts.iter().zip(&counts).map(|(&s, &c)| s * 3..(s + c) * 3).collect();
    let mut indices = vec![0u32; tris.len() * 3];
    if slots == 1 {
        indices.par_chunks_mut(3).zip(tris.par_iter()).for_each(|(dst, tri)| {
            dst.copy_from_slice(&tri.map(corner_index));
        });
    } else {
        let mut fill = starts.clone();
        for (f, w) in offs.windows(2).enumerate() {
            let [a, b] = *w else { continue };
            let Some(slot) = fill.get_mut(slot_of_face(f)) else { continue };
            for tri in tris.get(a as usize..b as usize).unwrap_or(&[]) {
                let at = *slot as usize * 3;
                if let Some(dst) = indices.get_mut(at..at + 3) {
                    dst.copy_from_slice(&tri.map(corner_index));
                }
                *slot += 1;
            }
        }
    }
    let buffers = t2.elapsed();
    MeshBatch {
        vertices,
        indices,
        material_ranges,
        shared_vertices: all_smooth,
        timings: ExtractTimings { normals, tessellate, buffers },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blenkernel::mesh::MeshFormat;
    use std::borrow::Cow;

    /// Two quads side by side; face 0 uses slot 1, face 1 slot 0.
    fn two_quads(sharp: Option<Vec<bool>>) -> Mesh<'static> {
        Mesh {
            name: "two quads".into(),
            block: 0,
            positions: Cow::Owned(vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
            ]),
            edges: Cow::Owned(Vec::new()),
            face_offsets: Cow::Owned(vec![0, 4, 8]),
            corner_verts: Cow::Owned(vec![0, 1, 4, 3, 1, 2, 5, 4]),
            corner_edges: Cow::Owned(Vec::new()),
            sharp_faces: sharp,
            material_indices: Some(Cow::Owned(vec![1, 0])),
            materials: Vec::new(),
            format: MeshFormat::Attributes,
        }
    }

    #[test]
    fn smooth_meshes_share_vertices_and_sort_by_slot() {
        let b = extract(&two_quads(None), 2);
        assert!(b.shared_vertices);
        assert_eq!(b.vertices.len(), 6);
        assert_eq!(b.material_ranges, vec![0..6, 6..12]);
        // Slot 0 holds face 1's triangles, slot 1 face 0's, as vertex indices.
        assert_eq!(b.indices, vec![1, 2, 5, 1, 5, 4, 0, 1, 4, 0, 4, 3]);
        assert!(b.vertices.iter().all(|v| v.nor == [0, 0, 32767, 0]));
    }

    #[test]
    fn flat_faces_get_a_vertex_per_corner() {
        let b = extract(&two_quads(Some(vec![true, false])), 1);
        assert!(!b.shared_vertices);
        assert_eq!(b.vertices.len(), 8);
        assert_eq!(b.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
    }

    #[test]
    fn normals_pack_at_ten_bits() {
        assert_eq!(pack_normal([0.0, 0.0, 1.0]), [0, 0, 32767, 0]);
        let p = pack_normal([0.5, -0.5, 0.0]);
        // 0.5 * 511 = 255.5, truncated to 255.
        assert_eq!(p[0], (255.0f32 / 511.0 * 32767.0).round() as i16);
        assert_eq!(p[1], -p[0]);
    }
}
