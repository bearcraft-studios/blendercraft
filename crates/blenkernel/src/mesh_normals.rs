// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenkernel/intern/mesh_normals.cc (v5.3.1): face normals by
// Newell's method and vertex normals as the corner-angle weighted sum of face normals, gathered
// per vertex so the summation order (and so the result) is the same as the original's.

use crate::Mesh;
use crate::mesh_tessellate::split_by_face_blocks;
use blenlib::math_geom::{normal_poly_newell, safe_acos_approx};
use blenlib::{add_v3, dot_v3, mul_v3_fl, normalize_v3, sub_v3};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Faces per parallel task, as the original's grain size.
const GRAIN: usize = 1024;

/// `normals_calc_faces`.
#[must_use]
pub fn face_normals(mesh: &Mesh<'_>) -> Vec<[f32; 3]> {
    (0..mesh.faces_num())
        .into_par_iter()
        .with_min_len(GRAIN)
        .map(|f| {
            let range = mesh.face(f);
            let cv = mesh.corner_verts.get(range).unwrap_or(&[]);
            let last = cv.last().map_or([0.0; 3], |&v| mesh.position(v));
            normal_poly_newell(cv.iter().map(|&v| mesh.position(v)), last)
        })
        .collect()
}

/// For each corner, its face (filled in parallel, a block of faces per task).
#[must_use]
pub fn corner_to_face(mesh: &Mesh<'_>) -> Vec<u32> {
    let mut out = vec![0u32; mesh.corners_num()];
    let start = |f: usize| if f >= mesh.faces_num() { mesh.corners_num() } else { mesh.face(f).start };
    split_by_face_blocks(&mut out, mesh.faces_num(), start).into_par_iter().for_each(|(faces, dst)| {
        let base = start(faces.start);
        for f in faces {
            let r = mesh.face(f);
            if let (Some(a), Some(b)) = (r.start.checked_sub(base), r.end.checked_sub(base))
                && let Some(s) = dst.get_mut(a..b)
            {
                s.fill(f as u32);
            }
        }
    });
    out
}

/// The corners around each vertex, as offsets and items (`build_vert_to_corner_map`). Counted
/// and filled in parallel with atomics, so the order inside a vertex's group is arbitrary;
/// [`vert_normals`] sorts each group before summing.
#[must_use]
pub fn vert_to_corner_map(mesh: &Mesh<'_>) -> (Vec<u32>, Vec<u32>) {
    let n = mesh.verts_num();
    let counts: Vec<AtomicU32> = (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect();
    mesh.corner_verts.par_iter().for_each(|&v| {
        if let Some(c) = usize::try_from(v).ok().and_then(|v| counts.get(v)) {
            c.fetch_add(1, Ordering::Relaxed);
        }
    });
    let mut offsets = Vec::with_capacity(n + 1);
    let mut at = 0u32;
    offsets.push(0);
    for c in &counts {
        at += c.load(Ordering::Relaxed);
        offsets.push(at);
    }
    let cursor: Vec<AtomicU32> = offsets.par_iter().take(n).map(|&o| AtomicU32::new(o)).collect();
    let items: Vec<AtomicU32> = (0..at as usize).into_par_iter().map(|_| AtomicU32::new(0)).collect();
    mesh.corner_verts.par_iter().enumerate().for_each(|(corner, &v)| {
        if let Some(cur) = usize::try_from(v).ok().and_then(|v| cursor.get(v)) {
            let slot = cur.fetch_add(1, Ordering::Relaxed) as usize;
            if let Some(item) = items.get(slot) {
                item.store(corner as u32, Ordering::Relaxed);
            }
        }
    });
    (offsets, items.into_par_iter().map(AtomicU32::into_inner).collect())
}

/// `normals_calc_verts`: each vertex's normal is the sum of its faces' normals weighted by the
/// face's angle at the vertex; a vertex with no faces points away from the origin.
#[must_use]
pub fn vert_normals(mesh: &Mesh<'_>, face_normals: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let (offsets, items) = vert_to_corner_map(mesh);
    let c2f = corner_to_face(mesh);
    (0..mesh.verts_num())
        .into_par_iter()
        .with_min_len(GRAIN)
        .map(|v| {
            let pos = mesh.positions.get(v).copied().unwrap_or([0.0; 3]);
            let a = offsets.get(v).copied().unwrap_or(0) as usize;
            let b = offsets.get(v + 1).copied().unwrap_or(0) as usize;
            let corners = items.get(a..b).unwrap_or(&[]);
            if corners.is_empty() {
                return normalize_v3(pos).0;
            }
            // Sum in corner (and so face) order, as the original's face map gives.
            let mut sorted_buf = [0u32; 16];
            let mut sorted_vec = Vec::new();
            let sorted: &[u32] = if let Some(buf) = sorted_buf.get_mut(..corners.len()) {
                buf.copy_from_slice(corners);
                buf.sort_unstable();
                buf
            } else {
                sorted_vec.extend_from_slice(corners);
                sorted_vec.sort_unstable();
                &sorted_vec
            };
            let mut sum = [0.0f32; 3];
            for &c in sorted {
                let c = c as usize;
                let f = c2f.get(c).copied().unwrap_or(0) as usize;
                let range = mesh.face(f);
                let prev = if c == range.start { range.end.saturating_sub(1) } else { c - 1 };
                let next = if c + 1 >= range.end { range.start } else { c + 1 };
                let pv = mesh.corner_verts.get(prev).map_or(pos, |&x| mesh.position(x));
                let nv = mesh.corner_verts.get(next).map_or(pos, |&x| mesh.position(x));
                let dir_prev = normalize_v3(sub_v3(pv, pos)).0;
                let dir_next = normalize_v3(sub_v3(nv, pos)).0;
                let factor = safe_acos_approx(dot_v3(dir_prev, dir_next));
                let fnor = face_normals.get(f).copied().unwrap_or([0.0, 0.0, 1.0]);
                sum = add_v3(sum, mul_v3_fl(fnor, factor));
            }
            normalize_v3(sum).0
        })
        .collect()
}
