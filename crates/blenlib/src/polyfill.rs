// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Triangulating a polygon (n-gon) for drawing.
//!
//! Not yet a port: the original's `BLI_polyfill_calc` (ear clipping with a 2D kd-tree and
//! concave-corner tracking) is planned; until then this is a plain ear clipper that gives the
//! same triangles for convex faces and a valid fill for concave ones.

use crate::{Float3, cross_v3, dot_v3, normalize_v3};

/// Projects `points` onto the plane with normal `n`, in a basis where the polygon winds
/// counter-clockwise when `n` faces the viewer.
#[must_use]
pub fn project_to_plane(points: &[Float3], n: Float3) -> Vec<[f32; 2]> {
    let (n, _) = normalize_v3(n);
    // Any vector not parallel to n.
    let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let (u, _) = normalize_v3(cross_v3(helper, n));
    let v = cross_v3(n, u);
    points.iter().map(|p| [dot_v3(*p, u), dot_v3(*p, v)]).collect()
}

fn cross2(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn point_in_tri(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    cross2(a, b, p) >= 0.0 && cross2(b, c, p) >= 0.0 && cross2(c, a, p) >= 0.0
}

/// Ear-clips the polygon `coords` (any winding) into `coords.len() - 2` triangles of indices
/// into `coords`, appended to `out`. Always emits exactly `n - 2` triangles (degenerate input
/// falls back to a fan) so face and triangle counts stay in step.
pub fn polyfill_2d(coords: &[[f32; 2]], out: &mut Vec<[u32; 3]>) {
    let n = coords.len();
    if n < 3 {
        return;
    }
    let area: f32 = (0..n)
        .map(|i| {
            let a = coords.get(i).copied().unwrap_or_default();
            let b = coords.get((i + 1) % n).copied().unwrap_or_default();
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if area < 0.0 {
        idx.reverse();
    }
    let at = |i: u32| coords.get(i as usize).copied().unwrap_or_default();
    let mut guard = 0usize;
    let mut i = 0usize;
    while idx.len() > 3 {
        let m = idx.len();
        let (Some(&ia), Some(&ib), Some(&ic)) = (idx.get((i + m - 1) % m), idx.get(i % m), idx.get((i + 1) % m)) else {
            break;
        };
        let (a, b, c) = (at(ia), at(ib), at(ic));
        let convex = cross2(a, b, c) > 0.0;
        let ear = convex && idx.iter().all(|&o| o == ia || o == ib || o == ic || !point_in_tri(at(o), a, b, c));
        if ear {
            let tri = if area < 0.0 { [ic, ib, ia] } else { [ia, ib, ic] };
            out.push(tri);
            idx.remove(i % m);
            guard = 0;
        } else {
            i += 1;
            guard += 1;
            if guard > m {
                // No ear found (self-intersecting or degenerate): fan the rest.
                break;
            }
        }
    }
    if let Some(&first) = idx.first() {
        for w in idx.windows(2).skip(1) {
            if let [b, c] = *w {
                out.push(if area < 0.0 { [c, b, first] } else { [first, b, c] });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_convex_and_concave() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut out = Vec::new();
        polyfill_2d(&square, &mut out);
        assert_eq!(out.len(), 2);
        // An L shape (concave) and the same clockwise.
        let l = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]];
        out.clear();
        polyfill_2d(&l, &mut out);
        assert_eq!(out.len(), 4);
        let area: f32 = out.iter().map(|t| cross2(l[t[0] as usize], l[t[1] as usize], l[t[2] as usize]) / 2.0).sum();
        assert!((area - 3.0).abs() < 1e-5);
        let mut rev = l;
        rev.reverse();
        out.clear();
        polyfill_2d(&rev, &mut out);
        assert_eq!(out.len(), 4);
    }
}
