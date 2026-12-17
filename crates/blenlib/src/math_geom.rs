// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenlib/intern/math_geom.cc, math_vector_inline.cc and
// BLI_math_base.hh (v5.3.1): face normals, the quad split test and the fast arc cosine the
// vertex normals use.

use crate::{Float3, cross_v3, dot_v3, normalize_v3, sub_v3};

/// `normal_tri_v3`.
#[must_use]
pub fn normal_tri_v3(v1: Float3, v2: Float3, v3: Float3) -> Float3 {
    let n1 = sub_v3(v1, v2);
    let n2 = sub_v3(v2, v3);
    normalize_v3(cross_v3(n1, n2)).0
}

/// `normal_quad_v3`: the cross product of the diagonals.
#[must_use]
pub fn normal_quad_v3(v1: Float3, v2: Float3, v3: Float3, v4: Float3) -> Float3 {
    let n1 = sub_v3(v1, v3);
    let n2 = sub_v3(v2, v4);
    normalize_v3(cross_v3(n1, n2)).0
}

/// `add_newell_cross_v3_v3v3`: one step of Newell's method.
#[inline]
pub fn add_newell_cross(n: &mut Float3, v_prev: Float3, v_curr: Float3) {
    n[0] += (v_prev[1] - v_curr[1]) * (v_prev[2] + v_curr[2]);
    n[1] += (v_prev[2] - v_curr[2]) * (v_prev[0] + v_curr[0]);
    n[2] += (v_prev[0] - v_curr[0]) * (v_prev[1] + v_curr[1]);
}

/// The mesh code's `normal_calc_ngon`: Newell's method over a face's corners; a degenerate face
/// gets `+Z`.
#[must_use]
pub fn normal_poly_newell(mut corners: impl Iterator<Item = Float3>, last: Float3) -> Float3 {
    let mut n = [0.0f32; 3];
    let mut prev = last;
    for curr in corners.by_ref() {
        add_newell_cross(&mut n, prev, curr);
        prev = curr;
    }
    let (r, len) = normalize_v3(n);
    if len == 0.0 { [0.0, 0.0, 1.0] } else { r }
}

/// `is_quad_flip_v3_first_third_fast`: whether splitting a quad on its 0-2 diagonal would make
/// the two triangles face opposite ways.
#[must_use]
pub fn is_quad_flip_first_third(v1: Float3, v2: Float3, v3: Float3, v4: Float3) -> bool {
    let d_12 = sub_v3(v2, v1);
    let d_13 = sub_v3(v3, v1);
    let d_14 = sub_v3(v4, v1);
    let cross_a = cross_v3(d_12, d_13);
    let cross_b = cross_v3(d_14, d_13);
    dot_v3(cross_a, cross_b) > 0.0
}

/// `math::safe_acos_approx`: a fast arc cosine, clamped, as the vertex normals weigh corners.
#[must_use]
pub fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt() * (std::f32::consts::FRAC_PI_2 + m * (-0.21330099 + m * (0.07798048 + m * -0.02164095)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_point_up_for_ccw_faces() {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [1.0, 1.0, 0.0];
        let d = [0.0, 1.0, 0.0];
        assert_eq!(normal_tri_v3(a, b, c), [0.0, 0.0, 1.0]);
        assert_eq!(normal_quad_v3(a, b, c, d), [0.0, 0.0, 1.0]);
        let n = normal_poly_newell([a, b, c, d].into_iter(), d);
        assert!((n[2] - 1.0).abs() < 1e-6);
        assert!(!is_quad_flip_first_third(a, b, c, d));
    }

    #[test]
    fn acos_approx_is_close() {
        for i in -100..=100 {
            let x = i as f32 / 100.0;
            assert!((safe_acos_approx(x) - x.acos()).abs() < 1e-4, "{x}");
        }
    }
}
