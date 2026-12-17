// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenlib/intern/math_rotation_c.cc (v5.3.1): quaternions, euler
// angles in the six rotation orders and axis-angle, to 3x3 matrices.

use crate::{Float3, Float3x3, normalize_v3};

/// `normalize_qt_qt`: `[w, x, y, z]` scaled to unit length. A zero quaternion becomes
/// `[0, 1, 0, 0]`, exactly as the original does.
#[must_use]
pub fn normalize_qt(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len != 0.0 {
        let f = 1.0 / len;
        [q[0] * f, q[1] * f, q[2] * f, q[3] * f]
    } else {
        [0.0, 1.0, 0.0, 0.0]
    }
}

/// `quat_to_mat3`, computed in double precision as the original.
#[must_use]
pub fn quat_to_mat3(q: [f32; 4]) -> Float3x3 {
    let s2 = std::f64::consts::SQRT_2;
    let q0 = s2 * f64::from(q[0]);
    let q1 = s2 * f64::from(q[1]);
    let q2 = s2 * f64::from(q[2]);
    let q3 = s2 * f64::from(q[3]);
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    Float3x3([
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32],
    ])
}

/// Euler rotation orders, as the original's `eEulerRotationOrders` (1 = XYZ ... 6 = ZYX).
/// The table holds `(i, j, k, parity)`.
const ROT_ORDERS: [([usize; 3], bool); 6] = [
    ([0, 1, 2], false), // XYZ
    ([0, 2, 1], true),  // XZY
    ([1, 0, 2], true),  // YXZ
    ([1, 2, 0], false), // YZX
    ([2, 0, 1], false), // ZXY
    ([2, 1, 0], true),  // ZYX
];

/// `eulO_to_mat3`: euler angles in the given order (1..=6; anything else is read as XYZ, like
/// the original's `get_rotation_order_info` asserting on bad input).
#[must_use]
pub fn eulo_to_mat3(e: Float3, order: i32) -> Float3x3 {
    let idx = usize::try_from(order - 1).ok().filter(|i| *i < 6).unwrap_or(0);
    let ([i, j, k], parity) = ROT_ORDERS.get(idx).copied().unwrap_or(([0, 1, 2], false));
    let get = |a: usize| f64::from(e.get(a).copied().unwrap_or(0.0));
    let (ti, tj, th) = if parity { (-get(i), -get(j), -get(k)) } else { (get(i), get(j), get(k)) };
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let cc = ci * ch;
    let cs = ci * sh;
    let sc = si * ch;
    let ss = si * sh;
    let mut m = [[0.0f32; 3]; 3];
    let mut set = |c: usize, r: usize, v: f64| {
        if let Some(x) = m.get_mut(c).and_then(|col| col.get_mut(r)) {
            *x = v as f32;
        }
    };
    set(i, i, cj * ch);
    set(j, i, sj * sc - cs);
    set(k, i, sj * cc + ss);
    set(i, j, cj * sh);
    set(j, j, sj * ss + cc);
    set(k, j, sj * cs - sc);
    set(i, k, -sj);
    set(j, k, cj * si);
    set(k, k, cj * ci);
    Float3x3(m)
}

/// `axis_angle_to_mat3`: a zero axis gives the identity.
#[must_use]
pub fn axis_angle_to_mat3(axis: Float3, angle: f32) -> Float3x3 {
    let (nor, len) = normalize_v3(axis);
    if len == 0.0 {
        return Float3x3::IDENTITY;
    }
    axis_angle_normalized_to_mat3(nor, angle.sin(), angle.cos())
}

/// `axis_angle_normalized_to_mat3_ex`.
#[must_use]
pub fn axis_angle_normalized_to_mat3(axis: Float3, angle_sin: f32, angle_cos: f32) -> Float3x3 {
    let ico = 1.0 - angle_cos;
    let nsi = [axis[0] * angle_sin, axis[1] * angle_sin, axis[2] * angle_sin];
    let n_00 = (axis[0] * axis[0]) * ico;
    let n_01 = (axis[0] * axis[1]) * ico;
    let n_11 = (axis[1] * axis[1]) * ico;
    let n_02 = (axis[0] * axis[2]) * ico;
    let n_12 = (axis[1] * axis[2]) * ico;
    let n_22 = (axis[2] * axis[2]) * ico;
    Float3x3([
        [n_00 + angle_cos, n_01 + nsi[2], n_02 - nsi[1]],
        [n_01 - nsi[2], n_11 + angle_cos, n_12 + nsi[0]],
        [n_02 + nsi[1], n_12 - nsi[0], n_22 + angle_cos],
    ])
}

/// `axis_angle_to_mat4_single` for one of `'X'`, `'Y'`, `'Z'`.
#[must_use]
pub fn axis_angle_single_to_mat3(axis: char, angle: f32) -> Float3x3 {
    let (s, c) = angle.sin_cos();
    match axis {
        'X' => Float3x3([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]),
        'Y' => Float3x3([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]),
        _ => Float3x3([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Float3x3, b: Float3x3) -> bool {
        a.0.iter().flatten().zip(b.0.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6)
    }

    #[test]
    fn identity_rotations() {
        assert!(close(quat_to_mat3([1.0, 0.0, 0.0, 0.0]), Float3x3::IDENTITY));
        for order in 1..=6 {
            assert!(close(eulo_to_mat3([0.0; 3], order), Float3x3::IDENTITY));
        }
        assert!(close(axis_angle_to_mat3([0.0; 3], 1.0), Float3x3::IDENTITY));
    }

    #[test]
    fn xyz_euler_matches_axis_products() {
        // XYZ order: R = Rz * Ry * Rx.
        let e = [0.3, 0.2, 0.1];
        let rx = axis_angle_single_to_mat3('X', e[0]);
        let ry = axis_angle_single_to_mat3('Y', e[1]);
        let rz = axis_angle_single_to_mat3('Z', e[2]);
        assert!(close(eulo_to_mat3(e, 1), rz.mul(&ry).mul(&rx)));
        // XZY order: R = Ry * Rz * Rx.
        assert!(close(eulo_to_mat3(e, 2), ry.mul(&rz).mul(&rx)));
    }

    #[test]
    fn quaternion_matches_axis_angle() {
        let angle = 0.7f32;
        let q = [(angle / 2.0).cos(), 0.0, 0.0, (angle / 2.0).sin()];
        assert!(close(quat_to_mat3(q), axis_angle_to_mat3([0.0, 0.0, 1.0], angle)));
        assert_eq!(normalize_qt([0.0; 4]), [0.0, 1.0, 0.0, 0.0]);
    }
}
