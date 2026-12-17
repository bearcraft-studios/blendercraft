// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenlib/intern/math_matrix_c.cc (v5.3.1): the column-major layout
// (`m[col][row]`), multiplication order and inversion used by the original.

use crate::Float3;

/// A 3x3 matrix, `m[col][row]` as the original's `float[3][3]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Float3x3(pub [[f32; 3]; 3]);

/// A 4x4 matrix, `m[col][row]` as the original's `float[4][4]`; `m[3]` is the translation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Float4x4(pub [[f32; 4]; 4]);

impl Default for Float3x3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Default for Float4x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Float3x3 {
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    /// `size_to_mat3`: a scale matrix.
    #[must_use]
    pub fn from_scale(s: Float3) -> Self {
        Self([[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]])
    }

    /// `mul_m3_m3m3(r, a, b)`: `r = a * b` (apply `b` first).
    #[must_use]
    pub fn mul(&self, b: &Self) -> Self {
        let a = &self.0;
        let b = &b.0;
        let mut r = [[0.0f32; 3]; 3];
        for (rc, bc) in r.iter_mut().zip(b.iter()) {
            for (row, out) in rc.iter_mut().enumerate() {
                // Column-major: r[col][row] = sum_k a[k][row] * b[col][k].
                *out = a[0].get(row).copied().unwrap_or(0.0) * bc[0]
                    + a[1].get(row).copied().unwrap_or(0.0) * bc[1]
                    + a[2].get(row).copied().unwrap_or(0.0) * bc[2];
            }
        }
        Self(r)
    }

    /// `copy_m4_m3`: the 3x3 part of a 4x4 identity.
    #[must_use]
    pub fn to_4x4(self) -> Float4x4 {
        let m = &self.0;
        Float4x4([
            [m[0][0], m[0][1], m[0][2], 0.0],
            [m[1][0], m[1][1], m[1][2], 0.0],
            [m[2][0], m[2][1], m[2][2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
}

impl Float4x4 {
    pub const IDENTITY: Self =
        Self([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);

    #[must_use]
    pub fn from_cols(c: [[f32; 4]; 4]) -> Self {
        Self(c)
    }

    /// The translation part, `m[3]`.
    #[must_use]
    pub fn location(&self) -> Float3 {
        [self.0[3][0], self.0[3][1], self.0[3][2]]
    }

    /// `mul_m4_m4m4(r, a, b)`: `r = a * b` (apply `b` first).
    #[must_use]
    pub fn mul(&self, b: &Self) -> Self {
        let a = &self.0;
        let mut r = [[0.0f32; 4]; 4];
        for (rc, bc) in r.iter_mut().zip(b.0.iter()) {
            for (row, out) in rc.iter_mut().enumerate() {
                let mut s = 0.0f32;
                for (k, ak) in a.iter().enumerate() {
                    s += ak.get(row).copied().unwrap_or(0.0) * bc.get(k).copied().unwrap_or(0.0);
                }
                *out = s;
            }
        }
        Self(r)
    }

    /// `translate_m4(m, x, y, z)`: `m = m * T(x, y, z)`.
    #[must_use]
    pub fn translated(&self, t: Float3) -> Self {
        let mut r = *self;
        for row in 0..3 {
            let v = self.0[0].get(row).copied().unwrap_or(0.0) * t[0]
                + self.0[1].get(row).copied().unwrap_or(0.0) * t[1]
                + self.0[2].get(row).copied().unwrap_or(0.0) * t[2];
            if let Some(x) = r.0[3].get_mut(row) {
                *x += v;
            }
        }
        r
    }

    /// `mul_m4_v3`: transforms a point.
    #[must_use]
    pub fn transform_point(&self, p: Float3) -> Float3 {
        let m = &self.0;
        [
            m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
            m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
            m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
        ]
    }

    /// `mul_mat3_m4_v3`: transforms a direction (no translation).
    #[must_use]
    pub fn transform_direction(&self, p: Float3) -> Float3 {
        let m = &self.0;
        [
            m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2],
            m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2],
            m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2],
        ]
    }

    #[must_use]
    pub fn transposed(&self) -> Self {
        let m = &self.0;
        let mut r = [[0.0f32; 4]; 4];
        for (c, col) in r.iter_mut().enumerate() {
            for (rw, v) in col.iter_mut().enumerate() {
                *v = m.get(rw).and_then(|x| x.get(c)).copied().unwrap_or(0.0);
            }
        }
        Self(r)
    }

    /// `normalize_m4`: each of the three axes scaled to unit length.
    #[must_use]
    pub fn normalized_axes(&self) -> Self {
        let mut r = *self;
        for col in r.0.iter_mut().take(3) {
            let (n, _) = crate::normalize_v3([col[0], col[1], col[2]]);
            col[0] = n[0];
            col[1] = n[1];
            col[2] = n[2];
        }
        r
    }

    /// `invert_m4_m4`: the inverse, or `None` when the matrix is singular. Gaussian elimination
    /// with partial pivoting, in double precision as the original's `EIG_invert_m4_m4` path.
    #[must_use]
    pub fn inverted(&self) -> Option<Self> {
        // Work on rows of [A | I] in f64.
        let mut a = [[0.0f64; 8]; 4];
        for (r, row) in a.iter_mut().enumerate() {
            for c in 0..4 {
                if let Some(v) = row.get_mut(c) {
                    *v = f64::from(self.0.get(c).and_then(|col| col.get(r)).copied().unwrap_or(0.0));
                }
            }
            if let Some(v) = row.get_mut(4 + r) {
                *v = 1.0;
            }
        }
        for col in 0..4 {
            // Pivot.
            let mut best = col;
            let mut best_abs = 0.0f64;
            for (r, row) in a.iter().enumerate().skip(col) {
                let v = row.get(col).copied().unwrap_or(0.0).abs();
                if v > best_abs {
                    best_abs = v;
                    best = r;
                }
            }
            if best_abs < 1.0e-30 {
                return None;
            }
            a.swap(col, best);
            let pivot_row = *a.get(col)?;
            let p = *pivot_row.get(col)?;
            for (r, row) in a.iter_mut().enumerate() {
                if r == col {
                    for v in row.iter_mut() {
                        *v /= p;
                    }
                    continue;
                }
                let f = row.get(col).copied().unwrap_or(0.0) / p;
                if f != 0.0 {
                    for (v, pv) in row.iter_mut().zip(pivot_row.iter()) {
                        *v -= f * pv;
                    }
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for (c, col) in out.iter_mut().enumerate() {
            for (r, v) in col.iter_mut().enumerate() {
                *v = a.get(r).and_then(|row| row.get(4 + c)).copied().unwrap_or(0.0) as f32;
            }
        }
        Some(Self(out))
    }

    /// The 3x3 normal matrix (inverse transpose of the upper 3x3), for transforming normals.
    #[must_use]
    pub fn normal_matrix(&self) -> Float3x3 {
        let inv = self.inverted().unwrap_or(Self::IDENTITY);
        let t = inv.transposed().0;
        Float3x3([[t[0][0], t[0][1], t[0][2]], [t[1][0], t[1][1], t[1][2]], [t[2][0], t[2][1], t[2][2]]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_round_trips() {
        let m = Float4x4([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [0.0, -1.0, 0.0, 0.0], [1.0, 2.0, 3.0, 1.0]]);
        let i = m.inverted().unwrap();
        let id = m.mul(&i);
        for c in 0..4 {
            for r in 0..4 {
                let e = if c == r { 1.0 } else { 0.0 };
                assert!((id.0[c][r] - e).abs() < 1e-6, "{c} {r} {}", id.0[c][r]);
            }
        }
    }

    #[test]
    fn translate_is_post_multiplied() {
        let m = Float3x3::from_scale([2.0, 2.0, 2.0]).to_4x4().translated([1.0, 0.0, 0.0]);
        assert_eq!(m.location(), [2.0, 0.0, 0.0]);
    }
}
