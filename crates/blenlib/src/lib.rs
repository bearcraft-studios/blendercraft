// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The basic library, after the original's `source/blender/blenlib`: vector and matrix math in
//! the original's conventions (column-major `m[col][row]`, right-handed, Z up), and the geometry
//! helpers the mesh code needs.

pub mod math_geom;
pub mod math_matrix;
pub mod math_rotation;
pub mod polyfill;

pub use math_matrix::{Float3x3, Float4x4};

/// Three floats, as the original's `float3`.
pub type Float3 = [f32; 3];

#[inline]
#[must_use]
pub fn add_v3(a: Float3, b: Float3) -> Float3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
#[must_use]
pub fn sub_v3(a: Float3, b: Float3) -> Float3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
#[must_use]
pub fn mul_v3_fl(a: Float3, f: f32) -> Float3 {
    [a[0] * f, a[1] * f, a[2] * f]
}

#[inline]
#[must_use]
pub fn mul_v3_v3(a: Float3, b: Float3) -> Float3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
#[must_use]
pub fn dot_v3(a: Float3, b: Float3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
#[must_use]
pub fn cross_v3(a: Float3, b: Float3) -> Float3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
#[must_use]
pub fn len_v3(a: Float3) -> f32 {
    dot_v3(a, a).sqrt()
}

/// Normalizes `a`; a zero vector stays zero, as the original's `normalize_v3`.
#[inline]
#[must_use]
pub fn normalize_v3(a: Float3) -> (Float3, f32) {
    let d = dot_v3(a, a);
    // The original's threshold: 1e-35 squared length.
    if d > 1.0e-35 {
        let len = d.sqrt();
        (mul_v3_fl(a, 1.0 / len), len)
    } else {
        ([0.0; 3], 0.0)
    }
}
