// SPDX-FileCopyrightText: 2006-2007 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenkernel/intern/studiolight.cc (v5.3.1): the built-in "Default"
// studio light (`BKE_studiolight_default`), four lights fixed in view space.

/// One solid light (`SolidLight`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidLight {
    pub flag: bool,
    pub smooth: f32,
    pub col: [f32; 3],
    pub spec: [f32; 3],
    pub vec: [f32; 3],
}

/// A studio light: four lights and an ambient colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudioLight {
    pub lights: [SolidLight; 4],
    pub ambient: [f32; 3],
    /// `STUDIOLIGHT_SPECULAR_HIGHLIGHT_PASS`.
    pub specular_pass: bool,
}

/// `BKE_studiolight_default`: the light named "Default".
pub const DEFAULT: StudioLight = StudioLight {
    lights: [
        SolidLight {
            flag: true,
            smooth: 0.526_620,
            col: [0.033_103, 0.033_103, 0.033_103],
            spec: [0.266_761, 0.266_761, 0.266_761],
            vec: [-0.352_546, 0.170_931, -0.920_051],
        },
        SolidLight {
            flag: true,
            smooth: 0.0,
            col: [0.521_083, 0.538_226, 0.538_226],
            spec: [0.599_030, 0.599_030, 0.599_030],
            vec: [-0.408_163, 0.346_939, 0.844_415],
        },
        SolidLight {
            flag: true,
            smooth: 0.478_261,
            col: [0.038_403, 0.034_357, 0.049_530],
            spec: [0.106_102, 0.125_981, 0.158_523],
            vec: [0.521_739, 0.826_087, 0.212_999],
        },
        SolidLight {
            flag: true,
            smooth: 0.200_000,
            col: [0.090_838, 0.082_080, 0.072_255],
            spec: [0.106_535, 0.084_771, 0.066_080],
            vec: [0.624_519, -0.562_067, -0.542_269],
        },
    ],
    ambient: [0.0, 0.0, 0.0],
    specular_pass: true,
};
