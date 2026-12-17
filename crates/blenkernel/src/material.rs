// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The parts of a material the solid viewport uses: the viewport display colour, roughness and
//! metallic (`Material.r/g/b/a`, `roughness`, `metallic`).

use blenloader::BlockRef;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialDisplay {
    /// Linear RGB.
    pub color: [f32; 3],
    pub alpha: f32,
    pub roughness: f32,
    pub metallic: f32,
}

impl MaterialDisplay {
    /// `BKE_material_default_empty`'s values (the DNA defaults of `Material`).
    pub const DEFAULT: Self = Self { color: [0.8, 0.8, 0.8], alpha: 1.0, roughness: 0.4, metallic: 0.0 };

    #[must_use]
    pub fn read(block: BlockRef<'_>) -> Self {
        let Some(ma) = block.first().filter(|s| s.st.name == "Material") else { return Self::DEFAULT };
        let d = Self::DEFAULT;
        Self {
            color: [
                ma.float("r").unwrap_or(d.color[0]),
                ma.float("g").unwrap_or(d.color[1]),
                ma.float("b").unwrap_or(d.color[2]),
            ],
            alpha: ma.float("a").unwrap_or(d.alpha),
            roughness: ma.float("roughness").unwrap_or(d.roughness),
            metallic: ma.float("metallic").unwrap_or(d.metallic),
        }
    }
}
