// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The default theme's 3D view colours (release/datafiles/userdef/userdef_default_theme.c of
//! v5.3.1) and how the overlay engine derives the grid colours from them
//! (`overlay_instance.cc`: shades and blends in 0..255 display values).

/// An RGBA colour in 0..255 display (sRGB) values.
pub type Rgba8 = [u8; 4];

pub const BACK: Rgba8 = [0x3d, 0x3d, 0x3d, 0xff];
pub const GRID: Rgba8 = [0x54, 0x54, 0x54, 0x80];
pub const GRID_MAJOR: Rgba8 = [0x54, 0x54, 0x54, 0xff];
pub const GRID_AXIS_BRIGHTNESS: f32 = 0.46;
pub const AXIS_X: Rgba8 = [0xff, 0x33, 0x52, 0xff];
pub const AXIS_Y: Rgba8 = [0x8b, 0xdc, 0x00, 0xff];
pub const SELECT: Rgba8 = [0xed, 0x57, 0x00, 0xff];
pub const ACTIVE: Rgba8 = [0xff, 0xa0, 0x28, 0xff];

/// `get_color_shade_4fv`: RGB moved by `offset` (clamped), alpha kept; as 0..1 display values.
#[must_use]
pub fn shade(c: Rgba8, offset: i32) -> [f32; 4] {
    let s = |x: u8| (i32::from(x) + offset).clamp(0, 255) as f32 / 255.0;
    [s(c[0]), s(c[1]), s(c[2]), f32::from(c[3]) / 255.0]
}

/// `get_color_blend_shade_4fv`: a blend of two colours, then shaded.
#[must_use]
pub fn blend_shade(a: Rgba8, b: Rgba8, fac: f32, offset: i32) -> [f32; 4] {
    let m = |x: u8, y: u8| {
        let v = offset + ((1.0 - fac) * f32::from(x) + fac * f32::from(y)).floor() as i32;
        v.clamp(0, 255) as f32 / 255.0
    };
    [m(a[0], b[0]), m(a[1], b[1]), m(a[2], b[2]), ((1.0 - fac) * f32::from(a[3]) + fac * f32::from(b[3])) / 255.0]
}

/// sRGB display value to linear.
#[must_use]
pub fn srgb_to_linear(x: f32) -> f32 {
    if x <= 0.040_45 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

#[must_use]
pub fn linear_rgb(c: [f32; 4]) -> [f32; 4] {
    [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), c[3]]
}

/// The grid colours as the overlay engine computes them: (grid, emphasis, axis x, axis y), in
/// display values.
#[must_use]
pub fn grid_colors() -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    let grid = shade(GRID, 10);
    let background = shade(BACK, 0);
    // Emphasize division lines lighter instead of darker if the background is darker.
    let is_bg_darker = grid[0] + grid[1] + grid[2] + 0.12 > background[0] + background[1] + background[2];
    let emphasis = shade(GRID_MAJOR, if is_bg_darker { 20 } else { -10 });
    let offset = ((GRID_AXIS_BRIGHTNESS * 2.0 - 1.0) * 255.0) as i32;
    (grid, emphasis, blend_shade(GRID, AXIS_X, 0.85, offset), blend_shade(GRID, AXIS_Y, 0.85, offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_colours_follow_the_overlay_rules() {
        let (grid, emphasis, x, y) = grid_colors();
        assert_eq!((grid[0] * 255.0).round() as i32, 0x54 + 10);
        assert_eq!((emphasis[0] * 255.0).round() as i32, 0x54 + 20);
        // floor(0.15 * 84 + 0.85 * 255) - 20 = 209.
        assert_eq!((x[0] * 255.0).round() as i32, 209);
        assert_eq!((y[2] * 255.0).round() as i32, 0);
    }
}
