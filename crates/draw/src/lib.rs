// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Drawing the 3D view, after the original's `source/blender/draw`: the solid (workbench)
//! engine, the floor grid and the outlines, on wgpu. Works on a window surface or headless
//! (rendering into a texture and reading it back).

pub mod engine;
pub mod extract;
pub mod studiolight;
pub mod theme;

pub use engine::{FrameSettings, Gpu, GpuScene, Renderer};
