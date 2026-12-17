// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The data kernel, after the original's `source/blender/blenkernel`: meshes in their
//! struct-of-arrays form, objects and their transforms, what a scene shows in the viewport, and
//! the viewport's saved view, all read from a [`blenloader::BlendFile`].

pub mod camera;
pub mod customdata;
pub mod material;
pub mod mesh;
pub mod mesh_normals;
pub mod mesh_tessellate;
pub mod object;
pub mod scene;
pub mod view3d;

pub use mesh::Mesh;
pub use object::Object;
pub use scene::{DisplayObject, DisplayScene};
