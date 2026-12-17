// SPDX-FileCopyrightText: 2008 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/editors/space_view3d/view3d_view.cc (`view3d_viewmatrix_set`) and
// `BKE_camera_params_from_view3d` in source/blender/blenkernel/intern/camera.cc (v5.3.1): the
// saved 3D view of a file (window, workspace, screen, area, region) and its view and projection.

use crate::camera::{CameraParams, ZOOM_INIT_CAMOB, ZOOM_INIT_PERSP, sensor_size};
use blenlib::math_rotation::quat_to_mat3;
use blenlib::{Float4x4, sub_v3};
use blenloader::{BlendFile, BlockRef, StructRef};

/// `SPACE_VIEW3D`.
const SPACE_VIEW3D: i64 = 1;
/// `RGN_TYPE_WINDOW`.
const RGN_TYPE_WINDOW: i64 = 0;

pub const RV3D_ORTHO: i64 = 0;
pub const RV3D_PERSP: i64 = 1;
pub const RV3D_CAMOB: i64 = 2;

pub mod lighting {
    pub const FLAT: i64 = 0;
    pub const STUDIO: i64 = 1;
    pub const MATCAP: i64 = 2;
}

pub mod color_type {
    pub const MATERIAL: i64 = 0;
    pub const RANDOM: i64 = 1;
    pub const SINGLE: i64 = 2;
    pub const TEXTURE: i64 = 3;
    pub const OBJECT: i64 = 4;
    pub const VERTEX: i64 = 5;
}

pub mod shading_flag {
    pub const OBJECT_OUTLINE: i64 = 1 << 0;
    pub const SHADOW: i64 = 1 << 2;
    pub const SPECULAR_HIGHLIGHT: i64 = 1 << 4;
    pub const CAVITY: i64 = 1 << 5;
    pub const WORLD_ORIENTATION: i64 = 1 << 9;
}

/// `View3DShading`: the solid mode's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Shading {
    pub light: i64,
    pub color_type: i64,
    pub flag: i64,
    pub single_color: [f32; 3],
    pub background_type: i64,
    pub background_color: [f32; 3],
    pub object_outline_color: [f32; 3],
    pub studio_light: String,
    pub studiolight_rot_z: f32,
}

impl Default for Shading {
    /// The DNA defaults of `View3DShading`.
    fn default() -> Self {
        Self {
            light: lighting::STUDIO,
            color_type: color_type::MATERIAL,
            flag: shading_flag::SPECULAR_HIGHLIGHT,
            single_color: [0.8, 0.8, 0.8],
            background_type: 0,
            background_color: [0.05, 0.05, 0.05],
            object_outline_color: [0.0, 0.0, 0.0],
            studio_light: String::new(),
            studiolight_rot_z: 0.0,
        }
    }
}

impl Shading {
    #[must_use]
    pub fn read(s: &StructRef<'_>) -> Self {
        let d = Self::default();
        Self {
            light: s.int("light").unwrap_or(d.light),
            color_type: s.int("color_type").unwrap_or(d.color_type),
            flag: s.int("flag").unwrap_or(d.flag),
            single_color: s.floats::<3>("single_color").unwrap_or(d.single_color),
            background_type: s.int("background_type").unwrap_or(d.background_type),
            background_color: s.floats::<3>("background_color").unwrap_or(d.background_color),
            object_outline_color: s.floats::<3>("object_outline_color").unwrap_or(d.object_outline_color),
            studio_light: s.string("studio_light").map(|x| x.into_owned()).unwrap_or_default(),
            studiolight_rot_z: s.float("studiolight_rot_z").unwrap_or(0.0),
        }
    }
}

/// A view to draw: where from, with what lens, at what size, in which shading.
#[derive(Debug, Clone)]
pub struct ViewSetup {
    /// World to view space.
    pub viewmat: Float4x4,
    pub params: CameraParams,
    /// Pixel size of the region the view was saved in.
    pub size: [u32; 2],
    pub shading: Shading,
    /// `persp` of the saved view (ortho, perspective or through the camera).
    pub persp: i64,
}

impl ViewSetup {
    /// The OpenGL-style projection for a `w` x `h` image.
    #[must_use]
    pub fn winmat(&self, w: u32, h: u32) -> Float4x4 {
        let vp = self.params.viewplane(w as f32, h as f32, 1.0, 1.0);
        self.params.winmat(vp)
    }
}

/// `view3d_viewmatrix_set` for a free (non-camera) view: `T(0,0,-dist) * R(viewquat) * T(ofs)`.
#[must_use]
pub fn viewmatrix_from_rv3d(viewquat: [f32; 4], dist: f32, ofs: [f32; 3], persp: i64) -> Float4x4 {
    let mut m = quat_to_mat3(viewquat).to_4x4();
    if persp == RV3D_PERSP {
        m.0[3][2] -= dist;
    }
    m.translated(ofs)
}

/// `obmat_to_viewmat`: the inverse of a camera object's normalized world matrix.
#[must_use]
pub fn viewmatrix_from_object(world: &Float4x4) -> Float4x4 {
    world.normalized_axes().inverted().unwrap_or(Float4x4::IDENTITY)
}

/// The scene the file's first window shows, else the first scene.
#[must_use]
pub fn active_scene(file: &BlendFile) -> Option<BlockRef<'_>> {
    let from_window = file
        .ids(*b"WM")
        .next()
        .and_then(|wm| wm.first())
        .and_then(|wm| wm.list("windows").next())
        .and_then(|win| win.deref("scene"));
    from_window.or_else(|| file.ids(*b"SC").next())
}

/// The largest 3D view region of the first window's active screen layout, as
/// `(View3D, RegionView3D, region width, region height)`.
fn find_view3d(file: &BlendFile) -> Option<(StructRef<'_>, StructRef<'_>, u32, u32)> {
    let wm = file.ids(*b"WM").next()?.first()?;
    let win = wm.list("windows").next()?;
    let hook = win.deref("workspace_hook")?.first()?;
    let act_layout = hook.ptr("act_layout").unwrap_or(0);
    let workspace = hook.deref("active")?.first()?;
    // The hook's layout pointer addresses a layout inside the workspace: match by address.
    let first_screen = workspace.list("layouts").next().and_then(|l| l.deref("screen"));
    let screen = file
        .resolve(workspace.scope, act_layout)
        .and_then(|b| b.first())
        .filter(|l| l.st.name == "WorkSpaceLayout")
        .and_then(|l| l.deref("screen"))
        .or(first_screen)?
        .first()?;
    let mut best: Option<(StructRef<'_>, StructRef<'_>, u32, u32)> = None;
    for area in screen.list("areabase") {
        if area.int("spacetype") != Some(SPACE_VIEW3D) {
            continue;
        }
        let Some(v3d) = area.list("spacedata").next() else { continue };
        for region in area.list("regionbase") {
            if region.int("regiontype") != Some(RGN_TYPE_WINDOW) {
                continue;
            }
            let Some(rv3d) = region.deref("regiondata").and_then(|b| b.first()) else { continue };
            let w = region.int("winx").unwrap_or(0).max(0) as u32;
            let h = region.int("winy").unwrap_or(0).max(0) as u32;
            if best.as_ref().is_none_or(|b| u64::from(w) * u64::from(h) > u64::from(b.2) * u64::from(b.3)) {
                best = Some((v3d, rv3d, w, h));
            }
        }
    }
    best
}

/// The file's saved 3D view (what the original shows when the file opens), or `None` when the
/// file has no 3D view. `camera_world` gives a camera object's world matrix and data block for
/// views looking through a camera.
#[must_use]
pub fn saved_view(
    file: &BlendFile,
    camera: impl Fn(Option<u32>) -> Option<(Float4x4, Option<u32>)>,
) -> Option<ViewSetup> {
    let (v3d, rv3d, w, h) = find_view3d(file)?;
    let persp = rv3d.int("persp").unwrap_or(RV3D_PERSP);
    let shading = v3d.sub("shading").map(|s| Shading::read(&s)).unwrap_or_default();
    let mut params = CameraParams {
        lens: v3d.float("lens").unwrap_or(50.0),
        clip_start: v3d.float("near").or_else(|| v3d.float("clip_start")).unwrap_or(0.01),
        clip_end: v3d.float("far").or_else(|| v3d.float("clip_end")).unwrap_or(1000.0),
        ..Default::default()
    };
    let viewquat = rv3d.floats::<4>("viewquat").unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let dist = rv3d.float("dist").unwrap_or(10.0);
    let ofs = rv3d.floats::<3>("ofs").unwrap_or([0.0; 3]);
    let viewmat = if persp == RV3D_CAMOB {
        let cam_ob = v3d.deref("camera").map(|b| b.index);
        match camera(cam_ob) {
            Some((world, data)) => {
                if let Some(cam) = data.and_then(|d| file.block(d)) {
                    params.apply_camera(cam);
                }
                // Camera view in the viewport: the camera's lens, the viewport's zoom.
                params.zoom = ZOOM_INIT_CAMOB;
                viewmatrix_from_object(&world)
            }
            None => viewmatrix_from_rv3d(viewquat, dist, ofs, RV3D_PERSP),
        }
    } else {
        if persp == RV3D_ORTHO {
            let sensor = sensor_size(params.sensor_fit, params.sensor_x, params.sensor_y);
            params.clip_end *= 0.5;
            params.clip_start = -params.clip_end;
            params.is_ortho = true;
            params.ortho_scale = dist * sensor / params.lens;
        }
        params.zoom = ZOOM_INIT_PERSP;
        viewmatrix_from_rv3d(viewquat, dist, ofs, persp)
    };
    params.clamp();
    Some(ViewSetup { viewmat, params, size: [w, h], shading, persp })
}

/// A view through the scene camera, as a render of the scene would see it.
#[must_use]
pub fn camera_view(file: &BlendFile, scene: BlockRef<'_>, world: Float4x4, cam_data: Option<u32>) -> ViewSetup {
    let mut params = CameraParams::default();
    if let Some(cam) = cam_data.and_then(|d| file.block(d)) {
        params.apply_camera(cam);
    }
    params.zoom = ZOOM_INIT_CAMOB;
    let rd = scene.first().and_then(|s| s.sub("r"));
    let pct = rd.as_ref().and_then(|r| r.int("size")).unwrap_or(100) as f32 / 100.0;
    let w = rd.as_ref().and_then(|r| r.int("xsch")).unwrap_or(1920) as f32 * pct;
    let h = rd.as_ref().and_then(|r| r.int("ysch")).unwrap_or(1080) as f32 * pct;
    let shading = scene
        .first()
        .and_then(|s| s.sub("display"))
        .and_then(|d| d.sub("shading"))
        .map(|s| Shading::read(&s))
        .unwrap_or_default();
    ViewSetup {
        viewmat: viewmatrix_from_object(&world),
        params,
        size: [w.round().max(1.0) as u32, h.round().max(1.0) as u32],
        shading,
        persp: RV3D_CAMOB,
    }
}

/// The view's eye position in world space.
#[must_use]
pub fn view_location(viewmat: &Float4x4) -> [f32; 3] {
    viewmat.inverted().map_or([0.0; 3], |m| m.location())
}

/// A distance helper for tests.
#[must_use]
pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    blenlib::len_v3(sub_v3(a, b))
}
