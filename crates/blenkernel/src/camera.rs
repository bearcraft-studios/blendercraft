// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/blenkernel/intern/camera.cc and the projection helpers of
// source/blender/blenlib/intern/math_geom.cc (v5.3.1): camera parameters for a camera object or
// a 3D view, the view plane and the projection matrix.

use blenlib::Float4x4;
use blenloader::BlockRef;

pub const DEFAULT_SENSOR_WIDTH: f32 = 36.0;
pub const DEFAULT_SENSOR_HEIGHT: f32 = 24.0;
/// `CAMERA_PARAM_ZOOM_INIT_CAMOB`.
pub const ZOOM_INIT_CAMOB: f32 = 1.0;
/// `CAMERA_PARAM_ZOOM_INIT_PERSP`: the viewport's lens shows twice the angle of a camera's.
pub const ZOOM_INIT_PERSP: f32 = 2.0;

pub const SENSOR_FIT_AUTO: i64 = 0;
pub const SENSOR_FIT_HOR: i64 = 1;
pub const SENSOR_FIT_VERT: i64 = 2;

/// `CameraParams`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraParams {
    pub is_ortho: bool,
    pub lens: f32,
    pub ortho_scale: f32,
    pub zoom: f32,
    pub shiftx: f32,
    pub shifty: f32,
    pub offsetx: f32,
    pub offsety: f32,
    pub sensor_x: f32,
    pub sensor_y: f32,
    pub sensor_fit: i64,
    pub use_aspect_override: bool,
    pub aspect_override: f32,
    pub clip_start: f32,
    pub clip_end: f32,
}

impl Default for CameraParams {
    /// `BKE_camera_params_init`.
    fn default() -> Self {
        Self {
            is_ortho: false,
            lens: 0.0,
            ortho_scale: 1.0,
            zoom: 1.0,
            shiftx: 0.0,
            shifty: 0.0,
            offsetx: 0.0,
            offsety: 0.0,
            sensor_x: DEFAULT_SENSOR_WIDTH,
            sensor_y: DEFAULT_SENSOR_HEIGHT,
            sensor_fit: SENSOR_FIT_AUTO,
            use_aspect_override: false,
            aspect_override: 0.0,
            clip_start: 0.1,
            clip_end: 100.0,
        }
    }
}

/// An axis-aligned rectangle (`rctf`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub xmin: f32,
    pub xmax: f32,
    pub ymin: f32,
    pub ymax: f32,
}

/// `BKE_camera_sensor_size`.
#[must_use]
pub fn sensor_size(fit: i64, sensor_x: f32, sensor_y: f32) -> f32 {
    if fit == SENSOR_FIT_VERT { sensor_y } else { sensor_x }
}

/// `BKE_camera_sensor_fit`.
#[must_use]
pub fn sensor_fit(fit: i64, sizex: f32, sizey: f32) -> i64 {
    if fit == SENSOR_FIT_AUTO { if sizex >= sizey { SENSOR_FIT_HOR } else { SENSOR_FIT_VERT } } else { fit }
}

impl CameraParams {
    /// `BKE_camera_params_from_object` for a camera object's data block (code `CA`).
    pub fn apply_camera(&mut self, cam: BlockRef<'_>) {
        let Some(c) = cam.first().filter(|s| s.st.name == "Camera") else {
            self.lens = 35.0;
            return;
        };
        const CAM_ORTHO: i64 = 1;
        self.is_ortho = c.int("type").unwrap_or(0) == CAM_ORTHO;
        self.lens = c.float("lens").unwrap_or(50.0);
        self.ortho_scale = c.float("ortho_scale").unwrap_or(6.0);
        self.shiftx = c.float("shiftx").unwrap_or(0.0);
        self.shifty = c.float("shifty").unwrap_or(0.0);
        self.sensor_x = c.float("sensor_x").unwrap_or(DEFAULT_SENSOR_WIDTH);
        self.sensor_y = c.float("sensor_y").unwrap_or(DEFAULT_SENSOR_HEIGHT);
        self.sensor_fit = c.int("sensor_fit").unwrap_or(SENSOR_FIT_AUTO);
        self.clip_start = c.float("clipsta").or_else(|| c.float("clip_start")).unwrap_or(0.1);
        self.clip_end = c.float("clipend").or_else(|| c.float("clip_end")).unwrap_or(100.0);
        self.clamp();
    }

    /// The end of `BKE_camera_params_from_object` / `_from_view3d`: keep the projection valid.
    pub fn clamp(&mut self) {
        self.lens = self.lens.max(1e-9);
        self.ortho_scale = self.ortho_scale.max(1e-9);
        self.clip_end = self.clip_end.max(self.clip_start + 1e-3);
    }

    /// `BKE_camera_params_compute_viewplane` (no roll or x flip).
    #[must_use]
    pub fn viewplane(&self, winx: f32, winy: f32, aspx: f32, aspy: f32) -> Rect {
        let ycor = aspy / aspx;
        let winy_cor = ycor * winy;
        let frame_aspect = if self.use_aspect_override { self.aspect_override } else { winy_cor / winx };
        let frame_x = winx.min(winy_cor / frame_aspect);
        let frame = [frame_x, frame_x * frame_aspect];
        let mut pixsize = if self.is_ortho {
            self.ortho_scale
        } else {
            sensor_size(self.sensor_fit, self.sensor_x, self.sensor_y) * self.clip_start / self.lens
        };
        let fit = sensor_fit(self.sensor_fit, 1.0, frame_aspect);
        let viewfac = if fit == SENSOR_FIT_HOR { frame[0] } else { frame[1] };
        pixsize /= viewfac;
        pixsize *= self.zoom;
        let dx = self.shiftx * viewfac + winx * self.offsetx;
        let dy = self.shifty * viewfac + winy * self.offsety;
        Rect {
            xmin: (-0.5 * winx + dx) * pixsize,
            ymin: (-0.5 * ycor * winy + dy) * pixsize,
            xmax: (0.5 * winx + dx) * pixsize,
            ymax: (0.5 * ycor * winy + dy) * pixsize,
        }
    }

    /// `BKE_camera_params_compute_matrix`, as an OpenGL-style matrix (depth -1..1).
    #[must_use]
    pub fn winmat(&self, vp: Rect) -> Float4x4 {
        if self.is_ortho {
            orthographic_m4(vp, self.clip_start, self.clip_end)
        } else {
            perspective_m4(vp, self.clip_start, self.clip_end)
        }
    }
}

/// `perspective_m4`.
#[must_use]
pub fn perspective_m4(vp: Rect, near: f32, far: f32) -> Float4x4 {
    let xd = vp.xmax - vp.xmin;
    let yd = vp.ymax - vp.ymin;
    let zd = far - near;
    let mut m = [[0.0f32; 4]; 4];
    m[0][0] = near * 2.0 / xd;
    m[1][1] = near * 2.0 / yd;
    m[2][0] = (vp.xmax + vp.xmin) / xd;
    m[2][1] = (vp.ymax + vp.ymin) / yd;
    m[2][2] = -(far + near) / zd;
    m[2][3] = -1.0;
    m[3][2] = (-2.0 * near * far) / zd;
    Float4x4(m)
}

/// `orthographic_m4`.
#[must_use]
pub fn orthographic_m4(vp: Rect, near: f32, far: f32) -> Float4x4 {
    let xd = vp.xmax - vp.xmin;
    let yd = vp.ymax - vp.ymin;
    let zd = far - near;
    let mut m = Float4x4::IDENTITY.0;
    m[0][0] = 2.0 / xd;
    m[3][0] = -(vp.xmax + vp.xmin) / xd;
    m[1][1] = 2.0 / yd;
    m[3][1] = -(vp.ymax + vp.ymin) / yd;
    m[2][2] = -2.0 / zd;
    m[3][2] = -(far + near) / zd;
    Float4x4(m)
}

/// Converts an OpenGL-style projection (depth -1..1) to the 0..1 depth range of wgpu.
#[must_use]
pub fn gl_to_zero_one_depth(m: Float4x4) -> Float4x4 {
    let fix = Float4x4([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.5, 1.0]]);
    fix.mul(&m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_lens_doubles_the_angle() {
        let mut p = CameraParams { lens: 50.0, zoom: ZOOM_INIT_PERSP, clip_start: 0.01, ..Default::default() };
        p.clamp();
        let vp = p.viewplane(1000.0, 500.0, 1.0, 1.0);
        // Half width at the near plane over the near distance = 36 / 50 for the viewport.
        assert!((vp.xmax / 0.01 - 36.0 / 50.0).abs() < 1e-4);
        let mut c = CameraParams { lens: 50.0, clip_start: 0.01, ..Default::default() };
        c.clamp();
        let vp = c.viewplane(1000.0, 500.0, 1.0, 1.0);
        assert!((vp.xmax / 0.01 - 18.0 / 50.0).abs() < 1e-4);
    }
}
