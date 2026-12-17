// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! `view`: a window showing a file's 3D view. Navigation as the original's defaults: middle
//! mouse drag orbits (turntable), shift + middle mouse pans, the wheel zooms.

use crate::scene_view::{choose_view, frame_settings};
use blenkernel::DisplayScene;
use blenkernel::view3d::{RV3D_PERSP, ViewSetup, viewmatrix_from_rv3d};
use blenloader::BlendFile;
use draw::{Gpu, GpuScene, Renderer};
use std::path::Path;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{Icon, Window, WindowId};

/// Quaternion product `a * b` (`mul_qt_qtqt`), `[w, x, y, z]`.
fn mul_qt(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}

fn axis_angle_qt(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let (s, c) = (angle * 0.5).sin_cos();
    [c, axis[0] * s, axis[1] * s, axis[2] * s]
}

/// The free view being navigated: the original's `RegionView3D` members.
struct Nav {
    viewquat: [f32; 4],
    dist: f32,
    ofs: [f32; 3],
}

impl Nav {
    fn from_view(v: &ViewSetup) -> Nav {
        // Recover dist/ofs from the view matrix: the eye is `dist` in front of the pivot.
        let eye = blenkernel::view3d::view_location(&v.viewmat);
        let m = v.viewmat.0;
        // The view's rotation part as a quaternion (`mat3_normalized_to_quat`, simplified).
        let (m00, m11, m22) = (m[0][0], m[1][1], m[2][2]);
        let tr = m00 + m11 + m22;
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            [0.25 * s, (m[1][2] - m[2][1]) / s, (m[2][0] - m[0][2]) / s, (m[0][1] - m[1][0]) / s]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        let dist = 10.0f32;
        // ofs is minus the pivot; the pivot is `dist` along the view's forward axis from the eye.
        let fwd = [-m[0][2], -m[1][2], -m[2][2]];
        let pivot = [eye[0] + fwd[0] * dist, eye[1] + fwd[1] * dist, eye[2] + fwd[2] * dist];
        Nav { viewquat: q, dist, ofs: [-pivot[0], -pivot[1], -pivot[2]] }
    }

    fn orbit(&mut self, dx: f32, dy: f32) {
        // Turntable: around world Z, then around the view's X axis.
        let s = 0.007;
        self.viewquat = mul_qt(self.viewquat, axis_angle_qt([0.0, 0.0, 1.0], dx * s));
        let conj = [self.viewquat[0], -self.viewquat[1], -self.viewquat[2], -self.viewquat[3]];
        let x = mul_qt(mul_qt(conj, [0.0, 1.0, 0.0, 0.0]), self.viewquat);
        self.viewquat = mul_qt(self.viewquat, axis_angle_qt([x[1], x[2], x[3]], dy * s));
    }
}

struct Viewer {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    renderer: Renderer,
    scene: GpuScene,
    display: DisplayScene,
    view: ViewSetup,
    nav: Nav,
    drag: Option<PhysicalPosition<f64>>,
    cursor: PhysicalPosition<f64>,
    mods: ModifiersState,
}

struct App {
    path: std::path::PathBuf,
    viewer: Option<Viewer>,
    error: Option<String>,
}

/// The app icon (`assets/app-icon`), for the window's title bar and task bar.
fn window_icon() -> Option<Icon> {
    let (w, h, rgba) =
        crate::image::decode_png_bytes(include_bytes!("../../assets/app-icon/blendercraft-64.png")).ok()?;
    Icon::from_rgba(rgba, w, h).ok()
}

fn open(path: &Path, event_loop: &ActiveEventLoop) -> Result<Viewer, String> {
    let file = BlendFile::open(path).map_err(|e| e.to_string())?;
    let display = DisplayScene::read(&file);
    let view = choose_view(&file, &display, false);
    let size = PhysicalSize::new(view.size[0].max(640), view.size[1].max(400));
    let attrs = Window::default_attributes()
        .with_title(format!("{} - {}", crate::APP_NAME, path.display()))
        .with_inner_size(size)
        .with_window_icon(window_icon());
    let window = Arc::new(event_loop.create_window(attrs).map_err(|e| e.to_string())?);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
        event_loop.owned_display_handle(),
    )));
    let surface = instance.create_surface(Arc::clone(&window)).map_err(|e| e.to_string())?;
    let gpu = Gpu::for_surface(instance, &surface)?;
    let caps = surface.get_capabilities(&gpu.adapter);
    let format = caps
        .formats
        .iter()
        .copied()
        .find(wgpu::TextureFormat::is_srgb)
        .or(caps.formats.first().copied())
        .ok_or("no surface format")?;
    let inner = window.inner_size();
    let mut config = surface
        .get_default_config(&gpu.adapter, inner.width.max(1), inner.height.max(1))
        .ok_or("surface not supported")?;
    config.format = format;
    surface.configure(&gpu.device, &config);
    let scene = GpuScene::build(&gpu, &file, &display)?;
    let renderer = Renderer::new(&gpu, format);
    let nav = Nav::from_view(&view);
    Ok(Viewer {
        window,
        surface,
        config,
        gpu,
        renderer,
        scene,
        display,
        view,
        nav,
        drag: None,
        cursor: PhysicalPosition::new(0.0, 0.0),
        mods: ModifiersState::empty(),
    })
}

impl Viewer {
    fn redraw(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (w, h) = (self.config.width, self.config.height);
        let mut settings = frame_settings(&self.view, &self.display, false, w, h);
        settings.viewmat = viewmatrix_from_rv3d(self.nav.viewquat, self.nav.dist, self.nav.ofs, RV3D_PERSP);
        self.renderer.render(&self.gpu, &self.scene, &settings, &view, w, h);
        self.gpu.queue.present(frame);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.viewer.is_none() {
            match open(&self.path, event_loop) {
                Ok(v) => self.viewer = Some(v),
                Err(e) => {
                    self.error = Some(e);
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(v) = self.viewer.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                v.config.width = size.width.max(1);
                v.config.height = size.height.max(1);
                v.surface.configure(&v.gpu.device, &v.config);
                v.window.request_redraw();
            }
            WindowEvent::RedrawRequested => v.redraw(),
            WindowEvent::ModifiersChanged(m) => v.mods = m.state(),
            WindowEvent::MouseInput { state, button: MouseButton::Middle, .. } => {
                v.drag = (state == ElementState::Pressed).then_some(v.cursor);
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(start) = v.drag {
                    let (dx, dy) = ((position.x - start.x) as f32, (position.y - start.y) as f32);
                    if v.mods.shift_key() {
                        let s = v.nav.dist * 0.002;
                        let m = viewmatrix_from_rv3d(v.nav.viewquat, v.nav.dist, v.nav.ofs, RV3D_PERSP).0;
                        for k in 0..3 {
                            let right = [m[0][0], m[1][0], m[2][0]];
                            let up = [m[0][1], m[1][1], m[2][1]];
                            if let (Some(o), Some(r), Some(u)) = (v.nav.ofs.get_mut(k), right.get(k), up.get(k)) {
                                *o += r * dx * s - u * dy * s;
                            }
                        }
                    } else {
                        v.nav.orbit(dx, dy);
                    }
                    v.drag = Some(position);
                    v.window.request_redraw();
                }
                v.cursor = position;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 50.0) as f32,
                };
                v.nav.dist = (v.nav.dist * 1.2f32.powf(-steps)).max(1e-3);
                v.window.request_redraw();
            }
            _ => {}
        }
    }
}

pub fn run(path: &Path) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    let mut app = App { path: path.to_path_buf(), viewer: None, error: None };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
