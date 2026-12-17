// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! `info` and `render`: opening a file, choosing its view, drawing it without a window.

use crate::image::write_png;
use blenkernel::view3d::{self, RV3D_CAMOB, RV3D_PERSP, ViewSetup};
use blenkernel::{DisplayScene, Mesh};
use blenloader::BlendFile;
use draw::engine::Offscreen;
use draw::{FrameSettings, Gpu, GpuScene, Renderer};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// A view when the file has no saved 3D view: the factory start-up's view.
fn fallback_view() -> ViewSetup {
    // The factory 3D view: looking at the origin from the front right, above.
    let viewquat = [0.7826046, 0.4817298, 0.2078676, 0.3351196];
    let mut params = blenkernel::camera::CameraParams {
        lens: 50.0,
        clip_start: 0.01,
        clip_end: 1000.0,
        zoom: blenkernel::camera::ZOOM_INIT_PERSP,
        ..Default::default()
    };
    params.clamp();
    ViewSetup {
        viewmat: view3d::viewmatrix_from_rv3d(viewquat, 17.98635, [0.0; 3], RV3D_PERSP),
        params,
        size: [1280, 720],
        shading: view3d::Shading::default(),
        persp: RV3D_PERSP,
    }
}

/// The view to draw: the scene camera when `camera` is set (as a render would), else the
/// file's saved 3D view.
pub fn choose_view(file: &BlendFile, scene: &DisplayScene, camera: bool) -> ViewSetup {
    if camera && let (Some(sc), Some((world, data))) = (scene.scene.and_then(|s| file.block(s)), scene.camera) {
        return view3d::camera_view(file, sc, world, data);
    }
    view3d::saved_view(file, |ob| scene.object_world(ob)).unwrap_or_else(fallback_view)
}

/// Frame settings for a view of `w` x `h`.
pub fn frame_settings(view: &ViewSetup, scene: &DisplayScene, camera: bool, w: u32, h: u32) -> FrameSettings {
    FrameSettings {
        viewmat: view.viewmat,
        winmat: view.winmat(w, h),
        is_persp: !view.params.is_ortho,
        clip_end: view.params.clip_end,
        shading: view.shading.clone(),
        overlays: !camera,
        background: if camera { scene.world_color } else { FrameSettings::theme_background() },
    }
}

fn parse_size(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

pub fn render(path: &Path, out: &Path, size: Option<&str>, camera: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let file = BlendFile::open(path).map_err(|e| e.to_string())?;
    let scene = DisplayScene::read(&file);
    let view = choose_view(&file, &scene, camera);
    let (w, h) = size.and_then(parse_size).unwrap_or((view.size[0].max(1), view.size[1].max(1)));
    let opened = t0.elapsed();
    let gpu = Gpu::headless()?;
    let t1 = Instant::now();
    let gpu_scene = GpuScene::build(&gpu, &file, &scene)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&gpu, format);
    let target = Offscreen::new(&gpu, w, h, format);
    let frame = frame_settings(&view, &scene, camera, w, h);
    renderer.render(&gpu, &gpu_scene, &frame, &target.view, w, h);
    let pixels = target.read_rgba(&gpu)?;
    let drawn = t1.elapsed();
    write_png(out, w, h, &pixels)?;
    let s = gpu_scene.stats;
    println!(
        "{}: {} objects, {} meshes, {} triangles; {}x{} {} view on {}",
        path.display(),
        s.objects,
        s.meshes,
        s.triangles,
        w,
        h,
        if view.persp == RV3D_CAMOB || camera { "camera" } else { "saved" },
        gpu.describe()
    );
    println!(
        "open {:.1} ms, meshes read {:.1} ms, extract {:.1} ms, upload {:.1} ms, first frame and read back {:.1} ms -> {}",
        opened.as_secs_f64() * 1e3,
        s.read.as_secs_f64() * 1e3,
        s.extract.as_secs_f64() * 1e3,
        s.upload.as_secs_f64() * 1e3,
        drawn.as_secs_f64() * 1e3,
        out.display()
    );
    Ok(())
}

pub fn info(path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let file = BlendFile::open(path).map_err(|e| e.to_string())?;
    let open = t0.elapsed();
    let h = file.header;
    println!(
        "{}: written by {}.{} (file format {}, {}-byte pointers), {:?}, {} bytes, {} blocks, {} struct types",
        path.display(),
        h.version / 100,
        h.version % 100,
        h.format_version,
        h.pointer_size,
        file.compression,
        file.size(),
        file.blocks().len(),
        file.sdna.structs.len()
    );
    let t = file.timings;
    println!(
        "opened in {:.2} ms (read {:.2}, decompress {:.2}, index {:.2})",
        open.as_secs_f64() * 1e3,
        t.read.as_secs_f64() * 1e3,
        t.decompress.as_secs_f64() * 1e3,
        t.index.as_secs_f64() * 1e3
    );
    let mut by_code: BTreeMap<String, (usize, usize, String)> = BTreeMap::new();
    for (i, b) in file.blocks().iter().enumerate() {
        let e = by_code.entry(b.code_str()).or_insert((0, 0, String::new()));
        e.0 += 1;
        e.1 += b.len;
        if e.2.is_empty() {
            e.2 = file.block(i as u32).and_then(|r| r.sdna_struct()).map(|s| s.name.clone()).unwrap_or_default();
        }
    }
    println!("\nblocks by code (count, bytes, struct of the first):");
    for (code, (n, bytes, st)) in &by_code {
        println!("  {code:<5} {n:>8} {bytes:>12}  {st}");
    }
    println!("\nmeshes:");
    for block in file.ids(*b"ME") {
        match Mesh::read(block) {
            Ok(m) => println!(
                "  {:<24} {:>9} verts {:>9} edges {:>9} faces {:>10} corners  {:?}",
                m.name,
                m.verts_num(),
                m.edges.len(),
                m.faces_num(),
                m.corners_num(),
                m.format
            ),
            Err(e) => println!("  {e}"),
        }
    }
    let scene = DisplayScene::read(&file);
    println!("\nshown in the viewport ({} objects):", scene.objects.len());
    for o in scene.objects.iter().take(40) {
        let l = o.world.location();
        println!(
            "  {:<24} type {:>2} at ({:.3}, {:.3}, {:.3}){}{}",
            o.name,
            o.kind,
            l[0],
            l[1],
            l[2],
            if o.selected { " selected" } else { "" },
            if o.active { " active" } else { "" }
        );
    }
    if scene.objects.len() > 40 {
        println!("  ... {} more", scene.objects.len() - 40);
    }
    if let Some(v) = view3d::saved_view(&file, |ob| scene.object_world(ob)) {
        let eye = view3d::view_location(&v.viewmat);
        println!(
            "\nsaved 3D view: {}x{} px, persp {}, lens {} mm, eye at ({:.3}, {:.3}, {:.3}), shading light {} colour {}",
            v.size[0], v.size[1], v.persp, v.params.lens, eye[0], eye[1], eye[2], v.shading.light, v.shading.color_type
        );
    }
    Ok(())
}
