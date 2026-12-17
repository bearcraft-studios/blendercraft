// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! `bench`: start-up and file-open times, ours against the original's, measured the same way on
//! the same machine in the same run.
//!
//! - Start-up: wall time of a whole process from launch to exit, with nothing left to do but
//!   quit (ours: `startup-probe`, the original: background mode with the factory settings).
//! - Open: inside one process, the median of several opens (ours: read, decompress, index, the
//!   scene, every mesh; the original: `wm.open_mainfile`).
//! - Draw-ready: normals and triangles of every mesh (ours also builds the vertex arrays; the
//!   original: `calc_loop_triangles` and vertex normals on the evaluated meshes).

use crate::Args;
use crate::scene_view::{choose_view, frame_settings};
use blenkernel::{DisplayScene, Mesh};
use blenloader::BlendFile;
use draw::engine::{Offscreen, extract_scene, wait_idle};
use draw::{Gpu, GpuScene, Renderer};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

/// `startup-probe`: what a session needs before it can show anything.
pub fn startup_probe(no_gpu: bool, started: Instant) -> Result<(), String> {
    if !no_gpu {
        let gpu = Gpu::headless()?;
        let _renderer = Renderer::new(&gpu, wgpu::TextureFormat::Rgba8UnormSrgb);
        wait_idle(&gpu)?;
    }
    println!("BCPROBE {:.3}", started.elapsed().as_secs_f64() * 1e3);
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Wall time of running a command to its end, in ms.
fn time_process(cmd: &mut Command) -> Result<f64, String> {
    let t = Instant::now();
    let out = cmd.output().map_err(|e| e.to_string())?;
    let elapsed = ms(t.elapsed());
    if !out.status.success() {
        return Err(format!("{:?} failed: {}", cmd.get_program(), String::from_utf8_lossy(&out.stderr)));
    }
    Ok(elapsed)
}

/// Keeps the original's user configuration out of the user's profile while it is timed.
fn original_command(exe: &Path) -> Command {
    let mut c = Command::new(exe);
    let user = std::env::temp_dir().join("blendercraft-bench-user");
    for (var, sub) in [
        ("BLENDER_USER_RESOURCES", ""),
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
    ] {
        c.env(var, user.join(sub));
    }
    c.args(["-b", "--factory-startup", "-noaudio"]);
    c
}

const ORIGINAL_SCRIPT: &str = r#"
import bpy, sys, time
argv = sys.argv[sys.argv.index("--") + 1:]
path, runs = argv[0], int(argv[1])
opens, evals, preps = [], [], []
for i in range(runs):
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=True)
    t1 = time.perf_counter()
    dg = bpy.context.evaluated_depsgraph_get()
    t2 = time.perf_counter()
    seen = set()
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type != 'MESH' or ob.data.name in seen:
            continue
        seen.add(ob.data.name)
        me = ob.data
        me.calc_loop_triangles()
        if len(me.vertices):
            me.vertex_normals[0].vector
    t3 = time.perf_counter()
    opens.append(t1 - t0); evals.append(t2 - t1); preps.append(t3 - t2)
print("BCBENCH open " + ",".join("%.6f" % x for x in opens))
print("BCBENCH eval " + ",".join("%.6f" % x for x in evals))
print("BCBENCH prep " + ",".join("%.6f" % x for x in preps))
print("BCBENCH version " + bpy.app.version_string)
"#;

struct Original {
    version: String,
    startup: f64,
    open: f64,
    eval: f64,
    prep: f64,
}

fn run_original(exe: &Path, file: &Path, runs: usize) -> Result<Original, String> {
    let mut startups = Vec::new();
    for _ in 0..runs {
        startups.push(time_process(original_command(exe).args(["--python-expr", "pass"]))?);
    }
    let script = std::env::temp_dir().join("blendercraft_bench_original.py");
    std::fs::write(&script, ORIGINAL_SCRIPT).map_err(|e| e.to_string())?;
    let out = original_command(exe)
        .arg("--python-exit-code")
        .arg("1")
        .arg("--python")
        .arg(&script)
        .arg("--")
        .arg(file)
        .arg(runs.to_string())
        .output()
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let series = |key: &str| -> Vec<f64> {
        text.lines()
            .find_map(|l| l.strip_prefix(&format!("BCBENCH {key} ")))
            .map(|v| v.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).map(|s| s * 1e3).collect())
            .unwrap_or_default()
    };
    let version = text.lines().find_map(|l| l.strip_prefix("BCBENCH version ")).unwrap_or("?").to_owned();
    if series("open").is_empty() {
        return Err(format!("the original's timing script failed:\n{}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(Original {
        version,
        startup: median(startups),
        open: median(series("open")),
        eval: median(series("eval")),
        prep: median(series("prep")),
    })
}

pub fn run(path: &Path, args: &Args) -> Result<(), String> {
    let runs: usize = args.value("runs").and_then(|r| r.parse().ok()).unwrap_or(5).max(1);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;

    // Start-up, as whole processes.
    let mut startup_gpu = Vec::new();
    let mut startup_cpu = Vec::new();
    for _ in 0..runs {
        startup_gpu.push(time_process(Command::new(&exe).arg("startup-probe"))?);
        startup_cpu.push(time_process(Command::new(&exe).args(["startup-probe", "--no-gpu"]))?);
    }

    // Opening, in this process.
    let mut opens = Vec::new();
    let mut preps = Vec::new();
    let mut parts = (Duration::ZERO, Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let mut tris = 0;
    let mut verts = 0;
    for _ in 0..runs {
        let t0 = Instant::now();
        let file = BlendFile::open(path).map_err(|e| e.to_string())?;
        let scene = DisplayScene::read(&file);
        let t_scene = Instant::now();
        let meshes: usize = file.ids(*b"ME").filter_map(|b| Mesh::read(b).ok()).map(|m| m.verts_num()).sum();
        let open = t0.elapsed();
        let mesh_time = t_scene.elapsed();
        let t1 = Instant::now();
        let (batches, stats) = extract_scene(&file, &scene);
        preps.push(ms(t1.elapsed()));
        opens.push(ms(open));
        parts = (file.timings.read, file.timings.decompress, file.timings.index, mesh_time);
        tris = stats.triangles;
        verts = meshes;
        drop(batches);
    }

    let mut gpu_line = None;
    if args.flag("gpu") {
        let gpu = Gpu::headless()?;
        let file = BlendFile::open(path).map_err(|e| e.to_string())?;
        let scene = DisplayScene::read(&file);
        let t = Instant::now();
        let gpu_scene = GpuScene::build(&gpu, &file, &scene)?;
        let upload = ms(t.elapsed());
        let view = choose_view(&file, &scene, false);
        let (w, h) = (view.size[0].max(64), view.size[1].max(64));
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&gpu, format);
        let target = Offscreen::new(&gpu, w, h, format);
        let frame = frame_settings(&view, &scene, false, w, h);
        renderer.render(&gpu, &gpu_scene, &frame, &target.view, w, h);
        wait_idle(&gpu)?;
        let mut frames = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            renderer.render(&gpu, &gpu_scene, &frame, &target.view, w, h);
            wait_idle(&gpu)?;
            frames.push(ms(t.elapsed()));
        }
        gpu_line = Some(format!(
            "GPU {}: scene build (read + extract + upload) {:.1} ms; frame at {}x{}: median {:.2} ms",
            gpu.describe(),
            upload,
            w,
            h,
            median(frames)
        ));
    }

    let original = match args.value("blender") {
        Some(b) => Some(run_original(Path::new(b), path, runs)?),
        None => None,
    };

    println!("{}: {} vertices in meshes, {} triangles drawn; median of {runs} runs", path.display(), verts, tris);
    println!(
        "ours, open split: read {:.1} ms, decompress {:.1} ms, index {:.1} ms, meshes {:.1} ms",
        ms(parts.0),
        ms(parts.1),
        ms(parts.2),
        ms(parts.3)
    );
    let (sg, sc, op, pr) = (median(startup_gpu), median(startup_cpu), median(opens), median(preps));
    match &original {
        Some(o) => {
            println!("\n{}{:>14} {:>16}    faster", " ".repeat(45), crate::APP_NAME, format!("original {}", o.version));
            let row = |name: &str, ours: f64, theirs: f64| {
                println!("{name:<44} {ours:>11.1} ms {theirs:>13.1} ms {:>8.1}x", theirs / ours);
            };
            row("start-up, process launch to exit (no GPU)", sc, o.startup);
            row("start-up with GPU device and pipelines", sg, o.startup);
            row("open file (to scene and meshes in memory)", op, o.open);
            row("draw-ready: normals + triangles", pr, o.prep);
            println!("(the original's depsgraph evaluation after open: {:.1} ms, not counted above)", o.eval);
        }
        None => {
            println!("start-up: {sc:.1} ms without GPU, {sg:.1} ms with GPU; open {op:.1} ms; draw-ready {pr:.1} ms");
            println!("(pass --blender PATH to time the original the same way)");
        }
    }
    if let Some(l) = gpu_line {
        println!("{l}");
    }
    Ok(())
}
