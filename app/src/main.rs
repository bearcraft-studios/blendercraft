// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The `blendercraft` command.
//!
//! ```text
//! blendercraft info FILE                 what a .blend file holds
//! blendercraft render FILE --out PNG     draw its 3D view without a window
//!              [--size WxH] [--camera]   (--camera: through the scene camera, as a render)
//! blendercraft view FILE                 open it in a window
//! blendercraft bench FILE [--blender EXE] [--runs N] [--gpu]
//!                                        time start-up and opening against the original
//! blendercraft compare A.png B.png       pixel difference of two images
//! ```

mod bench;
mod image;
mod scene_view;
mod viewer;

use std::path::PathBuf;
use std::process::ExitCode;

/// The program's name in one place (a working name).
pub const APP_NAME: &str = "BlenderCraft";

fn usage() -> ExitCode {
    eprintln!(
        "{APP_NAME} {}\n\nusage:\n  blendercraft info FILE\n  blendercraft render FILE --out PNG [--size WxH] [--camera]\n  blendercraft view FILE\n  blendercraft bench FILE [--blender EXE] [--runs N] [--gpu]\n  blendercraft compare A.png B.png",
        env!("CARGO_PKG_VERSION")
    );
    ExitCode::from(2)
}

/// Simple flag parsing: positional arguments and `--name [value]` options.
pub struct Args {
    pub positional: Vec<String>,
    pub options: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: impl Iterator<Item = String>, flags_with_values: &[&str]) -> Args {
        let mut positional = Vec::new();
        let mut options = Vec::new();
        let mut it = raw;
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                let value = if flags_with_values.contains(&name) { it.next() } else { None };
                options.push((name.to_owned(), value));
            } else {
                positional.push(a);
            }
        }
        Args { positional, options }
    }

    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        self.options.iter().any(|(n, _)| n == name)
    }

    #[must_use]
    pub fn value(&self, name: &str) -> Option<&str> {
        self.options.iter().find(|(n, _)| n == name).and_then(|(_, v)| v.as_deref())
    }
}

fn main() -> ExitCode {
    let started = std::time::Instant::now();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let mut raw = std::env::args().skip(1);
    let Some(cmd) = raw.next() else { return usage() };
    let args = Args::parse(raw, &["out", "size", "blender", "runs"]);
    let file = || args.positional.first().map(PathBuf::from);
    let result = match cmd.as_str() {
        "info" => match file() {
            Some(f) => scene_view::info(&f),
            None => return usage(),
        },
        "render" => match (file(), args.value("out")) {
            (Some(f), Some(out)) => {
                scene_view::render(&f, &PathBuf::from(out), args.value("size"), args.flag("camera"))
            }
            _ => return usage(),
        },
        "view" => match file() {
            Some(f) => viewer::run(&f),
            None => return usage(),
        },
        "bench" => match file() {
            Some(f) => bench::run(&f, &args),
            None => return usage(),
        },
        "compare" => match (args.positional.first(), args.positional.get(1)) {
            (Some(a), Some(b)) => image::compare_files(&PathBuf::from(a), &PathBuf::from(b)),
            _ => return usage(),
        },
        // Used by `bench` to time start-up: bring up what a session needs, then quit.
        "startup-probe" => bench::startup_probe(args.flag("no-gpu"), started),
        _ => return usage(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
