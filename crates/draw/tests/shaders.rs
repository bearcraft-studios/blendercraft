// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Every WGSL shader parses and validates (as wgpu would at run time), so a shader mistake
//! fails the tests instead of a frame.

#![allow(clippy::unwrap_used, clippy::panic)]

fn check(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
}

#[test]
fn shaders_validate() {
    check("workbench_solid", include_str!("../src/shaders/workbench_solid.wgsl"));
    check("overlay_grid", include_str!("../src/shaders/overlay_grid.wgsl"));
    check("composite", include_str!("../src/shaders/composite.wgsl"));
}
