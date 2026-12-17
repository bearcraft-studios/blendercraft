// SPDX-FileCopyrightText: 2018-2022 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The last pass: the solid mode's object outline (after the original's
// workbench_effect_outline: opacity = share of the four neighbours with another object id),
// then the selection outline overlay (active and selected colours), written to the output.
// The output format is sRGB, which applies the "Standard" view transform.

struct CompositeData {
    // rgb: shading outline colour, a: 1 when the shading outline is on
    outline: vec4<f32>,
    active_color: vec4<f32>,
    selected_color: vec4<f32>,
    // x: 1 when overlays (selection outline) are on
    flags: vec4<u32>,
};

@group(0) @binding(0) var color_tex: texture_2d<f32>;
@group(0) @binding(1) var id_tex: texture_2d<u32>;
@group(0) @binding(2) var<uniform> c: CompositeData;
// Per object id: bit 0 selected, bit 1 active.
@group(0) @binding(3) var<storage, read> object_flags: array<u32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

fn id_at(p: vec2<i32>, size: vec2<i32>) -> u32 {
    let q = clamp(p, vec2<i32>(0), size - 1);
    return textureLoad(id_tex, q, 0).r;
}

fn flags_of(id: u32) -> u32 {
    if (id == 0u || id > arrayLength(&object_flags)) {
        return 0u;
    }
    return object_flags[id - 1u];
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let size = vec2<i32>(textureDimensions(id_tex));
    var color = textureLoad(color_tex, p, 0).rgb;
    let center = id_at(p, size);
    var n = array<u32, 4>(
        id_at(p + vec2<i32>(-1, 0), size),
        id_at(p + vec2<i32>(1, 0), size),
        id_at(p + vec2<i32>(0, -1), size),
        id_at(p + vec2<i32>(0, 1), size));
    if (c.outline.a > 0.5) {
        var differ = 0.0;
        for (var i = 0; i < 4; i++) {
            if (n[i] != center) {
                differ += 0.25;
            }
        }
        color = mix(color, c.outline.rgb, differ);
    }
    if (c.flags.x != 0u) {
        // Selection outline on both sides of the silhouette of selected objects.
        var best = 0u;
        let fc = flags_of(center);
        for (var i = 0; i < 4; i++) {
            if (n[i] != center) {
                best = max(best, fc);
                best = max(best, flags_of(n[i]));
            }
        }
        if ((best & 2u) != 0u) {
            color = c.active_color.rgb;
        } else if ((best & 1u) != 0u) {
            color = c.selected_color.rgb;
        }
    }
    return vec4<f32>(color, 1.0);
}
