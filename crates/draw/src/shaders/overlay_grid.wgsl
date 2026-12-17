// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The floor grid and the X/Y axis lines of the 3D view. Not yet a port of the original's grid
// overlay (line geometry in four levels); this draws the same plane procedurally per pixel with
// the original's colours (theme grid, emphasis and axis colours) and its three fades (edge of
// grid, steep viewing angles, towards the far clip).

struct GridData {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    // xyz: eye position; w: 1 for perspective views
    eye: vec4<f32>,
    // rgb + alpha, linear
    grid: vec4<f32>,
    emphasis: vec4<f32>,
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    // x: far clip distance, y: grid extent, z: view forward z (ortho fade)
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: GridData;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    // One triangle covering the screen.
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var out: VsOut;
    out.ndc = vec2<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0);
    out.pos = vec4<f32>(out.ndc, 0.0, 1.0);
    return out;
}

fn line_coverage(coord: vec2<f32>, fw: vec2<f32>) -> vec2<f32> {
    // Distance to the nearest line in pixels; 1 px wide lines with a 1 px soft edge.
    let d = abs(fract(coord - 0.5) - 0.5) / max(fw, vec2<f32>(1e-8));
    return 1.0 - clamp(d - 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let near = g.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far = g.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let a = near.xyz / near.w;
    let b = far.xyz / far.w;
    let denom = b.z - a.z;
    let t = select(-1.0, -a.z / denom, abs(denom) > 1e-12);
    let P = mix(a, b, t);
    // Derivatives first, while control flow is still uniform.
    let fw = fwidth(P.xy);
    if (t < 0.0 || t > 1.0) {
        discard;
    }
    let clip = g.view_proj * vec4<f32>(P, 1.0);
    let px_per_unit = 1.0 / max(max(fw.x, fw.y), 1e-8);
    var color = vec4<f32>(0.0);
    // Levels 1, 10, 100, 1000: a level shows once its lines are far enough apart on screen.
    var scale = 1.0;
    for (var level = 0; level < 4; level++) {
        let spacing_px = scale * px_per_unit;
        let fade = clamp((spacing_px - 4.0) / 12.0, 0.0, 1.0);
        if (fade > 0.0) {
            let cov = line_coverage(P.xy / scale, fw / scale);
            let c = max(cov.x, cov.y) * fade;
            let major = line_coverage(P.xy / (scale * 10.0), fw / (scale * 10.0));
            let is_major = max(major.x, major.y);
            let line_color = mix(g.grid, g.emphasis, is_major);
            let la = line_color.a * c;
            color = vec4<f32>(mix(color.rgb, line_color.rgb, la), max(color.a, la));
        }
        scale *= 10.0;
    }
    // Axis lines.
    let ax = 1.0 - clamp(abs(P.y) / max(fw.y, 1e-8) - 0.5, 0.0, 1.0);
    let ay = 1.0 - clamp(abs(P.x) / max(fw.x, 1e-8) - 0.5, 0.0, 1.0);
    if (ax > 0.0) {
        color = vec4<f32>(mix(color.rgb, g.axis_x.rgb, ax), max(color.a, g.axis_x.a * ax));
    }
    if (ay > 0.0) {
        color = vec4<f32>(mix(color.rgb, g.axis_y.rgb, ay), max(color.a, g.axis_y.a * ay));
    }
    if (g.eye.w > 0.5) {
        var V = g.eye.xyz - P;
        let dist = length(V);
        V /= dist;
        // Fade at the edge of the grid.
        color.a *= 1.0 - min(1.0, length(P.xy) / g.params.y);
        // Fade at steep angles.
        let s = 1.0 - abs(V.z);
        color.a *= 1.0 - s * s * s;
        // Fade towards the far clip.
        let far_clip = g.params.x;
        color.a *= 1.0 - smoothstep(0.0, 0.5 * far_clip, dist - 0.5 * far_clip);
    } else {
        let s = 1.0 - abs(g.params.z);
        color.a *= 1.0 - s * s * s;
    }
    if (color.a <= 0.0) {
        discard;
    }
    var out: FsOut;
    out.color = color;
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}
