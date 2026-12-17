// SPDX-FileCopyrightText: 2018-2022 Blender Authors
// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Ported from source/blender/draw/engines/workbench/shaders/workbench_world_light.bsl.hh and
// the opaque prepass/resolve of the solid mode (v5.3.1). The original renders normals and
// material into buffers and lights them in a resolve pass; here both happen in one forward pass
// (same lighting maths, no intermediate buffers).

struct Light {
    direction: vec4<f32>,
    specular_color: vec4<f32>,
    diffuse_color_wrap: vec4<f32>,
};

struct WorldData {
    lights: array<Light, 4>,
    ambient_color: vec4<f32>,
    // x: use_specular, y: is_perspective, z: lighting mode (0 flat, 1 studio)
    flags: vec4<u32>,
};

struct DrawData {
    mvp: mat4x4<f32>,
    model_view: mat4x4<f32>,
    normal0: vec4<f32>,
    normal1: vec4<f32>,
    normal2: vec4<f32>,
    // rgb: base colour (linear), a: alpha
    color: vec4<f32>,
    // x: roughness (already remapped and quantized), y: metallic
    material: vec4<f32>,
    // x: object id (1-based)
    ids: vec4<u32>,
};

@group(0) @binding(0) var<uniform> world: WorldData;
@group(1) @binding(0) var<uniform> draw: DrawData;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nor: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) view_pos: vec3<f32>,
    @location(1) view_nor: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = draw.mvp * vec4<f32>(in.pos, 1.0);
    out.view_pos = (draw.model_view * vec4<f32>(in.pos, 1.0)).xyz;
    let nmat = mat3x3<f32>(draw.normal0.xyz, draw.normal1.xyz, draw.normal2.xyz);
    out.view_nor = nmat * in.nor.xyz;
    return out;
}

// [Drobot2014a] Low Level Optimizations for GCN.
fn fast_rcp(v: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<i32>(0x7eef370b) - bitcast<vec4<i32>>(v));
}

fn brdf_approx(spec_color: vec3<f32>, roughness: f32, NV: f32) -> vec3<f32> {
    let fresnel = exp2(-8.35 * NV) * (1.0 - roughness);
    return mix(spec_color, vec3<f32>(1.0), fresnel);
}

// Normalized Blinn shading.
fn blinn_specular(shininess: vec4<f32>, spec_angle: vec4<f32>, NL: vec4<f32>) -> vec4<f32> {
    let normalization_factor = shininess * 0.125 + 1.0;
    return pow(spec_angle, shininess) * NL * normalization_factor;
}

// NL need to be unclamped. w in [0..1] range.
fn wrapped_lighting(NL: vec4<f32>, w: vec4<f32>) -> vec4<f32> {
    let w_1 = w + 1.0;
    let denom = fast_rcp(w_1 * w_1);
    return clamp((NL + w) * denom, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn get_world_lighting(base_color: vec3<f32>, roughness: f32, metallic: f32, N: vec3<f32>, I: vec3<f32>) -> vec3<f32> {
    var specular_color: vec3<f32>;
    var diffuse_color: vec3<f32>;
    let use_specular = world.flags.x != 0u;
    if (use_specular) {
        diffuse_color = mix(base_color, vec3<f32>(0.0), metallic);
        specular_color = mix(vec3<f32>(0.05), base_color, metallic);
    } else {
        diffuse_color = base_color;
        specular_color = vec3<f32>(0.0);
    }
    var specular_light = world.ambient_color.rgb;
    var diffuse_light = world.ambient_color.rgb;
    let wrap = vec4<f32>(
        world.lights[0].diffuse_color_wrap.a,
        world.lights[1].diffuse_color_wrap.a,
        world.lights[2].diffuse_color_wrap.a,
        world.lights[3].diffuse_color_wrap.a);
    if (use_specular) {
        let R = -reflect(I, N);
        var spec_angle: vec4<f32>;
        var spec_NL: vec4<f32>;
        var wrapped_NL: vec4<f32>;
        for (var i = 0; i < 4; i++) {
            let L = world.lights[i].direction.xyz;
            let half_dir = normalize(L + I);
            wrapped_NL[i] = dot(L, R);
            spec_angle[i] = saturate(dot(half_dir, N));
            spec_NL[i] = saturate(dot(L, N));
        }
        var gloss = vec4<f32>(1.0 - roughness);
        // Reduce gloss for smooth light (simulate a bigger light).
        gloss *= 1.0 - wrap;
        let shininess = exp2(10.0 * gloss + 1.0);
        var spec_light = blinn_specular(shininess, spec_angle, spec_NL);
        // Simulate environment light.
        let w = mix(wrap, vec4<f32>(1.0), roughness);
        let spec_env = wrapped_lighting(wrapped_NL, w);
        spec_light = mix(spec_light, spec_env, wrap * wrap);
        for (var i = 0; i < 4; i++) {
            specular_light += spec_light[i] * world.lights[i].specular_color.rgb;
        }
        let NV = saturate(dot(N, I));
        specular_color = brdf_approx(specular_color, roughness, NV);
    }
    specular_light *= specular_color;
    var diff_NL: vec4<f32>;
    for (var i = 0; i < 4; i++) {
        diff_NL[i] = dot(world.lights[i].direction.xyz, N);
    }
    let diff_light = wrapped_lighting(diff_NL, wrap);
    for (var i = 0; i < 4; i++) {
        diffuse_light += diff_light[i] * world.lights[i].diffuse_color_wrap.rgb;
    }
    // Energy conservation with coloured specular looks strange: use a monochromatic intensity.
    let spec_energy = dot(specular_color, vec3<f32>(0.33333));
    diffuse_light *= diffuse_color * (1.0 - spec_energy);
    return diffuse_light + specular_light;
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) id: u32,
};

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> FsOut {
    var N = normalize(in.view_nor);
    // The original's normal_encode flips back faces.
    if (!front) {
        N = -N;
    }
    var I = vec3<f32>(0.0, 0.0, 1.0);
    if (world.flags.y != 0u) {
        I = -normalize(in.view_pos);
    }
    var color = draw.color.rgb;
    if (world.flags.z == 1u) {
        color = get_world_lighting(draw.color.rgb, draw.material.x, draw.material.y, N, I);
    }
    var out: FsOut;
    out.color = vec4<f32>(color, 1.0);
    out.id = draw.ids.x;
    return out;
}
