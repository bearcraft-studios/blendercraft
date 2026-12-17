// SPDX-FileCopyrightText: 2026 BlenderCraft authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU side: the device, the scene's meshes on the GPU, and the three passes of a frame
//! (solid shading, floor grid, outlines and output).

use crate::extract::{MeshBatch, Vertex, extract};
use crate::studiolight::{self, StudioLight};
use crate::theme;
use blenkernel::material::MaterialDisplay;
use blenkernel::view3d::{Shading, color_type, lighting, shading_flag};
use blenkernel::{DisplayScene, Mesh};
use blenlib::Float4x4;
use blenloader::BlendFile;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

/// The GPU device.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    /// A device with no window (tests, captures, benchmarks). `WGPU_BACKEND` picks backends;
    /// otherwise one backend is brought up at a time, in order of preference, so start-up pays
    /// for one driver, not every driver on the machine.
    pub fn headless() -> Result<Gpu, String> {
        if std::env::var_os("WGPU_BACKEND").is_some() {
            return Gpu::create(
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env()),
                None,
            );
        }
        let mut last = String::from("no GPU backend");
        for backends in [wgpu::Backends::VULKAN, wgpu::Backends::METAL, wgpu::Backends::DX12, wgpu::Backends::GL] {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
            desc.backends = backends;
            match Gpu::create(wgpu::Instance::new(desc), None) {
                Ok(gpu) => return Ok(gpu),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    /// A device that can draw into `surface`, made from `instance`.
    pub fn for_surface(instance: wgpu::Instance, surface: &wgpu::Surface<'_>) -> Result<Gpu, String> {
        Gpu::create(instance, Some(surface))
    }

    fn create(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Gpu, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU: {e}"))?;
        let info = adapter.get_info();
        log::info!("GPU: {} ({:?}), driver {} {}", info.name, info.backend, info.driver, info.driver_info);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("blendercraft"),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| format!("the GPU's device: {e}"))?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| log::error!("GPU error: {e}")));
        Ok(Gpu { instance, adapter, device, queue })
    }

    #[must_use]
    pub fn describe(&self) -> String {
        let i = self.adapter.get_info();
        format!("{} ({:?})", i.name, i.backend)
    }
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    ranges: Vec<Range<u32>>,
}

struct DrawItem {
    mesh: u32,
    world: Float4x4,
    materials: Vec<MaterialDisplay>,
}

/// Timings and sizes of putting a scene on the GPU.
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneStats {
    pub meshes: usize,
    pub objects: usize,
    pub vertices: usize,
    pub triangles: usize,
    /// Reading meshes out of the file (parallel over meshes).
    pub read: Duration,
    /// Normals, triangles and vertex arrays (parallel over meshes and inside each).
    pub extract: Duration,
    pub upload: Duration,
}

/// The scene's meshes and objects on the GPU.
pub struct GpuScene {
    meshes: HashMap<u32, GpuMesh>,
    items: Vec<DrawItem>,
    object_flags: wgpu::Buffer,
    pub stats: SceneStats,
}

impl GpuScene {
    /// Reads, extracts (in parallel) and uploads every mesh the scene shows.
    pub fn build(gpu: &Gpu, file: &BlendFile, scene: &DisplayScene) -> Result<GpuScene, String> {
        let (batches, mut stats) = extract_scene(file, scene);
        let t = Instant::now();
        let mut meshes = HashMap::new();
        for (block, batch) in batches {
            if batch.indices.is_empty() {
                continue;
            }
            let vertices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh vertices"),
                contents: bytemuck::cast_slice(&batch.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let indices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh indices"),
                contents: bytemuck::cast_slice(&batch.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            meshes.insert(block, GpuMesh { vertices, indices, ranges: batch.material_ranges });
        }
        let mut items = Vec::new();
        let mut flags = Vec::new();
        for o in scene.mesh_objects() {
            let Some(mesh) = o.data.filter(|m| meshes.contains_key(m)) else { continue };
            items.push(DrawItem { mesh, world: o.world, materials: o.materials.clone() });
            flags.push(u32::from(o.selected) | (u32::from(o.active) << 1));
        }
        if flags.is_empty() {
            flags.push(0);
        }
        let object_flags = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("object flags"),
            contents: bytemuck::cast_slice(&flags),
            usage: wgpu::BufferUsages::STORAGE,
        });
        stats.objects = items.len();
        stats.upload = t.elapsed();
        Ok(GpuScene { meshes, items, object_flags, stats })
    }
}

/// Reads and extracts every distinct mesh of the scene, in parallel. CPU only.
#[must_use]
pub fn extract_scene(file: &BlendFile, scene: &DisplayScene) -> (Vec<(u32, MeshBatch)>, SceneStats) {
    let blocks = scene.meshes();
    // Slots per mesh: the largest slot count of the objects using it.
    let mut slots: HashMap<u32, usize> = HashMap::new();
    for o in scene.mesh_objects() {
        if let Some(m) = o.data {
            let s = slots.entry(m).or_insert(1);
            *s = (*s).max(o.materials.len());
        }
    }
    let t0 = Instant::now();
    let read: Vec<(u32, Mesh<'_>)> = blocks
        .par_iter()
        .filter_map(|&b| {
            let block = file.block(b)?;
            match Mesh::read(block) {
                Ok(m) => Some((b, m)),
                Err(e) => {
                    log::warn!("{e}");
                    None
                }
            }
        })
        .collect();
    let read_time = t0.elapsed();
    let t1 = Instant::now();
    let batches: Vec<(u32, MeshBatch)> =
        read.par_iter().map(|(b, m)| (*b, extract(m, slots.get(b).copied().unwrap_or(1)))).collect();
    let extract_time = t1.elapsed();
    let stats = SceneStats {
        meshes: batches.len(),
        objects: 0,
        vertices: batches.iter().map(|(_, b)| b.vertices.len()).sum(),
        triangles: batches.iter().map(|(_, b)| b.indices.len() / 3).sum(),
        read: read_time,
        extract: extract_time,
        upload: Duration::ZERO,
    };
    (batches, stats)
}

/// What to draw a frame with.
#[derive(Debug, Clone)]
pub struct FrameSettings {
    /// World to view.
    pub viewmat: Float4x4,
    /// OpenGL-style projection (depth -1..1).
    pub winmat: Float4x4,
    pub is_persp: bool,
    pub clip_end: f32,
    pub shading: Shading,
    /// Grid and selection outline (the viewport); off for a render through the camera.
    pub overlays: bool,
    /// Background, linear RGB.
    pub background: [f32; 3],
}

impl FrameSettings {
    /// The theme's viewport background as linear RGB.
    #[must_use]
    pub fn theme_background() -> [f32; 3] {
        let b = theme::linear_rgb(theme::shade(theme::BACK, 0));
        [b[0], b[1], b[2]]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightGpu {
    direction: [f32; 4],
    specular_color: [f32; 4],
    diffuse_color_wrap: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WorldGpu {
    lights: [LightGpu; 4],
    ambient_color: [f32; 4],
    flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawGpu {
    mvp: [[f32; 4]; 4],
    model_view: [[f32; 4]; 4],
    normal: [[f32; 4]; 3],
    color: [f32; 4],
    material: [f32; 4],
    ids: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridGpu {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    grid: [f32; 4],
    emphasis: [f32; 4],
    axis_x: [f32; 4],
    axis_y: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeGpu {
    outline: [f32; 4],
    active: [f32; 4],
    selected: [f32; 4],
    flags: [u32; 4],
}

/// Uniforms for each draw sit this far apart (the dynamic offset alignment).
const DRAW_STRIDE: u64 = 256;

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct Targets {
    size: (u32, u32),
    color: wgpu::TextureView,
    id: wgpu::TextureView,
    depth: wgpu::TextureView,
}

/// The passes and their buffers.
pub struct Renderer {
    solid: wgpu::RenderPipeline,
    grid: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    world_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    grid_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    draw_buffer: Option<(wgpu::Buffer, u64)>,
    targets: Option<Targets>,
    pub output_format: wgpu::TextureFormat,
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, dynamic: bool, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn layout(device: &wgpu::Device, label: &str, bgls: &[&wgpu::BindGroupLayout]) -> wgpu::PipelineLayout {
    let list: Vec<Option<&wgpu::BindGroupLayout>> = bgls.iter().map(|b| Some(*b)).collect();
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &list,
        immediate_size: 0,
    })
}

fn mat(m: &Float4x4) -> [[f32; 4]; 4] {
    m.0
}

fn quantize_unit(x: f32) -> f32 {
    // `unit_float_to_uchar_clamp`, then back to 0..1 as the shader decodes it.
    ((x.clamp(0.0, 1.0) * 255.0 + 0.5).floor()).min(255.0) / 255.0
}

/// The roughness and metallic the solid mode lights with. `Material::pack_data` stores
/// sqrt(roughness) and metallic in 8 bits each; the opaque prepass then packs them into the
/// alpha of a half-float buffer (`float_pair_encode`): roughness in 5 bits and metallic in 3,
/// truncated. Reproduced here so highlights match.
fn material_roughness_metallic(roughness: f32, metallic: f32) -> [f32; 2] {
    let r8 = quantize_unit(roughness.max(0.0).sqrt());
    let m8 = quantize_unit(metallic);
    [(r8 * 31.0).trunc() / 31.0, (m8 * 7.0).trunc() / 7.0]
}

impl Renderer {
    /// A renderer whose final pass writes `output_format` (an sRGB format applies the view
    /// transform's display encoding).
    #[must_use]
    pub fn new(gpu: &Gpu, output_format: wgpu::TextureFormat) -> Renderer {
        let device = &gpu.device;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let world_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world"),
            entries: &[uniform_entry(0, vf, false, size_of::<WorldGpu>() as u64)],
        });
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw"),
            entries: &[uniform_entry(0, vf, true, size_of::<DrawGpu>() as u64)],
        });
        let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grid"),
            entries: &[uniform_entry(0, vf, false, size_of::<GridGpu>() as u64)],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(1, wgpu::TextureSampleType::Uint),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT, false, size_of::<CompositeGpu>() as u64),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let solid_sm = module("workbench solid", include_str!("shaders/workbench_solid.wgsl"));
        let grid_sm = module("overlay grid", include_str!("shaders/overlay_grid.wgsl"));
        let comp_sm = module("composite", include_str!("shaders/composite.wgsl"));

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm16x4, offset: 12, shader_location: 1 },
            ],
        };
        let solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("workbench solid"),
            layout: Some(&layout(device, "workbench solid", &[&world_bgl, &draw_bgl])),
            vertex: wgpu::VertexState {
                module: &solid_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &solid_sm,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState { format: ID_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        let grid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay grid"),
            layout: Some(&layout(device, "overlay grid", &[&grid_bgl])),
            vertex: wgpu::VertexState {
                module: &grid_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &grid_sm,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let composite = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite"),
            layout: Some(&layout(device, "composite", &[&composite_bgl])),
            vertex: wgpu::VertexState {
                module: &comp_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &comp_sm,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Renderer {
            solid,
            grid,
            composite,
            world_bgl,
            draw_bgl,
            grid_bgl,
            composite_bgl,
            draw_buffer: None,
            targets: None,
            output_format,
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if self.targets.as_ref().is_some_and(|t| t.size == (w, h)) {
            return;
        }
        let make = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let tb = wgpu::TextureUsages::TEXTURE_BINDING;
        self.targets = Some(Targets {
            size: (w, h),
            color: make("color", COLOR_FORMAT, rt | tb),
            id: make("object id", ID_FORMAT, rt | tb),
            depth: make("depth", DEPTH_FORMAT, rt),
        });
    }

    fn world_data(shading: &Shading) -> WorldGpu {
        let sl: StudioLight = studiolight::DEFAULT;
        let mut lights = [LightGpu::zeroed(); 4];
        for (dst, l) in lights.iter_mut().zip(sl.lights.iter()) {
            *dst = if l.flag {
                LightGpu {
                    direction: [l.vec[0], l.vec[1], l.vec[2], 0.0],
                    specular_color: [l.spec[0], l.spec[1], l.spec[2], 0.0],
                    diffuse_color_wrap: [l.col[0], l.col[1], l.col[2], l.smooth],
                }
            } else {
                LightGpu { direction: [1.0, 0.0, 0.0, 0.0], specular_color: [0.0; 4], diffuse_color_wrap: [0.0; 4] }
            };
        }
        let use_specular = shading.flag & shading_flag::SPECULAR_HIGHLIGHT != 0 && sl.specular_pass;
        let mode = if shading.light == lighting::FLAT { 0 } else { 1 };
        WorldGpu {
            lights,
            ambient_color: [sl.ambient[0], sl.ambient[1], sl.ambient[2], 0.0],
            flags: [u32::from(use_specular), 0, mode, 0],
        }
    }

    /// Draws a frame of `scene` into `output` (`w` x `h`, `self.output_format`).
    pub fn render(
        &mut self,
        gpu: &Gpu,
        scene: &GpuScene,
        frame: &FrameSettings,
        output: &wgpu::TextureView,
        w: u32,
        h: u32,
    ) -> wgpu::SubmissionIndex {
        let device = &gpu.device;
        self.ensure_targets(device, w, h);
        let proj = blenkernel::camera::gl_to_zero_one_depth(frame.winmat);
        let view_proj = proj.mul(&frame.viewmat);

        // Per-draw data: one entry per (object, material slot).
        let mut draws: Vec<(usize, usize)> = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (oi, item) in scene.items.iter().enumerate() {
            let Some(mesh) = scene.meshes.get(&item.mesh) else { continue };
            let model_view = frame.viewmat.mul(&item.world);
            let n = model_view.normal_matrix().0;
            for (slot, range) in mesh.ranges.iter().enumerate() {
                if range.is_empty() {
                    continue;
                }
                let m = match frame.shading.color_type {
                    color_type::SINGLE => {
                        MaterialDisplay { color: frame.shading.single_color, alpha: 1.0, roughness: 0.4, metallic: 0.0 }
                    }
                    color_type::OBJECT => {
                        MaterialDisplay { color: [1.0; 3], alpha: 1.0, roughness: 0.4, metallic: 0.0 }
                    }
                    _ => item.materials.get(slot).copied().unwrap_or(MaterialDisplay::DEFAULT),
                };
                let d = DrawGpu {
                    mvp: mat(&view_proj.mul(&item.world)),
                    model_view: mat(&model_view),
                    normal: [
                        [n[0][0], n[0][1], n[0][2], 0.0],
                        [n[1][0], n[1][1], n[1][2], 0.0],
                        [n[2][0], n[2][1], n[2][2], 0.0],
                    ],
                    color: [m.color[0], m.color[1], m.color[2], m.alpha],
                    // Remapped to "Disney" roughness, as `Material::pack_data`.
                    material: {
                        let [r, mt] = material_roughness_metallic(m.roughness, m.metallic);
                        [r, mt, 0.0, 0.0]
                    },
                    ids: [oi as u32 + 1, 0, 0, 0],
                };
                draws.push((oi, slot));
                data.extend_from_slice(bytemuck::bytes_of(&d));
                data.resize(draws.len() * DRAW_STRIDE as usize, 0);
            }
        }
        let needed = (draws.len().max(1) as u64) * DRAW_STRIDE;
        if self.draw_buffer.as_ref().is_none_or(|(_, cap)| *cap < needed) {
            let cap = needed.next_power_of_two();
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("draws"),
                size: cap,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.draw_buffer = Some((buf, cap));
        }
        let Some((draw_buf, _)) = &self.draw_buffer else { return gpu.queue.submit([]) };
        if !data.is_empty() {
            gpu.queue.write_buffer(draw_buf, 0, &data);
        }
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draws"),
            layout: &self.draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: draw_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<DrawGpu>() as u64),
                }),
            }],
        });
        let mut world = Self::world_data(&frame.shading);
        world.flags[1] = u32::from(frame.is_persp);
        let world_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world"),
            contents: bytemuck::bytes_of(&world),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let world_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world"),
            layout: &self.world_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: world_buf.as_entire_binding() }],
        });

        let Some(t) = &self.targets else { return gpu.queue.submit([]) };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        {
            let bg = frame.background;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("solid"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: f64::from(bg[0]),
                                g: f64::from(bg[1]),
                                b: f64::from(bg[2]),
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.id,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.solid);
            pass.set_bind_group(0, &world_bg, &[]);
            let mut bound_mesh = None;
            for (di, (oi, slot)) in draws.iter().enumerate() {
                let Some(item) = scene.items.get(*oi) else { continue };
                let Some(mesh) = scene.meshes.get(&item.mesh) else { continue };
                let Some(range) = mesh.ranges.get(*slot) else { continue };
                if bound_mesh != Some(item.mesh) {
                    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    bound_mesh = Some(item.mesh);
                }
                pass.set_bind_group(1, &draw_bg, &[(di as u64 * DRAW_STRIDE) as u32]);
                pass.draw_indexed(range.clone(), 0, 0..1);
            }
        }
        if frame.overlays {
            let (grid, emphasis, ax, ay) = theme::grid_colors();
            let inv = view_proj.inverted().unwrap_or(Float4x4::IDENTITY);
            let eye = blenkernel::view3d::view_location(&frame.viewmat);
            let fwd_z = frame.viewmat.inverted().map_or(1.0, |m| m.0[2][2]);
            let gd = GridGpu {
                inv_view_proj: mat(&inv),
                view_proj: mat(&view_proj),
                eye: [eye[0], eye[1], eye[2], if frame.is_persp { 1.0 } else { 0.0 }],
                grid: theme::linear_rgb(grid),
                emphasis: theme::linear_rgb(emphasis),
                axis_x: theme::linear_rgb(ax),
                axis_y: theme::linear_rgb(ay),
                params: [frame.clip_end, frame.clip_end, fwd_z, 0.0],
            };
            let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grid"),
                contents: bytemuck::bytes_of(&gd),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let grid_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grid"),
                layout: &self.grid_bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: grid_buf.as_entire_binding() }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("grid"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.grid);
            pass.set_bind_group(0, &grid_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let lin = |c: theme::Rgba8| theme::linear_rgb(theme::shade(c, 0));
            let o = frame.shading.object_outline_color;
            let outline_on = frame.shading.flag & shading_flag::OBJECT_OUTLINE != 0;
            let cd = CompositeGpu {
                outline: [o[0], o[1], o[2], if outline_on { 1.0 } else { 0.0 }],
                active: lin(theme::ACTIVE),
                selected: lin(theme::SELECT),
                flags: [u32::from(frame.overlays), 0, 0, 0],
            };
            let cbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("composite"),
                contents: bytemuck::bytes_of(&cd),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite"),
                layout: &self.composite_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.color) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.id) },
                    wgpu::BindGroupEntry { binding: 2, resource: cbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: scene.object_flags.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()])
    }
}

/// An offscreen output texture for headless frames.
pub struct Offscreen {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub size: (u32, u32),
}

impl Offscreen {
    #[must_use]
    pub fn new(gpu: &Gpu, w: u32, h: u32, format: wgpu::TextureFormat) -> Offscreen {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Offscreen { texture, view, size: (w.max(1), h.max(1)) }
    }

    /// Reads the texture back: 4 bytes a pixel, rows top to bottom.
    pub fn read_rgba(&self, gpu: &Gpu) -> Result<Vec<u8>, String> {
        let (width, height) = self.size;
        let row = width as usize * 4;
        let padded = row.div_ceil(256) * 256;
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let view = buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(row * height as usize);
        for chunk in view.chunks(padded.max(1)) {
            out.extend_from_slice(chunk.get(..row).unwrap_or(chunk));
        }
        drop(view);
        buffer.unmap();
        Ok(out)
    }
}

/// Waits for all submitted GPU work.
pub fn wait_idle(gpu: &Gpu) -> Result<(), String> {
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roughness_and_metallic_quantize_as_the_gbuffer() {
        // Roughness 0.2: sqrt 0.447 -> 114/255 -> 13 of 31.
        assert_eq!(material_roughness_metallic(0.2, 1.0), [13.0 / 31.0, 1.0]);
        // Roughness 0.3: sqrt 0.548 -> 140/255 -> 17 of 31; metallic 0.5 -> 128/255 -> 3 of 7.
        assert_eq!(material_roughness_metallic(0.3, 0.5), [17.0 / 31.0, 3.0 / 7.0]);
    }
}
