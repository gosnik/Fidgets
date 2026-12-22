//! Draws a scene into a texture, after `scene_renderer.cpp`.

use bytemuck::{Pod, Zeroable};
use wgpu::{BufferUsages, TextureFormat, TextureUsages};

use crate::{
    draw::{Drawing, Instance, MESHES},
    geometry::OrbitCamera,
};

const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
const DEPTH: TextureFormat = TextureFormat::Depth24Plus;
const LAYERS: [TextureFormat; 2] = [TextureFormat::Rgba16Float, TextureFormat::R16Float];
const SAMPLES: u32 = 4;
const LARGEST_SIDE: f32 = 4096.0;
const VERTEX_BYTES: u64 = 32;
const TEXTURE_SIDE: u32 = 64;
const BACKGROUND: wgpu::Color = wgpu::Color { r: 0.075, g: 0.11, b: 0.15, a: 1.0 };
/// Opacity of a translucent material.
const TRANSLUCENT: f32 = 0.35;

/// Skin of a material that stays on the GPU.
#[derive(Clone, Copy)]
pub struct MaterialSkin<'a> {
    pub vertices: &'a wgpu::Buffer,
    pub draw: &'a wgpu::Buffer,
    pub translucent: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    view_projection: [[f32; 4]; 4],
    eye: [f32; 4],
}

/// Vertices that change in every frame.
struct Stream {
    label: &'static str,
    buffer: wgpu::Buffer,
}

impl Stream {
    fn new(device: &wgpu::Device, label: &'static str, size: u64) -> Self {
        let usage = BufferUsages::VERTEX | BufferUsages::COPY_DST;
        let descriptor =
            wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false };
        Self { label, buffer: device.create_buffer(&descriptor) }
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        let size = bytes.len() as u64;
        if size > self.buffer.size() {
            *self = Self::new(device, self.label, size.next_power_of_two());
        }
        queue.write_buffer(&self.buffer, 0, bytes);
    }
}

struct Target {
    size: [u32; 2],
    color: wgpu::TextureView,
    samples: wgpu::TextureView,
    depth: wgpu::TextureView,
    layers: Option<Layers>,
}

struct Layers {
    samples: [wgpu::TextureView; 2],
    resolved: [wgpu::TextureView; 2],
    bindings: wgpu::BindGroup,
}

struct MaterialPipelines {
    surface: wgpu::RenderPipeline,
    layer: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    meshes: Vec<(wgpu::Buffer, u32)>,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    opaque: wgpu::RenderPipeline,
    transparent: wgpu::RenderPipeline,
    transparent_skin: wgpu::RenderPipeline,
    /// Only where there are compute shaders.
    material: Option<MaterialPipelines>,
    instances: Stream,
    skins: Stream,
    target: Option<Target>,
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height]: [u32; 2],
    format: TextureFormat,
    sample_count: u32,
    usage: TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// The meshes and the pattern that `archive/tools` generated.
fn components() -> (Vec<&'static [u8]>, &'static [u8]) {
    let bytes: &'static [u8] = include_bytes!("../assets/components.bin");
    let (header, mut rest) = bytes.split_at(4 * MESHES);
    let mut meshes = Vec::new();
    for count in header.chunks_exact(4) {
        let count = u32::from_le_bytes([count[0], count[1], count[2], count[3]]);
        let (mesh, tail) = rest.split_at(count as usize * VERTEX_BYTES as usize);
        meshes.push(mesh);
        rest = tail;
    }
    (meshes, rest)
}

struct Look<'a> {
    label: &'a str,
    vertex: &'a str,
    fragment: &'a str,
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    targets: &'a [Option<wgpu::ColorTargetState>],
    /// Whether it hides what comes later.
    solid: bool,
    cull: bool,
    samples: u32,
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    look: Look<'_>,
) -> wgpu::RenderPipeline {
    let compilation_options = wgpu::PipelineCompilationOptions::default();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(look.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(look.vertex),
            compilation_options: compilation_options.clone(),
            buffers: look.buffers,
        },
        primitive: wgpu::PrimitiveState {
            cull_mode: look.cull.then_some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(look.solid),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: look.samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(look.fragment),
            compilation_options,
            targets: look.targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn target(
    format: TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let (meshes, pattern) = components();
        let meshes = meshes.into_iter().map(|mesh| {
            let count = (mesh.len() as u64 / VERTEX_BYTES) as u32;
            (upload(device, queue, "Fidgets component", mesh, BufferUsages::VERTEX), count)
        });
        let side = [TEXTURE_SIDE; 2];
        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        let patterns = texture(device, "Fidgets pattern", side, COLOR, 1, usage);
        queue.write_texture(
            patterns.as_image_copy(),
            pattern,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * TEXTURE_SIDE),
                rows_per_image: None,
            },
            patterns.size(),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Fidgets pattern"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = [0u8; size_of::<View>()];
        let uniform = upload(device, queue, "Fidgets view", &view, BufferUsages::UNIFORM);
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let bindings_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fidgets scene"),
            entries: &[
                entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets scene"),
            layout: &bindings_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &patterns.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets scene"),
            bind_group_layouts: &[Some(&bindings_layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets scene"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let shape = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
        let placement = wgpu::vertex_attr_array![
            3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4,
            8 => Float32x4
        ];
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: VERTEX_BYTES,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &shape,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Instance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &placement,
            }),
        ];
        let scene = |label, solid: bool, cull| {
            let blend = (!solid).then_some(wgpu::BlendState::ALPHA_BLENDING);
            let look = Look {
                label,
                vertex: "mesh_vertex",
                fragment: "surface",
                buffers: &buffers,
                targets: &[target(COLOR, blend)],
                solid,
                cull,
                samples: SAMPLES,
            };
            pipeline(device, &layout, &module, look)
        };
        let computes = device.limits().max_compute_invocations_per_workgroup > 0;
        Self {
            meshes: meshes.collect(),
            uniform,
            bindings,
            opaque: scene("Fidgets opaque", true, true),
            transparent: scene("Fidgets transparent", false, false),
            transparent_skin: scene("Fidgets transparent skin", false, true),
            material: computes.then(|| MaterialPipelines::new(device, &layout, &module)),
            instances: Stream::new(device, "Fidgets instances", 1 << 16),
            skins: Stream::new(device, "Fidgets skins", 1 << 16),
            target: None,
            device: device.clone(),
            queue: queue.clone(),
        }
    }

    fn make_target(&self, size: [u32; 2], layered: bool) -> Target {
        let attachment = TextureUsages::RENDER_ATTACHMENT;
        let shown = attachment | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC;
        let view = |label, format, samples, usage| {
            texture(&self.device, label, size, format, samples, usage)
                .create_view(&Default::default())
        };
        let layers = self.material.as_ref().filter(|_| layered).map(|pipelines| {
            let resolved = LAYERS.map(|format| view("Fidgets layers", format, 1, shown));
            let entry = |binding: usize| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: wgpu::BindingResource::TextureView(&resolved[binding]),
            };
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Fidgets layers"),
                layout: &pipelines.resolve.get_bind_group_layout(0),
                entries: &[entry(0), entry(1)],
            });
            let samples =
                LAYERS.map(|format| view("Fidgets layer samples", format, SAMPLES, attachment));
            Layers { samples, resolved, bindings }
        });
        Target {
            size,
            color: view("Fidgets picture", COLOR, 1, shown),
            samples: view("Fidgets picture samples", COLOR, SAMPLES, attachment),
            depth: view("Fidgets depth", DEPTH, SAMPLES, attachment),
            layers,
        }
    }

    /// Draw a picture. Also tells whether it is a new texture.
    pub fn draw(
        &mut self,
        camera: &OrbitCamera,
        [width, height]: [f32; 2],
        mut drawing: Drawing,
        material: Option<MaterialSkin<'_>>,
    ) -> (&wgpu::TextureView, bool) {
        let scale = (LARGEST_SIDE / width.max(height).max(1.0)).min(1.0);
        let size = [width, height].map(|side| ((side * scale) as u32).max(1));
        let layered = material.is_some_and(|skin| skin.translucent) && self.material.is_some();
        let current = self.target.as_ref();
        let fits = current.is_some_and(|t| t.size == size && t.layers.is_some() == layered);
        if !fits {
            self.target = Some(self.make_target(size, layered));
        }

        let eye = camera.eye();
        let view = View {
            view_projection: camera.view_projection(width / height).to_cols_array_2d(),
            eye: eye.extend(if layered { TRANSLUCENT } else { 1.0 }).to_array(),
        };
        self.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&view));
        let solids = drawing.sort(eye);
        let mut instances: Vec<Instance> = drawing.meshes.iter().map(|(_, i)| *i).collect();
        let mut vertices: Vec<[f32; 8]> = Vec::new();
        for skin in &drawing.skins {
            instances.push(skin.look);
            vertices.extend(skin.vertices.iter().map(|vertex| {
                let ([x, y, z], [i, j, k]) = (vertex.position.to_array(), vertex.normal.to_array());
                [x, y, z, i, j, k, vertex.uv[0], vertex.uv[1]]
            }));
        }
        self.instances.write(&self.device, &self.queue, bytemuck::cast_slice(&instances));
        self.skins.write(&self.device, &self.queue, bytemuck::cast_slice(&vertices));

        let mut commands = self.device.create_command_encoder(&Default::default());
        let target = self.target.as_ref().expect("the target was just made");
        {
            let clear = wgpu::LoadOp::Clear(BACKGROUND);
            let resolve = target.layers.is_none().then_some(&target.color);
            let mut pass = begin(
                &mut commands,
                &[attach(&target.samples, resolve, clear)],
                &target.depth,
                true,
            );
            pass.set_bind_group(0, &self.bindings, &[]);
            self.draw_meshes(&mut pass, &drawing, 0..solids);
            self.draw_skins(&mut pass, &drawing, true);
            if let (Some(pipelines), Some(skin), false) = (&self.material, material, layered) {
                pass.set_pipeline(&pipelines.surface);
                skin.draw(&mut pass);
            }
            self.draw_meshes(&mut pass, &drawing, solids..drawing.meshes.len());
            self.draw_skins(&mut pass, &drawing, false);
        }
        if let (Some(layers), Some(pipelines), Some(skin)) =
            (&target.layers, &self.material, material)
        {
            {
                let clear = |a| wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a });
                let [sum, weight] = &layers.samples;
                let [sum_out, weight_out] = &layers.resolved;
                let attachments = [
                    attach(sum, Some(sum_out), clear(1.0)),
                    attach(weight, Some(weight_out), clear(0.0)),
                ];
                let mut pass = begin(&mut commands, &attachments, &target.depth, false);
                pass.set_bind_group(0, &self.bindings, &[]);
                pass.set_pipeline(&pipelines.layer);
                skin.draw(&mut pass);
            }
            let whole = attach(&target.samples, Some(&target.color), wgpu::LoadOp::Load);
            let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Fidgets layers"),
                color_attachments: &[whole],
                ..Default::default()
            });
            pass.set_pipeline(&pipelines.resolve);
            pass.set_bind_group(0, &layers.bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([commands.finish()]);
        (&target.color, !fits)
    }

    fn draw_meshes(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        drawing: &Drawing,
        range: std::ops::Range<usize>,
    ) {
        let mut start = range.start;
        for run in drawing.meshes[range].chunk_by(|a, b| a.0 == b.0) {
            let (mesh, instance) = &run[0];
            let (vertices, count) = &self.meshes[*mesh];
            pass.set_pipeline(if instance.is_opaque() { &self.opaque } else { &self.transparent });
            pass.set_vertex_buffer(0, vertices.slice(..));
            // WebGL2 has no first instance.
            pass.set_vertex_buffer(1, self.instances.buffer.slice(instance_offset(start)..));
            pass.draw(0..*count, 0..run.len() as u32);
            start += run.len();
        }
    }

    fn draw_skins(&self, pass: &mut wgpu::RenderPass<'_>, drawing: &Drawing, opaque: bool) {
        let mut offset = 0;
        for (index, skin) in drawing.skins.iter().enumerate() {
            let count = skin.vertices.len() as u32;
            if skin.look.is_opaque() == opaque {
                let look = instance_offset(drawing.meshes.len() + index);
                pass.set_pipeline(if opaque { &self.opaque } else { &self.transparent_skin });
                pass.set_vertex_buffer(0, self.skins.buffer.slice(offset..));
                pass.set_vertex_buffer(1, self.instances.buffer.slice(look..));
                pass.draw(0..count, 0..1);
            }
            offset += u64::from(count) * VERTEX_BYTES;
        }
    }

    pub fn has_translucent_material(&self) -> bool {
        self.material.is_some()
    }
}

fn instance_offset(index: usize) -> u64 {
    (index * size_of::<Instance>()) as u64
}

fn attach<'a>(
    view: &'a wgpu::TextureView,
    resolve_target: Option<&'a wgpu::TextureView>,
    load: wgpu::LoadOp<wgpu::Color>,
) -> Option<wgpu::RenderPassColorAttachment<'a>> {
    let ops = wgpu::Operations { load, store: wgpu::StoreOp::Store };
    Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target, ops })
}

fn begin<'a>(
    commands: &'a mut wgpu::CommandEncoder,
    color_attachments: &[Option<wgpu::RenderPassColorAttachment<'_>>],
    depth: &wgpu::TextureView,
    clear: bool,
) -> wgpu::RenderPass<'a> {
    let load = if clear { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load };
    commands.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Fidgets scene"),
        color_attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

impl MaterialSkin<'_> {
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.draw_indirect(self.draw, 0);
    }
}

impl MaterialPipelines {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
    ) -> Self {
        let lanes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: 32,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &lanes,
        })];
        let look = |label, fragment, targets, solid| Look {
            label,
            vertex: "material_vertex",
            fragment,
            buffers: &buffers,
            targets,
            solid,
            cull: solid,
            samples: SAMPLES,
        };
        let product = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let surface = [target(COLOR, None)];
        let layers = LAYERS.map(|format| target(format, Some(product)));
        let resolve = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets layers"),
            source: wgpu::ShaderSource::Wgsl(include_str!("resolve.wgsl").into()),
        });
        let over = [target(COLOR, Some(wgpu::BlendState::ALPHA_BLENDING))];
        let resolve = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Fidgets layers"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &resolve,
                entry_point: Some("whole_view"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: SAMPLES, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &resolve,
                entry_point: Some("resolve"),
                compilation_options: Default::default(),
                targets: &over,
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            surface: pipeline(
                device,
                layout,
                module,
                look("Fidgets material", "surface", &surface, true),
            ),
            layer: pipeline(
                device,
                layout,
                module,
                look("Fidgets material layer", "layer", &layers, false),
            ),
            resolve,
        }
    }
}
