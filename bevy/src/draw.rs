//! Draws what lives on the GPU from there.
//!
//! After each step, its results are copied into one of four slots of a buffer
//! that belongs to the plugin. A frame that is being drawn holds two of them,
//! while the next frame steps on and fills the others.

use crate::{Matter, Motion, NoInterpolation, Physics};
use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    camera::visibility::NoFrustumCulling,
    ecs::system::{SystemParamItem, lifetimeless::SRes},
    math::Affine3A,
    mesh::{Indices, MeshTag, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension},
    platform::collections::HashMap,
    prelude::*,
    render::{
        Extract, ExtractSchedule, RenderApp,
        render_resource::{
            AsBindGroup, AsBindGroupError, BindGroupBuilder, BindGroupLayout, BindGroupLayoutEntry,
            BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
            CommandEncoderDescriptor, ShaderStages, UnpreparedBindingResource,
        },
        renderer::{RenderDevice, RenderQueue},
    },
    shader::ShaderRef,
};
use fidgets::{BodyHandle, GpuOptions, MatterHandle, World, gpu::Pipelines};
use std::sync::Arc;

/// A [`StandardMaterial`] for meshes of bodies that may be on the GPU, and for
/// [`Matter`]. They are drawn from the results there, which the
/// [`Transform`]s and [`Physics::points`] get some steps later.
///
/// Give it to an entity with a [`RigidBody`](crate::RigidBody) or to one below
/// it, instead of the plain material. An entity with [`Matter`] needs no mesh.
///
/// It uses the [`MeshTag`] for itself, and matter has no texture coordinates. Skins and
/// morph targets don't work with it.
pub type PhysicsMaterial = ExtendedMaterial<StandardMaterial, FromPhysics>;

/// What a [`PhysicsMaterial`] adds: it follows the physics.
#[derive(Asset, TypePath, Clone, Copy, Debug)]
pub struct FromPhysics {
    /// How large to draw the balls of [`Matter`], times their radius. The skin
    /// of soft bodies is as far away from their nodes.
    pub size: f32,
    /// How much their brightness varies.
    pub variation: f32,
    /// Draw each ball as so many smaller ones that lie around its center, or as
    /// itself if this is 0. About seven make sand look much finer than it is.
    /// The mesh updates when the matter or its material handle changes.
    pub grit: u32,
}

impl Default for FromPhysics {
    fn default() -> Self {
        Self { size: 1.0, variation: 0.0, grit: 0 }
    }
}

/// A [`PhysicsMaterial`] that otherwise looks like this one.
pub fn physics_material(base: impl Into<StandardMaterial>) -> PhysicsMaterial {
    PhysicsMaterial { base: base.into(), extension: FromPhysics::default() }
}

const SHADER: &str = "embedded://bevy_fidgets/draw.wesl";

impl MaterialExtension for FromPhysics {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        SHADER.into()
    }

    fn deferred_vertex_shader() -> ShaderRef {
        SHADER.into()
    }
}

impl AsBindGroup for FromPhysics {
    type Data = ();
    type Param = SRes<Sources>;

    fn label() -> &'static str {
        "physics"
    }

    fn bind_group_data(&self) {}

    fn build_bind_group(
        &self,
        _: &BindGroupLayout,
        device: &RenderDevice,
        sources: &mut SystemParamItem<'_, '_, Self::Param>,
        _: bool,
        output: &mut BindGroupBuilder,
    ) -> Result<(), AsBindGroupError> {
        let look = [self.size, self.variation, 0.0, 0.0];
        let look = device.create_buffer_with_data(&wgpu::util::BufferInitDescriptor {
            label: Some("look of physics"),
            contents: &bytes(&look),
            usage: BufferUsages::UNIFORM,
        });
        let buffers = sources.0.iter().cloned().chain([look]);
        output.extend((100..).zip(buffers.map(UnpreparedBindingResource::Buffer)));
        Ok(())
    }

    fn bind_group_layout_entries(_: &RenderDevice, _: bool) -> Vec<BindGroupLayoutEntry> {
        let entry = |(binding, plain)| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: match plain {
                    true => BufferBindingType::Uniform,
                    false => BufferBindingType::Storage { read_only: true },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        (100..).zip([true, false, false, false, true]).map(entry).collect()
    }
}

/// The moment, the rows, the states and the points, for the render world.
#[derive(Resource, Clone)]
pub struct Sources([Buffer; 4]);

fn bytes<const N: usize>(values: &[f32; N]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}

const SLOTS: usize = 4;
const STATE: u64 = 64;
const POINT: u64 = 16;

const MESH: u32 = 0;
const BODY: u32 = 1;
const BALLS: u32 = 2;
const SKIN: u32 = 3;
const SHARP_BODY: u32 = 4;

/// How a mesh follows, as in the shader.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Row {
    kind: u32,
    /// The body, or the first point.
    index: u32,
    since: u32,
    radius: f32,
    /// From the center of mass, along the axes of the body.
    place: Affine3A,
}

const ROW: usize = 64;

impl Row {
    fn bytes(&self) -> [u8; ROW] {
        let Affine3A { matrix3, translation } = self.place;
        let columns = [matrix3.x_axis, matrix3.y_axis, matrix3.z_axis, translation];
        let [kind, index, since] = [self.kind, self.index, self.since].map(f32::from_bits);
        let ends = [kind, index, since, self.radius];
        let words = columns.iter().zip(ends).flat_map(|(v, end)| [v.x, v.y, v.z, end]);
        let mut result = [0; ROW];
        for (bytes, word) in result.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *bytes = word.to_ne_bytes();
        }
        result
    }
}

/// Where the points of a piece are in the plugin's buffer.
#[derive(Clone, Copy, Debug)]
struct Patch {
    matter: MatterHandle,
    first: u32,
    count: u32,
    /// Which slots know where it rests.
    rests: [bool; SLOTS],
}

/// The plugin's part of the drawing.
#[derive(Resource)]
pub struct Drawing {
    device: wgpu::Device,
    queue: wgpu::Queue,
    states: wgpu::Buffer,
    /// Bodies in a slot.
    bodies: u64,
    points: wgpu::Buffer,
    /// Points in a slot.
    room: u64,
    table: wgpu::Buffer,
    moment: wgpu::Buffer,
    rows: Vec<Row>,
    free: Vec<u32>,
    /// Rows that changed.
    fresh: Vec<u32>,
    patches: Vec<Patch>,
    /// The slots of the last step but one and of the last.
    slots: [usize; 2],
    /// Those of the frame that is being drawn.
    held: [usize; 2],
    part: f32,
    part_before: f32,
    /// Counts the steps.
    step: u32,
    /// The last step before the poses in the other slot got lost.
    lost: bool,
    /// Buffers were replaced since the materials last heard of them.
    replaced: bool,
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl Drawing {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let slots = SLOTS as u64;
        Self {
            states: storage(device, "drawn bodies", slots * STATE),
            points: storage(device, "drawn points", slots * POINT),
            table: storage(device, "drawn meshes", 64 * ROW as u64),
            moment: device.create_buffer(&BufferDescriptor {
                label: Some("drawn moment"),
                size: 32,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            device: device.clone(),
            queue: queue.clone(),
            bodies: 1,
            room: 1,
            rows: Vec::new(),
            free: Vec::new(),
            fresh: Vec::new(),
            patches: Vec::new(),
            slots: [0, 1],
            held: [0, 1],
            part: 1.0,
            part_before: 1.0,
            step: 0,
            lost: true,
            replaced: false,
        }
    }

    fn sources(&self) -> Sources {
        let buffers = [&self.moment, &self.table, &self.states, &self.points];
        Sources(buffers.map(|buffer| buffer.clone().into()))
    }

    /// Choose a row for a mesh.
    fn enter(&mut self) -> u32 {
        let row = self.free.pop().unwrap_or(self.rows.len() as u32);
        if row as usize == self.rows.len() {
            self.rows.push(Row::default());
        }
        self.rows[row as usize] = Row::default();
        self.fresh.push(row);
        row
    }

    fn set(&mut self, row: u32, new: Row) {
        let old = &mut self.rows[row as usize];
        if *old != new {
            *old = new;
            self.fresh.push(row);
        }
    }

    /// Take the results of the step that was just made.
    fn advance(&mut self, world: &World) {
        self.step = self.step.wrapping_add(1);
        self.copy(world);
    }

    /// Fill a slot that no frame needs with the way things are now.
    fn copy(&mut self, world: &World) {
        let taken = [self.held[0], self.held[1], self.slots[1]];
        let slot = (0..SLOTS).find(|slot| !taken.contains(slot)).unwrap_or(0);
        self.slots = [self.slots[1], slot];
        self.lost = false;
        let gpu = world.gpu();
        let moving = world.gpu_info().map_or(0, |info| info.bodies);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("results of the physics"),
        });
        if let Some(gpu) = gpu.filter(|_| moving > 0) {
            let source = gpu.state_buffer();
            let bodies = source.size() / STATE;
            if bodies > self.bodies {
                self.bodies = bodies;
                self.states = storage(&self.device, "drawn bodies", SLOTS as u64 * bodies * STATE);
                (self.replaced, self.lost) = (true, true);
            }
            let at = slot as u64 * self.bodies * STATE;
            encoder.copy_buffer_to_buffer(source, 0, &self.states, at, bodies * STATE);
        }
        for patch in &mut self.patches {
            let at = (slot as u64 * self.room + u64::from(patch.first)) * POINT;
            let there = gpu.and_then(|gpu| {
                let range = gpu.point_range(world.gpu_matter(patch.matter)?).ok()?;
                Some((gpu.point_buffer()?, range))
            });
            if let Some((source, range)) = there {
                patch.rests = [false; SLOTS];
                let size = u64::from(patch.count.min(range.len() as u32)) * POINT;
                let from = u64::from(range.start) * POINT;
                encoder.copy_buffer_to_buffer(source, from, &self.points, at, size);
            } else if let Some(points) = world.points(patch.matter) {
                if !points.sleeping {
                    patch.rests = [false; SLOTS];
                } else if std::mem::replace(&mut patch.rests[slot], true) {
                    continue;
                }
                let places = points.positions.iter().take(patch.count as usize);
                let data: Vec<u8> = places.flat_map(|p| bytes(&[p.x, p.y, p.z, 0.0])).collect();
                self.queue.write_buffer(&self.points, at, &data);
            }
        }
        // Without work of its own this can wait until `send`, when no window
        // is being configured.
        if gpu.is_some() {
            self.queue.submit([encoder.finish()]);
        }
        if self.lost {
            self.slots[0] = slot;
        }
    }

    /// Send what changed, before a frame is drawn.
    fn send(&self) {
        let [last, now] = self.slots.map(|slot| slot as u32);
        let (bodies, room) = (self.bodies as u32, self.room as u32);
        let (part, before) = (self.part.to_bits(), self.part_before.to_bits());
        let step = self.step.wrapping_sub(1);
        let words =
            [last * bodies, now * bodies, last * room, now * room, part, before, step, 0u32];
        let data: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        self.queue.write_buffer(&self.moment, 0, &data);
        if self.fresh.is_empty() {
            return;
        }
        if self.fresh.len() > self.rows.len() / 8 {
            let data: Vec<u8> = self.rows.iter().flat_map(Row::bytes).collect();
            self.queue.write_buffer(&self.table, 0, &data);
            return;
        }
        for &row in &self.fresh {
            let at = u64::from(row) * ROW as u64;
            self.queue.write_buffer(&self.table, at, &self.rows[row as usize].bytes());
        }
    }
}

/// The mesh of an entity has this row.
#[derive(Component, Clone, Copy, Debug)]
pub(crate) struct Drawn {
    row: u32,
    /// Where its body is on the GPU, and since when.
    body: Option<(BodyHandle, fidgets::gpu::GpuBody, u32)>,
}

/// Choose the GPU that draws, and add the systems. Bevy has its device once
/// all plugins finished.
pub(crate) fn start(app: &mut App, options: Option<GpuOptions>) {
    let world = app.world_mut();
    let (Some(device), Some(queue)) =
        (world.get_resource::<RenderDevice>(), world.get_resource::<RenderQueue>())
    else {
        return;
    };
    if !world.contains_resource::<Assets<PhysicsMaterial>>() {
        error!("add the PhysicsPlugin after Bevy's own plugins, so that it can draw");
        return;
    }
    let (device, queue): (wgpu::Device, wgpu::Queue) =
        (device.wgpu_device().clone(), (**queue).clone());
    let limits = device.limits();
    let able = limits.max_storage_buffers_per_shader_stage >= 8
        && limits.max_compute_workgroups_per_dimension > 0;
    if !able {
        info!("this GPU can't compute; the physics stays on the CPU, and matter isn't drawn");
    }
    let drawing = Drawing::new(&device, &queue);
    if let Some(options) = options.filter(|_| able) {
        let pipelines = Arc::new(Pipelines::new(&device));
        // A driver may take seconds for these, once on each machine. No frame
        // should wait for that.
        #[cfg(not(target_family = "wasm"))]
        std::thread::spawn({
            let pipelines = pipelines.clone();
            move || {
                pipelines.prepare_matter();
                pipelines.prepare_hulls();
            }
        });
        let mut physics = world.resource_mut::<Physics>();
        if let Err(error) = physics.world.use_gpu(&device, &queue, &pipelines, options) {
            error!("the physics can't use the GPU: {error}");
        }
    }
    world.insert_resource(drawing);
}

pub(crate) fn build(app: &mut App) {
    embedded_asset!(app, "draw.wesl");
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(ExtractSchedule, send);
    }
    crate::turns::build(app);
    app.add_plugins(MaterialPlugin::<PhysicsMaterial>::default())
        .add_systems(
            FixedPostUpdate,
            advance.after(crate::PhysicsSystems::Step).run_if(resource_exists::<Drawing>),
        )
        .add_systems(
            PostUpdate,
            (enter, forget, dress_matter, follow, tell_materials)
                .chain()
                .before(bevy::camera::visibility::VisibilitySystems::CalculateBounds)
                .run_if(resource_exists::<Drawing>),
        )
        .add_systems(First, begin.run_if(resource_exists::<Drawing>))
        .add_systems(Last, hold.run_if(resource_exists::<Drawing>));
}

fn advance(physics: Res<Physics>, mut drawing: ResMut<Drawing>) {
    drawing.advance(&physics.world);
}

fn half_a_ball(fine: bool) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    // Rings about the axis to the eye.
    let rings: &[(u32, f32)] = if fine { &[(6, 45.0), (12, 90.0)] } else { &[(7, 90.0)] };
    let mut corners = vec![Vec3::Z];
    let mut faces = Vec::new();
    let mut inner = (0, 1);
    for &(count, angle) in rings {
        let first = corners.len() as u32;
        let (out, up) = angle.to_radians().sin_cos();
        // As much area as a circle.
        let step = std::f32::consts::TAU / count as f32;
        let wide = if angle == 90.0 { (step / step.sin()).sqrt() } else { 1.0 };
        for k in 0..count {
            let (y, x) = (k as f32 * step).sin_cos();
            corners.push(Vec3::new(wide * out * x, wide * out * y, up));
        }
        let (start, inside) = inner;
        let mut a = 0;
        for k in 0..count {
            let outer = |k: u32| first + k % count;
            faces.push([start + a % inside, outer(k), outer(k + 1)]);
            // The ring inside has fewer corners.
            if inside > 1 && (k + 1) * inside / count > a {
                faces.push([start + a % inside, outer(k + 1), start + (a + 1) % inside]);
                a += 1;
            }
        }
        inner = (first, count);
    }
    (corners, faces)
}

fn mesh(corners: Vec<[f32; 3]>, points: Vec<[f32; 4]>, faces: Vec<u32>) -> Mesh {
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, corners)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, points)
        .with_inserted_indices(Indices::U32(faces))
}

/// A mesh of balls for so many points, each made of `grit` smaller ones.
fn balls(count: usize, grit: u32) -> Mesh {
    let (corners, faces) = half_a_ball(grit == 0 && count <= 20_000);
    let size = corners.len() as u32;
    let each = grit.max(1);
    let small = if grit == 0 { 1.0 } else { 0.95 * (each as f32).powf(-1.0 / 3.0) };
    // From the center of a ball to one of those that it is drawn as: evenly
    // around it, and turned another way for each ball.
    let place = |at: u32| {
        if grit == 0 {
            return [0.0; 3];
        }
        let (ball, own) = (at / each, at % each);
        let up = 1.0 - (2.0 * own as f32 + 1.0) / each as f32;
        let round = 2.399_963 * own as f32;
        let out = (1.0 - up * up).sqrt();
        let turn = Quat::from_euler(EulerRot::YXZ, 2.4 * ball as f32, 1.7 * ball as f32, 0.0);
        ((1.0 - 0.8 * small) * (turn * Vec3::new(out * round.cos(), up, out * round.sin())))
            .to_array()
    };
    let numbers = 0..count as u32 * each;
    let points = numbers.clone().flat_map(|at| {
        let [x, y, z] = place(at);
        vec![[(at / each) as f32, x, y, z]; size as usize]
    });
    let all =
        numbers.clone().flat_map(|_| corners.iter().map(|corner| (small * *corner).to_array()));
    let normals: Vec<[f32; 3]> =
        numbers.clone().flat_map(|_| corners.iter().map(Vec3::to_array)).collect();
    let faces = numbers.flat_map(|at| faces.iter().flatten().map(move |corner| at * size + corner));
    mesh(all.collect(), points.collect(), faces.collect())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
}

/// The surface of a soft body.
fn skin(soft: &fidgets::Soft) -> Mesh {
    let nodes = &soft.nodes;
    let mut normals = vec![Vec3::ZERO; nodes.len()];
    let mut neighbors = vec![None; nodes.len()];
    for triangle in &soft.surface {
        let [a, b, c] = triangle.map(|node| nodes[node as usize]);
        let normal = (b - a).cross(c - a);
        for turn in 0..3 {
            let [own, next, third] = [0, 1, 2].map(|k| triangle[(k + turn) % 3]);
            normals[own as usize] += normal;
            let known: &mut Option<(f32, u32, u32)> = &mut neighbors[own as usize];
            // The largest triangle tells best how the surface turns.
            if known.is_none_or(|(size, ..)| size < normal.length()) {
                *known = Some((normal.length(), next, third));
            }
        }
    }
    let mut points = Vec::with_capacity(nodes.len());
    let mut shares = Vec::with_capacity(nodes.len());
    for (own, &node) in nodes.iter().enumerate() {
        let (_, next, third) = neighbors[own].unwrap_or((0.0, own as u32, own as u32));
        let (a, b) = (nodes[next as usize] - node, nodes[third as usize] - node);
        let frame = Mat3::from_cols(a, b, a.cross(b));
        let normal = normals[own].normalize_or_zero();
        let share = if frame.determinant() > 0.0 { frame.inverse() * normal } else { Vec3::ZERO };
        points.push([own as f32, next as f32, third as f32, share.z]);
        shares.push([share.x, share.y]);
        normals[own] = normal;
    }
    let corners = nodes.iter().map(|node| node.to_array()).collect();
    mesh(corners, points, soft.surface.iter().flatten().copied().collect())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, shares)
}

type Ours = With<MeshMaterial3d<PhysicsMaterial>>;

/// Give matter its mesh and its place among the points.
fn dress_matter(
    mut commands: Commands,
    physics: Res<Physics>,
    mut drawing: ResMut<Drawing>,
    mut meshes: ResMut<Assets<Mesh>>,
    materials: Res<Assets<PhysicsMaterial>>,
    fresh: Query<
        (Entity, &Matter, &MeshMaterial3d<PhysicsMaterial>),
        (Ours, Or<(Changed<Matter>, Changed<MeshMaterial3d<PhysicsMaterial>>)>),
    >,
    all: Query<(Entity, &Matter, &Drawn), Ours>,
) {
    for (entity, matter, material) in &fresh {
        let grit = materials.get(material).map_or(0, |material| material.extension.grit);
        let mesh = match matter {
            Matter::Grains(_, points) | Matter::Slime(_, points) => balls(points.len(), grit),
            Matter::Soft(soft) if soft.surface.is_empty() => balls(soft.nodes.len(), grit),
            Matter::Soft(soft) => skin(soft),
        };
        commands.entity(entity).insert((Mesh3d(meshes.add(mesh)), NoFrustumCulling));
    }
    let drawing = &mut *drawing;
    let old: HashMap<_, _> = drawing.patches.iter().map(|patch| (patch.matter, *patch)).collect();
    let mut same = true;
    let (mut patches, mut first) = (Vec::with_capacity(old.len()), 0);
    let mut rows = Vec::new();
    for (entity, matter, drawn) in &all {
        let handle = physics.matter_handle(entity);
        let count = handle.and_then(|handle| physics.world.points(handle)).map(|points| {
            let radius = match matter {
                Matter::Slime(slime, _) => 0.75 * slime.spacing,
                _ => points.radius,
            };
            (points.positions.len() as u32, radius)
        });
        let (Some(matter_handle), Some((count, radius))) = (handle, count) else {
            // It takes part from the next step on.
            rows.push((drawn.row, Row::default()));
            continue;
        };
        let known = old.get(&matter_handle);
        same &= known.is_some_and(|patch| patch.first == first && patch.count == count);
        patches.push(Patch { matter: matter_handle, first, count, rests: [false; SLOTS] });
        let skin = matches!(matter, Matter::Soft(soft) if !soft.surface.is_empty());
        let kind = if skin { SKIN } else { BALLS };
        let old = drawing.rows[drawn.row as usize];
        let new = old.kind != kind || old.index != first;
        let since = if new { drawing.step } else { old.since };
        let row = Row { kind, index: first, radius, since, ..default() };
        rows.push((drawn.row, row));
        first += count;
    }
    for (row, new) in rows {
        drawing.set(row, new);
    }
    if same && patches.len() == drawing.patches.len() {
        return;
    }
    drawing.patches = patches;
    if u64::from(first) > drawing.room {
        drawing.room = u64::from(first).next_multiple_of(1024) * 5 / 4;
        let size = SLOTS as u64 * drawing.room * POINT;
        drawing.points = storage(&drawing.device, "drawn points", size);
        drawing.replaced = true;
    }
    // Everything has another place now.
    drawing.copy(&physics.world);
    drawing.slots[0] = drawing.slots[1];
}

/// Give every mesh a row.
fn enter(
    mut commands: Commands,
    mut drawing: ResMut<Drawing>,
    fresh: Query<Entity, (Ours, Without<Drawn>)>,
) {
    for entity in &fresh {
        let row = drawing.enter();
        commands.entity(entity).insert((Drawn { row, body: None }, MeshTag::new(row)));
    }
}

fn forget(
    mut commands: Commands,
    mut drawing: ResMut<Drawing>,
    mut gone: RemovedComponents<MeshMaterial3d<PhysicsMaterial>>,
    left: Query<&Drawn, Without<MeshMaterial3d<PhysicsMaterial>>>,
    mut rows: Local<bevy::ecs::entity::EntityHashMap<u32>>,
    all: Query<(Entity, &Drawn), Added<Drawn>>,
) {
    rows.extend(all.iter().map(|(entity, drawn)| (entity, drawn.row)));
    for entity in gone.read() {
        if left.contains(entity) {
            commands.entity(entity).remove::<(Drawn, MeshTag, NoFrustumCulling)>();
        }
        if let Some(row) = rows.remove(&entity) {
            drawing.free.push(row);
        }
    }
}

/// Tell each mesh which body to follow, if that is on the GPU.
fn follow(
    mut commands: Commands,
    physics: Res<Physics>,
    mut drawing: ResMut<Drawing>,
    time: Res<Time>,
    fixed: Res<Time<Fixed>>,
    mut meshes: Query<(Entity, &mut Drawn, &Transform), (Ours, Without<Matter>)>,
    bodies: Query<(&Motion, Has<NoInterpolation>)>,
    places: Query<&Transform>,
    parents: Query<&ChildOf>,
) {
    let drawing = &mut *drawing;
    let world = &physics.world;
    drawing.part = fixed.overstep_fraction();
    drawing.part_before = drawing.part - time.delta_secs() / fixed.timestep().as_secs_f32();
    let gpu = world.gpu();
    for (entity, mut drawn, transform) in &mut meshes {
        let row = drawn.row;
        let mut new = Row::default();
        if let Some(gpu) = gpu {
            // Its body, and where it is on that.
            let mut on = Affine3A::IDENTITY;
            let mut owner = entity;
            let mut place = transform;
            let mut found = bodies.get(owner).ok();
            while found.is_none() {
                on = place.compute_affine() * on;
                let Ok(parent) = parents.get(owner) else { break };
                owner = parent.parent();
                let Ok(there) = places.get(owner) else { break };
                place = there;
                found = bodies.get(owner).ok();
            }
            if let Some((motion, sharp)) = found
                && let Some(body) = motion.body
                && world.is_on_gpu(body)
                && let Some(there) = world.gpu_body(body)
                && let Ok(center) = gpu.local_center(there)
            {
                let since = match drawn.body {
                    Some((old, spot, since)) if (old, spot) == (body, there) => since,
                    _ => drawing.step,
                };
                let since = since.max(motion.jumped);
                drawn.bypass_change_detection().body = Some((body, there, since));
                let on = Affine3A::from_scale(motion.scale) * on;
                new = Row {
                    kind: if sharp { SHARP_BODY } else { BODY },
                    index: there.index,
                    since,
                    radius: 0.0,
                    place: Affine3A::from_translation(-center) * on,
                };
            }
        }
        if new.kind == MESH && drawn.body.is_some() {
            drawn.bypass_change_detection().body = None;
        }
        let was = drawing.rows[row as usize].kind;
        if was != new.kind {
            // Bevy only knows an old place of it.
            let mut entity = commands.entity(entity);
            match new.kind {
                MESH => _ = entity.remove::<NoFrustumCulling>(),
                _ => _ = entity.insert(NoFrustumCulling),
            }
        }
        drawing.set(row, new);
    }
    let needed = (drawing.rows.len() * ROW) as u64;
    if needed > drawing.table.size() {
        drawing.table = storage(&drawing.device, "drawn meshes", needed * 3 / 2);
        drawing.fresh = (0..drawing.rows.len() as u32).collect();
        drawing.replaced = true;
    }
}

/// Let the materials take up new buffers.
fn tell_materials(mut drawing: ResMut<Drawing>, mut materials: ResMut<Assets<PhysicsMaterial>>) {
    if std::mem::take(&mut drawing.replaced) {
        let all: Vec<_> = materials.ids().collect();
        for id in all {
            let _ = materials.get_mut(id).map(|mut material| _ = &mut *material);
        }
    }
}

/// These slots belong to the frame that is drawn next.
fn hold(mut drawing: ResMut<Drawing>) {
    drawing.held = drawing.slots;
}

/// The render world has the rows of the last frame.
fn begin(mut drawing: ResMut<Drawing>) {
    drawing.fresh.clear();
}

fn send(mut commands: Commands, drawing: Extract<Option<Res<Drawing>>>) {
    if let Some(drawing) = &*drawing {
        drawing.send();
        // Nothing may be drawn for long, and what was written would pile up.
        drawing.queue.submit([]);
        commands.insert_resource(drawing.sources());
    }
}
