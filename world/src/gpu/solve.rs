//! The solver of `solver.rs` in a compute shader.

use super::matter::Work;
use crate::solver::{Motion, StepSettings};
use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use parry3d::mass_properties::MassProperties;
use wgpu::BufferUsages as Usage;

/// Colors of contacts. The first 32 are kept from step to step. The others are
/// for bodies with more contacts than that, and found anew in every step.
pub(crate) const COLORS: usize = 160;

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Point {
    pub arm_a: [f32; 3],
    pub gap: f32,
    pub arm_b: [f32; 3],
    pub approach: f32,
    pub drag: [f32; 2],
    pub push: f32,
    pub total: f32,
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Row {
    pub a: u32,
    pub b: u32,
    pub count: u32,
    pub turns: u32,
    pub normal: [f32; 3],
    pub friction: f32,
    pub around_a: [f32; 3],
    pub restitution: f32,
    pub around_b: [f32; 3],
    pub both: u32,
    pub points: [Point; 4],
}

/// `SimBody` in solve.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct SimBody {
    axes: [f32; 4],
    inverse_mass: [f32; 3],
    dynamic: u32,
    inverse_moments: [f32; 3],
    damping: f32,
    moments: [f32; 3],
    spin_damping: f32,
    acceleration: [f32; 3],
    round: u32,
    torque: [f32; 3],
    unused: u32,
}

impl SimBody {
    #[cfg(test)]
    pub fn new(body: &crate::solver::SimBody) -> Self {
        let (inertia, round) = match body.inertia {
            Some((inertia, _)) => (inertia, false),
            None if body.world_inverse_inertia.x_axis.x > 0.0 => {
                (parry3d::math::Mat3::IDENTITY / body.world_inverse_inertia.x_axis.x, true)
            }
            None => (parry3d::math::Mat3::ZERO, true),
        };
        let own = MassProperties::with_inertia_matrix(parry3d::math::Vec3::ZERO, 1.0, inertia);
        let moments = own.principal_inertia();
        let axes = (body.rotation * own.principal_inertia_local_frame).normalize();
        Self {
            axes: axes.to_array(),
            inverse_mass: body.inverse_mass.to_array(),
            dynamic: body.dynamic.into(),
            inverse_moments: moments.to_array().map(|m| if m > 0.0 { m.recip() } else { 0.0 }),
            damping: body.damping,
            moments: moments.to_array(),
            spin_damping: body.spin_damping,
            acceleration: body.acceleration.to_array(),
            round: round.into(),
            torque: body.torque.to_array(),
            unused: 0,
        }
    }
}

/// `Motion` in solve.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct GpuMotion {
    pub velocity: [f32; 4],
    pub spin: [f32; 4],
    pub shift: [f32; 4],
    pub turn: [f32; 4],
}

impl From<&Motion> for GpuMotion {
    fn from(motion: &Motion) -> Self {
        let &Motion { velocity, spin, shift, turn } = motion;
        Self { velocity, spin, shift, turn }
    }
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct GpuSettings {
    soft: [f32; 4],
    fixed_soft: [f32; 4],
    /// And the length of the step.
    joint_soft: [f32; 4],
    substep: f32,
    push_speed: f32,
    bounce_speed: f32,
    bodies: u32,
}

impl GpuSettings {
    pub fn new(settings: &StepSettings, bodies: usize) -> Self {
        let soft = |soft: crate::solver::Softness| [soft.rate, soft.mass, soft.impulse, 0.0];
        let [rate, mass, impulse, _] = soft(settings.joint);
        Self {
            soft: soft(settings.contact),
            fixed_soft: soft(settings.fixed_contact),
            joint_soft: [rate, mass, impulse, settings.substep * settings.substeps as f32],
            substep: settings.substep,
            push_speed: settings.push_speed,
            bounce_speed: settings.bounce_speed,
            bodies: bodies as u32,
        }
    }
}

/// A stage that works on one color, and on all from a given one on.
struct ByColor {
    one: wgpu::ComputePipeline,
    rest: wgpu::ComputePipeline,
}

pub(crate) struct Solve {
    pub layout: wgpu::BindGroupLayout,
    accelerate: wgpu::ComputePipeline,
    advance: wgpu::ComputePipeline,
    warm_start: ByColor,
    push_apart: ByColor,
    relax: ByColor,
    bounce: ByColor,
    warm_joints: ByColor,
    push_joints: ByColor,
    relax_joints: ByColor,
    finish_joints: ByColor,
}

/// How many workgroups each color takes.
#[derive(Clone, Copy)]
pub(crate) struct Sizes<'a> {
    pub buffer: &'a wgpu::Buffer,
    /// Where they start in the buffer.
    pub offset: u64,
    /// At most so many. Then the buffer isn't used, and the shaders stop.
    pub most: Option<u32>,
}

impl Sizes<'_> {
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, at: u64) {
        match self.most {
            Some(most) => pass.dispatch_workgroups(most, 1, 1),
            None => pass.dispatch_workgroups_indirect(self.buffer, self.offset + 12 * at),
        }
    }
}

/// A number for each dispatch of a pass, such as a color.
pub(crate) struct Numbers {
    pub layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    /// Bytes from one to the next.
    pub stride: u32,
}

impl Numbers {
    pub const COUNT: usize = 64;

    pub fn new(device: &wgpu::Device) -> Self {
        let layout = layout(device, &[(0, uniform(true, 16))]);
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut numbers = vec![0u32; Self::COUNT * stride as usize / 4];
        for number in 0..Self::COUNT {
            numbers[number * stride as usize / 4] = number as u32;
        }
        let numbers = upload(device, bytemuck::cast_slice(&numbers), Usage::UNIFORM);
        let group = Self::bind(device, &layout, &numbers);
        Self { layout, group, stride }
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        numbers: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets numbers"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: numbers,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        })
    }

    /// Other numbers for the same stages, `stride` bytes apart.
    pub fn like(&self, device: &wgpu::Device, numbers: &wgpu::Buffer) -> wgpu::BindGroup {
        Self::bind(device, &self.layout, numbers)
    }

    pub fn set(&self, pass: &mut wgpu::ComputePass<'_>, number: usize) {
        pass.set_bind_group(1, &self.group, &[number as u32 * self.stride]);
    }
}

pub(crate) fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub(crate) fn uniform(has_dynamic_offset: bool, size: u64) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset,
        min_binding_size: wgpu::BufferSize::new(size),
    }
}

pub(crate) fn layout(
    device: &wgpu::Device,
    kinds: &[(u32, wgpu::BindingType)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = kinds
        .iter()
        .map(|&(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Fidgets"),
        entries: &entries,
    })
}

pub(crate) fn group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Fidgets"),
        layout,
        entries: &entries,
    })
}

pub(crate) fn upload(device: &wgpu::Device, bytes: &[u8], usage: Usage) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Fidgets"),
        contents: bytes,
        usage,
    })
}

impl Solve {
    pub fn new(device: &wgpu::Device, numbers: &Numbers) -> Self {
        let main = layout(
            device,
            &[
                (0, uniform(false, size_of::<GpuSettings>() as u64)),
                (1, storage(true)),
                (2, storage(false)),
                (3, storage(false)),
                (4, storage(true)),
                (5, storage(true)),
                (6, storage(false)),
                (7, storage(true)),
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets solver"),
            bind_group_layouts: &[Some(&main), Some(&numbers.layout)],
            immediate_size: 0,
        });
        let source = concat!(
            include_str!("types.wgsl"),
            include_str!("solve.wgsl"),
            include_str!("joints.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets solver"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let by_color = |entry: &str| ByColor {
            one: pipeline(entry),
            rest: pipeline(&format!("{entry}_rest")),
        };
        Self {
            accelerate: pipeline("accelerate"),
            advance: pipeline("advance"),
            warm_start: by_color("warm_start"),
            push_apart: by_color("push_apart"),
            relax: by_color("relax"),
            bounce: by_color("bounce"),
            warm_joints: by_color("warm_joints"),
            push_joints: by_color("push_joints"),
            relax_joints: by_color("relax_joints"),
            finish_joints: by_color("finish_joints"),
            layout: main,
        }
    }

    /// Move the bodies through all substeps. The first `wide` colors get a
    /// dispatch each, whose workgroups are in `sizes`. The result doesn't
    /// depend on how many they are.
    pub fn run(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        numbers: &Numbers,
        main: &wgpu::BindGroup,
        [bodies, substeps, wide]: [u32; 3],
        sizes: Sizes<'_>,
        joint_colors: &[u32],
        matter: Option<&Work<'_>>,
    ) {
        let wide = wide.min(Numbers::COUNT as u32 - 1);
        pass.set_bind_group(0, main, &[]);
        numbers.set(pass, 0);
        let each_body = |pass: &mut wgpu::ComputePass<'_>, pipeline| {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(bodies.div_ceil(64), 1, 1);
        };
        let each_color = |pass: &mut wgpu::ComputePass<'_>, stage: &ByColor| {
            if wide > 0 {
                pass.set_pipeline(&stage.one);
            }
            for color in 0..wide {
                numbers.set(pass, color as usize);
                sizes.dispatch(pass, u64::from(color));
            }
            if wide < COLORS as u32 {
                numbers.set(pass, wide as usize);
                pass.set_pipeline(&stage.rest);
                pass.dispatch_workgroups(1, 1, 1);
            }
        };
        // The colors of the joints are known, and the largest come first.
        let wide_joints = joint_colors.iter().take_while(|&&count| count > 256).count();
        let wide_joints = wide_joints.min(Numbers::COUNT - 1);
        let each_joint = |pass: &mut wgpu::ComputePass<'_>, stage: &ByColor| {
            for (color, count) in joint_colors[..wide_joints].iter().enumerate() {
                pass.set_pipeline(&stage.one);
                numbers.set(pass, color);
                pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
            }
            if wide_joints < joint_colors.len() {
                numbers.set(pass, wide_joints);
                pass.set_pipeline(&stage.rest);
                pass.dispatch_workgroups(1, 1, 1);
            }
        };
        // Matter has bindings of its own.
        type Do<'a> = &'a dyn Fn(&mut wgpu::ComputePass<'_>, &Work<'_>);
        let with_matter = |pass: &mut wgpu::ComputePass<'_>, work: Do<'_>| {
            if let Some(matter) = matter {
                work(pass, matter);
                pass.set_bind_group(0, main, &[]);
            }
        };
        for substep in 0..substeps {
            each_body(pass, &self.accelerate);
            each_joint(pass, &self.warm_joints);
            each_color(pass, &self.warm_start);
            with_matter(pass, &|pass, matter| matter.begin(pass, substep.min(1)));
            each_joint(pass, &self.push_joints);
            each_color(pass, &self.push_apart);
            with_matter(pass, &|pass, matter| {
                matter.solve(pass, true);
                matter.advance(pass);
            });
            each_body(pass, &self.advance);
            each_joint(pass, &self.relax_joints);
            each_color(pass, &self.relax);
            with_matter(pass, &|pass, matter| matter.solve(pass, false));
        }
        each_joint(pass, &self.finish_joints);
        each_color(pass, &self.bounce);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::EDGE;
    use crate::gpu::joint::JOINT;
    use crate::solver::KEPT_TURN;
    use crate::{Body, Collider, Settings, Shape, Vec3, World};

    fn read<T: Pod>(device: &wgpu::Device, queue: &wgpu::Queue, from: &wgpu::Buffer) -> Vec<T> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: from.size(),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, 0, &staging, 0, from.size());
        queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        bytemuck::pod_collect_to_vec(&staging.slice(..).get_mapped_range().unwrap())
    }

    fn drop(world: &mut World, shape: Shape, body: Body) {
        let body = world.add_body(body).unwrap();
        world.add_collider(body, Collider::new(shape).restitution(0.3)).unwrap();
    }

    /// Boxes, balls, capsules and rods in a heap, some of them spinning.
    fn heap() -> World {
        let settings = Settings { threads: 1, sleep: None, ..Settings::default() };
        let mut world = World::new(settings).unwrap();
        let ground = Body::fixed().position(Vec3::new(0.0, -0.5, 0.0));
        drop(&mut world, Shape::cuboid(Vec3::new(20.0, 0.5, 20.0)).unwrap(), ground);
        let shapes = [
            Shape::cuboid(Vec3::new(0.2, 0.3, 0.25)).unwrap(),
            Shape::ball(0.25).unwrap(),
            Shape::capsule(0.2, 0.15).unwrap(),
            Shape::cuboid(Vec3::new(0.02, 0.5, 0.03)).unwrap(),
        ];
        for k in 0..240u32 {
            let place = [k % 6, k / 36, k / 6 % 6].map(|at| at as f32 * 0.55);
            let spin = Vec3::new((k % 5) as f32 - 2.0, (k % 7) as f32, (k % 3) as f32 - 1.0);
            let body = Body::dynamic()
                .position(Vec3::from_array(place) + Vec3::new(0.0, 0.6, 0.0))
                .spin(3.0 * spin);
            drop(&mut world, shapes[k as usize % 4].clone(), body);
        }
        world
    }

    #[test]
    fn the_gpu_solves_a_step_like_the_cpu() {
        let (device, queue) = pollster::block_on(crate::gpu::request_device()).unwrap();
        let numbers = Numbers::new(&device);
        let solve = Solve::new(&device, &numbers);
        let mut world = heap();
        let dt = 1.0 / 60.0;
        for step in 0..120 {
            if step % 10 != 5 {
                world.step(dt).unwrap();
                continue;
            }
            let (settings, solver) = world.ready_solver(dt);
            let bodies: Vec<_> = solver.bodies.iter().map(SimBody::new).collect();
            let motions: Vec<GpuMotion> = solver.motions.iter().map(GpuMotion::from).collect();
            let (mut rows, mut starts, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
            for batch in &solver.batches {
                assert!(!batch.alone);
                let first = rows.len();
                for at in batch.range.clone() {
                    let lanes = solver.members[at].len();
                    rows.extend((0..lanes).map(|lane| solver.blocks[at].row(lane)));
                }
                sizes.extend([(rows.len() - first).div_ceil(64) as u32, 1, 1]);
                starts.push([first as u32, (rows.len() - first) as u32]);
            }
            let order: Vec<u32> = (0..rows.len() as u32).collect();
            starts.push([starts.len() as u32, 0]);
            // Some colors get their own dispatch, or all, or none.
            let colors = starts.len() as u32 - 1;
            let wide = [0, colors / 2, colors][step / 10 % 3];
            let storage = Usage::STORAGE | Usage::COPY_SRC;
            let size_buffer = upload(&device, bytemuck::cast_slice(&sizes), Usage::INDIRECT);
            let order_buffer = upload(&device, bytemuck::cast_slice(&order), storage);
            let uniform = GpuSettings::new(&settings, bodies.len());
            let settings_buffer = upload(&device, bytemuck::bytes_of(&uniform), Usage::UNIFORM);
            let body_buffer = upload(&device, bytemuck::cast_slice(&bodies), storage);
            let motion_buffer = upload(&device, bytemuck::cast_slice(&motions), storage);
            let row_buffer = upload(&device, bytemuck::cast_slice(&rows), storage);
            let color_buffer = upload(&device, bytemuck::cast_slice(&starts), storage);
            let no_joints = upload(&device, &[0; JOINT as usize], storage);
            let no_joint_order = upload(&device, &[0; 16], storage);
            let main = group(
                &device,
                &solve.layout,
                &[
                    (0, &settings_buffer),
                    (1, &body_buffer),
                    (2, &motion_buffer),
                    (3, &row_buffer),
                    (4, &color_buffer),
                    (5, &order_buffer),
                    (6, &no_joints),
                    (7, &no_joint_order),
                ],
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let counts = [bodies.len() as u32, settings.substeps, wide];
                let sizes = Sizes { buffer: &size_buffer, offset: 0, most: None };
                solve.run(&mut pass, &numbers, &main, counts, sizes, &[], None);
            }
            queue.submit([encoder.finish()]);
            let found: Vec<GpuMotion> = read(&device, &queue, &motion_buffer);
            // Contacts push in another way as soon as their gap is zero. Where
            // it is a millionth of a meter, rounding decides. So the CPU also
            // solves the step with that edge moved a little to either side.
            // The GPU may differ from it by as much as these from each other.
            let mut others: Vec<Vec<GpuMotion>> = Vec::new();
            // The CPU also keeps an inertia until a body turned a little.
            let kept = KEPT_TURN.replace(0.0);
            for edge in [3.0e-6, -3.0e-6] {
                let before = {
                    let solver = world.solver();
                    (solver.motions.clone(), solver.blocks.clone())
                };
                EDGE.set(edge);
                let moved = world.solve_ready(&settings);
                others.push(moved.motions.iter().map(GpuMotion::from).collect());
                EDGE.set(0.0);
                (world.solver().motions, world.solver().blocks) = before;
            }
            let wanted = world.solve_ready(&settings);
            KEPT_TURN.set(kept);
            let mut worst = [0.0f32; 4];
            let mut total = 0.0;
            let mut undecided = 0;
            for (at, found) in found.iter().enumerate().skip(1) {
                let wanted = GpuMotion::from(&wanted.motions[at]);
                total +=
                    (0..3).map(|at| (found.velocity[at] - wanted.velocity[at]).abs()).sum::<f32>();
                let off = |wanted: &GpuMotion| {
                    let apart = |a: [f32; 4], b: [f32; 4]| {
                        (0..4).map(|at| (a[at] - b[at]).abs()).fold(0.0, f32::max)
                    };
                    [
                        apart(found.velocity, wanted.velocity),
                        apart(found.spin, wanted.spin),
                        apart(found.shift, wanted.shift),
                        apart(found.turn, wanted.turn),
                    ]
                };
                let mut own = off(&wanted);
                if own[2] >= 1.0e-4 {
                    let spread = others.iter().map(|other| {
                        let apart = |k: usize| (other[at].shift[k] - wanted.shift[k]).abs();
                        (0..3).map(apart).fold(0.0, f32::max)
                    });
                    if own[2] <= spread.fold(0.0, f32::max) {
                        own = [0.0; 4];
                        undecided += 1;
                    }
                }
                for (worst, own) in worst.iter_mut().zip(own) {
                    *worst = worst.max(own);
                }
            }
            assert!(undecided <= 6, "step {step}: {undecided} bodies differ");
            let [velocity, spin, shift, turn] = worst;
            assert!(shift < 6.0e-5 && turn < 2.0e-3, "step {step}: {worst:?}");
            assert!(velocity < 0.03 && spin < 0.2, "step {step}: {worst:?}");
            let mean = total / (found.len() - 1) as f32;
            assert!(mean < 2.0e-3, "step {step}: velocities differ by {mean} on average");
        }
    }
}
