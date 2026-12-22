//! What goes to and fro between a GPU world and a CPU that shares it, see
//! guide.wgsl.

use super::{
    GpuBody, GpuWorld, State,
    joint::{JOINT, JointLive, JointShape},
    matter::{PIECE, PointBuffers},
    readback::Readback,
    solve::group,
    world::{ECHOES, ORDERS},
};
use crate::{Pose, Vec3};
use bytemuck::{Pod, Zeroable};
use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
};
use wgpu::BufferUsages as Usage;

/// Stages of the guide.
const MEET: usize = 2;
const MEET_JOINED: usize = 3;

const TAKE: u32 = 1;
const PUSH: u32 = 2;
const CARRY: u32 = 4;
const HAUNT: u32 = 8;
const WAKE: u32 = 16;
const PULL: u32 = 32;
const GUESSED: u32 = 64;
/// `ECHOES` in guide.wgsl.
pub(crate) const MEMORY: u64 = 16;
/// Worlds with more bodies don't tell what matter does to each of them.
const MOST_LOADS: u32 = 4096;

/// `Order` in guide.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct Order {
    body: u32,
    does: u32,
    known: u32,
    ghost: u32,
    center: [f32; 4],
    rotation: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
    force: [f32; 4],
    torque: [f32; 4],
    end_velocity: [f32; 4],
    end_spin: [f32; 4],
    shift: [f32; 4],
    turn: [f32; 4],
    loose: [f32; 4],
}

/// A change of a body's motion.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Echo {
    pub velocity: Vec3,
    pub spin: Vec3,
    pub shift: Vec3,
    pub turn: Vec3,
}

impl Echo {
    pub fn add(&mut self, other: &Self) {
        self.velocity += other.velocity;
        self.spin += other.spin;
        self.shift += other.shift;
        self.turn += other.turn;
    }
}

/// What a body does in a step without the things on the GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Haunting {
    pub ghost: u32,
    /// The last step whose echo is in the pose.
    pub known: u64,
    pub center: Vec3,
    pub rotation: crate::Quat,
    pub velocity: Vec3,
    pub spin: Vec3,
    /// Without what stood in for the GPU.
    pub acceleration: Vec3,
    pub torque: Vec3,
    /// How the step of the CPU ended: velocity, spin, the way and the turn.
    pub end: [Vec3; 4],
    /// 0 for locked axes, and for locked turns.
    pub loose: glam::Vec4,
    pub wake: bool,
    /// Whether something stood in for the GPU.
    pub guessed: bool,
}

/// What a step told, some steps later.
#[derive(Debug, Default)]
pub(crate) struct News {
    pub step: u64,
    pub states: Vec<State>,
    /// Of the last steps, [`MEMORY`] of them, one after the other.
    echoes: Vec<[[f32; 4]; 4]>,
    /// Force and torque times time on each body.
    pub loads: Vec<[[f32; 4]; 2]>,
    /// By the index of a joint: its position, force and torque.
    pub joints: Vec<[f32; 3]>,
    pub spots: Vec<[f32; 4]>,
    pub speeds: Vec<[f32; 4]>,
    pub sleeping: Vec<bool>,
}

impl News {
    /// How a ghost differed in a step.
    pub fn echo(&self, step: u64, ghost: u32) -> Echo {
        let ghosts = self.echoes.len() / MEMORY as usize;
        let at = (step % MEMORY) as usize * ghosts + ghost as usize;
        let [velocity, spin, shift, turn] =
            self.echoes.get(at).copied().unwrap_or_default().map(|part| Vec3::from_slice(&part));
        Echo { velocity, spin, shift, turn }
    }
}

/// Where the parts of the news are.
#[derive(Clone, Debug, Default)]
struct Layout {
    states: Range<usize>,
    echoes: Range<usize>,
    loads: Range<usize>,
    joints: Range<usize>,
    spots: Range<usize>,
    speeds: Range<usize>,
    pieces: Range<usize>,
}

/// What the CPU wants to hear of every step.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Interest {
    /// The states of the bodies up to this one.
    pub states: u32,
    pub loads: bool,
    pub joints: bool,
    pub points: bool,
}

pub(crate) struct Guide {
    orders: BTreeMap<u32, Order>,
    order_buffer: wgpu::Buffer,
    echo_buffer: wgpu::Buffer,
    count: u32,
    groups: [Option<[wgpu::BindGroup; 5]>; 2],
    pub interest: Interest,
    readback: Readback,
    layouts: VecDeque<(u64, Layout)>,
    news: Option<News>,
}

fn buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Fidgets guide"),
        size,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl Guide {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            orders: BTreeMap::new(),
            order_buffer: buffer(device, 64 * size_of::<Order>() as u64),
            echo_buffer: buffer(device, MEMORY * 64 * 16),
            count: 0,
            groups: [None, None],
            interest: Interest::default(),
            readback: Readback::default(),
            layouts: VecDeque::new(),
            news: None,
        }
    }

    pub fn forget_groups(&mut self) {
        self.groups = [None, None];
    }

    fn order(&mut self, body: u32) -> &mut Order {
        let order = Order { body, ..Order::default() };
        self.orders.entry(body).or_insert(order)
    }

    /// Let a body start where another one is.
    pub fn take(&mut self, from: u32, to: u32) {
        let mut order = self.orders.remove(&from).unwrap_or_default();
        order.body = to;
        if order.does & TAKE == 0 {
            order.known = from;
        }
        order.does |= TAKE;
        self.orders.insert(to, order);
    }

    pub fn forget(&mut self, body: u32) {
        self.orders.remove(&body);
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn waits(&self) -> bool {
        self.readback.waits()
    }

    /// Send the orders, before the commands of a step.
    pub fn prepare(&mut self, world: &GpuWorld, now: usize) {
        self.count = self.orders.len() as u32;
        let mut orders: Vec<Order> = std::mem::take(&mut self.orders).into_values().collect();
        if orders.is_empty() {
            return;
        }
        // The rest of the last workgroup has nothing to do.
        orders.resize(orders.len().next_multiple_of(64), Order::default());
        let size = (orders.len() * size_of::<Order>()) as u64;
        if self.order_buffer.size() < size {
            self.order_buffer = buffer(&world.device, size.next_power_of_two());
            self.forget_groups();
        }
        world.queue.write_buffer(&self.order_buffer, 0, bytemuck::cast_slice(&orders));
        if self.groups[now].is_none() {
            let others = world.shared_buffers(now);
            self.groups[now] = Some([0, 1, 2, 3, 4].map(|at| {
                let stage = &world.pipelines().guide[at];
                let find = |number: u32| match number {
                    ORDERS => &self.order_buffer,
                    ECHOES => &self.echo_buffer,
                    _ => {
                        let found = others.iter().find(|(other, _)| *other == number);
                        &found.expect("every binding has a buffer").1
                    }
                };
                let buffers: Vec<_> =
                    stage.bindings.iter().map(|&number| (number, find(number))).collect();
                group(&world.device, &stage.layout, &buffers)
            }));
        }
    }

    /// Find out which ghosts have to do with the GPU. A hit may go this deep
    /// into a heap of them within a step.
    pub fn spread(&self, world: &GpuWorld, pass: &mut wgpu::ComputePass<'_>) {
        for _ in 0..16 {
            self.run(world, pass, MEET);
            if world.joint_buffer().1 > 0 {
                self.run(world, pass, MEET_JOINED);
            }
        }
    }

    pub fn run(&self, world: &GpuWorld, pass: &mut wgpu::ComputePass<'_>, stage: usize) {
        let now = (world.steps() % 2) as usize;
        if self.count == 0 {
            return;
        }
        let Some(groups) = &self.groups[now] else { return };
        pass.set_pipeline(&world.pipelines().guide[stage].pipeline);
        pass.set_bind_group(0, &groups[stage], &[]);
        if stage == MEET {
            pass.dispatch_workgroups_indirect(world.sizes(), 0);
        } else {
            let count = if stage == MEET_JOINED { world.joint_buffer().1 } else { self.count };
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
    }

    /// Copy what is of interest, at the end of a step.
    pub fn copy(&mut self, world: &GpuWorld, encoder: &mut wgpu::CommandEncoder) {
        let mut parts: Vec<(&wgpu::Buffer, u64, u64)> = Vec::new();
        let mut end = 0;
        let mut add = |buffer, start: u64, size: u64| {
            parts.push((buffer, start, size));
            let range = end..end + size as usize;
            end = range.end;
            range
        };
        let mut layout = Layout::default();
        let interest = self.interest;
        if interest.states > 0 {
            let size = u64::from(interest.states) * size_of::<State>() as u64;
            layout.states = add(world.state_buffer(), 0, size);
        }
        if self.count > 0 {
            layout.echoes = add(&self.echo_buffer, 0, self.echo_buffer.size());
        }
        let (joints, count) = world.joint_buffer();
        if interest.joints && count > 0 {
            layout.joints = add(joints, 0, u64::from(count) * JOINT);
        }
        let points: Option<PointBuffers<'_>> = world.matter.as_ref().map(|all| all.for_reading());
        if let Some(points) = &points {
            if interest.points {
                let size = u64::from(points.points) * 16;
                layout.spots = add(points.spots, 0, size);
                layout.speeds = add(points.speeds, 0, size);
                layout.pieces = add(points.pieces, 0, u64::from(points.count) * PIECE);
            }
            let bodies = world.bodies();
            if interest.loads && bodies <= MOST_LOADS {
                layout.loads = add(points.felts, 0, u64::from(bodies) * super::matter::FELT);
            }
        }
        if parts.is_empty() {
            return;
        }
        if self.readback.copy_all(&world.device, encoder, &parts, world.steps()) {
            self.layouts.push_back((world.steps(), layout));
        }
    }

    pub fn submitted(&mut self) {
        self.readback.request();
    }

    pub fn receive(&mut self) {
        let (layouts, news) = (&mut self.layouts, &mut self.news);
        self.readback.receive(|step, bytes| {
            while layouts.front().is_some_and(|(other, _)| *other < step) {
                layouts.pop_front();
            }
            let Some((_, layout)) = layouts.pop_front() else { return };
            fn all<T: Pod>(bytes: &[u8]) -> Vec<T> {
                bytemuck::pod_collect_to_vec(bytes)
            }
            let floats = |bytes: &[u8]| -> [f32; 8] { bytemuck::pod_read_unaligned(bytes) };
            let joints = bytes[layout.joints].chunks_exact(JOINT as usize).map(|joint| {
                let live: JointLive =
                    bytemuck::pod_read_unaligned(&joint[size_of::<JointShape>()..]);
                [live.position, live.force, live.torque]
            });
            let loads =
                bytes[layout.loads].chunks_exact(super::matter::FELT as usize).map(|felt| {
                    let both = floats(&felt[super::matter::LOAD..super::matter::LOAD + 32]);
                    [0, 4].map(|at| [both[at], both[at + 1], both[at + 2], both[at + 3]])
                });
            let pieces = bytes[layout.pieces].chunks_exact(PIECE as usize);
            let asleep = super::matter::ASLEEP as usize;
            *news = Some(News {
                step,
                states: all(&bytes[layout.states]),
                echoes: all(&bytes[layout.echoes]),
                loads: loads.collect(),
                joints: joints.collect(),
                spots: all(&bytes[layout.spots]),
                speeds: all(&bytes[layout.speeds]),
                sleeping: pieces.map(|piece| piece[asleep..asleep + 4] != [0; 4]).collect(),
            });
        });
    }
}

impl GpuWorld {
    pub(crate) fn guide(&mut self) -> &mut Guide {
        let device = &self.device;
        self.guide.get_or_insert_with(|| Box::new(Guide::new(device)))
    }

    /// The newest news, once.
    pub(crate) fn take_news(&mut self) -> Option<News> {
        self.guide().news.take()
    }

    /// Room for the echoes of so many ghosts. What was on its way is lost if
    /// it has to grow.
    pub(crate) fn make_room_for_ghosts(&mut self, count: u32) {
        let size = u64::from(count) * MEMORY * 64;
        if self.guide().echo_buffer.size() >= size {
            return;
        }
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let guide = self.guide();
        let new = buffer(&device, size.next_power_of_two());
        // Every step has a row of its own.
        let [from, to] = [&guide.echo_buffer, &new].map(|buffer| buffer.size() / MEMORY);
        let mut encoder = device.create_command_encoder(&Default::default());
        for step in 0..MEMORY {
            encoder.copy_buffer_to_buffer(&guide.echo_buffer, step * from, &new, step * to, from);
        }
        queue.submit([encoder.finish()]);
        guide.echo_buffer = new;
        guide.forget_groups();
    }

    /// Push a body in the next step, in N·s at a point and N·m·s.
    pub(crate) fn push(
        &mut self,
        body: GpuBody,
        point: Vec3,
        impulse: Vec3,
        turn: Vec3,
    ) -> Result<(), crate::Error> {
        let index = self.check(body)?;
        let order = self.guide().order(index);
        if order.does & PUSH == 0 {
            order.center = point.extend(0.0).to_array();
        }
        let first = Vec3::from_slice(&order.center);
        let moment = turn + (point - first).cross(impulse);
        order.velocity = (Vec3::from_slice(&order.velocity) + impulse).extend(0.0).to_array();
        order.spin = (Vec3::from_slice(&order.spin) + moment).extend(0.0).to_array();
        order.does |= PUSH | WAKE;
        Ok(())
    }

    /// The push that waits for the next step: a point, an impulse there, and
    /// one that turns.
    pub(crate) fn waiting_push(&mut self, body: GpuBody) -> Option<[Vec3; 3]> {
        let order = self.guide().orders.get(&body.index).filter(|order| order.does & PUSH != 0)?;
        Some([order.center, order.velocity, order.spin].map(|part| Vec3::from_slice(&part)))
    }

    /// Pull a body at its center of mass all through the next step.
    pub(crate) fn pull(
        &mut self,
        body: GpuBody,
        force: Vec3,
        torque: Vec3,
    ) -> Result<(), crate::Error> {
        let index = self.check(body)?;
        let order = self.guide().order(index);
        order.force = (Vec3::from_slice(&order.force) + force).extend(0.0).to_array();
        order.torque = (Vec3::from_slice(&order.torque) + torque).extend(0.0).to_array();
        order.does |= PULL | WAKE;
        Ok(())
    }

    /// Forget pushes that a new velocity makes void.
    pub(crate) fn hold(&mut self, body: GpuBody) {
        if let Some(order) = self.guide().orders.get_mut(&body.index) {
            order.does &= !(PUSH | PULL);
            (order.velocity, order.spin) = ([0.0; 4], [0.0; 4]);
            (order.force, order.torque) = ([0.0; 4], [0.0; 4]);
        }
    }

    /// Put a body that the CPU moves on its path where it is now.
    pub(crate) fn carry(
        &mut self,
        body: GpuBody,
        pose: Pose,
        velocity: Vec3,
        spin: Vec3,
        wake: bool,
    ) -> Result<(), crate::Error> {
        let index = self.check(body)?;
        let center = pose * self.center_on(index);
        let order = self.guide().order(index);
        order.does |= CARRY | if wake { WAKE } else { 0 };
        order.center = center.extend(0.0).to_array();
        order.rotation = pose.rotation.normalize().to_array();
        order.velocity = velocity.extend(0.0).to_array();
        order.spin = spin.extend(0.0).to_array();
        Ok(())
    }

    /// Let the ghost of a body do what the body did.
    pub(crate) fn haunt(&mut self, body: GpuBody, does: &Haunting) -> Result<(), crate::Error> {
        let index = self.check(body)?;
        let order = self.guide().order(index);
        *order = Order {
            body: index,
            does: HAUNT | if does.wake { WAKE } else { 0 } | if does.guessed { GUESSED } else { 0 },
            known: does.known as u32,
            ghost: does.ghost,
            center: does.center.extend(0.0).to_array(),
            rotation: does.rotation.to_array(),
            velocity: does.velocity.extend(0.0).to_array(),
            spin: does.spin.extend(0.0).to_array(),
            force: does.acceleration.extend(0.0).to_array(),
            torque: does.torque.extend(0.0).to_array(),
            end_velocity: does.end[0].extend(0.0).to_array(),
            end_spin: does.end[1].extend(0.0).to_array(),
            shift: does.end[2].extend(0.0).to_array(),
            turn: does.end[3].extend(0.0).to_array(),
            loose: does.loose.to_array(),
        };
        Ok(())
    }
}
