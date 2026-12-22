//! A world that the CPU and a GPU compute together.
//!
//! Every body, joint and piece of matter has one home. Bodies of the CPU have
//! ghosts on the GPU. A ghost starts each step as its body does, plus what the
//! body will only hear of later, and meets everything that is there: what
//! lives on the GPU, the scenery and the other ghosts. What came out
//! differently than on the CPU goes back, and changes the body some steps
//! later. So the same impulse acts on both sides, just not at the same time,
//! and a load that rests on a body, or on others below it, changes nothing.
//!
//! Bodies of the GPU are known to the CPU with the same delay, for rays and
//! other questions, but they don't touch anything there.

use crate::{
    BodyHandle, BodyKind, Collider, ColliderHandle, ContactReport, Error, Event, Home, JointKind,
    Quat, Settings, Vec3, World,
    body::{Away, RigidBody},
    gpu::{
        Capacity, Echo, GpuBody, GpuJoint, GpuStatus, GpuWorld, Haunting, Interest, MEMORY, News,
        Pipelines, Report, Role, State,
    },
    world::Change,
};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::Arc,
};

/// Who computes the bodies and the matter of a world, unless a body names its
/// [`Home`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Processor {
    /// Start on the CPU. Once its steps take long, try the GPU, and stay with
    /// what took less time.
    #[default]
    Auto,
    Cpu,
    /// The GPU, but for what it can't do.
    Gpu,
}

/// How a world uses a GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOptions {
    pub processor: Processor,
    /// Wait in each step until the GPU is done, so that nothing is late. For
    /// tools and tests; a game would stall. Not in a browser.
    pub wait: bool,
    /// Take in news after just this many steps, up to 8, and wait for them if
    /// need be, so that a run repeats itself. Otherwise they count once they
    /// are there. Not in a browser.
    pub delay: Option<u32>,
}

/// How a GPU is doing with its part of a world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuInfo {
    /// Bodies that move by forces on the GPU.
    pub bodies: usize,
    /// Pieces of matter there.
    pub matter: usize,
    /// How many steps old the newest news are after a step. Bodies of the GPU
    /// are seen where they were then.
    pub delay: u64,
    /// The longest that it ever took.
    pub longest_delay: u64,
    /// Steps whose forces on bodies of the CPU got lost, because the news took
    /// longer than 15 steps.
    pub missed: u64,
    /// The status of a step, some steps old.
    pub status: GpuStatus,
    /// Why the GPU does nothing although it was asked to.
    pub refused: Option<&'static str>,
    /// The milliseconds that a step took on the CPU and on the GPU when they
    /// were compared.
    pub compared: Option<[f32; 2]>,
}

/// What a body is on the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// It moves there.
    Mover,
    /// It moves on the CPU, and this is the number of its ghost.
    Ghost(u32),
    Kinematic,
    Fixed,
}

struct Entry {
    body: GpuBody,
    part: Part,
    /// The slots of its colliders, in the order that the GPU knows.
    colliders: Vec<u32>,
    /// News of steps before this one are out of date.
    since: u64,
    center: Vec3,
    /// The last velocities that a kinematic body was given.
    sent: Option<(Vec3, Vec3)>,
}

/// Steps that the GPU may be behind before the CPU waits for it, where it can
/// and bodies of both sides may meet.
const PATIENCE: u64 = 4;

/// What the CPU knows about a ghost.
#[derive(Clone, Default)]
struct Ghost {
    slot: u32,
    /// The last step before it was there.
    since: u64,
    /// What the CPU took for the push of the GPU, by step.
    guesses: [[Vec3; 2]; MEMORY as usize],
    /// The steps in which it slept, so that nothing had to hold it.
    slept: [bool; MEMORY as usize],
    /// The last pushes that are known.
    felt: [[Vec3; 2]; 3],
    /// How the step started: place, rotation, velocity and spin.
    start: (Vec3, Quat, Vec3, Vec3),
    /// Whether the GPU pushed at it lately, or did when it fell asleep.
    held: bool,
    /// What was no reason yet to wake it.
    spared: Echo,
    /// What pulled at it, apart from the guess: an acceleration, and a torque.
    pull: [Vec3; 2],
    wake: bool,
}

pub(crate) struct Split {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Arc<Pipelines>,
    options: GpuOptions,
    /// The states of all bodies after the last step, if somebody needed them.
    fresh: Option<Vec<State>>,
    /// News that are not due yet.
    early: VecDeque<News>,
    pub gpu: Option<GpuWorld>,
    /// Whether what may live anywhere lives on the GPU.
    all: bool,
    /// Whether the GPU has any part in the world.
    pub active: bool,
    entries: Vec<Option<Entry>>,
    /// The slot of each body of the GPU, by its index.
    names: Vec<u32>,
    ghosts: Vec<Option<Ghost>>,
    joints: HashMap<u32, GpuJoint>,
    joint_slots: HashMap<GpuJoint, u32>,
    /// Joints between ghosts. The CPU has the last word on them.
    mirrors: HashMap<u32, GpuJoint>,
    /// Bodies to look at again, and whether their shape changed.
    changed: BTreeMap<u32, bool>,
    joints_changed: bool,
    /// Bodies of the GPU that a force pulls.
    pulled: Vec<u32>,
    touching: BTreeMap<[ColliderHandle; 2], ContactReport>,
    news: News,
    /// The last step whose echoes were taken in.
    known: u64,
    /// The step at which the world grew last.
    grown: u64,
    pub info: GpuInfo,
    judge: Judge,
}

/// Compares the processors.
#[derive(Default)]
struct Judge {
    /// Milliseconds of the last steps on the CPU.
    cpu: Vec<f32>,
    gpu: Vec<f32>,
    trying: bool,
    /// Don't try again before the CPU takes this long.
    limit: f32,
    /// How much there was to do when the GPU won.
    size: usize,
}

/// The GPU never takes less for a step, in ms.
const LEAST: f32 = 1.0;
const TRIES: usize = 10;

fn middle(values: &[f32]) -> f32 {
    let mut values = values.to_vec();
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

fn shorter(a: Vec3, b: Vec3) -> Vec3 {
    if b.length_squared() < a.length_squared() { b } else { a }
}

/// How many places a body takes on the GPU.
fn places(colliders: &[Collider]) -> u32 {
    let count = |collider: &Collider| {
        if let Some(compound) = collider.shape.0.as_compound() {
            compound.shapes().len()
        } else if let Some((_, triangles)) = collider.shape.triangles() {
            triangles.len() + 1
        } else {
            1
        }
    };
    colliders.iter().map(count).sum::<usize>().max(1) as u32
}

impl Split {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Arc<Pipelines>,
        options: GpuOptions,
    ) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipelines: pipelines.clone(),
            options,
            fresh: None,
            early: VecDeque::new(),
            gpu: None,
            all: false,
            active: false,
            entries: Vec::new(),
            names: Vec::new(),
            ghosts: Vec::new(),
            joints: HashMap::new(),
            joint_slots: HashMap::new(),
            mirrors: HashMap::new(),
            changed: BTreeMap::new(),
            joints_changed: false,
            pulled: Vec::new(),
            touching: BTreeMap::new(),
            news: News::default(),
            known: 0,
            grown: 0,
            info: GpuInfo::default(),
            judge: Judge::default(),
        }
    }

    fn entry(&self, slot: u32) -> Option<&Entry> {
        self.entries.get(slot as usize)?.as_ref()
    }

    pub fn gpu_body(&self, slot: u32) -> Option<GpuBody> {
        self.entry(slot).map(|entry| entry.body)
    }

    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Error> {
        self.gpu.as_mut().map_or(Ok(()), |gpu| gpu.set_settings(settings))
    }

    /// Something changed about a body of the world.
    pub fn note(&mut self, world: &World, slot: u32, change: Change) {
        match change {
            Change::Shape => {
                self.changed.insert(slot, true);
                return;
            }
            Change::Joints => {
                self.changed.entry(slot).or_insert(false);
                self.joints_changed = true;
                return;
            }
            Change::Gone => return self.drop_body(slot),
            _ => {}
        }
        let (Some(gpu), Some(entry)) =
            (&mut self.gpu, self.entries.get_mut(slot as usize).and_then(Option::as_mut))
        else {
            return;
        };
        let state = world.bodies.at(slot);
        let next = gpu.steps() + 1;
        // Errors here are about values that the world has checked already.
        if let Part::Ghost(ghost) = entry.part {
            if let Some(ghost) = self.ghosts[ghost as usize].as_mut() {
                ghost.wake = true;
                if matches!(change, Change::Pose) {
                    // What is on its way was for another place.
                    ghost.since = next - 1;
                    ghost.guesses = Default::default();
                    ghost.felt = Default::default();
                }
            }
            return;
        }
        match change {
            Change::Pose => {
                if entry.part == Part::Kinematic {
                    entry.sent = None;
                } else if gpu.set_pose(entry.body, state.desc.pose).is_err() {
                    self.changed.insert(slot, true);
                }
                entry.since = next;
            }
            Change::Velocity if entry.part == Part::Mover => {
                gpu.hold(entry.body);
                let _ = gpu.set_velocity(entry.body, state.desc.velocity, state.desc.spin);
                gpu.wake(entry.body.index);
                entry.since = next;
            }
            Change::GravityScale if entry.part == Part::Mover => {
                let _ = gpu.set_gravity_scale(entry.body, state.desc.gravity_scale);
            }
            Change::Force if entry.part == Part::Mover => self.pulled.push(slot),
            Change::Push(point, impulse, turn) if entry.part == Part::Mover => {
                let _ = gpu.push(entry.body, point, impulse, turn);
                entry.since = next;
            }
            Change::Wake => gpu.wake(entry.body.index),
            _ => {}
        }
    }

    fn drop_body(&mut self, slot: u32) {
        self.changed.remove(&slot);
        self.pulled.retain(|&other| other != slot);
        let entry = self.entries.get_mut(slot as usize).and_then(Option::take);
        if let (Some(gpu), Some(entry)) = (&mut self.gpu, entry) {
            if let Part::Ghost(ghost) = entry.part {
                self.ghosts[ghost as usize] = None;
            }
            // It can only be gone already.
            let _ = gpu.remove(entry.body);
        }
    }

    pub fn drop_joint(&mut self, slot: u32) {
        if let (Some(gpu), Some(joint)) = (&mut self.gpu, self.mirrors.remove(&slot)) {
            let _ = gpu.remove_joint(joint);
        }
        if let (Some(gpu), Some(joint)) = (&mut self.gpu, self.joints.remove(&slot)) {
            self.joint_slots.remove(&joint);
            let _ = gpu.remove_joint(joint);
        }
    }

    pub fn set_joint(&mut self, slot: u32, kind: JointKind) -> Result<(), Error> {
        match (&mut self.gpu, self.joints.get(&slot).or(self.mirrors.get(&slot))) {
            (Some(gpu), Some(&joint)) => gpu.set_joint(joint, kind),
            _ => Ok(()),
        }
    }

    /// Position, force and torque of a joint on the GPU.
    pub fn joint(&self, slot: u32) -> Option<[f32; 3]> {
        let joint = self.joints.get(&slot)?;
        self.news.joints.get(joint.index() as usize).copied()
    }

    pub fn touching(&self) -> impl Iterator<Item = ContactReport> {
        self.touching.values().copied()
    }

    /// What matter did to a body in the last step that is known.
    pub fn load(&self, slot: u32) -> Option<(Vec3, Vec3)> {
        let (gpu, entry) = (self.gpu.as_ref()?, self.entry(slot)?);
        let mut sum = (Vec3::ZERO, Vec3::ZERO);
        for index in gpu.with_parts(entry.body.index) {
            let [push, moment] = self.news.loads.get(index as usize)?;
            sum.0 += Vec3::from_slice(push);
            sum.1 += Vec3::from_slice(moment);
        }
        Some(sum)
    }

    // A step.

    pub fn step(&mut self, world: &mut World, dt: f32) -> Result<(), Error> {
        if self.gpu.is_some() {
            self.hear(world, false);
        }
        self.decide(world);
        self.settle(world);
        self.fresh = None;
        if !self.active {
            let result = world.step_here(dt);
            self.judge.cpu.push(world.timings().total.as_secs_f32() * 1000.0);
            return result;
        }
        self.start(world, dt);
        if let Err(error) = world.step_here(dt) {
            for ghost in self.ghosts.iter().flatten() {
                let body = world.bodies.at_mut(ghost.slot);
                (body.force, body.torque) = (Vec3::ZERO, Vec3::ZERO);
            }
            return Err(error);
        }
        let trying = self.judge.trying;
        let wait = self.options.wait || trying;
        self.lead(world);
        let Some(gpu) = &mut self.gpu else { return Ok(()) };
        #[cfg(not(target_family = "wasm"))]
        let clock = std::time::Instant::now();
        gpu.step(dt)?;
        #[cfg(not(target_family = "wasm"))]
        let sent = clock.elapsed();
        if wait {
            gpu.hear(true);
            #[cfg(not(target_family = "wasm"))]
            if trying {
                // The CPU has other things to do while the GPU works, unless
                // it has to wait. So the longer of the two counts.
                let took = clock.elapsed();
                let took = if self.options.wait { took } else { sent.max(took - sent) };
                self.judge.gpu.push(took.as_secs_f32() * 1000.0);
            }
            self.hear(world, true);
            world.report_at_once();
        }
        Ok(())
    }

    /// Take in what arrived.
    fn hear(&mut self, world: &mut World, now: bool) {
        let Some(gpu) = &mut self.gpu else { return };
        // Bodies of both sides that lean on each other start to shake if the
        // news take longer.
        let behind = gpu.steps().saturating_sub(self.known) >= PATIENCE;
        if !now {
            let meet = self.ghosts.iter().any(Option::is_some);
            gpu.hear(self.options.delay.is_some() || behind && meet);
        }
        let (status, about) = gpu.status();
        self.info.status = *status;
        let (lost, grown) = (*status, self.grown);
        if about > grown && lost.lost_pairs + lost.lost_contacts > 0 {
            let mut capacity = *gpu.capacity();
            capacity.pairs = capacity.pairs.max(2 * (lost.pairs + lost.lost_pairs));
            capacity.contacts = capacity.contacts.max(2 * lost.contacts);
            self.grown = gpu.steps();
            // Without room for more it goes on as it is, and the status tells.
            let _ = gpu.grow(capacity);
        }
        let reports = gpu.take_reports();
        let last = gpu.steps();
        let mut news = gpu.take_news();
        if let Some(delay) = self.options.delay.filter(|_| !now) {
            self.early.extend(news.take());
            let due = |news: &News| last + 1 - news.step >= u64::from(delay);
            while self.early.front().is_some_and(due) {
                news = self.early.pop_front();
            }
        } else {
            self.early.clear();
        }
        if let Some(news) = news {
            self.news = news;
            self.follow(world);
            self.take_echoes(world);
        }
        // Also while the first ones are on their way.
        if self.news.step > 0 || self.info.bodies > 0 {
            self.info.delay = last + u64::from(!now) - self.news.step;
            self.info.longest_delay = self.info.longest_delay.max(self.info.delay);
        }
        for report in reports {
            self.compare(world, report);
        }
        self.take_broken(world);
    }

    /// Put the bodies that the GPU moves where they were.
    fn follow(&mut self, world: &mut World) {
        let news = &self.news;
        let mut any = false;
        for (slot, entry) in (0..).zip(&self.entries) {
            let Some(entry) = entry else { continue };
            if entry.part != Part::Mover
                || entry.since > news.step
                || world.bodies.at(slot).away != Away::Seen
            {
                continue;
            }
            let Some(state) = news.states.get(entry.body.index as usize) else { continue };
            let asleep = state.is_sleeping();
            let body = world.bodies.at_mut(slot);
            if asleep && body.away_asleep {
                continue;
            }
            body.away_asleep = asleep;
            let rotation = Quat::from_array(state.rotation);
            let center = Vec3::from_array(state.center);
            let pose = crate::Pose::from_parts(center - rotation * body.local_center, rotation);
            if !pose.is_finite() {
                continue;
            }
            let [velocity, spin] = [state.velocity, state.spin].map(|v| Vec3::from_slice(&v));
            world.follow(slot, pose, velocity, spin);
            any = true;
        }
        if any {
            world.followed();
        }
        world.matter.take_news(news);
    }

    /// Move the bodies of the CPU as the GPU pushed them.
    fn take_echoes(&mut self, world: &mut World) {
        let step = self.news.step;
        if step <= self.known {
            return;
        }
        if step - self.known > MEMORY - 1 && self.ghosts.iter().any(Option::is_some) {
            self.info.missed += step - self.known - (MEMORY - 1);
        }
        let first = (self.known + 1).max((step + 2).saturating_sub(MEMORY));
        self.known = step;
        for at in 0..self.ghosts.len() {
            let Some(ghost) = &mut self.ghosts[at] else { continue };
            let mut sum = Echo::default();
            for step in first.max(ghost.since + 1)..=step {
                let echo = self.news.echo(step, at as u32);
                let guess = ghost.guesses[(step % MEMORY) as usize];
                sum.add(&echo);
                let slept = std::mem::take(&mut ghost.slept[(step % MEMORY) as usize]);
                if !slept {
                    ghost.felt.rotate_left(1);
                    ghost.felt[2] = [guess[0] + echo.velocity, guess[1] + echo.spin];
                }
            }
            let slot = ghost.slot;
            if !world.bodies.at(slot).is_awake() {
                // Slowly forgotten, so that rounding never wakes a body, but
                // what pulls again and again does.
                ghost.spared.add(&sum);
                let sleep = world.settings().sleep.unwrap_or_default();
                if ghost.spared.velocity.length() <= sleep.speed
                    && ghost.spared.spin.length() <= sleep.spin.max(0.01)
                {
                    let spared = &mut ghost.spared;
                    for part in [
                        &mut spared.velocity,
                        &mut spared.spin,
                        &mut spared.shift,
                        &mut spared.turn,
                    ] {
                        *part *= 0.9;
                    }
                    continue;
                }
                sum = std::mem::take(&mut ghost.spared);
            }
            if sum != Echo::default() {
                nudge(world, slot, sum);
            }
        }
    }

    /// Find out what began and ended to touch.
    fn compare(&mut self, world: &mut World, report: Report) {
        let mut now: BTreeMap<[ColliderHandle; 2], ContactReport> = BTreeMap::new();
        for met in report.met {
            let name = |side: usize| {
                let slot = *self.names.get(met.bodies[side].index as usize)?;
                let entry = self.entry(slot).filter(|entry| entry.body == met.bodies[side])?;
                let collider = *entry.colliders.get(met.colliders[side] as usize)?;
                Some((world.collider_name(collider), world.body_name(slot)))
            };
            let (Some((a, body_a)), Some((b, body_b))) = (name(0), name(1)) else { continue };
            let (mut colliders, mut bodies, mut normal) = ([a, b], [body_a, body_b], met.normal);
            if b < a {
                (colliders, bodies, normal) = ([b, a], [body_b, body_a], -normal);
            }
            let (point, impulse) = (met.point, met.impulse);
            now.entry(colliders)
                .and_modify(|all| {
                    let total = all.impulse + impulse;
                    if total > 0.0 {
                        all.point = (all.impulse * all.point + impulse * point) / total;
                        let sum = all.impulse * all.normal + impulse * normal;
                        all.normal = sum.try_normalize().unwrap_or(normal);
                        all.impulse = total;
                    }
                })
                .or_insert(ContactReport { colliders, bodies, point, normal, impulse });
        }
        for (names, about) in &now {
            world.report_event(if self.touching.contains_key(names) {
                Event::ContactStayed(*about)
            } else {
                Event::ContactBegan(*about)
            });
        }
        if !report.complete {
            self.touching.append(&mut now);
            return;
        }
        for (colliders, about) in std::mem::replace(&mut self.touching, now) {
            if !self.touching.contains_key(&colliders) {
                world.report_event(Event::ContactEnded { colliders, bodies: about.bodies });
            }
        }
    }

    fn take_broken(&mut self, world: &mut World) {
        let Some(gpu) = &self.gpu else { return };
        let broken: Vec<_> = gpu
            .events()
            .iter()
            .filter_map(|(_, event)| match event {
                crate::gpu::GpuEvent::JointBroke { joint, force, torque, .. } => {
                    Some((*joint, [*force, *torque]))
                }
                _ => None,
            })
            .collect();
        for (joint, load) in broken {
            if let Some(slot) = self.joint_slots.remove(&joint) {
                self.joints.remove(&slot);
                for body in world.joints.at(slot).slots {
                    self.changed.entry(body).or_insert(false);
                }
                world.joint_broke(slot, load);
            }
        }
    }

    // Who computes what.

    fn decide(&mut self, world: &mut World) {
        let all = match self.options.processor {
            _ if self.info.refused.is_some() => false,
            Processor::Cpu => false,
            Processor::Gpu => true,
            Processor::Auto => self.judge(world),
        };
        if all != self.all {
            self.all = all;
            self.changed.extend(world.bodies.iter().map(|(slot, _)| (slot, false)));
        }
    }

    fn judge(&mut self, world: &World) -> bool {
        let judge = &mut self.judge;
        let size = world.bodies.len() + world.matter.point_count();
        if judge.trying {
            if judge.gpu.len() < TRIES {
                return true;
            }
            judge.trying = false;
            let (cpu, gpu) = (middle(&judge.cpu), middle(&judge.gpu[TRIES / 2..]));
            self.info.compared = Some([cpu, gpu]);
            judge.cpu.clear();
            judge.gpu.clear();
            let wins = gpu < 0.8 * cpu;
            judge.limit = if wins { 0.0 } else { 1.5 * cpu };
            judge.size = size;
            return wins;
        }
        if self.all {
            // Much less to do may be better done elsewhere.
            return size > judge.size / 4;
        }
        if judge.cpu.len() < TRIES {
            return false;
        }
        judge.cpu.drain(..judge.cpu.len() - TRIES);
        let cpu = middle(&judge.cpu);
        if cpu <= LEAST.max(judge.limit) {
            return false;
        }
        if cfg!(target_family = "wasm") {
            // A browser can't wait for the GPU to take the time.
            judge.size = size;
            return cpu > 4.0 * LEAST;
        }
        judge.trying = true;
        true
    }

    /// Why the GPU can't move a body by forces.
    fn misfit(
        world: &World,
        body: &RigidBody,
        shapes: &mut HashMap<usize, bool>,
    ) -> Option<&'static str> {
        if body.desc.lock_movement != [false; 3] || body.desc.lock_turning != [false; 3] {
            return Some("the GPU has no locked axes");
        }
        let known = body.colliders.iter().all(|&slot| {
            let desc = &world.colliders.at(slot).desc;
            let name = Arc::as_ptr(&desc.shape.0.0) as *const () as usize;
            desc.sensor
                || *shapes.entry(name).or_insert_with(|| GpuWorld::knows(&desc.shape).is_ok())
        });
        (!known).then_some("the GPU has no such shape for bodies that move")
    }

    /// Let everything be computed where it belongs.
    fn settle(&mut self, world: &mut World) {
        let asks = |body: &RigidBody| matches!(body.desc.home, Home::Gpu | Home::Effect);
        let wanted = self.info.refused.is_none()
            && (self.all || world.bodies.iter().any(|(_, body)| asks(body)));
        if wanted && !self.active {
            self.active = true;
            self.changed.extend(world.bodies.iter().map(|(slot, _)| (slot, true)));
            self.joints_changed = true;
        }
        if !wanted {
            if self.active {
                self.leave(world);
            }
            self.changed.clear();
            return;
        }
        if let Err(error) = self.try_to_settle(world) {
            self.info.refused = Some(match error {
                Error::InvalidInput(why) => why,
                Error::NoGpu => "no GPU",
                _ => "the GPU can't do this",
            });
            self.leave(world);
        }
        let mut bodies = world.bodies.iter();
        self.info.bodies = if self.active {
            bodies.by_ref().filter(|(_, body)| body.away != Away::No).count()
        } else {
            0
        };
        self.info.matter = world.matter.away_count();
    }

    /// Bring everything back to the CPU.
    fn leave(&mut self, world: &mut World) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(gpu) = &mut self.gpu {
            // The newest places are worth a moment.
            gpu.hear(true);
            self.hear(world, true);
        }
        let slots: Vec<u32> = world.bodies.iter().map(|(slot, _)| slot).collect();
        for slot in slots {
            let name = self.gpu_body(slot);
            let from = self.gpu.as_mut().zip(name);
            bring_home(world, slot, from, &mut self.fresh);
        }
        for (&slot, joint) in &self.joints {
            if let Some([position, ..]) = self.news.joints.get(joint.index() as usize) {
                world.joints.at_mut(slot).turn_to(*position);
            }
        }
        world.matter.bring_home();
        // Something may lie on what only the GPU knew.
        for ghost in self.ghosts.iter().flatten() {
            let _ = world.wake(world.body_name(ghost.slot));
        }
        self.active = false;
        self.all = false;
        self.gpu = None;
        self.entries.clear();
        self.names.clear();
        self.ghosts.clear();
        self.joints.clear();
        self.joint_slots.clear();
        self.mirrors.clear();
        self.changed.clear();
        self.pulled.clear();
        self.touching.clear();
        self.news = News::default();
        self.known = 0;
        self.grown = 0;
        self.info.bodies = 0;
        self.info.matter = 0;
    }

    fn try_to_settle(&mut self, world: &mut World) -> Result<(), Error> {
        let mut gpu = match self.gpu.take() {
            Some(gpu) => gpu,
            None => {
                let count = world.bodies.len() as u32 + 64;
                let capacity = Capacity::bodies((count + count / 4).min(65_535));
                let settings = *world.settings();
                let mut gpu =
                    GpuWorld::new(&self.device, &self.queue, &self.pipelines, settings, capacity)?;
                gpu.report();
                gpu
            }
        };
        let result = self.settle_bodies(world, &mut gpu);
        let result = result.and_then(|()| self.settle_joints(world, &mut gpu));
        let result = result.and_then(|()| {
            let entries = &self.entries;
            let bodies = |slot: u32| entries.get(slot as usize)?.as_ref().map(|entry| entry.body);
            world.matter.send_away(&mut gpu, &bodies)
        });
        let seen = |(slot, entry): (u32, &Option<Entry>)| {
            let entry = entry.as_ref()?;
            (world.bodies.at(slot).away == Away::Seen).then_some(entry.body.index + 1)
        };
        gpu.guide().interest = Interest {
            states: (0..).zip(&self.entries).filter_map(seen).max().unwrap_or(0),
            loads: world.matter.away_count() > 0,
            joints: !self.joints.is_empty(),
            points: world.matter.is_watched(),
        };
        self.gpu = Some(gpu);
        result
    }

    fn settle_bodies(&mut self, world: &mut World, gpu: &mut GpuWorld) -> Result<(), Error> {
        let changed = std::mem::take(&mut self.changed);
        let mut shapes = HashMap::new();
        let mut decided: HashMap<u32, Away> = HashMap::new();
        for (&slot, &shape_changed) in &changed {
            if !decided.contains_key(&slot) {
                // All that joints connect lives in one place.
                let mut members = vec![slot];
                let mut at = 0;
                let (mut fits, mut wishes) = (true, Vec::new());
                while at < members.len() {
                    let body = world.bodies.at(members[at]);
                    at += 1;
                    if !body.is_dynamic() {
                        continue;
                    }
                    wishes.push(body.desc.home);
                    fits &= Self::misfit(world, body, &mut shapes).is_none();
                    for &joint in &body.joints {
                        for other in world.joints.at(joint).slots {
                            if world.bodies.at(other).is_dynamic() && !members.contains(&other) {
                                members.push(other);
                            }
                        }
                    }
                }
                let away = if !fits || wishes.contains(&Home::Cpu) {
                    Away::No
                } else if wishes.contains(&Home::Gpu) {
                    Away::Seen
                } else if wishes.contains(&Home::Effect) {
                    Away::Unseen
                } else if self.all {
                    Away::Seen
                } else {
                    Away::No
                };
                decided.extend(members.into_iter().map(|member| (member, away)));
            }
            self.settle_body(world, gpu, slot, decided[&slot], shape_changed)?;
        }
        // Neighbors along the joints may have to move with those that changed.
        for (slot, away) in decided {
            if !changed.contains_key(&slot) {
                self.settle_body(world, gpu, slot, away, false)?;
            }
        }
        Ok(())
    }

    fn settle_body(
        &mut self,
        world: &mut World,
        gpu: &mut GpuWorld,
        slot: u32,
        away: Away,
        shape_changed: bool,
    ) -> Result<(), Error> {
        let kind = world.bodies.at(slot).desc.kind;
        let away = if kind == BodyKind::Dynamic { away } else { Away::No };
        let old = self.entries.get_mut(slot as usize).and_then(Option::take);
        let same = old.as_ref().is_some_and(|old| match old.part {
            Part::Mover => away != Away::No,
            Part::Ghost(_) => kind == BodyKind::Dynamic && away == Away::No,
            Part::Kinematic => kind == BodyKind::Kinematic,
            Part::Fixed => kind == BodyKind::Fixed,
        });
        let was = world.bodies.at(slot).away;
        if same && !shape_changed && was == away {
            self.entries[slot as usize] = old;
            return Ok(());
        }
        if was != away {
            self.joints_changed = true;
            if away == Away::No {
                let from = old.as_ref().map(|old| (&mut *gpu, old.body));
                bring_home(world, slot, from, &mut self.fresh);
            } else {
                let reported = world.send_away(slot, away);
                self.touching.extend(reported.into_iter().map(|about| (about.colliders, about)));
            }
        }
        let body = world.bodies.at(slot);
        let solid = |slot: &&u32| !world.colliders.at(**slot).desc.sensor;
        let colliders: Vec<u32> = body.colliders.iter().filter(solid).copied().collect();
        let shapes: Vec<Collider> =
            colliders.iter().map(|&slot| world.colliders.at(slot).desc.clone()).collect();
        let more = places(&shapes);
        let mut capacity = *gpu.capacity();
        if gpu.places() + more > capacity.bodies {
            let needed = capacity.bodies + more.max(capacity.bodies / 2);
            capacity = Capacity { joints: capacity.joints, ..Capacity::bodies(needed.min(65_535)) };
            gpu.grow(capacity)?;
        }
        let role =
            if kind == BodyKind::Dynamic && away == Away::No { Role::Ghost } else { Role::Own };
        let rough = kind != BodyKind::Dynamic || role == Role::Ghost;
        let mut desc = body.desc.clone();
        // New bodies tell how fast their origin moves, and gain the rest when
        // their colliders come. This one has them.
        desc.velocity -= desc.spin.cross(body.center() - desc.pose.translation);
        let new = gpu.enter(desc, &shapes, role, rough)?;
        let center = body.local_center;
        let part = match kind {
            BodyKind::Fixed => Part::Fixed,
            BodyKind::Kinematic => Part::Kinematic,
            BodyKind::Dynamic if away != Away::No => Part::Mover,
            BodyKind::Dynamic => {
                let known = old.as_ref().and_then(|old| match old.part {
                    Part::Ghost(ghost) => Some(ghost),
                    _ => None,
                });
                Part::Ghost(known.unwrap_or_else(|| {
                    let free = self.ghosts.iter().position(Option::is_none);
                    let at = free.unwrap_or(self.ghosts.len());
                    let since = gpu.steps();
                    let ghost = Ghost { slot, since, wake: true, ..Ghost::default() };
                    if at == self.ghosts.len() {
                        self.ghosts.push(Some(ghost));
                    } else {
                        self.ghosts[at] = Some(ghost);
                    }
                    at as u32
                }))
            }
        };
        gpu.make_room_for_ghosts(self.ghosts.len() as u32);
        let mut since = gpu.steps() + 1;
        if let Some(old) = old {
            let stays = old.part == Part::Mover
                && part == Part::Mover
                && old.center.distance(center) <= 1.0e-6 * (1.0 + center.length());
            if stays {
                since = old.since;
            }
            if let (Part::Ghost(ghost), false) = (old.part, matches!(part, Part::Ghost(_))) {
                self.ghosts[ghost as usize] = None;
            }
            gpu.replace(old.body, new, stays)?;
        }
        if self.entries.len() <= slot as usize {
            self.entries.resize_with(slot as usize + 1, || None);
        }
        if self.names.len() <= new.index as usize {
            self.names.resize(new.index as usize + 1, u32::MAX);
        }
        self.names[new.index as usize] = slot;
        let entry = Entry { body: new, part, colliders, since, center, sent: None };
        self.entries[slot as usize] = Some(entry);
        Ok(())
    }

    fn settle_joints(&mut self, world: &mut World, gpu: &mut GpuWorld) -> Result<(), Error> {
        if !std::mem::take(&mut self.joints_changed) {
            return Ok(());
        }
        let list: Vec<u32> = world.joints.iter().map(|(slot, _)| slot).collect();
        for slot in list {
            let state = world.joints.at(slot);
            let away = state.slots.iter().any(|&body| world.bodies.at(body).away != Away::No);
            if away && let Some(mirror) = self.mirrors.remove(&slot) {
                gpu.remove_joint(mirror)?;
            }
            if !away && let Some(joint) = self.joints.get(&slot).copied() {
                let position = self.joint(slot).map(|[position, ..]| position);
                self.joints.remove(&slot);
                self.joint_slots.remove(&joint);
                gpu.remove_joint(joint)?;
                if let Some(position) = position {
                    world.joints.at_mut(slot).turn_to(position);
                }
            }
            if self.joints.contains_key(&slot) || self.mirrors.contains_key(&slot) {
                continue;
            }
            let state = world.joints.at(slot);
            let [Some(a), Some(b)] = state.slots.map(|slot| self.gpu_body(slot)) else {
                return Err(Error::Stale);
            };
            let capacity = *gpu.capacity();
            if (self.joints.len() + self.mirrors.len()) as u32 + 8 >= capacity.joints {
                gpu.grow(Capacity { joints: 2 * capacity.joints, ..capacity })?;
            }
            let mut desc = state.desc.between([a, b]);
            if !away {
                (desc.break_force, desc.break_torque) = (f32::INFINITY, f32::INFINITY);
            }
            let joint = gpu.add_joint(desc)?;
            gpu.warm_joint(joint, &state.live());
            if away {
                self.joints.insert(slot, joint);
                self.joint_slots.insert(joint, slot);
            } else {
                self.mirrors.insert(slot, joint);
            }
        }
        Ok(())
    }

    // Around the step of the CPU.

    /// Hold up the bodies of the CPU as the GPU did lately.
    fn start(&mut self, world: &mut World, dt: f32) {
        let Some(gpu) = &mut self.gpu else { return };
        let step = gpu.steps() + 1;
        let gravity = world.settings().gravity;
        for ghost in self.ghosts.iter_mut().flatten() {
            let body = world.bodies.at_mut(ghost.slot);
            let desc = &body.desc;
            ghost.start = (body.center(), desc.pose.rotation, desc.velocity, desc.spin);
            let fall = desc.gravity_scale * gravity + body.inverse_mass * body.force;
            ghost.pull = [fall, body.torque];
            // A single hit is no reason to expect another one.
            if body.is_awake() {
                ghost.held = ghost.felt != [[Vec3::ZERO; 2]; 3];
            }
            let [a, b, c] = ghost.felt;
            let guess = [0, 1].map(|part| shorter(shorter(a[part], b[part]), c[part]));
            let guess = if body.is_awake() { guess } else { [Vec3::ZERO; 2] };
            ghost.guesses[(step % MEMORY) as usize] = guess;
            ghost.slept[(step % MEMORY) as usize] = !body.is_awake();
            if guess != [Vec3::ZERO; 2] {
                body.force += guess[0] * body.mass() / dt;
                body.torque += body.world_inertia() * guess[1] / dt;
            }
        }
        for (slot, entry) in (0..).zip(&mut self.entries) {
            let Some(entry) = entry.as_mut().filter(|entry| entry.part == Part::Kinematic) else {
                continue;
            };
            let desc = &world.bodies.at(slot).desc;
            let now = (desc.velocity, desc.spin);
            if entry.sent == Some(now) && now == (Vec3::ZERO, Vec3::ZERO) {
                continue;
            }
            // Where nothing ever moved there is nothing to wake.
            let wake = entry.sent != Some(now);
            entry.sent = Some(now);
            let _ = gpu.carry(entry.body, desc.pose, now.0, now.1, wake);
        }
    }

    /// Tell the GPU what the step of the CPU did.
    fn lead(&mut self, world: &mut World) {
        let settings = *world.settings();
        let Some(gpu) = &mut self.gpu else { return };
        let step = gpu.steps() + 1;
        for (at, ghost) in (0..).zip(&mut self.ghosts) {
            let Some(ghost) = ghost else { continue };
            let Some(Some(entry)) = self.entries.get(ghost.slot as usize) else { continue };
            let body = world.bodies.at(ghost.slot);
            let (center, rotation, velocity, spin) = ghost.start;
            let turn = body.desc.pose.rotation * rotation.inverse();
            let turn = if turn.w < 0.0 { -turn } else { turn };
            let end =
                [body.desc.velocity, body.desc.spin, body.center() - center, turn.to_scaled_axis()];
            let loose = body.desc.lock_movement.map(|locked| if locked { 0.0 } else { 1.0 });
            let turns = if body.desc.lock_turning == [true; 3] { 0.0 } else { 1.0 };
            let moves = body.is_awake() && {
                let sleep = settings.sleep.unwrap_or_default();
                body.desc.velocity.length() > sleep.speed || body.desc.spin.length() > sleep.spin
            };
            let does = Haunting {
                ghost: at,
                known: self.known.max(ghost.since),
                center,
                rotation,
                velocity,
                spin,
                acceleration: ghost.pull[0],
                torque: ghost.pull[1],
                end,
                loose: Vec3::from_array(loose).extend(turns),
                wake: std::mem::take(&mut ghost.wake) || moves,
                // Or held it in its sleep.
                guessed: ghost.guesses[(step % MEMORY) as usize] != [Vec3::ZERO; 2]
                    || (ghost.held && !body.is_awake()),
            };
            let _ = gpu.haunt(entry.body, &does);
        }
        for slot in self.pulled.drain(..) {
            let Some(Some(entry)) = self.entries.get(slot as usize) else { continue };
            let body = world.bodies.at_mut(slot);
            let force = std::mem::take(&mut body.force);
            let torque = std::mem::take(&mut body.torque);
            if (force, torque) != (Vec3::ZERO, Vec3::ZERO) {
                let _ = gpu.pull(entry.body, force, torque);
            }
        }
    }
}

/// Let the CPU compute a body from now on, from where the last step left it.
///
/// Reading that takes a moment, but only once for all bodies. A browser can't
/// wait for it: there the body goes on from where it was last known.
fn bring_home(
    world: &mut World,
    slot: u32,
    from: Option<(&mut GpuWorld, GpuBody)>,
    fresh: &mut Option<Vec<State>>,
) {
    if world.bodies.at(slot).away == Away::No {
        return;
    }
    let mut push = None;
    if let Some((gpu, name)) = from {
        push = gpu.waiting_push(name);
        #[cfg(not(target_family = "wasm"))]
        let states = fresh.get_or_insert_with(|| gpu.read_states());
        #[cfg(not(target_family = "wasm"))]
        if let Some(state) = states.get(name.index as usize)
            && let Ok(pose) = gpu.pose(name, state)
        {
            let [velocity, spin] = [state.velocity, state.spin].map(|v| Vec3::from_slice(&v));
            let body = world.bodies.at_mut(slot);
            (body.desc.pose, body.desc.velocity, body.desc.spin) = (pose, velocity, spin);
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = fresh;
    world.send_away(slot, Away::No);
    if let Some([point, impulse, turn]) = push {
        let name = world.body_name(slot);
        // It is there, and the numbers were checked before.
        let _ = world.apply_impulse(name, impulse, point);
        let _ = world.apply_turn_impulse(name, turn);
    }
}

/// Move a body of the CPU as the GPU pushed it some steps ago.
fn nudge(world: &mut World, slot: u32, change: Echo) {
    if world.bodies.at(slot).island != crate::body::AWAKE
        && world.wake(world.body_name(slot)).is_err()
    {
        return;
    }
    let body = world.bodies.at_mut(slot);
    let keep = |locks: [bool; 3], value: Vec3| {
        value * Vec3::from_array(locks.map(|locked| if locked { 0.0 } else { 1.0 }))
    };
    body.desc.velocity += keep(body.desc.lock_movement, change.velocity);
    body.desc.spin += keep(body.desc.lock_turning, change.spin);
    let center = body.center() + keep(body.desc.lock_movement, change.shift);
    let turn = Quat::from_scaled_axis(keep(body.desc.lock_turning, change.turn));
    let rotation = (turn * body.desc.pose.rotation).normalize();
    body.desc.pose = crate::Pose::from_parts(center - rotation * body.local_center, rotation);
    for collider in body.colliders.clone() {
        world.place_collider(collider);
    }
}

/// Sharing the work with a GPU.
impl World {
    /// Let a GPU take part. Games pass the device that draws, so that what
    /// lives there can be drawn from its buffers.
    pub fn use_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Arc<Pipelines>,
        options: GpuOptions,
    ) -> Result<(), Error> {
        if (options.wait || options.delay.is_some()) && cfg!(target_family = "wasm") {
            return Err(Error::InvalidInput("a browser can't wait for the GPU"));
        }
        if options.delay.is_some_and(|delay| !(1..=8).contains(&delay)) {
            return Err(Error::InvalidInput("news of the GPU take 1 to 8 steps"));
        }
        self.leave_gpu();
        self.split = Some(Box::new(Split::new(device, queue, pipelines, options)));
        Ok(())
    }

    /// Go on without the GPU.
    pub fn leave_gpu(&mut self) {
        if let Some(mut split) = self.split.take() {
            split.leave(self);
        }
    }

    /// Choose who computes what has no [`Home`] of its own. Takes effect in
    /// the next step.
    pub fn set_processor(&mut self, processor: Processor) {
        if let Some(split) = &mut self.split {
            split.options.processor = processor;
            split.info.refused = None;
            split.judge = Judge::default();
        }
    }

    /// Choose where a body is computed from the next step on.
    pub fn set_home(&mut self, body: BodyHandle, home: Home) -> Result<(), Error> {
        self.bodies.get_mut(body.slot, body.generation).ok_or(Error::Stale)?.desc.home = home;
        self.tell(body.slot, Change::Joints);
        Ok(())
    }

    /// Whether a body moves by forces on the GPU.
    pub fn is_on_gpu(&self, body: BodyHandle) -> bool {
        self.bodies.get(body.slot, body.generation).is_some_and(|body| body.away != Away::No)
    }

    /// Why a body is computed on the CPU although it, or the world, asked for
    /// the GPU. `None` if it isn't so, and before the next step.
    pub fn why_on_cpu(&self, body: BodyHandle) -> Option<&'static str> {
        let state = self.bodies.get(body.slot, body.generation)?;
        let asks = match state.desc.home {
            Home::Cpu => false,
            Home::Gpu | Home::Effect => true,
            Home::Any => {
                self.split.as_ref().is_some_and(|split| split.all || split.info.refused.is_some())
            }
        };
        if !asks || !state.is_dynamic() || state.away != Away::No {
            return None;
        }
        let Some(split) = &self.split else { return Some("the world has no GPU") };
        if split.info.refused.is_some() {
            return split.info.refused;
        }
        let misfit = |body: &RigidBody| Split::misfit(self, body, &mut HashMap::new());
        misfit(state).or(Some("it is joined to a body that is on the CPU"))
    }

    /// How the GPU is doing, if one takes part.
    pub fn gpu_info(&self) -> Option<&GpuInfo> {
        self.split.as_ref().map(|split| &split.info)
    }

    /// The part of the world that is on the GPU, to draw from its buffers.
    pub fn gpu(&self) -> Option<&GpuWorld> {
        self.split.as_ref()?.gpu.as_ref()
    }

    /// The name of a body in [`Self::gpu`]. It changes when the body does.
    pub fn gpu_body(&self, body: BodyHandle) -> Option<GpuBody> {
        self.bodies.get(body.slot, body.generation)?;
        self.split.as_ref()?.gpu_body(body.slot)
    }
}
