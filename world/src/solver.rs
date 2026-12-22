//! Moves the bodies through a step in several substeps.

use crate::{
    Quat, Vec3,
    contact::{Block, Contact, LANES, Rolls, Row},
    joint::{JointSim, JointState},
    matter::{Around, Matter},
    threads::{Pool, Shared},
};
use glam::{DMat3, DQuat, DVec3};
use parry3d::math::Mat3;
use std::{
    ops::Range,
    sync::atomic::{AtomicBool, Ordering},
};

/// Colors that run on several threads. The rest runs on one.
const COLORS: usize = 48;
/// Loops shorter than this stay on one thread.
const BODY_GRAIN: usize = 128;
const BLOCK_GRAIN: usize = 8;
const JOINT_GRAIN: usize = 16;

/// A constraint that gives a little, so that many of them agree sooner.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Softness {
    /// Share of an error that is removed per second.
    pub rate: f32,
    pub mass: f32,
    pub impulse: f32,
}

impl Softness {
    pub fn new(frequency: f32, damping_ratio: f32, step: f32) -> Self {
        let omega = std::f32::consts::TAU * frequency;
        let first = 2.0 * damping_ratio + step * omega;
        let second = step * omega * first;
        let third = 1.0 / (1.0 + second);
        Self { rate: omega / first, mass: second * third, impulse: third }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StepSettings {
    pub substep: f32,
    pub substeps: u32,
    pub contact: Softness,
    pub fixed_contact: Softness,
    pub joint: Softness,
    pub push_speed: f32,
    pub bounce_speed: f32,
    /// Share of the last step's impulses to start with.
    pub carry: f32,
}

/// Velocity and movement of a body within a step. Four lanes each, so that
/// blocks load them quickly.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub(crate) struct Motion {
    pub velocity: [f32; 4],
    pub spin: [f32; 4],
    /// How far the center of mass moved since the start of the step.
    pub shift: [f32; 4],
    pub turn: [f32; 4],
}

impl Motion {
    pub const REST: Self =
        Self { velocity: [0.0; 4], spin: [0.0; 4], shift: [0.0; 4], turn: [0.0, 0.0, 0.0, 1.0] };

    #[inline(always)]
    pub fn velocity(&self) -> Vec3 {
        Vec3::new(self.velocity[0], self.velocity[1], self.velocity[2])
    }

    #[inline(always)]
    pub fn spin(&self) -> Vec3 {
        Vec3::new(self.spin[0], self.spin[1], self.spin[2])
    }

    #[inline(always)]
    pub fn shift(&self) -> Vec3 {
        Vec3::new(self.shift[0], self.shift[1], self.shift[2])
    }

    #[inline(always)]
    pub fn turn(&self) -> Quat {
        Quat::from_array(self.turn)
    }

    #[inline(always)]
    pub fn set_velocity(&mut self, v: Vec3) {
        self.velocity = [v.x, v.y, v.z, 0.0];
    }

    #[inline(always)]
    pub fn set_spin(&mut self, v: Vec3) {
        self.spin = [v.x, v.y, v.z, 0.0];
    }
}

/// The largest turn, in radians, that is made at once or before the inertia is
/// turned along.
const LARGEST_TURN: f64 = 0.05;
/// The same as the squared sine of half the angle.
const KEPT: f32 = (0.25 * LARGEST_TURN * LARGEST_TURN) as f32;

#[cfg(test)]
thread_local! {
    /// The GPU turns the inertia along in every substep. Tests that compare
    /// the two let the CPU do so, too.
    pub(crate) static KEPT_TURN: std::cell::Cell<f32> = const { std::cell::Cell::new(KEPT) };
}

/// How a body resists turning where it is now, within a step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resist {
    pub inverse_inertia: Mat3,
    /// The turn it was worked out for.
    turn: Quat,
    /// Whether that changed in this substep.
    pub changed: bool,
}

/// Correct a turn so that a body with this angular momentum has the energy
/// again that it started with. Tiny errors of the direction in which a thin
/// rod points would otherwise make it spin up about its length.
fn keep_energy(
    mut turn: DQuat,
    own: DQuat,
    momentum: DVec3,
    inverse: &DMat3,
    energy: f64,
) -> DQuat {
    let measure = |turn: DQuat| {
        let rotation = turn * own;
        let spin = rotation * (*inverse * (rotation.inverse() * momentum));
        (spin, momentum.dot(spin) - energy)
    };
    let (mut spin, mut extra) = measure(turn);
    for _ in 0..12 {
        if extra.abs() <= 1.0e-9 * energy {
            break;
        }
        // Turning the body by a small `t` changes this by `2 t · slope`.
        let slope = spin.cross(momentum);
        let steep = slope.length_squared();
        if steep == 0.0 {
            break;
        }
        let change = (slope * (-0.5 * extra / steep)).clamp_length_max(0.1);
        let better = (DQuat::from_scaled_axis(change) * turn).normalize();
        let found = measure(better);
        // Near the axes of the body no turn may help.
        if found.1.abs() >= extra.abs() {
            break;
        }
        turn = better;
        (spin, extra) = found;
    }
    turn
}

/// What stays the same for a body during a step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SimBody {
    pub slot: u32,
    pub center: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub spin: Vec3,
    /// Along the world's axes.
    pub inverse_mass: Vec3,
    pub world_inverse_inertia: Mat3,
    /// In the body's frame, for bodies that resist some turns more than others.
    pub inertia: Option<(Mat3, Mat3)>,
    /// How much more it resists some turns than others.
    pub uneven: f32,
    pub acceleration: Vec3,
    /// Torque that acts for the whole step.
    pub torque: Vec3,
    pub damping: f32,
    pub spin_damping: f32,
    pub dynamic: bool,
}

impl SimBody {
    pub const FIXED: Self = Self {
        slot: u32::MAX,
        center: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        velocity: Vec3::ZERO,
        spin: Vec3::ZERO,
        inverse_mass: Vec3::ZERO,
        world_inverse_inertia: Mat3::ZERO,
        inertia: None,
        uneven: 1.0,
        acceleration: Vec3::ZERO,
        torque: Vec3::ZERO,
        damping: 0.0,
        spin_damping: 0.0,
        dynamic: false,
    };

    pub fn is_free(&self) -> bool {
        self.dynamic
    }

    fn accelerate(&self, motion: &mut Motion, resist: &Resist, step: f32) {
        if !self.dynamic {
            return;
        }
        let fade = 1.0 / (1.0 + step * self.damping);
        motion.set_velocity((motion.velocity() + step * self.acceleration) * fade);
        let fade = 1.0 / (1.0 + step * self.spin_damping);
        motion.set_spin((motion.spin() + step * (resist.inverse_inertia * self.torque)) * fade);
    }

    fn resist(&self) -> Resist {
        Resist { inverse_inertia: self.world_inverse_inertia, turn: Quat::IDENTITY, changed: false }
    }

    /// Turn the inertia along with the body. A thin rod resists thousands of
    /// times less about its length, so that an old one adds energy.
    fn follow(&self, motion: &Motion, resist: &mut Resist) -> bool {
        resist.changed = false;
        if let Some((_, inverse)) = &self.inertia {
            // The sine of half the angle between them.
            let apart = (motion.turn() * resist.turn.inverse()).xyz().length_squared();
            #[cfg(not(test))]
            let kept = KEPT;
            #[cfg(test)]
            let kept = KEPT_TURN.get();
            if apart * self.uneven > kept {
                let rotation = Mat3::from_quat((motion.turn() * self.rotation).normalize());
                *resist = Resist {
                    inverse_inertia: rotation * *inverse * rotation.transpose(),
                    turn: motion.turn(),
                    changed: true,
                };
            }
        }
        resist.changed
    }

    fn advance(&self, motion: &mut Motion, step: f32) {
        let shift = motion.shift() + step * motion.velocity();
        motion.shift = [shift.x, shift.y, shift.z, 0.0];
        let spin = motion.spin();
        let moved = |spin: Vec3, step: f32| {
            let half = 0.5 * step * spin;
            let before = motion.turn();
            // Exact enough for slow turns, and never longer than the turn.
            let change = if half.length_squared() < 0.01 {
                Quat::from_xyzw(half.x, half.y, half.z, 1.0)
            } else {
                Quat::from_scaled_axis(2.0 * half)
            };
            (change * before).normalize()
        };
        if let Some((inertia, _)) = &self.inertia
            && spin.length_squared() * step * step > 1.0e-8
        {
            // Without torque the angular momentum stays, not the spin. The
            // errors of single precision would add up over many turns.
            let inertia = DMat3::from_cols(
                inertia.x_axis.as_dvec3(),
                inertia.y_axis.as_dvec3(),
                inertia.z_axis.as_dvec3(),
            );
            // The one in single precision doesn't fit well enough.
            let inverse = inertia.inverse();
            let own = self.rotation.as_dquat();
            let mut turn = motion.turn().as_dquat().normalize();
            let start = (turn * own).normalize();
            let mut spin64 = spin.as_dvec3();
            let momentum = start * (inertia * (start.inverse() * spin64));
            let energy = momentum.dot(spin64);
            let spin_at = |turn: DQuat| {
                let rotation = (turn * own).normalize();
                rotation * (inverse * (rotation.inverse() * momentum))
            };
            let parts = (spin64.length() * f64::from(step) / LARGEST_TURN).ceil().clamp(1.0, 16.0);
            let part = f64::from(step) / parts;
            for _ in 0..parts as u32 {
                let middle = spin_at(DQuat::from_scaled_axis(0.5 * part * spin64) * turn);
                turn = (DQuat::from_scaled_axis(part * middle) * turn).normalize();
                turn = keep_energy(turn, own, momentum, &inverse, energy);
                spin64 = spin_at(turn);
            }
            motion.turn = turn.as_quat().to_array();
            motion.set_spin(spin64.as_vec3());
        } else {
            motion.turn = moved(spin, step).to_array();
        }
    }
}

/// Sorts constraints into colors. No two of a color share a movable body, so
/// that several threads can solve a color.
#[derive(Default)]
pub(crate) struct Coloring {
    used: Vec<u64>,
    colors: Vec<u8>,
    order: Vec<u32>,
    /// Where each color starts in the order. The last one may share bodies.
    starts: Vec<usize>,
}

impl Coloring {
    fn color(&mut self, bodies: &[SimBody], count: usize, ends: impl Fn(usize) -> [u32; 2]) {
        self.used.clear();
        self.used.resize(bodies.len(), 0);
        self.colors.clear();
        self.starts.clear();
        self.starts.resize(COLORS + 2, 0);
        for at in 0..count {
            let [a, b] = ends(at).map(|body| body as usize);
            let free = [a, b].map(|body| bodies[body].dynamic);
            let used =
                if free[0] { self.used[a] } else { 0 } | if free[1] { self.used[b] } else { 0 };
            let color = (used.trailing_ones() as usize).min(COLORS);
            if color < COLORS {
                for (body, free) in [a, b].into_iter().zip(free) {
                    if free {
                        self.used[body] |= 1 << color;
                    }
                }
            }
            self.colors.push(color as u8);
            self.starts[color + 1] += 1;
        }
        for color in 0..=COLORS {
            self.starts[color + 1] += self.starts[color];
        }
        let mut next = self.starts.clone();
        self.order.clear();
        self.order.resize(count, 0);
        for (at, &color) in self.colors.iter().enumerate() {
            let place = &mut next[color as usize];
            self.order[*place] = at as u32;
            *place += 1;
        }
    }

    fn range(&self, color: usize) -> Range<usize> {
        self.starts[color]..self.starts[color + 1]
    }
}

/// Constraints that a loop covers, and whether several threads may take part.
#[derive(Clone)]
pub(crate) struct Batch {
    pub range: Range<usize>,
    pub alone: bool,
}

#[derive(Default)]
pub(crate) struct Solver {
    pub bodies: Vec<SimBody>,
    pub motions: Vec<Motion>,
    pub rows: Vec<Row>,
    pub joints: Vec<JointSim>,
    contact_colors: Coloring,
    joint_colors: Coloring,
    pub sorted: Vec<Row>,
    pub blocks: Vec<Block>,
    /// The rows of each block.
    pub members: Vec<Range<usize>>,
    pub batches: Vec<Batch>,
    joint_batches: Vec<Batch>,
}

impl Solver {
    /// Sort the constraints and work out what stays the same for the step.
    pub fn prepare(
        &mut self,
        pool: &mut Pool,
        settings: &StepSettings,
        contacts: &[Option<Contact>],
        index: &[u32],
        collider: &(impl Fn(u32) -> (crate::Pose, Rolls) + Sync),
    ) {
        // Contacts by color, four to a block.
        let bodies = &self.bodies;
        let ends = |row: &Row| {
            contacts[row.contact as usize]
                .as_ref()
                .expect("the contact is in use")
                .bodies
                .map(|body| index[body as usize])
        };
        self.contact_colors.color(bodies, self.rows.len(), |at| ends(&self.rows[at]));
        self.sorted.clear();
        self.sorted.extend(self.contact_colors.order.iter().map(|&at| self.rows[at as usize]));
        let mut members: Vec<Range<usize>> = Vec::new();
        let mut batches = Vec::new();
        for color in 0..=COLORS {
            let range = self.contact_colors.range(color);
            let first = members.len();
            // Those that may share bodies are solved one after another.
            let width = if color == COLORS { 1 } else { LANES };
            members.extend(range.clone().step_by(width).map(|at| at..(at + width).min(range.end)));
            if members.len() > first {
                batches.push(Batch { range: first..members.len(), alone: color == COLORS });
            }
        }
        self.blocks.resize(members.len(), Block::empty());
        {
            let blocks = Shared::new(&mut self.blocks);
            let sorted = &self.sorted;
            pool.run(members.len(), BLOCK_GRAIN, &|range| {
                for at in range {
                    let rows = &sorted[members[at].clone()];
                    // SAFETY: every block is written once.
                    unsafe {
                        *blocks.at(at) =
                            Block::prepare(rows, contacts, collider, index, bodies, settings)
                    };
                }
            });
        }
        self.joint_colors.color(bodies, self.joints.len(), |at| self.joints[at].bodies());
        let mut taken: Vec<Option<JointSim>> = self.joints.drain(..).map(Some).collect();
        self.joints
            .extend(self.joint_colors.order.iter().filter_map(|&at| taken[at as usize].take()));
        self.joint_batches = (0..=COLORS)
            .map(|color| Batch { range: self.joint_colors.range(color), alone: color == COLORS })
            .filter(|batch| !batch.range.is_empty())
            .collect();
        (self.members, self.batches) = (members, batches);
    }

    /// Move all bodies, and keep the impulses in the contacts and joints.
    pub fn solve(
        &mut self,
        pool: &mut Pool,
        settings: &StepSettings,
        contacts: &mut [Option<Contact>],
        joint_states: &mut crate::slots::Slots<JointState>,
        mut matter: Option<(&mut Matter, Vec3)>,
    ) {
        let (bodies, members) = (&self.bodies, &self.members);
        let (batches, joint_batches) = (&self.batches, &self.joint_batches);
        let motions = Shared::new(&mut self.motions);
        let blocks = Shared::new(&mut self.blocks);
        let joints = Shared::new(&mut self.joints);
        // SAFETY of all loops below: within a color no two constraints share
        // a movable body, and the last color runs on one thread. Bodies that
        // aren't movable are only read. The loops over bodies touch each once.
        let each_joint = |pool: &mut Pool, work: &(dyn Fn(&mut JointSim) + Sync)| {
            for batch in joint_batches {
                let start = batch.range.start;
                let grain = if batch.alone { usize::MAX } else { JOINT_GRAIN };
                pool.run(batch.range.len(), grain, &|range| {
                    for at in range {
                        work(unsafe { joints.at(start + at) });
                    }
                });
            }
        };
        let each_block = |pool: &mut Pool, work: &(dyn Fn(&mut Block) + Sync)| {
            for batch in batches {
                let start = batch.range.start;
                let grain = if batch.alone { usize::MAX } else { BLOCK_GRAIN };
                pool.run(batch.range.len(), grain, &|range| {
                    for at in range {
                        work(unsafe { blocks.at(start + at) });
                    }
                });
            }
        };
        let mut resists: Vec<Resist> = bodies.iter().map(SimBody::resist).collect();
        let resists = Shared::new(&mut resists);
        let each_body =
            |pool: &mut Pool, work: &(dyn Fn(&SimBody, &mut Motion, &mut Resist) + Sync)| {
                pool.run(bodies.len(), BODY_GRAIN, &|range| {
                    for at in range {
                        work(&bodies[at], unsafe { motions.at(at) }, unsafe { resists.at(at) });
                    }
                });
            };
        let around = Around { bodies, motions: &motions, resists: &resists };
        let step = settings.substep;
        let turned = AtomicBool::new(false);
        // SAFETY: the inertias are only read while constraints are at work.
        let refresh = |pool: &mut Pool| {
            if turned.swap(false, Ordering::Relaxed) {
                each_joint(pool, &|joint| unsafe { joint.refresh(&resists) });
                each_block(pool, &|block| unsafe { block.refresh(&resists) });
            }
        };
        for _ in 0..settings.substeps {
            each_body(pool, &|body, motion, resist| body.accelerate(motion, resist, step));
            each_joint(pool, &|joint| unsafe { joint.warm_start(&motions) });
            each_block(pool, &|block| unsafe { block.warm_start(&motions) });
            if let Some((matter, gravity)) = &mut matter {
                matter.begin(pool, &around, *gravity, step);
            }
            each_joint(pool, &|joint| unsafe { joint.solve(&motions, settings, true) });
            each_block(pool, &|block| unsafe { block.solve(&motions, settings, true) });
            if let Some((matter, _)) = &mut matter {
                matter.solve(pool, &around, settings, true);
                matter.advance(pool, &around, step);
            }
            each_body(pool, &|body, motion, resist| {
                body.advance(motion, step);
                if body.follow(motion, resist) {
                    turned.store(true, Ordering::Relaxed);
                }
            });
            refresh(pool);
            each_joint(pool, &|joint| unsafe { joint.solve(&motions, settings, false) });
            each_block(pool, &|block| unsafe { block.solve(&motions, settings, false) });
            if let Some((matter, _)) = &mut matter {
                matter.solve(pool, &around, settings, false);
            }
        }
        each_block(pool, &|block| unsafe { block.bounce(&motions, settings) });

        {
            // The manifolds of a contact share a movable body, so that no
            // color holds two of them.
            let contacts = Shared::new(contacts);
            let sorted = &self.sorted;
            for batch in batches {
                let start = batch.range.start;
                let grain = if batch.alone { usize::MAX } else { BLOCK_GRAIN };
                pool.run(batch.range.len(), grain, &|range| {
                    for at in range {
                        let at = start + at;
                        unsafe { blocks.at(at).store(&sorted[members[at].clone()], &contacts) };
                    }
                });
            }
        }
        for at in 0..joints.len() {
            let joint = unsafe { joints.at(at) };
            unsafe { joint.store(joint_states.at_mut(joint.slot()), &motions, settings) };
        }
    }
}
