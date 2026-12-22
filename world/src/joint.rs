//! Joints: what they allow, and the impulses that enforce it.

use crate::{
    Error, Pose, Quat, Vec3,
    body::{BodyHandle, RigidBody},
    solver::{Motion, Resist, SimBody, StepSettings},
    threads::Shared,
};
use parry3d::math::{Mat2, Mat3, Vec2};
use std::f32::consts::{PI, TAU};

/// A damped spring. The unit of stiffness is N/m between two points and
/// N·m/rad between two directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub stiffness: f32,
    pub damping: f32,
}

impl Spring {
    pub fn new(stiffness: f32, damping: f32) -> Self {
        Self { stiffness, damping }
    }

    /// The spring that lets `mass` swing `frequency` times per second. It
    /// stops swinging with a damping ratio of one or more.
    pub fn tuned(mass: f32, frequency: f32, damping_ratio: f32) -> Self {
        let omega = TAU * frequency;
        Self { stiffness: mass * omega * omega, damping: 2.0 * damping_ratio * omega * mass }
    }
}

/// Drives a hinge or a slider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motor {
    /// The angle or distance to hold, if any.
    pub target: Option<f32>,
    /// The speed to keep.
    pub speed: f32,
    /// How hard to pull to the target. Its damping holds the speed.
    pub spring: Spring,
    /// The largest force in N or torque in N·m.
    pub strength: f32,
}

impl Motor {
    /// Keep a speed, as far as the strength allows.
    pub fn speed(speed: f32, strength: f32) -> Self {
        Self { target: None, speed, spring: Spring::new(0.0, f32::INFINITY), strength }
    }

    /// Pull to an angle or a distance.
    pub fn target(target: f32, spring: Spring, strength: f32) -> Self {
        Self { target: Some(target), speed: 0.0, spring, strength }
    }
}

/// What a joint allows. Its axis is the X axis of its frames.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum JointKind {
    /// Nothing, or only as much as the springs give.
    Weld { linear: Option<Spring>, angular: Option<Spring> },
    /// Turning about the anchor.
    Ball {
        /// The largest angle between the two axes.
        swing: Option<f32>,
        /// The range of turns about the axis.
        twist: Option<[f32; 2]>,
        /// Pulls the frames together, with a largest torque.
        spring: Option<(Spring, f32)>,
    },
    /// Turning about the axis.
    Hinge { limits: Option<[f32; 2]>, motor: Option<Motor> },
    /// Sliding along the axis.
    Slider { limits: Option<[f32; 2]>, motor: Option<Motor> },
    /// A range of distances between the anchors, and a spring to a length
    /// within it.
    Distance { limits: [f32; 2], spring: Option<(f32, Spring)> },
    /// Pulls the anchors together with a spring along each axis of the first
    /// frame, like a coil that also resists shear. Doesn't resist turning.
    Mount { stiffness: Vec3, damping: Vec3 },
    /// Turns the second body `-1 / ratio` times as fast about its axis as the
    /// first about its own. The bodies need hinges of their own.
    Gear { ratio: f32 },
}

/// Connects two bodies of a [`World`](crate::World), or of a `GpuWorld`.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint<B = BodyHandle> {
    pub bodies: [B; 2],
    /// Anchor and axes on each body.
    pub frames: [Pose; 2],
    pub kind: JointKind,
    /// Whether the two bodies still touch each other.
    pub collide: bool,
    /// The joint breaks above this force in N, on average over a step.
    pub break_force: f32,
    /// The joint breaks above this torque in N·m.
    pub break_torque: f32,
}

impl<B> Joint<B> {
    pub fn new(kind: JointKind, bodies: [B; 2], frames: [Pose; 2]) -> Self {
        Self {
            bodies,
            frames,
            kind,
            collide: false,
            break_force: f32::INFINITY,
            break_torque: f32::INFINITY,
        }
    }

    /// The same joint between other bodies.
    #[cfg(feature = "gpu")]
    pub(crate) fn between<C>(self, bodies: [C; 2]) -> Joint<C> {
        Joint {
            bodies,
            frames: self.frames,
            kind: self.kind,
            collide: self.collide,
            break_force: self.break_force,
            break_torque: self.break_torque,
        }
    }

    /// Let the bodies touch each other.
    pub fn collide(mut self, collide: bool) -> Self {
        self.collide = collide;
        self
    }

    /// Break above a force in N or a torque in N·m.
    pub fn breaks_at(mut self, force: f32, torque: f32) -> Self {
        (self.break_force, self.break_torque) = (force, torque);
        self
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let nonnegative = |value: f32| value >= 0.0;
        let spring = |spring: Spring| {
            spring.stiffness.is_finite()
                && nonnegative(spring.stiffness)
                && nonnegative(spring.damping)
        };
        let range = |limits: Option<[f32; 2]>| limits.is_none_or(|[low, high]| low <= high);
        let motor = |motor: Option<Motor>| {
            motor.is_none_or(|motor| {
                spring(motor.spring)
                    && motor.speed.is_finite()
                    && motor.target.is_none_or(f32::is_finite)
                    && nonnegative(motor.strength)
            })
        };
        let kind = match self.kind {
            JointKind::Weld { linear, angular } => {
                linear.is_none_or(spring) && angular.is_none_or(spring)
            }
            JointKind::Ball { swing, twist, spring: pull } => {
                swing.is_none_or(|swing| (0.0..=PI).contains(&swing))
                    && range(twist)
                    && pull.is_none_or(|(pull, strength)| spring(pull) && nonnegative(strength))
            }
            JointKind::Hinge { limits, motor: drive }
            | JointKind::Slider { limits, motor: drive } => range(limits) && motor(drive),
            JointKind::Distance { limits, spring: pull } => {
                range(Some(limits))
                    && nonnegative(limits[0])
                    && pull.is_none_or(|(length, pull)| nonnegative(length) && spring(pull))
            }
            JointKind::Mount { stiffness, damping } => {
                (0..3).all(|axis| spring(Spring::new(stiffness[axis], damping[axis])))
            }
            JointKind::Gear { ratio } => ratio.is_finite() && ratio != 0.0,
        };
        let frames = self.frames.iter().all(|frame| {
            frame.is_finite() && (frame.rotation.length_squared() - 1.0).abs() < 1.0e-2
        });
        if kind && frames && nonnegative(self.break_force) && nonnegative(self.break_torque) {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid joint"))
        }
    }
}

const ROWS: usize = 6;

/// A joint in the world, with what it remembers from step to step.
#[derive(Clone, Debug)]
pub(crate) struct JointState {
    pub desc: Joint,
    pub slots: [u32; 2],
    /// Impulse that holds the anchors together, in the world's frame.
    point: Vec3,
    /// Impulse that holds the directions, along the axes of the first frame.
    turn: Vec3,
    /// Impulses of the drive, the lower limit and the upper limit of each row.
    rows: [[f32; 3]; ROWS],
    /// Turns of a hinge beyond half a circle, and the lag of a gear.
    angle: f32,
    /// Mean force and torque of the last step.
    pub load: [f32; 2],
}

impl JointState {
    pub fn new(desc: Joint) -> Self {
        Self {
            desc,
            slots: desc.bodies.map(|body| body.slot),
            point: Vec3::ZERO,
            turn: Vec3::ZERO,
            rows: [[0.0; 3]; ROWS],
            angle: 0.0,
            load: [0.0; 2],
        }
    }

    /// Go on from where another world left off.
    #[cfg(feature = "gpu")]
    pub fn turn_to(&mut self, position: f32) {
        if matches!(self.desc.kind, JointKind::Hinge { .. }) {
            self.angle = position;
        }
        (self.point, self.turn, self.rows) = (Vec3::ZERO, Vec3::ZERO, [[0.0; 3]; ROWS]);
    }

    /// What the joint remembers, for the GPU.
    #[cfg(feature = "gpu")]
    pub fn live(&self) -> crate::gpu::JointLive {
        crate::gpu::JointLive::warm(self.angle, self.point, self.turn, self.rows)
    }

    /// The angle of a hinge, the distance of a slider or between anchors.
    pub fn position(&self, bodies: [&RigidBody; 2]) -> f32 {
        let [a, b] = [0, 1].map(|side| bodies[side].desc.pose * self.desc.frames[side]);
        let gap = b.translation - a.translation;
        match self.desc.kind {
            JointKind::Hinge { .. } => unwrap(twist(a.rotation.inverse() * b.rotation), self.angle),
            JointKind::Slider { .. } => gap.dot(a.rotation * Vec3::X),
            _ => gap.length(),
        }
    }
}

/// The turn about X, within half a circle.
fn twist(turn: Quat) -> f32 {
    let angle = 2.0 * turn.x.atan2(turn.w);
    if angle > PI {
        angle - TAU
    } else if angle < -PI {
        angle + TAU
    } else {
        angle
    }
}

/// The same angle, as close to another one as full turns allow.
fn unwrap(angle: f32, near: f32) -> f32 {
    angle + TAU * ((near - angle) / TAU).round()
}

/// One direction in which a joint pushes: along `push` at the anchors, and
/// about `arms`.
#[derive(Clone, Copy)]
struct Axis {
    push: Vec3,
    arms: [Vec3; 2],
    /// How far the bodies are along it.
    position: f32,
}

impl Axis {
    const NONE: Self = Self { push: Vec3::ZERO, arms: [Vec3::ZERO; 2], position: 0.0 };

    fn turning(axis: Vec3, position: f32) -> Self {
        Self { push: Vec3::ZERO, arms: [axis; 2], position }
    }
}

/// What a joint does along an axis.
#[derive(Clone, Copy, Debug)]
enum Law {
    /// Hold the position.
    Lock,
    /// Stay within limits, and follow a motor or spring.
    Drive { limits: [f32; 2], motor: Option<Motor> },
}

/// A joint for the solver.
pub(crate) struct JointSim {
    slot: u32,
    bodies: [u32; 2],
    free: [bool; 2],
    inverse_mass: [Vec3; 2],
    inverse_inertia: [Mat3; 2],
    kind: JointKind,
    /// Anchor arms and axes at the start of the step.
    arms: [Vec3; 2],
    axes: [Quat; 2],
    centers: Vec3,
    angle: f32,
    /// Whether anchors, all directions, or directions across the axis hold.
    hold_point: bool,
    hold_turn: bool,
    hold_axis: bool,
    laws: [Law; ROWS],
    count: usize,
    point: Vec3,
    turn: Vec3,
    rows: [[f32; 3]; ROWS],
    /// The impulses of all substeps so far, of force and of torque.
    sum: [Vec3; 2],
}

/// Where the joint is within a step.
struct Place {
    arms: [Vec3; 2],
    axes: [Quat; 2],
    gap: Vec3,
}

fn cross_matrix(v: Vec3) -> Mat3 {
    Mat3::from_cols(Vec3::new(0.0, v.z, -v.y), Vec3::new(-v.z, 0.0, v.x), Vec3::new(v.y, -v.x, 0.0))
}

fn invert(value: f32) -> f32 {
    if value > 0.0 { value.recip() } else { 0.0 }
}

/// Solve with a symmetric matrix that may leave directions free.
fn solve3(matrix: Mat3, right: Vec3) -> Vec3 {
    let [a, b, c] = [matrix.x_axis, matrix.y_axis, matrix.z_axis];
    let volume = a.dot(b.cross(c));
    let size = a.x * b.y * c.z;
    if volume.abs() <= 1.0e-6 * size.abs() || volume == 0.0 {
        // Two bodies that can't turn, or only about some axes.
        return Vec3::new(invert(a.x) * right.x, invert(b.y) * right.y, invert(c.z) * right.z);
    }
    Vec3::new(right.dot(b.cross(c)), right.dot(c.cross(a)), right.dot(a.cross(b))) / volume
}

impl JointSim {
    pub fn prepare(
        slot: u32,
        joint: &JointState,
        bodies: [&RigidBody; 2],
        index: [u32; 2],
        sims: &[SimBody],
        settings: &StepSettings,
    ) -> Self {
        let sim = index.map(|slot| &sims[slot as usize]);
        let frames = [0, 1].map(|side| bodies[side].desc.pose * joint.desc.frames[side]);
        let centers = bodies.map(RigidBody::center);
        let free = Law::Drive { limits: [f32::NEG_INFINITY, f32::INFINITY], motor: None };
        let mut result = Self {
            slot,
            bodies: index,
            free: sim.map(SimBody::is_free),
            inverse_mass: sim.map(|sim| sim.inverse_mass),
            inverse_inertia: sim.map(|sim| sim.world_inverse_inertia),
            kind: joint.desc.kind,
            arms: [0, 1].map(|side| frames[side].translation - centers[side]),
            axes: frames.map(|frame| frame.rotation),
            centers: centers[1] - centers[0],
            angle: joint.angle,
            hold_point: false,
            hold_turn: false,
            hold_axis: false,
            laws: [free; ROWS],
            count: 0,
            point: joint.point * settings.carry,
            turn: joint.turn * settings.carry,
            rows: joint.rows.map(|row| row.map(|impulse| impulse * settings.carry)),
            sum: [Vec3::ZERO; 2],
        };
        let mut add = |law: Law| {
            result.laws[result.count] = law;
            result.count += 1;
        };
        let everything = [f32::NEG_INFINITY, f32::INFINITY];
        let pull = |spring: Spring, target: f32, strength: f32| Law::Drive {
            limits: everything,
            motor: Some(Motor::target(target, spring, strength)),
        };
        match joint.desc.kind {
            JointKind::Weld { linear, angular } => {
                for spring in [linear, angular].into_iter().flatten() {
                    for _ in 0..3 {
                        add(pull(spring, 0.0, f32::INFINITY));
                    }
                }
                result.hold_point = linear.is_none();
                result.hold_turn = angular.is_none();
            }
            JointKind::Ball { swing, twist, spring } => {
                add(Law::Drive { limits: twist.unwrap_or(everything), motor: None });
                add(Law::Drive {
                    limits: [f32::NEG_INFINITY, swing.unwrap_or(f32::INFINITY)],
                    motor: None,
                });
                if let Some((spring, strength)) = spring {
                    for _ in 0..3 {
                        add(pull(spring, 0.0, strength));
                    }
                }
                result.hold_point = true;
            }
            JointKind::Hinge { limits, motor } => {
                add(Law::Drive { limits: limits.unwrap_or(everything), motor });
                result.hold_point = true;
                result.hold_axis = true;
            }
            JointKind::Slider { limits, motor } => {
                add(Law::Drive { limits: limits.unwrap_or(everything), motor });
                add(Law::Lock);
                add(Law::Lock);
                result.hold_turn = true;
            }
            JointKind::Distance { limits, spring } => {
                add(Law::Drive {
                    limits,
                    motor: spring
                        .map(|(length, spring)| Motor::target(length, spring, f32::INFINITY)),
                });
            }
            JointKind::Mount { stiffness, damping } => {
                for axis in 0..3 {
                    add(pull(Spring::new(stiffness[axis], damping[axis]), 0.0, f32::INFINITY));
                }
            }
            JointKind::Gear { .. } => add(Law::Lock),
        }
        if matches!(joint.desc.kind, JointKind::Hinge { .. }) {
            result.angle = unwrap(twist(result.axes[0].inverse() * result.axes[1]), joint.angle);
        }
        result
    }

    pub fn bodies(&self) -> [u32; 2] {
        self.bodies
    }

    /// Take the inertia of bodies that turned within the step.
    ///
    /// # Safety
    /// No other thread may write the inertias meanwhile.
    pub unsafe fn refresh(&mut self, resists: &Shared<Resist>) {
        for side in 0..2 {
            let resist = unsafe { &*resists.at(self.bodies[side] as usize) };
            if resist.changed {
                self.inverse_inertia[side] = resist.inverse_inertia;
            }
        }
    }

    fn place(&self, motions: &[Motion; 2]) -> Place {
        let turns = [motions[0].turn(), motions[1].turn()];
        let arms = [turns[0] * self.arms[0], turns[1] * self.arms[1]];
        let gap = motions[1].shift() - motions[0].shift() + self.centers + arms[1] - arms[0];
        Place { arms, axes: [turns[0] * self.axes[0], turns[1] * self.axes[1]], gap }
    }

    fn axes(&self, place: &Place, motions: &[Motion; 2]) -> [Axis; ROWS] {
        let mut axes = [Axis::NONE; ROWS];
        let [a, b] = place.axes;
        // Pushes both bodies where the second anchor is.
        let along = |axis: Vec3| Axis {
            push: axis,
            arms: [(place.gap + place.arms[0]).cross(axis), place.arms[1].cross(axis)],
            position: place.gap.dot(axis),
        };
        let base = [a * Vec3::X, a * Vec3::Y, a * Vec3::Z];
        // The turn from the first frame to the second, as a vector.
        let apart = || {
            let turn = b * a.inverse();
            let turn = if turn.w < 0.0 { -turn } else { turn };
            turn.to_scaled_axis()
        };
        match self.kind {
            JointKind::Weld { linear, angular } => {
                let mut at = 0;
                if linear.is_some() {
                    for axis in base {
                        axes[at] = along(axis);
                        at += 1;
                    }
                }
                if angular.is_some() {
                    let apart = apart();
                    for axis in base {
                        axes[at] = Axis::turning(axis, apart.dot(axis));
                        at += 1;
                    }
                }
            }
            JointKind::Ball { spring, .. } => {
                let [x, y] = [base[0], b * Vec3::X];
                // Undo the swing, then what is left is the twist.
                let swing = Quat::from_rotation_arc(x, y);
                let twisted = a.inverse() * swing.inverse() * b;
                let middle = (x + y).try_normalize().unwrap_or(y);
                axes[0] = Axis::turning(middle, twist(twisted));
                let across = x.cross(y);
                let size = across.length();
                let axis = if size > 1.0e-6 { across / size } else { base[1] };
                axes[1] = Axis::turning(axis, size.atan2(x.dot(y)));
                if spring.is_some() {
                    let apart = apart();
                    for (at, axis) in base.into_iter().enumerate() {
                        axes[2 + at] = Axis::turning(axis, apart.dot(axis));
                    }
                }
            }
            JointKind::Hinge { .. } => {
                axes[0] = Axis::turning(base[0], unwrap(twist(a.inverse() * b), self.angle));
            }
            JointKind::Slider { .. } | JointKind::Mount { .. } => {
                for (at, axis) in base.into_iter().enumerate() {
                    axes[at] = along(axis);
                }
            }
            JointKind::Distance { .. } => {
                let length = place.gap.length();
                let axis = if length > 1.0e-6 { place.gap / length } else { base[0] };
                axes[0] = Axis {
                    push: axis,
                    arms: place.arms.map(|arm| arm.cross(axis)),
                    position: length,
                };
            }
            JointKind::Gear { ratio } => {
                let [x, y] = [base[0], b * Vec3::X];
                let turned = |motion: &Motion, axis: Vec3| {
                    let turn = motion.turn();
                    unwrap(2.0 * Vec3::new(turn.x, turn.y, turn.z).dot(axis).atan2(turn.w), 0.0)
                };
                let position = self.angle + turned(&motions[0], x) + ratio * turned(&motions[1], y);
                axes[0] = Axis { push: Vec3::ZERO, arms: [-x, ratio * y], position };
            }
        }
        axes
    }

    fn apply(&self, motions: &mut [Motion; 2], axis: &Axis, impulse: f32) {
        self.hit(motions, axis.push * impulse, axis.arms.map(|arm| arm * impulse));
    }

    /// Push the second body and pull the first.
    fn hit(&self, motions: &mut [Motion; 2], push: Vec3, turns: [Vec3; 2]) {
        for (side, sign) in [(0, -1.0), (1, 1.0)] {
            let motion = &mut motions[side];
            motion.set_velocity(motion.velocity() + sign * self.inverse_mass[side] * push);
            motion.set_spin(motion.spin() + sign * (self.inverse_inertia[side] * turns[side]));
        }
    }

    fn response(&self, axis: &Axis) -> f32 {
        (0..2)
            .map(|side| {
                (self.inverse_mass[side] * axis.push).dot(axis.push)
                    + (self.inverse_inertia[side] * axis.arms[side]).dot(axis.arms[side])
            })
            .sum()
    }

    fn speed(axis: &Axis, motions: &[Motion; 2]) -> f32 {
        let [a, b] = motions;
        axis.push.dot(b.velocity() - a.velocity()) + axis.arms[1].dot(b.spin())
            - axis.arms[0].dot(a.spin())
    }

    /// # Safety
    /// No other thread may use the movable bodies of this joint meanwhile.
    unsafe fn gather(&self, motions: &Shared<Motion>) -> [Motion; 2] {
        self.bodies.map(|body| unsafe { *motions.at(body as usize) })
    }

    /// # Safety
    /// No other thread may use the movable bodies of this joint meanwhile.
    unsafe fn scatter(&self, motions: &Shared<Motion>, bodies: [Motion; 2]) {
        for (side, body) in bodies.iter().enumerate() {
            if self.free[side] {
                let motion = unsafe { motions.at(self.bodies[side] as usize) };
                motion.velocity = body.velocity;
                motion.spin = body.spin;
            }
        }
    }

    /// Start from the impulses of the last substep.
    ///
    /// # Safety
    /// No other thread may use the movable bodies of this joint meanwhile.
    pub unsafe fn warm_start(&self, motions: &Shared<Motion>) {
        let mut bodies = unsafe { self.gather(motions) };
        let place = self.place(&bodies);
        let axes = self.axes(&place, &bodies);
        for (axis, row) in axes[..self.count].iter().zip(&self.rows) {
            self.apply(&mut bodies, axis, row[0] + row[1] - row[2]);
        }
        let turn = place.axes[0] * self.turn;
        self.hit(&mut bodies, self.point, place.arms.map(|arm| arm.cross(self.point) + turn));
        unsafe { self.scatter(motions, bodies) };
    }

    /// Hold what the joint holds. With `bias` the joint also pulls back what
    /// has drifted apart.
    ///
    /// # Safety
    /// No other thread may use the movable bodies of this joint meanwhile.
    pub unsafe fn solve(&mut self, motions: &Shared<Motion>, settings: &StepSettings, bias: bool) {
        let mut bodies = unsafe { self.gather(motions) };
        let place = self.place(&bodies);
        let axes = self.axes(&place, &bodies);
        let step = settings.substep;
        let soft = settings.joint;
        let (rate, mass, relax) =
            if bias { (soft.rate, soft.mass, soft.impulse) } else { (0.0, 1.0, 0.0) };

        // Motors and springs give way to limits, and those to what holds.
        for (at, axis) in axes.iter().enumerate().take(self.count) {
            let response = self.response(axis);
            if response <= 0.0 {
                continue;
            }
            let Law::Drive { limits, motor } = self.laws[at] else { continue };
            if let Some(motor) = motor {
                let speed = Self::speed(axis, &bodies) - motor.speed;
                let Spring { stiffness, damping } = motor.spring;
                let old = self.rows[at][0];
                let strength = motor.strength * step;
                let impulse = if damping == f32::INFINITY {
                    old - speed / response
                } else {
                    // A spring that is integrated implicitly.
                    let give = invert(step * (damping + step * stiffness));
                    let stretch = motor.target.map_or(0.0, |target| axis.position - target);
                    let pull = stretch * step * stiffness * give;
                    if give == 0.0 {
                        0.0
                    } else {
                        old - (speed + pull + give * old) / (response + give)
                    }
                };
                let impulse = impulse.clamp(-strength, strength);
                self.rows[at][0] = impulse;
                self.apply(&mut bodies, axis, impulse - old);
            }
            for (side, sign) in [(1, 1.0), (2, -1.0)] {
                let limit = limits[side - 1];
                if !limit.is_finite() {
                    continue;
                }
                let room = sign * (axis.position - limit);
                let speed = sign * Self::speed(axis, &bodies);
                let old = self.rows[at][side];
                let impulse = if room > 0.0 {
                    old - (speed + room / step) / response
                } else {
                    old - mass * (speed + rate * room) / response - relax * old
                };
                let impulse = impulse.max(0.0);
                self.rows[at][side] = impulse;
                self.apply(&mut bodies, axis, sign * (impulse - old));
            }
        }
        for (at, axis) in axes.iter().enumerate().take(self.count) {
            if !matches!(self.laws[at], Law::Lock) {
                continue;
            }
            let old = self.rows[at][0];
            let speed = Self::speed(axis, &bodies) + rate * axis.position;
            let impulse = old - mass * speed * invert(self.response(axis)) - relax * old;
            self.rows[at][0] = impulse;
            self.apply(&mut bodies, axis, impulse - old);
        }
        let inertia = self.inverse_inertia[0] + self.inverse_inertia[1];
        if self.hold_turn || self.hold_axis {
            let frame = Mat3::from_quat(place.axes[0]);
            let speed = frame.transpose() * (bodies[1].spin() - bodies[0].spin());
            let inertia = frame.transpose() * inertia * frame;
            let old = self.turn;
            if self.hold_turn {
                let turn = place.axes[0].inverse() * place.axes[1];
                let apart = if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis();
                self.turn = old - mass * solve3(inertia, speed + rate * apart) - relax * old;
            } else {
                let x = place.axes[0].inverse() * (place.axes[1] * Vec3::X);
                let apart = Vec2::new(-x.z, x.y);
                let wanted = Vec2::new(speed.y, speed.z) + rate * apart;
                let block = Mat2::from_cols(
                    Vec2::new(inertia.y_axis.y, inertia.y_axis.z),
                    Vec2::new(inertia.z_axis.y, inertia.z_axis.z),
                );
                let volume = block.determinant();
                let change = if volume > 0.0 {
                    let [a, b] = [block.x_axis, block.y_axis];
                    Vec2::new(b.y * wanted.x - b.x * wanted.y, a.x * wanted.y - a.y * wanted.x)
                        / volume
                } else {
                    Vec2::new(invert(block.x_axis.x) * wanted.x, invert(block.y_axis.y) * wanted.y)
                };
                self.turn = old - mass * Vec3::new(0.0, change.x, change.y) - relax * old;
            }
            let change = frame * (self.turn - old);
            self.hit(&mut bodies, Vec3::ZERO, [change; 2]);
        }
        if self.hold_point {
            let [a, b] = &bodies;
            let speed = b.velocity() + b.spin().cross(place.arms[1])
                - a.velocity()
                - a.spin().cross(place.arms[0]);
            let mut matrix = Mat3::from_diagonal(self.inverse_mass[0] + self.inverse_mass[1]);
            for side in 0..2 {
                let arm = cross_matrix(place.arms[side]);
                matrix += arm * self.inverse_inertia[side] * arm.transpose();
            }
            let old = self.point;
            self.point = old - mass * solve3(matrix, speed + rate * place.gap) - relax * old;
            let change = self.point - old;
            self.hit(&mut bodies, change, place.arms.map(|arm| arm.cross(change)));
        }
        if !bias {
            // What the substep ends with. A blow may be over in the next one.
            let mut force = self.point;
            let mut torque = place.axes[0] * self.turn;
            for (axis, row) in axes[..self.count].iter().zip(&self.rows) {
                let impulse = row[0] + row[1] - row[2];
                force += axis.push * impulse;
                if axis.push == Vec3::ZERO {
                    torque += axis.arms[1] * impulse;
                }
            }
            self.sum[0] += force;
            self.sum[1] += torque;
        }
        unsafe { self.scatter(motions, bodies) };
    }

    /// Keep the impulses for the next step, and measure the load.
    ///
    /// # Safety
    /// No other thread may use the joint or write its bodies meanwhile.
    pub unsafe fn store(
        &self,
        joint: &mut JointState,
        motions: &Shared<Motion>,
        settings: &StepSettings,
    ) {
        joint.point = self.point;
        joint.turn = self.turn;
        joint.rows = self.rows;
        if matches!(self.kind, JointKind::Hinge { .. } | JointKind::Gear { .. }) {
            let bodies = unsafe { self.gather(motions) };
            joint.angle = self.axes(&self.place(&bodies), &bodies)[0].position;
        }
        let time = settings.substep * settings.substeps as f32;
        joint.load = self.sum.map(|impulse| impulse.length() / time);
    }

    pub fn slot(&self) -> u32 {
        self.slot
    }
}
