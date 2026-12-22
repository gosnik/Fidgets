//! Rigid bodies and their constraints, ported from `archive/third_party/avbd`
//! and `solvers/avbd_stages.cpp`:
//!
//! Copyright (c) 2026 Chris Giles
//!
//! Permission to use, copy, modify, distribute and sell this software
//! and its documentation for any purpose is hereby granted without fee,
//! provided that the above copyright notice appear in all copies.
//! Chris Giles makes no representations about the suitability
//! of this software for any purpose.
//! It is provided "as is" without express or implied warranty.

use super::{
    collide::collide,
    math::{
        combine, friction_disk, lanes, rotate, rotation_between, skew, solve6, tangent, transform,
        turned, BVec3A, Columns, Mat3, Quat, Vec3, Vec3A,
    },
    rotation::{
        inertia_multiply, inverse_inertia_multiply, predict_rotation, rotation_error, world_inertia,
    },
    CollisionFilter, Fault, Motion, Shape, Slots,
};

pub(crate) const COLLISION_MARGIN: f32 = 0.01;
const PENALTY_MIN: f32 = 1.0;
const PENALTY_MAX: f32 = 1.0e10;
const STICK_THRESHOLD: f32 = 0.00001;

/// Solver-wide parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tuning {
    pub gravity: f32,
    pub iterations: u32,
    pub alpha: f32,
    pub beta_linear: f32,
    pub beta_angular: f32,
    pub gamma: f32,
}

impl Tuning {
    pub fn new(gravity: f32, iterations: u32) -> Self {
        let [alpha, gamma] = [0.85, 0.999];
        Self { gravity, iterations, alpha, beta_linear: 10_000.0, beta_angular: 100.0, gamma }
    }

    /// Decay a multiplier and a penalty between steps.
    fn warm_start(&self, lambda: &mut Vec3, penalty: &mut Vec3) {
        *lambda = *lambda * self.alpha * self.gamma;
        *penalty =
            (*penalty * self.gamma).clamp(Vec3::splat(PENALTY_MIN), Vec3::splat(PENALTY_MAX));
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rigid {
    pub shape: Shape,
    pub position: Vec3,
    pub rotation: Quat,
    pub initial: (Vec3, Quat),
    pub inertial: (Vec3, Quat),
    pub velocity: Vec3,
    pub spin: Vec3,
    pub previous_velocity: Vec3,
    /// Full widths. A sphere has its diameter on every axis.
    pub size: Vec3,
    /// Zero for fixed and kinematic bodies.
    pub mass: f32,
    pub moment: Vec3,
    pub friction: f32,
    /// Radius of the bounding sphere.
    pub radius: f32,
    pub motion: Motion,
    pub filter: CollisionFilter,
}

impl Rigid {
    pub fn new(shape: Shape, size: Vec3, density: f32, friction: f32) -> Self {
        let (mass, moment, radius);
        if shape == Shape::Sphere {
            radius = size.x * 0.5;
            mass = 4.188_790_3 * radius * radius * radius * density;
            moment = Vec3::splat(0.4 * mass * radius * radius);
        } else {
            radius = (size * 0.5).length();
            mass = size.x * size.y * size.z * density;
            moment = Vec3::new(
                (size.y * size.y + size.z * size.z) / 12.0 * mass,
                (size.x * size.x + size.z * size.z) / 12.0 * mass,
                (size.x * size.x + size.y * size.y) / 12.0 * mass,
            );
        }
        Self {
            shape,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            initial: (Vec3::ZERO, Quat::IDENTITY),
            inertial: (Vec3::ZERO, Quat::IDENTITY),
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            previous_velocity: Vec3::ZERO,
            size,
            mass,
            moment,
            friction,
            radius,
            motion: Motion::Dynamic,
            filter: CollisionFilter::default(),
        }
    }

    pub fn to_world(&self, anchor: Vec3) -> Vec3 {
        transform(self.position, self.rotation, anchor)
    }

    pub fn velocity_at(&self, point: Vec3) -> Vec3 {
        self.velocity + self.spin.cross(point - self.position)
    }

    pub fn apply_impulse(&mut self, linear: Vec3, angular: Vec3) {
        self.velocity += linear / self.mass;
        self.spin += inverse_inertia_multiply(self.moment, self.rotation, angular);
    }

    pub fn is_finite(&self) -> bool {
        let poses = [(self.position, self.rotation), self.initial, self.inertial];
        poses.iter().all(|(position, rotation)| position.is_finite() && rotation.is_finite())
            && self.velocity.is_finite()
            && self.spin.is_finite()
            && self.previous_velocity.is_finite()
            && self.mass.is_finite()
            && self.moment.is_finite()
    }

    /// Hold a sleeping body in place for one step.
    pub fn rest(&mut self) {
        self.initial = (self.position, self.rotation);
        self.inertial = self.initial;
    }

    /// Predict inertial motion and a warm-started pose.
    pub fn predict(&mut self, tuning: &Tuning, dt: f32) -> Result<(), Fault> {
        let gravity = Vec3::new(0.0, 0.0, tuning.gravity);
        let mut inertial = self.position + self.velocity * dt;
        let dynamic = self.mass > 0.0;
        let rotation = if dynamic {
            inertial += gravity * (dt * dt);
            predict_rotation(self.moment, self.rotation, self.spin, dt)?
        } else {
            turned(self.rotation, self.spin * dt)
        };
        self.inertial = (inertial, rotation);
        self.initial = (self.position, self.rotation);
        if dynamic {
            // Start from the part of gravity that the last step really saw.
            let acceleration = (self.velocity - self.previous_velocity) / dt;
            let sign = if tuning.gravity < 0.0 { -1.0 } else { 1.0 };
            let weight = (acceleration.z * sign / tuning.gravity.abs()).clamp(0.0, 1.0);
            let weight = if weight.is_finite() { weight } else { 0.0 };
            self.position = self.position + self.velocity * dt + gravity * (weight * dt * dt);
            self.rotation = rotation;
        }
        Ok(())
    }

    /// Recover velocities from the solved pose.
    pub fn finish(&mut self, tuning: &Tuning, dt: f32) {
        self.previous_velocity = self.velocity;
        self.velocity +=
            Vec3::new(0.0, 0.0, tuning.gravity) * dt + (self.position - self.inertial.0) / dt;
        let momentum = inertia_multiply(self.moment, self.initial.1, self.spin);
        let impulse = world_inertia(self.moment, self.inertial.1)
            * (rotation_error(self.rotation, self.inertial.1) / dt);
        self.spin = inverse_inertia_multiply(self.moment, self.rotation, momentum + impulse);
    }
}

/// Mass and inertia over the square of the step. They stay the same during a step.
#[derive(Clone, Copy, Debug)]
struct Inertia {
    linear: Columns,
    angular: Columns,
}

impl Inertia {
    fn new(body: &Rigid, dt: f32) -> Self {
        let square = dt * dt;
        let angular = Mat3(world_inertia(body.moment, body.inertial.1).0.map(|row| row / square));
        Self {
            linear: Columns::new(&Mat3::diagonal(body.mass / square)),
            angular: Columns::new(&angular),
        }
    }
}

/// The 6x6 system of one body. Translation comes first.
#[derive(Clone, Copy, Debug)]
pub(crate) struct System {
    linear: Columns,
    angular: Columns,
    cross: Columns,
    force: Vec3A,
    torque: Vec3A,
}

impl System {
    fn new(body: &Rigid, inertia: &Inertia) -> Self {
        let Inertia { linear, angular } = *inertia;
        Self {
            linear,
            angular,
            cross: Columns::default(),
            force: linear * (body.position - body.inertial.0).into(),
            torque: angular * rotation_error(body.rotation, body.inertial.1).into(),
        }
    }

    /// Add a force through `jacobian` rows with a diagonal stiffness.
    #[inline(always)]
    fn add_rows(
        &mut self,
        linear: &[Vec3A; 3],
        angular: &[Vec3A; 3],
        stiffness: Vec3,
        force: Vec3,
    ) {
        let k = stiffness.to_array();
        let scaled = |m: &[Vec3A; 3]| [m[0] * k[0], m[1] * k[1], m[2] * k[2]];
        let (linear_k, angular_k) = (scaled(linear), scaled(angular));
        self.linear.add_product(&linear_k, linear);
        self.angular.add_product(&angular_k, angular);
        self.cross.add_product(&angular_k, linear);
        self.force += combine(linear, force);
        self.torque += combine(angular, force);
    }

    /// Add a force at the end of an arm, with a diagonal stiffness. The signs are
    /// those of the arm's velocity in the error.
    #[inline(always)]
    fn add_point(&mut self, side: f32, arm: Vec3, stiffness: Vec3, force: Vec3) {
        let k = stiffness.to_array();
        let angular = lanes(&skew(-arm));
        let angular_k = [angular[0] * k[0], angular[1] * k[1], angular[2] * k[2]];
        self.linear.add_diagonal(stiffness);
        for axis in 0..3 {
            self.cross.0[axis] += angular_k[axis] * side;
        }
        self.angular.add_product(&angular_k, &angular);
        self.force += Vec3A::from(force) * side;
        self.torque += combine(&angular, force);
    }

    /// Add a scalar force along one direction.
    fn add_scalar(&mut self, linear: Vec3, angular: Vec3, stiffness: f32, force: f32) {
        let (l, a) = (Vec3A::from(linear), Vec3A::from(angular));
        self.force += l * force;
        self.torque += a * force;
        for axis in 0..3 {
            self.linear.0[axis] += l * linear[axis] * stiffness;
            self.angular.0[axis] += a * angular[axis] * stiffness;
            self.cross.0[axis] += a * linear[axis] * stiffness;
        }
    }
}

/// One end of a spring or a joint in the world. An end in the world has no arm.
#[derive(Clone, Copy, Debug, Default)]
struct End {
    point: Vec3,
    /// From the center of the body.
    arm: Vec3,
}

impl End {
    fn new(body: &Rigid, anchor: Vec3) -> Self {
        let arm = rotate(body.rotation, anchor);
        Self { point: arm + body.position, arm }
    }
}

/// Holds two anchors, and optionally two orientations, together.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Joint {
    pub anchors: [Vec3; 2],
    pub linear_stiffness: f32,
    pub angular_stiffness: f32,
    start_linear: Vec3,
    start_angular: Vec3,
    pub linear_penalty: Vec3,
    pub angular_penalty: Vec3,
    pub linear_lambda: Vec3,
    pub angular_lambda: Vec3,
    torque_arm: f32,
}

impl Joint {
    pub fn new(anchors: [Vec3; 2], stiffness: [f32; 2], a: Option<&Rigid>, b: &Rigid) -> Self {
        Self {
            anchors,
            linear_stiffness: stiffness[0],
            angular_stiffness: stiffness[1],
            start_linear: Vec3::ZERO,
            start_angular: Vec3::ZERO,
            linear_penalty: Vec3::ZERO,
            angular_penalty: Vec3::ZERO,
            linear_lambda: Vec3::ZERO,
            angular_lambda: Vec3::ZERO,
            torque_arm: (a.map_or(Vec3::ZERO, |a| a.size) + b.size).length_squared(),
        }
    }

    pub fn separation(&self, a: Option<&Rigid>, b: &Rigid) -> Vec3 {
        a.map_or(self.anchors[0], |a| a.to_world(self.anchors[0])) - b.to_world(self.anchors[1])
    }

    pub fn misalignment(a: Option<&Rigid>, b: &Rigid) -> Vec3 {
        rotation_between(a.map_or(Quat::IDENTITY, |a| a.rotation), b.rotation)
    }

    fn initialize(&mut self, tuning: &Tuning, a: Option<&Rigid>, b: &Rigid) {
        self.start_linear = self.separation(a, b);
        self.start_angular = Self::misalignment(a, b) * self.torque_arm;
        tuning.warm_start(&mut self.linear_lambda, &mut self.linear_penalty);
        tuning.warm_start(&mut self.angular_lambda, &mut self.angular_penalty);
        self.linear_penalty = self.linear_penalty.min(Vec3::splat(self.linear_stiffness));
        self.angular_penalty = self.angular_penalty.min(Vec3::splat(self.angular_stiffness));
    }

    /// Stabilized distance of the anchors.
    fn linear_error(&self, tuning: &Tuning, ends: &[End; 2]) -> Vec3 {
        let mut error = ends[0].point - ends[1].point;
        if self.linear_stiffness.is_infinite() {
            error -= self.start_linear * tuning.alpha;
        }
        error
    }

    /// Stabilized difference of the orientations.
    fn angular_error(&self, tuning: &Tuning, a: Option<&Rigid>, b: &Rigid) -> Vec3 {
        let mut error = Self::misalignment(a, b) * self.torque_arm;
        if self.angular_stiffness.is_infinite() {
            error -= self.start_angular * tuning.alpha;
        }
        error
    }

    fn primal(
        &self,
        tuning: &Tuning,
        a: Option<&Rigid>,
        b: &Rigid,
        ends: &[End; 2],
        on_a: bool,
        system: &mut System,
    ) {
        let side = if on_a { 1.0 } else { -1.0 };
        if self.linear_penalty.length_squared() > 0.0 {
            let force = self.linear_penalty * self.linear_error(tuning, ends) + self.linear_lambda;
            let arm = if on_a { ends[0].arm } else { -ends[1].arm };
            system.add_point(side, arm, self.linear_penalty, force);
            system.angular.add_diagonal(geometric_stiffness(arm, force));
        }
        if self.angular_penalty.length_squared() > 0.0 {
            let angular = self.angular_error(tuning, a, b);
            let force = self.angular_penalty * angular + self.angular_lambda;
            let lever = side * self.torque_arm;
            system.angular.add_diagonal(self.angular_penalty * lever * lever);
            system.torque += Vec3A::from(force * lever);
        }
    }

    fn dual(&mut self, tuning: &Tuning, a: Option<&Rigid>, b: &Rigid, ends: &[End; 2]) {
        if self.linear_penalty.length_squared() > 0.0 {
            let linear = self.linear_error(tuning, ends);
            if self.linear_stiffness.is_infinite() {
                self.linear_lambda = self.linear_penalty * linear + self.linear_lambda;
            }
            self.linear_penalty = (self.linear_penalty + linear.abs() * tuning.beta_linear)
                .min(Vec3::splat(self.linear_stiffness.min(PENALTY_MAX)));
        }
        if self.angular_penalty.length_squared() > 0.0 {
            let angular = self.angular_error(tuning, a, b);
            if self.angular_stiffness.is_infinite() {
                self.angular_lambda = self.angular_penalty * angular + self.angular_lambda;
            }
            self.angular_penalty = (self.angular_penalty + angular.abs() * tuning.beta_angular)
                .min(Vec3::splat(self.angular_stiffness.min(PENALTY_MAX)));
        }
    }
}

/// Diagonal bound of a ball joint's second-order terms: the lengths of the
/// columns of the arm's change under the force.
fn geometric_stiffness(arm: Vec3, force: Vec3) -> Vec3 {
    let along = arm * force;
    let square = |x: f32| x * x;
    let column = |c: usize| {
        let [a, b] = [[1, 2], [0, 2], [0, 1]][c];
        let part = |axis: usize| {
            square(if axis == c { along[a] + along[b] } else { arm[axis] * force[c] })
        };
        (part(0) + part(1) + part(2)).sqrt()
    };
    Vec3::new(column(0), column(1), column(2))
}

/// A spring along the line between two anchors.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spring {
    pub anchors: [Vec3; 2],
    pub rest: f32,
    pub stiffness: f32,
}

impl Spring {
    #[inline(always)]
    fn primal(&self, ends: &[End; 2], on_a: bool, system: &mut System) {
        let delta = ends[0].point - ends[1].point;
        let length = delta.length();
        if length <= 1.0e-6 {
            return;
        }
        let normal = delta / length;
        let force = self.stiffness * (length - self.rest);
        let (linear, angular) = if on_a {
            (normal, ends[0].arm.cross(normal))
        } else {
            (-normal, -ends[1].arm.cross(normal))
        };
        system.add_scalar(linear, angular, self.stiffness, force);
    }
}

/// Shear resistance and damping of a coil on a fixed base.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Mount {
    offset: Vec3,
    pub shear: f32,
    pub damping: f32,
}

impl Mount {
    pub fn new(
        anchors: [Vec3; 2],
        base: &Rigid,
        platform: &Rigid,
        shear: f32,
        damping: f32,
    ) -> Self {
        let mut offset = platform.to_world(anchors[1]) - base.to_world(anchors[0]);
        offset.z = 0.0;
        Self { offset, shear, damping }
    }

    fn primal(&self, dt: f32, anchor: Vec3, ends: &[End; 2], body: &Rigid, system: &mut System) {
        let End { point, arm } = ends[1];
        let base = ends[0].point;
        let initial = transform(body.initial.0, body.initial.1, anchor);
        let shear =
            Vec3::new(point.x - base.x - self.offset.x, point.y - base.y - self.offset.y, 0.0);
        let damping = self.damping / dt;
        let force = shear * self.shear + (point - initial) * damping;
        let side = self.shear + damping;
        system.add_point(1.0, arm, Vec3::new(side, side, damping), force);
    }
}

/// Couples the turns of two bodies about world Z.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Gear {
    pub ratio: f32,
    lambda: f32,
    penalty: f32,
    initial: f32,
    turned: [f32; 2],
    last: [f32; 2],
}

fn angle(body: &Rigid) -> f32 {
    2.0 * body.rotation.z.atan2(body.rotation.w)
}

/// IEEE remainder by a full turn.
fn wrap(angle: f32) -> f32 {
    let turn = f64::from(std::f32::consts::TAU);
    let angle = f64::from(angle);
    (angle - (angle / turn).round_ties_even() * turn) as f32
}

impl Gear {
    pub fn new(ratio: f32, a: &Rigid, b: &Rigid) -> Self {
        let last = [angle(a), angle(b)];
        Self { ratio, lambda: 0.0, penalty: 100.0, initial: 0.0, turned: [0.0; 2], last }
    }

    fn error(&self, a: &Rigid, b: &Rigid) -> f32 {
        self.turned[0]
            + wrap(angle(a) - self.last[0])
            + self.ratio * (self.turned[1] + wrap(angle(b) - self.last[1]))
    }

    fn initialize(&mut self, tuning: &Tuning, a: &Rigid, b: &Rigid) {
        for (side, body) in [a, b].into_iter().enumerate() {
            self.turned[side] += wrap(angle(body) - self.last[side]);
            self.last[side] = angle(body);
        }
        self.initial = self.error(a, b);
        self.lambda *= tuning.alpha * tuning.gamma;
        self.penalty = (self.penalty * tuning.gamma).max(100.0);
    }

    fn primal(&self, tuning: &Tuning, a: &Rigid, b: &Rigid, on_a: bool, system: &mut System) {
        let lever = if on_a { 1.0 } else { self.ratio };
        system.angular.0[2][2] += self.penalty * lever * lever;
        system.torque.z +=
            lever * (self.penalty * (self.error(a, b) - tuning.alpha * self.initial) + self.lambda);
    }

    fn dual(&mut self, tuning: &Tuning, a: &Rigid, b: &Rigid) {
        let error = self.error(a, b) - tuning.alpha * self.initial;
        self.lambda += self.penalty * error;
        self.penalty = (self.penalty + error.abs() * 1000.0).min(1.0e6);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Contact {
    feature: i32,
    pub anchors: [Vec3; 2],
    start: Vec3,
    penalty: Vec3,
    pub lambda: Vec3,
    stick: bool,
}

/// Up to eight frictional contacts of two bodies.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Manifold {
    pub contacts: Vec<Contact>,
    pub basis: Mat3,
    friction: f32,
}

impl Manifold {
    /// Find the contacts and keep the history of features that persist.
    fn initialize(&mut self, tuning: &Tuning, a: &Rigid, b: &Rigid) -> bool {
        self.friction = (a.friction * b.friction).sqrt();
        let touch = collide(a, b).unwrap_or_default();
        self.basis = touch.basis;
        let round = a.shape == Shape::Sphere || b.shape == Shape::Sphere;
        let old = std::mem::take(&mut self.contacts);
        for witness in touch.witnesses {
            let mut contact = old
                .iter()
                .find(|contact| contact.feature == witness.feature)
                .copied()
                .unwrap_or(Contact { feature: witness.feature, ..Contact::default() });
            if !contact.stick || round {
                contact.anchors = witness.anchors;
            }
            let gap = a.to_world(contact.anchors[0]) - b.to_world(contact.anchors[1]);
            contact.start = self.basis * gap + Vec3::new(COLLISION_MARGIN, 0.0, 0.0);
            tuning.warm_start(&mut contact.lambda, &mut contact.penalty);
            self.contacts.push(contact);
        }
        !self.contacts.is_empty()
    }
}

/// What the contacts of a manifold share during a step.
#[derive(Clone, Debug, Default)]
struct Touch {
    /// Of both bodies. Rows are the directions of the basis.
    linear: [Columns; 2],
    /// What the moves of the bodies add to the error.
    shifts: [Vec3A; 2],
    friction: f32,
    /// Range of its contacts in the list of spots.
    spots: [u32; 2],
}

/// Where a body went since the start of the step.
struct Moved {
    shift: Vec3A,
    turn: Vec3A,
    rotation: Quat,
}

impl Moved {
    fn new(body: &Rigid) -> Self {
        Self {
            shift: (body.position - body.initial.0).into(),
            turn: rotation_between(body.rotation, body.initial.1).into(),
            rotation: body.rotation,
        }
    }
}

/// A contact during a step.
#[derive(Clone, Debug)]
struct Spot {
    anchors: [Vec3; 2],
    penalty: Vec3A,
    lambda: Vec3A,
    stick: bool,
    // The rest changes only when one of the bodies moves.
    /// What is left to correct of the first error.
    start: Vec3A,
    /// Jacobians for turning the bodies.
    angular: [Columns; 2],
    /// What the turns of the bodies add to the error.
    turns: [Vec3A; 2],
}

impl Touch {
    /// Append the contacts of a manifold. Both sides need [`Touch::follow`] next.
    fn new(manifold: &Manifold, tuning: &Tuning, spots: &mut Vec<Spot>) -> Self {
        let basis = Columns::new(&manifold.basis);
        let [x, y, z] = basis.0;
        let first = spots.len() as u32;
        spots.extend(manifold.contacts.iter().map(|contact| Spot {
            anchors: contact.anchors,
            penalty: contact.penalty.into(),
            lambda: contact.lambda.into(),
            stick: contact.stick,
            start: Vec3A::from(contact.start) * (1.0 - tuning.alpha),
            angular: Default::default(),
            turns: Default::default(),
        }));
        Self {
            linear: [basis, Columns([-x, -y, -z])],
            shifts: Default::default(),
            friction: manifold.friction,
            spots: [first, spots.len() as u32],
        }
    }

    fn is_used(&self) -> bool {
        self.spots[0] < self.spots[1]
    }

    fn range(&self) -> std::ops::Range<usize> {
        self.spots[0] as usize..self.spots[1] as usize
    }

    /// Update one side after its body moved.
    #[inline(always)]
    fn follow(&mut self, side: usize, moved: &Moved, spots: &mut [Spot]) {
        let linear = &self.linear[side];
        self.shifts[side] = *linear * moved.shift;
        let [x, y, z] = linear.0;
        for spot in spots {
            let arm = rotate(moved.rotation, spot.anchors[side]);
            // Crosses the arm with every row.
            let angular =
                Columns([z * arm.y - y * arm.z, x * arm.z - z * arm.x, y * arm.x - x * arm.y]);
            spot.angular[side] = angular;
            spot.turns[side] = angular * moved.turn;
        }
    }

    /// Error, force and unclamped slip data of a contact.
    #[inline(always)]
    fn evaluate(&self, spot: &Spot) -> Row {
        let error = spot.start + self.shifts[0] + self.shifts[1] + spot.turns[0] + spot.turns[1];
        let mut force = Vec3::from(spot.penalty * error + spot.lambda);
        force.x = force.x.min(0.0);
        let bound = force.x.abs() * self.friction;
        let slip = (force.y * force.y + force.z * force.z).sqrt();
        let sliding = slip > bound;
        if sliding && slip > 0.0 {
            force.y *= bound / slip;
            force.z *= bound / slip;
        }
        Row { error, force, sliding }
    }

    #[inline(always)]
    fn primal(&self, spots: &[Spot], side: usize, system: &mut System) {
        let linear = self.linear[side].rows();
        for spot in spots {
            let row = self.evaluate(spot);
            let angular = spot.angular[side].rows();
            system.add_rows(&linear, &angular, spot.penalty.into(), row.force);
        }
    }

    #[inline(always)]
    fn dual(&self, tuning: &Tuning, spots: &mut [Spot]) {
        for spot in spots {
            let Row { error, force, sliding } = self.evaluate(spot);
            spot.lambda = force.into();
            let ramped = spot.penalty + error.abs() * tuning.beta_linear;
            let ramps = BVec3A::new(force.x < 0.0, !sliding, !sliding);
            spot.penalty =
                Vec3A::select(ramps, ramped.min(Vec3A::splat(PENALTY_MAX)), spot.penalty);
            if !sliding {
                let slip = (error.y * error.y + error.z * error.z).sqrt();
                spot.stick = slip < STICK_THRESHOLD;
            }
        }
    }
}

struct Row {
    error: Vec3A,
    force: Vec3,
    sliding: bool,
}

/// The rigid side of a contact with a soft surface. Spheres keep an analytic
/// offset (`radius` above zero) and boxes a material point.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SurfacePenalty {
    pub normal: Vec3,
    pub surface: Vec3,
    pub radius: f32,
    pub penalty: f32,
    pub dual: f32,
    pub initial_surface: Vec3,
    pub local_point: Vec3,
    pub tangent_dual: Vec3,
    pub prescribed_displacement: Vec3,
    pub friction: f32,
}

impl SurfacePenalty {
    pub fn friction_bound(&self) -> f32 {
        self.friction * -self.dual
    }

    fn contact_point(&self, body: &Rigid) -> Vec3 {
        body.position
            + if self.radius > 0.0 {
                -self.normal * self.radius
            } else {
                rotate(body.rotation, self.local_point)
            }
    }

    pub fn gap(&self, body: &Rigid, point: Vec3) -> f32 {
        if self.radius > 0.0 {
            (body.position - point).dot(self.normal) - self.radius
        } else {
            (self.contact_point(body) - point).dot(self.normal)
        }
    }

    pub fn plane_limit(&self, body: &Rigid) -> f32 {
        if self.radius > 0.0 {
            body.position.dot(self.normal) - self.radius
        } else {
            self.contact_point(body).dot(self.normal)
        }
    }

    pub fn rigid_displacement(&self, body: &Rigid) -> Vec3 {
        body.position - body.initial.0 + rotate(body.rotation, self.local_point)
            - rotate(body.initial.1, self.local_point)
            + self.prescribed_displacement
    }

    pub fn slip(&self, body: &Rigid, point: Vec3) -> Vec3 {
        tangent(self.rigid_displacement(body) - (point - self.initial_surface), self.normal)
    }

    fn primal(&self, body: &Rigid, system: &mut System) {
        let arm = rotate(body.rotation, self.local_point);
        let separation = self.gap(body, self.surface) + self.dual;
        if separation < 0.0 {
            let angular = if self.radius == 0.0 { arm.cross(self.normal) } else { Vec3::ZERO };
            system.add_scalar(self.normal, angular, self.penalty, self.penalty * separation);
        }
        if self.friction_bound() > 0.0 {
            let slip = self.slip(body, self.surface) + self.tangent_dual;
            let force = friction_disk(slip, self.friction_bound()) * self.penalty;
            let jacobian = skew(-arm);
            // Also bounds the sliding branch, which is softer.
            let stiffness = (Mat3::IDENTITY - Mat3::outer(self.normal, self.normal)) * self.penalty;
            let transposed = jacobian.transpose() * stiffness;
            system.linear += Columns::new(&stiffness);
            system.angular += Columns::new(&(transposed * jacobian));
            system.cross += Columns::new(&transposed);
            system.force += Vec3A::from(force);
            system.torque += Vec3A::from(arm.cross(force));
        }
    }

    fn is_finite(&self) -> bool {
        [
            self.normal,
            self.surface,
            self.initial_surface,
            self.local_point,
            self.tangent_dual,
            self.prescribed_displacement,
        ]
        .iter()
        .all(|v| v.is_finite())
            && [self.radius, self.penalty, self.dual, self.friction].iter().all(|x| x.is_finite())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ForceKind {
    Joint(Joint),
    /// The rigid side of an attachment. The world owns its multiplier.
    Attachment(Joint),
    Spring(Spring),
    MountedSpring(Spring, Mount),
    Gear(Gear),
    Manifold(Manifold),
    Surface(SurfacePenalty),
}

/// A constraint on body `b`, and on body `a` unless that is the world.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Force {
    /// Increases with every new force.
    pub id: u64,
    pub a: Option<u32>,
    pub b: u32,
    pub kind: ForceKind,
}

impl Force {
    pub fn touches(&self, body: u32) -> bool {
        self.a == Some(body) || self.b == body
    }

    /// Prepare for a step. Returns false once the force no longer acts.
    fn initialize(&mut self, tuning: &Tuning, bodies: &Bodies) -> bool {
        let (a, b) = (self.a.map(|a| bodies.get(a)), bodies.get(self.b));
        match (&mut self.kind, a) {
            (ForceKind::Joint(joint), a) => joint.initialize(tuning, a, b),
            (ForceKind::Attachment(joint), _) => {
                joint.linear_penalty = Vec3::splat(joint.linear_stiffness);
                joint.angular_penalty = Vec3::ZERO;
                joint.linear_lambda = Vec3::ZERO;
                joint.angular_lambda = Vec3::ZERO;
            }
            (ForceKind::Gear(gear), Some(a)) => gear.initialize(tuning, a, b),
            (ForceKind::Manifold(manifold), Some(a)) => return manifold.initialize(tuning, a, b),
            _ => {}
        }
        true
    }

    /// Every kind but manifolds.
    #[inline(always)]
    fn primal(
        &self,
        tuning: &Tuning,
        dt: f32,
        ends: &[End; 2],
        bodies: &Bodies,
        on_a: bool,
        system: &mut System,
    ) {
        let bodies = || (self.a.map(|a| bodies.get(a)), bodies.get(self.b));
        match &self.kind {
            ForceKind::Joint(joint) | ForceKind::Attachment(joint) => {
                let (a, b) = bodies();
                joint.primal(tuning, a, b, ends, on_a, system);
            }
            ForceKind::Spring(spring) => spring.primal(ends, on_a, system),
            ForceKind::MountedSpring(spring, mount) => {
                spring.primal(ends, on_a, system);
                if let (false, (Some(_), b)) = (on_a, bodies()) {
                    mount.primal(dt, spring.anchors[1], ends, b, system);
                }
            }
            ForceKind::Gear(gear) => {
                if let (Some(a), b) = bodies() {
                    gear.primal(tuning, a, b, on_a, system);
                }
            }
            ForceKind::Surface(surface) => surface.primal(bodies().1, system),
            ForceKind::Manifold(_) => {}
        }
    }

    fn dual(&mut self, tuning: &Tuning, ends: &[End; 2], bodies: &Bodies) {
        let (a, b) = (self.a.map(|a| bodies.get(a)), bodies.get(self.b));
        match (&mut self.kind, a) {
            (ForceKind::Joint(joint), a) => joint.dual(tuning, a, b, ends),
            (ForceKind::Gear(gear), Some(a)) => gear.dual(tuning, a, b),
            _ => {}
        }
    }

    /// Whether iterations change the force itself.
    fn has_dual(&self) -> bool {
        matches!(self.kind, ForceKind::Joint(_) | ForceKind::Gear(_) | ForceKind::Manifold(_))
    }

    /// Local anchors of the kinds whose ends are followed.
    #[inline(always)]
    fn anchors(&self) -> Option<&[Vec3; 2]> {
        match &self.kind {
            ForceKind::Joint(joint) | ForceKind::Attachment(joint) => Some(&joint.anchors),
            ForceKind::Spring(spring) | ForceKind::MountedSpring(spring, _) => {
                Some(&spring.anchors)
            }
            _ => None,
        }
    }

    pub fn is_finite(&self) -> bool {
        match &self.kind {
            ForceKind::Joint(joint) | ForceKind::Attachment(joint) => [
                joint.start_linear,
                joint.start_angular,
                joint.linear_penalty,
                joint.angular_penalty,
                joint.linear_lambda,
                joint.angular_lambda,
            ]
            .iter()
            .all(|v| v.is_finite()),
            ForceKind::Spring(_) | ForceKind::MountedSpring(..) => true,
            ForceKind::Gear(gear) => {
                [gear.lambda, gear.penalty, gear.initial, gear.turned[0], gear.turned[1]]
                    .iter()
                    .all(|x| x.is_finite())
            }
            ForceKind::Manifold(manifold) => {
                manifold.basis.is_finite()
                    && manifold.friction.is_finite()
                    && manifold.contacts.iter().all(|contact| {
                        contact.anchors.iter().all(|v| v.is_finite())
                            && contact.start.is_finite()
                            && contact.penalty.is_finite()
                            && contact.lambda.is_finite()
                    })
            }
            ForceKind::Surface(surface) => surface.is_finite(),
        }
    }

    /// Whether the constraint already holds. Kinds without a check never do,
    /// so they keep their full number of iterations.
    fn holds(&self, bodies: &Bodies, linear: f32, angular: f32) -> bool {
        let (a, b) = (self.a.map(|a| bodies.get(a)), bodies.get(self.b));
        match (&self.kind, a) {
            (ForceKind::Joint(joint), a) => {
                let within = |stiffness: f32, error: Vec3, limit: f32| {
                    stiffness.is_finite() || error.length_squared() <= limit * limit
                };
                within(joint.linear_stiffness, joint.separation(a, b), linear)
                    && within(joint.angular_stiffness, Joint::misalignment(a, b), angular)
            }
            (ForceKind::Spring(_), _) => true,
            (ForceKind::Manifold(manifold), Some(a)) => manifold.contacts.iter().all(|contact| {
                let gap = a.to_world(contact.anchors[0]) - b.to_world(contact.anchors[1]);
                (manifold.basis * gap).x + COLLISION_MARGIN >= -linear
            }),
            _ => false,
        }
    }
}

/// Body storage by slot, with the slots in creation order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Bodies {
    pub slots: Slots<Rigid>,
    pub order: Vec<u32>,
}

impl Bodies {
    pub fn get(&self, slot: u32) -> &Rigid {
        self.slots.get(slot).expect("forces refer to live bodies")
    }

    pub fn get_mut(&mut self, slot: u32) -> &mut Rigid {
        self.slots.get_mut(slot).expect("forces refer to live bodies")
    }

    /// Live bodies, newest first, which is the solver's order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Rigid)> {
        self.order.iter().rev().map(|&slot| (slot, self.get(slot)))
    }
}

/// The rigid part of one substep. Coupled domains refine it in place.
pub(crate) struct RigidStep<'a> {
    pub tuning: Tuning,
    pub dt: f32,
    pub bodies: &'a mut Bodies,
    pub forces: &'a mut Vec<Force>,
    /// Active dynamic bodies in solver order, with their forces.
    incidence: Vec<(u32, Inertia, [u32; 2])>,
    /// Forces on the bodies: the index and which end the body is.
    links: Vec<(u32, u32)>,
    /// Whether each force takes part.
    active: Vec<bool>,
    /// The active forces that iterations change.
    duals: Vec<u32>,
    /// For every force that is not a manifold.
    ends: Vec<[End; 2]>,
    /// For every force. Those of other kinds than manifolds are empty.
    touches: Vec<Touch>,
    spots: Vec<Spot>,
    correction: [f32; 2],
}

impl<'a> RigidStep<'a> {
    /// Refresh the forces, drop the ones that ended and predict all bodies.
    /// `awake` tells which slots take part.
    pub fn begin(
        tuning: Tuning,
        dt: f32,
        bodies: &'a mut Bodies,
        forces: &'a mut Vec<Force>,
        awake: &dyn Fn(u32) -> bool,
    ) -> Result<Self, Fault> {
        forces.retain_mut(|force| {
            !force_active(force, bodies, awake) || force.initialize(&tuning, bodies)
        });
        for index in 0..bodies.order.len() {
            let slot = bodies.order[index];
            let body = bodies.get_mut(slot);
            if body.mass > 0.0 && !awake(slot) {
                body.rest();
            } else {
                body.predict(&tuning, dt)?;
            }
        }
        let mut step = Self {
            tuning,
            dt,
            bodies,
            forces,
            incidence: Vec::new(),
            links: Vec::new(),
            active: Vec::new(),
            duals: Vec::new(),
            ends: Vec::new(),
            touches: Vec::new(),
            spots: Vec::new(),
            correction: [0.0; 2],
        };
        step.refresh(awake);
        Ok(step)
    }

    /// Rebuild the incidence lists after the forces changed.
    pub fn refresh(&mut self, awake: &dyn Fn(u32) -> bool) {
        self.active =
            self.forces.iter().map(|force| force_active(force, self.bodies, awake)).collect();
        // Where the links of each slot start, then where they end.
        let mut ends = vec![0u32; self.bodies.slots.len() + 1];
        let count = self.forces.len() as u32;
        let active =
            || (0..count).zip(&*self.forces).zip(&self.active).filter(|(_, active)| **active);
        for ((_, force), _) in active() {
            for slot in [Some(force.b), force.a].into_iter().flatten() {
                ends[slot as usize + 1] += 1;
            }
        }
        for slot in 1..ends.len() {
            ends[slot] += ends[slot - 1];
        }
        let starts = ends.clone();
        self.links.clear();
        self.links.resize(ends[self.bodies.slots.len()] as usize, (0, 0));
        for ((index, force), _) in active().rev() {
            for (slot, side) in [(Some(force.b), 1), (force.a, 0)] {
                let Some(slot) = slot else { continue };
                let end = &mut ends[slot as usize];
                self.links[*end as usize] = (index, side);
                *end += 1;
            }
        }
        self.incidence = self
            .bodies
            .iter()
            .filter(|(slot, body)| body.mass > 0.0 && awake(*slot))
            .map(|(slot, body)| {
                let links = [starts[slot as usize], ends[slot as usize]];
                (slot, Inertia::new(body, self.dt), links)
            })
            .collect();
        let duals = active().filter(|((_, force), _)| force.has_dual());
        self.duals = duals.map(|((index, _), _)| index).collect();
        self.ends.clear();
        self.ends.extend(self.forces.iter().map(|force| {
            let Some(anchors) = force.anchors() else { return Default::default() };
            let end = |slot: Option<u32>, anchor| {
                slot.map_or(End { point: anchor, arm: Vec3::ZERO }, |slot| {
                    End::new(self.bodies.get(slot), anchor)
                })
            };
            [end(force.a, anchors[0]), end(Some(force.b), anchors[1])]
        }));
        self.spots.clear();
        self.touches.clear();
        for (force, active) in self.forces.iter().zip(&self.active) {
            let touch = match (&force.kind, force.a) {
                (ForceKind::Manifold(manifold), Some(a)) if *active => {
                    let mut touch = Touch::new(manifold, &self.tuning, &mut self.spots);
                    let spots = &mut self.spots[touch.range()];
                    for (side, slot) in [a, force.b].into_iter().enumerate() {
                        let moved = Moved::new(self.bodies.get(slot));
                        touch.follow(side, &moved, spots);
                    }
                    touch
                }
                _ => Touch::default(),
            };
            self.touches.push(touch);
        }
    }

    /// The forces may change between iterations, but only surfaces and the first
    /// anchors of attachments.
    pub fn iterate(&mut self) {
        self.correction = [0.0; 2];
        for (slot, inertia, links) in &self.incidence {
            let links = &self.links[links[0] as usize..links[1] as usize];
            let mut system = System::new(self.bodies.get(*slot), inertia);
            for &(index, side) in links {
                let (index, side) = (index as usize, side as usize);
                let touch = &self.touches[index];
                if touch.is_used() {
                    touch.primal(&self.spots[touch.range()], side, &mut system);
                } else {
                    let force = &self.forces[index];
                    let ends = &mut self.ends[index];
                    if let ForceKind::Attachment(joint) = &force.kind {
                        ends[0].point = joint.anchors[0];
                    }
                    force.primal(&self.tuning, self.dt, ends, self.bodies, side == 0, &mut system);
                }
            }
            let System { linear, angular, cross, force, torque } = system;
            let [shift, turn] = solve6(&linear, &angular, &cross, [-force, -torque]);
            let body = self.bodies.get_mut(*slot);
            body.position += shift;
            if turn.length_squared() > 0.0 {
                body.rotation = turned(body.rotation, turn);
            }
            let moved = Moved::new(body);
            for &(index, side) in links {
                let (index, side) = (index as usize, side as usize);
                let touch = &mut self.touches[index];
                if touch.is_used() {
                    touch.follow(side, &moved, &mut self.spots[touch.range()]);
                } else if let Some(anchors) = self.forces[index].anchors() {
                    self.ends[index][side] = End::new(body, anchors[side]);
                }
            }
            let [linear, angular] = &mut self.correction;
            *linear = linear.max(shift.length());
            *angular = angular.max(turn.length());
        }
        for &index in &self.duals {
            let index = index as usize;
            let touch = &self.touches[index];
            if touch.is_used() {
                touch.dual(&self.tuning, &mut self.spots[touch.range()]);
            } else {
                self.forces[index].dual(&self.tuning, &self.ends[index], self.bodies);
            }
        }
    }

    pub fn converged(&self, linear: f32, angular: f32) -> bool {
        self.correction[0] <= linear
            && self.correction[1] <= angular
            && self
                .forces
                .iter()
                .zip(&self.active)
                .all(|(force, active)| !active || force.holds(self.bodies, linear, angular))
    }

    pub fn finish(self) {
        for (force, touch) in self.forces.iter_mut().zip(&self.touches) {
            if let ForceKind::Manifold(manifold) = &mut force.kind {
                for (contact, spot) in manifold.contacts.iter_mut().zip(&self.spots[touch.range()])
                {
                    contact.penalty = spot.penalty.into();
                    contact.lambda = spot.lambda.into();
                    contact.stick = spot.stick;
                }
            }
        }
        for (slot, ..) in &self.incidence {
            self.bodies.get_mut(*slot).finish(&self.tuning, self.dt);
        }
    }

    pub fn force(&self, id: u64) -> &Force {
        &self.forces[find_force(self.forces, id).expect("the force is live")]
    }

    pub fn force_mut(&mut self, id: u64) -> &mut Force {
        let index = find_force(self.forces, id).expect("the force is live");
        &mut self.forces[index]
    }
}

pub(crate) fn find_force(forces: &[Force], id: u64) -> Option<usize> {
    forces.binary_search_by_key(&id, |force| force.id).ok()
}

/// A force takes part when it acts on an awake dynamic body.
fn force_active(force: &Force, bodies: &Bodies, awake: &dyn Fn(u32) -> bool) -> bool {
    [force.a, Some(force.b)]
        .into_iter()
        .flatten()
        .any(|slot| bodies.get(slot).mass > 0.0 && awake(slot))
}
