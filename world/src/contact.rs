//! Contacts between two colliders: finding them, and pushing the bodies apart.
//!
//! The contacts are solved with the soft constraints and substeps that Erin
//! Catto describes in "Solver2D" (<https://box2d.org/posts/2024/02/solver2d/>).
//! Four manifolds are solved at once, one per lane.

use crate::seams::Seams;
use crate::{
    Pose, Vec3,
    body::{BodyHandle, ColliderHandle, ColliderState, RigidBody},
    near,
    solver::{Motion, Resist, SimBody, Softness, StepSettings},
    threads::Shared,
};
use parry3d::{
    math::Real,
    query::{
        ContactManifold, ContactManifoldsWorkspace, DefaultQueryDispatcher,
        PersistentQueryDispatcher, TrackedContact,
    },
    shape::{PackedFeatureId, Shape},
};
use wide::f32x4;

/// Lanes of a block.
pub(crate) const LANES: usize = 4;
/// Points that keep two flat faces from rocking.
pub(crate) const POINTS: usize = 4;

/// What a contact point remembers from step to step.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Memory {
    pub push: f32,
    /// The friction impulse, in the world's frame.
    pub drag: Vec3,
    /// The push of all substeps together, in N·s.
    pub total: f32,
}

pub(crate) type Manifold = ContactManifold<Kept, Memory>;

/// The points of a manifold that the solver uses, and what they all share.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Kept {
    /// From the first body to the second, in the world's frame.
    pub normal: Vec3,
    pub count: u8,
    pub points: [u8; POINTS],
}

/// Two colliders whose boxes overlap.
pub(crate) struct Contact {
    pub colliders: [u32; 2],
    pub bodies: [u32; 2],
    pub names: [ColliderHandle; 2],
    pub body_names: [BodyHandle; 2],
    pub friction: f32,
    pub restitution: f32,
    pub sensor: bool,
    pub events: bool,
    pub touching: bool,
    /// Whether an event told of the touch.
    pub reported: bool,
    pub manifolds: Vec<Manifold>,
    workspace: Option<ContactManifoldsWorkspace>,
}

impl Contact {
    pub fn new(
        names: [ColliderHandle; 2],
        body_names: [BodyHandle; 2],
        a: &ColliderState,
        b: &ColliderState,
    ) -> Self {
        Self {
            colliders: names.map(|name| name.slot),
            names,
            body_names,
            bodies: [a.body, b.body],
            friction: (a.desc.friction * b.desc.friction).sqrt(),
            restitution: a.desc.restitution.max(b.desc.restitution),
            sensor: a.desc.sensor || b.desc.sensor,
            events: a.desc.events || b.desc.events,
            touching: false,
            reported: false,
            manifolds: Vec::new(),
            workspace: None,
        }
    }

    /// Find where the colliders touch, or are about to. `closing` is how much
    /// closer they can come within the step.
    pub fn update(
        &mut self,
        a: &ColliderState,
        b: &ColliderState,
        reach: f32,
        slop: f32,
        closing: f32,
    ) {
        let relative = a.pose.inv_mul(&b.pose);
        let (first, second) = (&*a.desc.shape.0, &*b.desc.shape.0);
        let dispatcher = DefaultQueryDispatcher;
        if self.sensor {
            self.touching = near::overlap([&a.pose, &b.pose], [first, second]);
            return;
        }
        // Points that are kept from the last step turn along with a rolling
        // shape, ahead of where it touches, and would push it on for ever.
        let round = [is_round(first), is_round(second)];
        if round != [false; 2] {
            self.manifolds.iter_mut().for_each(Manifold::mark_shapes_deformed);
        }
        let laid = lay(&mut self.manifolds, &relative, first, second);
        if !laid {
            let found = dispatcher.contact_manifolds(
                &relative,
                first,
                second,
                reach,
                &mut self.manifolds,
                &mut self.workspace,
            );
            if found.is_err() {
                self.manifolds.clear();
            }
        }
        // So do balls on meshes, where they touch the next triangle early.
        let meshes = [&a.desc.shape.1, &b.desc.shape.1].map(Option::as_deref);
        let on_mesh = meshes.iter().any(Option::is_some)
            && (first.as_ball().is_some() || second.as_ball().is_some());
        if !laid && (on_mesh || round != [false; 2]) {
            for manifold in &mut self.manifolds {
                if on_mesh || round[0] != round[1] {
                    straighten(manifold, &relative, [first, second], meshes);
                }
                measure(manifold, &relative);
            }
        }
        self.touching = false;
        let boxes = first.as_cuboid().is_some() && second.as_cuboid().is_some();
        for manifold in &mut self.manifolds {
            let frame = manifold.subshape_pos1().map_or(a.pose, |part| a.pose * *part);
            manifold.data = keep(manifold, reach, 2.0 * slop);
            // Meshes push only along the directions that belong to a triangle.
            let turn = relative.rotation;
            let (n1, n2) = (manifold.local_n1, manifold.local_n2);
            let deepest = manifold.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist));
            let (p1, p2) = deepest.map_or_else(Default::default, |at| (at.local_p1, at.local_p2));

            if let Some(seams) = &a.desc.shape.1 {
                match seams.push_along(manifold.subshape1, p1, n1) {
                    Some(out) => {
                        (manifold.local_n1, manifold.local_n2) = (out, turn.inverse() * -out)
                    }
                    None => manifold.data.count = 0,
                }
            } else if let Some(seams) = &b.desc.shape.1 {
                match seams.push_along(manifold.subshape2, p2, n2) {
                    Some(out) => (manifold.local_n1, manifold.local_n2) = (turn * -out, out),
                    None => manifold.data.count = 0,
                }
            }
            // Edges of boxes that lie side by side diagonally would only
            // keep the solver busy.
            let on_face = |normal: Vec3| normal.abs().max_element() > 0.999;
            if boxes && !on_face(manifold.local_n1) && !on_face(manifold.local_n2) {
                let gap =
                    manifold.points.iter().map(|point| point.dist).fold(Real::INFINITY, Real::min);
                if gap > closing {
                    manifold.data.count = 0;
                }
            }
            manifold.data.normal = frame.rotation * manifold.local_n1;
            let kept = &manifold.data.points[..manifold.data.count as usize];
            self.touching |= kept.iter().any(|&at| manifold.points[at as usize].dist <= slop);
        }
    }

    /// Whether they touched in the last step, be it from its start or not.
    pub fn touches(&self) -> bool {
        let points = |manifold: &Manifold| {
            let kept = &manifold.data.points[..manifold.data.count as usize];
            kept.iter().any(|&at| manifold.points[at as usize].data.total > 0.0)
        };
        self.touching || !self.sensor && self.manifolds.iter().any(points)
    }

    /// The push at every point that carries some, with its place in the world.
    pub fn loads(&self, pose: Pose) -> impl Iterator<Item = (Vec3, Vec3, f32)> + '_ {
        self.manifolds.iter().flat_map(move |manifold| {
            let frame = manifold.subshape_pos1().map_or(pose, |part| pose * *part);
            manifold.data.points[..manifold.data.count as usize].iter().map(move |&at| {
                let point = &manifold.points[at as usize];
                (frame * point.local_p1, manifold.data.normal, point.data.total)
            })
        })
    }
}

/// Choose the points that hold two faces apart best: the deepest, and those
/// that span the largest area with it. Points within `merge` of each other
/// count as one.
fn keep(manifold: &Manifold, reach: f32, merge: f32) -> Kept {
    let mut kept = Kept::default();
    let count = manifold.points.len().min(256);
    let place = |at: usize| manifold.points[at].local_p1;
    let known = |kept: &Kept, at: usize| {
        let same = |&other: &u8| place(other as usize).distance_squared(place(at)) < merge * merge;
        kept.points[..kept.count as usize].iter().any(same)
    };
    let near = |at: usize| manifold.points[at].dist <= reach;
    if count <= POINTS {
        for at in 0..count {
            if near(at) && !known(&kept, at) {
                kept.points[kept.count as usize] = at as u8;
                kept.count += 1;
            }
        }
        return kept;
    }
    // Points that already push win ties, so that a face at rest keeps its feet.
    let favor = |at: usize| if manifold.points[at].data.push > 0.0 { 1.05 } else { 1.0 };
    let mut take = |score: &dyn Fn(usize) -> Real, least: Real| {
        let mut best = (least, None);
        for at in (0..count).filter(|&at| near(at)) {
            let score = score(at);
            if score > best.0 {
                best = (score, Some(at));
            }
        }
        let at = best.1?;
        kept.points[kept.count as usize] = at as u8;
        kept.count += 1;
        Some(place(at))
    };
    let normal = manifold.local_n1;
    'found: {
        let Some(a) = take(&|at| -manifold.points[at].dist * favor(at), Real::NEG_INFINITY) else {
            break 'found;
        };
        let Some(b) = take(&|at| place(at).distance_squared(a) * favor(at), merge * merge) else {
            break 'found;
        };
        let side = |at: usize, a: Vec3, b: Vec3| (b - a).cross(place(at) - a).dot(normal);
        let Some(c) = take(&|at| side(at, a, b).abs() * favor(at), merge * a.distance(b)) else {
            break 'found;
        };
        // Outside of the triangle, as far from an edge as possible.
        let turn = (b - a).cross(c - a).dot(normal).signum();
        let edges = [(a, b), (b, c), (c, a)];
        let outside =
            |at: usize| edges.iter().map(|&(a, b)| -turn * side(at, a, b)).fold(0.0, Real::max);
        take(&|at| outside(at) * favor(at), merge * a.distance(b));
    }
    kept
}

/// A vector per lane.
#[derive(Clone, Copy)]
struct Wide {
    x: f32x4,
    y: f32x4,
    z: f32x4,
}

impl Wide {
    const ZERO: Self = Self { x: f32x4::ZERO, y: f32x4::ZERO, z: f32x4::ZERO };

    fn load(lanes: [Vec3; LANES]) -> Self {
        let pick = |axis: usize| {
            f32x4::from([lanes[0][axis], lanes[1][axis], lanes[2][axis], lanes[3][axis]])
        };
        Self { x: pick(0), y: pick(1), z: pick(2) }
    }

    fn lane(self, lane: usize) -> Vec3 {
        Vec3::new(self.x.as_array()[lane], self.y.as_array()[lane], self.z.as_array()[lane])
    }

    #[inline(always)]
    fn dot(self, other: Self) -> f32x4 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline(always)]
    fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    #[inline(always)]
    fn scale(self, factor: f32x4) -> Self {
        Self { x: self.x * factor, y: self.y * factor, z: self.z * factor }
    }

    #[inline(always)]
    fn times(self, other: Self) -> Self {
        Self { x: self.x * other.x, y: self.y * other.y, z: self.z * other.z }
    }
}

impl std::ops::Add for Wide {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self { x: self.x + other.x, y: self.y + other.y, z: self.z + other.z }
    }
}

impl std::ops::Sub for Wide {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self { x: self.x - other.x, y: self.y - other.y, z: self.z - other.z }
    }
}

/// A symmetric matrix per lane.
#[derive(Clone, Copy)]
struct WideMatrix {
    diagonal: Wide,
    /// The yz, xz and xy elements.
    rest: Wide,
}

impl WideMatrix {
    #[inline(always)]
    fn times(&self, v: Wide) -> Wide {
        Wide {
            x: self.diagonal.x * v.x + self.rest.z * v.y + self.rest.y * v.z,
            y: self.rest.z * v.x + self.diagonal.y * v.y + self.rest.x * v.z,
            z: self.rest.y * v.x + self.rest.x * v.y + self.diagonal.z * v.z,
        }
    }
}

#[derive(Clone, Copy)]
struct Point {
    arms: [Wide; 2],
    /// The gap at the start of the step.
    gap: f32x4,
    normal_mass: f32x4,
    /// Inverse of the 2×2 matrix of the two sliding directions.
    slide_mass: [f32x4; 3],
    /// The mass that is felt along the direction that moves most easily.
    least_mass: f32x4,
    push: f32x4,
    drag: [f32x4; 2],
    total: f32x4,
    /// Speed along the normal before the step.
    approach: f32x4,
}

#[cfg(test)]
thread_local! {
    /// From which gap on contacts count as open. Tests move it a little to
    /// see what rounding can do to a contact that is just closed.
    pub(crate) static EDGE: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// Up to four manifolds of a color.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    /// Solver indices of the bodies, and which of them the block may move.
    bodies: [[u32; LANES]; 2],
    free: [[bool; LANES]; 2],
    inverse_mass: [Wide; 2],
    inverse_inertia: [WideMatrix; 2],
    /// Zero for balls, whose contact stays put while they roll.
    turns: [f32x4; 2],
    /// The axis about which a round shape rolls in the same way, or zero.
    around: [Wide; 2],
    /// Whether any lane has such an axis.
    round: [bool; 2],
    normal: Wide,
    slide: [Wide; 2],
    friction: f32x4,
    restitution: f32x4,
    rate: f32x4,
    mass_scale: f32x4,
    impulse_scale: f32x4,
    count: usize,
    points: [Point; POINTS],
}

/// A manifold for the solver.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub contact: u32,
    pub manifold: u32,
}

/// The velocity and movement of four bodies.
struct Bodies {
    velocity: Wide,
    spin: Wide,
    shift: Wide,
    turn: [f32x4; 4],
}

impl Block {
    pub fn empty() -> Self {
        let zero = f32x4::ZERO;
        let matrix = WideMatrix { diagonal: Wide::ZERO, rest: Wide::ZERO };
        let point = Point {
            arms: [Wide::ZERO; 2],
            gap: zero,
            normal_mass: zero,
            slide_mass: [zero; 3],
            least_mass: zero,
            push: zero,
            drag: [zero; 2],
            total: zero,
            approach: zero,
        };
        Self {
            bodies: [[0; LANES]; 2],
            free: [[false; LANES]; 2],
            inverse_mass: [Wide::ZERO; 2],
            inverse_inertia: [matrix; 2],
            turns: [zero; 2],
            around: [Wide::ZERO; 2],
            round: [false; 2],
            normal: Wide::ZERO,
            slide: [Wide::ZERO; 2],
            friction: zero,
            restitution: zero,
            rate: zero,
            mass_scale: zero,
            impulse_scale: zero,
            count: 0,
            points: [point; POINTS],
        }
    }

    /// Gather manifolds that share no movable body.
    pub fn prepare(
        rows: &[Row],
        contacts: &[Option<Contact>],
        colliders: impl Fn(u32) -> (Pose, Rolls),
        index: &[u32],
        bodies: &[SimBody],
        settings: &StepSettings,
    ) -> Self {
        let mut block = Self::empty();
        #[derive(Clone, Copy, Default)]
        struct Lane {
            normal: Vec3,
            slide: [Vec3; 2],
            inverse_mass: [Vec3; 2],
            diagonal: [Vec3; 2],
            rest: [Vec3; 2],
            turns: [f32; 2],
            around: [Vec3; 2],
            friction: f32,
            restitution: f32,
            soft: Softness,
            points: [LanePoint; POINTS],
        }
        #[derive(Clone, Copy, Default)]
        struct LanePoint {
            arms: [Vec3; 2],
            gap: f32,
            normal_mass: f32,
            slide_mass: [f32; 3],
            least_mass: f32,
            push: f32,
            drag: [f32; 2],
            approach: f32,
        }
        let mut lanes = [Lane::default(); LANES];
        for (at, row) in rows.iter().enumerate() {
            let contact = contacts[row.contact as usize].as_ref().expect("the contact is in use");
            let manifold = &contact.manifolds[row.manifold as usize];
            let lane = &mut lanes[at];
            let [(pose_a, rolls_a), (pose_b, rolls_b)] = contact.colliders.map(&colliders);
            let frame_a = manifold.subshape_pos1().map_or(pose_a, |part| pose_a * *part);
            let frame_b = manifold.subshape_pos2().map_or(pose_b, |part| pose_b * *part);
            let slots = contact.bodies.map(|body| index[body as usize]);
            let sims = slots.map(|slot| &bodies[slot as usize]);
            for side in 0..2 {
                block.bodies[side][at] = slots[side];
                block.free[side][at] = sims[side].is_free();
                lane.inverse_mass[side] = sims[side].inverse_mass;
                let inertia = &sims[side].world_inverse_inertia;
                lane.diagonal[side] =
                    Vec3::new(inertia.x_axis.x, inertia.y_axis.y, inertia.z_axis.z);
                lane.rest[side] = Vec3::new(inertia.y_axis.z, inertia.x_axis.z, inertia.x_axis.y);
            }
            for (side, rolls) in [rolls_a, rolls_b].into_iter().enumerate() {
                lane.turns[side] = if matches!(rolls, Rolls::Freely) { 0.0 } else { 1.0 };
                if let Rolls::Around(axis) = rolls {
                    lane.around[side] = axis;
                    block.round[side] = true;
                }
            }
            lane.friction = contact.friction;
            lane.restitution = contact.restitution;
            let both = block.free[0][at] && block.free[1][at];
            lane.soft = if both { settings.contact } else { settings.fixed_contact };
            let normal = manifold.data.normal;
            lane.normal = normal;
            lane.slide[0] = normal.any_orthonormal_vector();
            lane.slide[1] = normal.cross(lane.slide[0]);
            let count = manifold.data.count as usize;
            block.count = block.count.max(count);
            for (point, &kept) in lane.points.iter_mut().zip(&manifold.data.points[..count]) {
                let found = &manifold.points[kept as usize];
                let place = 0.5 * (frame_a * found.local_p1 + frame_b * found.local_p2);
                point.arms = [place - sims[0].center, place - sims[1].center];
                point.gap = found.dist;
                let response = |along: Vec3, against: Vec3| -> f32 {
                    (0..2)
                        .map(|side| {
                            let [turn, answer] =
                                [along, against].map(|axis| point.arms[side].cross(axis));
                            (sims[side].inverse_mass * along).dot(against)
                                + (sims[side].world_inverse_inertia * turn).dot(answer)
                        })
                        .sum()
                };
                let invert = |value: f32| if value > 0.0 { value.recip() } else { 0.0 };
                point.normal_mass = invert(response(normal, normal));
                let [u, v] = lane.slide;
                let (uu, uv, vv) = (response(u, u), response(u, v), response(v, v));
                let inverse = invert(uu * vv - uv * uv);
                point.slide_mass = [vv * inverse, -uv * inverse, uu * inverse];
                let half = 0.5 * (uu - vv);
                point.least_mass = invert(0.5 * (uu + vv) + (half * half + uv * uv).sqrt());
                point.push = found.data.push * settings.carry;
                point.drag = lane.slide.map(|slide| slide.dot(found.data.drag) * settings.carry);
                let speed =
                    |side: usize| sims[side].velocity + sims[side].spin.cross(point.arms[side]);
                point.approach = (speed(1) - speed(0)).dot(normal);
            }
        }
        let vectors =
            |pick: &dyn Fn(&Lane) -> Vec3| Wide::load(std::array::from_fn(|at| pick(&lanes[at])));
        let numbers =
            |pick: &dyn Fn(&Lane) -> f32| f32x4::from(std::array::from_fn(|at| pick(&lanes[at])));
        for side in 0..2 {
            block.inverse_mass[side] = vectors(&|lane| lane.inverse_mass[side]);
            block.inverse_inertia[side].diagonal = vectors(&|lane| lane.diagonal[side]);
            block.inverse_inertia[side].rest = vectors(&|lane| lane.rest[side]);
            block.turns[side] = numbers(&|lane| lane.turns[side]);
            block.around[side] = vectors(&|lane| lane.around[side]);
            block.slide[side] = vectors(&|lane| lane.slide[side]);
        }
        block.normal = vectors(&|lane| lane.normal);
        block.friction = numbers(&|lane| lane.friction);
        block.restitution = numbers(&|lane| lane.restitution);
        block.rate = numbers(&|lane| lane.soft.rate);
        block.mass_scale = numbers(&|lane| lane.soft.mass);
        block.impulse_scale = numbers(&|lane| lane.soft.impulse);
        for (at, point) in block.points[..block.count].iter_mut().enumerate() {
            point.arms = [0, 1].map(|side| vectors(&|lane| lane.points[at].arms[side]));
            point.gap = numbers(&|lane| lane.points[at].gap);
            point.normal_mass = numbers(&|lane| lane.points[at].normal_mass);
            point.slide_mass =
                [0, 1, 2].map(|term| numbers(&|lane| lane.points[at].slide_mass[term]));
            point.least_mass = numbers(&|lane| lane.points[at].least_mass);
            point.push = numbers(&|lane| lane.points[at].push);
            point.drag = [0, 1].map(|axis| numbers(&|lane| lane.points[at].drag[axis]));
            point.approach = numbers(&|lane| lane.points[at].approach);
        }
        block
    }

    /// One manifold, in the form that the GPU takes.
    #[cfg(all(test, feature = "gpu"))]
    pub fn row(&self, lane: usize) -> crate::gpu::Row {
        let number = |value: f32x4| value.as_array()[lane];
        let points = self.points.map(|point| crate::gpu::Point {
            arm_a: point.arms[0].lane(lane).to_array(),
            gap: number(point.gap),
            arm_b: point.arms[1].lane(lane).to_array(),
            approach: number(point.approach),
            drag: point.drag.map(number),
            push: number(point.push),
            total: number(point.total),
        });
        let used = |point: &&Point| number(point.normal_mass) > 0.0;
        let [a, b] = self.bodies.map(|side| side[lane]);
        let turns = [0, 1].map(|side| u32::from(number(self.turns[side]) != 0.0) << side);
        crate::gpu::Row {
            a,
            b,
            count: self.points[..self.count].iter().take_while(used).count() as u32,
            turns: turns[0] | turns[1],
            normal: self.normal.lane(lane).to_array(),
            friction: number(self.friction),
            around_a: self.around[0].lane(lane).to_array(),
            restitution: number(self.restitution),
            around_b: self.around[1].lane(lane).to_array(),
            both: u32::from(self.free[0][lane] && self.free[1][lane]),
            points,
        }
    }

    /// Take the inertia of bodies that turned within the step.
    ///
    /// # Safety
    /// No other thread may write the inertias or use this block meanwhile.
    pub unsafe fn refresh(&mut self, resists: &Shared<Resist>) {
        let mut any = false;
        for side in 0..2 {
            let found = self.bodies[side].map(|body| unsafe { *resists.at(body as usize) });
            if found.iter().any(|resist| resist.changed) {
                any = true;
                let vectors = |pick: fn(&parry3d::math::Mat3) -> Vec3| {
                    Wide::load(found.map(|resist| pick(&resist.inverse_inertia)))
                };
                self.inverse_inertia[side].diagonal =
                    vectors(|m| Vec3::new(m.x_axis.x, m.y_axis.y, m.z_axis.z));
                self.inverse_inertia[side].rest =
                    vectors(|m| Vec3::new(m.y_axis.z, m.x_axis.z, m.x_axis.y));
            }
        }
        if !any {
            return;
        }
        let zero = f32x4::ZERO;
        for at in 0..self.count {
            let point = self.points[at];
            // Lanes with fewer points than others have none here.
            let used = point.normal_mass.simd_gt(zero);
            let invert =
                |value: f32x4| (used & value.simd_gt(zero)).select(f32x4::ONE / value, zero);
            let response = |along: Wide, against: Wide| {
                let side = |side: usize| {
                    let [turn, answer] = [along, against].map(|axis| point.arms[side].cross(axis));
                    self.inverse_mass[side].times(along).dot(against)
                        + self.inverse_inertia[side].times(turn).dot(answer)
                };
                side(0) + side(1)
            };
            let [u, v] = self.slide;
            let (uu, uv, vv) = (response(u, u), response(u, v), response(v, v));
            let inverse = invert(uu * vv - uv * uv);
            let half = f32x4::splat(0.5) * (uu - vv);
            let normal_mass = invert(response(self.normal, self.normal));
            let point = &mut self.points[at];
            point.normal_mass = normal_mass;
            point.slide_mass = [vv * inverse, -uv * inverse, uu * inverse];
            point.least_mass =
                invert(f32x4::splat(0.5) * (uu + vv) + (half * half + uv * uv).sqrt());
        }
    }

    /// # Safety
    /// No other thread may write the bodies of this block meanwhile.
    #[inline(always)]
    unsafe fn gather(&self, motions: &Shared<Motion>, side: usize) -> Bodies {
        let bodies = self.bodies[side].map(|body| unsafe { *motions.at(body as usize) });
        let turn = |pick: fn(&Motion) -> [f32; 4]| {
            f32x4::transpose(std::array::from_fn(|at| f32x4::from(pick(&bodies[at]))))
        };
        let vector = |rows: [f32x4; 4]| Wide { x: rows[0], y: rows[1], z: rows[2] };
        Bodies {
            velocity: vector(turn(|motion| motion.velocity)),
            spin: vector(turn(|motion| motion.spin)),
            shift: vector(turn(|motion| motion.shift)),
            turn: turn(|motion| motion.turn),
        }
    }

    /// # Safety
    /// No other thread may use the movable bodies of this block meanwhile.
    #[inline(always)]
    unsafe fn scatter(&self, motions: &Shared<Motion>, side: usize, bodies: &Bodies) {
        let rows =
            |v: Wide| f32x4::transpose([v.x, v.y, v.z, f32x4::ZERO]).map(|row| row.to_array());
        let (velocity, spin) = (rows(bodies.velocity), rows(bodies.spin));
        for lane in 0..LANES {
            if self.free[side][lane] {
                let motion = unsafe { motions.at(self.bodies[side][lane] as usize) };
                motion.velocity = velocity[lane];
                motion.spin = spin[lane];
            }
        }
    }

    #[inline(always)]
    fn push(&self, bodies: &mut [Bodies; 2], point: &Point, impulse: Wide) {
        let [a, b] = bodies;
        a.velocity = a.velocity - self.inverse_mass[0].times(impulse);
        a.spin = a.spin - self.inverse_inertia[0].times(point.arms[0].cross(impulse));
        b.velocity = b.velocity + self.inverse_mass[1].times(impulse);
        b.spin = b.spin + self.inverse_inertia[1].times(point.arms[1].cross(impulse));
    }

    #[inline(always)]
    fn speed(bodies: &[Bodies; 2], point: &Point) -> Wide {
        let [a, b] = bodies;
        b.velocity + b.spin.cross(point.arms[1]) - a.velocity - a.spin.cross(point.arms[0])
    }

    /// How bodies turned within the step, without the rolling of round ones.
    #[inline(always)]
    fn swing(&self, bodies: &Bodies, side: usize) -> [f32x4; 4] {
        if !self.round[side] {
            return bodies.turn;
        }
        let [x, y, z, w] = bodies.turn;
        let axis = Wide { x, y, z };
        let along = axis.dot(self.around[side]);
        let size = (along * along + w * w).sqrt();
        let one = size.simd_gt(f32x4::splat(1.0e-6));
        let size = one.select(size, f32x4::ONE);
        let (sine, cosine) =
            (one.select(along / size, f32x4::ZERO), one.select(w / size, f32x4::ONE));
        let roll = self.around[side].scale(sine);
        let rest = axis.scale(cosine) - roll.scale(w) - axis.cross(roll);
        [rest.x, rest.y, rest.z, w * cosine + axis.dot(roll)]
    }

    /// Start from the impulses of the last substep.
    ///
    /// # Safety
    /// No other thread may use the movable bodies of this block meanwhile.
    pub unsafe fn warm_start(&self, motions: &Shared<Motion>) {
        let mut bodies = unsafe { [self.gather(motions, 0), self.gather(motions, 1)] };
        for point in &self.points[..self.count] {
            let impulse = self.normal.scale(point.push)
                + self.slide[0].scale(point.drag[0])
                + self.slide[1].scale(point.drag[1]);
            self.push(&mut bodies, point, impulse);
        }
        for (side, bodies) in bodies.iter().enumerate() {
            unsafe { self.scatter(motions, side, bodies) };
        }
    }

    /// Remove approach and sliding. With `bias` the bodies are also pushed
    /// out of each other; without it, the speed of that push is taken back.
    ///
    /// # Safety
    /// No other thread may use the movable bodies of this block meanwhile.
    pub unsafe fn solve(&mut self, motions: &Shared<Motion>, settings: &StepSettings, bias: bool) {
        let mut bodies = unsafe { [self.gather(motions, 0), self.gather(motions, 1)] };
        let zero = f32x4::ZERO;
        let one = f32x4::ONE;
        let per_substep = f32x4::splat(settings.substep.recip());
        let fastest = f32x4::splat(-settings.push_speed);
        let (rate, mass_scale, impulse_scale) =
            if bias { (self.rate, self.mass_scale, self.impulse_scale) } else { (zero, one, zero) };
        let shift = bodies[1].shift - bodies[0].shift;
        let turns = [self.swing(&bodies[0], 0), self.swing(&bodies[1], 1)];
        for at in 0..self.count {
            let mut point = self.points[at];
            // How far the turn of a body moved its side of the contact.
            let swing = |side: usize| {
                let turn = &turns[side];
                let axis = Wide { x: turn[0], y: turn[1], z: turn[2] };
                let once = axis.cross(point.arms[side]).scale(f32x4::splat(2.0));
                (once.scale(turn[3]) + axis.cross(once)).scale(self.turns[side])
            };
            let gap = point.gap + (shift + swing(1) - swing(0)).dot(self.normal);
            #[cfg(not(test))]
            let edge = zero;
            #[cfg(test)]
            let edge = f32x4::splat(EDGE.get());
            let apart = gap.simd_gt(edge);
            let target = apart.select(gap * per_substep, (rate * gap).fast_max(fastest));
            let mass_scale = apart.select(one, mass_scale);
            let impulse_scale = apart.select(zero, impulse_scale);
            let speed = Self::speed(&bodies, &point).dot(self.normal);
            let wanted = point.push
                - point.normal_mass * mass_scale * (speed + target)
                - impulse_scale * point.push;
            let push = wanted.fast_max(zero);
            let change = push - point.push;
            point.push = push;
            self.push(&mut bodies, &point, self.normal.scale(change));
            self.points[at] = point;
        }
        // The speed that pushes bodies apart must not feed the friction.
        if !bias {
            for at in 0..self.count {
                let mut point = self.points[at];
                let speed = Self::speed(&bodies, &point);
                let [u, v] = [speed.dot(self.slide[0]), speed.dot(self.slide[1])];
                let [uu, uv, vv] = point.slide_mass;
                point.total += point.push;
                let limit = self.friction * point.push;
                let size = |drag: [f32x4; 2]| (drag[0] * drag[0] + drag[1] * drag[1]).sqrt();
                let stops = [point.drag[0] - (uu * u + uv * v), point.drag[1] - (uv * u + vv * v)];
                let slides = size(stops).simd_gt(limit);
                // Friction that can't stop the sliding points against it.
                let brakes =
                    [point.drag[0] - point.least_mass * u, point.drag[1] - point.least_mass * v];
                let braking = size(brakes);
                let scale = limit
                    / braking
                        .simd_gt(limit)
                        .select(braking, limit.fast_max(f32x4::splat(f32::MIN_POSITIVE)));
                let drag = [0, 1].map(|axis| slides.select(brakes[axis] * scale, stops[axis]));
                let change = self.slide[0].scale(drag[0] - point.drag[0])
                    + self.slide[1].scale(drag[1] - point.drag[1]);
                point.drag = drag;
                self.push(&mut bodies, &point, change);
                self.points[at] = point;
            }
        }
        for (side, bodies) in bodies.iter().enumerate() {
            unsafe { self.scatter(motions, side, bodies) };
        }
    }

    /// Give back the speed that a bounce keeps.
    ///
    /// # Safety
    /// No other thread may use the movable bodies of this block meanwhile.
    pub unsafe fn bounce(&mut self, motions: &Shared<Motion>, settings: &StepSettings) {
        if self.restitution.to_array() == [0.0; LANES] {
            return;
        }
        let mut bodies = unsafe { [self.gather(motions, 0), self.gather(motions, 1)] };
        for at in 0..self.count {
            let mut point = self.points[at];
            let hits = point.approach.simd_lt(f32x4::splat(-settings.bounce_speed))
                & point.total.simd_gt(f32x4::ZERO);
            let speed = Self::speed(&bodies, &point).dot(self.normal);
            let wanted =
                point.push - point.normal_mass * (speed + self.restitution * point.approach);
            let push = hits.select(wanted.fast_max(f32x4::ZERO), point.push);
            let change = push - point.push;
            point.push = push;
            point.total += change;
            self.push(&mut bodies, &point, self.normal.scale(change));
            self.points[at] = point;
        }
        for (side, bodies) in bodies.iter().enumerate() {
            unsafe { self.scatter(motions, side, bodies) };
        }
    }

    /// Keep the impulses for the next step.
    ///
    /// # Safety
    /// No other thread may use the contacts of these rows meanwhile.
    pub unsafe fn store(&self, rows: &[Row], contacts: &Shared<Option<Contact>>) {
        for (lane, row) in rows.iter().enumerate() {
            let contact = unsafe { contacts.at(row.contact as usize) }
                .as_mut()
                .expect("the contact is in use");
            let manifold = &mut contact.manifolds[row.manifold as usize];
            let kept = manifold.data;
            for (at, &kept) in kept.points[..kept.count as usize].iter().enumerate() {
                let point = &self.points[at];
                let drag = self.slide[0].scale(point.drag[0]) + self.slide[1].scale(point.drag[1]);
                manifold.points[kept as usize].data = Memory {
                    push: point.push.as_array()[lane],
                    drag: drag.lane(lane),
                    total: point.total.as_array()[lane],
                };
            }
        }
    }
}

/// The part of a shape that a manifold is about.
fn with_part(shape: &dyn Shape, part: u32, work: &mut dyn FnMut(&dyn Shape)) {
    if let Some(composite) = shape.as_composite_shape() {
        composite.map_part_at(part, &mut |_, part, _| work(part));
    } else if let Some(triangle) =
        shape.as_heightfield().and_then(|field| field.triangle_at_id(part))
    {
        work(&triangle);
    } else {
        work(shape);
    }
}

/// The cosine of the largest angle, 1.8 degrees, that is taken for an error.
const STRAIGHT: Real = 0.9995;

/// The normal of a flat side that points in nearly this direction.
fn flat_side(shape: &dyn Shape, near: Vec3) -> Option<Vec3> {
    let close = |normal: &Vec3| normal.dot(near) > STRAIGHT;
    if shape.as_cuboid().is_some() {
        return [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| axis * axis.dot(near).signum())
            .into_iter()
            .find(close);
    }
    if let Some(triangle) = shape.as_triangle() {
        let normal = triangle.normal()?;
        return Some(normal * normal.dot(near).signum()).filter(close);
    }
    shape.as_convex_polyhedron()?.faces().iter().map(|face| face.normal).find(close)
}

/// Find where a cylinder or capsule lies on a side of a box, which needs no
/// search. Returns false for everything else, such as one on an edge.
fn lay(
    manifolds: &mut Vec<Manifold>,
    relative: &Pose,
    first: &dyn Shape,
    second: &dyn Shape,
) -> bool {
    let (half, shape, pose, swapped) = match (first.as_cuboid(), second.as_cuboid()) {
        (Some(cuboid), None) => (cuboid.half_extents, second, *relative, false),
        (None, Some(cuboid)) => (cuboid.half_extents, first, relative.inverse(), true),
        _ => return false,
    };
    // The ends of its axis, and its radius.
    let (ends, radius, is_capsule) = if let Some(cylinder) = shape.as_cylinder() {
        (
            [-cylinder.half_height, cylinder.half_height].map(|y| Vec3::new(0.0, y, 0.0)),
            cylinder.radius,
            false,
        )
    } else if let Some(capsule) = shape.as_capsule() {
        ([capsule.segment.a, capsule.segment.b], capsule.radius, true)
    } else {
        return false;
    };
    let ends = ends.map(|end| pose * end);
    let Some(axis) = (ends[1] - ends[0]).try_normalize() else { return false };
    // The side of the box that it is farthest out of.
    let mut best = (Real::NEG_INFINITY, Vec3::ZERO, Vec3::ZERO);
    for side in [Vec3::X, Vec3::Y, Vec3::Z] {
        for normal in [side, -side] {
            let tilt = axis.dot(normal);
            let down =
                if is_capsule { -normal } else { (axis * tilt - normal).normalize_or_zero() };
            let lowest = ends[0].dot(normal).min(ends[1].dot(normal)) + radius * down.dot(normal);
            let gap = lowest - half.dot(side);
            if gap > best.0 {
                best = (gap, normal, down);
            }
        }
    }
    let (gap, normal, down) = best;
    // A steep one stands on its rim, and a deep one may leave sideways.
    if axis.dot(normal).abs() > 0.5 || gap < -0.5 * radius {
        return false;
    }
    let line = ends.map(|end| end + radius * down);
    // The part of the line above that side.
    let mut kept: [Real; 2] = [0.0, 1.0];
    let along = line[1] - line[0];
    for at in (0..3).filter(|&at| normal[at] == 0.0) {
        for sign in [-1.0, 1.0] {
            let (room, speed) = (half[at] - sign * line[0][at], sign * along[at]);
            if speed > 0.0 {
                kept[1] = kept[1].min(room / speed);
            } else if speed < 0.0 {
                kept[0] = kept[0].max(room / speed);
            } else if room < 0.0 {
                return false;
            }
        }
    }
    if kept[0] > kept[1] {
        return false;
    }
    let level = half.dot(normal.abs());
    let points = kept.map(|share| line[0] + share * along);
    let gaps = points.map(|point| point.dot(normal) - level);
    if gaps[0].min(gaps[1]) > gap + 1.0e-3 * radius {
        // Its lowest point is beyond the side.
        return false;
    }
    let mut manifold = Manifold::new();
    // The points keep their order, and so their memory.
    let known = matches!(&manifolds[..], [last] if last.points.len() == 2);
    let turned = -(pose.rotation.inverse() * normal);
    (manifold.local_n1, manifold.local_n2) =
        if swapped { (turned, normal) } else { (normal, turned) };
    let back = pose.inverse();
    for at in 0..2 {
        let (on_box, on_round) = (points[at] - gaps[at] * normal, back * points[at]);
        let (p1, p2) = if swapped { (on_round, on_box) } else { (on_box, on_round) };
        let unknown = PackedFeatureId::UNKNOWN;
        let mut point = TrackedContact::new(p1, p2, unknown, unknown, gaps[at]);
        if known {
            point.data = manifolds[0].points[at].data;
        }
        manifold.points.push(point);
    }
    manifolds.clear();
    manifolds.push(manifold);
    true
}

/// How far the side of a shape that is built around Y is from it.
fn side_radius(shape: &dyn Shape, height: Real) -> Option<Real> {
    if let Some(cylinder) = shape.as_cylinder() {
        return Some(cylinder.radius);
    }
    if let Some(capsule) = shape.as_capsule() {
        return Some(capsule.radius);
    }
    let cone = shape.as_cone()?;
    Some((cone.radius * 0.5 * (1.0 - height / cone.half_height)).clamp(0.0, cone.radius))
}

/// The normals of curved shapes are searched for, and end up slightly tilted,
/// and the points on them are sometimes far from where the shape touches.
/// That keeps a cylinder rolling on level ground, or makes it hop. Where the
/// other shape is flat, its side tells the normal and the points exactly.
fn straighten(
    manifold: &mut Manifold,
    relative: &Pose,
    [first, second]: [&dyn Shape; 2],
    seams: [Option<&Seams>; 2],
) {
    let mut flat = [None; 2];
    with_part(first, manifold.subshape1, &mut |part| flat[0] = flat_side(part, manifold.local_n1));
    with_part(second, manifold.subshape2, &mut |part| flat[1] = flat_side(part, manifold.local_n2));
    if let Some(point) = manifold.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)) {
        if let Some(seams) = seams[0] {
            flat[0] = seams.flat(manifold.subshape1, point.local_p1, manifold.local_n1);
        }
        if let Some(seams) = seams[1] {
            flat[1] = seams.flat(manifold.subshape2, point.local_p2, manifold.local_n2);
        }
    }
    let side = match flat {
        [Some(_), None] => 0,
        [None, Some(_)] => 1,
        _ => return,
    };
    let Some(normal) = flat[side] else { return };
    let part = |pose: Option<&Pose>| pose.copied().unwrap_or(Pose::IDENTITY);
    let frames = [part(manifold.subshape_pos1()), *relative * part(manifold.subshape_pos2())];
    let (on_flat, on_round) = (frames[side], frames[1 - side]);
    let along = on_flat.rotation * normal;
    let old = if side == 0 { manifold.local_n2 } else { manifold.local_n1 };
    let new = on_round.rotation.inverse() * -along;
    [manifold.local_n1, manifold.local_n2] = if side == 0 { [normal, new] } else { [new, normal] };
    // The lowest point of a ball is known.
    let mut radius = None;
    let (shape, part) =
        if side == 0 { (second, manifold.subshape2) } else { (first, manifold.subshape1) };
    with_part(shape, part, &mut |part| radius = part.as_ball().map(|ball| ball.radius));
    if let Some(radius) = radius {
        for point in &mut manifold.points {
            let place = on_flat.inverse() * (on_round * (radius * new));
            let old = if side == 0 { point.local_p1 } else { point.local_p2 };
            let place = place - normal * (place - old).dot(normal);
            [point.local_p1, point.local_p2] =
                if side == 0 { [place, radius * new] } else { [radius * new, place] };
        }
        return;
    }
    // All curved shapes are built around Y. Turn the points about it as far
    // as the normal turned.
    let around = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    let [before, after] = [old, new].map(around);
    // Whether it lies on its side, or else stands on a rim or an end.
    let lies = after.length() > 0.8;
    let on_rim = before.length() > 0.1 && after.length() > 0.1;

    for point in &mut manifold.points {
        let place = if side == 0 { point.local_p2 } else { point.local_p1 };
        let mut radius = around(place).length();
        let near = on_rim && around(place).dot(before) > 0.99 * radius * before.length();
        if lies {
            with_part(shape, part, &mut |part| {
                radius = side_radius(part, place.y).unwrap_or(radius)
            });
        }
        let shift = if lies || near {
            after * (radius / after.length()) - around(place)
        } else {
            Vec3::ZERO
        };
        let slide = on_round.rotation * shift;
        let slide = on_flat.rotation.inverse() * (slide - along * slide.dot(along));
        if side == 0 {
            point.local_p2 += shift;
            point.local_p1 += slide;
        } else {
            point.local_p1 += shift;
            point.local_p2 += slide;
        }
    }
}

/// Work out the gaps again.
fn measure(manifold: &mut Manifold, relative: &Pose) {
    let part = |pose: Option<&Pose>| pose.copied().unwrap_or(Pose::IDENTITY);
    let across =
        part(manifold.subshape_pos1()).inverse() * *relative * part(manifold.subshape_pos2());
    let normal = manifold.local_n1;
    for point in &mut manifold.points {
        point.dist = (across * point.local_p2 - point.local_p1).dot(normal);
    }
}

/// Whether the shape has a curved side that it can roll on. A ball has only
/// one point, which is always found again.
fn is_round(shape: &dyn Shape) -> bool {
    match shape.as_compound() {
        Some(parts) => parts.shapes().iter().any(|(_, part)| is_round(&**part)),
        None => {
            shape.as_capsule().is_some()
                || shape.as_cylinder().is_some()
                || shape.as_cone().is_some()
        }
    }
}

/// How a collider may turn without moving its contacts.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rolls {
    Never,
    /// About an axis in the world through the center of its body.
    Around(Vec3),
    /// A ball in the center of its body.
    Freely,
}

pub(crate) fn rolls(collider: &ColliderState, body: &RigidBody) -> Rolls {
    let shape = &collider.desc.shape.0;
    let off = body.local_center - collider.desc.pose.translation;
    let near = 1.0e-4 * body.inner_radius;
    if shape.as_ball().is_some() && off.length() <= near {
        return Rolls::Freely;
    }
    if shape.as_ball().is_some()
        || shape.as_capsule().is_some()
        || shape.as_cylinder().is_some()
        || shape.as_cone().is_some()
    {
        // These are built along Y.
        let axis = collider.desc.pose.rotation * Vec3::Y;
        if off.reject_from_normalized(axis).length() <= near {
            return Rolls::Around(collider.pose.rotation * Vec3::Y);
        }
    }
    Rolls::Never
}
