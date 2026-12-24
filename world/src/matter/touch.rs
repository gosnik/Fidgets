//! Contacts of points with bodies and with each other.

use super::{Around, GRAIN, Hold, Kind, Matter, Settings, mixed_friction};
use crate::{
    Pose, Quat, Vec3,
    body::{ColliderState, Filter, RigidBody},
    slots::Slots,
    solver::Softness,
    threads::{Pool, Shared},
};
use parry3d::{
    bounding_volume::{Aabb, BoundingVolume},
    math::Mat3,
    partitioning::Bvh,
    shape::{SharedShape, TypedShape},
};

/// Share of a radius that points may be apart and still count as neighbors.
const SLACK: f32 = 0.5;
/// Overlap that is left alone, as a share of the radius. It keeps contacts
/// from coming and going.
const SLOP: f32 = 0.01;

/// A contact with another point. The other point has one too.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair {
    other: u32,
    on: bool,
    gap: f32,
    /// From the other point to this one.
    normal: Vec3,
    /// Impulse on this point.
    pub(super) push: Vec3,
}

/// A contact with a collider.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BodyTouch {
    pub(super) collider: u32,
    /// The body in the solver, 0 if nothing moves it.
    sim: u32,
    on: bool,
    gap: f32,
    friction: f32,
    /// Out of the body.
    normal: Vec3,
    /// From the center of mass to the point that touches.
    arm: Vec3,
    /// Impulse on the point.
    pub(super) push: Vec3,
    change: Vec3,
}

impl Pair {
    pub fn is_on(&self) -> bool {
        self.on
    }

    pub fn other(&self) -> u32 {
        self.other
    }
}

impl BodyTouch {
    pub fn is_on(&self) -> bool {
        self.on
    }

    pub fn sim(&self) -> u32 {
        self.sim
    }
}

/// Points by cell.
#[derive(Default)]
pub(crate) struct Near {
    cell: f32,
    /// Hashes and points, in ascending order.
    members: Vec<(u32, u32)>,
    starts: Vec<u32>,
    mask: u32,
}

fn cell_of(place: Vec3, cell: f32) -> [i32; 3] {
    (place / cell).floor().to_array().map(|x| x as i32)
}

fn hash([x, y, z]: [i32; 3]) -> u32 {
    let mix = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    mix ^ mix >> 15
}

impl Near {
    fn sort(&mut self, positions: &[Vec3], points: impl Iterator<Item = u32> + Clone, cell: f32) {
        self.cell = cell;
        let count = points.clone().count();
        let cells = (2 * count).next_power_of_two().max(64);
        self.mask = cells as u32 - 1;
        self.starts.clear();
        self.starts.resize(cells + 1, 0);
        let slot = |point: u32| hash(cell_of(positions[point as usize], cell)) & self.mask;
        for point in points.clone() {
            self.starts[slot(point) as usize + 1] += 1;
        }
        for at in 0..cells {
            self.starts[at + 1] += self.starts[at];
        }
        let mut next = self.starts.clone();
        self.members.clear();
        self.members.resize(count, (0, 0));
        for point in points {
            let place = &mut next[slot(point) as usize];
            self.members[*place as usize] = (slot(point), point);
            *place += 1;
        }
    }

    /// All points in the cells around a place, some of them from elsewhere.
    fn around(&self, place: Vec3, mut found: impl FnMut(u32)) {
        let [x, y, z] = cell_of(place, self.cell);
        let mut seen = [u32::MAX; 27];
        let mut count = 0;
        for at in 0..27 {
            let slot = hash([x + at % 3 - 1, y + at / 3 % 3 - 1, z + at / 9 - 1]) & self.mask;
            // Two cells may share a place.
            if seen[..count].contains(&slot) {
                continue;
            }
            seen[count] = slot;
            count += 1;
            let range =
                self.starts[slot as usize] as usize..self.starts[slot as usize + 1] as usize;
            self.members[range].iter().for_each(|&(_, point)| found(point));
        }
    }
}

/// The distance of a point to a shape and the direction away from it, in the
/// frame of the shape.
fn surface(shape: &SharedShape, p: Vec3) -> (f32, Vec3) {
    match shape.as_typed_shape() {
        TypedShape::Ball(ball) => {
            let far = p.length();
            (far - ball.radius, if far > 1.0e-9 { p / far } else { Vec3::Y })
        }
        TypedShape::Cuboid(cuboid) => {
            let half = cuboid.half_extents;
            let delta = p - p.clamp(-half, half);
            let far = delta.length();
            if far > 1.0e-9 {
                return (far, delta / far);
            }
            let depth = half - p.abs();
            let axis = if depth.x <= depth.y && depth.x <= depth.z {
                0
            } else if depth.y <= depth.z {
                1
            } else {
                2
            };
            let mut normal = Vec3::ZERO;
            normal[axis] = if p[axis] >= 0.0 { 1.0 } else { -1.0 };
            (-depth[axis], normal)
        }
        TypedShape::Capsule(capsule) => {
            let along = capsule.segment.b - capsule.segment.a;
            let part = (p - capsule.segment.a).dot(along) / along.length_squared();
            let delta = p - (capsule.segment.a + part.clamp(0.0, 1.0) * along);
            let far = delta.length();
            (far - capsule.radius, if far > 1.0e-9 { delta / far } else { Vec3::X })
        }
        TypedShape::HalfSpace(plane) => (p.dot(plane.normal), plane.normal),
        _ => {
            let found = shape.project_local_point(p, false);
            let delta = p - found.point;
            let far = delta.length();
            if far <= 1.0e-9 {
                return (0.0, Vec3::Y);
            }
            let normal = delta / far;
            if found.is_inside { (-far, -normal) } else { (far, normal) }
        }
    }
}

impl Matter {
    /// Seek everything that points may touch in the coming step.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        pool: &mut Pool,
        bodies: &Slots<RigidBody>,
        colliders: &Slots<ColliderState>,
        tree: &Bvh,
        index: &[u32],
        settings: Settings<'_>,
        gravity: Vec3,
    ) {
        let dt = settings.substep * settings.substeps as f32;
        self.saved.0.clone_from(&self.positions);
        self.saved.1.clone_from(&self.velocities);
        let none = Kind { radius: 0.0, friction: 0.0, filter: Filter::NONE, selfish: false };
        self.kinds.clear();
        self.kinds.extend(self.pieces.iter().map(|piece| piece.kind.unwrap_or(none)));
        self.awake.clear();
        self.awake.extend(self.pieces.iter().map(|piece| piece.kind.is_some() && !piece.asleep));
        let old_active = std::mem::take(&mut self.active);
        // In ascending order, as the lists of contacts are. A new piece may have
        // got the slot of an old one, but its points are the last.
        let mut ranges: Vec<_> = self
            .pieces
            .iter()
            .zip(&self.awake)
            .filter_map(|(piece, &awake)| awake.then(|| piece.range()))
            .collect();
        ranges.sort_unstable_by_key(|range| range.start);
        self.active.extend(ranges.into_iter().flatten().map(|point| point as u32));
        let count = self.positions.len();
        if self.active != old_active || self.pair_starts.len() != count + 1 {
            self.drift = f32::INFINITY;
        }
        self.next.resize(count, Vec3::ZERO);
        self.crowds.clear();
        self.crowds.resize(count, 0);
        self.find_touches(pool, bodies, colliders, tree, index, dt, gravity);

        // The contacts of each body.
        let sims = 1 + index.iter().copied().max().unwrap_or(0) as usize;
        self.holds.clear();
        for (at, pin) in self.pins.iter().enumerate() {
            let piece = &self.pieces[pin.piece as usize];
            let body = pin.body.and_then(|(slot, generation)| bodies.get(slot, generation));
            let sim = pin.body.map_or(0, |(slot, _)| index[slot as usize]);
            let center = body.map_or(Vec3::ZERO, RigidBody::center);
            let anchor = body.map_or(pin.anchor, |body| body.desc.pose * pin.anchor);
            if self.awake[pin.piece as usize] {
                self.holds.push(Hold {
                    pin: at,
                    point: piece.first as u32 + pin.point,
                    sim,
                    arm: anchor - center,
                    center,
                    lever: anchor - center,
                    push: settings.carry * pin.push,
                    change: Vec3::ZERO,
                });
            }
        }
        for touch in &mut self.touches {
            touch.push *= settings.carry;
        }
        for pair in &mut self.pairs {
            pair.push *= settings.carry;
        }
        self.body_starts.clear();
        self.body_starts.resize(sims + 1, 0);
        for touch in &self.touches {
            self.body_starts[touch.sim as usize + 1] += 1;
        }
        for at in 0..sims {
            self.body_starts[at + 1] += self.body_starts[at];
        }
        let mut next = self.body_starts.clone();
        self.by_body.clear();
        self.by_body.resize(self.touches.len(), 0);
        for (at, touch) in self.touches.iter().enumerate() {
            let place = &mut next[touch.sim as usize];
            self.by_body[*place as usize] = at as u32;
            *place += 1;
        }
        self.body_crowds.clear();
        self.body_crowds.resize(sims, 0);
        // Those at rest keep their last load.
        self.loads.resize(bodies.span(), (Vec3::ZERO, Vec3::ZERO));
        for (slot, _) in bodies.iter().filter(|(_, body)| !body.is_dynamic() || body.is_awake()) {
            self.loads[slot as usize] = (Vec3::ZERO, Vec3::ZERO);
        }
    }

    /// Wake pieces that something moving comes close to.
    pub fn wake_near(
        &mut self,
        bodies: &Slots<RigidBody>,
        colliders: &Slots<ColliderState>,
        dt: f32,
    ) {
        if !self.pieces.iter().any(|piece| piece.kind.is_some() && piece.asleep) {
            return;
        }
        let bounds: Vec<Aabb> = self
            .pieces
            .iter()
            .map(|piece| {
                let mut bounds = Aabb::new_invalid();
                self.positions[piece.range()].iter().for_each(|&place| bounds.take_point(place));
                bounds.loosened(piece.kind.map_or(0.0, |kind| 1.5 * kind.radius))
            })
            .collect();
        let mut restless: Vec<Aabb> = Vec::new();
        for (_, body) in bodies.iter().filter(|(_, body)| body.is_awake()) {
            let still = !body.is_dynamic()
                && (body.desc.velocity, body.desc.spin) == (Vec3::ZERO, Vec3::ZERO);
            if still {
                continue;
            }
            let reach =
                dt * (body.desc.velocity.length() + body.desc.spin.length() * body.outer_radius);
            restless.extend(body.colliders.iter().map(|&slot| {
                let collider = colliders.at(slot);
                collider.desc.shape.bounds(&collider.pose).loosened(reach)
            }));
        }
        let mut woken = Vec::new();
        for pin in &self.pins {
            let moves = pin.body.is_some_and(|(slot, generation)| {
                bodies.get(slot, generation).is_some_and(|body| {
                    let moving = (body.desc.velocity, body.desc.spin) != (Vec3::ZERO, Vec3::ZERO);
                    body.is_awake() && (body.is_dynamic() || moving)
                })
            });
            if moves {
                woken.push(pin.piece);
            }
        }
        woken.into_iter().for_each(|piece| self.wake(piece));
        // A piece that wakes may wake others.
        loop {
            let mut changed = false;
            for at in 0..self.pieces.len() {
                let awake = |piece: &super::Piece| piece.kind.is_some() && !piece.asleep;
                if self.pieces[at].kind.is_none() || !self.pieces[at].asleep {
                    continue;
                }
                let others = self.pieces.iter().zip(&bounds);
                let touched = restless.iter().any(|b| b.intersects(&bounds[at]))
                    || others
                        .filter(|(piece, _)| awake(piece))
                        .any(|(_, b)| b.intersects(&bounds[at]));
                if touched {
                    self.wake(at as u32);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_touches(
        &mut self,
        pool: &mut Pool,
        bodies: &Slots<RigidBody>,
        colliders: &Slots<ColliderState>,
        tree: &Bvh,
        index: &[u32],
        dt: f32,
        gravity: Vec3,
    ) {
        // How far bodies get.
        let reach_of = |body: &RigidBody| {
            dt * (body.desc.velocity.length() + body.desc.spin.length() * body.outer_radius)
        };
        let farthest = bodies
            .iter()
            .filter(|(_, body)| body.is_awake())
            .map(|(_, body)| reach_of(body))
            .fold(0.0, f32::max);
        // A pin and a contact between the same two would work against each other.
        let mut pinned: Vec<(u32, u32)> = self
            .pins
            .iter()
            .filter_map(|pin| {
                let first = self.pieces[pin.piece as usize].first as u32;
                pin.body.map(|(slot, _)| (first + pin.point, slot))
            })
            .collect();
        pinned.sort_unstable();
        const BLOCK: usize = 64;
        let blocks = self.active.len().div_ceil(BLOCK);
        let mut found: Vec<Vec<(u32, BodyTouch)>> = vec![Vec::new(); blocks];
        {
            let found = Shared::new(&mut found);
            let this = &*self;
            let known = this.touch_starts.len() == this.positions.len() + 1;
            pool.run(blocks, 1, &|range| {
                for block in range {
                    // SAFETY: each block has its own list.
                    let list = unsafe { found.at(block) };
                    let end = ((block + 1) * BLOCK).min(this.active.len());
                    let points = &this.active[block * BLOCK..end];
                    // Neighbors in the list are mostly neighbors in space.
                    let reach = |point: usize| {
                        let radius = this.kinds[this.owners[point] as usize].radius;
                        let speed = this.velocities[point].length() + dt * gravity.length();
                        (1.0 + SLACK) * radius + dt * speed
                    };
                    let bounds = |points: &[u32]| {
                        let mut bounds = Aabb::new_invalid();
                        for &point in points {
                            let point = point as usize;
                            let place = this.positions[point];
                            let reach = Vec3::splat(reach(point));
                            bounds.merge(&Aabb::new(place - reach, place + reach));
                        }
                        bounds.loosened(farthest)
                    };
                    for few in points.chunks(8) {
                        let mut near: Vec<u32> = tree.intersect_aabb(&bounds(few)).collect();
                        near.sort_unstable();
                        for &point in few {
                            let at = point as usize;
                            let old = if known {
                                this.touch_starts[at] as usize..this.touch_starts[at + 1] as usize
                            } else {
                                0..0
                            };
                            for &slot in &near {
                                let collider = colliders.at(slot);
                                let kind = &this.kinds[this.owners[at] as usize];
                                if collider.desc.sensor || !collider.desc.filter.allows(kind.filter)
                                {
                                    continue;
                                }
                                if !pinned.is_empty()
                                    && pinned.binary_search(&(point, collider.body)).is_ok()
                                {
                                    continue;
                                }
                                let body = bodies.at(collider.body);
                                let local =
                                    collider.pose.inverse_transform_point(this.positions[at]);
                                let shape = &collider.desc.shape.0;
                                let reach = reach(at) + reach_of(body);
                                if surface(shape, local).0 > reach {
                                    continue;
                                }
                                let push = this.touches[old.clone()]
                                    .iter()
                                    .find(|touch| touch.collider == slot)
                                    .map_or(Vec3::ZERO, |touch| touch.push);
                                list.push((
                                    point,
                                    BodyTouch {
                                        collider: slot,
                                        sim: index[collider.body as usize],
                                        on: false,
                                        gap: 0.0,
                                        friction: (kind.friction * collider.desc.friction).sqrt(),
                                        normal: Vec3::Y,
                                        arm: Vec3::ZERO,
                                        push,
                                        change: Vec3::ZERO,
                                    },
                                ));
                            }
                        }
                    }
                }
            });
        }
        self.touches.clear();
        self.touch_starts.clear();
        for (point, touch) in found.into_iter().flatten() {
            while self.touch_starts.len() <= point as usize {
                self.touch_starts.push(self.touches.len() as u32);
            }
            self.touches.push(touch);
        }
        self.touch_starts.resize(self.positions.len() + 1, self.touches.len() as u32);
        // Where the shapes are, seen from the centers of the bodies.
        self.places.clear();
        self.places.resize(colliders.span(), None);
        for touch in &self.touches {
            self.places[touch.collider as usize].get_or_insert_with(|| {
                let collider = colliders.at(touch.collider);
                let center = bodies.at(collider.body).center();
                (collider.desc.shape.0.clone(), collider.pose, center, collider.body)
            });
        }
    }

    /// Seek pairs of points once they may have moved too far.
    pub(super) fn find_pairs_again(&mut self, pool: &mut Pool, step: f32) {
        if self.active.is_empty() {
            self.pairs.clear();
            self.pair_starts.clear();
            self.pair_starts.resize(self.positions.len() + 1, 0);
            return;
        }
        let radius = |point: u32| self.kinds[self.owners[point as usize] as usize].radius;
        let largest = self.kinds.iter().map(|kind| kind.radius).fold(0.0, f32::max);
        // Each piece may ignore itself, and then has no pairs alone.
        let lonely = {
            let mut kinds = self.kinds.iter().filter(|kind| kind.radius > 0.0);
            kinds.clone().count() <= 1 && kinds.next().is_none_or(|kind| !kind.selfish)
        };
        let known = self.pair_starts.len() == self.positions.len() + 1;
        if lonely && known && self.drift.is_finite() {
            self.drift = 0.0;
            return;
        }
        // The smallest pair decides when the list gets old.
        let smallest = self
            .kinds
            .iter()
            .map(|kind| kind.radius)
            .filter(|&radius| radius > 0.0)
            .fold(f32::INFINITY, f32::min);
        let ahead = self.spread() * step;
        if self.drift + ahead <= SLACK * smallest && known {
            return;
        }
        self.drift = 0.0;
        let cell = 2.0 * largest * (1.0 + 0.5 * SLACK) + SLACK * smallest;
        self.near.sort(&self.positions, 0..self.positions.len() as u32, cell);
        let blocks = self.active.len().div_ceil(GRAIN);
        let mut found: Vec<(Vec<u32>, Vec<Pair>)> = vec![Default::default(); blocks];
        {
            let found = Shared::new(&mut found);
            let this = &*self;
            pool.run(blocks, 1, &|range| {
                for block in range {
                    // SAFETY: each block has its own lists.
                    let (counts, list) = unsafe { found.at(block) };
                    let end = ((block + 1) * GRAIN).min(this.active.len());
                    for &point in &this.active[block * GRAIN..end] {
                        let at = point as usize;
                        let mine = &this.kinds[this.owners[at] as usize];
                        let place = this.positions[at];
                        let start = list.len();
                        let old = if known {
                            this.pair_starts[at] as usize..this.pair_starts[at + 1] as usize
                        } else {
                            0..0
                        };
                        this.near.around(place, |other| {
                            let to = other as usize;
                            let same = this.owners[to] == this.owners[at];
                            let theirs = &this.kinds[this.owners[to] as usize];
                            if other == point
                                || (same && !mine.selfish)
                                || !mine.filter.allows(theirs.filter)
                            {
                                return;
                            }
                            let sum = mine.radius + radius(other);
                            // Neither point moves this far before the next search.
                            let reach = sum + 2.0 * SLACK * smallest;
                            let apart = place.distance_squared(this.positions[to]);
                            if apart > reach * reach {
                                return;
                            }
                            let push = this.pairs[old.clone()]
                                .iter()
                                .find(|pair| pair.other == other)
                                .map_or(Vec3::ZERO, |pair| pair.push);
                            list.push(Pair { other, on: false, gap: 0.0, normal: Vec3::Y, push });
                        });
                        counts.push((list.len() - start) as u32);
                    }
                }
            });
        }
        self.pairs.clear();
        self.pair_starts.clear();
        let mut points = self.active.iter();
        for (counts, list) in found {
            let mut end = self.pairs.len() as u32;
            for count in counts {
                let point = *points.next().expect("one count per point") as usize;
                self.pair_starts.resize(point + 1, end);
                end += count;
            }
            self.pairs.extend(list);
        }
        self.pair_starts.resize(self.positions.len() + 1, self.pairs.len() as u32);
    }

    /// How fast points get away from their common motion.
    fn spread(&self) -> f32 {
        let count = self.active.len().max(1) as f32;
        let sum: Vec3 = self.active.iter().map(|&point| self.velocities[point as usize]).sum();
        // Sleeping points stand still.
        let common =
            if self.active.len() == self.positions.len() { sum / count } else { Vec3::ZERO };
        let fastest = self
            .active
            .iter()
            .map(|&point| self.velocities[point as usize].distance_squared(common))
            .fold(0.0, f32::max);
        // What isn't a number must not hide.
        if sum.is_finite() { fastest.sqrt() } else { f32::INFINITY }
    }

    pub(super) fn note_drift(&mut self, step: f32) {
        self.drift += step * self.spread();
    }

    /// Where contacts are now, and which of them count in this substep.
    pub(super) fn look(&mut self, pool: &mut Pool, around: &Around<'_, '_>, step: f32) {
        let (kinds, owners) = (&self.kinds, &self.owners);
        let (positions, velocities) = (&self.positions, &self.velocities);
        let (active, awake) = (&self.active, &self.awake);
        let (pair_starts, touch_starts, places) =
            (&self.pair_starts, &self.touch_starts, &self.places);
        let pairs = Shared::new(&mut self.pairs);
        let touches = Shared::new(&mut self.touches);
        let crowds = Shared::new(&mut self.crowds);
        pool.run(active.len(), GRAIN, &|range| {
            for &point in &active[range] {
                let at = point as usize;
                let (place, velocity) = (positions[at], velocities[at]);
                let radius = kinds[owners[at] as usize].radius;
                let mut crowd = 0;
                for pair in pair_starts[at]..pair_starts[at + 1] {
                    // SAFETY: the contacts of a point are only used here.
                    let pair = unsafe { pairs.at(pair as usize) };
                    let to = pair.other as usize;
                    let sum = radius + kinds[owners[to] as usize].radius;
                    let delta = place - positions[to];
                    let apart = delta.length();
                    pair.gap = apart - sum;
                    pair.normal = if apart > 1.0e-6 * sum {
                        delta / apart
                    } else if point < pair.other {
                        Vec3::Y
                    } else {
                        -Vec3::Y
                    };
                    let still = !awake[owners[to] as usize];
                    let other = if still { Vec3::ZERO } else { velocities[to] };
                    let ahead = pair.gap + step * (velocity - other).dot(pair.normal);
                    pair.on = pair.gap.min(ahead) < 0.05 * sum || pair.push != Vec3::ZERO;
                    pair.on &= pair.gap < 0.5 * sum;
                    if !pair.on {
                        pair.push = Vec3::ZERO;
                    }
                    crowd += u32::from(pair.on);
                }
                for touch in touch_starts[at]..touch_starts[at + 1] {
                    // SAFETY: as above.
                    let touch = unsafe { touches.at(touch as usize) };
                    let (shape, pose, center, _) =
                        places[touch.collider as usize].as_ref().expect("the collider has a place");
                    // SAFETY: nobody changes motions now.
                    let motion = unsafe { around.motions.at(touch.sim as usize) };
                    let (shift, turn) = if touch.sim == 0 {
                        (Vec3::ZERO, Quat::IDENTITY)
                    } else {
                        (motion.shift(), motion.turn())
                    };
                    let out = place - (*center + shift);
                    let start = *center + turn.inverse() * out;
                    let (far, normal) = surface(shape, pose.inverse_transform_point(start));
                    touch.normal = turn * (pose.rotation * normal);
                    touch.gap = far - radius;
                    touch.arm = out - far * touch.normal;
                    let other = motion.velocity() + motion.spin().cross(touch.arm);
                    let ahead = touch.gap + step * (velocity - other).dot(touch.normal);
                    touch.on = touch.gap.min(ahead) < 0.1 * radius;
                    if !touch.on {
                        touch.push = Vec3::ZERO;
                    }
                    crowd += u32::from(touch.on);
                }
                // SAFETY: each point is listed once.
                unsafe { *crowds.at(at) = crowd };
            }
        });
        for hold in &self.holds {
            self.crowds[hold.point as usize] += 1;
        }
        for (sim, crowd) in self.body_crowds.iter_mut().enumerate().skip(1) {
            let mine = self.body_starts[sim] as usize..self.body_starts[sim + 1] as usize;
            *crowd = self.by_body[mine].iter().filter(|&&at| self.touches[at as usize].on).count()
                as u32;
        }
        for hold in &self.holds {
            self.body_crowds[hold.sim as usize] += 1;
        }
    }

    /// Start with what the last substep found.
    pub(super) fn warm_start(&mut self, pool: &mut Pool, around: &Around<'_, '_>) {
        for touch in &mut self.touches {
            touch.change = touch.push;
        }
        for hold in &mut self.holds {
            hold.change = hold.push;
            let shift = if hold.sim == 0 {
                Vec3::ZERO
            } else {
                // SAFETY: only this thread runs here.
                unsafe { around.motions.at(hold.sim as usize) }.shift()
            };
            hold.lever = self.positions[hold.point as usize] - (hold.center + shift);
        }
        {
            let velocities = Shared::new(&mut self.velocities);
            let (active, inverse_masses) = (&self.active, &self.inverse_masses);
            let (pair_starts, touch_starts) = (&self.pair_starts, &self.touch_starts);
            let (pairs, touches) = (&self.pairs, &self.touches);
            pool.run(active.len(), GRAIN, &|range| {
                for &point in &active[range] {
                    let at = point as usize;
                    let mine = pair_starts[at] as usize..pair_starts[at + 1] as usize;
                    let mut sum: Vec3 = pairs[mine].iter().map(|pair| pair.push).sum();
                    let mine = touch_starts[at] as usize..touch_starts[at + 1] as usize;
                    sum += touches[mine].iter().map(|touch| touch.push).sum::<Vec3>();
                    // SAFETY: each point is listed once.
                    unsafe { *velocities.at(at) += inverse_masses[at] * sum };
                }
            });
        }
        for hold in &self.holds {
            let at = hold.point as usize;
            self.velocities[at] += self.inverse_masses[at] * hold.push;
        }
        self.push_bodies(pool, around);
    }

    /// How heavy held points are for elements: as heavy as they and the body
    /// together. A stiff element would tear at a light point that the hold
    /// pulls back again, more and more.
    pub(super) fn weigh_held(&mut self, around: &Around<'_, '_>) {
        self.weights.clear();
        self.pushes.clear();
        if self.holds.is_empty() {
            return;
        }
        self.weights.extend_from_slice(&self.inverse_masses);
        self.pushes.resize(self.positions.len(), Vec3::ZERO);
        for hold in &self.holds {
            let (at, sim) = (hold.point as usize, hold.sim as usize);
            let body = &around.bodies[sim];
            let give = if sim == 0 || !body.dynamic {
                0.0
            } else {
                // SAFETY: only this thread runs here.
                let (motion, resist) = unsafe { (around.motions.at(sim), around.resists.at(sim)) };
                let arm = motion.turn() * hold.arm;
                // No direction gives way more than this.
                let inertia = &resist.inverse_inertia;
                let turning = inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z;
                let most = body.inverse_mass.max_element() + turning * arm.length_squared();
                self.body_crowds[sim] as f32 * most
            };
            let own = self.inverse_masses[at];
            self.weights[at] = own * give / (own + give);
        }
    }

    /// Give bodies their share of what elements gave the points they hold. The
    /// points are `ahead` of the bodies by this time.
    pub(super) fn pass_on(&mut self, around: &Around<'_, '_>, ahead: f32) {
        for hold in &self.holds {
            let (at, sim) = (hold.point as usize, hold.sim as usize);
            // The point has got the rest.
            let share = 1.0 - self.weights[at] / self.inverse_masses[at];
            let push = share * std::mem::take(&mut self.pushes[at]);
            let body = &around.bodies[sim];
            // SAFETY: only this thread runs here.
            let motion = unsafe { around.motions.at(sim) };
            let shift = if sim == 0 { Vec3::ZERO } else { motion.shift() };
            let center = hold.center + shift + ahead * motion.velocity();
            // Where the point is, and not where it should be, or a turn comes
            // from nothing.
            let moment = (self.positions[at] - center).cross(push);
            if let Some((slot, _)) = self.pins[hold.pin].body {
                let sum = &mut self.loads[slot as usize];
                sum.0 += push;
                sum.1 += moment;
            }
            if sim != 0 && body.dynamic {
                // SAFETY: as above.
                let resist = unsafe { around.resists.at(sim) };
                motion.set_velocity(motion.velocity() + body.inverse_mass * push);
                motion.set_spin(motion.spin() + resist.inverse_inertia * moment);
            }
        }
    }

    /// Give the bodies the opposite of what points got.
    fn push_bodies(&mut self, pool: &mut Pool, around: &Around<'_, '_>) {
        let sims = self.body_crowds.len();
        let mut loads = vec![(Vec3::ZERO, Vec3::ZERO); sims];
        {
            let loads = Shared::new(&mut loads);
            let (by_body, starts, touches) = (&self.by_body, &self.body_starts, &self.touches);
            pool.run(sims - 1, 16, &|range| {
                for sim in range.start + 1..range.end + 1 {
                    let mut load = (Vec3::ZERO, Vec3::ZERO);
                    for &at in &by_body[starts[sim] as usize..starts[sim + 1] as usize] {
                        let touch = &touches[at as usize];
                        load.0 -= touch.change;
                        load.1 -= touch.arm.cross(touch.change);
                    }
                    // SAFETY: each body has its place.
                    unsafe { *loads.at(sim) = load };
                }
            });
        }
        for hold in &self.holds {
            let load = &mut loads[hold.sim as usize];
            load.0 -= hold.change;
            load.1 -= hold.lever.cross(hold.change);
            if let (0, Some((slot, _))) = (hold.sim, self.pins[hold.pin].body) {
                let sum = &mut self.loads[slot as usize];
                sum.0 -= hold.change;
                sum.1 -= hold.lever.cross(hold.change);
            }
        }
        for (sim, (push, moment)) in loads.into_iter().enumerate().skip(1) {
            let body = &around.bodies[sim];
            let sum = &mut self.loads[body.slot as usize];
            sum.0 += push;
            sum.1 += moment;
            if body.dynamic {
                // SAFETY: as above.
                let motion = unsafe { around.motions.at(sim) };
                let resist = unsafe { around.resists.at(sim) };
                motion.set_velocity(motion.velocity() + body.inverse_mass * push);
                motion.set_spin(motion.spin() + resist.inverse_inertia * moment);
            }
        }
        // Bodies at rest and fixed ones feel it as well.
        let mine = self.body_starts[0] as usize..self.body_starts[1] as usize;
        for &at in &self.by_body[mine] {
            let touch = &self.touches[at as usize];
            if touch.change != Vec3::ZERO {
                let (_, _, _, body) = self.places[touch.collider as usize]
                    .as_ref()
                    .expect("the collider has a place");
                let sum = &mut self.loads[*body as usize];
                sum.0 -= touch.change;
                sum.1 -= touch.arm.cross(touch.change);
            }
        }
    }

    /// Find better impulses for all contacts at the same time. Friction waits
    /// for the pass without bias: against the speed that pushes points apart it
    /// would let them creep.
    pub fn solve(
        &mut self,
        pool: &mut Pool,
        around: &Around<'_, '_>,
        settings: Settings<'_>,
        bias: bool,
    ) {
        let (kinds, owners) = (&self.kinds, &self.owners);
        let velocities = &self.velocities;
        let (active, awake) = (&self.active, &self.awake);
        let (pair_starts, touch_starts) = (&self.pair_starts, &self.touch_starts);
        let (inverse_masses, crowds, body_crowds) =
            (&self.inverse_masses, &self.crowds, &self.body_crowds);
        let pairs = Shared::new(&mut self.pairs);
        let touches = Shared::new(&mut self.touches);
        let next = Shared::new(&mut self.next);
        let soft =
            if bias { settings.contact } else { Softness { rate: 0.0, mass: 1.0, impulse: 0.0 } };
        let step = settings.substep;
        // The speed at which a gap should open.
        let wanted = |gap: f32, radius: f32| {
            if gap > 0.0 {
                gap / step
            } else {
                (soft.rate * (gap + SLOP * radius).min(0.0)).max(-settings.push_speed)
            }
        };
        pool.run(active.len(), GRAIN, &|range| {
            for &point in &active[range] {
                let at = point as usize;
                let velocity = velocities[at];
                let mine = &kinds[owners[at] as usize];
                let share = crowds[at] as f32 * inverse_masses[at];
                let mut change = Vec3::ZERO;
                for pair in pair_starts[at]..pair_starts[at + 1] {
                    // SAFETY: the contacts of a point are only used here.
                    let pair = unsafe { pairs.at(pair as usize) };
                    if !pair.on {
                        continue;
                    }
                    let to = pair.other as usize;
                    let theirs = &kinds[owners[to] as usize];
                    let (other, response) = if awake[owners[to] as usize] {
                        (velocities[to], share + crowds[to] as f32 * inverse_masses[to])
                    } else {
                        (Vec3::ZERO, share)
                    };
                    let speed = velocity - other;
                    let closing = speed.dot(pair.normal);
                    let old = pair.push.dot(pair.normal);
                    let (mass, keep) =
                        if pair.gap > 0.0 { (1.0, 0.0) } else { (soft.mass, soft.impulse) };
                    let goal = wanted(pair.gap, mine.radius.min(theirs.radius));
                    let push = (old - mass * (closing + goal) / response - keep * old).max(0.0);
                    let mut drag = pair.push - old * pair.normal;
                    if !bias {
                        drag -= (speed - closing * pair.normal) / response;
                    }
                    let drag = drag.clamp_length_max(mixed_friction(mine, theirs) * push);
                    let new = push * pair.normal + drag;
                    change += new - pair.push;
                    pair.push = new;
                }
                for touch in touch_starts[at]..touch_starts[at + 1] {
                    // SAFETY: as above.
                    let touch = unsafe { touches.at(touch as usize) };
                    touch.change = Vec3::ZERO;
                    if !touch.on {
                        continue;
                    }
                    let sim = touch.sim as usize;
                    // SAFETY: nobody changes motions or inertias now.
                    let (motion, resist) =
                        unsafe { (around.motions.at(sim), around.resists.at(sim)) };
                    let body = &around.bodies[sim];
                    let speed = velocity - motion.velocity() - motion.spin().cross(touch.arm);
                    let inverse = invert_response(
                        share,
                        body_crowds[sim] as f32,
                        body.inverse_mass,
                        &resist.inverse_inertia,
                        touch.arm,
                    );
                    let n = touch.normal;
                    let old = touch.push.dot(n);
                    let (mass, keep) =
                        if touch.gap > 0.0 { (1.0, 0.0) } else { (soft.mass, soft.impulse) };
                    let goal = speed + wanted(touch.gap, mine.radius) * n;
                    // As if it stuck. Softness acts along the normal only.
                    let stick = touch.push - inverse * goal;
                    let push = stick.dot(n);
                    let push = (old + mass * (push - old) - keep * old).max(0.0);
                    let held = if bias { touch.push } else { stick };
                    let drag = held - held.dot(n) * n;
                    let drag = drag.clamp_length_max(touch.friction * push);
                    let new = push * n + drag;
                    touch.change = new - touch.push;
                    touch.push = new;
                    change += touch.change;
                }
                // SAFETY: each point is listed once.
                unsafe { *next.at(at) = velocity + inverse_masses[at] * change };
            }
        });
        for hold in &mut self.holds {
            let at = hold.point as usize;
            let sim = hold.sim as usize;
            // SAFETY: only this thread runs here.
            let (motion, resist) = unsafe { (around.motions.at(sim), around.resists.at(sim)) };
            let (shift, turn) = if sim == 0 {
                (Vec3::ZERO, Quat::IDENTITY)
            } else {
                (motion.shift(), motion.turn())
            };
            let arm = turn * hold.arm;
            let apart = self.positions[at] - (hold.center + shift + arm);
            // The point acts from where it is, which keeps angular momentum.
            let arm = self.positions[at] - (hold.center + shift);
            hold.lever = arm;
            let speed = self.velocities[at] - motion.velocity() - motion.spin().cross(arm);
            let inverse = invert_response(
                self.crowds[at] as f32 * self.inverse_masses[at],
                self.body_crowds[sim] as f32,
                around.bodies[sim].inverse_mass,
                &resist.inverse_inertia,
                arm,
            );
            // It may be soft: elements give their load to the body directly.
            let soft = if bias { settings.joint } else { soft };
            let new = hold.push
                - soft.mass * (inverse * (speed + soft.rate * apart))
                - soft.impulse * hold.push;
            hold.change = new - hold.push;
            hold.push = new;
            self.next[at] += self.inverse_masses[at] * hold.change;
        }
        {
            let velocities = Shared::new(&mut self.velocities);
            let (active, next) = (&self.active, &self.next);
            pool.run(active.len(), 4 * GRAIN, &|range| {
                for &point in &active[range] {
                    // SAFETY: each point is listed once.
                    unsafe { *velocities.at(point as usize) = next[point as usize] };
                }
            });
        }
        self.push_bodies(pool, around);
    }
}

/// The inverse of how a point and a body give way to an impulse between them,
/// when both share their masses among their contacts.
fn invert_response(point: f32, crowd: f32, mass: Vec3, inertia: &Mat3, arm: Vec3) -> Mat3 {
    let cross = Mat3::from_cols(
        Vec3::new(0.0, arm.z, -arm.y),
        Vec3::new(-arm.z, 0.0, arm.x),
        Vec3::new(arm.y, -arm.x, 0.0),
    );
    let response = Mat3::from_diagonal(mass) - cross * *inertia * cross;
    (Mat3::from_diagonal(Vec3::splat(point)) + response * crowd).inverse()
}

pub(super) type Place = Option<(SharedShape, Pose, Vec3, u32)>;
