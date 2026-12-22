//! Frictional spherical grains with contact history (DEM), ported from
//! `granular_world.cpp` and `coupling/dem_contact.cpp`.

use super::{
    avbd::{Bodies, COLLISION_MARGIN},
    collide::nearest_face,
    math::{conjugate, finite, friction_disk, normalize, rotate, tangent, Quat, Vec3},
    rotation::predict_rotation,
    triangle::{closest_on_triangle, face_normal, triangle_spin},
    CollisionFilter, Fault, GrainId, Shape, Slots, SoftBody, SoftCollision, StepFailure,
};
use crate::Error;

/// Spring and dashpot coefficients in N/m and kg/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainMaterial {
    pub normal_stiffness: f32,
    pub tangent_stiffness: f32,
    pub normal_damping: f32,
    pub tangent_damping: f32,
    pub friction: f32,
}

impl Default for GrainMaterial {
    fn default() -> Self {
        Self {
            normal_stiffness: 1000.0,
            tangent_stiffness: 400.0,
            normal_damping: 2.0,
            tangent_damping: 1.0,
            friction: 0.6,
        }
    }
}

impl GrainMaterial {
    pub fn validate(&self) -> Result<(), Error> {
        let values = [
            self.normal_stiffness,
            self.tangent_stiffness,
            self.normal_damping,
            self.tangent_damping,
            self.friction,
        ];
        if values.iter().all(|value| (0.0..=1.0e10).contains(value))
            && self.normal_stiffness > 0.0
            && self.tangent_stiffness > 0.0
            && self.friction <= 10.0
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid grain material"))
        }
    }

    /// Geometric mean of two materials.
    fn mixed(self, other: Self) -> Self {
        let mean = |a: f32, b: f32| (f64::from(a) * f64::from(b)).sqrt() as f32;
        Self {
            normal_stiffness: mean(self.normal_stiffness, other.normal_stiffness),
            tangent_stiffness: mean(self.tangent_stiffness, other.tangent_stiffness),
            normal_damping: mean(self.normal_damping, other.normal_damping),
            tangent_damping: mean(self.tangent_damping, other.tangent_damping),
            friction: mean(self.friction, other.friction),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainDesc {
    pub position: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub rotation: Quat,
    pub radius: f32,
    pub density: f32,
    pub material: GrainMaterial,
    pub filter: CollisionFilter,
}

impl Default for GrainDesc {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            radius: 0.06,
            density: 1000.0,
            material: GrainMaterial::default(),
            filter: CollisionFilter::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub rotation: Quat,
    pub radius: f32,
    pub mass: f32,
    pub inertia: f32,
}

impl GrainDesc {
    /// Check the description and derive mass and inertia.
    pub fn state(&self) -> Result<GrainState, Error> {
        self.material.validate()?;
        let vectors = [self.position, self.velocity, self.angular_velocity];
        let radius = f64::from(self.radius);
        let mass =
            4.0 / 3.0 * std::f64::consts::PI * radius * radius * radius * f64::from(self.density);
        let inertia = 0.4 * mass * radius * radius;
        let norm = self.rotation.length_squared();
        if !vectors.iter().all(|v| v.to_array().iter().all(|x| x.abs() <= 1024.0))
            || !(1.0e-5..=100.0).contains(&self.radius)
            || !(self.density > 0.0 && self.density <= 1.0e8)
            || !(norm.is_finite() && norm >= 1.0e-12)
            || !(1.0e-12..=1.0e9).contains(&mass)
            || !(1.0e-16..=1.0e12).contains(&inertia)
        {
            return Err(Error::InvalidInput("invalid grain"));
        }
        Ok(GrainState {
            position: self.position,
            velocity: self.velocity,
            angular_velocity: self.angular_velocity,
            rotation: normalize(self.rotation),
            radius: self.radius,
            mass: mass as f32,
            inertia: inertia as f32,
        })
    }
}

/// Capacities and stability limits of the grains. A substep that breaks one
/// is retried with half the size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainLimits {
    pub grains: u32,
    /// Grains that one grain may test.
    pub neighbors: u32,
    pub contacts: u32,
    pub boundary_visits: u32,
    /// Largest substep relative to the stiffness and damping time scales.
    pub stability: f32,
    /// Largest overlap relative to the radius.
    pub overlap: f32,
    /// Farthest move in one substep relative to the radius.
    pub travel: f32,
}

impl Default for GrainLimits {
    fn default() -> Self {
        Self {
            grains: 16_384,
            neighbors: 256,
            contacts: 262_144,
            boundary_visits: 1_048_576,
            stability: 0.2,
            overlap: 0.25,
            travel: 0.125,
        }
    }
}

impl GrainLimits {
    pub fn validate(&self) -> Result<(), Error> {
        let fraction = |value: f32, limit: f32| value > 0.0 && value <= limit;
        if (1..=131_072).contains(&self.grains)
            && (1..=1_048_576).contains(&self.neighbors)
            && (1..=1_048_576).contains(&self.contacts)
            && (1..=16_777_216).contains(&self.boundary_visits)
            && fraction(self.stability, 0.2)
            && fraction(self.overlap, 0.5)
            && fraction(self.travel, 0.125)
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid grain limits"))
        }
    }
}

/// Counters and sums of the last substep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GrainStatistics {
    pub contacts: u32,
    pub candidate_visits: u32,
    pub boundary_visits: u32,
    /// Contacts that continue from the substep before.
    pub retained_histories: u32,
    pub elastic_energy: f32,
    pub maximum_overlap: f32,
    pub minimum_radius: f32,
    /// Impulse on fixed bodies, fixed nodes and grain targets.
    pub boundary_impulse: Vec3,
    pub boundary_angular_impulse: Vec3,
}

/// A spring and damper that pull a point of a grain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainTarget {
    pub grain: GrainId,
    pub position: Vec3,
    pub local_anchor: Vec3,
    pub stiffness: f32,
    pub damping: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Grain {
    pub state: GrainState,
    pub material: GrainMaterial,
    pub filter: CollisionFilter,
}

/// What a grain touches.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Partner {
    Grain,
    Body,
    Mesh,
}

/// Orders contacts and identifies them between substeps.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ContactKey {
    pub grain: [u32; 2],
    pub partner: Partner,
    /// Slot and generation.
    pub other: [u32; 2],
    /// Box region or mesh nodes.
    feature: [u32; 3],
    side: u32,
}

/// Shear spring of a lasting contact.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct History {
    normal: Vec3,
    displacement: Vec3,
    active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GrainContact {
    pub key: ContactKey,
    pub point: Vec3,
    pub impulse: Vec3,
    history: History,
}

/// A contact as a grain world reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainContactState {
    pub grain: GrainId,
    pub point: Vec3,
    /// Impulse on the grain in the last substep.
    pub impulse: Vec3,
    pub normal: Vec3,
    /// Stretch of the shear spring.
    pub displacement: Vec3,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Grains {
    pub slots: Slots<Grain>,
    pub contacts: Vec<GrainContact>,
    pub statistics: GrainStatistics,
    pub targets: Vec<GrainTarget>,
}

impl GrainContact {
    pub fn report(&self, grain: GrainId) -> GrainContactState {
        GrainContactState {
            grain,
            point: self.point,
            impulse: self.impulse,
            normal: self.history.normal,
            displacement: self.history.displacement,
        }
    }
}

const ABSENT: u32 = u32::MAX;

fn unstable<T>(message: &'static str) -> Result<T, Fault> {
    Err(Fault::Rejected(StepFailure::GrainStability, message))
}

fn exhausted<T>(message: &'static str) -> Result<T, Fault> {
    Err(Fault::Rejected(StepFailure::CollisionSearch, message))
}

/// Carry a shear spring into the new contact plane.
fn transport(old: &History, normal: Vec3, twist: f32) -> Result<Vec3, Fault> {
    if !old.active {
        return Ok(Vec3::ZERO);
    }
    let cosine = old.normal.dot(normal).clamp(-1.0, 1.0);
    if cosine < -0.999 {
        return Err(Fault::Rejected(
            StepFailure::AngularPrediction,
            "a grain contact normal reversed within a substep",
        ));
    }
    let axis = old.normal.cross(normal);
    let value = old.displacement
        + axis.cross(old.displacement)
        + axis.cross(axis.cross(old.displacement)) / (1.0 + cosine);
    let value = tangent(value, normal);
    Ok(value * twist.cos() + normal.cross(value) * twist.sin())
}

struct Response {
    force: Vec3,
    history: History,
    energy: f32,
}

/// Force on the first body. The normal points toward it.
fn contact_law(
    m: &GrainMaterial,
    normal: Vec3,
    velocity: Vec3,
    overlap: f32,
    twist_rate: f32,
    old: &History,
    dt: f32,
) -> Result<Response, Fault> {
    let nonfinite = |message| Err(Fault::Rejected(StepFailure::Nonfinite, message));
    if !twist_rate.is_finite() || !finite(normal) || !finite(velocity) {
        return nonfinite("invalid grain contact");
    }
    if (f64::from(twist_rate) * f64::from(dt)).abs() > 0.5 {
        return Err(Fault::Rejected(
            StepFailure::AngularPrediction,
            "grain contact twist exceeds half a radian",
        ));
    }
    let closing = velocity.dot(normal);
    let slip = velocity - normal * closing;
    let normal_force = (m.normal_stiffness * overlap - m.normal_damping * closing).max(0.0);
    let mut displacement = transport(old, normal, twist_rate * dt)? + slip * dt;
    let trial = displacement * -m.tangent_stiffness - slip * m.tangent_damping;
    let bound = m.friction * normal_force;
    let friction = friction_disk(trial, bound);
    if f64::from(trial.length_squared()) > f64::from(bound) * f64::from(bound) {
        displacement = -(friction + slip * m.tangent_damping) / m.tangent_stiffness;
    }
    // An unloaded contact keeps no shear.
    if normal_force == 0.0 {
        displacement = Vec3::ZERO;
    }
    let force = normal * normal_force + friction;
    let energy = 0.5
        * (m.normal_stiffness * overlap * overlap
            + m.tangent_stiffness * displacement.length_squared());
    if !finite(force) || !finite(displacement) || !energy.is_finite() {
        return nonfinite("a grain contact force overflowed");
    }
    Ok(Response { force, history: History { normal, displacement, active: true }, energy })
}

/// Overlap of a grain with something else. The normal points to the grain.
struct Candidate {
    grain: u32,
    partner: Partner,
    other: u32,
    point: Vec3,
    normal: Vec3,
    overlap: f32,
    region: u32,
    nodes: [u32; 3],
    weights: [f32; 3],
}

/// Everything grains can touch.
pub(crate) struct Surroundings<'a> {
    pub bodies: &'a Bodies,
    pub meshes: &'a Slots<SoftBody>,
}

/// Impulses and stiffness bounds that one kind of body collects.
struct Loads {
    impulse: Vec<Vec3>,
    torque: Vec<Vec3>,
    stiffness: Vec<f64>,
    damping: Vec<f64>,
}

impl Loads {
    fn new(count: usize) -> Self {
        Self {
            impulse: vec![Vec3::ZERO; count],
            torque: vec![Vec3::ZERO; count],
            stiffness: vec![0.0; count],
            damping: vec![0.0; count],
        }
    }

    fn add(&mut self, index: usize, impulse: Vec3, torque: Vec3) {
        self.impulse[index] += impulse;
        self.torque[index] += torque;
    }

    fn stiffen(&mut self, index: usize, stiffness: f64, damping: f64) {
        self.stiffness[index] += stiffness;
        self.damping[index] += damping;
    }

    fn stable(&self, dt: f32, limit: f32) -> bool {
        let (dt, limit) = (f64::from(dt), f64::from(limit));
        self.stiffness.iter().all(|&k| dt * (2.0 * k).sqrt() <= limit)
            && self.damping.iter().all(|&d| dt * 2.0 * d <= limit)
    }
}

/// Impulses the grains return to bodies and mesh nodes.
pub(crate) struct Reactions {
    /// Slot, impulse and angular impulse of dynamic bodies.
    pub bodies: Vec<(u32, Vec3, Vec3)>,
    /// Impulses on the nodes of each mesh slot.
    pub meshes: Vec<Vec<Vec3>>,
}

impl Grains {
    pub fn is_empty(&self) -> bool {
        self.slots.iter().next().is_none()
    }

    /// Check the predicted motion of a grain or something near one.
    fn check_travel(limits: &GrainLimits, length: f32, radius: f32) -> Result<(), Fault> {
        if length.is_finite() && length <= limits.travel * radius {
            Ok(())
        } else {
            unstable("grain or boundary travel needs a smaller substep")
        }
    }

    fn check_start(
        &self,
        around: &Surroundings<'_>,
        limits: &GrainLimits,
        gravity: f32,
        dt: f32,
        smallest: f32,
    ) -> Result<(), Fault> {
        let fall = gravity.abs() * dt;
        for (_, grain) in self.slots.iter() {
            let state = &grain.state;
            Self::check_travel(limits, dt * (state.velocity.length() + fall), state.radius)?;
        }
        for (_, body) in around.bodies.iter() {
            let motion = dt * (body.velocity.length() + body.spin.length() * body.radius);
            let Err(fault) = Self::check_travel(limits, motion, smallest) else { continue };
            // Only motion that can reach a grain matters.
            let reachable = !motion.is_finite()
                || self.slots.iter().any(|(_, grain)| {
                    let state = &grain.state;
                    let reach = body.radius
                        + state.radius
                        + motion
                        + dt * (state.velocity.length() + fall)
                        + fall * dt;
                    body.filter.allows(grain.filter)
                        && (body.position - state.position).length_squared() <= reach * reach
                });
            if reachable {
                return Err(fault);
            }
        }
        for (_, mesh) in around.meshes.iter() {
            for node in &mesh.nodes {
                Self::check_travel(limits, dt * node.velocity.length(), smallest)?;
            }
        }
        Ok(())
    }

    fn radii(&self) -> Option<[f32; 2]> {
        self.slots
            .iter()
            .map(|(_, grain)| [grain.state.radius; 2])
            .reduce(|[low, high], [radius, _]| [low.min(radius), high.max(radius)])
    }

    /// Visit every overlap, grain by grain in slot order.
    fn search(
        &self,
        around: &Surroundings<'_>,
        limits: &GrainLimits,
        statistics: &mut GrainStatistics,
        largest: f32,
        emit: &mut dyn FnMut(&mut GrainStatistics, Candidate) -> Result<(), Fault>,
    ) -> Result<(), Fault> {
        // Cells are as wide as the largest grain, so neighbors touch the 27 around.
        let cell = |p: Vec3| {
            p.to_array().map(|x| (f64::from(x) / f64::from(2.0 * largest)).floor() as i32)
        };
        let mut cells: Vec<_> =
            self.slots.iter().map(|(slot, grain)| (cell(grain.state.position), slot)).collect();
        cells.sort_unstable();
        // Far bodies count as visited, but only near ones are looked at.
        let all = around.bodies.slots.iter().count() as u32;
        let grains = self.slots.iter().map(|(_, grain)| grain.state.position);
        let [low, high] = grains
            .fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[low, high], p| [low.min(p), high.max(p)]);
        let near: Vec<_> = around
            .bodies
            .slots
            .iter()
            .filter(|(_, body)| {
                let reach = 1.001 * (largest + body.radius + COLLISION_MARGIN);
                let gap = body.position - body.position.clamp(low, high);
                !(gap.length_squared() > reach * reach)
            })
            .collect();
        for (index, a) in self.slots.iter() {
            let state = &a.state;
            let at = cell(state.position);
            let mut visits = 0;
            for offset in 0..27 {
                let [x, y, z] = [offset % 3 - 1, offset / 3 % 3 - 1, offset / 9 - 1];
                let key = [at[0] + x, at[1] + y, at[2] + z];
                let start = cells.partition_point(|&entry| entry <= (key, index));
                for &(_, other) in cells[start..].iter().take_while(|(cell, _)| *cell == key) {
                    visits += 1;
                    if visits > limits.neighbors {
                        return exhausted("a grain has too many neighbors");
                    }
                    statistics.candidate_visits += 1;
                    let b = self.slots.get(other).expect("cells hold live grains");
                    if !a.filter.allows(b.filter) {
                        continue;
                    }
                    let delta = state.position - b.state.position;
                    let distance = delta.length();
                    let overlap = state.radius + b.state.radius - distance;
                    if overlap > 0.0 {
                        let normal = if distance > 1e-8 { delta / distance } else { Vec3::X };
                        let candidate = Candidate {
                            grain: index,
                            partner: Partner::Grain,
                            other,
                            point: state.position - normal * (state.radius - 0.5 * overlap),
                            normal,
                            overlap,
                            region: ABSENT,
                            nodes: [ABSENT; 3],
                            weights: [0.0; 3],
                        };
                        emit(statistics, candidate)?;
                    }
                }
            }
            statistics.boundary_visits = statistics.boundary_visits.saturating_add(all);
            if statistics.boundary_visits > limits.boundary_visits {
                return exhausted("too many grain boundary tests");
            }
            for &(slot, body) in &near {
                if !a.filter.allows(body.filter) {
                    continue;
                }
                let reach = state.radius + body.radius + COLLISION_MARGIN;
                if (state.position - body.position).length_squared() > reach * reach {
                    continue;
                }
                let local = rotate(conjugate(body.rotation), state.position - body.position);
                let half = body.size * 0.5;
                let (normal, point, overlap, region) = match body.shape {
                    Shape::Sphere => {
                        let distance = local.length();
                        let normal = if distance > 1e-8 { local / distance } else { Vec3::X };
                        let overlap = state.radius + half.x - distance;
                        (normal, normal * (half.x - 0.5 * overlap), overlap, ABSENT)
                    }
                    Shape::Box => box_contact(local, half, state.radius),
                };
                if overlap > 0.0 {
                    let candidate = Candidate {
                        grain: index,
                        partner: Partner::Body,
                        other: slot,
                        point: body.position + rotate(body.rotation, point),
                        normal: rotate(body.rotation, normal),
                        overlap,
                        region,
                        nodes: [ABSENT; 3],
                        weights: [0.0; 3],
                    };
                    emit(statistics, candidate)?;
                }
            }
            for (slot, mesh) in around.meshes.iter() {
                let description = &mesh.description;
                if description.collision == SoftCollision::Disabled
                    || !a.filter.allows(description.filter)
                {
                    continue;
                }
                for &nodes in &description.surface {
                    count_visit(statistics, limits)?;
                    let corners = nodes.map(|node| mesh.nodes[node as usize].position);
                    let closest = closest_on_triangle(state.position, &corners);
                    let delta = state.position - closest.point;
                    let distance = delta.length();
                    if distance >= state.radius {
                        continue;
                    }
                    let normal =
                        if distance > 1e-8 { delta / distance } else { face_normal(corners) };
                    let length = normal.length();
                    if length < 1e-8 {
                        return exhausted("a grain touches a degenerate triangle");
                    }
                    let candidate = Candidate {
                        grain: index,
                        partner: Partner::Mesh,
                        other: slot,
                        point: closest.point,
                        normal: normal / length,
                        overlap: state.radius - distance,
                        region: ABSENT,
                        nodes,
                        weights: closest.weights,
                    };
                    emit(statistics, candidate)?;
                }
            }
        }
        Ok(())
    }

    fn check_overlap(&self, limits: &GrainLimits, c: &Candidate) -> Result<(), Fault> {
        let radius = |slot| self.slots.get(slot).map_or(0.0, |grain| grain.state.radius);
        let mut smaller = radius(c.grain);
        if c.partner == Partner::Grain {
            smaller = smaller.min(radius(c.other));
        }
        if c.overlap > limits.overlap * smaller {
            return unstable("grain overlap exceeds its limit");
        }
        Ok(())
    }

    /// Find the contacts, evaluate their forces and kick the grains. The
    /// caller applies the reactions.
    pub fn prepare(
        &mut self,
        around: &Surroundings<'_>,
        limits: &GrainLimits,
        gravity: f32,
        dt: f32,
    ) -> Result<Option<Reactions>, Fault> {
        self.statistics = GrainStatistics::default();
        let Some([smallest, largest]) = self.radii() else {
            self.contacts.clear();
            return Ok(None);
        };
        let mut statistics = GrainStatistics { minimum_radius: smallest, ..Default::default() };
        self.check_start(around, limits, gravity, dt, smallest)?;
        let mut grains = Loads::new(self.slots.len());
        let mut bodies = Loads::new(around.bodies.slots.len());
        let mut meshes: Vec<_> = (0..around.meshes.len())
            .map(|slot| Loads::new(around.meshes.get(slot as u32).map_or(0, |m| m.nodes.len())))
            .collect();
        let mut next: Vec<GrainContact> = Vec::new();
        let mut evaluate = |statistics: &mut GrainStatistics, c: Candidate| {
            self.check_overlap(limits, &c)?;
            let grain = self.slots.get(c.grain).expect("candidates are live");
            let mut material = grain.material;
            let mut key = ContactKey {
                grain: [c.grain, self.slots.generation(c.grain)],
                partner: c.partner,
                other: [c.other, 0],
                feature: [c.region, ABSENT, ABSENT],
                side: 0,
            };
            // Velocity and spin of the other side, and its response.
            let mut velocity = Vec3::ZERO;
            let spin;
            let mut response = 0.0f64;
            let inverse = |mass: f32| 1.0 / f64::from(mass);
            match c.partner {
                Partner::Grain => {
                    let other = self.slots.get(c.other).expect("candidates are live");
                    key.other[1] = self.slots.generation(c.other);
                    material = material.mixed(other.material);
                    let state = &other.state;
                    let arm = c.point - state.position;
                    velocity = state.velocity + state.angular_velocity.cross(arm);
                    spin = state.angular_velocity;
                    response = inverse(state.mass)
                        + f64::from(arm.length_squared()) * inverse(state.inertia);
                }
                Partner::Body => {
                    let body = around.bodies.get(c.other);
                    key.other[1] = around.bodies.slots.generation(c.other);
                    material.friction = (material.friction * body.friction).sqrt();
                    velocity = body.velocity_at(c.point);
                    spin = body.spin;
                    if body.mass > 0.0 {
                        let arm = c.point - body.position;
                        response = inverse(body.mass)
                            + f64::from(arm.length_squared()) * inverse(body.moment.min_element());
                    }
                }
                Partner::Mesh => {
                    let mesh = around.meshes.get(c.other).expect("candidates are live");
                    key.other[1] = around.meshes.generation(c.other);
                    let description = &mesh.description;
                    let frictionless = description.collision == SoftCollision::FrictionlessSpheres;
                    material.friction = if frictionless {
                        0.0
                    } else {
                        (material.friction * description.friction).sqrt()
                    };
                    let nodes = c.nodes.map(|node| mesh.nodes[node as usize]);
                    key.feature = [ABSENT; 3];
                    let mut count = 0;
                    for ((node, weight), index) in nodes.iter().zip(c.weights).zip(c.nodes) {
                        velocity += node.velocity * weight;
                        let weight_squared = f64::from(weight) * f64::from(weight);
                        response += weight_squared * f64::from(node.inverse_mass);
                        if weight > 1e-6 {
                            key.feature[count] = index;
                            count += 1;
                        }
                    }
                    key.feature.sort_unstable();
                    if count == 3 {
                        let corners = key.feature.map(|node| mesh.nodes[node as usize].position);
                        key.side = u32::from(face_normal(corners).dot(c.normal) < 0.0);
                    }
                    spin = triangle_spin(&nodes.map(|n| n.position), &nodes.map(|n| n.velocity));
                    // Faces that share the closest point make one contact.
                    let same = |old: &&GrainContact| old.key.grain[0] == c.grain;
                    if next.iter().rev().take_while(same).any(|old| {
                        old.key.partner == Partner::Mesh
                            && old.key.other[0] == c.other
                            && (old.point - c.point).length_squared() < 1e-12
                            && old.history.normal.dot(c.normal) > 0.99999
                    }) {
                        return Ok(());
                    }
                }
            }
            if next.len() >= limits.contacts as usize {
                return exhausted("too many grain contacts");
            }
            let state = &grain.state;
            let arm = c.point - state.position;
            response +=
                inverse(state.mass) + f64::from(arm.length_squared()) * inverse(state.inertia);
            let stiffness =
                response * f64::from(material.normal_stiffness.max(material.tangent_stiffness));
            let damping =
                response * f64::from(material.normal_damping.max(material.tangent_damping));
            let old = match self.contacts.binary_search_by(|contact| contact.key.cmp(&key)) {
                Ok(index) => {
                    statistics.retained_histories += 1;
                    self.contacts[index].history
                }
                Err(_) => History::default(),
            };
            let relative = state.velocity + state.angular_velocity.cross(arm) - velocity;
            let twist = 0.5 * (state.angular_velocity + spin).dot(c.normal);
            let result = contact_law(&material, c.normal, relative, c.overlap, twist, &old, dt)?;
            let impulse = result.force * dt;
            let index = c.grain as usize;
            grains.add(index, impulse, arm.cross(impulse));
            grains.stiffen(index, stiffness, damping);
            let other = c.other as usize;
            let mut fixed = |point: Vec3, impulse: Vec3| {
                statistics.boundary_impulse += impulse;
                statistics.boundary_angular_impulse += point.cross(impulse);
            };
            match c.partner {
                Partner::Grain => {
                    let center = self.slots.get(c.other).map_or(c.point, |b| b.state.position);
                    grains.add(other, -impulse, (c.point - center).cross(-impulse));
                    grains.stiffen(other, stiffness, damping);
                }
                Partner::Body => {
                    let body = around.bodies.get(c.other);
                    if body.mass > 0.0 {
                        bodies.add(other, -impulse, (c.point - body.position).cross(-impulse));
                        bodies.stiffen(other, stiffness, damping);
                    } else {
                        fixed(c.point, -impulse);
                    }
                }
                Partner::Mesh => {
                    let mesh = around.meshes.get(c.other).expect("candidates are live");
                    for (node, weight) in c.nodes.into_iter().zip(c.weights) {
                        let state = &mesh.nodes[node as usize];
                        let part = -impulse * weight;
                        if state.inverse_mass > 0.0 {
                            meshes[other].add(node as usize, part, Vec3::ZERO);
                            if weight > 0.0 {
                                meshes[other].stiffen(node as usize, stiffness, damping);
                            }
                        } else {
                            fixed(state.position, part);
                        }
                    }
                }
            }
            statistics.elastic_energy += result.energy;
            statistics.maximum_overlap = statistics.maximum_overlap.max(c.overlap);
            next.push(GrainContact { key, point: c.point, impulse, history: result.history });
            Ok(())
        };
        self.search(around, limits, &mut statistics, largest, &mut evaluate)?;
        for target in &self.targets {
            let index = target.grain.slot;
            let state = &self.slots.get(index).expect("targets hold live grains").state;
            let arm = rotate(state.rotation, target.local_anchor);
            let point = state.position + arm;
            let delta = target.position - point;
            let velocity = state.velocity + state.angular_velocity.cross(arm);
            let impulse = (delta * target.stiffness - velocity * target.damping) * dt;
            let response = 1.0 / f64::from(state.mass)
                + f64::from(arm.length_squared()) / f64::from(state.inertia);
            grains.add(index as usize, impulse, arm.cross(impulse));
            grains.stiffen(
                index as usize,
                response * f64::from(target.stiffness),
                response * f64::from(target.damping),
            );
            statistics.boundary_impulse -= impulse;
            statistics.boundary_angular_impulse += point.cross(-impulse);
            statistics.elastic_energy += 0.5 * target.stiffness * delta.length_squared();
        }
        if ![&grains, &bodies].into_iter().chain(&meshes).all(|l| l.stable(dt, limits.stability)) {
            return unstable("grain stiffness or damping needs a smaller substep");
        }
        if !statistics.elastic_energy.is_finite() {
            return Err(Fault::Rejected(StepFailure::Nonfinite, "grain energy overflowed"));
        }
        next.sort_by_key(|contact| contact.key);
        statistics.contacts = next.len() as u32;
        self.contacts = next;
        self.statistics = statistics;
        for (slot, grain) in self.slots.iter_mut() {
            let state = &mut grain.state;
            state.velocity += grains.impulse[slot as usize] / state.mass;
            state.angular_velocity += grains.torque[slot as usize] / state.inertia;
        }
        Ok(Some(Reactions {
            bodies: (0..)
                .zip(bodies.impulse.into_iter().zip(bodies.torque))
                .filter(|(slot, _)| around.bodies.slots.get(*slot).is_some_and(|b| b.mass > 0.0))
                .map(|(slot, (impulse, torque))| (slot, impulse, torque))
                .collect(),
            meshes: meshes.into_iter().map(|loads| loads.impulse).collect(),
        }))
    }

    /// Move the grains and check the result.
    pub fn finish(
        &mut self,
        around: &Surroundings<'_>,
        limits: &GrainLimits,
        gravity: f32,
        damping: f32,
        dt: f32,
    ) -> Result<(), Fault> {
        let Some([smallest, largest]) = self.radii() else {
            return Ok(());
        };
        let decay = (-damping * dt).exp();
        for (_, grain) in self.slots.iter_mut() {
            let state = &mut grain.state;
            state.velocity.z += gravity * dt;
            let shift = state.velocity * dt;
            Self::check_travel(limits, shift.length(), state.radius)?;
            state.position += shift;
            state.rotation = predict_rotation(
                Vec3::splat(state.inertia),
                state.rotation,
                state.angular_velocity,
                dt,
            )?;
            state.velocity *= decay;
            state.angular_velocity *= decay;
            if !finite(state.velocity)
                || !finite(state.angular_velocity)
                || !(state.position.abs().max_element() <= 1024.0)
            {
                return Err(Fault::Rejected(StepFailure::Nonfinite, "invalid grain state"));
            }
        }
        for (_, body) in around.bodies.iter().filter(|(_, body)| body.mass > 0.0) {
            let motion = (body.position - body.initial.0).length();
            let Err(fault) = Self::check_travel(limits, motion, smallest) else { continue };
            let reachable = !motion.is_finite()
                || self.slots.iter().any(|(_, grain)| {
                    let radius = grain.state.radius;
                    let reach = body.radius + radius + motion + limits.travel * radius;
                    body.filter.allows(grain.filter)
                        && (body.initial.0 - grain.state.position).length_squared() <= reach * reach
                });
            if reachable {
                return Err(fault);
            }
        }
        for (_, mesh) in around.meshes.iter() {
            for node in &mesh.nodes {
                Self::check_travel(limits, (node.position - node.initial).length(), smallest)?;
            }
        }
        // A retry must not start from deep overlaps, so check them here.
        let mut check = |_: &mut GrainStatistics, c: Candidate| self.check_overlap(limits, &c);
        self.search(around, limits, &mut GrainStatistics::default(), largest, &mut check)
    }
}

fn count_visit(statistics: &mut GrainStatistics, limits: &GrainLimits) -> Result<(), Fault> {
    statistics.boundary_visits += 1;
    if statistics.boundary_visits > limits.boundary_visits {
        return exhausted("too many grain boundary tests");
    }
    Ok(())
}

/// Normal, point, overlap and touched region of a sphere at `local` in a box frame.
fn box_contact(local: Vec3, half: Vec3, radius: f32) -> (Vec3, Vec3, f32, u32) {
    let mut point = local.clamp(-half, half);
    let delta = local - point;
    let distance = delta.length();
    if distance > 1e-8 {
        let normal = delta / distance;
        let overlap = radius - distance;
        let region = (0..3)
            .filter(|&k| local[k].abs() > half[k])
            .fold(0, |region, k| region | 1 << (2 * k + usize::from(local[k] > 0.0)));
        point -= normal * (0.5 * overlap);
        return (normal, point, overlap, region);
    }
    let axis = nearest_face(local, half);
    let mut normal = Vec3::ZERO;
    normal[axis] = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
    let overlap = radius + half[axis] - local[axis].abs();
    point[axis] = normal[axis] * half[axis];
    (normal, point, overlap, 1 << (2 * axis + usize::from(local[axis] >= 0.0)))
}
