//! Sleeping of resting rigid islands, ported from `rigid_activity.hpp`.

use std::collections::HashMap;

use super::{
    avbd::{Bodies, Force, ForceKind, Rigid, Spring, Tuning},
    math::{Quat, Vec3},
    Shape,
};

/// Everything that decides how the rigid bodies move on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rules {
    pub tuning: Tuning,
    pub dt: f32,
    pub linear_velocity: f32,
    pub angular_velocity: f32,
    pub delay: f32,
}

/// The part of a body whose change wakes it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    shape: Shape,
    vectors: [Vec3; 5],
    rotation: Quat,
    scalars: [f32; 3],
}

impl Pose {
    fn new(body: &Rigid) -> Self {
        Self {
            shape: body.shape,
            vectors: [body.position, body.velocity, body.spin, body.size, body.moment],
            rotation: body.rotation,
            scalars: [body.mass, body.friction, body.radius],
        }
    }
}

#[derive(Clone, Debug)]
struct Record {
    generation: u32,
    pose: Pose,
    dynamic: bool,
    active: bool,
    quiet: f64,
    moved_static: bool,
}

/// The inputs of a force whose change wakes its bodies.
#[derive(Clone, Debug, PartialEq)]
enum Inputs {
    Joint([Vec3; 2], [f32; 2]),
    Spring(Spring),
    Contact,
    /// Keeps everything awake.
    Other,
}

#[derive(Clone, Debug, PartialEq)]
struct ForceRecord {
    a: Option<u32>,
    b: u32,
    inputs: Inputs,
}

impl ForceRecord {
    fn new(force: &Force) -> Self {
        let inputs = match &force.kind {
            ForceKind::Joint(joint) => {
                Inputs::Joint(joint.anchors, [joint.linear_stiffness, joint.angular_stiffness])
            }
            ForceKind::Spring(spring) => Inputs::Spring(spring.clone()),
            ForceKind::Manifold(_) => Inputs::Contact,
            _ => Inputs::Other,
        };
        Self { a: force.a, b: force.b, inputs }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Activity {
    rules: Option<Rules>,
    bodies: Vec<Option<Record>>,
    order: Vec<u32>,
    forces: HashMap<u64, ForceRecord>,
    /// Bodies joined to each body.
    links: Vec<Vec<u32>>,
}

impl Activity {
    pub fn is_enabled(&self) -> bool {
        self.rules.is_some()
    }

    pub fn is_active(&self, slot: u32) -> bool {
        !self.is_enabled()
            || self.record(slot).is_some_and(|record| record.active || record.moved_static)
    }

    pub fn awake_count(&self) -> usize {
        self.bodies.iter().flatten().filter(|record| record.dynamic && record.active).count()
    }

    fn record(&self, slot: u32) -> Option<&Record> {
        self.bodies.get(slot as usize)?.as_ref()
    }

    /// Note a contact that appears during the step.
    pub fn link(&mut self, a: u32, b: u32) {
        if self.is_enabled() {
            self.links[a as usize].push(b);
            self.links[b as usize].push(a);
        }
    }

    fn relink(&mut self, count: usize, forces: &[Force]) {
        self.links.clear();
        self.links.resize(count, Vec::new());
        for force in forces {
            if let Some(a) = force.a {
                self.links[a as usize].push(force.b);
                self.links[force.b as usize].push(a);
            }
        }
    }

    /// Compare the world with the last step and wake what was edited.
    pub fn prepare(&mut self, rules: Option<Rules>, bodies: &Bodies, forces: &[Force]) {
        let Some(rules) = rules else {
            *self = Self::default();
            return;
        };
        let mut wake_all = self.rules.is_some_and(|old| old != rules);
        self.rules = Some(rules);
        self.relink(bodies.slots.len(), forces);
        self.bodies.resize(bodies.slots.len(), None);
        for slot in 0..self.bodies.len() {
            let generation = bodies.slots.generation(slot as u32);
            let body = bodies.slots.get(slot as u32);
            let kept = body.is_some()
                && self.bodies[slot].as_ref().is_some_and(|old| old.generation == generation);
            if !kept {
                if let Some(old) = self.bodies[slot].take() {
                    wake_all |= old.dynamic;
                }
            }
            let Some(body) = body else { continue };
            let pose = Pose::new(body);
            let dynamic = body.mass > 0.0;
            match &mut self.bodies[slot] {
                Some(record) => {
                    if record.pose != pose {
                        record.pose = pose;
                        record.dynamic = dynamic;
                        record.moved_static |= !dynamic;
                        self.wake(slot as u32, true);
                    }
                }
                empty => {
                    *empty = Some(Record {
                        generation,
                        pose,
                        dynamic,
                        active: dynamic,
                        quiet: 0.0,
                        moved_static: !dynamic,
                    });
                    wake_all |= dynamic;
                }
            }
        }
        wake_all |= !self.order.is_empty() && self.order != bodies.order;
        self.order.clone_from(&bodies.order);
        let mut old = std::mem::take(&mut self.forces);
        for force in forces {
            let record = ForceRecord::new(force);
            wake_all |= record.inputs == Inputs::Other;
            let before = old.remove(&force.id);
            if before.as_ref() != Some(&record) {
                self.wake_ends(&record);
                if let Some(before) = before {
                    self.wake_ends(&before);
                }
            }
            self.forces.insert(force.id, record);
        }
        for removed in old.into_values() {
            self.wake_ends(&removed);
        }
        if wake_all {
            self.wake_all();
        }
    }

    fn wake_ends(&mut self, force: &ForceRecord) {
        for slot in [force.a, Some(force.b)].into_iter().flatten() {
            self.wake(slot, true);
        }
    }

    fn wake_all(&mut self) {
        for record in self.bodies.iter_mut().flatten().filter(|record| record.dynamic) {
            record.active = true;
            record.quiet = 0.0;
        }
    }

    /// Wake the island of a body. `reset` also restarts islands that are awake.
    pub fn wake(&mut self, slot: u32, reset: bool) {
        let Some(record) = self.record(slot) else { return };
        if !record.dynamic {
            // A moved anchor wakes everything on it without joining the islands.
            for other in self.links[slot as usize].clone() {
                if self.record(other).is_some_and(|record| record.dynamic) {
                    self.wake(other, reset);
                }
            }
            return;
        }
        if record.active && !reset {
            return;
        }
        let mut visited = vec![false; self.bodies.len()];
        for slot in self.island(slot, &mut visited) {
            if let Some(record) = &mut self.bodies[slot as usize] {
                record.active = true;
                record.quiet = 0.0;
            }
        }
    }

    /// Dynamic bodies reachable through forces.
    fn island(&self, root: u32, visited: &mut [bool]) -> Vec<u32> {
        let mut island = Vec::new();
        let mut walk = vec![root];
        while let Some(slot) = walk.pop() {
            if visited[slot as usize] || !self.record(slot).is_some_and(|record| record.dynamic) {
                continue;
            }
            visited[slot as usize] = true;
            island.push(slot);
            walk.extend(&self.links[slot as usize]);
        }
        island
    }

    /// Let islands that stayed slow for long enough fall asleep.
    pub fn accept(&mut self, dt: f64, bodies: &Bodies, forces: &[Force]) {
        let Some(rules) = self.rules else { return };
        self.relink(bodies.slots.len(), forces);
        if forces.iter().any(|force| ForceRecord::new(force).inputs == Inputs::Other) {
            self.wake_all();
        } else {
            let mut visited = vec![false; self.bodies.len()];
            for slot in 0..self.bodies.len() as u32 {
                let island = self.island(slot, &mut visited);
                let moving = island.iter().any(|&slot| {
                    let body = bodies.get(slot);
                    body.velocity.length_squared() > rules.linear_velocity * rules.linear_velocity
                        || body.spin.length_squared()
                            > rules.angular_velocity * rules.angular_velocity
                });
                let quiet = island
                    .iter()
                    .filter_map(|&slot| self.record(slot))
                    .fold(f64::INFINITY, |quiet, record| quiet.min(record.quiet));
                let quiet = if moving { 0.0 } else { quiet + dt };
                for slot in island {
                    if let Some(record) = &mut self.bodies[slot as usize] {
                        record.quiet = quiet;
                        record.active = moving || quiet < f64::from(rules.delay);
                    }
                }
            }
            for record in self.bodies.iter_mut().flatten() {
                record.moved_static = false;
            }
        }
        for (record, body) in self.bodies.iter_mut().zip(bodies.slots.values()) {
            if let (Some(record), Some(body)) = (record, body) {
                record.pose = Pose::new(body);
            }
        }
    }
}
