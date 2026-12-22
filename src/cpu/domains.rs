//! Coupling of rigid and soft bodies through attachments and surface contacts,
//! ported from `PhysicsWorld::solve_domains`.

use super::{
    avbd::{Bodies, Force, ForceKind, RigidStep, SurfacePenalty},
    bvh::{Bounds, BoundsTree},
    math::{conjugate, friction_disk, rotate, tangent, Vec3},
    triangle::{
        box_triangle, closest_on_triangle, face_normal, sweep_sphere, swept_bounds_overlap,
        BoxTriangleContact, SurfacePoint,
    },
    world::{since, State},
    CollisionStatistics, CouplingStatus, Fault, Motion, NodeTarget, PhysicsWorld, Shape, Slots,
    SoftBody, SoftCollision, StepFailure, SurfaceTarget,
};
use crate::Error;

/// Distance at which surfaces start to interact.
const MARGIN: f32 = 0.01;

/// Fastens a soft body node to the anchor of an attachment force.
#[derive(Clone, Debug)]
pub(super) struct Attachment {
    pub force: u64,
    pub mesh: u32,
    pub node: u32,
    /// Scaled multiplier of the interface.
    pub dual: Vec3,
    pub penalty: f32,
}

impl Attachment {
    pub fn penalty(inverse_mass: f32, body_mass: f32, dt: f32) -> Result<f32, Error> {
        let mass = 1.0 / inverse_mass;
        let mass = if body_mass > 0.0 { (mass * body_mass).sqrt() } else { mass };
        let penalty = mass / (dt * dt);
        if penalty.is_finite() && penalty > 0.0 {
            Ok(penalty)
        } else {
            Err(Error::InvalidInput("attachment stiffness is out of range"))
        }
    }
}

/// A contact between a rigid body and a soft surface.
#[derive(Clone, Debug)]
pub(super) struct SurfaceContact {
    pub id: u64,
    pub force: u64,
    pub body: u32,
    pub mesh: u32,
    /// Touched nodes in ascending order, then `u32::MAX`.
    pub feature: [u32; 3],
    pub side: u32,
    pub rigid_feature: u32,
    /// The touched triangle.
    nodes: [u32; 3],
    weights: [f32; 3],
    /// Surface point before the last soft solve.
    before: Vec3,
    pub age: u64,
    seen: bool,
}

impl SurfaceContact {
    fn point(&self, meshes: &Slots<SoftBody>) -> Vec3 {
        let nodes = &meshes.get(self.mesh).expect("contacts hold live meshes").nodes;
        self.nodes
            .iter()
            .zip(self.weights)
            .fold(Vec3::ZERO, |sum, (node, weight)| sum + nodes[*node as usize].position * weight)
    }
}

fn surface<'a>(step: &'a mut RigidStep<'_>, id: u64) -> &'a mut SurfacePenalty {
    match &mut step.force_mut(id).kind {
        ForceKind::Surface(surface) => surface,
        _ => unreachable!("surface contacts own a surface force"),
    }
}

fn nonfinite<T>(message: &'static str) -> Result<T, Fault> {
    Err(Fault::Rejected(StepFailure::Nonfinite, message))
}

/// Settings of the contact search.
struct Search {
    dt: f32,
    warm_starting: bool,
}

/// Contacts with their identities.
struct Contacts<'a> {
    list: &'a mut Vec<SurfaceContact>,
    next_id: &'a mut u64,
    next_force: &'a mut u64,
    statistics: &'a mut CollisionStatistics,
}

impl PhysicsWorld {
    pub(super) fn solve_domains(&mut self, dt: f32) -> Result<(), Fault> {
        self.state.coupling = CouplingStatus::default();
        self.state.statistics = CollisionStatistics::default();
        if self.state.meshes.count() == 0 {
            return self.solve_rigid(dt);
        }
        let gravity = Vec3::new(0.0, 0.0, self.config.gravity);
        for (_, mesh) in self.state.meshes.iter_mut() {
            mesh.predict(dt, gravity, None)?;
        }
        let start = self.clock();
        self.state.activity.prepare(None, &self.state.bodies, &self.state.forces);
        for attachment in &mut self.state.attachments {
            let mesh = self.state.meshes.get(attachment.mesh).expect("attached meshes are live");
            let index = super::avbd::find_force(&self.state.forces, attachment.force)
                .expect("attachments own a force");
            let force = &mut self.state.forces[index];
            let mass = self.state.bodies.get(force.b).mass;
            let inverse_mass = mesh.nodes[attachment.node as usize].inverse_mass;
            attachment.dual = Vec3::ZERO;
            attachment.penalty = Attachment::penalty(inverse_mass, mass, dt)?;
            if let ForceKind::Attachment(joint) = &mut force.kind {
                joint.linear_stiffness = attachment.penalty;
            }
        }
        self.find_rigid_contacts();
        let tuning = self.tuning();
        let State {
            bodies,
            forces,
            next_force,
            meshes,
            attachments,
            surface_contacts,
            next_contact,
            coupling,
            statistics,
            ..
        } = &mut self.state;
        let everything = |_: u32| true;
        let mut step = RigidStep::begin(tuning, dt, bodies, forces, &everything)?;
        let search = Search { dt, warm_starting: self.surface_warm_starting };
        for contact in surface_contacts.iter_mut() {
            contact.seen = false;
        }
        let mut contacts =
            Contacts { list: surface_contacts, next_id: next_contact, next_force, statistics };
        for (slot, mesh) in meshes.iter() {
            let tree = &mut self.surface_trees[slot as usize];
            search.collide_mesh(&mut step, &mut contacts, tree, slot, mesh)?;
        }
        let ended: Vec<_> =
            surface_contacts.iter().filter(|c| !c.seen).map(|contact| contact.force).collect();
        surface_contacts.retain(|contact| contact.seen);
        if !ended.is_empty() {
            step.forces.retain(|force| !ended.contains(&force.id));
        }
        step.refresh(&everything);
        self.profile.collision += since(start);

        let coupled = !attachments.is_empty() || !surface_contacts.is_empty();
        let budget = if coupled { self.coupling_iterations } else { 1 };
        let tolerance = self.coupling_tolerance;
        coupling.converged = !coupled;
        let mut targets: Vec<Vec<NodeTarget>> = vec![Vec::new(); meshes.len()];
        let mut planes: Vec<Vec<SurfaceTarget>> = vec![Vec::new(); meshes.len()];
        for iteration in 0..budget {
            // Rigid bodies see the surface as it is now.
            for attachment in attachments.iter() {
                let mesh = meshes.get(attachment.mesh).expect("attached meshes are live");
                let node = mesh.nodes[attachment.node as usize].position;
                if let ForceKind::Attachment(joint) = &mut step.force_mut(attachment.force).kind {
                    joint.anchors[0] = node - attachment.dual;
                }
            }
            for contact in surface_contacts.iter_mut() {
                contact.before = contact.point(meshes);
                surface(&mut step, contact.force).surface = contact.before;
            }
            let start = self.policy.profiling.then(super::world::Instant::now);
            for _ in 0..tuning.iterations {
                self.profile.iterations += 1;
                step.iterate();
            }
            self.profile.solve += since(start);

            // Soft bodies then see the rigid bodies as moving planes.
            targets.iter_mut().for_each(Vec::clear);
            planes.iter_mut().for_each(Vec::clear);
            for contact in surface_contacts.iter() {
                let force = surface(&mut step, contact.force).clone();
                let body = step.bodies.get(contact.body);
                planes[contact.mesh as usize].push(SurfaceTarget {
                    nodes: contact.nodes,
                    weights: contact.weights,
                    normal: force.normal,
                    limit: force.plane_limit(body) + force.dual,
                    stiffness: force.penalty,
                    lambda: 0.0,
                    tangent_position: force.initial_surface
                        + force.rigid_displacement(body)
                        + force.tangent_dual,
                    max_tangent_multiplier: force.friction_bound() * force.penalty * dt * dt,
                    tangent_lambda: Vec3::ZERO,
                });
            }
            for attachment in attachments.iter() {
                let position = anchor(&step, attachment) + attachment.dual;
                targets[attachment.mesh as usize].push(NodeTarget::new(
                    attachment.node,
                    position,
                    attachment.penalty,
                ));
            }
            for target in self.node_targets.iter().filter(|target| target.stiffness > 0.0) {
                targets[target.mesh.slot as usize].push(NodeTarget::new(
                    target.node,
                    target.position,
                    target.stiffness,
                ));
            }
            let node = |meshes: &Slots<SoftBody>, attachment: &Attachment| {
                let mesh = meshes.get(attachment.mesh).expect("attached meshes are live");
                mesh.nodes[attachment.node as usize].position
            };
            let before: Vec<_> = attachments.iter().map(|a| node(meshes, a)).collect();
            for (slot, mesh) in meshes.iter_mut() {
                let slot = slot as usize;
                mesh.solve(dt, tuning.iterations, &mut targets[slot], &mut planes[slot])?;
            }

            let (mut error, mut update) = (0.0f32, 0.0f32);
            for contact in surface_contacts.iter() {
                let point = contact.point(meshes);
                let body = step.bodies.get(contact.body).clone();
                let force = surface(&mut step, contact.force);
                let gap = force.gap(&body, point);
                if !gap.is_finite() || !point.is_finite() {
                    return nonfinite("a surface contact became nonfinite");
                }
                force.dual = (force.dual + gap).min(0.0);
                let next = friction_disk(
                    force.tangent_dual + force.slip(&body, point),
                    force.friction_bound(),
                );
                if !next.is_finite() {
                    return nonfinite("surface friction became nonfinite");
                }
                error = error.max((next - force.tangent_dual).length());
                force.tangent_dual = next;
                error = error.max(gap.min(-force.dual).abs());
                update = update.max((point - contact.before).length());
            }
            for (attachment, before) in attachments.iter_mut().zip(before) {
                let position = node(meshes, attachment);
                let gap = anchor(&step, attachment) - position;
                if !gap.is_finite() || !position.is_finite() {
                    return nonfinite("an attachment became nonfinite");
                }
                attachment.dual += gap;
                error = error.max(gap.length());
                update = update.max((position - before).length());
            }
            coupling.iterations = iteration + 1;
            coupling.error = error;
            coupling.update_error = update;
            if iteration > 0 && error < tolerance && update < tolerance {
                coupling.converged = true;
                break;
            }
        }
        if coupled && tolerance == 0.0 {
            coupling.converged = coupling.error < 1e-6 && coupling.update_error < 1e-6;
        }
        for contact in surface_contacts.iter() {
            surface(&mut step, contact.force).surface = contact.point(meshes);
        }
        step.finish();
        for (_, mesh) in meshes.iter_mut() {
            mesh.finish(dt, self.config.damping)?;
        }
        Ok(())
    }
}

/// World position of the rigid end of an attachment.
fn anchor(step: &RigidStep<'_>, attachment: &Attachment) -> Vec3 {
    let force = step.force(attachment.force);
    let ForceKind::Attachment(joint) = &force.kind else {
        unreachable!("attachments own an attachment force")
    };
    step.bodies.get(force.b).to_world(joint.anchors[1])
}

/// Motion of a body's center in this substep.
struct Path {
    start: Vec3,
    end: Vec3,
}

impl Search {
    fn collide_mesh(
        &self,
        step: &mut RigidStep<'_>,
        contacts: &mut Contacts<'_>,
        tree: &mut BoundsTree,
        slot: u32,
        mesh: &SoftBody,
    ) -> Result<(), Fault> {
        let description = &mesh.description;
        if description.collision == SoftCollision::Disabled {
            return Ok(());
        }
        let bounds: Vec<_> = description
            .surface
            .iter()
            .map(|face| {
                let [a, b, c] = face.map(|node| {
                    let node = &mesh.nodes[node as usize];
                    Bounds::moving_sphere(node.initial, node.predicted, 0.0)
                });
                a.merge(b).merge(c)
            })
            .collect();
        tree.update(&bounds);
        contacts.statistics.surface_triangles += bounds.len();
        let mut faces = Vec::new();
        for body_slot in 0..step.bodies.slots.len() as u32 {
            let Some(body) = step.bodies.slots.get(body_slot) else { continue };
            let boxes = description.collision == SoftCollision::FrictionalShapes;
            if (body.shape != Shape::Sphere && !boxes) || !body.filter.allows(description.filter) {
                continue;
            }
            let end = if body.mass > 0.0 { body.inertial.0 } else { body.position };
            let mut start = body.initial.0;
            if body.motion == Motion::Kinematic {
                start -= body.velocity * self.dt;
            }
            let path = Path { start, end };
            tree.query(&Bounds::moving_sphere(start, end, body.radius + MARGIN), &mut faces);
            contacts.statistics.surface_candidates += faces.len();
            for &face in &faces {
                let face = description.surface[face as usize];
                let patches =
                    touch_face(step.bodies, body_slot, &path, mesh, face, contacts.statistics)?;
                for patch in &patches {
                    self.add(step, contacts, [body_slot, slot], mesh, face, patch)?;
                }
            }
        }
        Ok(())
    }

    /// Create or refresh the contact of one patch.
    fn add(
        &self,
        step: &mut RigidStep<'_>,
        contacts: &mut Contacts<'_>,
        [body_slot, mesh_slot]: [u32; 2],
        mesh: &SoftBody,
        face: [u32; 3],
        patch: &BoxTriangleContact,
    ) -> Result<(), Fault> {
        let body = step.bodies.get(body_slot).clone();
        let SurfacePoint { point, weights } = patch.surface;
        let normal = patch.normal;
        let corners = face.map(|node| mesh.nodes[node as usize]);
        let inverse_mass = corners
            .iter()
            .zip(weights)
            .fold(0.0, |sum, (node, weight)| sum + node.inverse_mass * weight * weight);
        if inverse_mass == 0.0 && body.mass == 0.0 {
            return Ok(());
        }
        let mut feature = [u32::MAX; 3];
        let mut count = 0;
        for (node, _) in face.iter().zip(weights).filter(|(_, weight)| *weight > 1e-6) {
            feature[count] = *node;
            count += 1;
        }
        feature.sort_unstable();
        let mut side = 0;
        if count == 3 {
            let corners = feature.map(|node| mesh.nodes[node as usize].predicted);
            side = u32::from(face_normal(corners).dot(normal) < 0.0);
        }
        // Triangles that share the closest point make one contact.
        let pair =
            |contact: &SurfaceContact| contact.body == body_slot && contact.mesh == mesh_slot;
        for contact in contacts.list.iter().filter(|contact| contact.seen && pair(contact)) {
            let force = surface(step, contact.force);
            if (force.surface - point).length_squared() < 1e-12
                && force.normal.dot(normal) > 0.99999
            {
                return Ok(());
            }
        }
        let mut mass = if inverse_mass > 0.0 { 1.0 / inverse_mass } else { body.mass };
        if body.mass > 0.0 && inverse_mass > 0.0 {
            mass = (mass * body.mass).sqrt();
        }
        let penalty = mass / (self.dt * self.dt);
        if !(penalty.is_finite() && penalty > 0.0) {
            return Err(Error::InvalidInput("surface contact stiffness is out of range").into());
        }
        let index = contacts.list.iter().position(|contact| {
            pair(contact)
                && contact.feature == feature
                && contact.side == side
                && contact.rigid_feature == patch.feature
        });
        let index = match index {
            Some(index) if contacts.list[index].seen => return Ok(()),
            Some(index) => index,
            None => {
                *contacts.next_id += 1;
                *contacts.next_force += 1;
                let force = *contacts.next_force;
                let kind = ForceKind::Surface(SurfacePenalty::default());
                step.forces.push(Force { id: force, a: None, b: body_slot, kind });
                contacts.list.push(SurfaceContact {
                    id: *contacts.next_id,
                    force,
                    body: body_slot,
                    mesh: mesh_slot,
                    feature,
                    side,
                    rigid_feature: patch.feature,
                    nodes: face,
                    weights,
                    before: Vec3::ZERO,
                    age: 0,
                    seen: false,
                });
                contacts.list.len() - 1
            }
        };
        let contact = &mut contacts.list[index];
        let force = surface(step, contact.force);
        let cosine = force.normal.dot(normal);
        let mut dual = 0.0;
        let mut tangent_dual = Vec3::ZERO;
        if self.warm_starting
            && contact.age > 0
            && force.dual < 0.0
            && cosine > 0.5
            && (force.surface - point).length_squared() < body.radius * body.radius * 0.25
        {
            let scale = 0.8 * force.penalty / penalty;
            dual = force.dual * scale;
            // Turn the friction force with the contact plane.
            let axis = force.normal.cross(normal);
            let old = force.tangent_dual;
            tangent_dual =
                (old + axis.cross(old) + axis.cross(axis.cross(old)) / (1.0 + cosine)) * scale;
            contacts.statistics.warm_started_contacts += 1;
        }
        let sphere = body.shape == Shape::Sphere;
        let frictionless = mesh.description.collision == SoftCollision::FrictionlessSpheres;
        *force = SurfacePenalty {
            normal,
            surface: point,
            radius: if sphere { body.radius } else { 0.0 },
            penalty,
            dual,
            initial_surface: corners
                .iter()
                .zip(weights)
                .fold(Vec3::ZERO, |sum, (node, weight)| sum + node.initial * weight),
            local_point: patch.local_point,
            tangent_dual: Vec3::ZERO,
            prescribed_displacement: Vec3::ZERO,
            friction: if frictionless {
                0.0
            } else {
                mesh.description.friction.sqrt() * body.friction.sqrt()
            },
        };
        force.tangent_dual = friction_disk(tangent(tangent_dual, normal), force.friction_bound());
        if body.motion == Motion::Kinematic {
            let arm = if sphere {
                -normal * body.radius
            } else {
                rotate(body.rotation, patch.local_point)
            };
            force.prescribed_displacement = (body.velocity + body.spin.cross(arm)) * self.dt;
        }
        contact.nodes = face;
        contact.weights = weights;
        contact.seen = true;
        contact.age += 1;
        Ok(())
    }
}

/// Contacts of a body with one triangle at the predicted positions.
fn touch_face(
    bodies: &Bodies,
    slot: u32,
    path: &Path,
    mesh: &SoftBody,
    face: [u32; 3],
    statistics: &mut CollisionStatistics,
) -> Result<Vec<BoxTriangleContact>, Fault> {
    let body = bodies.get(slot);
    let corners = face.map(|node| mesh.nodes[node as usize].predicted);
    let initial = face.map(|node| mesh.nodes[node as usize].initial);
    let reach = body.radius + MARGIN;
    if !swept_bounds_overlap([path.start, path.end], reach, &initial, &corners) {
        return Ok(Vec::new());
    }
    if body.shape != Shape::Sphere {
        let rotation = if body.mass > 0.0 { body.inertial.1 } else { body.rotation };
        return box_triangle(path.end, rotation, body.size * 0.5, &corners);
    }
    let mut hit = closest_on_triangle(path.end, &corners);
    let delta = path.end - hit.point;
    let distance = delta.length();
    let old_delta = path.start - closest_on_triangle(path.start, &initial).point;
    let mut normal = if distance > 1e-7 { delta / distance } else { face_normal(corners) };
    let mut swept = false;
    if old_delta.length() > reach {
        let trace = sweep_sphere([path.start, path.end], &initial, &corners, body.radius)?;
        if let Some((surface, sweep_normal)) = trace {
            swept = true;
            normal = sweep_normal;
            hit.weights = surface.weights;
            hit.point = corners
                .iter()
                .zip(hit.weights)
                .fold(Vec3::ZERO, |sum, (corner, weight)| sum + *corner * weight);
            statistics.swept_contacts += 1;
        } else if distance > reach {
            return Ok(Vec::new());
        }
    }
    let length = normal.length();
    if length < 1e-7 {
        return Ok(Vec::new());
    }
    normal /= length;
    if !swept && normal.dot(old_delta) < 0.0 {
        normal = -normal;
    }
    Ok(vec![BoxTriangleContact {
        local_point: rotate(conjugate(body.initial.1), -normal * body.radius),
        normal,
        surface: hit,
        feature: 0,
    }])
}
