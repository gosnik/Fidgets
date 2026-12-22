//! XPBD soft bodies with distance and signed-volume constraints, ported from
//! `solvers/deformable.cpp`.

use std::sync::Arc;

use super::{
    math::{finite, friction_disk, tangent, volume, Vec3},
    CollisionFilter,
};
use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftNodeDesc {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Zero fixes the node in place.
    pub mass: f32,
}

impl SoftNodeDesc {
    pub fn new(position: Vec3, mass: f32) -> Self {
        Self { position, velocity: Vec3::ZERO, mass }
    }
}

/// What a soft body's surface touches.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SoftCollision {
    #[default]
    Disabled,
    FrictionlessSpheres,
    FrictionalSpheres,
    /// Boxes and spheres.
    FrictionalShapes,
}

/// Topology and material of a soft body.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftBodyDesc {
    pub nodes: Vec<SoftNodeDesc>,
    pub edges: Vec<[u32; 2]>,
    pub tetrahedra: Vec<[u32; 4]>,
    /// Outward-facing collision triangles.
    pub surface: Vec<[u32; 3]>,
    /// Inverse stiffness in m/N.
    pub edge_compliance: f32,
    pub volume_compliance: f32,
    /// Mixed geometrically with the rigid coefficient.
    pub friction: f32,
    pub collision: SoftCollision,
    pub filter: CollisionFilter,
    /// One value per edge, or empty for `edge_compliance` throughout.
    pub edge_compliances: Vec<f32>,
    /// One value per tetrahedron, or empty for `volume_compliance` throughout.
    pub volume_compliances: Vec<f32>,
}

impl Default for SoftBodyDesc {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            tetrahedra: Vec::new(),
            surface: Vec::new(),
            edge_compliance: 0.0003,
            volume_compliance: 0.0000001,
            friction: 0.6,
            collision: SoftCollision::Disabled,
            filter: CollisionFilter::default(),
            edge_compliances: Vec::new(),
            volume_compliances: Vec::new(),
        }
    }
}

impl SoftBodyDesc {
    /// Rest length and compliance of every edge.
    pub(crate) fn edge_materials(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        self.edges.iter().enumerate().map(|(index, edge)| {
            let [a, b] = edge.map(|node| self.nodes[node as usize].position);
            let compliance = self.edge_compliances.get(index).copied();
            [(b - a).length(), compliance.unwrap_or(self.edge_compliance)]
        })
    }

    /// Rest volume and compliance of every tetrahedron.
    pub(crate) fn volume_materials(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        self.tetrahedra.iter().enumerate().map(|(index, tet)| {
            let corners = tet.map(|node| self.nodes[node as usize].position);
            let compliance = self.volume_compliances.get(index).copied();
            [volume(corners), compliance.unwrap_or(self.volume_compliance)]
        })
    }

    pub fn validate(&self) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidInput(reason));
        let compliance = |value: &f32| value.is_finite() && *value >= 0.0;
        if self.collision != SoftCollision::Disabled && self.surface.is_empty() {
            return invalid("surface contact needs collision triangles");
        }
        if self.nodes.is_empty()
            || !compliance(&self.edge_compliance)
            || !compliance(&self.volume_compliance)
            || !compliance(&self.friction)
        {
            return invalid("invalid soft body material");
        }
        for (values, count) in [
            (&self.edge_compliances, self.edges.len()),
            (&self.volume_compliances, self.tetrahedra.len()),
        ] {
            if !(values.is_empty() || values.len() == count) || !values.iter().all(compliance) {
                return invalid("invalid soft body compliances");
            }
        }
        for node in &self.nodes {
            if !finite(node.position)
                || !finite(node.velocity)
                || !node.mass.is_finite()
                || node.mass < 0.0
                || (node.mass == 0.0 && node.velocity.length_squared() > 0.0)
                || (node.mass > 0.0 && !node.mass.recip().is_finite())
            {
                return invalid("invalid soft body node");
            }
        }
        let distinct = |ids: &[u32]| {
            ids.iter()
                .enumerate()
                .all(|(index, id)| (*id as usize) < self.nodes.len() && !ids[..index].contains(id))
        };
        if !self.edges.iter().all(|ids| distinct(ids))
            || !self.tetrahedra.iter().all(|ids| distinct(ids))
            || !self.surface.iter().all(|ids| distinct(ids))
        {
            return invalid("soft body topology needs distinct existing nodes");
        }
        let area = |face: &[u32; 3]| {
            let [a, b, c] = face.map(|node| self.nodes[node as usize].position);
            (b - a).cross(c - a).length_squared()
        };
        if !self.edge_materials().all(|[rest, _]| rest.is_finite() && rest >= 1e-7)
            || !self.volume_materials().all(|[rest, _]| rest.is_finite() && rest.abs() >= 1e-10)
            || !self.surface.iter().map(area).all(|area| area.is_finite() && area >= 1e-16)
        {
            return invalid("degenerate soft body element");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoftNode {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Position at the start of the interval.
    pub initial: Vec3,
    pub predicted: Vec3,
    pub inverse_mass: f32,
    pub(crate) inertial_velocity: Vec3,
}

/// Pulls a node toward a point with a spring in N/m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeTarget {
    pub node: u32,
    pub position: Vec3,
    pub stiffness: f32,
    /// XPBD multiplier of the last solve.
    pub lambda: Vec3,
}

impl NodeTarget {
    pub fn new(node: u32, position: Vec3, stiffness: f32) -> Self {
        Self { node, position, stiffness, lambda: Vec3::ZERO }
    }
}

/// Keeps an interpolated surface point below a plane, with friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceTarget {
    pub nodes: [u32; 3],
    /// Barycentric weights.
    pub weights: [f32; 3],
    pub normal: Vec3,
    /// Largest allowed coordinate along the normal.
    pub limit: f32,
    pub stiffness: f32,
    pub lambda: f32,
    pub tangent_position: Vec3,
    pub max_tangent_multiplier: f32,
    pub tangent_lambda: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Element<const N: usize> {
    nodes: [u32; N],
    rest: f32,
    lambda: f32,
    compliance: f32,
}

/// CPU soft body. One interval is `predict`, any number of `solve` calls from
/// the same prediction, then `finish`.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftBody {
    pub(crate) description: Arc<SoftBodyDesc>,
    pub(crate) nodes: Vec<SoftNode>,
    edges: Vec<Element<2>>,
    tetrahedra: Vec<Element<4>>,
}

fn elements<const N: usize>(
    nodes: &[[u32; N]],
    materials: impl Iterator<Item = [f32; 2]>,
) -> Vec<Element<N>> {
    nodes
        .iter()
        .zip(materials)
        .map(|(&nodes, [rest, compliance])| Element { nodes, rest, lambda: 0.0, compliance })
        .collect()
}

impl SoftBody {
    pub fn new(description: SoftBodyDesc) -> Result<Self, Error> {
        description.validate()?;
        Ok(Self {
            nodes: description
                .nodes
                .iter()
                .map(|node| SoftNode {
                    position: node.position,
                    velocity: node.velocity,
                    initial: node.position,
                    predicted: node.position,
                    inverse_mass: if node.mass > 0.0 { 1.0 / node.mass } else { 0.0 },
                    inertial_velocity: Vec3::ZERO,
                })
                .collect(),
            edges: elements(&description.edges, description.edge_materials()),
            tetrahedra: elements(&description.tetrahedra, description.volume_materials()),
            description: Arc::new(description),
        })
    }

    pub fn nodes(&self) -> &[SoftNode] {
        &self.nodes
    }

    pub fn description(&self) -> &SoftBodyDesc {
        &self.description
    }

    pub fn is_finite(&self) -> bool {
        self.nodes.iter().all(|node| {
            finite(node.position)
                && finite(node.velocity)
                && finite(node.predicted)
                && finite(node.inertial_velocity)
        }) && self.edges.iter().all(|edge| edge.lambda.is_finite())
            && self.tetrahedra.iter().all(|tet| tet.lambda.is_finite())
    }

    /// Start an interval. Forces act once, before the constraints.
    pub fn predict(
        &mut self,
        dt: f32,
        gravity: Vec3,
        forces: Option<&[Vec3]>,
    ) -> Result<(), Error> {
        if !(dt > 0.0 && dt.is_finite()) || !finite(gravity) {
            return Err(Error::InvalidInput("invalid soft body timestep or gravity"));
        }
        if let Some(forces) = forces {
            if forces.len() != self.nodes.len() || !forces.iter().all(|&force| finite(force)) {
                return Err(Error::InvalidInput("soft bodies take one finite force per node"));
            }
        }
        for (index, node) in self.nodes.iter_mut().enumerate() {
            let mut velocity = node.velocity;
            node.initial = node.position;
            node.predicted = node.position;
            node.inertial_velocity = Vec3::ZERO;
            if node.inverse_mass > 0.0 {
                if let Some(forces) = forces {
                    velocity += forces[index] * (dt * node.inverse_mass);
                }
                node.inertial_velocity = velocity + gravity * dt;
                node.predicted += velocity * dt;
                node.predicted += gravity * (dt * dt);
            }
            node.position = node.predicted;
        }
        Ok(())
    }

    /// Project the constraints from the prediction with fresh multipliers.
    pub fn solve(
        &mut self,
        dt: f32,
        iterations: u32,
        targets: &mut [NodeTarget],
        contacts: &mut [SurfaceTarget],
    ) -> Result<(), Error> {
        if !(dt > 0.0 && dt.is_finite()) || iterations < 1 {
            return Err(Error::InvalidInput("invalid soft body solve"));
        }
        let count = self.nodes.len();
        let missing = |node: u32| node as usize >= count;
        let positive = |value: f32| value.is_finite() && value > 0.0;
        if targets.iter().any(|target| {
            missing(target.node) || !finite(target.position) || !positive(target.stiffness)
        }) {
            return Err(Error::InvalidInput("invalid soft body target"));
        }
        for contact in contacts.iter_mut() {
            let sum = contact.weights.iter().fold(0.0, |sum, weight| sum + weight);
            if contact.nodes.into_iter().any(missing)
                || !contact.weights.iter().all(|weight| weight.is_finite() && *weight >= 0.0)
                || !finite(contact.normal)
                || (contact.normal.length_squared() - 1.0).abs() > 1e-4
                || (sum - 1.0).abs() > 1e-4
                || !contact.limit.is_finite()
                || !positive(contact.stiffness)
                || !finite(contact.tangent_position)
                || !contact.max_tangent_multiplier.is_finite()
                || contact.max_tangent_multiplier < 0.0
            {
                return Err(Error::InvalidInput("invalid soft body contact"));
            }
            contact.lambda = 0.0;
            contact.tangent_lambda = Vec3::ZERO;
        }
        for node in &mut self.nodes {
            node.position = node.predicted;
        }
        self.reset_multipliers();
        for target in targets.iter_mut() {
            target.lambda = Vec3::ZERO;
        }
        for _ in 0..iterations {
            self.project_elements(dt);
            for target in targets.iter_mut() {
                let node = &mut self.nodes[target.node as usize];
                let alpha = 1.0 / (target.stiffness * dt * dt);
                let step = (-(node.position - target.position) - target.lambda * alpha)
                    / (node.inverse_mass + alpha);
                target.lambda += step;
                node.position += step * node.inverse_mass;
            }
            for contact in contacts.iter_mut() {
                self.project_contact(dt, contact);
            }
        }
        Ok(())
    }

    pub(crate) fn reset_multipliers(&mut self) {
        for edge in &mut self.edges {
            edge.lambda = 0.0;
        }
        for tet in &mut self.tetrahedra {
            tet.lambda = 0.0;
        }
    }

    /// One pass over all edges, then all tetrahedra.
    pub(crate) fn project_elements(&mut self, dt: f32) {
        let nodes = &mut self.nodes;
        for edge in &mut self.edges {
            let [a, b] = edge.nodes.map(|node| nodes[node as usize]);
            let delta = b.position - a.position;
            let length = delta.length();
            let alpha = edge.compliance / (dt * dt);
            let response = a.inverse_mass + b.inverse_mass + alpha;
            if length < 1e-7 || response <= 0.0 {
                continue;
            }
            let step = (-(length - edge.rest) - alpha * edge.lambda) / response;
            edge.lambda += step;
            nodes[edge.nodes[0] as usize].position -= delta * (a.inverse_mass * step / length);
            nodes[edge.nodes[1] as usize].position += delta * (b.inverse_mass * step / length);
        }
        for tet in &mut self.tetrahedra {
            let corners = tet.nodes.map(|node| nodes[node as usize].position);
            let gradients = volume_gradients(corners);
            let alpha = tet.compliance / (dt * dt);
            let mut response = alpha;
            for (node, gradient) in tet.nodes.iter().zip(gradients) {
                response += nodes[*node as usize].inverse_mass * gradient.length_squared();
            }
            if response <= 0.0 {
                continue;
            }
            let step = (-(volume(corners) - tet.rest) - alpha * tet.lambda) / response;
            tet.lambda += step;
            for (node, gradient) in tet.nodes.iter().zip(gradients) {
                let node = &mut nodes[*node as usize];
                node.position += gradient * (node.inverse_mass * step);
            }
        }
    }

    fn project_contact(&mut self, dt: f32, contact: &mut SurfaceTarget) {
        let nodes = &mut self.nodes;
        let mut point = Vec3::ZERO;
        let alpha = 1.0 / (contact.stiffness * dt * dt);
        let mut response = alpha;
        for (node, weight) in contact.nodes.iter().zip(contact.weights) {
            let node = &nodes[*node as usize];
            point += node.position * weight;
            response += node.inverse_mass * weight * weight;
        }
        let gap = contact.limit - point.dot(contact.normal);
        let next = (contact.lambda + (-gap - alpha * contact.lambda) / response).max(0.0);
        let step = next - contact.lambda;
        contact.lambda = next;
        for (node, weight) in contact.nodes.iter().zip(contact.weights) {
            let node = &mut nodes[*node as usize];
            node.position -= contact.normal * (node.inverse_mass * weight * step);
        }
        if contact.max_tangent_multiplier > 0.0 {
            // The normal correction has no tangential part, so the point and
            // response above still hold.
            let error = tangent(point - contact.tangent_position, contact.normal);
            let next = friction_disk(
                contact.tangent_lambda + (-error - contact.tangent_lambda * alpha) / response,
                contact.max_tangent_multiplier,
            );
            let step = next - contact.tangent_lambda;
            contact.tangent_lambda = next;
            for (node, weight) in contact.nodes.iter().zip(contact.weights) {
                let node = &mut nodes[*node as usize];
                node.position += step * (node.inverse_mass * weight);
            }
        }
    }

    /// Reconstruct velocities at the end of an interval.
    pub fn finish(&mut self, dt: f32, damping: f32) -> Result<(), Error> {
        if !(dt > 0.0 && dt.is_finite()) || !(damping >= 0.0 && damping.is_finite()) {
            return Err(Error::InvalidInput("invalid soft body velocity update"));
        }
        let decay = (-damping * dt).exp();
        for node in &mut self.nodes {
            node.velocity =
                (node.inertial_velocity + (node.position - node.predicted) / dt) * decay;
        }
        Ok(())
    }
}

/// Derivatives of the signed volume with respect to each corner.
pub(crate) fn volume_gradients([a, b, c, d]: [Vec3; 4]) -> [Vec3; 4] {
    let second = (c - a).cross(d - a) / 6.0;
    let third = (d - a).cross(b - a) / 6.0;
    let fourth = (b - a).cross(c - a) / 6.0;
    [-second - third - fourth, second, third, fourth]
}
