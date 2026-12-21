//! Translation-only AVBD distance blocks, ported from `avbd_cord.cpp`, which
//! adapts AVBD Demo3D:
//!
//! Copyright (c) 2026 Chris Giles
//!
//! Permission to use, copy, modify, distribute and sell this software
//! and its documentation for any purpose is hereby granted without fee,
//! provided that the above copyright notice appear in all copies.
//! Chris Giles makes no representations about the suitability
//! of this software for any purpose.
//! It is provided "as is" without express or implied warranty.

use super::math::Vec3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CordNode {
    pub position: Vec3,
    pub mass: f32,
    pub initial: Vec3,
    pub velocity: Vec3,
    pub inertial: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CordEdge {
    pub lambda: f32,
    pub penalty: f32,
    /// Constraint error at the start of the step.
    pub error: f32,
    pub rest: f32,
}

/// A cord of 33 point masses between two fixed ends.
#[derive(Clone, Debug, PartialEq)]
pub struct AvbdCord {
    pub(crate) nodes: [CordNode; Self::COUNT],
    pub(crate) edges: [CordEdge; Self::COUNT - 1],
    /// Pulls the middle node here.
    pub target: Option<Vec3>,
}

impl Default for AvbdCord {
    fn default() -> Self {
        let nodes = std::array::from_fn(|index| {
            let position = Vec3::new(-2.4 + 0.15 * index as f32, 0.0, 2.8);
            CordNode {
                position,
                mass: if index == 0 || index == Self::COUNT - 1 { 0.0 } else { 0.1 },
                initial: position,
                velocity: Vec3::ZERO,
                inertial: position,
            }
        });
        let edge = CordEdge { lambda: 0.0, penalty: 1.0, error: 0.0, rest: 0.1545 };
        Self { nodes, edges: [edge; Self::COUNT - 1], target: None }
    }
}

impl AvbdCord {
    pub const COUNT: usize = 33;
    pub const ITERATIONS: usize = 12;
    pub const DT: f32 = 1.0 / 120.0;
    /// Stiffness of the pull on the middle node in N/m.
    pub const GRAB_STIFFNESS: f32 = 300.0;
    const ALPHA: f32 = 0.95;

    pub fn position(&self, index: usize) -> Vec3 {
        self.nodes[index].position
    }

    pub fn velocity(&self, index: usize) -> Vec3 {
        self.nodes[index].velocity
    }

    fn span(&self, edge: usize) -> Vec3 {
        self.nodes[edge].position - self.nodes[edge + 1].position
    }

    pub fn step(&mut self) {
        for index in 0..self.edges.len() {
            let length = self.span(index).length();
            let edge = &mut self.edges[index];
            edge.lambda *= Self::ALPHA * 0.99;
            edge.penalty = (edge.penalty * 0.99).clamp(1.0, 1e6);
            edge.error = length - edge.rest;
        }
        let decay = (-0.2 * Self::DT).exp();
        for node in &mut self.nodes {
            node.initial = node.position;
            if node.mass == 0.0 {
                continue;
            }
            let velocity = node.velocity * decay;
            node.inertial = node.position
                + velocity * Self::DT
                + Vec3::new(0.0, 0.0, -4.0) * (Self::DT * Self::DT);
            node.position = node.inertial;
        }
        for _ in 0..Self::ITERATIONS {
            for color in 0..2 {
                for index in (color..Self::COUNT).step_by(2) {
                    self.solve_node(index);
                }
            }
            for index in 0..self.edges.len() {
                let length = self.span(index).length();
                let edge = &mut self.edges[index];
                let residual = length - edge.rest - Self::ALPHA * edge.error;
                edge.lambda += edge.penalty * residual;
                edge.penalty = (edge.penalty + residual.abs() * 5000.0).min(1e6);
            }
        }
        for node in &mut self.nodes {
            node.velocity = (node.position - node.initial) * (1.0 / Self::DT);
        }
    }

    fn solve_node(&mut self, index: usize) {
        let node = self.nodes[index];
        if node.mass == 0.0 {
            return;
        }
        let inertia = node.mass / (Self::DT * Self::DT);
        let mut force_sum = (node.position - node.inertial) * inertia;
        let mut rows = [Vec3::X * inertia, Vec3::Y * inertia, Vec3::Z * inertia];
        for edge_index in index.saturating_sub(1)..=index.min(self.edges.len() - 1) {
            let edge = self.edges[edge_index];
            let delta = self.span(edge_index);
            let length = delta.length().max(1e-6);
            let normal = delta * (1.0 / length);
            let residual = length - edge.rest - Self::ALPHA * edge.error;
            let force = edge.penalty * residual + edge.lambda;
            force_sum += normal * ((if index == edge_index { 1.0 } else { -1.0 }) * force);
            let geometric = force.abs() / length;
            for (axis, row) in rows.iter_mut().enumerate() {
                *row += normal * (edge.penalty * normal[axis]);
                row[axis] += geometric;
            }
        }
        if let Some(target) = self.target.filter(|_| index == Self::COUNT / 2) {
            force_sum += (node.position - target) * Self::GRAB_STIFFNESS;
            for (axis, row) in rows.iter_mut().enumerate() {
                row[axis] += Self::GRAB_STIFFNESS;
            }
        }
        let a = rows[1].cross(rows[2]);
        let b = rows[2].cross(rows[0]);
        let c = rows[0].cross(rows[1]);
        let determinant = rows[0].dot(a);
        self.nodes[index].position = node.position
            - (a * force_sum.x + b * force_sum.y + c * force_sum.z) * (1.0 / determinant);
    }
}
