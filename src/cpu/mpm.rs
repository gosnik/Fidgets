//! Viscoelastic material points on a grid (APIC/MPM), ported from
//! `solvers/mpm.cpp` and `coupling/mpm_rigid_contact.cpp`.

use std::ops::Range;

use super::{
    avbd::Rigid,
    collide::nearest_face,
    math::{conjugate, finite, rotate, Mat3, Quat, Vec3},
    rotation::inverse_inertia_multiply,
    Fault, Shape, StepFailure,
};
use crate::Error;

/// Neo-Hookean material that relaxes into flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmMaterial {
    pub shear_modulus: f32,
    pub lame_lambda: f32,
    /// Rate at which elastic strain fades, per second.
    pub relaxation_rate: f32,
}

impl Default for MpmMaterial {
    fn default() -> Self {
        Self { shear_modulus: 8.0, lame_lambda: 45.0, relaxation_rate: 0.65 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmPoint {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Local velocity gradient.
    pub affine: Mat3,
    /// Left Cauchy-Green strain, symmetric and positive definite.
    pub strain: Mat3,
    pub mass: f32,
    pub rest_volume: f32,
    /// Current volume over rest volume.
    pub volume_ratio: f32,
    pub material: MpmMaterial,
}

impl Default for MpmPoint {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            affine: Mat3::default(),
            strain: Mat3::IDENTITY,
            mass: 1.0,
            rest_volume: 1.0,
            volume_ratio: 1.0,
            material: MpmMaterial::default(),
        }
    }
}

/// A regular grid. Every point needs its 27 nearest nodes inside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmGrid {
    pub origin: Vec3,
    /// Nodes per axis, 3 to 128.
    pub size: [u32; 3],
    pub spacing: f32,
}

impl Default for MpmGrid {
    fn default() -> Self {
        Self { origin: Vec3::ZERO, size: [16; 3], spacing: 0.2 }
    }
}

pub(crate) const MAX_GRID_NODES: u32 = 262_144;
pub(crate) const MAX_POINTS: usize = 65_536;

type Check = Result<(), &'static str>;

fn check(valid: bool, message: &'static str) -> Check {
    if valid {
        Ok(())
    } else {
        Err(message)
    }
}

impl MpmGrid {
    pub fn node_position(&self, node: u32) -> Vec3 {
        let [x, y, _] = self.size;
        let index = Vec3::new((node % x) as f32, (node / x % y) as f32, (node / (x * y)) as f32);
        self.origin + index * self.spacing
    }

    pub fn node_count(&self) -> u32 {
        self.size.iter().product()
    }

    /// The closest position for a pointer, clear of the outer cells.
    pub(crate) fn held_inside(&self, position: Vec3) -> Vec3 {
        let mut held = position;
        for axis in 0..3 {
            let lower = self.origin[axis] + 1.6 * self.spacing;
            let upper = self.origin[axis] + (self.size[axis] as f32 - 1.6) * self.spacing;
            held[axis] = held[axis].max(lower).min(upper);
        }
        held
    }

    pub(crate) fn validate(&self) -> Check {
        check(
            finite(self.origin) && self.spacing.is_finite() && self.spacing > 0.0,
            "invalid material grid geometry",
        )?;
        check(
            self.size.iter().all(|n| (3..=128).contains(n)) && self.node_count() <= MAX_GRID_NODES,
            "material grid exceeds its capacity",
        )
    }

    fn stencil(&self, position: Vec3) -> Result<[Sample; 27], &'static str> {
        check(finite(position), "nonfinite material point")?;
        let q = (position - self.origin) / self.spacing;
        let mut base = [0u32; 3];
        let mut weights = [[0.0f32; 3]; 3];
        for axis in 0..3 {
            let low = (q[axis] - 0.5).floor();
            check(
                low >= 0.0 && low + 2.0 < self.size[axis] as f32,
                "a material point left its grid",
            )?;
            base[axis] = low as u32;
            let f = q[axis] - low;
            weights[axis] = [
                0.5 * (1.5 - f) * (1.5 - f),
                0.75 - (f - 1.0) * (f - 1.0),
                0.5 * (f - 0.5) * (f - 0.5),
            ];
        }
        Ok(std::array::from_fn(|index| {
            let [x, y, z] = [index % 3, index / 3 % 3, index / 9];
            let node = (base[2] + z as u32) * self.size[0] * self.size[1]
                + (base[1] + y as u32) * self.size[0]
                + base[0]
                + x as u32;
            Sample {
                node,
                weight: weights[0][x] * weights[1][y] * weights[2][z],
                delta: self.node_position(node) - position,
            }
        }))
    }
}

struct Sample {
    node: u32,
    weight: f32,
    delta: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MpmNode {
    pub mass: f32,
    pub velocity: Vec3,
}

impl MpmPoint {
    pub(crate) fn validate(&self, grid: &MpmGrid) -> Check {
        check(
            finite(self.velocity) && self.affine.is_finite() && self.strain.is_finite(),
            "nonfinite material state",
        )?;
        let positive = |value: f32| value.is_finite() && value > 0.0;
        check(
            positive(self.mass)
                && positive(self.rest_volume)
                && positive(self.mass / self.rest_volume),
            "invalid material mass or volume",
        )?;
        check(
            (0.2..=5.0).contains(&self.volume_ratio),
            "material volume ratio is outside 0.2 to 5",
        )?;
        let m = &self.material;
        let coefficient = |value: f32| value.is_finite() && value >= 0.0;
        check(
            coefficient(m.shear_modulus)
                && coefficient(m.lame_lambda)
                && coefficient(m.relaxation_rate),
            "invalid material coefficients",
        )?;
        let s = &self.strain;
        let symmetric = (0..9).all(|index| {
            let (i, j) = (index / 3, index % 3);
            (s[i][j] - s[j][i]).abs() <= 1e-5 * (1.0 + s[i][j].abs())
        });
        check(symmetric, "material strain must be symmetric")?;
        check(
            s[0][0] > 0.0
                && s[0][0] * s[1][1] - s[0][1] * s[1][0] > 0.0
                && positive(s.determinant()),
            "material strain must be positive definite",
        )?;
        grid.stencil(self.position).map(|_| ())
    }
}

/// A body of material points. One step is points to grid, grid update, any
/// impulses, then grid to points.
#[derive(Clone, Debug)]
pub struct MpmBody {
    grid: MpmGrid,
    pub(crate) points: Vec<MpmPoint>,
    pub(crate) nodes: Vec<MpmNode>,
    /// The nodes that can have mass. All others are zero.
    pub(crate) used: Range<usize>,
    dt: f32,
}

impl MpmBody {
    pub fn new(grid: MpmGrid, points: Vec<MpmPoint>) -> Result<Self, Error> {
        let build = || {
            grid.validate()?;
            check(points.len() <= MAX_POINTS, "too many material points")?;
            points.iter().try_for_each(|point| point.validate(&grid))
        };
        build().map_err(Error::InvalidInput)?;
        let nodes = vec![MpmNode::default(); grid.node_count() as usize];
        Ok(Self { grid, points, nodes, used: 0..0, dt: 0.0 })
    }

    pub fn grid(&self) -> &MpmGrid {
        &self.grid
    }

    pub fn points(&self) -> &[MpmPoint] {
        &self.points
    }

    /// Grid state of the last step.
    pub fn nodes(&self) -> &[MpmNode] {
        &self.nodes
    }

    /// Longest stable step, a quarter of the elastic wave's cell crossing.
    pub fn timestep_limit(&self) -> f32 {
        timestep_limit(&self.points, self.grid.spacing)
    }

    /// Advance alone, without contacts. An error leaves the points unchanged.
    pub fn step(&mut self, dt: f32, acceleration: Vec3, damping: f32) -> Result<(), Error> {
        self.points_to_grid(dt)
            .and_then(|()| self.update_grid(acceleration))
            .and_then(|()| self.grid_to_points(damping))
            .map_err(Error::InvalidInput)
    }

    pub(crate) fn points_to_grid(&mut self, dt: f32) -> Check {
        check(
            dt.is_finite() && dt > 0.0 && dt <= self.timestep_limit(),
            "timestep exceeds the material's stability bound",
        )?;
        self.dt = dt;
        self.nodes[std::mem::take(&mut self.used)].fill(MpmNode::default());
        let mut used = usize::MAX..0;
        let factor = 4.0 / (self.grid.spacing * self.grid.spacing);
        for p in &self.points {
            let stress = (p.strain - Mat3::IDENTITY) * p.material.shear_modulus
                + Mat3::IDENTITY * (p.material.lame_lambda * p.volume_ratio.ln());
            let affine = p.affine * p.mass - stress * (dt * factor * p.rest_volume);
            let stencil = self.grid.stencil(p.position)?;
            // The samples ascend.
            used.start = used.start.min(stencil[0].node as usize);
            used.end = used.end.max(stencil[26].node as usize + 1);
            self.used = used.clone();
            for sample in stencil {
                let node = &mut self.nodes[sample.node as usize];
                node.mass += sample.weight * p.mass;
                // Holds momentum until the grid update.
                node.velocity += (p.velocity * p.mass + affine * sample.delta) * sample.weight;
            }
        }
        Ok(())
    }

    pub(crate) fn update_grid(&mut self, acceleration: Vec3) -> Check {
        check(finite(acceleration), "nonfinite material acceleration")?;
        for node in &mut self.nodes[self.used.clone()] {
            check(node.mass.is_finite() && finite(node.velocity), "material grid overflowed")?;
            node.velocity = if node.mass > 0.0 {
                node.velocity / node.mass + acceleration * self.dt
            } else {
                Vec3::ZERO
            };
            check(finite(node.velocity), "nonfinite material grid velocity")?;
        }
        Ok(())
    }

    pub(crate) fn push_node(&mut self, node: u32, impulse: Vec3) -> Check {
        let node = &mut self.nodes[node as usize];
        check(node.mass > 0.0 && finite(impulse), "invalid material grid impulse")?;
        node.velocity += impulse / node.mass;
        check(finite(node.velocity), "material grid impulse overflowed")
    }

    /// Spread an impulse over the nodes around a point.
    pub(crate) fn push_point(&mut self, point: u32, impulse: Vec3) -> Check {
        let stencil = self.grid.stencil(self.points[point as usize].position)?;
        for sample in stencil.iter().filter(|sample| sample.weight > 0.0) {
            self.push_node(sample.node, impulse * sample.weight)?;
        }
        Ok(())
    }

    pub(crate) fn grid_to_points(&mut self, damping: f32) -> Check {
        check(damping.is_finite() && damping >= 0.0, "invalid material damping")?;
        let dt = self.dt;
        let decay = (-damping * dt).exp();
        let factor = 4.0 / (self.grid.spacing * self.grid.spacing);
        let mut moved = Vec::with_capacity(self.points.len());
        for point in &self.points {
            let mut p = *point;
            p.velocity = Vec3::ZERO;
            p.affine = Mat3::default();
            for sample in self.grid.stencil(p.position)? {
                let velocity = self.nodes[sample.node as usize].velocity;
                p.velocity += velocity * sample.weight;
                p.affine += Mat3::outer(velocity, sample.delta) * (sample.weight * factor);
            }
            let growth = Mat3::IDENTITY + p.affine * dt;
            check(growth.determinant() > 0.0, "a material point turned inside out")?;
            p.volume_ratio *= growth.determinant();
            p.strain = growth * p.strain * growth.transpose();
            let relaxation = -(-dt * p.material.relaxation_rate).exp_m1();
            p.strain = p.strain * (1.0 - relaxation)
                + Mat3::IDENTITY * (relaxation * p.volume_ratio.powf(2.0 / 3.0));
            let shift = p.velocity * dt;
            check(
                shift.length() <= 0.25 * self.grid.spacing,
                "a material point moved more than a quarter cell",
            )?;
            p.position += shift;
            p.velocity *= decay;
            p.affine = p.affine * decay;
            p.validate(&self.grid)?;
            moved.push(p);
        }
        self.points = moved;
        Ok(())
    }
}

/// Check the points of a new body and return its longest stable step.
pub(crate) fn mpm_timestep_limit(grid: MpmGrid, points: &[MpmPoint]) -> Result<f32, Error> {
    MpmBody::new(grid, points.to_vec()).map(|body| body.timestep_limit())
}

pub(crate) fn timestep_limit(points: &[MpmPoint], spacing: f32) -> f32 {
    points.iter().fold(f32::INFINITY, |limit, p| {
        let stiffness = p.material.lame_lambda + 2.0 * p.material.shear_modulus;
        if stiffness > 0.0 {
            limit.min(0.25 * spacing * ((p.mass / p.rest_volume) / stiffness).sqrt())
        } else {
            limit
        }
    })
}

/// Signed distance and normal of a body's surface.
pub(crate) fn surface_distance(body: &Rigid, point: Vec3) -> (f32, Vec3) {
    let p = rotate(conjugate(body.rotation), point - body.position);
    let half = body.size * 0.5;
    let (distance, normal) = if body.shape == Shape::Sphere {
        let radius = p.length();
        (radius - half.x, if radius > 1e-8 { p / radius } else { Vec3::Z })
    } else {
        let delta = p - p.clamp(-half, half);
        let distance = delta.length();
        if distance > 0.0 {
            (distance, delta / distance)
        } else {
            let axis = nearest_face(p, half);
            let mut normal = Vec3::ZERO;
            normal[axis] = if p[axis] >= 0.0 { 1.0 } else { -1.0 };
            (p[axis].abs() - half[axis], normal)
        }
    };
    (distance, rotate(body.rotation, normal))
}

/// Something solid at a grid node. Zero mass means prescribed motion.
pub(crate) struct Obstacle {
    pub mass: f32,
    pub inertia: Vec3,
    pub center: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Exchange {
    /// Impulse on the grid node. The obstacle gets the opposite.
    pub impulse: Vec3,
    /// Angular impulse on the obstacle.
    pub angular: Vec3,
    pub dissipation: f64,
    pub boundary_work: f64,
}

fn product(a: Vec3, b: Vec3) -> f64 {
    (0..3).fold(0.0, |sum, k| sum + f64::from(a[k]) * f64::from(b[k]))
}

/// Inelastic frictional contact of a grid node with a solid.
pub(crate) fn exchange(
    node: MpmNode,
    point: Vec3,
    normal: Vec3,
    solid: &Obstacle,
) -> Result<Exchange, Fault> {
    let fail = |message| Err(Fault::Rejected(StepFailure::MaterialStability, message));
    let n = normal / normal.length();
    let arm = point - solid.center;
    let boundary = solid.velocity + solid.spin.cross(arm);
    let relative = node.velocity - boundary;
    let dynamic = solid.mass > 0.0;
    // Impulses are per grid mass, which may be tiny at the edge of a stencil.
    let inverse_mass = 1.0 + if dynamic { node.mass / solid.mass } else { 0.0 };
    let response = |j: Vec3| {
        let spin = if dynamic {
            let moment = arm.cross(j * node.mass);
            inverse_inertia_multiply(solid.inertia, solid.rotation, moment)
        } else {
            Vec3::ZERO
        };
        j * inverse_mass + spin.cross(arm)
    };
    let normal_response = response(n);
    let normal_mass = product(n, normal_response);
    let closing = product(relative, n);
    if !finite(relative)
        || !finite(normal_response)
        || !normal_mass.is_finite()
        || normal_mass <= 0.0
    {
        return fail("invalid material contact response");
    }
    if closing >= 0.0 {
        return Ok(Exchange::default());
    }
    let push = (-closing / normal_mass) as f32;
    let mut impulse = n * push;
    let mut velocity = relative + response(impulse);
    let along = velocity - n * velocity.dot(n);
    let slip = product(along, along).sqrt();
    if slip > 0.0 && solid.friction > 0.0 {
        let direction = along / slip as f32;
        let tangent_mass = product(direction, response(direction));
        if !tangent_mass.is_finite() || tangent_mass <= 0.0 {
            return fail("invalid material friction response");
        }
        let amount = (f64::from(solid.friction) * f64::from(push)).min(slip / tangent_mass);
        impulse -= direction * amount as f32;
        velocity = relative + response(impulse);
        // Friction may close the contact again through the solid's rotation.
        impulse += n * (-product(velocity, n) / normal_mass).max(0.0) as f32;
    }
    let work = product(relative, impulse);
    let energy = work + 0.5 * product(impulse, response(impulse));
    if !finite(impulse) || !energy.is_finite() || energy > 1e-6 * (1.0 + work.abs()) {
        return fail("a material contact gained energy");
    }
    let impulse = impulse * node.mass;
    let result = Exchange {
        impulse,
        angular: -arm.cross(impulse),
        dissipation: -energy * f64::from(node.mass),
        boundary_work: if dynamic { 0.0 } else { product(impulse, boundary) },
    };
    if !finite(result.impulse) || !finite(result.angular) || !result.dissipation.is_finite() {
        return fail("a material contact overflowed");
    }
    Ok(result)
}
