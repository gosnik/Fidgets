//! Collision shapes.

use crate::seams::Seams;
use crate::{Error, Pose, Vec3};
use parry3d::{
    bounding_volume::Aabb,
    mass_properties::MassProperties,
    math::Vector,
    shape::{HeightField, HeightFieldFlags, SharedShape, TriMesh, TriMeshFlags, TypedShape},
    utils::Array2,
};
use std::sync::Arc;

/// A shape that any number of colliders can share. Cheap to clone.
#[derive(Clone)]
pub struct Shape(
    pub(crate) SharedShape,
    /// For meshes.
    pub(crate) Option<Arc<Seams>>,
);

impl std::fmt::Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Shape::{:?}", self.0.shape_type())
    }
}

fn positive(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

fn check(valid: bool, message: &'static str) -> Result<(), Error> {
    if valid { Ok(()) } else { Err(Error::InvalidInput(message)) }
}

impl Shape {
    fn plain(shape: SharedShape) -> Self {
        Self(shape, None)
    }

    pub fn ball(radius: f32) -> Result<Self, Error> {
        check(positive(radius), "a ball needs a positive radius")?;
        Ok(Self::plain(SharedShape::ball(radius)))
    }

    /// A box, by half its edge lengths.
    pub fn cuboid(half_size: Vec3) -> Result<Self, Error> {
        check(half_size.to_array().into_iter().all(positive), "a box needs a positive size")?;
        Ok(Self::plain(SharedShape::cuboid(half_size.x, half_size.y, half_size.z)))
    }

    /// A cylinder along Y with round ends, by half the length between the
    /// centers of its ends.
    pub fn capsule(half_length: f32, radius: f32) -> Result<Self, Error> {
        check(positive(half_length) && positive(radius), "a capsule needs a positive size")?;
        Ok(Self::plain(SharedShape::capsule_y(half_length, radius)))
    }

    /// A cylinder along Y.
    pub fn cylinder(half_height: f32, radius: f32) -> Result<Self, Error> {
        check(positive(half_height) && positive(radius), "a cylinder needs a positive size")?;
        Ok(Self::plain(SharedShape::cylinder(half_height, radius)))
    }

    /// A cone along Y with its tip up.
    pub fn cone(half_height: f32, radius: f32) -> Result<Self, Error> {
        check(positive(half_height) && positive(radius), "a cone needs a positive size")?;
        Ok(Self::plain(SharedShape::cone(half_height, radius)))
    }

    /// The smallest convex shape around the points.
    pub fn convex_hull(points: &[Vec3]) -> Result<Self, Error> {
        let flat = "a hull needs at least four points that are not in one plane";
        check(points.len() >= 4 && points.iter().all(|point| point.is_finite()), flat)?;
        // The hull builder panics on points in a plane.
        let far = |from: Vec3, measure: &dyn Fn(Vec3) -> f32| {
            points
                .iter()
                .copied()
                .max_by(|a, b| measure(*a).total_cmp(&measure(*b)))
                .unwrap_or(from)
        };
        let a = points[0];
        let b = far(a, &|p| p.distance_squared(a));
        let line = (b - a).normalize_or_zero();
        let c = far(a, &|p| (p - a).cross(line).length_squared());
        let normal = line.cross(c - a).normalize_or_zero();
        let height = points.iter().map(|p| (*p - a).dot(normal).abs()).fold(0.0, f32::max);
        check(height > 1.0e-4 * a.distance(b), flat)?;
        let hull = SharedShape::convex_hull(points).ok_or(Error::InvalidInput(flat))?;
        Ok(Self::plain(hull))
    }

    /// Several convex shapes that move as one.
    pub fn compound(parts: &[(Pose, Shape)]) -> Result<Self, Error> {
        check(!parts.is_empty(), "a compound needs a part")?;
        check(
            parts.iter().all(|(pose, part)| pose.is_finite() && part.0.is_convex()),
            "the parts of a compound must be convex",
        )?;
        Ok(Self::plain(SharedShape::compound(
            parts.iter().map(|(pose, part)| (*pose, part.0.clone())).collect(),
        )))
    }

    /// Everything below a plane through the origin. Only for bodies that
    /// don't move by forces.
    pub fn half_space(up: Vec3) -> Result<Self, Error> {
        let up = up.try_normalize().ok_or(Error::InvalidInput("a half-space needs a direction"))?;
        Ok(Self::plain(SharedShape::halfspace(up)))
    }

    /// A surface of triangles that stops bodies from both sides. Shapes slide
    /// over the edges between triangles without catching if all triangles have
    /// their corners in the same order. Only for bodies that don't move by
    /// forces.
    pub fn mesh(vertices: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Result<Self, Error> {
        check(vertices.iter().all(|vertex| vertex.is_finite()), "a mesh vertex is not finite")?;
        check(
            !triangles.is_empty()
                && triangles.iter().flatten().all(|&at| (at as usize) < vertices.len()),
            "a mesh needs triangles between its vertices",
        )?;
        // Parry could look after the inner edges as well, but then nothing
        // stops at the rim.
        let flags =
            TriMeshFlags::DELETE_DEGENERATE_TRIANGLES | TriMeshFlags::DELETE_DUPLICATE_TRIANGLES;
        let mesh = TriMesh::with_flags(vertices, triangles, flags)
            .map_err(|_| Error::InvalidInput("the triangles don't form a surface"))?;
        let seams = Seams::new(mesh.vertices(), mesh.indices());
        Ok(Self(SharedShape::new(mesh), Some(Arc::new(seams))))
    }

    /// Terrain around the origin, `size` wide along X and Z, from `rows` lines
    /// of heights: the lines follow each other along Z, their heights along X.
    /// It stops what comes from above, and on the GPU also from below. Only for
    /// bodies that don't move by forces.
    pub fn height_field(rows: usize, heights: &[f32], size: [f32; 2]) -> Result<Self, Error> {
        let columns = heights.len() / rows.max(1);
        check(
            rows >= 2 && columns >= 2 && rows * columns == heights.len(),
            "a height field needs at least two equal rows of two heights",
        )?;
        check(heights.iter().all(|height| height.is_finite()), "a height is not finite")?;
        check(size.into_iter().all(positive), "a height field needs a positive size")?;
        let by_column =
            (0..columns).flat_map(|x| (0..rows).map(move |z| heights[z * columns + x])).collect();
        let field = HeightField::with_flags(
            Array2::new(rows, columns, by_column),
            Vector::new(size[0], 1.0, size[1]),
            HeightFieldFlags::FIX_INTERNAL_EDGES,
        );
        Ok(Self::plain(SharedShape::new(field)))
    }

    /// The shape stretched along its axes. A ball, capsule, cylinder or cone
    /// that loses its round outline becomes a hull of up to 62 corners. Not for compounds with
    /// turned parts, unless all three factors are the same.
    pub fn scaled(&self, scale: Vec3) -> Result<Self, Error> {
        check(
            scale.is_finite() && scale.to_array().into_iter().all(positive),
            "a shape scales by positive factors",
        )?;
        if scale == Vec3::ONE || self.0.as_halfspace().is_some() {
            return Ok(self.clone());
        }
        if let Some(mesh) = self.0.as_trimesh() {
            let vertices = mesh.vertices().iter().map(|vertex| *vertex * scale).collect();
            return Self::mesh(vertices, mesh.indices().to_vec());
        }
        if let Some(field) = self.0.as_heightfield() {
            let field = field.clone().scaled(scale);
            return Ok(Self::plain(SharedShape::new(field)));
        }
        let even = scale.x == scale.y && scale.y == scale.z;
        if let Some(compound) = self.0.as_compound() {
            let mut parts = Vec::new();
            for (pose, part) in compound.shapes() {
                let straight = pose.rotation.xyz().length() < 1.0e-4;
                check(even || straight, "a turned part of a compound can't be stretched")?;
                let place = Pose::from_parts(pose.translation * scale, pose.rotation);
                parts.push((place, Self::plain(part.clone()).scaled(scale)?));
            }
            return Self::compound(&parts);
        }
        if let Some(hull) = self.0.as_convex_polyhedron() {
            let points: Vec<Vec3> = hull.points().iter().map(|point| *point * scale).collect();
            return Self::convex_hull(&points);
        }
        if let Some(cuboid) = self.0.as_cuboid() {
            return Self::cuboid(cuboid.half_extents * scale);
        }
        // What stays round.
        let upright = scale.x == scale.z;
        let round = match self.0.as_typed_shape() {
            TypedShape::Ball(ball) if even => Some(Self::ball(ball.radius * scale.x)),
            TypedShape::Capsule(capsule) if even => {
                Some(Self::capsule(capsule.half_height() * scale.x, capsule.radius * scale.x))
            }
            TypedShape::Cylinder(tube) if upright => {
                Some(Self::cylinder(tube.half_height * scale.y, tube.radius * scale.x))
            }
            TypedShape::Cone(cone) if upright => {
                Some(Self::cone(cone.half_height * scale.y, cone.radius * scale.x))
            }
            _ => None,
        };
        if let Some(round) = round {
            return round;
        }
        // Few enough corners for the GPU.
        let mut points = Vec::new();
        let mut ring = |sides: usize, height: f32, radius: f32| {
            for (sin, cos) in
                (0..sides).map(|k| (k as f32 * std::f32::consts::TAU / sides as f32).sin_cos())
            {
                points.push(Vec3::new(radius * cos, height, radius * sin));
            }
        };
        let half = std::f32::consts::FRAC_1_SQRT_2;
        match self.0.as_typed_shape() {
            TypedShape::Ball(ball) => {
                for part in [-2.0f32, -1.0, 0.0, 1.0, 2.0] {
                    let (sin, cos) = (part * std::f32::consts::FRAC_PI_6).sin_cos();
                    ring(12, ball.radius * sin, ball.radius * cos);
                }
                ring(1, ball.radius, 0.0);
                ring(1, -ball.radius, 0.0);
            }
            TypedShape::Capsule(capsule) => {
                let (length, radius) = (capsule.half_height(), capsule.radius);
                for side in [-1.0, 1.0] {
                    ring(12, side * length, radius);
                    ring(12, side * (length + half * radius), half * radius);
                    ring(1, side * (length + radius), 0.0);
                }
            }
            TypedShape::Cylinder(tube) => {
                ring(16, -tube.half_height, tube.radius);
                ring(16, tube.half_height, tube.radius);
            }
            TypedShape::Cone(cone) => {
                ring(16, -cone.half_height, cone.radius);
                ring(1, cone.half_height, 0.0);
            }
            _ => return Err(Error::InvalidInput("this shape can't be scaled")),
        }
        // The corners lie a little outside, so that it weighs the same.
        let volume = |shape: &Self| 1.0 / shape.mass(1.0).inv_mass;
        let lost = volume(self) / volume(&Self::convex_hull(&points)?);
        let wider = Vec3::new(lost.sqrt(), 1.0, lost.sqrt());
        points.iter_mut().for_each(|point| *point *= wider * scale);
        Self::convex_hull(&points)
    }

    /// Whether bodies that move by forces can have this shape.
    pub fn is_solid(&self) -> bool {
        self.0.as_trimesh().is_none()
            && self.0.as_heightfield().is_none()
            && self.0.as_halfspace().is_none()
    }

    /// The parry3d shape, for geometry that this crate doesn't offer.
    pub fn as_parry(&self) -> &SharedShape {
        &self.0
    }

    /// The vertices and triangles of a mesh or a height field.
    #[cfg(feature = "gpu")]
    pub(crate) fn triangles(&self) -> Option<(Vec<Vec3>, Vec<[u32; 3]>)> {
        if let Some(field) = self.0.as_heightfield() {
            return Some(field.to_trimesh());
        }
        let mesh = self.0.as_trimesh()?;
        Some((mesh.vertices().to_vec(), mesh.indices().to_vec()))
    }

    pub(crate) fn bounds(&self, pose: &Pose) -> Aabb {
        let bounds = self.0.compute_aabb(pose);
        // The search tree needs finite boxes.
        let limit = Vec3::splat(1.0e6);
        Aabb::new(bounds.mins.max(-limit), bounds.maxs.min(limit))
    }

    pub(crate) fn mass(&self, density: f32) -> MassProperties {
        if self.is_solid() { self.0.mass_properties(density) } else { MassProperties::default() }
    }
}
