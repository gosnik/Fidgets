//! Questions about where things are, answered at once.

use crate::{
    BodyHandle, ColliderHandle, Error, Filter, Pose, Shape, Vec3, World, body::ColliderState, near,
    sweep::each_part,
};
use parry3d::{bounding_volume::BoundingVolume, query::Ray};

/// Decides which colliders a query sees.
#[derive(Clone, Copy, Default)]
pub struct QueryFilter<'a> {
    /// Seen are colliders that this filter allows.
    pub filter: Filter,
    /// Whether to see sensors.
    pub sensors: bool,
    /// Don't see the colliders of this body.
    pub exclude: Option<BodyHandle>,
    /// See only the colliders for which this returns true.
    pub accept: Option<&'a dyn Fn(ColliderHandle) -> bool>,
}

impl std::fmt::Debug for QueryFilter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryFilter")
            .field("filter", &self.filter)
            .field("sensors", &self.sensors)
            .field("exclude", &self.exclude)
            .finish_non_exhaustive()
    }
}

impl<'a> QueryFilter<'a> {
    pub fn excluding(body: BodyHandle) -> Self {
        Self { exclude: Some(body), ..Self::default() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub collider: ColliderHandle,
    pub body: BodyHandle,
    pub distance: f32,
    pub point: Vec3,
    /// Out of the surface. Zero if the ray starts inside.
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeHit {
    pub collider: ColliderHandle,
    pub body: BodyHandle,
    /// How far the shape moves until it touches.
    pub distance: f32,
    /// Where it touches the collider.
    pub point: Vec3,
    /// Out of the collider's surface.
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointHit {
    pub collider: ColliderHandle,
    pub body: BodyHandle,
    /// The closest point of the surface, or the point itself within a solid.
    pub point: Vec3,
    pub distance: f32,
    pub inside: bool,
}

impl World {
    fn sees(
        &self,
        filter: &QueryFilter,
        slot: u32,
    ) -> Option<(ColliderHandle, BodyHandle, &ColliderState)> {
        let collider = self.colliders.at(slot);
        let name = ColliderHandle { slot, generation: self.colliders.generation(slot) };
        let body =
            BodyHandle { slot: collider.body, generation: self.bodies.generation(collider.body) };
        let seen = (filter.sensors || !collider.desc.sensor)
            && filter.exclude != Some(body)
            && filter.filter.allows(collider.desc.filter)
            && filter.accept.is_none_or(|accept| accept(name));
        seen.then_some((name, body, collider))
    }

    fn ray_hits(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        filter: &QueryFilter,
        mut found: impl FnMut(RayHit) -> f32,
    ) -> Result<(), Error> {
        let direction = direction.try_normalize().filter(|_| origin.is_finite() && length >= 0.0);
        let direction = direction.ok_or(Error::InvalidInput("invalid ray"))?;
        let ray = Ray::new(origin, direction);
        let length = std::cell::Cell::new(length.min(1.0e9));
        for slot in self.tree.leaves(|node| node.cast_ray(&ray, length.get()) <= length.get()) {
            let Some((collider, body, state)) = self.sees(filter, slot) else { continue };
            if let Some(hit) =
                state.desc.shape.0.cast_ray_and_get_normal(&state.pose, &ray, length.get(), true)
            {
                let distance = hit.time_of_impact;
                let point = origin + distance * direction;
                length.set(found(RayHit { collider, body, distance, point, normal: hit.normal }));
            }
        }
        Ok(())
    }

    /// The first collider along a ray.
    pub fn cast_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        filter: &QueryFilter,
    ) -> Result<Option<RayHit>, Error> {
        let mut first: Option<RayHit> = None;
        self.ray_hits(origin, direction, length, filter, |hit| {
            let before =
                |other: RayHit| (hit.distance, hit.collider) < (other.distance, other.collider);
            if first.is_none_or(before) {
                first = Some(hit);
            }
            first.map_or(length, |first| first.distance)
        })?;
        Ok(first)
    }

    /// Every collider along a ray, near ones first.
    pub fn cast_ray_all(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        filter: &QueryFilter,
    ) -> Result<Vec<RayHit>, Error> {
        let mut hits = Vec::new();
        self.ray_hits(origin, direction, length, filter, |hit| {
            hits.push(hit);
            length
        })?;
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.collider.cmp(&b.collider)));
        Ok(hits)
    }

    /// The first collider that a shape touches while it moves without
    /// turning. A shape that already touches one only hits it again if it
    /// moves further in.
    pub fn cast_shape(
        &self,
        shape: &Shape,
        pose: Pose,
        direction: Vec3,
        length: f32,
        filter: &QueryFilter,
    ) -> Result<Option<ShapeHit>, Error> {
        let direction = direction.try_normalize().filter(|_| pose.is_finite() && length >= 0.0);
        let direction = direction.ok_or(Error::InvalidInput("invalid shape cast"))?;
        let length = length.min(1.0e6);
        let start = shape.bounds(&pose);
        let end = shape.bounds(&pose.append_translation(length * direction));
        let path = start.merged(&end);
        let mut first: Option<ShapeHit> = None;
        for slot in self.tree.intersect_aabb(&path) {
            let Some((collider, body, state)) = self.sees(filter, slot) else { continue };
            let most = first.map_or(length, |first| first.distance);
            let shapes = [&*shape.0, &*state.desc.shape.0];
            let Some(hit) = near::cast([&pose, &state.pose], direction, shapes, most) else {
                continue;
            };
            let distance = hit.time_of_impact;
            if first.is_none_or(|first| (distance, collider) < (first.distance, first.collider)) {
                first = Some(ShapeHit {
                    collider,
                    body,
                    distance,
                    point: hit.witness2,
                    normal: hit.normal2,
                });
            }
        }
        Ok(first)
    }

    /// Every collider that overlaps a shape, in the order of their handles.
    pub fn overlap(
        &self,
        shape: &Shape,
        pose: Pose,
        filter: &QueryFilter,
    ) -> Result<Vec<ColliderHandle>, Error> {
        if !pose.is_finite() {
            return Err(Error::InvalidInput("invalid pose"));
        }
        let bounds = shape.bounds(&pose);
        let mut found: Vec<ColliderHandle> = self
            .tree
            .intersect_aabb(&bounds)
            .filter_map(|slot| {
                let (collider, _, state) = self.sees(filter, slot)?;
                near::overlap([&pose, &state.pose], [&*shape.0, &*state.desc.shape.0])
                    .then_some(collider)
            })
            .collect();
        found.sort_unstable();
        Ok(found)
    }

    /// The point of a collider closest to another point, within a distance.
    pub fn closest_point(
        &self,
        point: Vec3,
        within: f32,
        filter: &QueryFilter,
    ) -> Result<Option<PointHit>, Error> {
        if !(point.is_finite() && within >= 0.0) {
            return Err(Error::InvalidInput("invalid point"));
        }
        let mut first: Option<PointHit> = None;
        let reach = std::cell::Cell::new(within.min(1.0e6));
        let near = |node: &parry3d::partitioning::BvhNode| {
            let bounds = node.aabb();
            point.distance(point.clamp(bounds.mins, bounds.maxs)) <= reach.get()
        };
        for slot in self.tree.leaves(near) {
            let Some((collider, body, state)) = self.sees(filter, slot) else { continue };
            let found = state.desc.shape.0.project_point(&state.pose, point, true);
            let distance = if found.is_inside { 0.0 } else { found.point.distance(point) };
            let closer = |first: PointHit| (distance, collider) < (first.distance, first.collider);
            if distance <= reach.get() && first.is_none_or(closer) {
                reach.set(distance);
                first = Some(PointHit {
                    collider,
                    body,
                    point: found.point,
                    distance,
                    inside: found.is_inside,
                });
            }
        }
        Ok(first)
    }

    /// The colliders within `margin` of a shape, each part of a mesh on its
    /// own: how far each is away
    /// (negative inside), and the direction out of it.
    pub(crate) fn nearby(
        &self,
        shape: &Shape,
        pose: Pose,
        margin: f32,
        filter: &QueryFilter,
        mut found: impl FnMut(ShapeHit),
    ) {
        let bounds = shape.bounds(&pose).loosened(margin);
        let mut slots: Vec<u32> = self.tree.intersect_aabb(&bounds).collect();
        slots.sort_unstable();
        for slot in slots {
            let Some((collider, body, state)) = self.sees(filter, slot) else { continue };
            let shapes = [&*shape.0, &*state.desc.shape.0];
            near::gaps([&pose, &state.pose], shapes, margin, |gap| {
                found(ShapeHit {
                    collider,
                    body,
                    distance: gap.distance,
                    point: gap.point,
                    normal: gap.normal,
                });
            });
        }
    }

    /// Where a shape on its way meets each convex part of the colliders
    /// around it.
    pub(crate) fn cast_at_parts(
        &self,
        shape: &Shape,
        pose: Pose,
        direction: Vec3,
        length: f32,
        filter: &QueryFilter,
        mut found: impl FnMut(ShapeHit),
    ) {
        let start = shape.bounds(&pose);
        let path = start.merged(&start.translated(length * direction));
        let mut slots: Vec<u32> = self.tree.intersect_aabb(&path).collect();
        slots.sort_unstable();
        for slot in slots {
            let Some((collider, body, state)) = self.sees(filter, slot) else { continue };
            let near = path.transform_by(&state.pose.inverse());
            let on_body = self.bodies.at(state.body).desc.pose;
            each_part(state, Some(&near), &mut |part| {
                let shapes = [&*shape.0, part.shape];
                let hit = near::cast([&pose, &(on_body * part.pose)], direction, shapes, length);
                if let Some(hit) = hit {
                    found(ShapeHit {
                        collider,
                        body,
                        distance: hit.time_of_impact,
                        point: hit.witness2,
                        normal: hit.normal2,
                    });
                }
            });
        }
    }
}
