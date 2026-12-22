//! Boxes and spheres that grains and material points touch.

use bytemuck::{Pod, Zeroable};

use crate::{
    cpu::{CollisionFilter, Quat, Shape, Vec3},
    world::lane,
    Error,
};

/// A fixed or prescribed box or sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    pub shape: Shape,
    /// Edge lengths of a box. A sphere takes its diameter from X.
    pub size: Vec3,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub friction: f32,
    pub filter: CollisionFilter,
}

impl Default for Solid {
    fn default() -> Self {
        Self {
            shape: Shape::Box,
            size: Vec3::ONE,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            friction: 0.5,
            filter: CollisionFilter::default(),
        }
    }
}

/// Impulse on a solid since the world began, with its moment about the
/// center of the solid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidReaction {
    pub impulse: Vec3,
    pub angular_impulse: Vec3,
}

/// Words per solid for sums of the current step, then for accepted sums.
pub(crate) const SUM_WORDS: u64 = 16;
pub(crate) const TOTAL_WORDS: u64 = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SolidRecord {
    position_shape: [f32; 4],
    half_radius: [f32; 4],
    rotation: [f32; 4],
    velocity_mass: [f32; 4],
    spin_friction: [f32; 4],
    inertia: [f32; 4],
    filter: [u32; 4],
}

impl Solid {
    pub(crate) fn pack(&self) -> Result<SolidRecord, Error> {
        let small = |v: Vec3| v.to_array().iter().all(|x| x.abs() <= 1.0e6);
        let sphere = self.shape == Shape::Sphere;
        let size = if sphere { Vec3::splat(self.size.x) } else { self.size };
        if ![self.position, self.velocity, self.angular_velocity].into_iter().all(small)
            || !size.to_array().iter().all(|x| (1.0e-6..=1.0e6).contains(x))
            || !(0.999..=1.001).contains(&self.rotation.length_squared())
            || !(0.0..=10.0).contains(&self.friction)
        {
            return Err(Error::InvalidInput("invalid solid"));
        }
        let half = size * 0.5;
        let radius = if sphere { half.x } else { half.length() };
        let CollisionFilter { category, mask, group } = self.filter;
        Ok(SolidRecord {
            position_shape: lane(self.position.to_array(), if sphere { 1.0 } else { 0.0 }),
            half_radius: lane(half.to_array(), radius),
            rotation: self.rotation.normalize().to_array(),
            velocity_mass: lane(self.velocity.to_array(), 0.0),
            spin_friction: lane(self.angular_velocity.to_array(), self.friction),
            inertia: [0.0; 4],
            filter: [category, mask, group as u32, 1],
        })
    }
}

/// Accepted records, then as many in work. Never empty.
pub(crate) fn pack_solids(solids: &[Solid]) -> Result<Vec<SolidRecord>, Error> {
    let mut records = solids.iter().map(Solid::pack).collect::<Result<Vec<_>, _>>()?;
    records.extend_from_within(..);
    if records.is_empty() {
        records.push(SolidRecord::zeroed());
    }
    Ok(records)
}

/// Read accepted sums from the words after those of the current step.
pub(crate) fn unpack_reactions(words: &[u32]) -> Vec<SolidReaction> {
    words
        .chunks_exact(TOTAL_WORDS as usize)
        .map(|row| {
            let [x, y, z, u, v, w] = std::array::from_fn(|i| f32::from_bits(row[i]));
            SolidReaction { impulse: Vec3::new(x, y, z), angular_impulse: Vec3::new(u, v, w) }
        })
        .collect()
}

/// Value of a 64-bit fixed-point sum.
pub(crate) fn unpack_fixed([low, high]: [u32; 2], scale: f32) -> f64 {
    let bits = (u64::from(high) << 32 | u64::from(low)) as i64;
    bits as f64 / 2f64.powi(32) / f64::from(scale)
}
