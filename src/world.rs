use crate::Error;
use bytemuck::{Pod, Zeroable};

/// Maximum number of static planes evaluated by each body.
pub const MAX_PLANES: usize = 8;

/// Rigid sphere proxy. Vectors are in world space, except principal inertia.
/// Units are meters, kilograms, seconds, newtons and radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub position: [f32; 3],
    /// Unit quaternion in x, y, z, w order.
    pub orientation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    /// A zero inverse mass fixes the body in place.
    pub inverse_mass: f32,
    pub radius: f32,
    /// Principal moments about the center of mass, in body coordinates.
    pub principal_inertia: [f32; 3],
    /// Persistent world-space force applied at the center of mass.
    pub force: [f32; 3],
    /// Persistent world-space torque about the center of mass.
    pub torque: [f32; 3],
}

impl Body {
    /// Construct a solid sphere at rest. Use zero mass for a fixed body.
    pub fn sphere(position: [f32; 3], radius: f32, mass: f32) -> Self {
        let (inverse_mass, inertia) = if mass == 0.0 {
            (0.0, 0.0)
        } else {
            (mass.recip(), 0.4 * mass * radius * radius)
        };
        Self {
            position,
            orientation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            inverse_mass,
            radius,
            principal_inertia: [inertia; 3],
            force: [0.0; 3],
            torque: [0.0; 3],
        }
    }
}

/// One-sided solid half-space. The free side obeys `dot(normal, x) >= offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub normal: [f32; 3],
    pub offset: f32,
    /// Coulomb coefficient used for sphere-plane contact.
    pub friction: f32,
}

/// Fixed interval and solver settings for a world. The default is Z-up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub dt: f32,
    pub gravity: [f32; 3],
    pub iterations: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            dt: 0.005,
            gravity: [0.0, 0.0, -9.81],
            iterations: 8,
        }
    }
}

impl Settings {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if !(2.0_f32.powi(-20)..=1.0).contains(&self.dt) {
            return Err(Error::InvalidInput("dt must be between 2^-20 and 1 second"));
        }
        if !bounded(self.gravity, 2.0_f32.powi(20)) {
            return Err(Error::InvalidInput(
                "gravity must be finite and bounded by 2^20",
            ));
        }
        if !(1..=64).contains(&self.iterations) {
            return Err(Error::InvalidInput("iterations must be between 1 and 64"));
        }
        Ok(())
    }
}

// Records mirror the WGSL storage declarations field for field.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct BodyRecord {
    position_radius: [f32; 4],
    orientation: [f32; 4],
    linear_velocity_inv_mass: [f32; 4],
    angular_velocity: [f32; 4],
    force: [f32; 4],
    torque: [f32; 4],
    principal_inertia: [f32; 4],
}

impl BodyRecord {
    pub(crate) fn pack(body: Body, index: usize) -> Result<Self, Error> {
        let input_limit = 2.0_f32.powi(20);
        let positive_range = 2.0_f32.powi(-20)..=input_limit;
        let q_norm = length_squared(body.orientation);
        if !bounded(body.position, 2.0_f32.powi(30))
            || !bounded(body.linear_velocity, input_limit)
            || !bounded(body.angular_velocity, input_limit)
            || (body.inverse_mass != 0.0 && !positive_range.contains(&body.inverse_mass))
            || !positive_range.contains(&body.radius)
            || !(0.999..=1.001).contains(&q_norm)
            || !valid_wrench(body.force, body.torque)
            || !body.principal_inertia.into_iter().all(|inertia| {
                if body.inverse_mass == 0.0 {
                    (0.0..=input_limit).contains(&inertia)
                } else {
                    positive_range.contains(&inertia)
                }
            })
        {
            return Err(Error::InvalidBody(index));
        }
        Ok(Self {
            position_radius: lane(body.position, body.radius),
            orientation: body.orientation.map(|component| component / q_norm.sqrt()),
            linear_velocity_inv_mass: lane(body.linear_velocity, body.inverse_mass),
            angular_velocity: lane(body.angular_velocity, 0.0),
            force: lane(body.force, 0.0),
            torque: lane(body.torque, 0.0),
            principal_inertia: lane(body.principal_inertia, 0.0),
        })
    }

    pub(crate) fn unpack(self) -> Body {
        Body {
            position: xyz(self.position_radius),
            orientation: self.orientation,
            linear_velocity: xyz(self.linear_velocity_inv_mass),
            angular_velocity: xyz(self.angular_velocity),
            inverse_mass: self.linear_velocity_inv_mass[3],
            radius: self.position_radius[3],
            principal_inertia: xyz(self.principal_inertia),
            force: xyz(self.force),
            torque: xyz(self.torque),
        }
    }

    /// Mirrors BODY_KINEMATIC in rigid.wgsl.
    pub(crate) fn set_kinematic(&mut self) {
        self.angular_velocity[3] = 1.0;
    }

    pub(crate) const WRENCH_OFFSET: usize = std::mem::offset_of!(Self, force);
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PlaneRecord {
    normal_offset: [f32; 4],
    material: [f32; 4],
}

impl PlaneRecord {
    pub(crate) fn pack(plane: Plane, index: usize) -> Result<Self, Error> {
        let n2 = length_squared(plane.normal);
        if !(0.999..=1.001).contains(&n2)
            || !bounded([plane.offset], 2.0_f32.powi(30))
            || !(0.0..=4.0).contains(&plane.friction)
        {
            return Err(Error::InvalidPlane(index));
        }
        let length = n2.sqrt();
        Ok(Self {
            normal_offset: lane(
                plane.normal.map(|value| value / length),
                plane.offset / length,
            ),
            material: [plane.friction, 0.0, 0.0, 0.0],
        })
    }
}

pub(crate) fn bounded<const N: usize>(values: [f32; N], limit: f32) -> bool {
    values.into_iter().all(|value| value.abs() <= limit)
}

fn length_squared<const N: usize>(components: [f32; N]) -> f32 {
    components.into_iter().map(|value| value * value).sum()
}

pub(crate) fn valid_wrench(force: [f32; 3], torque: [f32; 3]) -> bool {
    let limit = 2.0_f32.powi(20);
    bounded(force, limit) && bounded(torque, limit)
}

pub(crate) fn lane([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

pub(crate) fn xyz([x, y, z, _]: [f32; 4]) -> [f32; 3] {
    [x, y, z]
}
