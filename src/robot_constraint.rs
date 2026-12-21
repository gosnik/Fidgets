use glam::{Quat, Vec3};

use crate::{
    robot::{optional_body, unit, valid_vector, JointRecord, NONE},
    world::lane,
    Body, Error,
};

const JOINT: u32 = 1;
const SPRING: u32 = 2;
const MOUNTED: u32 = 3;
const GEAR: u32 = 4;
const HARD_LINEAR: u32 = 1;
const HARD_ANGULAR: u32 = 2;
const FRACTURES: u32 = 4;
const MAX_STIFFNESS: f32 = 1.0e10;

/// A point joint, optionally with an angular part. Infinite stiffness makes
/// an AVBD hard constraint; a finite value makes a spring in N/m.
///
/// A missing first body anchors the joint to the world, with `anchors[0]` in
/// world coordinates. The other anchors are in body coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointJoint {
    pub bodies: [Option<usize>; 2],
    pub anchors: [[f32; 3]; 2],
    pub linear_stiffness: f32,
    /// Stiffness of the angular error times `torque_arm`, in N/m.
    pub angular_stiffness: f32,
    /// Orientation of B in A's frame that the angular part holds.
    pub relative_rotation: [f32; 4],
    /// Length that converts the angular error in radians to metres.
    pub torque_arm: f32,
    /// Angular multiplier at which the joint breaks for good. Only a rigid
    /// angular part accumulates this multiplier.
    pub fracture: f32,
}

impl PointJoint {
    /// A rigid ball joint with free rotation.
    pub fn ball(bodies: [Option<usize>; 2], anchors: [[f32; 3]; 2]) -> Self {
        Self {
            bodies,
            anchors,
            linear_stiffness: f32::INFINITY,
            angular_stiffness: 0.0,
            relative_rotation: [0.0, 0.0, 0.0, 1.0],
            torque_arm: 1.0,
            fracture: f32::INFINITY,
        }
    }

    /// A rigid weld that keeps the present relative orientation of its bodies.
    /// `torque_arm` should be comparable to the size of the welded parts. The
    /// C++ engine uses the squared diagonal of the two summed box sizes.
    pub fn weld(
        bodies: [Option<usize>; 2],
        anchors: [[f32; 3]; 2],
        state: &[Body],
        torque_arm: f32,
    ) -> Result<Self, Error> {
        let rotation = |body: Option<usize>| match body {
            None => Ok(Quat::IDENTITY),
            Some(index) => state
                .get(index)
                .map(|body| Quat::from_array(body.orientation).normalize())
                .ok_or(Error::InvalidBody(index)),
        };
        let relative = rotation(bodies[0])?.conjugate() * rotation(bodies[1])?;
        Ok(Self {
            angular_stiffness: f32::INFINITY,
            relative_rotation: relative.to_array(),
            torque_arm,
            ..Self::ball(bodies, anchors)
        })
    }
}

/// A spring along the line between two anchors, with no damping of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceSpring {
    pub bodies: [Option<usize>; 2],
    pub anchors: [[f32; 3]; 2],
    pub stiffness: f32,
    /// `None` measures the length when the world is created.
    pub rest_length: Option<f32>,
}

/// A coil from a fixed base to a moving platform. It resists sideways motion
/// and damps the travel of the platform's anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountedSpring {
    /// The base, with zero inverse mass, and the platform.
    pub bodies: [usize; 2],
    pub anchors: [[f32; 3]; 2],
    /// Unit coil direction in world coordinates.
    pub axis: [f32; 3],
    pub stiffness: f32,
    pub rest_length: Option<f32>,
    pub shear_stiffness: f32,
    /// Damping of the platform's anchor in N·s/m.
    pub damping: f32,
}

/// Couples the turns of two bodies as `angle_a + ratio * angle_b = 0`,
/// measured from their orientations when the world is created. Pair it with
/// revolute joints or two point joints that hold each axle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GearJoint {
    pub bodies: [usize; 2],
    /// Unit axles in the coordinates of each body.
    pub axes: [[f32; 3]; 2],
    /// Radius of B over radius of A for meshing external gears.
    pub ratio: f32,
}

/// A constraint beyond [`RevoluteJoint`](crate::RevoluteJoint).
/// Like a joint, it keeps its two bodies from colliding.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Constraint {
    Point(PointJoint),
    Spring(DistanceSpring),
    Mounted(MountedSpring),
    Gear(GearJoint),
}

/// AVBD parameters for [`Constraint`] rows. The defaults match the C++ world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintSettings {
    /// Fraction of an existing error that a step leaves in place, in 0..=1.
    pub alpha: f32,
    pub beta_linear: f32,
    pub beta_angular: f32,
    /// Decay of multipliers and penalties between steps, in 0..=1.
    pub gamma: f32,
    /// Fraction of a revolute joint's multipliers kept for the next step.
    /// Zero starts every step cold. The C++ joints keep `alpha * gamma`, or
    /// 0.85. Values near one can ring when a step has few iterations.
    pub revolute_warm_start: f32,
}

impl Default for ConstraintSettings {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            beta_linear: 1.0e4,
            beta_angular: 100.0,
            gamma: 0.999,
            revolute_warm_start: 0.0,
        }
    }
}

impl ConstraintSettings {
    pub(crate) fn validate(self) -> Result<(), Error> {
        let fractions = [self.alpha, self.gamma, self.revolute_warm_start];
        let ramps = [self.beta_linear, self.beta_angular];
        if fractions
            .into_iter()
            .all(|value| (0.0..=1.0).contains(&value))
            && ramps
                .into_iter()
                .all(|value| (0.0..=MAX_STIFFNESS).contains(&value))
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid constraint solver settings"))
        }
    }
}

/// Accepted state of one [`Constraint`], in creation order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintState {
    /// The joint has fractured and no longer acts.
    pub broken: bool,
    /// Multiplier of a point joint's rigid linear part, in newtons on A.
    pub linear_multiplier: [f32; 3],
    /// Multiplier of the angular part. Scale by `torque_arm` for a torque.
    pub angular_multiplier: [f32; 3],
    /// Accumulated turns of a gear pair in radians.
    pub gear_angles: [f32; 2],
}

impl Constraint {
    pub(crate) fn endpoints(&self) -> [Option<usize>; 2] {
        match self {
            Self::Point(joint) => joint.bodies,
            Self::Spring(spring) => spring.bodies,
            Self::Mounted(spring) => spring.bodies.map(Some),
            Self::Gear(gear) => gear.bodies.map(Some),
        }
    }

    /// The same constraint between other bodies. Mounted springs and gears
    /// need two of them.
    pub(crate) fn attached(mut self, bodies: [Option<usize>; 2]) -> Option<Self> {
        match &mut self {
            Self::Point(joint) => joint.bodies = bodies,
            Self::Spring(spring) => spring.bodies = bodies,
            Self::Mounted(MountedSpring { bodies: ends, .. })
            | Self::Gear(GearJoint { bodies: ends, .. }) => *ends = [bodies[0]?, bodies[1]?],
        }
        Some(self)
    }

    pub(crate) fn can_break(&self) -> bool {
        matches!(self, Self::Point(joint) if joint.fracture != f32::INFINITY)
    }

    pub(crate) fn pack(&self, bodies: &[Body]) -> Option<JointRecord> {
        let [a, b] = self.endpoints();
        let ids = [
            optional_body(a, bodies.len())?,
            optional_body(b, bodies.len())?,
        ];
        if ids[0] == ids[1] || ids[1] == NONE {
            return None;
        }
        let mut record: JointRecord = bytemuck::Zeroable::zeroed();
        match self {
            Self::Point(joint) => {
                let stiffness = |value: f32| {
                    (value == f32::INFINITY || (0.0..=MAX_STIFFNESS).contains(&value))
                        .then_some(value.min(MAX_STIFFNESS))
                };
                let rotation = Quat::from_array(joint.relative_rotation);
                if !joint.anchors.into_iter().all(valid_vector)
                    || !(0.999..=1.001).contains(&rotation.length_squared())
                    || !(1.0e-3..=1024.0).contains(&joint.torque_arm)
                    || joint.fracture.is_nan()
                    || joint.fracture < 0.0
                {
                    return None;
                }
                let mut flags = 0;
                if joint.linear_stiffness == f32::INFINITY {
                    flags |= HARD_LINEAR;
                }
                if joint.angular_stiffness == f32::INFINITY {
                    flags |= HARD_ANGULAR;
                }
                if self.can_break() {
                    flags |= FRACTURES;
                }
                record.ids = [ids[0], ids[1], JOINT, flags];
                record.anchor_a = lane(joint.anchors[0], stiffness(joint.linear_stiffness)?);
                record.anchor_b = lane(joint.anchors[1], stiffness(joint.angular_stiffness)?);
                record.axis_a = [joint.torque_arm, joint.fracture.min(f32::MAX), 0.0, 0.0];
                record.reference_a = rotation.normalize().to_array();
            }
            Self::Spring(spring) => {
                record = pack_spring(
                    ids,
                    spring.anchors,
                    spring.stiffness,
                    spring.rest_length,
                    bodies,
                )?;
                record.ids[2] = SPRING;
            }
            Self::Mounted(spring) => {
                let axis = unit(spring.axis)?;
                if bodies[spring.bodies[0]].inverse_mass != 0.0
                    || !(0.0..=MAX_STIFFNESS).contains(&spring.shear_stiffness)
                    || !(0.0..=MAX_STIFFNESS).contains(&spring.damping)
                {
                    return None;
                }
                record = pack_spring(
                    ids,
                    spring.anchors,
                    spring.stiffness,
                    spring.rest_length,
                    bodies,
                )?;
                let offset = world_point(bodies, ids[1], spring.anchors[1])
                    - world_point(bodies, ids[0], spring.anchors[0]);
                record.ids[2] = MOUNTED;
                record.axis_a = [spring.shear_stiffness, spring.damping, 0.0, 0.0];
                record.reference_a = axis.extend(0.0).to_array();
                record.reference_b = (offset - axis * offset.dot(axis)).extend(0.0).to_array();
            }
            Self::Gear(gear) => {
                let axes = [unit(gear.axes[0])?, unit(gear.axes[1])?];
                if !(gear.ratio > 0.0 && gear.ratio <= 1024.0) {
                    return None;
                }
                let angle = |side: usize| {
                    let q = Quat::from_array(bodies[gear.bodies[side]].orientation);
                    2.0 * Vec3::new(q.x, q.y, q.z).dot(axes[side]).atan2(q.w)
                };
                record.ids = [ids[0], ids[1], GEAR, 0];
                record.axis_a = [gear.ratio, 0.0, angle(0), angle(1)];
                record.reference_a = axes[0].extend(0.0).to_array();
                record.reference_b = axes[1].extend(0.0).to_array();
            }
        }
        Some(record)
    }
}

fn world_point(bodies: &[Body], id: u32, anchor: [f32; 3]) -> Vec3 {
    let anchor = Vec3::from_array(anchor);
    match bodies.get(id as usize) {
        Some(body) => Vec3::from_array(body.position) + Quat::from_array(body.orientation) * anchor,
        None => anchor,
    }
}

fn pack_spring(
    ids: [u32; 2],
    anchors: [[f32; 3]; 2],
    stiffness: f32,
    rest_length: Option<f32>,
    bodies: &[Body],
) -> Option<JointRecord> {
    let rest = rest_length.unwrap_or_else(|| {
        world_point(bodies, ids[0], anchors[0]).distance(world_point(bodies, ids[1], anchors[1]))
    });
    if !anchors.into_iter().all(valid_vector)
        || !(stiffness > 0.0 && stiffness <= MAX_STIFFNESS)
        || !(0.0..=1.0e6).contains(&rest)
    {
        return None;
    }
    let mut record: JointRecord = bytemuck::Zeroable::zeroed();
    record.ids = [ids[0], ids[1], 0, 0];
    record.anchor_a = lane(anchors[0], stiffness);
    record.anchor_b = lane(anchors[1], rest);
    Some(record)
}
