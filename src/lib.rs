//! Headless, GPU-resident rigid-body and XPBD chain stepping from Fidgets.

mod chain;
mod cord;
mod coupled;
mod coupled_pointer;
pub mod cpu;
mod gpu;
mod grains;
mod kernel;
mod large;
mod live;
mod material;
mod robot;
mod robot_constraint;
mod robot_hull;
mod robot_interval;
pub mod scene;
mod scene_world;
mod soft;
mod solid;
mod surface;
mod view;
mod world;

pub use chain::{ChainParticle, ChainSettings, ChainSnapshot, XpbdChain, MAX_CHAIN_PARTICLES};
pub use cord::{CordSnapshot, CordWorld};
pub use coupled::{
    CoupledMaterial, CoupledScene, CoupledSnapshot, CoupledSoftBody, CoupledSoftState, CoupledWorld, SoftAttachment,
    SurfaceContactSample,
};
pub use coupled_pointer::{CoupledHit, CoupledPointer, CoupledTarget};
pub use fidgets_contact as contact;
pub use gpu::{GpuContext, GpuWorld, Snapshot, WorldStatus};
pub use grains::{
    GrainContactSample, GrainLoad, GrainPartner, GrainSettings, GrainSnapshot, GrainWorld,
};
pub use live::{BodyId, ColliderId, ConstraintId, JointId, LiveWorld};
pub use material::{MaterialSettings, MaterialSnapshot, MaterialTarget, MaterialWorld};
pub use robot::{
    Collider, ColliderShape, ContactSample, JointFeedbackDrive, JointState, PairUsage,
    PositionMotor, RayHit, RayQuery, RevoluteJoint, RobotGpuContext, RobotMicrostep,
    RobotMicrostepState, RobotScene, RobotSchedule, RobotSnapshot, RobotWorld, Soil, SoilContact,
    TerrainMaterial, TerrainMaterialMap,
};
pub use robot_constraint::{
    Constraint, ConstraintSettings, ConstraintState, DistanceSpring, GearJoint, MountedSpring,
    PointJoint,
};
pub use robot_interval::{Activity, Impulse, ImpulsePoint, Sleeping, StepError, StepReport};
pub use scene_world::SceneWorld;
pub use soft::{Platen, SoftNodeState, SoftSettings, SoftSnapshot, SoftWorld, SurfaceLimit};
pub use solid::{Solid, SolidReaction};
pub use surface::SurfaceMesher;
pub use view::{BodyPose, CoupledView, Viewable, Viewer};
pub use world::{Body, Plane, Settings, MAX_PLANES};

/// Construction, validation, or device readback errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no headless compute adapter available")]
    NoAdapter,
    #[error("requesting a compute device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    #[error("creating the Fidgets compute pipeline: {0}")]
    Pipeline(wgpu::Error),
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("invalid body at index {0}")]
    InvalidBody(usize),
    #[error("invalid plane at index {0}")]
    InvalidPlane(usize),
    #[error("invalid collider at index {0}")]
    InvalidCollider(usize),
    #[error("collider {collider} exceeds the 64-cell contact window on height field {terrain}")]
    HeightFieldFootprint { collider: usize, terrain: usize },
    #[error("invalid joint or motor at index {0}")]
    InvalidJoint(usize),
    #[error("invalid constraint at index {0}")]
    InvalidConstraint(usize),
    #[error("invalid ray query at index {0}")]
    InvalidRay(usize),
    #[error("world exceeds the compute device's buffer or dispatch limits")]
    DeviceLimits,
    #[error("GPU readback failed: {0}")]
    Readback(#[from] wgpu::BufferAsyncError),
    #[error("reading mapped GPU memory: {0}")]
    ReadbackRange(#[from] wgpu::MapRangeError),
    #[error("GPU readback callback was dropped")]
    ReadbackDisconnected,
}
