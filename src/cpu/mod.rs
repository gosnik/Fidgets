//! CPU ports of the archived solvers. They follow the C++ order of
//! operations, serve as the reference for the GPU solvers, and run where
//! compute shaders are missing.

mod cord;
mod deformable;
mod elastic;
pub(crate) mod math;

pub use cord::AvbdCord;
pub use deformable::{
    NodeTarget, SoftBody, SoftBodyDesc, SoftCollision, SoftNode, SoftNodeDesc, SurfaceTarget,
};
pub use elastic::{ElasticLattice, LatticeShape};
pub use math::{Mat3, Quat, Vec3};

/// One vertex of a mesh made for display.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: [f32; 2],
}

/// Decides which surfaces collide.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollisionFilter {
    pub category: u32,
    pub mask: u32,
    /// Equal positive groups always collide and equal negative groups never
    /// do. Otherwise each mask must accept the other's category.
    pub group: i32,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self { category: 1, mask: u32::MAX, group: 0 }
    }
}

impl CollisionFilter {
    pub fn allows(self, other: Self) -> bool {
        if self.group != 0 && self.group == other.group {
            return self.group > 0;
        }
        self.category & other.mask != 0 && other.category & self.mask != 0
    }
}
