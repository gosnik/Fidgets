//! What a frame shows.

use std::f32::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use fidgets_physics::cpu::{Quat, SurfaceVertex, Vec3};
use glam::Mat4;

use crate::geometry::{rotation_from_z, Pose};

/// Meshes of `components.bin`.
pub const BLOCK: usize = 0;
pub const BALL: usize = 1;
pub const ROD: usize = 2;
pub const LINK: usize = 3;
pub const BOWL: usize = 4;
pub const MESHES: usize = 7;

/// Below this a color is transparent.
pub const OPAQUE: f32 = 0.999;

pub const COLORS: [[f32; 4]; 6] = [
    [1.0, 0.34, 0.36, 1.0],
    [0.16, 0.83, 0.73, 1.0],
    [0.66, 0.45, 1.0, 1.0],
    [1.0, 0.75, 0.22, 1.0],
    [0.28, 0.64, 1.0, 1.0],
    [1.0, 0.46, 0.73, 1.0],
];
pub const TABLE: [f32; 4] = [0.79, 0.73, 0.62, 1.0];
pub const WIRE: [f32; 4] = [0.9, 0.87, 0.55, 1.0];

pub fn palette(index: usize) -> [f32; 4] {
    COLORS[index % COLORS.len()]
}

/// Roughness and the channel of the texture.
#[derive(Clone, Copy, Debug)]
pub struct Finish(pub f32, pub u8);

pub const WOOD: Finish = Finish(0.3, 0);
pub const PLASTIC: Finish = Finish(0.3, 1);
pub const GLOSSY: Finish = Finish(0.12, 1);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Instance {
    pub model: [[f32; 4]; 4],
    pub tint: [f32; 4],
    /// Roughness, texture channel and texture scale.
    pub material: [f32; 4],
}

impl Instance {
    fn new(model: Mat4, tint: [f32; 4], Finish(roughness, texture): Finish) -> Self {
        let scale = if texture == 0 { 3.0 } else { 2.0 };
        let material = [roughness, f32::from(texture), scale, 0.0];
        Self { model: model.to_cols_array_2d(), tint, material }
    }

    pub fn is_opaque(&self) -> bool {
        self.tint[3] >= OPAQUE
    }

    pub fn center(&self) -> Vec3 {
        let [x, y, z, _] = self.model[3];
        Vec3::new(x, y, z)
    }
}

/// Triangles with an own shape in every frame.
pub struct Skin {
    pub vertices: Vec<SurfaceVertex>,
    pub look: Instance,
}

#[derive(Default)]
pub struct Drawing {
    pub meshes: Vec<(usize, Instance)>,
    pub skins: Vec<Skin>,
}

impl Drawing {
    pub fn mesh(&mut self, mesh: usize, pose: Pose, size: Vec3, color: [f32; 4], finish: Finish) {
        let model = Mat4::from_scale_rotation_translation(size, pose.rotation, pose.position);
        self.meshes.push((mesh, Instance::new(model, color, finish)));
    }

    pub fn block(&mut self, position: Vec3, size: Vec3, color: [f32; 4], finish: Finish) {
        self.mesh(BLOCK, Pose { position, rotation: Quat::IDENTITY }, size, color, finish);
    }

    pub fn ball(&mut self, position: Vec3, diameter: f32, color: [f32; 4], finish: Finish) {
        let pose = Pose { position, rotation: Quat::IDENTITY };
        self.mesh(BALL, pose, Vec3::splat(diameter), color, finish);
    }

    pub fn table(&mut self) {
        let size = Vec3::new(9.0, 5.0, 0.4);
        self.block(Vec3::new(0.0, 0.0, -0.2), size, TABLE, Finish(0.7, 0));
    }

    fn between(&mut self, mesh: usize, [a, b]: [Vec3; 2], width: f32, color: [f32; 4]) {
        let along = b - a;
        let pose = Pose { position: (a + b) * 0.5, rotation: rotation_from_z(along) };
        self.mesh(mesh, pose, Vec3::new(width, width, along.length()), color, PLASTIC);
    }

    pub fn line(&mut self, ends: [Vec3; 2], width: f32, color: [f32; 4]) {
        self.between(ROD, ends, width, color);
    }

    pub fn beam(&mut self, ends: [Vec3; 2], width: f32, color: [f32; 4]) {
        self.between(BLOCK, ends, width, color);
    }

    /// Six turns that end in points.
    pub fn coil(&mut self, [a, b]: [Vec3; 2]) {
        let along = b - a;
        let u = along.normalize().cross(Vec3::X).normalize();
        let w = along.normalize().cross(u);
        let point = |k: i32| {
            let t = k as f32 / 48.0;
            let (sin, cos) = (t * TAU * 6.0).sin_cos();
            a + along * t + (u * cos + w * sin) * (0.1 * (t * PI).sin())
        };
        for k in 1..=48 {
            self.line([point(k - 1), point(k)], 0.028, [1.0, 0.8, 0.25, 1.0]);
        }
    }

    pub fn skin(&mut self, vertices: Vec<SurfaceVertex>, color: [f32; 4], roughness: f32) {
        if !vertices.is_empty() {
            let look = Instance::new(Mat4::IDENTITY, color, Finish(roughness, 1));
            self.skins.push(Skin { vertices, look });
        }
    }

    /// A thin sheet, which shows both sides.
    pub fn sheet(
        &mut self,
        nodes: &[Vec3],
        triangles: &[[u32; 3]],
        color: [f32; 4],
        roughness: f32,
    ) {
        let mut vertices = Vec::new();
        for triangle in triangles {
            let [a, b, c] = triangle.map(|node| nodes[node as usize]);
            let Some(normal) = (b - a).cross(c - a).try_normalize() else { continue };
            for (side, corners) in [(normal, [a, b, c]), (-normal, [c, b, a])] {
                vertices.extend(corners.map(|p| SurfaceVertex {
                    position: p,
                    normal: side,
                    uv: [p.x, p.y],
                }));
            }
        }
        self.skin(vertices, color, roughness);
    }

    /// Order for drawing: opaque meshes by kind, then transparent ones from the
    /// back. Returns the number of opaque ones.
    pub fn sort(&mut self, eye: Vec3) -> usize {
        let distance = |instance: &Instance| instance.center().distance_squared(eye);
        self.meshes.sort_by(|(mesh_a, a), (mesh_b, b)| {
            b.is_opaque().cmp(&a.is_opaque()).then_with(|| {
                if a.is_opaque() {
                    mesh_a.cmp(mesh_b)
                } else {
                    distance(b).total_cmp(&distance(a))
                }
            })
        });
        for skin in self.skins.iter_mut().filter(|skin| !skin.look.is_opaque()) {
            let mut triangles: Vec<[SurfaceVertex; 3]> =
                skin.vertices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            let distance = |t: &[SurfaceVertex; 3]| {
                ((t[0].position + t[1].position + t[2].position) / 3.0).distance_squared(eye)
            };
            triangles.sort_by(|a, b| distance(b).total_cmp(&distance(a)));
            skin.vertices = triangles.into_iter().flatten().collect();
        }
        self.meshes.iter().take_while(|(_, instance)| instance.is_opaque()).count()
    }
}
