//! The XPBD lattices and the press of `material_toys.cpp`.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    math::{normalize_or, Vec3},
    SoftBody, SoftBodyDesc, SoftNodeDesc, SurfaceVertex,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LatticeShape {
    #[default]
    Cube,
    Tower,
    Mat,
    Arch,
    Ring,
    Twist,
    Pyramid,
    Hourglass,
    Dome,
    Helix,
    /// Two blocks under a platen.
    Press,
}

impl LatticeShape {
    /// The free-standing shapes, in the order of the archived app.
    pub const LATTICES: [Self; 10] = [
        Self::Cube,
        Self::Tower,
        Self::Mat,
        Self::Arch,
        Self::Ring,
        Self::Twist,
        Self::Pyramid,
        Self::Hourglass,
        Self::Dome,
        Self::Helix,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Tower => "Tower",
            Self::Mat => "Wide mat",
            Self::Arch => "Arch",
            Self::Ring => "Ring",
            Self::Twist => "Twist",
            Self::Pyramid => "Pyramid",
            Self::Hourglass => "Hourglass",
            Self::Dome => "Dome",
            Self::Helix => "Helix",
            Self::Press => "Press",
        }
    }

    fn dimensions(self) -> [usize; 3] {
        match self {
            Self::Cube | Self::Twist => [3, 3, 3],
            Self::Tower | Self::Pyramid | Self::Hourglass => [3, 3, 5],
            Self::Mat => [5, 3, 2],
            Self::Arch => [9, 2, 2],
            Self::Ring => [12, 2, 2],
            Self::Dome => [5, 5, 2],
            Self::Helix => [13, 2, 2],
            Self::Press => [4, 4, 4],
        }
    }

    /// Position of a grid node, and whether it is fixed.
    fn node(self, block: usize, [i, j, k]: [usize; 3]) -> (Vec3, bool) {
        const TURN: f32 = 6.283_185_3;
        const HALF_TURN: f32 = 3.141_592_7;
        let [nx, ny, nz] = self.dimensions();
        let [x, y, z] = [i, j, k].map(|index| index as f32);
        let spacing = match self {
            Self::Press => 0.3,
            Self::Tower => 0.5,
            Self::Mat => 0.55,
            _ => 0.75,
        };
        let rise = match self {
            Self::Tower => 0.55,
            Self::Mat => 0.45,
            _ => spacing,
        };
        let shift = if self == Self::Press { (block as f32 - 0.5) * 1.3 } else { 0.0 };
        let grid = Vec3::new(
            (x - (nx - 1) as f32 * 0.5) * spacing + shift,
            (y - (ny - 1) as f32 * 0.5) * spacing,
            0.22 + z * rise,
        );
        let ends = i == 0 || i == nx - 1;
        match self {
            Self::Press => (grid, false),
            Self::Cube | Self::Tower => (grid, k == 0),
            Self::Mat => (grid, k == 0 && ends),
            Self::Twist => {
                let (sin, cos) = ((z * 0.5).sin(), (z * 0.5).cos());
                (
                    Vec3::new(grid.x * cos - grid.y * sin, grid.x * sin + grid.y * cos, grid.z),
                    k == 0,
                )
            }
            Self::Pyramid | Self::Hourglass => {
                let height = z / (nz - 1) as f32;
                // A small flat cap gives the tip a finite volume.
                let width = if self == Self::Pyramid {
                    1.0 - 0.75 * height
                } else {
                    0.4 + 0.6 * (2.0 * height - 1.0).abs()
                };
                let side = |offset: f32| (offset - 1.0) * 0.85 * width;
                (Vec3::new(side(x), side(y), 0.22 + 2.0 * height), k == 0)
            }
            Self::Dome => {
                let [u, v] = [(x - 2.0) * 0.5, (y - 2.0) * 0.5];
                let height = 0.22 + 0.3 * z + 1.05 * (1.0 - u * u) * (1.0 - v * v);
                let rim = ends || j == 0 || j == ny - 1;
                (Vec3::new(1.15 * u, 1.15 * v, height), k == 0 && rim)
            }
            Self::Helix => {
                let angle = x * (TURN / (nx - 1) as f32);
                let radius = 0.8 + 0.32 * y;
                let height = 0.22 + 0.18 * x + 0.32 * z;
                (Vec3::new(radius * angle.cos(), radius * angle.sin(), height), i == 0)
            }
            Self::Arch | Self::Ring => {
                let ring = self == Self::Ring;
                let angle = x * if ring { TURN / nx as f32 } else { HALF_TURN / (nx - 1) as f32 };
                let radius = 0.8 + 0.4 * z;
                let base = if ring { 1.42 } else { 0.22 };
                (
                    Vec3::new(radius * angle.cos(), (y - 0.5) * 0.55, base + radius * angle.sin()),
                    if ring { i == 9 && k == 1 } else { ends },
                )
            }
        }
    }

    /// Unit masses, tetrahedra, their edges and the outer triangles.
    pub fn description(self) -> SoftBodyDesc {
        const PATTERN: [[usize; 4]; 6] =
            [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
        let [nx, ny, nz] = self.dimensions();
        let blocks = if self == Self::Press { 2 } else { 1 };
        let columns = if self == Self::Ring { nx } else { nx - 1 };
        let mut nodes = Vec::new();
        let mut tetrahedra = Vec::new();
        for block in 0..blocks {
            let offset = nodes.len();
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let (position, fixed) = self.node(block, [x, y, z]);
                        nodes.push(SoftNodeDesc::new(position, if fixed { 0.0 } else { 1.0 }));
                    }
                }
            }
            for z in 0..nz - 1 {
                for y in 0..ny - 1 {
                    for x in 0..columns {
                        let corner = |k: usize| {
                            let [x, y, z] = [x + (k & 1), y + (k >> 1 & 1), z + (k >> 2 & 1)];
                            (offset + x % nx + nx * (y + ny * z)) as u32
                        };
                        tetrahedra.extend(PATTERN.map(|tet| tet.map(corner)));
                    }
                }
            }
        }
        let (edges, surface) = shell(&nodes, &tetrahedra);
        SoftBodyDesc {
            nodes,
            edges,
            tetrahedra,
            surface,
            edge_compliance: if self == Self::Press { 0.0008 } else { 0.0003 },
            ..Default::default()
        }
    }
}

/// Unique edges and outward boundary triangles of a tetrahedral mesh.
fn shell(nodes: &[SoftNodeDesc], tetrahedra: &[[u32; 4]]) -> (Vec<[u32; 2]>, Vec<[u32; 3]>) {
    let mut edges = BTreeSet::new();
    let mut faces = BTreeMap::new();
    let position = |node: u32| nodes[node as usize].position;
    for tet in tetrahedra {
        for a in 0..4 {
            for b in a + 1..4 {
                edges.insert([tet[a].min(tet[b]), tet[a].max(tet[b])]);
            }
            let mut face = [0; 3];
            for (corner, node) in face.iter_mut().zip((0..4).filter(|&i| i != a)) {
                *corner = tet[node];
            }
            let [p, q, r] = face.map(position);
            if (q - p).cross(r - p).dot(position(tet[a]) - p) > 0.0 {
                face.swap(1, 2);
            }
            let mut key = face;
            key.sort_unstable();
            let entry = faces.entry(key).or_insert((0, face));
            *entry = (entry.0 + 1, face);
        }
    }
    let boundary = faces.into_values().filter(|(count, _)| *count == 1).map(|(_, face)| face);
    (edges.into_iter().collect(), boundary.collect())
}

/// A lattice, or two blocks under a press, that a pointer can grab.
#[derive(Clone, Debug)]
pub struct ElasticLattice {
    shape: LatticeShape,
    pub(crate) body: SoftBody,
    /// Height of the press plate.
    pub platen: f32,
    /// The held node and where it is pulled.
    pub grab: Option<(usize, Vec3)>,
    grab_plane: [Vec3; 2],
    accumulator: f64,
}

impl ElasticLattice {
    pub const DT: f32 = 1.0 / 120.0;
    pub const ITERATIONS: usize = 12;
    /// Height at which the floor holds a node.
    pub const FLOOR: f32 = 0.18;

    pub fn new(shape: LatticeShape) -> Self {
        let body = SoftBody::new(shape.description()).expect("the built-in shapes are valid");
        Self::from_body(shape, body)
    }

    /// Use a changed body, such as one with reordered or softer constraints,
    /// with the pointer, floor and platen rules of a shape.
    pub fn from_body(shape: LatticeShape, body: SoftBody) -> Self {
        Self { shape, body, platen: 1.7, grab: None, grab_plane: [Vec3::ZERO; 2], accumulator: 0.0 }
    }

    pub fn shape(&self) -> LatticeShape {
        self.shape
    }

    pub fn body(&self) -> &SoftBody {
        &self.body
    }

    pub fn is_press(&self) -> bool {
        self.shape == LatticeShape::Press
    }

    /// Velocity decay rate in 1/s.
    pub fn damping(&self) -> f32 {
        if self.is_press() {
            2.2
        } else {
            0.8
        }
    }

    /// Hold the free node nearest to the eye along a unit ray.
    pub fn begin_grab(&mut self, origin: Vec3, direction: Vec3) -> bool {
        self.grab = None;
        let mut best = f32::INFINITY;
        let reach = if self.is_press() { 0.3 } else { 0.22 };
        for (index, node) in self.body.nodes.iter().enumerate() {
            let along = (node.position - origin).dot(direction);
            if node.inverse_mass == 0.0 || along < 0.0 {
                continue;
            }
            if (node.position - origin - direction * along).length() < reach && along < best {
                best = along;
                self.grab = Some((index, node.position));
                self.grab_plane = [node.position, direction];
            }
        }
        self.grab.is_some()
    }

    /// Move the held node in the plane it was grabbed in.
    pub fn move_grab(&mut self, origin: Vec3, direction: Vec3) {
        let [point, normal] = self.grab_plane;
        let slope = direction.dot(normal);
        let Some((_, target)) = &mut self.grab else {
            return;
        };
        if slope.abs() < 1e-6 {
            return;
        }
        let along = (point - origin).dot(normal) / slope;
        if along > 0.0 {
            *target = origin + direction * along;
        }
        *target = target.clamp(Vec3::new(-3.0, -2.0, 0.15), Vec3::new(3.0, 2.0, 4.0));
    }

    /// Change the velocity of all free nodes.
    pub fn push(&mut self, velocity: Vec3) {
        for node in self.body.nodes.iter_mut().filter(|node| node.inverse_mass > 0.0) {
            node.velocity += velocity;
        }
    }

    pub fn step(&mut self) {
        let dt = Self::DT;
        let press = self.is_press();
        for node in &mut self.body.nodes {
            node.initial = node.position;
            if node.inverse_mass > 0.0 {
                node.velocity.z -= 4.0 * dt;
                node.position += node.velocity * dt;
            }
        }
        self.body.reset_multipliers();
        for _ in 0..Self::ITERATIONS {
            self.body.project_elements(dt);
            if let Some((index, target)) = self.grab {
                let node = &mut self.body.nodes[index];
                node.position += (target - node.position) * 0.18;
            }
            for node in self.body.nodes.iter_mut().filter(|node| node.inverse_mass > 0.0) {
                let position = &mut node.position;
                position.z = position.z.max(Self::FLOOR);
                if press && position.x.abs() < 1.85 && position.y.abs() < 1.1 {
                    position.z = position.z.min(self.platen);
                }
            }
        }
        let rate = (-dt * self.damping()).exp() / dt;
        for node in &mut self.body.nodes {
            node.velocity = (node.position - node.initial) * rate;
            if node.position.z <= Self::FLOOR + 0.001 {
                node.velocity.x *= 0.85;
                node.velocity.y *= 0.85;
            }
        }
    }

    /// Run the fixed steps due after `elapsed` seconds.
    pub fn advance(&mut self, elapsed: f64) {
        for _ in due_steps(&mut self.accumulator, elapsed, Self::DT) {
            self.step();
        }
    }

    /// Smooth triangles of the outer surface.
    pub fn surface(&self) -> Vec<SurfaceVertex> {
        let positions: Vec<_> = self.body.nodes.iter().map(|node| node.position).collect();
        soft_surface(&positions, &self.body.description.surface)
    }
}

/// Count the fixed steps due, and carry the rest. Long frames are cut short.
pub(crate) fn due_steps(accumulator: &mut f64, elapsed: f64, dt: f32) -> std::ops::Range<u32> {
    if !(elapsed.is_finite() && elapsed > 0.0) {
        return 0..0;
    }
    let dt = f64::from(dt);
    *accumulator += elapsed.min(0.05);
    let mut steps = 0;
    while *accumulator + 1e-12 >= dt {
        *accumulator -= dt;
        steps += 1;
    }
    0..steps
}

/// Triangles with area-weighted vertex normals.
pub(crate) fn soft_surface(positions: &[Vec3], faces: &[[u32; 3]]) -> Vec<SurfaceVertex> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for face in faces {
        let [a, b, c] = face.map(|node| positions[node as usize]);
        for &node in face {
            normals[node as usize] += (b - a).cross(c - a);
        }
    }
    faces
        .iter()
        .flatten()
        .map(|&node| {
            let position = positions[node as usize];
            SurfaceVertex {
                position,
                normal: normalize_or(normals[node as usize], Vec3::Z),
                uv: [position.x, position.z],
            }
        })
        .collect()
}
