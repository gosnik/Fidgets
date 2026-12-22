//! Slime in a tray, ported from `SlimeToy` in `material_toys.cpp`.

use super::{
    elastic::due_steps,
    math::{bounded, Mat3, Vec3},
    SurfaceVertex,
};

const NODES: i32 = 26;
const SPACING: f32 = 0.2;
const OFFSET: Vec3 = Vec3::new(2.6, 2.6, 0.4);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlimePoint {
    pub position: Vec3,
    pub velocity: Vec3,
    pub affine: Mat3,
    pub strain: Mat3,
    /// Current volume over rest volume.
    pub volume: f32,
    grip_weight: f32,
    grip_offset: Vec3,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SlimeTool {
    #[default]
    Pull,
    Poke,
    Twist,
}

/// Viscoelastic material that stretches and then flows.
#[derive(Clone, Debug)]
pub struct Slime {
    pub points: Vec<SlimePoint>,
    pub tool: SlimeTool,
    pub held: bool,
    pub target: Vec3,
    pub previous_target: Vec3,
    grid: Vec<(Vec3, f32)>,
    plane: (Vec3, Vec3),
    pending: f64,
}

impl Default for Slime {
    fn default() -> Self {
        Self::new()
    }
}

fn index([x, y, z]: [i32; 3], n: i32) -> usize {
    ((z * n + y) * n + x) as usize
}

fn node_position(node: [i32; 3]) -> Vec3 {
    Vec3::from(node.map(|i| i as f32)) * SPACING - OFFSET
}

/// Visit the grid nodes around a point with weight and offset.
fn stencil(position: Vec3, mut visit: impl FnMut(usize, f32, Vec3)) {
    let q = (position + OFFSET) * (1.0 / SPACING);
    let base = q.to_array().map(|x| (x - 0.5).floor() as i32);
    let weights: [[f32; 3]; 3] = std::array::from_fn(|axis| {
        let f = q[axis] - base[axis] as f32;
        [0.5 * (1.5 - f) * (1.5 - f), 0.75 - (f - 1.0) * (f - 1.0), 0.5 * (f - 0.5) * (f - 0.5)]
    });
    for step in 0..27 {
        let [x, y, z] = [step % 3, step / 3 % 3, step / 9];
        let node = [base[0] + x, base[1] + y, base[2] + z];
        if node.iter().all(|i| (0..NODES).contains(i)) {
            let weight = weights[0][x as usize] * weights[1][y as usize] * weights[2][z as usize];
            visit(index(node, NODES), weight, node_position(node) - position);
        }
    }
}

impl Slime {
    pub const DT: f32 = 1.0 / 480.0;

    pub fn new() -> Self {
        let mut points = Vec::new();
        for step in 0..9 * 15 * 15 {
            let [x, y, z] = [step % 15, step / 15 % 15, step / 225];
            let p = Vec3::new((x - 7) as f32 * 0.12, (y - 7) as f32 * 0.12, 0.4 + z as f32 * 0.12);
            let height = p.z - 0.82;
            if (p.x * p.x + p.y * p.y) / 0.85 + height * height / 0.5 < 1.0 {
                points.push(SlimePoint {
                    position: p,
                    velocity: Vec3::ZERO,
                    affine: Mat3::default(),
                    strain: Mat3::IDENTITY,
                    volume: 1.0,
                    grip_weight: 0.0,
                    grip_offset: Vec3::ZERO,
                });
            }
        }
        Self {
            points,
            tool: SlimeTool::default(),
            held: false,
            target: Vec3::ZERO,
            previous_target: Vec3::ZERO,
            grid: vec![Default::default(); (NODES * NODES * NODES) as usize],
            plane: Default::default(),
            pending: 0.0,
        }
    }

    /// Grab the first material on a ray. Returns whether there was any.
    pub fn begin_grab(&mut self, origin: Vec3, direction: Vec3) -> bool {
        let mut nearest = f32::INFINITY;
        let mut picked = None;
        for point in &self.points {
            let delta = point.position - origin;
            let t = delta.dot(direction);
            if t > 0.0 && t < nearest && (delta - direction * t).length() < 0.2 {
                nearest = t;
                picked = Some(point.position);
            }
        }
        self.held = picked.is_some();
        let Some(target) = picked else { return false };
        self.target = target;
        self.previous_target = target;
        self.plane = (target, direction);
        for point in &mut self.points {
            point.grip_offset = point.position - target;
            point.grip_weight = (1.0 - point.grip_offset.length() / 0.5).max(0.0);
        }
        true
    }

    /// Move the grip in the plane that faced the ray when it began.
    pub fn move_grab(&mut self, origin: Vec3, direction: Vec3) {
        let (point, normal) = self.plane;
        let denominator = direction.dot(normal);
        if !self.held || denominator.abs() < 1e-6 {
            return;
        }
        let t = (point - origin).dot(normal) / denominator;
        if t < 0.0 {
            return;
        }
        self.previous_target = self.target;
        self.target =
            (origin + direction * t).clamp(Vec3::new(-1.8, -1.8, 0.25), Vec3::new(1.8, 1.8, 3.3));
    }

    pub fn step(&mut self) {
        let dt = Self::DT;
        let inverse = 1.0 / SPACING;
        let grid = &mut self.grid;
        grid.fill(Default::default());
        for point in &mut self.points {
            if self.held && self.tool == SlimeTool::Pull {
                let reach = bounded(self.target + point.grip_offset - point.position, 1.0);
                point.velocity += (reach * 120.0 - point.velocity * 8.0) * (dt * point.grip_weight);
            }
            let stress =
                (point.strain - Mat3::IDENTITY) * 8.0 + Mat3::IDENTITY * (45.0 * point.volume.ln());
            let affine = point.affine - stress * (dt * 4.0 * inverse * inverse);
            stencil(point.position, |node, weight, delta| {
                let (momentum, mass) = &mut grid[node];
                *mass += weight;
                *momentum += (point.velocity + affine * delta) * weight;
            });
        }
        for step in 0..NODES * NODES * NODES {
            let node = [step % NODES, step / NODES % NODES, step / (NODES * NODES)];
            let (velocity, mass) = &mut grid[step as usize];
            if *mass < 1e-8 {
                continue;
            }
            let mut v = *velocity / *mass + Vec3::new(0.0, 0.0, -4.0) * dt;
            if self.held && self.tool != SlimeTool::Pull {
                let delta = node_position(node) - self.target;
                let distance = delta.length();
                if distance < 0.65 {
                    let desired = if self.tool == SlimeTool::Poke {
                        Vec3::new(0.0, 0.0, -2.0)
                    } else {
                        Vec3::new(-delta.y * 8.0, delta.x * 8.0, 0.2)
                    };
                    v += (desired - v) * (0.18 * (1.0 - distance / 0.65));
                }
            }
            for axis in 0..2 {
                if node[axis] < 4 {
                    v[axis] = v[axis].max(0.0);
                }
                if node[axis] > NODES - 5 {
                    v[axis] = v[axis].min(0.0);
                }
            }
            if node[2] < 4 && v.z < 0.0 {
                v = Vec3::new(v.x * 0.98, v.y * 0.98, 0.0);
            }
            if node[2] > NODES - 4 {
                v.z = v.z.min(0.0);
            }
            *velocity = bounded(v, 8.0);
        }
        for point in &mut self.points {
            let mut velocity = Vec3::ZERO;
            let mut affine = Mat3::default();
            stencil(point.position, |node, weight, delta| {
                velocity += grid[node].0 * weight;
                affine += Mat3::outer(grid[node].0, delta) * (weight * 4.0 * inverse * inverse);
            });
            let growth = Mat3::IDENTITY + affine * dt;
            point.velocity = velocity;
            point.affine = affine;
            point.volume = (point.volume * growth.determinant()).clamp(0.4, 2.0);
            // Relaxation keeps short-term elasticity and lets the rest flow.
            let relaxed = Mat3::IDENTITY * point.volume.powf(2.0 / 3.0);
            point.strain = growth * point.strain * growth.transpose() * (1.0 - dt * 0.65)
                + relaxed * (dt * 0.65);
            point.position = (point.position + velocity * dt)
                .clamp(Vec3::new(-1.94, -1.94, 0.22), Vec3::new(1.94, 1.94, 4.0));
        }
        self.previous_target = self.target;
    }

    /// Run the fixed steps due after `elapsed` seconds.
    pub fn advance(&mut self, elapsed: f64) {
        for _ in due_steps(&mut self.pending, elapsed, Self::DT) {
            self.step();
        }
    }

    /// A smooth skin around the points, as separate triangles.
    pub fn surface(&self) -> Vec<SurfaceVertex> {
        const N: i32 = 31;
        const H: f32 = 0.15;
        const ORIGIN: Vec3 = Vec3::new(-2.25, -2.25, 0.0);
        let mut field = vec![0.0f32; (N * N * N) as usize];
        for point in &self.points {
            let q = (point.position - ORIGIN) / H;
            let low = q.to_array().map(|x| (x as i32 - 2).max(0));
            let high = q.to_array().map(|x| (x as i32 + 2).min(N - 1));
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let delta = Vec3::new(x as f32, y as f32, z as f32) - q;
                        let value = (1.0 - delta.dot(delta) / 4.0).max(0.0);
                        field[index([x, y, z], N)] += value * value * value;
                    }
                }
            }
        }
        march(&field, [N; 3], ORIGIN, H, 1.3)
    }
}

/// Triangles where a sampled field crosses a level, by marching tetrahedra.
/// Normals point toward lower values.
pub(crate) fn march(
    field: &[f32],
    size: [i32; 3],
    origin: Vec3,
    spacing: f32,
    level: f32,
) -> Vec<SurfaceVertex> {
    const TETRAHEDRA: [[usize; 4]; 6] =
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    const EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
    let value = |node: [i32; 3]| {
        let [x, y, z]: [i32; 3] = std::array::from_fn(|k| node[k].clamp(0, size[k] - 1));
        field[((z * size[1] + y) * size[0] + x) as usize]
    };
    let mut result = Vec::new();
    for step in 0..(size[0] - 1) * (size[1] - 1) * (size[2] - 1) {
        let row = step / (size[0] - 1);
        let cell = [step % (size[0] - 1), row % (size[1] - 1), row / (size[1] - 1)];
        let nodes: [[i32; 3]; 8] =
            std::array::from_fn(|c| std::array::from_fn(|k| cell[k] + (c as i32 >> k & 1)));
        let values = nodes.map(|node| value(node) - level);
        let inside = values.iter().filter(|value| **value >= 0.0).count();
        if inside == 0 || inside == 8 {
            continue;
        }
        let positions = nodes.map(|node| origin + Vec3::from(node.map(|i| i as f32)) * spacing);
        let normals = nodes.map(|[x, y, z]| {
            Vec3::new(
                value([x - 1, y, z]) - value([x + 1, y, z]),
                value([x, y - 1, z]) - value([x, y + 1, z]),
                value([x, y, z - 1]) - value([x, y, z + 1]),
            )
        });
        for tetrahedron in TETRAHEDRA {
            let mut points: Vec<SurfaceVertex> = Vec::with_capacity(4);
            for edge in EDGES {
                let [a, b] = edge.map(|corner| tetrahedron[corner]);
                if (values[a] >= 0.0) == (values[b] >= 0.0) {
                    continue;
                }
                let t = values[a] / (values[a] - values[b]);
                let position = positions[a] + (positions[b] - positions[a]) * t;
                let normal = normals[a] + (normals[b] - normals[a]) * t;
                points.push(SurfaceVertex {
                    position,
                    normal: if normal.length_squared() > 1e-12 {
                        normal / normal.length()
                    } else {
                        Vec3::Z
                    },
                    uv: [position.x + position.z * 0.67, position.y + position.z * 0.43],
                });
            }
            if points.len() == 4 {
                // Put the corners of a quadrilateral in order around its center.
                let center =
                    points.iter().fold(Vec3::ZERO, |sum, point| sum + point.position * 0.25);
                let [a, b, c] = [0, 1, 2].map(|i| points[i].position);
                let normal = (b - a).cross(c - a);
                if normal.length_squared() < 1e-14 || (a - center).length_squared() < 1e-14 {
                    continue;
                }
                let u = (a - center) / (a - center).length();
                let v = (normal / normal.length()).cross(u);
                let angle = |point: &SurfaceVertex| {
                    let delta = point.position - center;
                    delta.dot(v).atan2(delta.dot(u))
                };
                points.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
            }
            for i in 1..points.len().saturating_sub(1) {
                let [a, mut b, mut c] = [points[0], points[i], points[i + 1]];
                let face = (b.position - a.position).cross(c.position - a.position);
                if face.dot(a.normal + b.normal + c.normal) < 0.0 {
                    std::mem::swap(&mut b, &mut c);
                }
                result.extend([a, b, c]);
            }
        }
    }
    result
}
