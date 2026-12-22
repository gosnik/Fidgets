//! Triangle surfaces of sampled fields, from `material_toys.cpp` and the
//! volume field of `mpm_surface_field.glsl`.

use super::{
    math::{normalize_or, Vec3},
    MpmGrid, MpmPoint, SurfaceVertex,
};
use crate::Error;

/// How to wrap material points in a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialSurface {
    /// Samples of the field. May differ from the grid of the material.
    pub grid: MpmGrid,
    /// Reach of each point.
    pub radius: f32,
    /// Share of filled volume at the surface.
    pub level: f32,
}

impl MaterialSurface {
    pub fn validate(&self) -> Result<(), Error> {
        self.grid.validate().map_err(Error::InvalidInput)?;
        let reach = self.radius / self.grid.spacing;
        if (0.5..=8.0).contains(&reach) && self.level > 0.0 && self.level.is_finite() {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid material surface"))
        }
    }

    /// Makes the kernel of a point integrate to its volume.
    pub(crate) fn normalization(&self) -> f32 {
        315.0 / (64.0 * std::f32::consts::PI * self.radius.powi(3))
    }

    /// Separate triangles around the points, on the CPU.
    pub fn extract(&self, points: &[MpmPoint]) -> Result<Vec<SurfaceVertex>, Error> {
        self.validate()?;
        let MpmGrid { origin, size, spacing } = self.grid;
        let mut field = vec![0.0f32; self.grid.node_count() as usize];
        let reach = self.radius / spacing;
        for point in points {
            let q = (point.position - origin) / spacing;
            let volume = point.rest_volume * point.volume_ratio * self.normalization();
            let last = Vec3::from(size.map(|n| (n - 1) as f32));
            let low = (q - reach).ceil().clamp(Vec3::ZERO, last).to_array().map(|x| x as u32);
            let high = (q + reach).floor().clamp(Vec3::ZERO, last).to_array().map(|x| x as u32);
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let delta = Vec3::new(x as f32, y as f32, z as f32) - q;
                        let t = (1.0 - delta.length_squared() / (reach * reach)).max(0.0);
                        field[((z * size[1] + y) * size[0] + x) as usize] += volume * t * t * t;
                    }
                }
            }
        }
        Ok(march(&field, size.map(|n| n as i32), origin, spacing, self.level))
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
                points.push(SurfaceVertex::textured(position, normalize_or(normal, Vec3::Z)));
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
