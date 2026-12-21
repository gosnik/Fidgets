use std::collections::BTreeMap;

use glam::Vec3;
use parry3d::{na::Point3, transformation::try_convex_hull};

/// Creation-time hull data. Runtime transforms, narrow phase, and rays run on the GPU.
pub(crate) struct CookedHull {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<([u32; 3], Vec3)>,
    pub edges: Vec<[u32; 2]>,
    pub radius: f32,
    pub centered_radius: f32,
}

impl CookedHull {
    pub(crate) fn build(points: &[[f32; 3]]) -> Option<Self> {
        if !(4..=16_384).contains(&points.len())
            || points
                .iter()
                .flatten()
                .any(|coordinate| coordinate.abs() > 1.0e5 || !coordinate.is_finite())
        {
            return None;
        }
        let points: Vec<_> = points.iter().copied().map(Point3::from).collect();
        let (vertices, triangles) = try_convex_hull(&points).ok()?;
        if !(4..=512).contains(&vertices.len()) || triangles.len() < 4 {
            return None;
        }
        let vertices: Vec<_> = vertices
            .iter()
            .map(|point| Vec3::new(point.x, point.y, point.z))
            .collect();
        let center = vertices.iter().sum::<Vec3>() / vertices.len() as f32;
        let extent = vertices
            .iter()
            .map(|point| point.distance(center))
            .fold(0.0, f32::max);
        let radius = vertices
            .iter()
            .map(|point| point.length())
            .fold(0.0, f32::max);
        let mut volume_times_six = 0.0;
        let mut faces = Vec::with_capacity(triangles.len());
        let mut edge_faces = BTreeMap::<[u32; 2], Vec<Vec3>>::new();
        for mut indices in triangles {
            let [a, b, c] = indices.map(|i| vertices[i as usize] - center);
            let cross = (b - a).cross(c - a);
            let mut normal = cross.try_normalize()?;
            if normal.dot(a) < 0.0 {
                normal = -normal;
                indices.swap(1, 2);
            }
            volume_times_six += a.dot(b.cross(c)).abs();
            faces.push((indices, normal));
            for i in 0..3 {
                let a = indices[i];
                let b = indices[(i + 1) % 3];
                edge_faces
                    .entry([a.min(b), a.max(b)])
                    .or_default()
                    .push(normal);
            }
        }
        if !volume_times_six.is_finite() || volume_times_six <= 1.0e-7 * extent.powi(3) {
            return None;
        }
        let mut edges = Vec::new();
        for (edge, face_normals) in edge_faces {
            let [first, second] = face_normals.as_slice() else {
                return None;
            };
            // Coplanar triangle diagonals are not polyhedral edges for SAT.
            if first.dot(*second) < 0.999_999 {
                edges.push(edge);
            }
        }
        Some(Self {
            vertices,
            faces,
            edges,
            radius,
            centered_radius: extent,
        })
    }

    pub(crate) fn record_count(&self) -> usize {
        self.vertices.len() + self.faces.len() + self.edges.len()
    }
}
