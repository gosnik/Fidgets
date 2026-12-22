//! Which directions a triangle of a mesh may push in. Where triangles join, some
//! belong to the next one, or a body would trip over the seam.

use crate::Vec3;
use std::{collections::HashMap, f32::consts::PI};

const OPEN: f32 = 10.0;

/// How far the surface bends away at each edge of each triangle, in radians
/// seen from where its normal points, or 10 where it ends. Then the largest
/// angle to another normal around each corner, less than zero where many
/// triangles meet and another one speaks for all.
pub(crate) fn bends(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Vec<([f32; 3], [f32; 3])> {
    // Vertices at the same place count as one.
    let mut places: HashMap<[u32; 3], u32> = HashMap::new();
    let same: Vec<u32> = (0..)
        .zip(vertices)
        .map(|(at, vertex)| {
            let bits = vertex.to_array().map(|value| (value + 0.0).to_bits());
            *places.entry(bits).or_insert(at)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    let ends = |triangle: [u32; 3], k: usize| {
        let [a, b] = [k, (k + 1) % 3].map(|k| same[triangle[k] as usize]);
        (a.min(b), a.max(b))
    };
    for (at, &triangle) in triangles.iter().enumerate() {
        (0..3).for_each(|k| edges.entry(ends(triangle, k)).or_default().push((at, k)));
    }
    let bend = |at: usize, k: usize| {
        let sharing = &edges[&ends(triangles[at], k)];
        let [first, second] = sharing[..] else { return 10.0 };
        let (other, side) = if first.0 == at { second } else { first };
        let corners = triangles[at].map(|corner| vertices[corner as usize]);
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let edge = corners[(k + 1) % 3] - corners[k];
        let outward = edge.cross(normal).normalize_or_zero();
        let tip = vertices[triangles[other][(side + 2) % 3] as usize] - corners[k];
        -tip.dot(normal.normalize_or_zero()).atan2(tip.dot(outward))
    };
    let normals: Vec<Vec3> = triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|corner| vertices[corner as usize]);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    let mut around: HashMap<u32, Vec<usize>> = HashMap::new();
    for (at, triangle) in triangles.iter().enumerate() {
        triangle.iter().for_each(|&k| around.entry(same[k as usize]).or_default().push(at));
    }
    let tip = |at: usize, k: usize| {
        let others = &around[&same[triangles[at][k] as usize]];
        let least = others.iter().map(|&other| normals[at].dot(normals[other])).fold(1.0, f32::min);
        least.clamp(-1.0, 1.0).acos()
    };
    let mut found: Vec<([f32; 3], [f32; 3])> = (0..triangles.len())
        .map(|at| ([0, 1, 2].map(|k| bend(at, k)), [0, 1, 2].map(|k| tip(at, k))))
        .collect();
    // One body can't touch all triangles around the tip of a cone. The one
    // that bends the most there is the least likely to leave it to a neighbor.
    for (&corner, sharing) in around.iter().filter(|(_, sharing)| sharing.len() > 6) {
        let place = |at: usize| triangles[at].iter().position(|&k| same[k as usize] == corner);
        let sharp = |at: usize| {
            let k = place(at).unwrap_or(0);
            found[at].0[k].min(found[at].0[(k + 2) % 3])
        };
        let first =
            sharing.iter().copied().max_by(|&a, &b| sharp(a).total_cmp(&sharp(b)).then(b.cmp(&a)));
        for &at in sharing.iter().filter(|&&at| Some(at) != first) {
            if let Some(k) = place(at) {
                found[at].1[k] = -1.0;
            }
        }
    }
    found
}

/// The triangles of a mesh with what [`bends`] finds, like in triangles.wgsl.
#[derive(Debug)]
pub(crate) struct Seams {
    corners: Vec<[Vec3; 3]>,
    bends: Vec<([f32; 3], [f32; 3])>,
}

impl Seams {
    pub fn new(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Self {
        let corners = triangles.iter().map(|triangle| triangle.map(|at| vertices[at as usize]));
        Self { corners: corners.collect(), bends: bends(vertices, triangles) }
    }

    /// The direction in which a triangle can push at a place on it, if it is
    /// close to `out`.
    pub fn push_along(&self, triangle: u32, place: Vec3, out: Vec3) -> Option<Vec3> {
        let normal = self.flat(triangle, place, out);
        normal.or_else(|| self.may_push(triangle, out).then_some(out))
    }

    /// The normal of a triangle on the side of `out`, if it is what pushes.
    pub fn flat(&self, triangle: u32, place: Vec3, out: Vec3) -> Option<Vec3> {
        let corners = self.corners[triangle as usize];
        let [a, b, c] = corners;
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let along = out.dot(normal);
        let size = a.distance(b).max(b.distance(c)).max(c.distance(a));
        let beyond = corners.iter().map(|&k| (k - place).dot(out)).fold(0.0, f32::max);
        // The slack below must not slow what slides over a seam. And only the
        // edge or corner that is touched can push in another direction, but
        // parry is a few degrees off for some round shapes.
        let flat = along.abs() > 0.9998 || along.abs() > 0.99 && beyond > 1.0e-3 * size;
        flat.then_some(normal * along.signum())
    }

    fn may_push(&self, triangle: u32, out: Vec3) -> bool {
        let corners = self.corners[triangle as usize];
        let (bends, tips) = self.bends[triangle as usize];
        let edge = |k: usize| corners[(k + 1) % 3] - corners[k];
        let normal = edge(0).cross(edge(1)).normalize_or_zero();
        let side = if out.dot(normal) >= -1.0e-3 { 1.0 } else { -1.0 };
        let along = side * out.dot(normal);
        let slack = 1.0e-3 * (0..3).map(|k| edge(k).length()).fold(0.0, f32::max);
        let supports = corners.map(|corner| corner.dot(out));
        let top = supports.into_iter().fold(f32::NEG_INFINITY, f32::max) - slack;
        let on = supports.map(|support| support >= top);
        let count = on.into_iter().filter(|&on| on).count();
        if count == 3 {
            return true;
        }
        let tip = on.iter().position(|&on| on).map_or(0.0, |corner| tips[corner]);
        if count == 1 && tip < 0.0 {
            return false;
        }
        (0..3).all(|k| {
            // The edge that touches, or both edges at the corner that does.
            if usize::from(on[k]) + usize::from(on[(k + 1) % 3]) < count {
                return true;
            }
            let beyond = out.dot(edge(k).cross(normal).normalize_or_zero());
            let bend = if bends[k] >= OPEN { OPEN } else { (side * bends[k]).max(0.0) };
            beyond <= 1.0e-3
                // Less than what snaps to the normal, as a corner can tilt
                // more than this along each of its edges.
                || beyond.atan2(along) <= bend + 0.005
                // A corner that sticks out also pushes between its faces.
                || (count == 1 && bend > 0.02 && along >= (tip + 0.02).min(PI).cos())
        })
    }
}
