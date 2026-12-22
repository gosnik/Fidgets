//! Convex hulls in the form that hulls.wgsl reads.

use crate::{Error, Vec3};
use parry3d::shape::ConvexPolyhedron;
use std::collections::HashMap;

/// `HULL_ROW` in hulls.wgsl.
pub(crate) const ROW: u32 = 2048;
/// The largest texture that every device takes.
const MOST: u32 = ROW * 2048;
const CORNERS: usize = 64;
/// `SIDES` in hulls.wgsl.
const SIDES: usize = 16;

pub(crate) type Texel = [f32; 4];

/// A hull around the middle of its corners.
pub(crate) struct Hull {
    pub middle: Vec3,
    /// The largest coordinates, seen from the middle.
    pub size: Vec3,
    pub radius: f32,
    pub texels: Vec<Texel>,
}

impl Hull {
    pub fn new(shape: &ConvexPolyhedron) -> Result<Self, Error> {
        let too_fine =
            Error::InvalidInput("a hull on the GPU has up to 64 corners, and 16 to each face");
        let broken = || Error::InvalidInput("the faces of a hull don't close");
        let (points, triangles) =
            parry3d::transformation::try_convex_hull(shape.points()).map_err(|_| broken())?;
        let loops = faces(&points, &triangles);
        // Corners within a face are of no use.
        let mut names: HashMap<u32, u32> = HashMap::new();
        let mut corners = Vec::new();
        for &corner in loops.iter().flat_map(|(_, corners)| corners) {
            names.entry(corner).or_insert_with(|| {
                corners.push(points[corner as usize]);
                corners.len() as u32 - 1
            });
        }
        if corners.len() > CORNERS || loops.iter().any(|(_, corners)| corners.len() > SIDES) {
            return Err(too_fine);
        }
        let loops: Vec<(Vec3, Vec<u32>)> = loops
            .into_iter()
            .map(|(normal, corners)| (normal, corners.iter().map(|at| names[at]).collect()))
            .collect();
        // An edge goes one way around one face, and the other way around the
        // other.
        let mut sides: HashMap<[u32; 2], u32> = HashMap::new();
        let mut edges = Vec::new();
        for (face, (_, corners)) in (0..).zip(&loops) {
            for (at, &from) in corners.iter().enumerate() {
                let to = corners[(at + 1) % corners.len()];
                if let Some(other) = sides.remove(&[to, from]) {
                    edges.push([to, from, other, face].map(|name| name as f32));
                } else if sides.insert([from, to], face).is_some() {
                    return Err(broken());
                }
            }
        }
        if !sides.is_empty() || edges.is_empty() {
            return Err(broken());
        }
        let middle = corners.iter().sum::<Vec3>() / corners.len() as f32;
        corners.iter_mut().for_each(|corner| *corner -= middle);
        let mut indices: Vec<f32> = Vec::new();
        let (mut planes, mut lists) = (Vec::new(), Vec::new());
        for (normal, face) in &loops {
            let height = corners.iter().map(|corner| corner.dot(*normal)).fold(f32::MIN, f32::max);
            planes.push(normal.extend(height).to_array());
            lists.push([indices.len() as f32, face.len() as f32, 0.0, 0.0]);
            indices.extend(face.iter().map(|&at| at as f32));
        }
        indices.resize(indices.len().next_multiple_of(4), 0.0);
        let counts = [corners.len(), loops.len(), edges.len(), indices.len() / 4];
        let mut texels = vec![counts.map(|count| count as f32)];
        texels.extend(corners.iter().map(|corner| corner.extend(0.0).to_array()));
        texels.extend(planes);
        texels.extend(lists);
        texels.extend(indices.as_chunks::<4>().0);
        let along = |edge: &Texel| corners[edge[1] as usize] - corners[edge[0] as usize];
        let alongs: Vec<Texel> =
            edges.iter().map(|edge| along(edge).extend(along(edge).length()).to_array()).collect();
        texels.extend(edges);
        // Most pairs of edges are out after a look at where they go.
        texels.extend(alongs);
        Ok(Self {
            middle,
            size: corners.iter().fold(Vec3::ZERO, |most, corner| most.max(corner.abs())),
            radius: corners.iter().map(|corner| corner.length()).fold(0.0, f32::max),
            texels,
        })
    }
}

/// Join triangles that lie in a plane. Returns normals and corners in turn.
/// Every edge is in two of the faces if it is in two triangles.
fn faces(points: &[Vec3], triangles: &[[u32; 3]]) -> Vec<(Vec3, Vec<u32>)> {
    let sides = |triangle: [u32; 3]| [0, 1, 2].map(|k| [triangle[k], triangle[(k + 1) % 3]]);
    let mut beside: HashMap<[u32; 2], usize> = HashMap::new();
    let mut large: Vec<(f32, usize)> = Vec::new();
    let mut normals = Vec::new();
    for (at, &triangle) in triangles.iter().enumerate() {
        beside.extend(sides(triangle).map(|side| (side, at)));
        let [a, b, c] = triangle.map(|corner| points[corner as usize].as_dvec3());
        let normal = (b - a).cross(c - a);
        large.push((normal.length() as f32, at));
        normals.push(normal.normalize_or_zero().as_vec3());
    }
    // The largest know best where a face looks.
    large.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; triangles.len()];
    let mut faces = Vec::new();
    for (_, seed) in large {
        if taken[seed] {
            continue;
        }
        taken[seed] = true;
        let mut corners = triangles[seed].to_vec();
        // Add a triangle at a time, as long as the face stays a simple loop.
        let mut at = 0;
        while at < corners.len() {
            let side = [corners[at], corners[(at + 1) % corners.len()]];
            let other = beside.get(&[side[1], side[0]]).copied();
            let grown = other.filter(|&other| !taken[other]).and_then(|other| {
                let flat = normals[other].dot(normals[seed]) > 1.0 - 3.0e-4;
                let sliver = normals[other] == Vec3::ZERO;
                let tip = triangles[other].into_iter().find(|corner| !side.contains(corner))?;
                ((flat || sliver) && !corners.contains(&tip)).then_some((other, tip))
            });
            if let Some((other, tip)) = grown {
                taken[other] = true;
                corners.insert(at + 1, tip);
                at = 0;
            } else {
                at += 1;
            }
        }
        faces.push((normals[seed], corners));
    }
    faces
}

/// The hulls of a world. Those that are the same share their place.
#[derive(Default)]
pub(crate) struct Hulls {
    known: HashMap<Vec<u32>, Place>,
    pub texels: Vec<Texel>,
    /// Whether they have to be sent.
    pub changed: bool,
}

struct Place {
    start: u32,
    users: u32,
}

impl Hulls {
    /// Returns where the hull starts.
    pub fn add(&mut self, hull: &Hull) -> Result<u32, Error> {
        let key = hull.texels.iter().flatten().map(|value| value.to_bits()).collect();
        if let Some(place) = self.known.get_mut(&key) {
            place.users += 1;
            return Ok(place.start);
        }
        let start = self.texels.len() as u32;
        if start + hull.texels.len() as u32 > MOST {
            return Err(Error::InvalidInput("the GPU world has no room for another hull"));
        }
        self.known.insert(key, Place { start, users: 1 });
        self.texels.extend(&hull.texels);
        self.changed = true;
        Ok(start)
    }

    pub fn remove(&mut self, start: u32) {
        let mut found = self.known.values_mut().filter(|place| place.start == start);
        if let Some(place) = found.next() {
            place.users -= 1;
        }
    }

    /// Drop the hulls that nobody uses if they take most of the room. Returns
    /// where the others went.
    pub fn tidy(&mut self) -> HashMap<u32, u32> {
        let used: usize = self
            .known
            .iter()
            .filter(|(_, place)| place.users > 0)
            .map(|(key, _)| key.len() / 4)
            .sum();
        let mut moved = HashMap::new();
        if self.texels.len() < 4096 || 2 * used > self.texels.len() {
            return moved;
        }
        self.known.retain(|_, place| place.users > 0);
        let mut left: Vec<_> = self.known.iter_mut().collect();
        left.sort_unstable_by_key(|(_, place)| place.start);
        let old = std::mem::take(&mut self.texels);
        for (key, place) in left {
            let start = self.texels.len() as u32;
            let first = place.start as usize;
            self.texels.extend(&old[first..first + key.len() / 4]);
            moved.insert(place.start, start);
            place.start = start;
        }
        self.changed = true;
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hull(size: f32, corners: usize) -> Hull {
        let points: Vec<Vec3> = (0..corners)
            .map(|k| {
                let turn = k as f32 / corners as f32 * std::f32::consts::TAU;
                Vec3::new(turn.cos(), (k % 2) as f32, turn.sin()) * size
            })
            .collect();
        Hull::new(&ConvexPolyhedron::from_convex_hull(&points).unwrap()).unwrap()
    }

    #[test]
    fn a_hull_is_whole() {
        for corners in [4, 6, 10, 30] {
            let hull = hull(0.5, corners);
            let [count, faces, edges, _] = hull.texels[0];
            assert_eq!(count as usize, corners);
            // Euler's formula.
            assert_eq!(count - edges + faces, 2.0);
            let (points, planes) = hull.texels[1..].split_at(corners);
            for [x, y, z, height] in &planes[..faces as usize] {
                let normal = Vec3::new(*x, *y, *z);
                let far = points.iter().map(|&[x, y, z, _]| Vec3::new(x, y, z).dot(normal));
                assert!((far.fold(f32::MIN, f32::max) - height).abs() < 1.0e-6);
                assert!(*height > 0.0);
            }
        }
    }

    #[test]
    fn places_are_shared_and_used_again() {
        let mut hulls = Hulls::default();
        let keep = hull(9.0, 8);
        let first = hulls.add(&hull(8.0, 9)).unwrap();
        let kept = hulls.add(&keep).unwrap();
        assert_eq!(hulls.add(&keep), Ok(kept));
        hulls.remove(first);
        for k in 0..400 {
            let start = hulls.add(&hull(1.0 + 0.01 * k as f32, 10)).unwrap();
            hulls.remove(start);
        }
        // One user is left.
        hulls.remove(kept);
        let moved = hulls.tidy();
        assert_eq!((moved.len(), moved[&kept]), (1, 0));
        assert_eq!(hulls.texels, keep.texels);
        assert_eq!(hulls.add(&keep), Ok(0));
    }
}
