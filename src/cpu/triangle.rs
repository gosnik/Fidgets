//! Triangle queries in double precision, ported from `collision/triangle.hpp`,
//! `sphere_sweep.hpp`, `box_triangle.hpp` and `coupling/triangle_kinematics.hpp`.

use super::{
    math::{conjugate, finite, rotate, Quat, Vec3},
    rotation::eliminate,
    Fault, StepFailure,
};

type V = [f64; 3];

fn wide(v: Vec3) -> V {
    v.to_array().map(f64::from)
}

fn narrow(v: V) -> Vec3 {
    Vec3::from(v.map(|x| x as f32))
}

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V, s: f64) -> V {
    a.map(|x| x * s)
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SurfacePoint {
    pub point: Vec3,
    /// Barycentric weights of the corners.
    pub weights: [f32; 3],
}

/// Closest point of a triangle and its weights. Works on collapsed triangles.
fn closest(p: V, t: &[V; 3]) -> (V, V) {
    let mut best = (t[0], [1.0, 0.0, 0.0]);
    let mut distance = dot(sub(p, t[0]), sub(p, t[0]));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = sub(t[j], t[i]);
        let length = dot(edge, edge);
        let s = if length > 0.0 { (dot(sub(p, t[i]), edge) / length).clamp(0.0, 1.0) } else { 0.0 };
        let q = add(t[i], scale(edge, s));
        let next = dot(sub(p, q), sub(p, q));
        if next < distance {
            distance = next;
            let mut weights = [0.0; 3];
            weights[i] = 1.0 - s;
            weights[j] = s;
            best = (q, weights);
        }
    }
    let (e, f, d) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(p, t[0]));
    let (a, b, c) = (dot(e, e), dot(e, f), dot(f, f));
    let determinant = a * c - b * b;
    if determinant > 1e-14 * a * c {
        let u = (c * dot(d, e) - b * dot(d, f)) / determinant;
        let v = (a * dot(d, f) - b * dot(d, e)) / determinant;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
            // An interior projection is always closest.
            best = (add(add(t[0], scale(e, u)), scale(f, v)), [1.0 - u - v, u, v]);
        }
    }
    best
}

pub(crate) fn closest_on_triangle(p: Vec3, triangle: &[Vec3; 3]) -> SurfacePoint {
    let (point, weights) = closest(wide(p), &triangle.map(wide));
    SurfacePoint { point: narrow(point), weights: weights.map(|x| x as f32) }
}

/// Normal of a triangle, not normalized.
pub(crate) fn face_normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

/// Least-squares spin of three moving points. Zero for collinear points.
pub(crate) fn triangle_spin(points: &[Vec3; 3], velocities: &[Vec3; 3]) -> Vec3 {
    let (p, v) = (points.map(wide), velocities.map(wide));
    let mut m = [[0.0f64; 4]; 3];
    for a in 0..3 {
        let b = (a + 1) % 3;
        let (e, dv) = (sub(p[b], p[a]), sub(v[b], v[a]));
        let (length, moment) = (dot(e, e), cross(e, dv));
        for i in 0..3 {
            m[i][3] += moment[i];
            for j in 0..3 {
                m[i][j] += if i == j { length } else { 0.0 } - e[i] * e[j];
            }
        }
    }
    let largest = m[0][0].max(m[1][1]).max(m[2][2]);
    let area = cross(sub(p[1], p[0]), sub(p[2], p[1]));
    let trace = 0.5 * (m[0][0] + m[1][1] + m[2][2]);
    if largest <= 0.0 || 3.0 * dot(area, area) < trace * trace * 1e-12 {
        return Vec3::ZERO;
    }
    eliminate(&mut m, largest * 1e-12).map_or(Vec3::ZERO, narrow)
}

/// Whether the bounds of a moving sphere and a moving triangle overlap.
pub(crate) fn swept_bounds_overlap(
    [start, end]: [Vec3; 2],
    radius: f32,
    initial: &[Vec3; 3],
    last: &[Vec3; 3],
) -> bool {
    let corners = initial.iter().chain(last).copied();
    let lower = corners.clone().reduce(Vec3::min).unwrap_or_default();
    let upper = corners.reduce(Vec3::max).unwrap_or_default();
    (start.max(end) + radius).cmpge(lower).all() && (start.min(end) - radius).cmple(upper).all()
}

/// First contact of a sphere and a triangle whose corners move linearly.
pub(crate) fn sweep_sphere(
    [start, end]: [Vec3; 2],
    initial: &[Vec3; 3],
    last: &[Vec3; 3],
    radius: f32,
) -> Result<Option<(SurfacePoint, Vec3)>, Fault> {
    let unresolved =
        Err(Fault::Rejected(StepFailure::CollisionSearch, "a sphere sweep exhausted its budget"));
    let tolerance = (radius * 1e-4).max(1e-6);
    if !swept_bounds_overlap([start, end], radius + tolerance, initial, last) {
        return Ok(None);
    }
    let motion = end - start;
    let mut time = 0.0f64;
    for _ in 0..64 {
        let vertices: [Vec3; 3] =
            std::array::from_fn(|i| initial[i] + (last[i] - initial[i]) * time as f32);
        let center = start + motion * time as f32;
        let surface = closest_on_triangle(center, &vertices);
        let delta = center - surface.point;
        let distance = delta.length();
        if !distance.is_finite() {
            return unresolved;
        }
        let normal = if distance > 1e-7 { delta / distance } else { face_normal(vertices) };
        let length = normal.length();
        let normal = if length > 1e-7 { normal / length } else { Vec3::Z };
        if distance <= radius + tolerance {
            return Ok(Some((surface, normal)));
        }
        // Advance while every corner's support plane stays separated.
        let mut advance = f64::INFINITY;
        for i in 0..3 {
            let rate = f64::from(normal.dot(motion - (last[i] - initial[i])));
            let gap =
                f64::from(normal.dot(center - vertices[i]) - radius) - f64::from(tolerance) * 0.5;
            if !(gap > 0.0 && gap.is_finite() && rate.is_finite()) {
                return unresolved;
            }
            if rate < 0.0 {
                advance = advance.min(gap / -rate);
            }
        }
        if advance > 1.0 - time {
            return Ok(None);
        }
        let next = time + 0.9 * advance;
        if !(next > time && next.is_finite()) {
            return unresolved;
        }
        time = next;
    }
    unresolved
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BoxTriangleContact {
    pub local_point: Vec3,
    /// Points from the triangle to the box.
    pub normal: Vec3,
    pub surface: SurfacePoint,
    /// Bits of the touched box faces.
    pub feature: u32,
}

/// A point of the box, one of the triangle and that one's weights.
struct Pair {
    on_box: V,
    on_triangle: V,
    weights: V,
}

fn edge_pair([p, q]: [V; 2], [a, b]: [V; 2], edge: usize) -> Pair {
    let (d, e, r) = (sub(q, p), sub(b, a), sub(p, a));
    let (dd, ee, de, dr, er) = (dot(d, d), dot(e, e), dot(d, e), dot(d, r), dot(e, r));
    let start = |numerator: f64| if dd > 0.0 { (numerator / dd).clamp(0.0, 1.0) } else { 0.0 };
    let determinant = dd * ee - de * de;
    let (mut s, mut t) = (0.0, 0.0);
    if dd > 0.0 && determinant > 1e-14 * dd * ee {
        s = ((de * er - ee * dr) / determinant).clamp(0.0, 1.0);
    }
    if ee > 0.0 {
        t = (de * s + er) / ee;
        if t < 0.0 {
            (s, t) = (start(-dr), 0.0);
        } else if t > 1.0 {
            (s, t) = (start(de - dr), 1.0);
        }
    } else {
        s = start(-dr);
    }
    let mut weights = [0.0; 3];
    weights[edge] = 1.0 - t;
    weights[(edge + 1) % 3] = t;
    Pair { on_box: add(p, scale(d, s)), on_triangle: add(a, scale(e, t)), weights }
}

/// Up to four contacts of an oriented box and a two-sided triangle.
pub(crate) fn box_triangle(
    center: Vec3,
    rotation: Quat,
    half: Vec3,
    triangle: &[Vec3; 3],
) -> Result<Vec<BoxTriangleContact>, Fault> {
    const MARGIN: f64 = 0.01_f32 as f64;
    let unresolved =
        Err(Fault::Rejected(StepFailure::CollisionSearch, "a box and triangle query failed"));
    let norm: f64 = rotation.to_array().map(f64::from).iter().map(|x| x * x).sum();
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-4 {
        return unresolved;
    }
    let h = wide(half);
    let inverse = conjugate(rotation);
    let corners = triangle.map(|corner| rotate(inverse, corner - center));
    if !corners.iter().all(|&corner| finite(corner)) {
        return unresolved;
    }
    let tri = corners.map(wide);
    let extent = tri.iter().flatten().chain(&h).fold(0.0f64, |largest, x| largest.max(x.abs()));
    let epsilon = 1e-9 * extent.max(1e-6);

    // Separating axes, preferring the triangle plane on ties.
    let mut gap = f64::NEG_INFINITY;
    let mut normal = [0.0; 3];
    let mut axis = |n: V| {
        let length = dot(n, n).sqrt();
        if length <= 1e-30 {
            return;
        }
        let n = scale(n, 1.0 / length);
        let radius = n[0].abs() * h[0] + n[1].abs() * h[1] + n[2].abs() * h[2];
        let along = tri.map(|corner| dot(n, corner));
        let lower = along[0].min(along[1]).min(along[2]);
        let upper = along[0].max(along[1]).max(along[2]);
        let (positive, negative) = (-radius - upper, lower - radius);
        let separation = positive.max(negative);
        if separation > gap {
            gap = separation;
            normal = scale(n, if positive >= negative { 1.0 } else { -1.0 });
        }
    };
    axis(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])));
    for i in 0..3 {
        let mut unit = [0.0; 3];
        unit[i] = 1.0;
        axis(unit);
        for j in 0..3 {
            axis(cross(unit, sub(tri[(j + 1) % 3], tri[j])));
        }
    }
    if gap > MARGIN {
        return Ok(Vec::new());
    }

    // Closest features at the separating pose give the contact polygon.
    let overlap = gap <= 0.0;
    let shift = if overlap { scale(normal, -gap) } else { [0.0; 3] };
    let vertices: [V; 8] = std::array::from_fn(|i| {
        add(std::array::from_fn(|k| if i >> k & 1 == 1 { h[k] } else { -h[k] }), shift)
    });
    let mut pairs = Vec::with_capacity(47);
    for vertex in vertices {
        let (on_triangle, weights) = closest(vertex, &tri);
        pairs.push(Pair { on_box: vertex, on_triangle, weights });
    }
    for i in 0..3 {
        let inside = sub(tri[i], shift);
        let inside: V = std::array::from_fn(|k| inside[k].clamp(-h[k], h[k]));
        let mut weights = [0.0; 3];
        weights[i] = 1.0;
        pairs.push(Pair { on_box: add(inside, shift), on_triangle: tri[i], weights });
    }
    for i in 0..8 {
        for k in (0..3).filter(|k| i >> k & 1 == 0) {
            for edge in 0..3 {
                let side = [tri[edge], tri[(edge + 1) % 3]];
                pairs.push(edge_pair([vertices[i], vertices[i | 1 << k]], side, edge));
            }
        }
    }
    let distance = |pair: &Pair| {
        let delta = sub(pair.on_box, pair.on_triangle);
        dot(delta, delta).sqrt()
    };
    let nearest = pairs.iter().map(distance).fold(f64::INFINITY, f64::min);
    if overlap && nearest > epsilon * 8.0 {
        return unresolved;
    }
    if !overlap && nearest > MARGIN {
        return Ok(Vec::new());
    }
    let mut contacts: Vec<BoxTriangleContact> = Vec::new();
    for pair in &pairs {
        let length = distance(pair);
        if length > nearest + epsilon * 8.0 {
            continue;
        }
        let local = sub(pair.on_box, shift);
        let mut feature = 0;
        for k in 0..3 {
            if (local[k] + h[k]).abs() <= epsilon * 16.0 {
                feature |= 1 << (2 * k);
            }
            if (local[k] - h[k]).abs() <= epsilon * 16.0 {
                feature |= 2 << (2 * k);
            }
        }
        let local_point = narrow(local);
        let merge = (epsilon * epsilon * 256.0) as f32;
        let known =
            |c: &BoxTriangleContact| (c.local_point - local_point).length_squared() <= merge;
        // Only points on the box surface are contacts.
        if feature == 0 || contacts.iter().any(known) {
            continue;
        }
        let n = if overlap || length <= epsilon {
            normal
        } else {
            scale(sub(pair.on_box, pair.on_triangle), 1.0 / length)
        };
        let weights = pair.weights.map(|x| x as f32);
        let point = (0..3).fold(Vec3::ZERO, |sum, i| sum + triangle[i] * weights[i]);
        contacts.push(BoxTriangleContact {
            local_point,
            normal: rotate(rotation, narrow(n)),
            surface: SurfacePoint { point, weights },
            feature,
        });
    }
    if contacts.is_empty() {
        return unresolved;
    }
    contacts.sort_by(|a, b| {
        a.feature.cmp(&b.feature).then_with(|| {
            let [a, b] = [a.local_point.to_array(), b.local_point.to_array()];
            a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    // Keep four that cover the patch.
    if contacts.len() > 4 {
        let mut kept = vec![contacts.remove(0)];
        while kept.len() < 4 {
            let (mut best, mut coverage) = (0, -1.0f32);
            for (index, contact) in contacts.iter().enumerate() {
                let nearest = kept
                    .iter()
                    .map(|other| (other.local_point - contact.local_point).length_squared())
                    .fold(f32::INFINITY, f32::min);
                if nearest > coverage + 1e-5 * nearest.max(coverage) {
                    coverage = nearest;
                    best = index;
                }
            }
            kept.push(contacts.remove(best));
        }
        contacts = kept;
    }
    Ok(contacts)
}
