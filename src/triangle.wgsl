// Triangle queries, after cpu/triangle.rs in single precision.
struct Closest { point: vec3f, weights: vec3f, }

// Closest point of a triangle and its weights. Works on collapsed triangles.
fn closest_on_triangle(p: vec3f, t: array<vec3f, 3>) -> Closest {
    var best = Closest(t[0], vec3f(1.0, 0.0, 0.0));
    var distance = dot(p - t[0], p - t[0]);
    for (var i = 0u; i < 3u; i++) {
        let j = (i + 1u) % 3u;
        let edge = t[j] - t[i];
        let size = dot(edge, edge);
        var s = 0.0;
        if (size > 0.0) { s = clamp(dot(p - t[i], edge) / size, 0.0, 1.0); }
        let q = t[i] + edge * s;
        let next = dot(p - q, p - q);
        if (next < distance) {
            distance = next;
            var weights = vec3f(0.0);
            weights[i] = 1.0 - s;
            weights[j] = s;
            best = Closest(q, weights);
        }
    }
    let e = t[1] - t[0];
    let f = t[2] - t[0];
    let d = p - t[0];
    let normal = cross(e, f);
    let area = dot(normal, normal);
    if (area > 1.0e-10 * dot(e, e) * dot(f, f)) {
        let u = dot(cross(d, f), normal) / area;
        let v = dot(cross(e, d), normal) / area;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
            best = Closest(t[0] + e * u + f * v, vec3f(1.0 - u - v, u, v));
        }
    }
    return best;
}

fn face_normal(t: array<vec3f, 3>) -> vec3f { return cross(t[1] - t[0], t[2] - t[0]); }

// Corners that carry the point, in ascending order, each plus one. Zeros follow.
struct Feature { nodes: vec3u, count: u32, }

fn feature_of(nodes: vec3u, weights: vec3f) -> Feature {
    var feature = Feature(vec3u(0u), 0u);
    for (var k = 0u; k < 3u; k++) {
        if (weights[k] <= 1.0e-6) { continue; }
        var at = feature.count;
        for (; at > 0u && feature.nodes[at - 1u] > nodes[k] + 1u; at--) {
            feature.nodes[at] = feature.nodes[at - 1u];
        }
        feature.nodes[at] = nodes[k] + 1u;
        feature.count++;
    }
    return feature;
}

// Which side of the triangle with its corners in ascending order.
fn side_of(nodes: vec3u, t: array<vec3f, 3>, normal: vec3f) -> u32 {
    let odd = (nodes.x > nodes.y) != ((nodes.y > nodes.z) != (nodes.x > nodes.z));
    let facing = dot(face_normal(t), normal);
    return u32(select(facing, -facing, odd) < 0.0);
}
