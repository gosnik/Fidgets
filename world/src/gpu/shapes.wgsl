// Where two shapes touch. Balls and capsules are segments along Y with a
// radius, and cuboids have half sizes.

const BALL: u32 = 0u;
const CAPSULE: u32 = 1u;
const CUBOID: u32 = 2u;
const HALF_SPACE: u32 = 3u;
const HULL: u32 = 5u;

struct Solid {
    kind: u32,
    center: vec3<f32>,
    axes: mat3x3<f32>,
    // Half sizes of a cuboid, half the length of a capsule in `y`, or the
    // direction of a half-space.
    size: vec3<f32>,
    radius: f32,
    // For the corners of triangles, or where a hull starts in its texture.
    tips: vec3<f32>,
}

struct Manifold {
    // From the first to the second.
    normal: vec3<f32>,
    count: u32,
    // Halfway between the surfaces.
    places: array<vec3<f32>, 8>,
    gaps: array<f32, 8>,
}

// How far two shapes are apart, or at least along the normal.
struct Apart { normal: vec3<f32>, gap: f32, }

fn matrix(q: vec4<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(rotate(q, vec3<f32>(1.0, 0.0, 0.0)), rotate(q, vec3<f32>(0.0, 1.0, 0.0)),
        rotate(q, vec3<f32>(0.0, 0.0, 1.0)));
}

fn add_point(m: ptr<function, Manifold>, place: vec3<f32>, gap: f32, reach: f32) {
    if (gap > reach || (*m).count >= 8u) { return; }
    (*m).places[(*m).count] = place;
    (*m).gaps[(*m).count] = gap;
    (*m).count += 1u;
}

fn is_round(solid: Solid) -> bool { return solid.kind <= CAPSULE; }
fn along(solid: Solid) -> vec3<f32> { return solid.axes[1] * solid.size.y; }

fn any_across(normal: vec3<f32>) -> vec3<f32> { return slides(normal)[0]; }

// Closest places of two segments, each by its share from -1 to 1.
fn closest_shares(a: Solid, b: Solid) -> vec2<f32> {
    let u = along(a);
    let v = along(b);
    let r = a.center - b.center;
    let uu = dot(u, u);
    let vv = dot(v, v);
    let uv = dot(u, v);
    let ur = dot(u, r);
    let vr = dot(v, r);
    if (uu <= 0.0 && vv <= 0.0) { return vec2<f32>(0.0); }
    if (uu <= 0.0) { return vec2<f32>(0.0, clamp(vr / vv, -1.0, 1.0)); }
    if (vv <= 0.0) { return vec2<f32>(clamp(-ur / uu, -1.0, 1.0), 0.0); }
    let volume = uu * vv - uv * uv;
    var s = 0.0;
    if (volume > 1.0e-6 * uu * vv) { s = clamp((uv * vr - ur * vv) / volume, -1.0, 1.0); }
    let t = clamp((uv * s + vr) / vv, -1.0, 1.0);
    s = clamp((uv * t - ur) / uu, -1.0, 1.0);
    return vec2<f32>(s, t);
}

fn apart_round(a: Solid, b: Solid) -> Apart {
    let shares = closest_shares(a, b);
    let between = b.center + shares.y * along(b) - a.center - shares.x * along(a);
    let far = length(between);
    if (far > 1.0e-6) { return Apart(between / far, far - a.radius - b.radius); }
    var normal = cross(along(a), along(b));
    if (dot(normal, normal) <= 1.0e-12) { normal = any_across(a.axes[1]); }
    return Apart(normalize(normal), -a.radius - b.radius);
}

fn touch_round(a: Solid, b: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let apart = apart_round(a, b);
    m.normal = apart.normal;
    let u = along(a);
    let v = along(b);
    let uu = dot(u, u);
    let turned = cross(u, v);
    if (uu > 0.0 && dot(v, v) > 0.0 && dot(turned, turned) <= 1.0e-3 * uu * dot(v, v)) {
        // Side by side they hold each other at both ends of what they share.
        let middle = dot(b.center - a.center, u) / uu;
        let half = abs(dot(v, u)) / uu;
        let low = max(-1.0, middle - half);
        let high = min(1.0, middle + half);
        if (high - low > 1.0e-3) {
            for (var at = 0u; at < 2u; at += 1u) {
                let place = a.center + select(low, high, at == 1u) * u;
                let share = clamp(dot(place - b.center, v) / dot(v, v), -1.0, 1.0);
                let gap = dot(b.center + share * v - place, m.normal) - a.radius - b.radius;
                add_point(&m, place + m.normal * (a.radius + 0.5 * gap), gap, reach);
            }
            return m;
        }
    }
    let place = a.center + closest_shares(a, b).x * u;
    add_point(&m, place + m.normal * (a.radius + 0.5 * apart.gap), apart.gap, reach);
    return m;
}

// The segment of a round shape, seen from a cuboid, and where on it the
// cuboid is closest.
struct Beside { center: vec3<f32>, half: vec3<f32>, share: f32, normal: vec3<f32>, gap: f32, }

fn beside(round: Solid, cuboid: Solid) -> Beside {
    var b: Beside;
    let size = cuboid.size;
    b.center = (round.center - cuboid.center) * cuboid.axes;
    b.half = along(round) * cuboid.axes;
    let c = b.center;
    let d = b.half;
    if (dot(d, d) > 0.0) {
        // The distance grows both ways from where its slope is zero.
        var low = -1.0;
        var high = 1.0;
        let first = c - d;
        let last = c + d;
        if (dot(first - clamp(first, -size, size), d) >= 0.0) {
            high = -1.0;
        } else if (dot(last - clamp(last, -size, size), d) <= 0.0) {
            low = 1.0;
        } else {
            for (var round = 0u; round < 22u; round += 1u) {
                let middle = 0.5 * (low + high);
                let p = c + middle * d;
                if (dot(p - clamp(p, -size, size), d) < 0.0) { low = middle; } else { high = middle; }
            }
        }
        b.share = 0.5 * (low + high);
    }
    let p = c + b.share * d;
    let off = p - clamp(p, -size, size);
    let far = length(off);
    if (far > 1.0e-5 * (size.x + size.y + size.z)) {
        b.normal = off / far;
        b.gap = far - round.radius;
        return b;
    }
    // The segment is inside. Leave by the shortest way.
    b.gap = -1.0e30;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let gap = abs(c[axis]) - size[axis] - abs(d[axis]);
        if (gap > b.gap) {
            b.gap = gap;
            b.normal = vec3<f32>(0.0);
            b.normal[axis] = select(-1.0, 1.0, c[axis] >= 0.0);
        }
    }
    if (dot(d, d) > 0.0) {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            var edge = vec3<f32>(0.0);
            edge[axis] = 1.0;
            var across = cross(d, edge);
            let steep = length(across);
            if (steep <= 1.0e-3 * length(d)) { continue; }
            across /= steep;
            let gap = abs(dot(c, across)) - dot(size, abs(across));
            if (gap > b.gap + 1.0e-4) {
                b.gap = gap;
                b.normal = across * select(-1.0, 1.0, dot(c, across) >= 0.0);
            }
        }
    }
    b.gap -= round.radius;
    return b;
}

// From the round shape to the cuboid.
fn touch_beside(round: Solid, cuboid: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let b = beside(round, cuboid);
    m.normal = -(cuboid.axes * b.normal);
    if (round.kind == CAPSULE) {
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if (abs(b.normal[axis]) < 0.9999) { continue; }
            // It lies on a face. Keep the part that is above it.
            let side = sign(b.normal[axis]);
            var low = -1.0;
            var high = 1.0;
            for (var other = 0u; other < 3u; other += 1u) {
                let c = b.center[other];
                let d = b.half[other];
                if (other == axis || abs(d) <= 1.0e-9) { continue; }
                let ends = vec2<f32>(-cuboid.size[other] - c, cuboid.size[other] - c) / d;
                low = max(low, min(ends.x, ends.y));
                high = min(high, max(ends.x, ends.y));
            }
            if (high - low <= 1.0e-3) { break; }
            // The nearest point can be a little beside the face.
            low = min(low, b.share);
            high = max(high, b.share);
            m.normal = -side * cuboid.axes[axis];
            for (var at = 0u; at < 2u; at += 1u) {
                let share = select(low, high, at == 1u);
                let height = side * (b.center[axis] + share * b.half[axis]);
                let gap = height - cuboid.size[axis] - round.radius;
                let place = round.center + share * along(round);
                add_point(&m, place + m.normal * (round.radius + 0.5 * gap), gap, reach);
            }
            return m;
        }
    }
    let place = round.center + b.share * along(round);
    add_point(&m, place + m.normal * (round.radius + 0.5 * b.gap), b.gap, reach);
    return m;
}

struct Axis { normal: vec3<f32>, gap: f32, kind: u32, a: u32, b: u32, }

// The direction along which two cuboids are the farthest apart. Faces go
// before edges, and those of the first before those of the second, unless
// another one is clearly better.
fn apart_cuboids(a: Solid, b: Solid, for_contact: bool) -> Axis {
    let between = b.center - a.center;
    let slack = 0.01 * min(min(a.size.x, min(a.size.y, a.size.z)), min(b.size.x, min(b.size.y, b.size.z)));
    var best = Axis(vec3<f32>(0.0, 1.0, 0.0), -1.0e30, 0u, 0u, 0u);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let normal = a.axes[axis];
        let far = dot(between, normal);
        let gap = abs(far) - a.size[axis] - dot(b.size, abs(normal * b.axes));
        if (gap > best.gap) { best = Axis(normal * select(-1.0, 1.0, far >= 0.0), gap, 0u, axis, 0u); }
    }
    let first = best.gap;
    var second = Axis(best.normal, -1.0e30, 1u, 0u, 0u);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let normal = b.axes[axis];
        let far = dot(between, normal);
        let gap = abs(far) - b.size[axis] - dot(a.size, abs(normal * a.axes));
        if (gap > second.gap) { second = Axis(normal * select(-1.0, 1.0, far >= 0.0), gap, 1u, 0u, axis); }
    }
    if (second.gap > first + slack) { best = second; }
    var edge = Axis(best.normal, -1.0e30, 2u, 0u, 0u);
    for (var i = 0u; i < 3u; i += 1u) {
        for (var j = 0u; j < 3u; j += 1u) {
            var normal = cross(a.axes[i], b.axes[j]);
            let steep = length(normal);
            if (steep <= 0.02) { continue; }
            normal /= steep;
            let far = dot(between, normal);
            let gap = abs(far) - dot(a.size, abs(normal * a.axes)) - dot(b.size, abs(normal * b.axes));
            if (gap > edge.gap) { edge = Axis(normal * select(-1.0, 1.0, far >= 0.0), gap, 2u, i, j); }
        }
    }
    // An edge that lies almost flat on a face touches it all along. The ends of
    // a long body tell this apart, but not the part where both meet.
    let flat = for_contact && dot(edge.normal, best.normal) > 0.9998;
    if (edge.gap > best.gap + 2.0 * slack && !flat) { best = edge; }
    return best;
}

// The corners of the face that looks the most along a direction.
fn face_along(solid: Solid, direction: vec3<f32>) -> array<vec3<f32>, 4> {
    let local = direction * solid.axes;
    let size = abs(local);
    var axis = 0u;
    if (size.y > size.x) { axis = 1u; }
    if (size.z > size[axis]) { axis = 2u; }
    let middle = solid.center + solid.axes[axis] * (solid.size[axis] * select(-1.0, 1.0, local[axis] >= 0.0));
    let u = solid.axes[(axis + 1u) % 3u] * solid.size[(axis + 1u) % 3u];
    let v = solid.axes[(axis + 2u) % 3u] * solid.size[(axis + 2u) % 3u];
    return array<vec3<f32>, 4>(middle + u + v, middle - u + v, middle - u - v, middle + u - v);
}

fn cut(polygon: ptr<function, array<vec3<f32>, 8>>, count: u32, normal: vec3<f32>, limit: f32) -> u32 {
    if (count == 0u) { return 0u; }
    var kept: array<vec3<f32>, 8>;
    var found = 0u;
    var last = (*polygon)[count - 1u];
    var last_over = dot(last, normal) - limit;
    for (var at = 0u; at < count; at += 1u) {
        let next = (*polygon)[at];
        let over = dot(next, normal) - limit;
        if ((over > 0.0) != (last_over > 0.0) && found < 8u) {
            kept[found] = mix(last, next, last_over / (last_over - over));
            found += 1u;
        }
        if (over <= 0.0 && found < 8u) {
            kept[found] = next;
            found += 1u;
        }
        last = next;
        last_over = over;
    }
    *polygon = kept;
    return found;
}

fn touch_cuboids(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold {
    var m: Manifold;
    let best = apart_cuboids(a, b, true);
    m.normal = best.normal;
    if (best.gap > reach) { return m; }
    if (best.kind == 2u) {
        // Edges that only pass by would keep the solver busy.
        if (best.gap > closing) { return m; }
        // The two edges, as thin segments.
        var first = a.center;
        var second = b.center;
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if (axis != best.a) {
                first += a.axes[axis] * (a.size[axis] * select(-1.0, 1.0, dot(a.axes[axis], best.normal) >= 0.0));
            }
            if (axis != best.b) {
                second -= b.axes[axis] * (b.size[axis] * select(-1.0, 1.0, dot(b.axes[axis], best.normal) >= 0.0));
            }
        }
        let u = a.axes[best.a];
        let v = b.axes[best.b];
        let r = first - second;
        let uv = dot(u, v);
        let volume = 1.0 - uv * uv;
        let s = clamp((uv * dot(v, r) - dot(u, r)) / volume, -a.size[best.a], a.size[best.a]);
        let t = clamp(uv * s + dot(v, r), -b.size[best.b], b.size[best.b]);
        add_point(&m, 0.5 * (first + s * u + second + t * v), best.gap, reach);
        return m;
    }
    var face = a;
    var other = b;
    var axis = best.a;
    var outward = best.normal;
    if (best.kind == 1u) {
        face = b;
        other = a;
        axis = best.b;
        outward = -best.normal;
    }
    let corners = face_along(other, -outward);
    var polygon: array<vec3<f32>, 8>;
    for (var at = 0u; at < 4u; at += 1u) { polygon[at] = corners[at] - face.center; }
    var count = 4u;
    for (var turn = 1u; turn < 3u; turn += 1u) {
        let side = (axis + turn) % 3u;
        count = cut(&polygon, count, face.axes[side], face.size[side]);
        count = cut(&polygon, count, -face.axes[side], face.size[side]);
    }
    for (var at = 0u; at < count; at += 1u) {
        let gap = dot(polygon[at], outward) - face.size[axis];
        add_point(&m, face.center + polygon[at] - outward * (0.5 * gap), gap, reach);
    }
    return m;
}

// From a solid to a half-space.
fn touch_half_space(solid: Solid, half_space: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let up = half_space.axes * half_space.size;
    m.normal = -up;
    if (is_round(solid)) {
        for (var at = 0u; at < 2u; at += 1u) {
            if (at == 1u && solid.kind == BALL) { break; }
            let place = solid.center + select(-1.0, 1.0, at == 0u) * along(solid);
            let gap = dot(place - half_space.center, up) - solid.radius;
            add_point(&m, place - up * (solid.radius + 0.5 * gap), gap, reach);
        }
        return m;
    }
    let corners = face_along(solid, -up);
    for (var at = 0u; at < 4u; at += 1u) {
        let gap = dot(corners[at] - half_space.center, up);
        add_point(&m, corners[at] - up * (0.5 * gap), gap, reach);
    }
    return m;
}

fn flip(m: Manifold) -> Manifold {
    var other = m;
    other.normal = -m.normal;
    return other;
}

fn touch(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold {
    if (b.kind == TRIANGLE) {
        if (is_round(a)) { return touch_round_triangle(a, b, reach); }
        return touch_cuboid_triangle(a, b, reach, closing);
    }
    if (b.kind == HALF_SPACE) { return touch_half_space(a, b, reach); }
    if (a.kind == HALF_SPACE) { return flip(touch_half_space(b, a, reach)); }
    if (is_round(a) && is_round(b)) { return touch_round(a, b, reach); }
    if (is_round(a)) { return touch_beside(a, b, reach); }
    if (is_round(b)) { return flip(touch_beside(b, a, reach)); }
    return touch_cuboids(a, b, reach, closing);
}

// A distance that is never too large, for sweeps.
fn apart(a: Solid, b: Solid) -> Apart {
    if (b.kind == TRIANGLE) { return apart_triangle(a, b); }
    if (b.kind == HALF_SPACE) {
        let up = b.axes * b.size;
        let far = dot(a.center - b.center, up);
        if (is_round(a)) { return Apart(-up, far - abs(dot(along(a), up)) - a.radius); }
        return Apart(-up, far - dot(a.size, abs(up * a.axes)));
    }
    if (is_round(a) && is_round(b)) { return apart_round(a, b); }
    if (is_round(a)) {
        let found = beside(a, b);
        return Apart(-(b.axes * found.normal), found.gap);
    }
    if (is_round(b)) {
        let found = beside(b, a);
        return Apart(a.axes * found.normal, found.gap);
    }
    let found = apart_cuboids(a, b, false);
    return Apart(found.normal, found.gap);
}

// The points that hold two faces apart best: the deepest, and those that
// span the largest area with it.
struct Kept { count: u32, points: array<u32, 4>, }

fn side_of(m: ptr<function, Manifold>, at: u32, a: vec3<f32>, b: vec3<f32>) -> f32 {
    return dot(cross(b - a, (*m).places[at] - a), (*m).normal);
}

fn keep(m: ptr<function, Manifold>, merge: f32) -> Kept {
    var kept: Kept;
    let count = (*m).count;
    if (count <= 4u) {
        for (var at = 0u; at < count; at += 1u) {
            var known = false;
            for (var other = 0u; other < kept.count; other += 1u) {
                let off = (*m).places[kept.points[other]] - (*m).places[at];
                known = known || dot(off, off) < merge * merge;
            }
            if (!known) {
                kept.points[kept.count] = at;
                kept.count += 1u;
            }
        }
        return kept;
    }
    var best = 1.0e30;
    var found = 0u;
    for (var at = 0u; at < count; at += 1u) {
        if ((*m).gaps[at] < best) { best = (*m).gaps[at]; found = at; }
    }
    let a = (*m).places[found];
    kept.points[0] = found;
    kept.count = 1u;
    best = merge * merge;
    found = 8u;
    for (var at = 0u; at < count; at += 1u) {
        let off = (*m).places[at] - a;
        if (dot(off, off) > best) { best = dot(off, off); found = at; }
    }
    if (found == 8u) { return kept; }
    let b = (*m).places[found];
    kept.points[1] = found;
    kept.count = 2u;
    let least = merge * distance(a, b);
    best = least;
    found = 8u;
    for (var at = 0u; at < count; at += 1u) {
        let area = abs(side_of(m, at, a, b));
        if (area > best) { best = area; found = at; }
    }
    if (found == 8u) { return kept; }
    let c = (*m).places[found];
    kept.points[2] = found;
    kept.count = 3u;
    let turn = select(-1.0, 1.0, side_of(m, found, a, b) >= 0.0);
    best = least;
    found = 8u;
    for (var at = 0u; at < count; at += 1u) {
        let outside = max(-turn * side_of(m, at, a, b), max(-turn * side_of(m, at, b, c), -turn * side_of(m, at, c, a)));
        if (outside > best) { best = outside; found = at; }
    }
    if (found == 8u) { return kept; }
    kept.points[3] = found;
    kept.count = 4u;
    return kept;
}
