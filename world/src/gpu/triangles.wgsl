// Where shapes touch a triangle of a mesh. Seen from its center, the corners
// are in `axes`. For each edge, from corner k to k + 1, `size` tells how far
// the surface bends away from the normal there, in radians, or OPEN if it ends.
// `tips` has the largest angle to another normal around each corner, less than
// zero if another triangle speaks for the corner.

const TRIANGLE: u32 = 4u;
const OPEN: f32 = 10.0;

struct Facet {
    // Out of the side where the body is.
    up: vec3<f32>,
    // 1 if the normal points there, or -1.
    side: f32,
    sides: mat3x3<f32>,
    slack: f32,
}

fn facet(t: Solid, center: vec3<f32>) -> Facet {
    var f: Facet;
    let v = t.axes;
    let normal = normalize(cross(v[1] - v[0], v[2] - v[0]));
    let side = select(-1.0, 1.0, dot(center - t.center - v[0], normal) >= 0.0);
    f.up = side * normal;
    f.side = side;
    for (var k = 0u; k < 3u; k += 1u) {
        let edge = v[(k + 1u) % 3u] - v[k];
        f.sides[k] = normalize(cross(edge, normal));
        
        f.slack = max(f.slack, 1.0e-3 * length(edge));
    }
    return f;
}

// Whether the surface can push along `out`. Where triangles join, some
// directions belong to the next one, or a body would trip over the seam.
fn may_push(t: Solid, f: Facet, out: vec3<f32>) -> bool {
    // The middle of a large body can be behind a steep face that it touches
    // from the front.
    let turn = select(-1.0, 1.0, dot(out, f.up) >= -1.0e-3);
    let up = turn * f.up;
    let bends = select(max(turn * f.side * t.size, vec3<f32>(0.0)), vec3<f32>(OPEN), t.size >= vec3<f32>(OPEN));
    let supports = out * t.axes;
    let top = max(supports.x, max(supports.y, supports.z)) - f.slack;
    var count = 0u;
    for (var k = 0u; k < 3u; k += 1u) { count += u32(supports[k] >= top); }
    if (count == 3u) { return true; }
    var corner = 0u;
    for (var k = 0u; k < 3u; k += 1u) { if (supports[k] >= top) { corner = k; } }
    let tip = t.tips[corner];
    if (count == 1u && tip < 0.0) { return false; }
    for (var k = 0u; k < 3u; k += 1u) {
        let ends = u32(supports[k] >= top) + u32(supports[(k + 1u) % 3u] >= top);
        // The edge that touches, or both edges at the corner that does.
        if (ends < count) { continue; }
        let beyond = dot(out, f.sides[k]);
        if (beyond <= 1.0e-3) { continue; }
        // Less than what snaps to the normal, as a corner can tilt more than
        // this along each of its edges.
        if (atan2(beyond, dot(out, up)) <= bends[k] + 0.005) { continue; }
        // A corner that sticks out also pushes between its faces.
        
        if (count > 1u || bends[k] <= 0.02 || dot(out, up) < cos(min(tip + 0.02, 3.14))) { return false; }
    }
    return true;
}

// The place of a triangle closest to a point.
fn closest_on(v: mat3x3<f32>, p: vec3<f32>) -> vec3<f32> {
    let normal = cross(v[1] - v[0], v[2] - v[0]);
    var inside = true;
    var best = v[0];
    var least = 1.0e30;
    for (var k = 0u; k < 3u; k += 1u) {
        let edge = v[(k + 1u) % 3u] - v[k];
        let off = p - v[k];
        if (dot(cross(edge, normal), off) > 0.0) { inside = false; }
        let place = v[k] + edge * clamp(dot(off, edge) / dot(edge, edge), 0.0, 1.0);
        let far = distance(place, p);
        if (far < least) { least = far; best = place; }
    }
    if (inside) { return p - normal * (dot(p - v[0], normal) / dot(normal, normal)); }
    return best;
}

// A round shape at a triangle: where on its segment it is closest, the
// direction from the triangle to it, and the gap.
struct Near { share: f32, out: vec3<f32>, gap: f32, }

fn near_triangle(round: Solid, t: Solid, f: Facet) -> Near {
    let c = round.center - t.center;
    let d = along(round);
    let v = t.axes;
    let heights = vec2<f32>(dot(c - d - v[0], f.up), dot(c + d - v[0], f.up));
    if (heights.x * heights.y < 0.0) {
        let share = 2.0 * heights.x / (heights.x - heights.y) - 1.0;
        let place = c + share * d;
        if (distance(closest_on(v, place), place) <= 1.0e-5 + 0.01 * f.slack) {
            // It goes through.
            return Near(select(1.0, -1.0, heights.x < heights.y), f.up, min(heights.x, heights.y) - round.radius);
        }
    }
    var best = Near(0.0, f.up, 1.0e30);
    for (var at = 0u; at < 2u; at += 1u) {
        let share = select(-1.0, 1.0, at == 1u);
        let off = c + share * d - closest_on(v, c + share * d);
        let far = length(off);
        if (far < best.gap) {
            best = Near(share, select(f.up, off / far, far > 1.0e-6), far);
        }
    }
    if (dot(d, d) > 0.0) {
        for (var k = 0u; k < 3u; k += 1u) {
            var edge = t;
            edge.center = 0.5 * (v[k] + v[(k + 1u) % 3u]);
            edge.axes[1] = 0.5 * (v[(k + 1u) % 3u] - v[k]);
            edge.size.y = 1.0;
            var own = round;
            own.center = c;
            let shares = closest_shares(own, edge);
            let off = c + shares.x * d - edge.center - shares.y * edge.axes[1];
            let far = length(off);
            if (far < best.gap - 1.0e-6) {
                best = Near(shares.x, select(f.up, off / far, far > 1.0e-6), far);
            }
        }
    }
    best.gap -= round.radius;
    return best;
}

fn touch_round_triangle(round: Solid, t: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let f = facet(t, round.center);
    var near = near_triangle(round, t, f);
    // The slack of `may_push` must not slow what slides over a seam.
    let flat = dot(near.out, f.up) > 0.9998;
    if (flat) { near.out = f.up; }
    m.normal = -near.out;
    if (near.gap > reach || !may_push(t, f, near.out)) { return m; }
    let d = along(round);
    if (flat && dot(d, d) > 0.0) {
        // Keep the part that is above the face.
        let c = round.center - t.center;
        var low = -1.0;
        var high = 1.0;
        for (var k = 0u; k < 3u; k += 1u) {
            let start = dot(c - t.axes[k], f.sides[k]);
            let slope = dot(d, f.sides[k]);
            if (abs(slope) <= 1.0e-6) { continue; }
            if (slope > 0.0) { high = min(high, -start / slope); } else { low = max(low, -start / slope); }
        }
        if (high - low > 1.0e-3) {
            // The nearest point can be a little beside the face.
            low = min(low, near.share);
            high = max(high, near.share);
            m.normal = -f.up;
            for (var at = 0u; at < 2u; at += 1u) {
                let place = c + select(low, high, at == 1u) * d;
                let gap = dot(place - t.axes[0], f.up) - round.radius;
                add_point(&m, t.center + place - f.up * (round.radius + 0.5 * gap), gap, reach);
            }
            return m;
        }
    }
    let place = round.center + near.share * d;
    add_point(&m, place - near.out * (round.radius + 0.5 * near.gap), near.gap, reach);
    return m;
}

// The gap along a direction out of the triangle, on the side where it is
// larger.
fn gap_along(c: vec3<f32>, cuboid: Solid, t: Solid, axis: vec3<f32>) -> vec4<f32> {
    let supports = axis * t.axes;
    let far = dot(c, axis);
    let half = dot(cuboid.size, abs(axis * cuboid.axes));
    let ahead = far - half - max(supports.x, max(supports.y, supports.z));
    let behind = min(supports.x, min(supports.y, supports.z)) - far - half;
    if (ahead >= behind) { return vec4<f32>(axis, ahead); }
    return vec4<f32>(-axis, behind);
}

// The best direction to push the cuboid out, and in `far.w` how far the two
// are apart in any direction. `kind` is 0 for the triangle, 1 for a face of
// the cuboid and 2 for edges, or 3 if other triangles have to push.
struct Way { out: Axis, far: vec4<f32>, }

fn way_out(cuboid: Solid, t: Solid, f: Facet) -> Way {
    let c = cuboid.center - t.center;
    let slack = 0.01 * min(cuboid.size.x, min(cuboid.size.y, cuboid.size.z));
    let height = dot(c - t.axes[0], f.up) - dot(cuboid.size, abs(f.up * cuboid.axes));
    var way = Way(Axis(f.up, height, 0u, 0u, 0u), vec4<f32>(f.up, height));
    var blocked = -1.0e30;
    for (var at = 0u; at < 12u; at += 1u) {
        var axis: vec3<f32>;
        var kind = 1u;
        let i = at % 3u;
        let k = at / 3u - u32(at >= 3u);
        if (at < 3u) {
            axis = cuboid.axes[i];
        } else {
            kind = 2u;
            axis = cross(cuboid.axes[i], t.axes[(k + 1u) % 3u] - t.axes[k]);
            let steep = length(axis);
            if (steep <= 10.0 * f.slack) { continue; }
            axis /= steep;
        }
        let found = gap_along(c, cuboid, t, axis);
        if (found.w > way.far.w) { way.far = found; }
        
        if (!may_push(t, f, found.xyz)) {
            blocked = max(blocked, found.w);
        } else if (found.w > way.out.gap + f32(kind) * slack) {
            way.out = Axis(found.xyz, found.w, kind, i, k);
        }
    }
    // Not through the whole triangle when a neighbor holds the cuboid.
    if (blocked > 0.0 || blocked > way.out.gap + 25.0 * slack) { way.out.kind = 3u; }
    return way;
}

fn touch_cuboid_triangle(cuboid: Solid, t: Solid, reach: f32, closing: f32) -> Manifold {
    var m: Manifold;
    let f = facet(t, cuboid.center);
    let way = way_out(cuboid, t, f);
    let best = way.out;
    let out = best.normal;
    m.normal = -out;
    if (best.kind == 3u || way.far.w > reach) { return m; }
    let c = cuboid.center - t.center;
    var polygon: array<vec3<f32>, 8>;
    if (best.kind == 0u) {
        let corners = face_along(cuboid, -out);
        var holds = any(abs(t.size) > vec3<f32>(1.0e-4));
        for (var at = 0u; at < 4u; at += 1u) {
            polygon[at] = corners[at] - t.center;
            let beyond = (polygon[at] - t.axes[0]) * f.sides;
            let limits = vec3<f32>(0.0, dot(t.axes[1] - t.axes[0], f.sides[1]), dot(t.axes[2] - t.axes[0], f.sides[2]));
            holds = holds || all(beyond <= limits + 0.1 * f.slack);
        }
        // Within a flat surface those under the corners hold all of the face,
        // and a large one would touch too many.
        if (!holds) { return m; }
        var count = 4u;
        for (var k = 0u; k < 3u; k += 1u) {
            count = cut(&polygon, count, f.sides[k], dot(t.axes[k], f.sides[k]) + 1.0e-5);
        }
        for (var at = 0u; at < count; at += 1u) {
            let gap = dot(polygon[at] - t.axes[0], out);
            add_point(&m, t.center + polygon[at] - out * (0.5 * gap), gap, reach);
        }
        return m;
    }
    if (best.kind == 1u) {
        for (var k = 0u; k < 3u; k += 1u) { polygon[k] = t.axes[k] - c; }
        var count = 3u;
        for (var turn = 1u; turn < 3u; turn += 1u) {
            let side = (best.a + turn) % 3u;
            count = cut(&polygon, count, cuboid.axes[side], cuboid.size[side]);
            count = cut(&polygon, count, -cuboid.axes[side], cuboid.size[side]);
        }
        for (var at = 0u; at < count; at += 1u) {
            let gap = -cuboid.size[best.a] - dot(polygon[at], out);
            add_point(&m, cuboid.center + polygon[at] + out * (0.5 * gap), gap, reach);
        }
        return m;
    }
    if (best.gap > closing) { return m; }
    var own = cuboid;
    own.center = c;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if (axis != best.a) {
            own.center -= cuboid.axes[axis] * (cuboid.size[axis] * select(-1.0, 1.0, dot(cuboid.axes[axis], out) >= 0.0));
        }
    }
    own.axes[1] = cuboid.axes[best.a];
    own.size.y = cuboid.size[best.a];
    var edge = t;
    let next = t.axes[(best.b + 1u) % 3u];
    edge.center = 0.5 * (t.axes[best.b] + next);
    edge.axes[1] = 0.5 * (next - t.axes[best.b]);
    edge.size.y = 1.0;
    let shares = closest_shares(own, edge);
    let place = 0.5 * (own.center + shares.x * along(own) + edge.center + shares.y * edge.axes[1]);
    add_point(&m, t.center + place, best.gap, reach);
    return m;
}

fn apart_triangle(solid: Solid, t: Solid) -> Apart {
    let f = facet(t, solid.center);
    if (is_round(solid)) {
        let near = near_triangle(solid, t, f);
        return Apart(-near.out, near.gap);
    }
    let far = way_out(solid, t, f).far;
    return Apart(-far.xyz, far.w);
}
