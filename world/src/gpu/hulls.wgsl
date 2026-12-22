// Convex hulls, and what they do with other shapes. Only worlds with hulls
// use this. A hull lies in a texture, as the stages have no room for more
// buffers: the numbers of its corners, faces and edges, then the corners, a
// plane for each face, where its corners are in the list and how many, that
// list, for each edge its corners and faces, and where each edge goes and its
// length.

const HULL_ROW: u32 = 2048u;
// The most corners of a face.
const SIDES: u32 = 16u;
const POLYGON: u32 = 32u;

@group(0) @binding(26) var hulls: texture_2d<f32>;

fn texel(at: u32) -> vec4<f32> {
    return textureLoad(hulls, vec2<u32>(at % HULL_ROW, at / HULL_ROW), 0);
}

// A convex solid with flat faces, seen from its center.
struct Flat {
    kind: u32,
    corners: u32,
    faces: u32,
    edges: u32,
    // Where the parts of a hull start.
    first_corner: u32,
    first_face: u32,
    first_loop: u32,
    first_index: u32,
    first_edge: u32,
    // How large it is where it is thinnest.
    thin: f32,
}

fn flat_of(s: Solid) -> Flat {
    if (s.kind == CUBOID) {
        return Flat(CUBOID, 8u, 6u, 12u, 0u, 0u, 0u, 0u, 0u, min(s.size.x, min(s.size.y, s.size.z)));
    }
    let base = u32(s.tips.x);
    let head = texel(base);
    let corners = u32(head.x);
    let faces = u32(head.y);
    let first_index = base + 1u + corners + 2u * faces;
    return Flat(HULL, corners, faces, u32(head.z), base + 1u, base + 1u + corners, base + 1u + corners + faces,
        first_index, first_index + u32(head.w), min(s.size.x, min(s.size.y, s.size.z)));
}

fn corner(s: Solid, f: Flat, at: u32) -> vec3<f32> {
    if (f.kind == HULL) { return s.axes * texel(f.first_corner + at).xyz; }
    let signs = select(vec3<f32>(-1.0), vec3<f32>(1.0), (vec3<u32>(at) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u));
    return s.axes * (signs * s.size);
}

// The normal of a face and how far it is from the center.
fn face(s: Solid, f: Flat, at: u32) -> vec4<f32> {
    if (f.kind == HULL) {
        let plane = texel(f.first_face + at);
        return vec4<f32>(s.axes * plane.xyz, plane.w);
    }
    let axis = at >> 1u;
    return vec4<f32>(s.axes[axis] * select(-1.0, 1.0, (at & 1u) != 0u), s.size[axis]);
}

fn face_sides(f: Flat, at: u32) -> vec2<u32> {
    if (f.kind == HULL) {
        let found = texel(f.first_loop + at);
        return vec2<u32>(u32(found.x), u32(found.y));
    }
    return vec2<u32>(at, 4u);
}

// Which corner a face has at a place, in turn against the clock.
fn face_corner(f: Flat, sides: vec2<u32>, at: u32) -> u32 {
    if (f.kind == HULL) {
        let index = sides.x + at;
        return u32(texel(f.first_index + index / 4u)[index % 4u]);
    }
    let axis = sides.x >> 1u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let turn = select(3u - at, at, (sides.x & 1u) != 0u);
    return ((sides.x & 1u) << axis) | (u32(turn == 1u || turn == 2u) << u) | (u32(turn >= 2u) << v);
}

struct Edge { first: vec3<f32>, last: vec3<f32>, one: vec3<f32>, two: vec3<f32>, }

fn edge_of(s: Solid, f: Flat, at: u32) -> Edge {
    if (f.kind == HULL) {
        let found = vec4<u32>(texel(f.first_edge + at));
        return Edge(corner(s, f, found.x), corner(s, f, found.y),
            s.axes * texel(f.first_face + found.z).xyz, s.axes * texel(f.first_face + found.w).xyz);
    }
    let axis = at / 4u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let start = ((at & 1u) << u) | (((at >> 1u) & 1u) << v);
    return Edge(corner(s, f, start), corner(s, f, start | (1u << axis)),
        s.axes[u] * select(-1.0, 1.0, (at & 1u) != 0u), s.axes[v] * select(-1.0, 1.0, (at & 2u) != 0u));
}

// From one end of an edge to the other, and its length.
fn edge_along(s: Solid, f: Flat, at: u32) -> vec4<f32> {
    if (f.kind == HULL) {
        let along = texel(f.first_edge + f.edges + at);
        return vec4<f32>(s.axes * along.xyz, along.w);
    }
    let axis = at / 4u;
    let long = 2.0 * s.size[axis];
    return vec4<f32>(s.axes[axis] * long, long);
}

// Whether an edge is what the solid has farthest along a direction across it.
fn leads(edge: Edge, out: vec3<f32>) -> bool {
    let along = edge.last - edge.first;
    let turn = dot(cross(edge.one, edge.two), along);
    let one = dot(cross(out, edge.two), along) * turn;
    let two = dot(cross(edge.one, out), along) * turn;
    return one >= 0.0 && two >= 0.0;
}

fn reach_along(s: Solid, f: Flat, out: vec3<f32>) -> f32 {
    if (f.kind == CUBOID) { return dot(s.size, abs(out * s.axes)); }
    let local = out * s.axes;
    var most = -1.0e30;
    for (var at = 0u; at < f.corners; at += 1u) { most = max(most, dot(texel(f.first_corner + at).xyz, local)); }
    return most;
}

// Whether a direction between the normals beside an edge goes farther than a
// limit along `there`.
fn may_reach(edge: Edge, there: vec3<f32>, limit: f32) -> bool {
    let x = dot(edge.one, there);
    let y = dot(edge.two, there);
    if (max(x, y) > limit) { return true; }
    let bend = dot(edge.one, edge.two);
    // The best one lies between them.
    if (x <= bend * y || y <= bend * x) { return false; }
    return x * x + y * y - 2.0 * bend * x * y > limit * abs(limit) * (1.0 - bend * bend);
}

// The direction along which two solids are the farthest apart, like
// `apart_cuboids`. `a` and `b` tell which faces or edges. If faces show that
// they are farther apart than `enough`, the edges are left out.
fn apart_flats(a: Solid, fa: Flat, b: Solid, fb: Flat, enough: f32) -> Axis {
    let between = b.center - a.center;
    let slack = 0.01 * min(fa.thin, fb.thin);
    var best = Axis(vec3<f32>(0.0, 1.0, 0.0), -1.0e30, 0u, 0u, 0u);
    // Radii of balls that fit into the solids.
    var inner = vec2<f32>(1.0e30);
    for (var at = 0u; at < fa.faces; at += 1u) {
        let plane = face(a, fa, at);
        inner.x = min(inner.x, plane.w);
        let gap = dot(between, plane.xyz) - plane.w - reach_along(b, fb, -plane.xyz);
        if (gap > best.gap) { best = Axis(plane.xyz, gap, 0u, at, 0u); }
    }
    var second = Axis(best.normal, -1.0e30, 1u, 0u, 0u);
    for (var at = 0u; at < fb.faces; at += 1u) {
        let plane = face(b, fb, at);
        inner.y = min(inner.y, plane.w);
        let gap = -dot(between, plane.xyz) - plane.w - reach_along(a, fa, -plane.xyz);
        if (gap > second.gap) { second = Axis(-plane.xyz, gap, 1u, 0u, at); }
    }
    if (second.gap > best.gap + slack) { best = second; }
    if (max(best.gap, second.gap) > enough) { return best; }
    // Seen from the axes of the second solid.
    var edge = Axis(best.normal, -1.0e30, 2u, 0u, 0u);
    var other = a;
    other.axes = transpose(b.axes) * a.axes;
    var home = b;
    home.axes = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    let local = between * b.axes;
    // To be better than a face an edge has to look at the other solid.
    let least = best.gap + 2.0 * slack + inner.x + inner.y - 1.0e-4;
    var chosen = array<u32, 6>();
    for (var j = 0u; j < fb.edges; j += 1u) {
        if (may_reach(edge_of(home, fb, j), -local, least)) { chosen[j >> 5u] |= 1u << (j & 31u); }
    }
    for (var i = 0u; i < fa.edges; i += 1u) {
        let one = edge_of(other, fa, i);
        if (!may_reach(one, local, least)) { continue; }
        let u = one.last - one.first;
        let long = 0.02 * length(u);
        for (var word = 0u; word < 6u; word += 1u) { for (var bits = chosen[word]; bits != 0u; bits &= bits - 1u) {
            let j = 32u * word + firstTrailingBit(bits);
            let v = edge_along(home, fb, j);
            var normal = cross(u, v.xyz);
            let steep = length(normal);
            if (steep <= long * v.w) { continue; }
            normal /= steep;
            // Out of the first solid.
            normal *= select(-1.0, 1.0, dot(normal, one.first) >= 0.0);
            if (!leads(one, normal)) { continue; }
            let two = edge_of(home, fb, j);
            if (!leads(two, -normal)) { continue; }
            let gap = dot(local + two.first - one.first, normal);
            if (gap > edge.gap) { edge = Axis(normal, gap, 2u, i, j); }
        } }
    }
    edge.normal = b.axes * edge.normal;
    if (edge.gap > best.gap + 2.0 * slack) { best = edge; }
    return best;
}

var<private> polygon: array<vec3<f32>, POLYGON>;

fn trim(count: u32, normal: vec3<f32>, limit: f32) -> u32 {
    if (count == 0u) { return 0u; }
    var kept: array<vec3<f32>, POLYGON>;
    var found = 0u;
    var last = polygon[count - 1u];
    var last_over = dot(last, normal) - limit;
    for (var at = 0u; at < count; at += 1u) {
        let next = polygon[at];
        let over = dot(next, normal) - limit;
        if ((over > 0.0) != (last_over > 0.0) && found < POLYGON) {
            kept[found] = mix(last, next, last_over / (last_over - over));
            found += 1u;
        }
        if (over <= 0.0 && found < POLYGON) {
            kept[found] = next;
            found += 1u;
        }
        last = next;
        last_over = over;
    }
    for (var at = 0u; at < found; at += 1u) { polygon[at] = kept[at]; }
    return found;
}

// The face that looks the most along a direction, of those at the corner that
// is the farthest there. Any other face could miss that corner.
fn face_towards(s: Solid, f: Flat, out: vec3<f32>) -> u32 {
    let tip = tip_towards(s, f, out);
    var found = 0u;
    var best = -2.0;
    for (var at = 0u; at < f.faces; at += 1u) {
        let looks = dot(face(s, f, at).xyz, out);
        if (looks <= best) { continue; }
        let sides = face_sides(f, at);
        for (var k = 0u; k < sides.y; k += 1u) {
            if (face_corner(f, sides, k) == tip) { best = looks; found = at; break; }
        }
    }
    return found;
}

fn tip_towards(s: Solid, f: Flat, out: vec3<f32>) -> u32 {
    var tip = 0u;
    var most = -1.0e30;
    for (var at = 0u; at < f.corners; at += 1u) {
        let far = dot(corner(s, f, at), out);
        if (far > most) { most = far; tip = at; }
    }
    return tip;
}

fn load_face(s: Solid, f: Flat, at: u32) -> u32 {
    let sides = face_sides(f, at);
    for (var k = 0u; k < sides.y; k += 1u) { polygon[k] = s.center + corner(s, f, face_corner(f, sides, k)); }
    return sides.y;
}

// Cut off what is not above a face.
fn trim_to_face(s: Solid, f: Flat, at: u32, normal: vec3<f32>, count: u32) -> u32 {
    let sides = face_sides(f, at);
    var left = count;
    var last = s.center + corner(s, f, face_corner(f, sides, sides.y - 1u));
    for (var k = 0u; k < sides.y; k += 1u) {
        let next = s.center + corner(s, f, face_corner(f, sides, k));
        let out = normalize(cross(next - last, normal));
        left = trim(left, out, dot(out, last));
        last = next;
    }
    return left;
}

// Take the points of the polygon that hold best, as `keep` does, with their
// height above a plane.
fn add_polygon(m: ptr<function, Manifold>, count: u32, out: vec3<f32>, limit: f32, reach: f32) {
    var chosen: vec4<u32>;
    var found = 0u;
    for (var round = 0u; round < 4u; round += 1u) {
        var best = select(1.0e-6, -1.0e30, round == 0u);
        var next = POLYGON;
        for (var at = 0u; at < count; at += 1u) {
            let place = polygon[at];
            let gap = dot(place, out) - limit;
            if (gap > reach) { continue; }
            var value = -gap;
            if (round == 1u) {
                value = distance(place, polygon[chosen.x]);
            } else if (round == 2u) {
                value = abs(dot(cross(polygon[chosen.y] - polygon[chosen.x], place - polygon[chosen.x]), out));
            } else if (round == 3u) {
                let a = polygon[chosen.x];
                let b = polygon[chosen.y];
                let c = polygon[chosen.z];
                let turn = select(-1.0, 1.0, dot(cross(b - a, c - a), out) >= 0.0);
                value = max(-turn * dot(cross(b - a, place - a), out),
                    max(-turn * dot(cross(c - b, place - b), out), -turn * dot(cross(a - c, place - c), out)));
            }
            if (value > best) { best = value; next = at; }
        }
        if (next == POLYGON) { break; }
        chosen[round] = next;
        found += 1u;
    }
    for (var at = 0u; at < found; at += 1u) {
        let place = polygon[chosen[at]];
        let gap = dot(place, out) - limit;
        add_point(m, place - out * (0.5 * gap), gap, reach);
    }
}

// If an edge was nearly as good as the face, the lowest corner can be beside
// the face, and with it all that is under the face. It still has to get out.
fn add_tip(m: ptr<function, Manifold>, s: Solid, f: Flat, out: vec3<f32>, gap: f32) {
    if ((*m).count > 0u || gap >= 0.0) { return; }
    let place = s.center + corner(s, f, tip_towards(s, f, -out));
    add_point(m, place - out * (0.5 * gap), gap, 0.0);
}

fn touch_flats(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold {
    var m: Manifold;
    let fa = flat_of(a);
    let fb = flat_of(b);
    let best = apart_flats(a, fa, b, fb, reach);
    m.normal = best.normal;
    if (best.gap > reach) { return m; }
    if (best.kind == 2u) {
        if (best.gap > closing) { return m; }
        add_crossing(&m, a.center, edge_of(a, fa, best.a), b.center, edge_of(b, fb, best.b), best.gap, reach);
        return m;
    }
    if (best.kind == 0u) {
        var count = load_face(b, fb, face_towards(b, fb, -best.normal));
        count = trim_to_face(a, fa, best.a, best.normal, count);
        add_polygon(&m, count, best.normal, dot(a.center, best.normal) + face(a, fa, best.a).w, reach);
        add_tip(&m, b, fb, best.normal, best.gap);
        return m;
    }
    var count = load_face(a, fa, face_towards(a, fa, best.normal));
    count = trim_to_face(b, fb, best.b, -best.normal, count);
    add_polygon(&m, count, -best.normal, -dot(b.center, best.normal) + face(b, fb, best.b).w, reach);
    add_tip(&m, a, fa, -best.normal, best.gap);
    return m;
}

fn segment(center: vec3<f32>, first: vec3<f32>, last: vec3<f32>) -> Solid {
    var s: Solid;
    s.kind = CAPSULE;
    s.center = center + 0.5 * (first + last);
    s.axes[1] = 0.5 * (last - first);
    s.size = vec3<f32>(1.0);
    return s;
}

fn add_crossing(m: ptr<function, Manifold>, a: vec3<f32>, one: Edge, b: vec3<f32>, two: Edge, gap: f32, reach: f32) {
    let first = segment(a, one.first, one.last);
    let second = segment(b, two.first, two.last);
    let shares = closest_shares(first, second);
    let place = first.center + shares.x * first.axes[1] + second.center + shares.y * second.axes[1];
    add_point(m, 0.5 * place, gap, reach);
}

// Where the segment of a round shape is closest to a hull, and the way out.
fn near_hull(round: Solid, hull: Solid, f: Flat) -> Near {
    let c = round.center - hull.center;
    let d = along(round);
    // The part of the segment that is inside.
    var low = -1.0;
    var high = 1.0;
    var out = Near(0.0, vec3<f32>(0.0, 1.0, 0.0), -1.0e30);
    var best = Near(0.0, vec3<f32>(0.0, 1.0, 0.0), 1.0e30);
    for (var at = 0u; at < f.faces; at += 1u) {
        let plane = face(hull, f, at);
        let middle = dot(c, plane.xyz) - plane.w;
        let slope = dot(d, plane.xyz);
        let gap = middle - abs(slope);
        let lower = select(1.0, -1.0, slope >= 0.0);
        if (gap > out.gap) { out = Near(select(lower, 0.0, slope == 0.0), plane.xyz, gap); }
        if (slope > 1.0e-9) {
            high = min(high, -middle / slope);
        } else if (slope < -1.0e-9) {
            low = max(low, -middle / slope);
        } else if (middle > 0.0) {
            high = -2.0;
        }
        // An end above the face.
        for (var end = 0u; end < 2u; end += 1u) {
            let share = select(-1.0, 1.0, end == 1u);
            let height = middle + share * slope;
            if (height <= 0.0 || height >= best.gap) { continue; }
            if (above_face(hull, f, at, plane.xyz, c + share * d)) { best = Near(share, plane.xyz, height); }
            if (slope == 0.0 && dot(d, d) == 0.0) { break; }
        }
    }
    if (low <= high) {
        for (var at = 0u; at < f.edges; at += 1u) {
            let edge = edge_of(hull, f, at);
            var across = cross(d, edge.last - edge.first);
            let steep = length(across);
            if (steep <= 1.0e-3 * length(d) * distance(edge.last, edge.first) || steep == 0.0) { continue; }
            across /= steep;
            across *= select(-1.0, 1.0, dot(across, edge.first) >= 0.0);
            if (!leads(edge, across)) { continue; }
            let gap = dot(c - edge.first, across);
            if (gap > out.gap + 1.0e-4) {
                let shares = closest_shares(segment(c, -d, d), segment(vec3<f32>(0.0), edge.first, edge.last));
                out = Near(shares.x, across, gap);
            }
        }
        out.gap -= round.radius;
        return out;
    }
    for (var at = 0u; at < f.edges; at += 1u) {
        let edge = edge_of(hull, f, at);
        var own = segment(c, -d, d);
        let other = segment(vec3<f32>(0.0), edge.first, edge.last);
        let shares = closest_shares(own, other);
        let off = c + shares.x * d - other.center - shares.y * other.axes[1];
        let far = length(off);
        if (far < best.gap - 1.0e-6 && far > 0.0) { best = Near(shares.x, off / far, far); }
    }
    best.gap -= round.radius;
    return best;
}

fn above_face(s: Solid, f: Flat, at: u32, normal: vec3<f32>, place: vec3<f32>) -> bool {
    let sides = face_sides(f, at);
    var last = corner(s, f, face_corner(f, sides, sides.y - 1u));
    for (var k = 0u; k < sides.y; k += 1u) {
        let next = corner(s, f, face_corner(f, sides, k));
        if (dot(cross(next - last, normal), place - last) > 0.0) { return false; }
        last = next;
    }
    return true;
}

// From the round shape to the hull.
fn touch_round_hull(round: Solid, hull: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let f = flat_of(hull);
    let near = near_hull(round, hull, f);
    m.normal = -near.out;
    if (near.gap > reach) { return m; }
    let d = along(round);
    if (dot(d, d) > 0.0) {
        for (var at = 0u; at < f.faces; at += 1u) {
            let plane = face(hull, f, at);
            if (dot(plane.xyz, near.out) < 0.9999) { continue; }
            // It lies on a face. Keep the part that is above it.
            var low = -1.0;
            var high = 1.0;
            let c = round.center - hull.center;
            let sides = face_sides(f, at);
            var last = corner(hull, f, face_corner(f, sides, sides.y - 1u));
            for (var k = 0u; k < sides.y; k += 1u) {
                let next = corner(hull, f, face_corner(f, sides, k));
                let out = cross(next - last, plane.xyz);
                let start = dot(c - last, out);
                let slope = dot(d, out);
                if (slope > 1.0e-9) { high = min(high, -start / slope); }
                if (slope < -1.0e-9) { low = max(low, -start / slope); }
                last = next;
            }
            if (high - low <= 1.0e-3) { break; }
            // The nearest point can be a little beside the face.
            low = min(low, near.share);
            high = max(high, near.share);
            m.normal = -plane.xyz;
            for (var end = 0u; end < 2u; end += 1u) {
                let place = c + select(low, high, end == 1u) * d;
                let gap = dot(place, plane.xyz) - plane.w - round.radius;
                add_point(&m, hull.center + place - plane.xyz * (round.radius + 0.5 * gap), gap, reach);
            }
            return m;
        }
    }
    let place = round.center + near.share * d;
    add_point(&m, place - near.out * (round.radius + 0.5 * near.gap), near.gap, reach);
    return m;
}

// From the hull to the half-space.
fn touch_hull_half_space(hull: Solid, half_space: Solid, reach: f32) -> Manifold {
    var m: Manifold;
    let up = half_space.axes * half_space.size;
    m.normal = -up;
    let f = flat_of(hull);
    let limit = dot(half_space.center, up);
    var count = 0u;
    for (var at = 0u; at < f.corners; at += 1u) {
        let place = hull.center + corner(hull, f, at);
        if (dot(place, up) - limit > reach) { continue; }
        if (count < POLYGON) {
            polygon[count] = place;
            count += 1u;
            continue;
        }
        // Only a small one has that many near the ground. Leave the highest.
        var highest = 0u;
        for (var k = 1u; k < POLYGON; k += 1u) {
            if (dot(polygon[k], up) > dot(polygon[highest], up)) { highest = k; }
        }
        if (dot(place, up) < dot(polygon[highest], up)) { polygon[highest] = place; }
    }
    add_polygon(&m, count, up, limit, reach);
    return m;
}

// Like `way_out`, with the number of the face or edge of the hull in `a`.
fn hull_way_out(hull: Solid, f: Flat, t: Solid, side: Facet) -> Way {
    let c = hull.center - t.center;
    let slack = 0.01 * f.thin;
    let height = dot(c - t.axes[0], side.up) - reach_along(hull, f, -side.up);
    var way = Way(Axis(side.up, height, 0u, 0u, 0u), vec4<f32>(side.up, height));
    var blocked = -1.0e30;
    for (var at = 0u; at < f.faces; at += 1u) {
        let plane = face(hull, f, at);
        let supports = plane.xyz * t.axes;
        let gap = min(supports.x, min(supports.y, supports.z)) - dot(c, plane.xyz) - plane.w;
        consider(&way, &blocked, t, side, -plane.xyz, gap, 1u, at, 0u, slack);
    }
    for (var k = 0u; k < 3u; k += 1u) {
        let v = t.axes[(k + 1u) % 3u] - t.axes[k];
        for (var at = 0u; at < f.edges; at += 1u) {
            let edge = edge_of(hull, f, at);
            var axis = cross(edge.last - edge.first, v);
            let steep = length(axis);
            if (steep <= 10.0 * side.slack * distance(edge.first, edge.last)) { continue; }
            axis /= steep;
            // Out of the triangle, to the hull.
            axis *= select(1.0, -1.0, dot(axis, edge.first) >= 0.0);
            if (!leads(edge, -axis)) { continue; }
            let supports = axis * t.axes;
            let gap = dot(c + edge.first, axis) - max(supports.x, max(supports.y, supports.z));
            consider(&way, &blocked, t, side, axis, gap, 2u, at, k, slack);
        }
    }
    if (blocked > 0.0 || blocked > way.out.gap + 25.0 * slack) { way.out.kind = 3u; }
    return way;
}

fn consider(way: ptr<function, Way>, blocked: ptr<function, f32>, t: Solid, side: Facet, axis: vec3<f32>, gap: f32,
    kind: u32, a: u32, b: u32, slack: f32) {
    if (gap > (*way).far.w) { (*way).far = vec4<f32>(axis, gap); }
    if (!may_push(t, side, axis)) {
        *blocked = max(*blocked, gap);
    } else if (gap > (*way).out.gap + f32(kind) * slack) {
        (*way).out = Axis(axis, gap, kind, a, b);
    }
}

fn touch_hull_triangle(hull: Solid, t: Solid, reach: f32, closing: f32) -> Manifold {
    var m: Manifold;
    let side = facet(t, hull.center);
    let f = flat_of(hull);
    let way = hull_way_out(hull, f, t, side);
    let best = way.out;
    let out = best.normal;
    m.normal = -out;
    if (best.kind == 3u || way.far.w > reach) { return m; }
    if (best.kind == 0u) {
        var count = load_face(hull, f, face_towards(hull, f, -out));
        // As with cuboids, flat neighbors leave the face to those under its
        // corners.
        var holds = any(abs(t.size) > vec3<f32>(1.0e-4));
        let limits = vec3<f32>(dot(t.axes[0], side.sides[0]), dot(t.axes[1], side.sides[1]), dot(t.axes[2], side.sides[2]));
        for (var at = 0u; at < count; at += 1u) {
            let place = (polygon[at] - t.center) * side.sides;
            holds = holds || all(place <= limits + 0.1 * side.slack);
        }
        if (!holds) { return m; }
        for (var k = 0u; k < 3u; k += 1u) {
            count = trim(count, side.sides[k], limits[k] + dot(t.center, side.sides[k]) + 1.0e-5);
        }
        add_polygon(&m, count, out, dot(t.center + t.axes[0], out), reach);
        return m;
    }
    if (best.kind == 1u) {
        for (var k = 0u; k < 3u; k += 1u) { polygon[k] = t.center + t.axes[k]; }
        let count = trim_to_face(hull, f, best.a, -out, 3u);
        add_polygon(&m, count, -out, -dot(hull.center, out) + face(hull, f, best.a).w, reach);
        return m;
    }
    if (best.gap > closing) { return m; }
    let edge = Edge(t.axes[best.b], t.axes[(best.b + 1u) % 3u], vec3<f32>(0.0), vec3<f32>(0.0));
    add_crossing(&m, hull.center, edge_of(hull, f, best.a), t.center, edge, best.gap, reach);
    return m;
}

fn touch_hull(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold {
    if (b.kind == TRIANGLE) { return touch_hull_triangle(a, b, reach, closing); }
    if (b.kind == HALF_SPACE) { return touch_hull_half_space(a, b, reach); }
    if (a.kind == HALF_SPACE) { return flip(touch_hull_half_space(b, a, reach)); }
    if (is_round(a)) { return touch_round_hull(a, b, reach); }
    if (is_round(b)) { return flip(touch_round_hull(b, a, reach)); }
    return touch_flats(a, b, reach, closing);
}

fn apart_hull(a: Solid, b: Solid) -> Apart {
    if (b.kind == TRIANGLE) {
        let far = hull_way_out(a, flat_of(a), b, facet(b, a.center)).far;
        return Apart(-far.xyz, far.w);
    }
    if (b.kind == HALF_SPACE) {
        let up = b.axes * b.size;
        return Apart(-up, dot(a.center - b.center, up) - reach_along(a, flat_of(a), -up));
    }
    if (is_round(a)) {
        let near = near_hull(a, b, flat_of(b));
        return Apart(-near.out, near.gap);
    }
    if (is_round(b)) {
        let near = near_hull(b, a, flat_of(a));
        return Apart(near.out, near.gap);
    }
    // What moves goes on by no more than the gap, for which less will do.
    let found = apart_flats(a, flat_of(a), b, flat_of(b), REACH);
    return Apart(found.normal, found.gap);
}

fn touch_any(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold {
    if (a.kind == HULL || b.kind == HULL) { return touch_hull(a, b, reach, closing); }
    return touch(a, b, reach, closing);
}

fn apart_any(a: Solid, b: Solid) -> Apart {
    if (a.kind == HULL || b.kind == HULL) { return apart_hull(a, b); }
    return apart(a, b);
}
// 
