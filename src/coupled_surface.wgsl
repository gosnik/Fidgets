// Contact of rigid bodies with the triangles of a soft body, and attachments,
// after surface_narrowphase.glsl, sphere_sweep.glsl, surface_coupling.glsl and
// attachment_coupling.glsl. Follows cpu/domains.rs and cpu/triangle.rs.
//
// The bodies see the surface as fixed points and the surface sees the bodies as
// planes. Both solve in turns until the multipliers between them settle.
//
// The rows of the bodies are adapted from the retained Chris Giles AVBD solver.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
//
// These constraints share the joint slots, adjacency and colors with revolute
// joints. Unlike the revolute rows, they keep the reference solver's ramped
// penalties and decayed multipliers between intervals. The interval works on a
// trial copy, and publication replaces the history after acceptance.

struct Pose { position: vec3f, rotation: vec4f, }

fn accepted_pose(body: u32) -> Pose {
    if (body == NONE) { return Pose(vec3f(0.0), vec4f(0.0, 0.0, 0.0, 1.0)); }
    return Pose(bodies[body].position.xyz, bodies[body].rotation);
}
fn trial_pose(body: u32) -> Pose {
    if (body == NONE) { return Pose(vec3f(0.0), vec4f(0.0, 0.0, 0.0, 1.0)); }
    return Pose(candidates[body].position.xyz, candidates[body].rotation);
}
fn place(pose: Pose, local: vec3f) -> vec3f { return pose.position + rotate(pose.rotation, local); }
fn inverse_mass_of(body: u32) -> f32 {
    if (body == NONE) { return 0.0; }
    return candidates[body].velocity.w;
}

fn triangle_nodes(index: u32) -> vec3u { return scene[params.lanes.x + index].xyz; }
fn first_corners(nodes: vec3u) -> array<vec3f, 3> {
    return array(soft_accepted[nodes.x].position_mass.xyz, soft_accepted[nodes.y].position_mass.xyz,
        soft_accepted[nodes.z].position_mass.xyz);
}
fn last_corners(nodes: vec3u) -> array<vec3f, 3> {
    return array(soft_work[nodes.x].predicted.xyz, soft_work[nodes.y].predicted.xyz,
        soft_work[nodes.z].predicted.xyz);
}
fn blend(corners: array<vec3f, 3>, weights: vec3f) -> vec3f {
    return corners[0] * weights.x + corners[1] * weights.y + corners[2] * weights.z;
}

// --- Pairs ------------------------------------------------------------------

struct Path { start: vec3f, end: vec3f, reach: f32, }

fn bounds_meet(path: Path, a: array<vec3f, 3>, b: array<vec3f, 3>) -> bool {
    let low = min(min(a[0], min(a[1], a[2])), min(b[0], min(b[1], b[2])));
    let high = max(max(a[0], max(a[1], a[2])), max(b[0], max(b[1], b[2])));
    return all(max(path.start, path.end) + path.reach >= low) && all(min(path.start, path.end) - path.reach <= high);
}

// Whether a solid may touch a triangle, or a half-space a surface node.
struct Search { path: Path, normal: vec3f, bits: vec3u, items: u32, round: bool, half_space: bool, }

fn search_of(solid: u32) -> Search {
    let shape = shape_of(solid);
    let last = trial_pose(shape.body);
    var search: Search;
    search.bits = shape.bits;
    search.round = shape.kind == SPHERE || shape.kind == CAPSULE;
    search.half_space = shape.kind == HALF_SPACE;
    search.items = select(params.counts.z, params.lanes.w, search.half_space);
    search.path = Path(place(accepted_pose(shape.body), shape.center), place(last, shape.center),
        shape.half_radius.w + MARGIN);
    search.normal = rotate(times(last.rotation, shape.rotation), vec3f(0.0, 1.0, 0.0));
    return search;
}
fn may_touch(search: Search, item: u32) -> bool {
    var owner = item;
    if (search.half_space) { owner = scene[params.lanes.y + item].x; }
    let filter_bits = surface_filter(owner);
    if (!allowed(search.bits, filter_bits.xyz) || (!search.round && bitcast<f32>(filter_bits.w) < 0.0)) { return false; }
    if (search.half_space) {
        let node = soft_work[scene[params.lanes.y + item].z].predicted.xyz;
        return dot(node - search.path.end, search.normal) < MARGIN;
    }
    let nodes = triangle_nodes(item);
    return bounds_meet(search.path, first_corners(nodes), last_corners(nodes));
}

@compute @workgroup_size(64)
fn surface_count_pairs(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let search = search_of(id.x);
    var count = 0u;
    for (var item = 0u; item < search.items; item++) { count += u32(may_touch(search, item)); }
    pairs[id.x] = count;
}

@compute @workgroup_size(1)
fn surface_place_pairs() {
    var total = 0u;
    for (var i = 0u; i < params.counts.y; i++) {
        let count = pairs[i];
        pairs[i] = total;
        total += count;
    }
    atomicStore(&report[NEEDED_PAIRS], total);
    if (total > params.sizes.y) {
        fail(SEARCH);
        total = 0u;
        for (var i = 0u; i < params.counts.y; i++) { pairs[i] = 0u; }
    }
    pairs[params.counts.y] = total;
    dispatches[0] = vec4u((total + 63u) / 64u, 1u, 1u, total);
    dispatches[1] = vec4u((4u * total + 63u) / 64u, 1u, 1u, 4u * total);
}

fn pair_words(pair: u32) -> u32 { return params.counts.y + 1u + 2u * pair; }
fn pair_count() -> u32 { return pairs[params.counts.y]; }

@compute @workgroup_size(64)
fn surface_write_pairs(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    var at = pairs[id.x];
    let end = pairs[id.x + 1u];
    if (at == end) { return; }
    let search = search_of(id.x);
    for (var item = 0u; item < search.items && at < end; item++) {
        if (may_touch(search, item)) {
            pairs[pair_words(at)] = id.x;
            pairs[pair_words(at) + 1u] = item;
            at++;
        }
    }
}

// --- Narrow phase -----------------------------------------------------------

// One contact of a pair. The local point and center are in the body's frame.
struct Patch { local: vec3f, center: vec3f, radius: f32, normal: vec3f, weights: vec3f, feature: u32, }

fn store_patch(pair: u32, slot: u32, solid: u32, item: u32, nodes: vec3u, shape: Shape, found: Patch) {
    var inverse = 0.0;
    for (var k = 0u; k < 3u; k++) {
        inverse += soft_work[nodes[k]].position.w * found.weights[k] * found.weights[k];
    }
    let body_inverse = inverse_mass_of(shape.body);
    if (inverse == 0.0 && body_inverse == 0.0) { return; }
    var mass = 1.0 / max(inverse, body_inverse);
    if (inverse > 0.0 && body_inverse > 0.0) { mass = 1.0 / sqrt(inverse * body_inverse); }
    if (inverse > 0.0 && body_inverse == 0.0) { mass = 1.0 / inverse; }
    let dt = params.gravity_dt.w;
    let last = last_corners(nodes);
    let feature = feature_of(nodes, found.weights);
    var side = 0u;
    if (feature.count == 3u) { side = side_of(nodes, last, found.normal); }
    var contact: SurfaceContact;
    contact.normal_penalty = vec4f(found.normal, mass / (dt * dt));
    contact.point_radius = vec4f(blend(last, found.weights), found.radius);
    contact.initial_friction = vec4f(blend(first_corners(nodes), found.weights),
        sqrt(surface_friction(surface_filter(item)) * shape.friction));
    contact.local_dual = vec4f(found.local, 0.0);
    contact.center_bound = vec4f(found.center, 0.0);
    contact.weights_limit = vec4f(found.weights, 0.0);
    contact.nodes = vec4u(nodes, shape.body);
    contact.key = vec4u(solid, item, side | (found.feature << 1u), 1u);
    contacts[4u * pair + slot] = contact;
}

struct Hit { normal: vec3f, weights: vec3f, valid: bool, }

// First contact of a sphere and a triangle whose corners move linearly.
fn sweep_sphere(start: vec3f, end: vec3f, radius: f32, first: array<vec3f, 3>, last: array<vec3f, 3>) -> Hit {
    let tolerance = max(radius * 1.0e-4, 1.0e-6);
    let motion = end - start;
    var time = 0.0;
    for (var step = 0u; step < 64u; step++) {
        let corners = array(mix(first[0], last[0], time), mix(first[1], last[1], time), mix(first[2], last[2], time));
        let center = start + motion * time;
        let surface = closest_on_triangle(center, corners);
        let delta = center - surface.point;
        let distance = length(delta);
        var normal = delta / max(distance, 1.0e-30);
        if (distance <= 1.0e-7) {
            let face = face_normal(corners);
            normal = vec3f(0.0, 0.0, 1.0);
            if (length(face) > 1.0e-7) { normal = normalize(face); }
        }
        if (distance <= radius + tolerance) { return Hit(normal, surface.weights, true); }
        // Advance while the support plane of every corner stays apart.
        var advance = 2.0;
        for (var i = 0u; i < 3u; i++) {
            let rate = dot(normal, motion - (last[i] - first[i]));
            let gap = dot(normal, center - corners[i]) - radius - 0.5 * tolerance;
            if (rate < 0.0) { advance = min(advance, max(gap, 0.0) / -rate); }
        }
        if (advance > 1.0 - time) { return Hit(vec3f(0.0), vec3f(0.0), false); }
        let next = time + 0.9 * advance;
        if (!(next > time)) { break; }
        time = next;
    }
    fail(SEARCH);
    return Hit(vec3f(0.0), vec3f(0.0), false);
}

fn touch_sphere(start: vec3f, end: vec3f, radius: f32, first: array<vec3f, 3>, last: array<vec3f, 3>) -> Hit {
    let reach = radius + MARGIN;
    if (!bounds_meet(Path(start, end, reach), first, last)) { return Hit(vec3f(0.0), vec3f(0.0), false); }
    let near = closest_on_triangle(end, last);
    let delta = end - near.point;
    let distance = length(delta);
    let before = start - closest_on_triangle(start, first).point;
    var normal = delta;
    if (distance <= 1.0e-7) { normal = face_normal(last); }
    if (length(before) > reach) {
        let swept = sweep_sphere(start, end, radius, first, last);
        if (swept.valid) { return swept; }
        if (distance > reach) { return swept; }
    }
    let size = length(normal);
    if (size < 1.0e-7) { return Hit(vec3f(0.0), vec3f(0.0), false); }
    normal /= size;
    if (dot(normal, before) < 0.0) { normal = -normal; }
    return Hit(normal, near.weights, true);
}

struct EdgePair { s: f32, t: f32, }

// Parameters of the closest points of two segments.
fn edge_pair(p: vec3f, q: vec3f, a: vec3f, b: vec3f) -> EdgePair {
    let d = q - p;
    let e = b - a;
    let r = p - a;
    let dd = dot(d, d);
    let ee = dot(e, e);
    let de = dot(d, e);
    let dr = dot(d, r);
    let er = dot(e, r);
    let spread = cross(d, e);
    let determinant = dot(spread, spread);
    var s = 0.0;
    if (determinant > 1.0e-10 * dd * ee) { s = clamp((de * er - ee * dr) / determinant, 0.0, 1.0); }
    if (ee <= 0.0) { return EdgePair(clamp(-dr / max(dd, 1.0e-30), 0.0, 1.0), 0.0); }
    let t = (de * s + er) / ee;
    if (t < 0.0) { return EdgePair(clamp(-dr / max(dd, 1.0e-30), 0.0, 1.0), 0.0); }
    if (t > 1.0) { return EdgePair(clamp((de - dr) / max(dd, 1.0e-30), 0.0, 1.0), 1.0); }
    return EdgePair(s, t);
}

struct FeaturePair { on_box: vec3f, on_triangle: vec3f, weights: vec3f, }

fn box_corner(i: u32, half: vec3f, shift: vec3f) -> vec3f {
    return select(-half, half, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u)) + shift;
}

// The closest points of one pair of features: 8 corners of the box, 3 corners of
// the triangle and 36 pairs of edges.
fn feature_pair(index: u32, half: vec3f, shift: vec3f, t: array<vec3f, 3>) -> FeaturePair {
    if (index < 8u) {
        let corner = box_corner(index, half, shift);
        let near = closest_on_triangle(corner, t);
        return FeaturePair(corner, near.point, near.weights);
    }
    var corners = t;
    var weights = vec3f(0.0);
    if (index < 11u) {
        let i = index - 8u;
        weights[i] = 1.0;
        return FeaturePair(clamp(corners[i] - shift, -half, half) + shift, corners[i], weights);
    }
    let edge = (index - 11u) % 3u;
    let line = (index - 11u) / 3u;
    // Corners without bit k, for the four edges along axis k.
    let k = line / 4u;
    let low = line % 4u;
    let i = (low & ((1u << k) - 1u)) | ((low >> k) << (k + 1u));
    let p = box_corner(i, half, shift);
    let q = box_corner(i | (1u << k), half, shift);
    let a = corners[edge];
    let b = corners[(edge + 1u) % 3u];
    let near = edge_pair(p, q, a, b);
    weights[edge] = 1.0 - near.t;
    weights[(edge + 1u) % 3u] = near.t;
    return FeaturePair(mix(p, q, near.s), mix(a, b, near.t), weights);
}

struct Axis { gap: f32, normal: vec3f, }

fn try_axis(best: Axis, n: vec3f, scale: f32, half: vec3f, t: array<vec3f, 3>) -> Axis {
    let size = length(n);
    if (size <= 1.0e-6 * scale) { return best; }
    let axis = n / size;
    let radius = dot(abs(axis), half);
    let along = vec3f(dot(axis, t[0]), dot(axis, t[1]), dot(axis, t[2]));
    let positive = -radius - max(along.x, max(along.y, along.z));
    let negative = min(along.x, min(along.y, along.z)) - radius;
    let gap = max(positive, negative);
    // Near ties keep the earlier axis, the triangle's plane first of all.
    if (gap <= best.gap + 1.0e-6 * scale) { return best; }
    return Axis(gap, select(-axis, axis, positive >= negative));
}

const MAX_PATCHES = 16u;

fn touch_box(pair: u32, solid: u32, item: u32, nodes: vec3u, shape: Shape, pose: Pose) {
    let half = shape.half_radius.xyz;
    let rotation = times(pose.rotation, shape.rotation);
    let center = place(pose, shape.center);
    let world = last_corners(nodes);
    var t: array<vec3f, 3>;
    for (var i = 0u; i < 3u; i++) { t[i] = unrotate(rotation, world[i] - center); }
    let largest = max(max(abs(t[0]), abs(t[1])), max(abs(t[2]), half));
    let extent = max(max(largest.x, max(largest.y, largest.z)), 1.0e-6);
    let epsilon = 2.0e-6 * extent;
    let plane = face_normal(t);
    let edge = max(length(t[1] - t[0]), max(length(t[2] - t[1]), length(t[0] - t[2])));
    var best = Axis(-1.0e30, vec3f(0.0));
    best = try_axis(best, plane / max(edge, 1.0e-30), edge, half, t);
    for (var i = 0u; i < 3u; i++) {
        var unit = vec3f(0.0);
        unit[i] = 1.0;
        best = try_axis(best, unit, 1.0, half, t);
        for (var j = 0u; j < 3u; j++) { best = try_axis(best, cross(unit, t[(j + 1u) % 3u] - t[j]), edge, half, t); }
    }
    if (best.gap > MARGIN) { return; }
    // Closest features at the separating pose give the contact polygon.
    let overlap = best.gap <= 0.0;
    var shift = vec3f(0.0);
    if (overlap) { shift = best.normal * -best.gap; }
    var nearest = 1.0e30;
    for (var i = 0u; i < 47u; i++) {
        let near = feature_pair(i, half, shift, t);
        nearest = min(nearest, distance(near.on_box, near.on_triangle));
    }
    if (overlap && nearest > 1.0e-4 * extent) {
        fail(SEARCH);
        return;
    }
    if (nearest > MARGIN) { return; }
    var patches: array<Patch, MAX_PATCHES>;
    var count = 0u;
    for (var i = 0u; i < 47u; i++) {
        let near = feature_pair(i, half, shift, t);
        let apart = near.on_box - near.on_triangle;
        let size = length(apart);
        if (size > nearest + 2.0 * epsilon) { continue; }
        let local = near.on_box - shift;
        var feature = 0u;
        for (var k = 0u; k < 3u; k++) {
            if (abs(local[k] + half[k]) <= 4.0 * epsilon) { feature |= 1u << (2u * k); }
            if (abs(local[k] - half[k]) <= 4.0 * epsilon) { feature |= 2u << (2u * k); }
        }
        // Only points on the surface of the box are contacts.
        var known = feature == 0u || count == MAX_PATCHES;
        for (var j = 0u; j < count && !known; j++) { known = distance(patches[j].local, local) <= 4.0 * epsilon; }
        if (known) { continue; }
        var normal = best.normal;
        if (!overlap && size > epsilon) { normal = apart / size; }
        // Insert in the order of features and points.
        var at = count;
        for (; at > 0u && patch_before(feature, local, patches[at - 1u]); at--) { patches[at] = patches[at - 1u]; }
        patches[at] = Patch(local, vec3f(0.0), 0.0, normal, near.weights, feature);
        count++;
    }
    // Keep four that cover the patch.
    var chosen = 0u;
    var kept: array<vec3f, 4>;
    for (var slot = 0u; slot < min(count, 4u); slot++) {
        var pick = slot;
        if (count > 4u && slot > 0u) {
            var coverage = -1.0;
            for (var i = 0u; i < count; i++) {
                if (((chosen >> i) & 1u) != 0u) { continue; }
                var space = 1.0e30;
                for (var j = 0u; j < slot; j++) {
                    let apart = kept[j] - patches[i].local;
                    space = min(space, dot(apart, apart));
                }
                if (space > coverage + 1.0e-5 * max(space, coverage)) {
                    coverage = space;
                    pick = i;
                }
            }
        }
        chosen |= 1u << pick;
        var found = patches[pick];
        kept[slot] = found.local;
        found.normal = rotate(rotation, found.normal);
        found.local = shape.center + rotate(shape.rotation, found.local);
        store_patch(pair, slot, solid, item, nodes, shape, found);
    }
}

fn patch_before(feature: u32, local: vec3f, other: Patch) -> bool {
    if (feature != other.feature) { return feature < other.feature; }
    if (local.x != other.local.x) { return local.x < other.local.x; }
    if (local.y != other.local.y) { return local.y < other.local.y; }
    return local.z < other.local.z;
}

fn touch_round(pair: u32, slot: u32, solid: u32, item: u32, nodes: vec3u, shape: Shape, center: vec3f) {
    let first = accepted_pose(shape.body);
    let radius = shape.half_radius.x;
    let hit = touch_sphere(place(first, center), place(trial_pose(shape.body), center), radius,
        first_corners(nodes), last_corners(nodes));
    if (!hit.valid) { return; }
    let local = center + unrotate(first.rotation, hit.normal * -radius);
    store_patch(pair, slot, solid, item, nodes, shape, Patch(local, center, radius, hit.normal, hit.weights, slot));
}

// A capsule touches with its ends, and where its axis comes closest to an edge
// or passes through the triangle.
fn touch_capsule(pair: u32, solid: u32, item: u32, nodes: vec3u, shape: Shape) {
    let half = rotate(shape.rotation, vec3f(0.0, shape.half_radius.y, 0.0));
    touch_round(pair, 0u, solid, item, nodes, shape, shape.center - half);
    if (shape.half_radius.y == 0.0) { return; }
    touch_round(pair, 1u, solid, item, nodes, shape, shape.center + half);
    let pose = trial_pose(shape.body);
    let p = place(pose, shape.center - half);
    let q = place(pose, shape.center + half);
    var t = last_corners(nodes);
    var nearest = shape.half_radius.x + MARGIN;
    var along = -1.0;
    for (var i = 0u; i < 3u; i++) {
        let near = edge_pair(p, q, t[i], t[(i + 1u) % 3u]);
        let apart = distance(mix(p, q, near.s), mix(t[i], t[(i + 1u) % 3u], near.t));
        if (apart < nearest) {
            nearest = apart;
            along = near.s;
        }
    }
    if (along > 1.0e-3 && along < 0.999) {
        touch_round(pair, 2u, solid, item, nodes, shape, shape.center + half * (2.0 * along - 1.0));
    }
    let normal = face_normal(t);
    let below = dot(p - t[0], normal);
    let above = dot(q - t[0], normal);
    if (below * above < 0.0) {
        let s = below / (below - above);
        let point = mix(p, q, s);
        if (distance(closest_on_triangle(point, t).point, point) < 1.0e-4 * shape.half_radius.w && s > 1.0e-3 && s < 0.999) {
            touch_round(pair, 3u, solid, item, nodes, shape, shape.center + half * (2.0 * s - 1.0));
        }
    }
}

@compute @workgroup_size(64)
fn surface_touch(@builtin(global_invocation_id) id: vec3u) {
    let pair = id.x;
    if (pair >= pair_count()) { return; }
    for (var slot = 0u; slot < 4u; slot++) { contacts[4u * pair + slot].key.w = 0u; }
    let solid = pairs[pair_words(pair)];
    let item = pairs[pair_words(pair) + 1u];
    let shape = shape_of(solid);
    if (shape.kind == HALF_SPACE) {
        let node = scene[params.lanes.y + item];
        let nodes = triangle_nodes(node.x);
        var weights = vec3f(0.0);
        weights[node.y] = 1.0;
        let pose = trial_pose(shape.body);
        let normal = rotate(times(pose.rotation, shape.rotation), vec3f(0.0, 1.0, 0.0));
        let above = soft_work[node.z].predicted.xyz;
        let center = place(pose, shape.center);
        let point = above - normal * dot(above - center, normal);
        // The solid lies below its plane, and the surface moves off along it.
        store_patch(pair, 0u, solid, node.x, nodes, shape,
            Patch(unrotate(pose.rotation, point - pose.position), vec3f(0.0), 0.0, -normal, weights, 0u));
    } else if (shape.kind == SPHERE) {
        touch_round(pair, 0u, solid, item, triangle_nodes(item), shape, shape.center);
    } else if (shape.kind == CAPSULE) {
        touch_capsule(pair, solid, item, triangle_nodes(item), shape);
    } else {
        touch_box(pair, solid, item, triangle_nodes(item), shape, trial_pose(shape.body));
    }
}

// Triangles that share the closest point make one contact. Every solid looks
// through its contacts with a hash table of the touched nodes.
@compute @workgroup_size(64)
fn surface_merge(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let first = 4u * pairs[id.x];
    let end = 4u * pairs[id.x + 1u];
    if (first == end) { return; }
    let table = params.counts.y + 1u + 2u * params.sizes.y + 2u * first;
    let size = 2u * (end - first);
    for (var i = 0u; i < size; i++) { pairs[table + i] = 0u; }
    var count = 0u;
    for (var at = first; at < end; at++) {
        let contact = contacts[at];
        if (contact.key.w == 0u) { continue; }
        let feature = feature_of(contact.nodes.xyz, contact.weights_limit.xyz).nodes;
        var bucket =
            ((feature.x * 73856093u) ^ (feature.y * 19349663u) ^ (feature.z * 83492791u)) % size;
        var known = false;
        for (; pairs[table + bucket] != 0u; bucket = (bucket + 1u) % size) {
            let other = contacts[pairs[table + bucket] - 1u];
            if (any(feature_of(other.nodes.xyz, other.weights_limit.xyz).nodes != feature)) { continue; }
            let apart = other.point_radius.xyz - contact.point_radius.xyz;
            if (other.key.z == contact.key.z || (dot(apart, apart) < 1.0e-12
                && dot(other.normal_penalty.xyz, contact.normal_penalty.xyz) > 0.99999)) {
                known = true;
                break;
            }
        }
        if (known) {
            contacts[at].key.w = 0u;
        } else {
            pairs[table + bucket] = at + 1u;
            count++;
        }
    }
    atomicAdd(&report[SURFACE_CONTACTS], count);
}

// --- Coupling ---------------------------------------------------------------

@compute @workgroup_size(64)
fn surface_clear_sums(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.counts.w) { for (var i = 0u; i < 8u; i++) { atomicStore(&node_sums[8u * id.x + i], 0u); } }
}
@compute @workgroup_size(64)
fn surface_count_nodes(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 4u * pair_count() || contacts[id.x].key.w == 0u) { return; }
    let contact = contacts[id.x];
    for (var k = 0u; k < 3u; k++) {
        if (contact.weights_limit[k] > 0.0) { atomicAdd(&node_sums[8u * contact.nodes[k] + 6u], 1u); }
    }
}

@compute @workgroup_size(64)
fn attachment_begin(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.sizes.x) { attachments[id.x].dual = vec4f(0.0); }
}

fn surface_point(contact: SurfaceContact) -> vec3f {
    return blend(array(soft_work[contact.nodes.x].position.xyz, soft_work[contact.nodes.y].position.xyz,
        soft_work[contact.nodes.z].position.xyz), contact.weights_limit.xyz);
}

// Show the bodies where the surface is.
@compute @workgroup_size(64)
fn surface_look(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 4u * pair_count() || contacts[id.x].key.w == 0u) { return; }
    let contact = contacts[id.x];
    contacts[id.x].point_radius = vec4f(surface_point(contact), contact.point_radius.w);
}
@compute @workgroup_size(64)
fn attachment_look(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.sizes.x) { attachments[id.x].before = soft_work[attachments[id.x].ids.y].position; }
}

struct Terms { linear: mat3x3f, angular: mat3x3f, cross_terms: mat3x3f, force: vec3f, torque: vec3f, }

fn add_row(terms: ptr<function, Terms>, linear: vec3f, angular: vec3f, force: f32, penalty: f32) {
    let a = linear * penalty;
    let b = angular * penalty;
    (*terms).linear += mat3x3f(a * linear.x, a * linear.y, a * linear.z);
    (*terms).angular += mat3x3f(b * angular.x, b * angular.y, b * angular.z);
    (*terms).cross_terms += mat3x3f(b * linear.x, b * linear.y, b * linear.z);
    (*terms).force += linear * force;
    (*terms).torque += angular * force;
}

// Pull a point of the body with a spring, as avbd.rs does with a ball joint.
fn add_anchor(terms: ptr<function, Terms>, arm: vec3f, force: vec3f, penalty: f32) {
    for (var k = 0u; k < 3u; k++) {
        var axis = vec3f(0.0);
        axis[k] = 1.0;
        add_row(terms, axis, cross(arm, axis), force[k], penalty);
        // Diagonal bound of the second-order terms.
        (*terms).angular[k][k] += length(arm * force[k] - axis * dot(force, arm));
    }
}

fn clip(v: vec3f, limit: f32) -> vec3f {
    let size = length(v);
    if (limit <= 0.0) { return vec3f(0.0); }
    if (size > limit) { return v * (limit / size); }
    return v;
}

fn surface_lever(contact: SurfaceContact) -> vec3f {
    if (contact.point_radius.w > 0.0) { return contact.center_bound.xyz; }
    return contact.local_dual.xyz;
}
fn plane_limit(contact: SurfaceContact, pose: Pose) -> f32 {
    return dot(place(pose, surface_lever(contact)), contact.normal_penalty.xyz) - contact.point_radius.w;
}
fn surface_gap(contact: SurfaceContact, pose: Pose, point: vec3f) -> f32 {
    return dot(place(pose, surface_lever(contact)) - point, contact.normal_penalty.xyz) - contact.point_radius.w;
}
fn friction_bound(contact: SurfaceContact) -> f32 { return contact.initial_friction.w * -contact.local_dual.w; }
fn body_shift(contact: SurfaceContact, first: Pose, last: Pose) -> vec3f {
    let local = contact.local_dual.xyz;
    return last.position - first.position + rotate(last.rotation, local) - rotate(first.rotation, local);
}
fn surface_slip(contact: SurfaceContact, first: Pose, last: Pose, point: vec3f) -> vec3f {
    let slip = body_shift(contact, first, last) - (point - contact.initial_friction.xyz);
    return slip - contact.normal_penalty.xyz * dot(slip, contact.normal_penalty.xyz);
}

fn write_lane(at: u32, v: vec3f) {
    robot_words[at] = bitcast<u32>(v.x);
    robot_words[at + 1u] = bitcast<u32>(v.y);
    robot_words[at + 2u] = bitcast<u32>(v.z);
}

// What the soft body and the host do to a body. The terms concern no other
// body, so they hold for its whole next iteration.
@compute @workgroup_size(64)
fn couple_bodies(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || candidates[id.x].velocity.w == 0.0) { return; }
    let first = accepted_pose(id.x);
    let last = trial_pose(id.x);
    var terms: Terms;
    let grab = grabs[2u * id.x];
    if (grab.w > 0.0) {
        let arm = rotate(last.rotation, grabs[2u * id.x + 1u].xyz);
        add_anchor(&terms, arm, (last.position + arm - grab.xyz) * grab.w, grab.w);
    }
    let links = scene[params.lanes.z + id.x].xy;
    let ends = scene[params.lanes.z + id.x + 1u].xy;
    let dt = params.gravity_dt.w;
    for (var i = links.y; i < ends.y; i++) {
        let attachment = attachments[i];
        let arm = rotate(last.rotation, attachment.local_mass.xyz);
        let penalty = attachment.local_mass.w / (dt * dt);
        let error = last.position + arm - (attachment.before.xyz - attachment.dual.xyz);
        add_anchor(&terms, arm, error * penalty, penalty);
    }
    let end = 4u * pairs[ends.x];
    for (var i = 4u * pairs[links.x]; i < end; i++) {
        let contact = contacts[i];
        if (contact.key.w == 0u) { continue; }
        let normal = contact.normal_penalty.xyz;
        let penalty = contact.normal_penalty.w;
        let separation = surface_gap(contact, last, contact.point_radius.xyz) + contact.local_dual.w;
        if (separation < 0.0) {
            let lever = rotate(last.rotation, surface_lever(contact));
            add_row(&terms, normal, cross(lever, normal), separation * penalty, penalty);
        }
        let bound = friction_bound(contact);
        if (bound > 0.0) {
            let arm = rotate(last.rotation, contact.local_dual.xyz);
            let slip = surface_slip(contact, first, last, contact.point_radius.xyz) + contact.tangent_dual.xyz;
            // The penalty also bounds the sliding branch, which is softer.
            let force = clip(slip, bound) * penalty;
            let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(normal.x) > 0.75);
            let tangent = normalize(cross(normal, helper));
            let bitangent = cross(normal, tangent);
            add_row(&terms, tangent, cross(arm, tangent), dot(force, tangent), penalty);
            add_row(&terms, bitangent, cross(arm, bitangent), dot(force, bitangent), penalty);
        }
    }
    // The solver reads the lower triangles of the symmetric blocks.
    let at = params.places.y + 33u * id.x;
    write_lane(at, terms.linear[0]);
    write_lane(at + 3u, vec3f(0.0, terms.linear[1].yz));
    write_lane(at + 6u, vec3f(0.0, 0.0, terms.linear[2].z));
    write_lane(at + 9u, terms.angular[0]);
    write_lane(at + 12u, vec3f(0.0, terms.angular[1].yz));
    write_lane(at + 15u, vec3f(0.0, 0.0, terms.angular[2].z));
    for (var k = 0u; k < 3u; k++) { write_lane(at + 18u + 3u * k, terms.cross_terms[k]); }
    write_lane(at + 27u, terms.force);
    write_lane(at + 30u, terms.torque);
}

// Show the soft body where the bodies are.
@compute @workgroup_size(64)
fn surface_aim(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 4u * pair_count() || contacts[id.x].key.w == 0u) { return; }
    var contact = contacts[id.x];
    let last = trial_pose(contact.nodes.w);
    let dt = params.gravity_dt.w;
    contact.weights_limit.w = plane_limit(contact, last) + contact.local_dual.w;
    contact.anchor = vec4f(contact.initial_friction.xyz
        + body_shift(contact, accepted_pose(contact.nodes.w), last) + contact.tangent_dual.xyz, 0.0);
    contact.center_bound.w = friction_bound(contact) * contact.normal_penalty.w * dt * dt;
    contact.multiplier = vec4f(0.0);
    contacts[id.x] = contact;
}
@compute @workgroup_size(64)
fn attachment_aim(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.sizes.x) { return; }
    let attachment = attachments[id.x];
    let dt = params.gravity_dt.w;
    let anchor = place(trial_pose(attachment.ids.x), attachment.local_mass.xyz);
    soft_targets[params.places.x + id.x] = vec4f(anchor + attachment.dual.xyz, attachment.local_mass.w / (dt * dt));
}

// Meters to fixed point.
const CORRECTION_SCALE = 1024.0;

fn add_correction(node: u32, value: vec3f) {
    let at = 8u * node;
    var low: vec3u;
    var high: vec3u;
    var before: vec3u;
    for (var axis = 0u; axis < 3u; axis++) {
        let split = fixed_split(value[axis] * CORRECTION_SCALE);
        if (split.z == 0u) { atomicOr(&report[FAULT], NONFINITE); }
        low[axis] = split.x;
        high[axis] = split.y;
        before[axis] = atomicAdd(&node_sums[at + 2u * axis], split.x);
    }
    let carry = vec3u(before > vec3u(0xffffffffu) - low);
    for (var axis = 0u; axis < 3u; axis++) { atomicAdd(&node_sums[at + 2u * axis + 1u], high[axis] + carry[axis]); }
}

// XPBD contact. All contacts act at once, each on its part of the shared nodes.
@compute @workgroup_size(64)
fn surface_project(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 4u * pair_count() || contacts[id.x].key.w == 0u) { return; }
    let contact = contacts[id.x];
    let normal = contact.normal_penalty.xyz;
    let weights = contact.weights_limit.xyz;
    let dt = params.gravity_dt.w;
    let alpha = 1.0 / (contact.normal_penalty.w * dt * dt);
    var response = alpha;
    var masses: vec3f;
    for (var k = 0u; k < 3u; k++) {
        masses[k] = soft_work[contact.nodes[k]].position.w * weights[k];
        response += masses[k] * weights[k] * f32(atomicLoad(&node_sums[8u * contact.nodes[k] + 6u]));
    }
    let point = surface_point(contact);
    let old = contact.multiplier;
    let gap = contact.weights_limit.w - dot(point, normal);
    let push = max(0.0, old.x + (-gap - alpha * old.x) / response);
    var tangential = vec3f(0.0);
    if (contact.center_bound.w > 0.0) {
        let offset = point - contact.anchor.xyz;
        let error = offset - normal * dot(offset, normal);
        tangential = clip(old.yzw + (-error - old.yzw * alpha) / response, contact.center_bound.w);
    }
    contacts[id.x].multiplier = vec4f(push, tangential);
    let correction = -normal * (push - old.x) + (tangential - old.yzw);
    for (var k = 0u; k < 3u; k++) {
        if (masses[k] > 0.0) { add_correction(contact.nodes[k], correction * masses[k]); }
    }
}
@compute @workgroup_size(64)
fn surface_correct(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.w || atomicLoad(&node_sums[8u * id.x + 6u]) == 0u) { return; }
    var shift: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let word = 8u * id.x + 2u * axis;
        shift[axis] = fixed_value(vec2u(atomicLoad(&node_sums[word]), atomicLoad(&node_sums[word + 1u])));
        atomicStore(&node_sums[word], 0u);
        atomicStore(&node_sums[word + 1u], 0u);
    }
    soft_work[id.x].position += vec4f(shift / CORRECTION_SCALE, 0.0);
}

// Only the last iteration counts.
@compute @workgroup_size(1)
fn couple_clear_error() {
    atomicStore(&report[TRIAL_RESIDUAL], 0u);
    atomicStore(&report[TRIAL_UPDATE], 0u);
}
fn measure(error: f32, update: f32) {
    // NaN fails the comparison.
    if (!(error <= 1.0e6 && update <= 1.0e6)) {
        fail(NONFINITE);
        return;
    }
    atomicMax(&report[TRIAL_RESIDUAL], bitcast<u32>(error));
    atomicMax(&report[TRIAL_UPDATE], bitcast<u32>(update));
}

@compute @workgroup_size(64)
fn surface_measure(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 4u * pair_count() || contacts[id.x].key.w == 0u) { return; }
    var contact = contacts[id.x];
    let last = trial_pose(contact.nodes.w);
    let point = surface_point(contact);
    let gap = surface_gap(contact, last, point);
    contact.local_dual.w = min(contact.local_dual.w + gap, 0.0);
    let slip = surface_slip(contact, accepted_pose(contact.nodes.w), last, point);
    let next = clip(contact.tangent_dual.xyz + slip, friction_bound(contact));
    let error = max(length(next - contact.tangent_dual.xyz), abs(min(gap, -contact.local_dual.w)));
    measure(error, length(point - contact.point_radius.xyz));
    contact.tangent_dual = vec4f(next, 0.0);
    contacts[id.x] = contact;
}
@compute @workgroup_size(64)
fn attachment_measure(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.sizes.x) { return; }
    let attachment = attachments[id.x];
    let node = soft_work[attachment.ids.y].position.xyz;
    let gap = place(trial_pose(attachment.ids.x), attachment.local_mass.xyz) - node;
    attachments[id.x].dual += vec4f(gap, 0.0);
    measure(length(gap), length(node - attachment.before.xyz));
}
