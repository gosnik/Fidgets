// Device broad phase, stable radix sort, incidence lists and coloring for
// worlds beyond the small-graph limits. The hierarchy is an implicit 4-ary
// tree over Morton-sorted collider bounds, so each level refits in one
// dispatch and traversal needs no stack.
const SORT_BLOCK: u32 = 256u;
const DIGITS: u32 = 16u;
const NO_KEY: u32 = 0xffffffffu;
const TREE_ARITY: u32 = 4u;

fn put(base: u32, index: u32, value: u32) { robot_scratch.adjacency[base + index] = value; }
fn box_corner(base: u32, index: u32) -> vec3<f32> {
    let at = base + 3u * index;
    return bitcast<vec3<f32>>(vec3<u32>(robot_scratch.adjacency[at], robot_scratch.adjacency[at + 1u],
        robot_scratch.adjacency[at + 2u]));
}
fn put_corner(base: u32, index: u32, value: vec3<f32>) {
    let at = base + 3u * index;
    robot_scratch.adjacency[at] = bitcast<u32>(value.x);
    robot_scratch.adjacency[at + 1u] = bitcast<u32>(value.y);
    robot_scratch.adjacency[at + 2u] = bitcast<u32>(value.z);
}
struct Bounds { low: vec3<f32>, high: vec3<f32>, }
fn empty_bounds() -> Bounds { return Bounds(vec3<f32>(1.0e30), vec3<f32>(-1.0e30)); }
fn bounds_at(base: u32, index: u32) -> Bounds {
    return Bounds(box_corner(base, 2u * index), box_corner(base, 2u * index + 1u));
}
fn put_bounds(base: u32, index: u32, value: Bounds) {
    put_corner(base, 2u * index, value.low);
    put_corner(base, 2u * index + 1u, value.high);
}
fn merge_bounds(a: Bounds, b: Bounds) -> Bounds { return Bounds(min(a.low, b.low), max(a.high, b.high)); }
fn overlapping(a: Bounds, b: Bounds) -> bool { return all(a.low <= b.high) && all(b.low <= a.high); }

// --- Bounds and Morton keys --------------------------------------------------
fn spread(value: u32) -> u32 {
    var x = value & 0xffu;
    x = (x | (x << 8u)) & 0x0300f00fu;
    x = (x | (x << 4u)) & 0x030c30c3u;
    return (x | (x << 2u)) & 0x09249249u;
}

fn collider_bounds(collider: ColliderRecord) -> Bounds {
    // Planes and height fields are tested against every dynamic collider.
    if (collider.ids.y == 2u || collider.ids.y == 3u || collider.ids.y > 4u) { return empty_bounds(); }
    let shape = robot_geometry(collider, robot_body(collider.ids.x, false));
    var half = vec3<f32>(shape.radius);
    if (shape.kind == 0u) {
        half += abs(shape.orientation[1]) * shape.half_length;
    } else if (shape.kind == 1u) {
        let extents = shape.extents + vec3<f32>(0.0, 2.0 * robot_soil_depth(collider), 0.0);
        half = abs(shape.orientation[0]) * extents.x + abs(shape.orientation[1]) * extents.y +
            abs(shape.orientation[2]) * extents.z;
    }
    half += vec3<f32>(CONTACT_MARGIN + motion_reach(robot_body(collider.ids.x, true), shape));
    // Cover rounding in the narrow phase far from the origin.
    half += 4.0e-7 * abs(shape.center);
    return Bounds(shape.center - half, shape.center + half);
}

@compute @workgroup_size(64)
fn large_bounds(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live()) { return; }
    if (id.x < params.body_count) { robot_scratch.targets[id.x] = candidates[id.x]; }
    if (id.x < stage.colliders) { place_leaf(id.x); }
}

// Store the bounds of a collider and its key and index at `source`.
fn place_leaf(index: u32) {
    let bounds = collider_bounds(robot_colliders[index + 1u]);
    put_bounds(stage.bounds, index, bounds);
    // The previous root orders the leaves. Its age only affects speed.
    let root = bounds_at(stage.nodes, 0u);
    var key = 0xffffffu;
    if (bounds.low.x <= bounds.high.x) {
        let extent = max(root.high - root.low, vec3<f32>(1.0e-6));
        let unit = clamp((0.5 * (bounds.low + bounds.high) - root.low) / extent, vec3<f32>(0.0), vec3<f32>(1.0));
        let cell = vec3<u32>(min(unit * 256.0, vec3<f32>(255.0)));
        key = spread(cell.x) | (spread(cell.y) << 1u) | (spread(cell.z) << 2u);
    }
    put(stage.source, index, key);
    put(stage.source + stage.colliders, index, index);
}

// --- Stable radix sort -------------------------------------------------------
// `source` and `output` each hold `count` keys followed by `count` values.
var<workgroup> digit_masks: array<atomic<u32>, 128>;
var<workgroup> lane_digits: array<u32, SORT_BLOCK>;

fn load_digits(lane: u32, group: u32) {
    let at = group * SORT_BLOCK + lane;
    var digit = DIGITS;
    if (at < stage.count) {
        digit = (table(stage.source, at) >> stage.shift) & (DIGITS - 1u);
        atomicOr(&digit_masks[digit * 8u + lane / 32u], 1u << (lane % 32u));
    }
    lane_digits[lane] = digit;
}

@compute @workgroup_size(256)
fn large_count_digits(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    load_digits(lane, group.x);
    workgroupBarrier();
    if (lane >= DIGITS) { return; }
    var total = 0u;
    for (var word = 0u; word < 8u; word += 1u) { total += countOneBits(atomicLoad(&digit_masks[lane * 8u + word])); }
    let blocks = (stage.count + SORT_BLOCK - 1u) / SORT_BLOCK;
    put(stage.histogram, lane * blocks + group.x, total);
}

@compute @workgroup_size(256)
fn large_scatter(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    load_digits(lane, group.x);
    workgroupBarrier();
    let digit = lane_digits[lane];
    if (digit == DIGITS) { return; }
    var rank = 0u;
    for (var word = 0u; word < lane / 32u; word += 1u) { rank += countOneBits(atomicLoad(&digit_masks[digit * 8u + word])); }
    rank += countOneBits(atomicLoad(&digit_masks[digit * 8u + lane / 32u]) & ((1u << (lane % 32u)) - 1u));
    let blocks = (stage.count + SORT_BLOCK - 1u) / SORT_BLOCK;
    let to = table(stage.histogram, digit * blocks + group.x) + rank;
    let at = group.x * SORT_BLOCK + lane;
    put(stage.output, to, table(stage.source, at));
    put(stage.output + stage.count, to, table(stage.source + stage.count, at));
}

// --- Exclusive prefix sum of `count` words at `source` ------------------------
var<workgroup> sums: array<u32, SORT_BLOCK>;

fn local_scan(lane: u32) {
    // After every step a lane holds the sum of the `2 * reach` values up to its own.
    for (var reach = 1u; reach < SORT_BLOCK; reach *= 2u) {
        workgroupBarrier();
        var add = 0u;
        if (lane >= reach) { add = sums[lane - reach]; }
        workgroupBarrier();
        sums[lane] += add;
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn large_scan_up(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let at = group.x * SORT_BLOCK + lane;
    var value = 0u;
    if (at < stage.count) { value = table(stage.source, at); }
    sums[lane] = value;
    local_scan(lane);
    if (lane == SORT_BLOCK - 1u) { put(stage.blocks, group.x, sums[lane]); }
}

@compute @workgroup_size(1)
fn large_scan_blocks() {
    var total = 0u;
    for (var block = 0u; block * SORT_BLOCK < stage.count; block += 1u) {
        let value = table(stage.blocks, block);
        put(stage.blocks, block, total);
        total += value;
    }
}

@compute @workgroup_size(256)
fn large_scan_down(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let at = group.x * SORT_BLOCK + lane;
    var value = 0u;
    if (at < stage.count) { value = table(stage.source, at); }
    sums[lane] = value;
    local_scan(lane);
    if (at < stage.count) { put(stage.source, at, table(stage.blocks, group.x) + sums[lane] - value); }
}

// One workgroup scans short lists, with each lane taking a run of words.
@compute @workgroup_size(256)
fn large_scan_short(@builtin(local_invocation_index) lane: u32) { scan_words(lane, stage.source, stage.count); }

fn scan_words(lane: u32, words: u32, count: u32) {
    let run = (count + SORT_BLOCK - 1u) / SORT_BLOCK;
    let first = min(lane * run, count);
    let end = min(first + run, count);
    var total = 0u;
    for (var at = first; at < end; at += 1u) { total += table(words, at); }
    sums[lane] = total;
    local_scan(lane);
    var sum = sums[lane] - total;
    for (var at = first; at < end; at += 1u) {
        let value = table(words, at);
        put(words, at, sum);
        sum += value;
    }
}

// --- Tree -------------------------------------------------------------------
// `source` is the finer level's first node and `count` its size; `shift` is
// one for the leaf level, whose boxes are read in sorted order.
@compute @workgroup_size(64)
fn large_refit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live() || id.x * TREE_ARITY >= stage.count) { return; }
    var bounds = empty_bounds();
    for (var i = id.x * TREE_ARITY; i < min(stage.count, (id.x + 1u) * TREE_ARITY); i += 1u) {
        if (stage.shift == 1u) { bounds = merge_bounds(bounds, bounds_at(stage.bounds, table(stage.source, i))); }
        else { bounds = merge_bounds(bounds, bounds_at(stage.nodes, stage.source + i)); }
    }
    put_bounds(stage.nodes, stage.output + id.x, bounds);
}

fn dynamic_collider(collider: ColliderRecord) -> bool {
    return collider.ids.x != ROBOT_STATIC_BODY && collider.ids.y < 5u &&
        bodies[collider.ids.x].linear_velocity_inv_mass.w > 0.0;
}

fn excluded_bodies(a: u32, b: u32) -> bool {
    let low = min(a, b);
    let high = max(a, b);
    for (var i = table(stage.exclusions, low); i < table(stage.exclusions, low + 1u); i += 1u) {
        if (table(stage.exclusions, params.body_count + 1u + i) == high) { return true; }
    }
    return false;
}

fn eligible(i: u32, j: u32, body: u32) -> bool {
    let other = robot_colliders[j + 1u];
    if (other.ids.x == body || other.ids.y > 4u) { return false; }
    // Two dynamic colliders pair once, under the lower index.
    if (j < i && dynamic_collider(other)) { return false; }
    let group = table(stage.filters, 3u * i + 2u);
    if (group != 0u && group == table(stage.filters, 3u * j + 2u)) {
        if (bitcast<i32>(group) < 0) { return false; }
    } else if ((table(stage.filters, 3u * i) & table(stage.filters, 3u * j + 1u)) == 0u ||
        (table(stage.filters, 3u * j) & table(stage.filters, 3u * i + 1u)) == 0u) {
        return false;
    }
    return other.ids.x == ROBOT_STATIC_BODY || !excluded_bodies(body, other.ids.x);
}

fn near_global(bounds: Bounds, collider: ColliderRecord) -> bool {
    let shape = robot_geometry(collider, robot_body(ROBOT_STATIC_BODY, false));
    let center = 0.5 * (bounds.low + bounds.high);
    let half = 0.5 * (bounds.high - bounds.low);
    if (collider.ids.y == 2u) {
        let normal = robot_plane_normal(shape);
        return dot(normal, center - shape.center) <= dot(abs(normal), half) + robot_soil_depth(collider);
    }
    let local = transpose(shape.orientation) * (center - shape.center);
    let reach = length(half);
    let size = vec2<f32>(collider.half_friction.x * (collider.half_friction.y - 1.0),
        collider.half_friction.z * (collider.center_radius.w - 1.0));
    return all(local.xz >= vec2<f32>(-reach)) && all(local.xz <= size + reach);
}

// What a lane counted, so that small worlds search once.
const FOUND: u32 = 24u;
var<private> found: array<array<u32, FOUND>, 2>;

struct Emitter { index: u32, count: u32, at: u32, writes: bool, old_start: u32, old_end: u32, }

fn emit(e: ptr<function, Emitter>, other: u32) {
    if ((*e).writes) {
        let slot = (*e).at + (*e).count;
        var history = NO_KEY;
        for (var old = (*e).old_start; old < (*e).old_end; old += 1u) {
            if (table(stage.accepted + ACCEPTED_HEADER + stage.colliders + 1u, old) == other) {
                history = old * MANIFOLD_LANES;
                break;
            }
        }
        put(stage.pair_partners, slot, other);
        put(stage.pair_history, slot, history);
        for (var point = 0u; point < MANIFOLD_LANES; point += 1u) {
            robot_contacts[slot * MANIFOLD_LANES + point].ids =
                vec4<u32>(min((*e).index, other), max((*e).index, other), 0u, 0u);
        }
    } else if ((*e).count < FOUND) {
        found[(*e).index / SORT_BLOCK][(*e).count] = other;
    }
    (*e).count += 1u;
}

fn find_globals(e: ptr<function, Emitter>, collider: ColliderRecord, bounds: Bounds) {
    for (var g = 0u; g < stage.global_count; g += 1u) {
        let j = table(stage.globals, g);
        if (eligible((*e).index, j, collider.ids.x) && near_global(bounds, robot_colliders[j + 1u])) { emit(e, j); }
    }
}

fn find_pairs(e: ptr<function, Emitter>) {
    let i = (*e).index;
    let collider = robot_colliders[i + 1u];
    if (!dynamic_collider(collider)) { return; }
    let body = collider.ids.x;
    let bounds = bounds_at(stage.bounds, i);
    find_globals(e, collider, bounds);
    // node_levels lists (first node, node count) from the root to level one.
    // Level zero below them is the sorted leaf list at `source`.
    let depth = stage.shift;
    var level = 0u;
    var node = 0u;
    loop {
        var descend = false;
        if (level == depth) {
            if (node < stage.colliders) {
                let j = table(stage.source, node);
                if (j != i && overlapping(bounds, bounds_at(stage.bounds, j)) && eligible(i, j, body)) { emit(e, j); }
            }
        } else if (node < table(stage.node_levels, 2u * level + 1u)) {
            descend = overlapping(bounds, bounds_at(stage.nodes, table(stage.node_levels, 2u * level) + node));
        }
        if (descend) {
            level += 1u;
            node *= TREE_ARITY;
            continue;
        }
        node += 1u;
        while (level > 0u && node % TREE_ARITY == 0u) {
            level -= 1u;
            node /= TREE_ARITY;
        }
        if (level == 0u) { break; }
    }
}

@compute @workgroup_size(64)
fn large_count_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x > stage.colliders) { return; }
    var e = Emitter(id.x, 0u, 0u, false, 0u, 0u);
    if (live() && id.x < stage.colliders) { find_pairs(&e); }
    put(stage.pair_offsets, id.x, e.count);
}

@compute @workgroup_size(1)
fn large_accept_pairs() { accept_pairs(); }
fn accept_pairs() {
    if (!live()) { return; }
    let needed = table(stage.pair_offsets, stage.colliders);
    robot_scratch.schedule.needed_pairs = max(robot_scratch.schedule.needed_pairs, needed);
    robot_scratch.schedule.pairs = needed;
    if (needed > stage.pair_capacity) {
        robot_scratch.schedule.pairs = 0u;
        atomicMax(&status.fault, 1u);
    }
}

@compute @workgroup_size(64)
fn large_write_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live() || id.x >= stage.colliders) { return; }
    var e = Emitter(id.x, 0u, 0u, true, 0u, 0u);
    if (start_pairs(&e)) { find_pairs(&e); }
}
// Whether a collider has any, after finding their places.
fn start_pairs(e: ptr<function, Emitter>) -> bool {
    let index = (*e).index;
    (*e).at = table(stage.pair_offsets, index);
    if (accepted_pair_count() != 0u) {
        (*e).old_start = table(stage.accepted + ACCEPTED_HEADER, index);
        (*e).old_end = table(stage.accepted + ACCEPTED_HEADER, index + 1u);
    }
    return (*e).at != table(stage.pair_offsets, index + 1u);
}

// The stages above in one workgroup, for small worlds. Every collider looks at
// all boxes, in the order in which the tree has them. Of the tree only the
// root is kept, which orders the next leaves.
const SMALL_COLLIDERS: u32 = 512u;
// Sort keys, and then the colliders in their order.
var<workgroup> leaf_words: array<u32, SMALL_COLLIDERS>;
var<workgroup> boxes: array<f32, 6u * SMALL_COLLIDERS>;
var<workgroup> running: bool;

fn box_at(index: u32) -> Bounds {
    let at = 6u * index;
    return Bounds(vec3<f32>(boxes[at], boxes[at + 1u], boxes[at + 2u]),
        vec3<f32>(boxes[at + 3u], boxes[at + 4u], boxes[at + 5u]));
}

fn find_small_pairs(e: ptr<function, Emitter>) {
    let i = (*e).index;
    let collider = robot_colliders[i + 1u];
    if (!dynamic_collider(collider)) { return; }
    let bounds = box_at(i);
    find_globals(e, collider, bounds);
    for (var leaf = 0u; leaf < stage.colliders; leaf += 1u) {
        let j = leaf_words[leaf];
        if (j != i && overlapping(bounds, box_at(j)) && eligible(i, j, collider.ids.x)) { emit(e, j); }
    }
}

@compute @workgroup_size(256)
fn large_small_broad(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) { running = live(); }
    if (!workgroupUniformLoad(&running)) { return; }
    for (var id = lane; id < params.body_count; id += SORT_BLOCK) { robot_scratch.targets[id] = candidates[id]; }
    for (var i = lane; i < stage.colliders; i += SORT_BLOCK) {
        place_leaf(i);
        leaf_words[i] = table(stage.source, i);
        for (var k = 0u; k < 6u; k += 1u) { boxes[6u * i + k] = bitcast<f32>(table(stage.bounds, 6u * i + k)); }
    }
    storageBarrier();
    workgroupBarrier();
    if (lane < 6u) {
        var corner = select(1.0e30, -1.0e30, lane >= 3u);
        for (var i = 0u; i < stage.colliders; i += 1u) {
            let value = boxes[6u * i + lane];
            corner = select(min(corner, value), max(corner, value), lane >= 3u);
        }
        put(stage.nodes, lane, bitcast<u32>(corner));
    }
    var ranks: array<u32, 2>;
    for (var i = lane; i < stage.colliders; i += SORT_BLOCK) {
        let key = leaf_words[i];
        var rank = 0u;
        for (var j = 0u; j < stage.colliders; j += 1u) {
            rank += u32(leaf_words[j] < key || (leaf_words[j] == key && j < i));
        }
        ranks[i / SORT_BLOCK] = rank;
    }
    workgroupBarrier();
    for (var i = lane; i < stage.colliders; i += SORT_BLOCK) { leaf_words[ranks[i / SORT_BLOCK]] = i; }
    workgroupBarrier();
    for (var i = lane; i <= stage.colliders; i += SORT_BLOCK) {
        var e = Emitter(i, 0u, 0u, false, 0u, 0u);
        if (i < stage.colliders) { find_small_pairs(&e); }
        put(stage.pair_offsets, i, e.count);
    }
    storageBarrier();
    workgroupBarrier();
    scan_words(lane, stage.pair_offsets, stage.colliders + 1u);
    storageBarrier();
    workgroupBarrier();
    if (lane == 0u) {
        accept_pairs();
        running = live();
    }
    if (!workgroupUniformLoad(&running)) { return; }
    for (var i = lane; i < stage.colliders; i += SORT_BLOCK) {
        var e = Emitter(i, 0u, 0u, true, 0u, 0u);
        if (!start_pairs(&e)) { continue; }
        let count = table(stage.pair_offsets, i + 1u) - e.at;
        if (count > FOUND) {
            find_small_pairs(&e);
            continue;
        }
        for (var k = 0u; k < count; k += 1u) { emit(&e, found[i / SORT_BLOCK][k]); }
    }
}

// --- Incidence ---------------------------------------------------------------
fn solved_body(id: u32) -> bool {
    return id != ROBOT_STATIC_BODY && bodies[id].linear_velocity_inv_mass.w > 0.0 &&
        bodies[id].angular_velocity.w != BODY_ASLEEP;
}
fn pair_body(pair: u32, side: u32) -> u32 {
    return robot_colliders[robot_contacts[pair * MANIFOLD_LANES].ids[side] + 1u].ids.x;
}

// One entry per pair and side, keyed by the body that it moves.
@compute @workgroup_size(64)
fn large_incidence(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= stage.count) { return; }
    let pair = id.x / 2u;
    var key = params.body_count;
    if (live() && pair < pair_count() && robot_contacts[pair * MANIFOLD_LANES].ids.z != 0u) {
        let body = pair_body(pair, id.x % 2u);
        if (solved_body(body)) { key = body; }
    }
    put(stage.source, id.x, key);
    put(stage.source + stage.count, id.x, id.x);
    // Small worlds clear the ranges here.
    if (stage.shift == 1u && id.x < 2u * params.body_count) { put(stage.body_ranges, id.x, 0u); }
}

@compute @workgroup_size(64)
fn large_clear_ranges(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 2u * params.body_count) { put(stage.body_ranges, id.x, 0u); }
}

@compute @workgroup_size(64)
fn large_body_ranges(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= stage.count) { return; }
    let key = table(stage.source, id.x);
    if (key >= params.body_count) { return; }
    if (id.x == 0u || table(stage.source, id.x - 1u) != key) { put(stage.body_ranges, 2u * key, id.x); }
    if (id.x + 1u == stage.count || table(stage.source, id.x + 1u) != key) { put(stage.body_ranges, 2u * key + 1u, id.x + 1u); }
}

// --- Coloring ----------------------------------------------------------------
fn color_priority(value: u32) -> u32 {
    var hash = value;
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7feb352du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846ca68bu;
    return hash ^ (hash >> 16u);
}
fn precedes(a: u32, b: u32) -> bool {
    let x = color_priority(a);
    let y = color_priority(b);
    return x > y || (x == y && a > b);
}

// Colors used around a body, and whether a preceding neighbor still waits.
// `own` restricts the search to neighbors that hold the same color.
struct Neighborhood { used: u32, blocked: bool, clash: bool, }
fn inspect_neighbor(n: ptr<function, Neighborhood>, colors: u32, body: u32, other: u32, own: u32) {
    if (!solved_body(other)) { return; }
    let color = table(colors, other);
    if (color < PARALLEL_COLORS) {
        (*n).used |= 1u << color;
        if (color == own && precedes(other, body)) { (*n).clash = true; }
    } else if (color == NO_COLOR && precedes(other, body)) {
        (*n).blocked = true;
    }
}
fn neighborhood(colors: u32, body: u32, own: u32) -> Neighborhood {
    var result: Neighborhood;
    for (var arc = robot_scratch.adjacency[body]; arc < robot_scratch.adjacency[body + 1u]; arc += 1u) {
        inspect_neighbor(&result, colors, body, robot_arc(arc).y, own);
    }
    for (var i = table(stage.body_ranges, 2u * body); i < table(stage.body_ranges, 2u * body + 1u); i += 1u) {
        let entry = table(stage.incidence, i);
        inspect_neighbor(&result, colors, body, pair_body(entry / 2u, 1u - entry % 2u), own);
    }
    return result;
}

// Start from the previous colors and release one side of every new clash.
@compute @workgroup_size(64)
fn large_color_start(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.body_count) { put(stage.output, id.x, first_color(id.x, stage.source)); }
}
fn first_color(id: u32, colors: u32) -> u32 {
    if (!live() || !solved_body(id)) { return NO_COLOR; }
    let color = table(colors, id);
    if (color >= PARALLEL_COLORS) { return NO_COLOR; }
    let around = neighborhood(colors, id, color);
    // Leave the high colors of a dense moment once a lower one is free.
    let crowded = color >= USUAL_COLORS && countTrailingZeros(~around.used) < color;
    if (around.clash || crowded) { return NO_COLOR; }
    return color;
}

@compute @workgroup_size(64)
fn large_color_round(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.body_count) { put(stage.output, id.x, next_color(id.x, stage.source)); }
}
fn next_color(id: u32, colors: u32) -> u32 {
    let color = table(colors, id);
    if (color == NO_COLOR && live() && solved_body(id)) {
        let around = neighborhood(colors, id, NO_COLOR);
        if (!around.blocked) { return min(countTrailingZeros(~around.used), SERIAL_COLOR); }
    }
    return color;
}

// Key the bodies by color. Unfinished ones join the serial class.
@compute @workgroup_size(64)
fn large_color_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.body_count) { return; }
    var color = table(stage.source, id.x);
    if (color == NO_COLOR && solved_body(id.x)) { color = SERIAL_COLOR; }
    put(stage.output, id.x, color);
    put(stage.output + stage.count, id.x, id.x);
}

// --- Rows of small worlds ------------------------------------------------------
// `rows` starts with the first row of every body in color order. The rows
// follow, each a point with its side.
// `active_points` holds a count and then every point once.
var<workgroup> row_shift: array<u32, SORT_BLOCK>;

fn active_points(pair: u32) -> u32 {
    var points = 0u;
    while (points < MANIFOLD_LANES && robot_contacts[pair * MANIFOLD_LANES + points].ids.z != 0u) { points += 1u; }
    return points;
}

// The rows of larger worlds: first where the rows of each body start, in body
// order, and then the rows. Entry counts come first, in the order of incidence.
fn incident_body(at: u32) -> u32 {
    if (!live() || at >= 2u * pair_count()) { return NO_KEY; }
    return table(stage.incidence - 2u * stage.pair_capacity, at);
}

@compute @workgroup_size(128)
fn large_count_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (incident_body(id.x) >= params.body_count) { return; }
    put(stage.row_scratch, id.x, active_points(table(stage.incidence, id.x) / 2u));
}

@compute @workgroup_size(64)
fn large_body_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x > params.body_count) { return; }
    var rows = 0u;
    if (live() && id.x < params.body_count) {
        let end = table(stage.body_ranges, 2u * id.x + 1u);
        for (var at = table(stage.body_ranges, 2u * id.x); at < end; at += 1u) { rows += table(stage.row_scratch, at); }
        atomicMax(&robot_scratch.schedule.most_rows, rows);
    }
    put(stage.rows, id.x, rows);
}

@compute @workgroup_size(128)
fn large_write_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let body = incident_body(id.x);
    if (body >= params.body_count) { return; }
    var row = stage.rows + params.body_count + 1u + table(stage.rows, body);
    for (var at = table(stage.body_ranges, 2u * body); at < id.x; at += 1u) { row += table(stage.row_scratch, at); }
    let entry = table(stage.incidence, id.x);
    let point = (entry / 2u) * MANIFOLD_LANES;
    for (var k = 0u; k < table(stage.row_scratch, id.x); k += 1u) { put(row, k, ((point + k) << 1u) | (entry % 2u)); }
}

// Color the bodies like the stages above, but only until every one has its
// color, and list the rows. `source` holds the colors, `output` is scratch and
// `count` bounds the rounds.
var<workgroup> class_keys: array<u32, SORT_BLOCK>;
var<workgroup> waiting: atomic<u32>;
var<workgroup> waits: u32;

@compute @workgroup_size(256)
fn large_small_graph(@builtin(local_invocation_index) lane: u32) {
    let present = lane < params.body_count;
    var color = NO_COLOR;
    var solved = false;
    if (present) {
        solved = solved_body(lane);
        color = first_color(lane, stage.source);
        put(stage.output, lane, color);
        if (solved && color == NO_COLOR) { atomicStore(&waiting, 1u); }
    }
    var now = stage.output;
    var after = stage.source;
    for (var round = 0u; round < stage.count; round += 1u) {
        storageBarrier();
        workgroupBarrier();
        if (lane == 0u) { waits = atomicExchange(&waiting, 0u); }
        if (workgroupUniformLoad(&waits) == 0u) { break; }
        if (present) {
            color = next_color(lane, now);
            put(after, lane, color);
            if (solved && color == NO_COLOR) { atomicStore(&waiting, 1u); }
        }
        let other = now;
        now = after;
        after = other;
    }
    class_keys[lane] = NO_KEY;
    if (present) {
        put(stage.source, lane, color);
        class_keys[lane] = select(color, SERIAL_COLOR, solved && color == NO_COLOR);
    }
    storageBarrier();
    workgroupBarrier();
    if (present) {
        var rank = 0u;
        for (var j = 0u; j < params.body_count; j += 1u) {
            rank += u32(class_keys[j] < class_keys[lane] || (class_keys[j] == class_keys[lane] && j < lane));
        }
        put(stage.color_order + 16u + params.body_count, rank, lane);
    }
    if (lane <= SERIAL_COLOR + 1u) {
        var start = 0u;
        for (var j = 0u; j < params.body_count; j += 1u) { start += u32(class_keys[j] < lane); }
        put(stage.color_order, lane, start);
    }
    if (lane == 0u && live()) {
        var colors = 0u;
        for (var j = 0u; j < params.body_count; j += 1u) {
            if (class_keys[j] <= SERIAL_COLOR) { colors = max(colors, class_keys[j] + 1u); }
        }
        robot_scratch.schedule.colors = colors;
    }
    storageBarrier();
    workgroupBarrier();
    list_rows(lane);
}

fn list_rows(lane: u32) {
    // An entry per pair and side, sorted by body, with the unused ones last.
    let entries = select(0u, 2u * pair_count(), live());
    let run = (entries + SORT_BLOCK - 1u) / SORT_BLOCK;
    let first = min(lane * run, entries);
    let end = min(first + run, entries);
    let keys = stage.incidence - 2u * stage.pair_capacity;
    var total = 0u;
    for (var at = first; at < end; at += 1u) {
        put(stage.row_scratch, at, total);
        if (table(keys, at) < params.body_count) { total += active_points(table(stage.incidence, at) / 2u); }
    }
    sums[lane] = total;
    local_scan(lane);
    let before = sums[lane] - total;
    for (var at = first; at < end; at += 1u) { put(stage.row_scratch, at, before + table(stage.row_scratch, at)); }
    if (lane == SORT_BLOCK - 1u) { put(stage.row_scratch, entries, sums[lane]); }
    storageBarrier();
    workgroupBarrier();

    var id = 0u;
    var start = 0u;
    var count = 0u;
    if (lane < params.body_count) {
        id = table(stage.color_order + 16u + params.body_count, lane);
        start = table(stage.row_scratch, table(stage.body_ranges, 2u * id));
        count = table(stage.row_scratch, table(stage.body_ranges, 2u * id + 1u)) - start;
    }
    sums[lane] = count;
    local_scan(lane);
    if (lane < params.body_count) {
        put(stage.rows, lane, sums[lane] - count);
        row_shift[id] = sums[lane] - count - start;
    }
    if (lane == SORT_BLOCK - 1u) { put(stage.rows, params.body_count, sums[lane]); }
    workgroupBarrier();

    let rows = stage.rows + params.body_count + 1u;
    for (var at = first; at < end; at += 1u) {
        let body = table(keys, at);
        if (body >= params.body_count) { break; }
        let entry = table(stage.incidence, at);
        let point = (entry / 2u) * MANIFOLD_LANES;
        let row = row_shift[body] + table(stage.row_scratch, at);
        for (var k = 0u; k < active_points(entry / 2u); k += 1u) {
            put(rows, row + k, ((point + k) << 1u) | (entry % 2u));
        }
    }

    total = 0u;
    for (var pair = first / 2u; pair < end / 2u; pair += 1u) { total += active_points(pair); }
    sums[lane] = total;
    local_scan(lane);
    var slot = 1u + sums[lane] - total;
    for (var pair = first / 2u; pair < end / 2u; pair += 1u) {
        for (var k = 0u; k < active_points(pair); k += 1u) {
            put(stage.active_points, slot, pair * MANIFOLD_LANES + k);
            slot += 1u;
        }
    }
    if (lane == SORT_BLOCK - 1u) { put(stage.active_points, 0u, sums[lane]); }
}
