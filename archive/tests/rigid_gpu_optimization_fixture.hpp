#pragma once

// Called by the native GPU optimization target after its Sokol/OpenGL context
// has been initialized. Readback is confined to these acceptance checks.
#include "physics_engine/compute/rigid_world.hpp"
#include "physics_engine/compute/constraint_schedule.hpp"
#include "rigid_benchmark_fixture.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fidgets::tests {
inline std::vector<physics::compute::Record> rigid_gpu_optimization_read(
    const physics::compute::Storage &storage) {
    std::vector<physics::compute::Record> values(storage.count());
    auto info = sg_gl_query_buffer_info(storage.buffer());
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    GLint previous = 0;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glBindBuffer(GL_COPY_READ_BUFFER, info.buf[info.active_slot]);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, GLsizeiptr(values.size() * sizeof(values[0])), values.data());
    glBindBuffer(GL_COPY_READ_BUFFER, previous);
    if (glGetError() != GL_NO_ERROR)
        throw std::runtime_error("rigid optimization GPU readback failed");
    return values;
}
inline void rigid_gpu_optimization_require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
inline bool rigid_gpu_optimization_same(const std::vector<physics::compute::Record> &a,
                                        const std::vector<physics::compute::Record> &b) {
    return a.size() == b.size() && (!a.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}
inline void rigid_gpu_optimization_write(const physics::compute::Storage &storage,
                                         const std::vector<physics::compute::Record> &values) {
    rigid_gpu_optimization_require(values.size() == storage.count(), "schedule test upload size");
    auto info = sg_gl_query_buffer_info(storage.buffer());
    glBindBuffer(GL_COPY_WRITE_BUFFER, info.buf[info.active_slot]);
    glBufferSubData(GL_COPY_WRITE_BUFFER, 0, GLsizeiptr(values.size() * sizeof(values[0])), values.data());
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    rigid_gpu_optimization_require(glGetError() == GL_NO_ERROR, "schedule test upload");
}
inline void rigid_gpu_optimization_schedule_tests() {
    using namespace physics::compute;
    std::vector<Record> vertices{{1, 17, 0, 0}, {1, 23, 0, 0}};
    std::vector<Record> edges{{0, 1, 7, 9}, {1, 0, 11, 13}};
    Record input{2, 1, 0, 0};
    Storage v, e, m;
    rigid_gpu_optimization_require(v.setup(2, "optimization-schedule-vertices", vertices.data()) &&
                                       e.setup(2, "optimization-schedule-edges", edges.data()) &&
                                       m.setup(1, "optimization-schedule-meta", &input),
                                   "schedule cache fixture setup");
    ConstraintSchedule schedule;
    rigid_gpu_optimization_require(schedule.setup({2, 2, 4, 8, true}, "optimization-schedule"),
                                   "schedule cache setup");
    const auto first=schedule.build(v, e, m);
    auto a0=rigid_gpu_optimization_read(first.adjacency),r0=rigid_gpu_optimization_read(first.ranges),c0=rigid_gpu_optimization_read(first.colors);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z!=0,"first schedule was a cache hit");
    rigid_gpu_optimization_write(m, {input});
    const auto stable = schedule.build(v, e, m);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z == 0,
                                   "stable schedule cache did not hit");
    const auto &stable_again=stable;
    rigid_gpu_optimization_require(rigid_gpu_optimization_same(a0, rigid_gpu_optimization_read(stable_again.adjacency)) &&
                                       rigid_gpu_optimization_same(r0, rigid_gpu_optimization_read(stable_again.ranges)) &&
                                       rigid_gpu_optimization_same(c0, rigid_gpu_optimization_read(stable_again.colors)),
                                   "stable schedule cache changed outputs");
    edges[0] = {1, 0, 7, 9}; rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(m, {input});
    schedule.build(v, e, m);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z != 0,
                                   "reordered indexed edge did not miss cache");
    vertices[1].x = 0; rigid_gpu_optimization_write(v, vertices); rigid_gpu_optimization_write(m, {input});
    schedule.build(v, e, m);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z != 0,
                                   "writable mask change did not miss cache");
    vertices[1].x = 1; input.y = 2; rigid_gpu_optimization_write(v, vertices); rigid_gpu_optimization_write(m, {input});
    schedule.build(v, e, m);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z != 0,
                                   "edge count change did not miss cache");
    input.y = 1; rigid_gpu_optimization_write(m, {input});
    const auto adjacency_first = schedule.build_adjacency(v, e, m);
    auto aa = rigid_gpu_optimization_read(adjacency_first.adjacency);
    rigid_gpu_optimization_write(m, {input});
    const auto adjacency_hit = schedule.build_adjacency(v, e, m);
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z == 0 &&
                                       rigid_gpu_optimization_same(aa, rigid_gpu_optimization_read(adjacency_hit.adjacency)),
                                   "adjacency-only cache hit changed arcs");
    for(bool color : {true,false}) {
        edges[0]={0,2,7,9};rigid_gpu_optimization_write(e,edges);
        for(int i=0;i<2;++i){rigid_gpu_optimization_write(m,{input});
            if(color)schedule.build(v,e,m);else schedule.build_adjacency(v,e,m);
            rigid_gpu_optimization_require((rigid_gpu_optimization_read(m)[0].z&4)!=0 &&
                rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z!=0,"invalid topology poisoned cache");}
        edges[0]={0,1,7,9};rigid_gpu_optimization_write(e,edges);rigid_gpu_optimization_write(m,{input});
        if(color)schedule.build(v,e,m);else schedule.build_adjacency(v,e,m);
        rigid_gpu_optimization_require(rigid_gpu_optimization_read(m)[0].z==0,"corrected topology remained invalid");
        rigid_gpu_optimization_write(m,{input});
        if(color)schedule.build(v,e,m);else schedule.build_adjacency(v,e,m);
        rigid_gpu_optimization_require(rigid_gpu_optimization_read(schedule.cache_diagnostics())[0].z==0,"corrected topology failed to cache");
    }
    std::puts("GPU schedule miss/hit, indexed mutations, mode switch and failed-build recovery passed");
}
// Exercises the resident incremental path against an uncached schedule over
// topology edits that move records and change connected components.
inline void rigid_gpu_optimization_incremental_schedule_parity() {
    using namespace physics::compute;
    constexpr unsigned n = 12, ec = 16;
    std::vector<Record> vertices(n, Record{0, 0, 0, 0});
    for (unsigned i : {0u, 1u, 2u, 3u, 6u, 7u, 8u, 9u}) vertices[i].x = 1;
    std::vector<Record> edges(ec, Record{UINT_MAX, UINT_MAX, 0, 0});
    edges[0] = {0, 1, 10, 0}; edges[1] = {1, 2, 11, 0};
    edges[2] = {6, 7, 12, 0}; edges[3] = {7, 8, 13, 0};
    edges[4] = {8, 9, 14, 0};
    // Body 10 supports both islands and remains fixed.
    edges[5] = {0, 10, 15, 0}; edges[6] = {6, 10, 16, 0};
    Record meta{n, 7, 0, 0};
    Storage v, e, m, vg, eg, mg;
    rigid_gpu_optimization_require(v.setup(n, "incremental-v", vertices.data()) &&
        e.setup(ec, "incremental-e", edges.data()) && m.setup(1, "incremental-m", &meta) &&
        vg.setup(n, "generic-v", vertices.data()) && eg.setup(ec, "generic-e", edges.data()) &&
        mg.setup(1, "generic-m", &meta), "incremental parity setup");
    ConstraintSchedule inc, generic;
    rigid_gpu_optimization_require(inc.setup({n, ec, 16, 32, true}, "incremental") &&
        generic.setup({n, ec, 16, 32, false}, "generic"), "incremental parity schedules");
    auto check = [&](const char *why, bool valid = true) {
        // Every build consumes/updates metadata; both implementations must see
        // the same original producer state rather than the previous output.
        rigid_gpu_optimization_write(m, {meta}); rigid_gpu_optimization_write(mg, {meta});
        auto a = inc.build(v, e, m); auto b = generic.build(vg, eg, mg);
        auto ma = rigid_gpu_optimization_read(m)[0], mb = rigid_gpu_optimization_read(mg)[0];
        rigid_gpu_optimization_require(std::memcmp(&ma, &mb, sizeof(Record)) == 0, why);
        rigid_gpu_optimization_require(rigid_gpu_optimization_same(
            rigid_gpu_optimization_read(inc.diagnostics()), rigid_gpu_optimization_read(generic.diagnostics())), why);
        if (!valid) {
            rigid_gpu_optimization_require(ma.z != 0u, why);
            return;
        }
        const auto live = [](const std::vector<Record> &x, unsigned count) {
            return std::vector<Record>(x.begin(), x.begin() + 2u * count);
        };
        rigid_gpu_optimization_require(rigid_gpu_optimization_same(
            live(rigid_gpu_optimization_read(a.adjacency), meta.y),
            live(rigid_gpu_optimization_read(b.adjacency), meta.y)), why);
        rigid_gpu_optimization_require(rigid_gpu_optimization_same(
            rigid_gpu_optimization_read(a.ranges), rigid_gpu_optimization_read(b.ranges)), why);
        rigid_gpu_optimization_require(rigid_gpu_optimization_same(
            rigid_gpu_optimization_read(a.colors), rigid_gpu_optimization_read(b.colors)), why);
    };
    check("initial incremental parity mismatch");
    edges[0].z++;
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("single-island edit changed schedule");
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(inc.cache_diagnostics())[0].w == 3,
                                   "fixed support joined independent writable components");
    // Reorder and move an edge record, then split/merge the two components.
    edges[0] = edges[4]; edges[4] = {0, 1, 10, 0};
    edges[7] = {2, 3, 15, 0}; meta.y = 8;
    vertices[7].x = 0;
    rigid_gpu_optimization_write(v, vertices); rigid_gpu_optimization_write(vg, vertices);
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("edited incremental parity mismatch");
    const auto probe = rigid_gpu_optimization_read(inc.cache_diagnostics())[0];
    rigid_gpu_optimization_require(probe.w > 0u && probe.w < n,
                                   "disconnected edit recolored the whole graph");
    // Explicit merge, then split again by removing the bridge.
    edges[8] = {3, 6, 16, 0}; meta.y = 9;
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("merged incremental parity mismatch");
    edges[8] = {UINT_MAX, UINT_MAX, 0, 0}; meta.y = 8;
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("split incremental parity mismatch");
    // Invalid endpoint must fail both paths; restoring it must recover/cache.
    edges[7].x = n + 1;
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("invalid incremental parity mismatch", false);
    rigid_gpu_optimization_require((rigid_gpu_optimization_read(m)[0].z & 4u) != 0,
                                   "invalid incremental topology not reported");
    edges[7] = {2, 3, 15, 0};
    rigid_gpu_optimization_write(e, edges); rigid_gpu_optimization_write(eg, edges);
    check("recovered incremental parity mismatch");
    std::puts("GPU incremental/generic schedule parity passed");
}
inline void rigid_gpu_optimization_rotational_joint_tests() {
    using namespace physics::compute;
    physics::SceneDescription scene;
    scene.world.gravity_z = 0;
    scene.world.iterations = 10;
    scene.world.max_step_halvings = 2;
    scene.world.timestep = 1.0 / 120.0;
    physics::BodyDesc a, b;
    a.position = {-.6f, 0, 0};
    b.position = {.6f, 0, 0};
    a.angular_velocity = {0.7f, 2.1f, -1.4f};
    b.angular_velocity = {-1.2f, 1.6f, .9f};
    a.filter.mask = b.filter.mask = 0; // No initial contacts: only the joint evolves.
    scene.bodies.push_back({"rotating-a", a});
    scene.bodies.push_back({"rotating-b", b});
    physics::SceneJoint joint;
    joint.a = 0;
    joint.b = 1;
    joint.anchor_a = {.6f, .23f, -.17f};
    joint.anchor_b = {-.6f, .23f, -.17f};
    joint.linear_stiffness = INFINITY;
    joint.angular_stiffness = 90.f;
    scene.constraints.emplace_back(joint);

    RigidWorldCapacity caps;
    caps.pairs = caps.contacts = 1;
    caps.colors = 4;
    caps.coloring_rounds = 16;
    RigidWorld baseline, cached;
    rigid_gpu_optimization_require(baseline.setup(scene, caps), "rotational joint baseline setup failed");
    caps.cache_step_derivatives = true;
    rigid_gpu_optimization_require(cached.setup(scene, caps), "rotational joint cached setup failed");
    for (unsigned step = 0; step < 20; ++step) {
        baseline.step();
        cached.step();
    }
    const auto bc = rigid_gpu_optimization_read(baseline.clock());
    const auto cc = rigid_gpu_optimization_read(cached.clock());
    rigid_gpu_optimization_require(bc[0].z == 0 && cc[0].z == 0 && bc[0].x == 20 && cc[0].x == 20,
                                   "rotational joint trial was not accepted");
    const auto bp = rigid_gpu_optimization_read(baseline.poses());
    const auto cp = rigid_gpu_optimization_read(cached.poses());
    const auto pose = [&](const std::vector<Record> &p, unsigned body) {
        avbd::float3 position;
        avbd::quat rotation;
        std::memcpy(&position, &p[body], sizeof(position));
        std::memcpy(&rotation, &p[baseline.body_capacity() + body], sizeof(rotation));
        return std::pair{position, rotation};
    };
    float max_position = 0, max_angle = 0;
    for (unsigned body = 0; body < 2; ++body) {
        const auto [p, q] = pose(bp, body);
        const auto [r, s] = pose(cp, body);
        max_position = std::max(max_position, avbd::length(p - r));
        const float dot = std::abs(q.x * s.x + q.y * s.y + q.z * s.z + q.w * s.w);
        max_angle = std::max(max_angle, 2.f * std::acos(std::min(1.f, dot)));
    }
    const auto anchor_residual = [&](const std::vector<Record> &p) {
        const auto [pa, qa] = pose(p, 0);
        const auto [pb, qb] = pose(p, 1);
        return avbd::length(pa + avbd::rotate(qa, joint.anchor_a) - pb - avbd::rotate(qb, joint.anchor_b));
    };
    const float baseline_residual = anchor_residual(bp), cached_residual = anchor_residual(cp);
    rigid_gpu_optimization_require(std::isfinite(max_position) && std::isfinite(max_angle) &&
                                       std::isfinite(baseline_residual) && std::isfinite(cached_residual) &&
                                       max_position < .01f && max_angle < .02f && baseline_residual < .003f &&
                                       cached_residual < .003f && cached_residual < baseline_residual + .002f,
                                   "cached rotational joint derivatives exceeded conservative pose/anchor bounds");
    std::printf("GPU cached rotational joint: position %.6g angle %.6g anchor %.6g/%.6g\n", max_position,
                max_angle, baseline_residual, cached_residual);
}
inline physics::SceneDescription rigid_gpu_optimization_mixed_scene() {
    physics::SceneDescription scene;
    scene.world.gravity_z = -1.5f;
    scene.world.iterations = 6;
    scene.world.max_step_halvings = 1;
    scene.world.timestep = 1.0 / 120.0;
    physics::BodyDesc support;
    support.motion = physics::Motion::kinematic;
    support.shape = physics::Shape::box;
    support.size = {8, 3, .4f};
    support.position = {0, 0, -.2f};
    support.velocity = {.04f, 0, 0};
    scene.bodies.push_back({"moving common support", support});
    auto body = [&](const char *name, avbd::float3 position) {
        physics::BodyDesc b;
        b.shape = physics::Shape::sphere;
        b.size = {.55f, .55f, .55f};
        b.position = position;
        b.friction = .5f;
        scene.bodies.push_back({name, b});
    };
    // Both chains rest on the moving support (real contacts), but their joint
    // topology differs and their dynamic bodies have no cross-chain edge.
    body("left base", {-1.2f, 0, .22f});
    body("left end", {-1.2f, 0, 1.05f});
    body("right base", {1.2f, 0, .22f});
    body("right middle", {1.2f, 0, 1.05f});
    body("right end", {1.2f, 0, 1.82f});
    const auto joint = [&](int a, int b, avbd::float3 aa, avbd::float3 bb) {
        physics::SceneJoint j;
        j.a = a;
        j.b = b;
        j.anchor_a = aa;
        j.anchor_b = bb;
        j.linear_stiffness = INFINITY;
        j.angular_stiffness = 30.f;
        scene.constraints.emplace_back(j);
    };
    joint(1, 2, {0, 0, .275f}, {0, 0, -.275f});
    joint(3, 4, {0, 0, .275f}, {0, 0, -.275f});
    joint(4, 5, {0, 0, .275f}, {0, 0, -.275f});
    return scene;
}
inline void rigid_gpu_optimization_require_equivalent(const physics::compute::RigidWorld &a,
                                                       const physics::compute::RigidWorld &b,
                                                       const char *label) {
    using namespace physics::compute;
    const auto ac = rigid_gpu_optimization_read(a.clock()), bc = rigid_gpu_optimization_read(b.clock());
    rigid_gpu_optimization_require(ac[0].z == 0 && bc[0].z == 0 && ac[0].x == bc[0].x,
                                   label);
    const auto ap = rigid_gpu_optimization_read(a.poses()), bp = rigid_gpu_optimization_read(b.poses());
    rigid_gpu_optimization_require(ap.size() == bp.size(), "optimization A/B pose allocation mismatch");
    for (unsigned i = 0; i < ap.size(); ++i) {
        float x[4], y[4];
        std::memcpy(x, &ap[i], sizeof(x));
        std::memcpy(y, &bp[i], sizeof(y));
        for (unsigned k = 0; k < 4; ++k)
            rigid_gpu_optimization_require(std::isfinite(x[k]) && std::isfinite(y[k]) &&
                                               std::abs(x[k] - y[k]) < 2e-4f,
                                           label);
    }
    rigid_gpu_optimization_require(
        rigid_gpu_optimization_same(rigid_gpu_optimization_read(a.joint_history()),
                                    rigid_gpu_optimization_read(b.joint_history())),
        "optimization A/B joint history mismatch");
    rigid_gpu_optimization_require(
        rigid_gpu_optimization_same(rigid_gpu_optimization_read(a.contact_history()),
                                    rigid_gpu_optimization_read(b.contact_history())),
        "optimization A/B contact history mismatch");
    const auto joints = rigid_gpu_optimization_read(a.joint_history());
    const auto contacts = rigid_gpu_optimization_read(a.contact_metadata());
    rigid_gpu_optimization_require(!joints.empty() && joints[0].x != 0 && !contacts.empty() && contacts[0].x != 0,
                                   "optimization A/B fixture did not exercise joint and contact histories");
}
inline void rigid_gpu_optimization_parallel_ab_tests() {
    using namespace physics::compute;
    const auto scene = rigid_gpu_optimization_mixed_scene();
    RigidWorldCapacity base;
    base.pairs = 64;
    base.contacts = 32;
    base.colors = 8;
    base.coloring_rounds = 32;
    base.fused_body_limit = 512;
    base.compact_active = true;
    base.parallel_islands = base.parallel_constraints = true;
    base.gpu_sleeping = false; // Keep every island awake while compacting it.
    for (bool indirect : {false, true}) {
        base.indirect_dispatch = indirect;
        RigidWorld combined, separate;
        auto separate_caps = base;
        separate_caps.parallel_constraints = false;
        separate_caps.reuse_iteration_pack = false;
        rigid_gpu_optimization_require(combined.setup(scene, base), "combined dual A/B setup failed");
        rigid_gpu_optimization_require(separate.setup(scene, separate_caps), "separate dual A/B setup failed");
        for (unsigned step = 0; step < 4; ++step) {
            combined.step();
            separate.step();
            rigid_gpu_optimization_require_equivalent(combined, separate,
                                                       "combined/separate dual accepted step mismatch");
        }
    }
    // The common kinematic support participates in contacts, while the two
    // dynamic joint chains retain different island sizes/topologies.
    RigidWorld islands, serial;
    auto serial_caps = base;
    serial_caps.indirect_dispatch = true;
    serial_caps.parallel_islands = false;
    rigid_gpu_optimization_require(islands.setup(scene, base), "parallel island A/B setup failed");
    rigid_gpu_optimization_require(serial.setup(scene, serial_caps), "serial island A/B setup failed");
    for (unsigned step = 0; step < 4; ++step) {
        islands.step();
        serial.step();
        rigid_gpu_optimization_require_equivalent(islands, serial,
                                                   "parallel/serial island accepted step mismatch");
    }
}
inline void rigid_gpu_optimization_fracture_refresh_ab_test() {
    using namespace physics::compute;
    // The first dual update breaks this angular joint.  The remaining solver
    // iterations must observe that mutable edge flag whether the fused pack is
    // refreshed or fully rebuilt.
    physics::SceneDescription scene;
    scene.world.gravity_z = 0;
    scene.world.timestep = 1.0 / 120.0;
    scene.world.iterations = 4;
    scene.world.max_step_halvings = 0;
    physics::BodyDesc a, b;
    a.position = {-1, 0, 0};
    b.position = {1, 0, 0};
    a.filter.mask = b.filter.mask = 0;
    b.rotation = {0, 0, .24740396f, .96891242f};
    scene.bodies.push_back({"fracture-a", a});
    scene.bodies.push_back({"fracture-b", b});
    physics::SceneJoint joint;
    joint.a = 0;
    joint.b = 1;
    joint.linear_stiffness = 0;
    joint.angular_stiffness = INFINITY;
    scene.constraints.emplace_back(joint);

    RigidWorldCapacity caps;
    caps.pairs = caps.contacts = 1;
    caps.colors = 4;
    caps.coloring_rounds = 16;
    caps.fused_body_limit = 512;
    RigidWorld refreshed, rebuilt;
    auto rebuilt_caps = caps;
    rebuilt_caps.reuse_iteration_pack = false;
    rigid_gpu_optimization_require(refreshed.setup(scene, caps) && rebuilt.setup(scene, rebuilt_caps),
                                   "fracture refresh A/B setup failed");
    const float fracture_limit = 1e-4f;
    std::uint32_t fracture_bits = 0;
    std::memcpy(&fracture_bits, &fracture_limit, sizeof(fracture_bits));
    for (RigidWorld *world : {&refreshed, &rebuilt}) {
        auto definitions = rigid_gpu_optimization_read(world->constraint_definitions());
        rigid_gpu_optimization_require(definitions.size() >= 3, "fracture definition allocation missing");
        definitions[2].y = fracture_bits;
        rigid_gpu_optimization_write(world->constraint_definitions(), definitions);
    }
    refreshed.step();
    rebuilt.step();
    const auto refreshed_clock = rigid_gpu_optimization_read(refreshed.clock());
    const auto rebuilt_clock = rigid_gpu_optimization_read(rebuilt.clock());
    rigid_gpu_optimization_require(refreshed_clock[0].x == 1 && rebuilt_clock[0].x == 1 &&
                                       refreshed_clock[0].z == 0 && rebuilt_clock[0].z == 0,
                                   "fracture refresh A/B interval was not accepted");
    const auto refreshed_history = rigid_gpu_optimization_read(refreshed.joint_history());
    const auto rebuilt_history = rigid_gpu_optimization_read(rebuilt.joint_history());
    rigid_gpu_optimization_require(refreshed_history[0].w == 1 && rebuilt_history[0].w == 1,
                                   "fracture did not persist into joint history");
    rigid_gpu_optimization_require(rigid_gpu_optimization_same(refreshed_history, rebuilt_history),
                                   "refreshed pack retained a fractured joint");
    const auto refreshed_poses = rigid_gpu_optimization_read(refreshed.poses());
    const auto rebuilt_poses = rigid_gpu_optimization_read(rebuilt.poses());
    for (unsigned i = 0; i < refreshed_poses.size(); ++i) {
        float a_values[4], b_values[4];
        std::memcpy(a_values, &refreshed_poses[i], sizeof(a_values));
        std::memcpy(b_values, &rebuilt_poses[i], sizeof(b_values));
        for (unsigned k = 0; k < 4; ++k)
            rigid_gpu_optimization_require(std::isfinite(a_values[k]) && std::isfinite(b_values[k]) &&
                                               std::abs(a_values[k] - b_values[k]) < 2e-4f,
                                           "fractured joint refresh changed fused trajectory");
    }
}
inline void run_rigid_gpu_pointer_partition_tests() {
    using namespace physics::compute;
    auto scene = rigid_benchmark::tower_grid(8, 0);
    scene.world.iterations = 4;
    scene.world.max_step_halvings = 0;
    RigidWorldCapacity tiles;
    tiles.pairs = tiles.contacts = 4096;
    tiles.colors = 64;
    tiles.coloring_rounds = 128;
    tiles.pointer = true;
    RigidWorldCapacity fallback = tiles;
    fallback.partition_contacts = false;
    RigidWorld partitioned, single;
    rigid_gpu_optimization_require(partitioned.setup(scene, tiles) && single.setup(scene, fallback),
                                   "pointer partition setup");
    const auto same = [&] {
        for (auto getter : {&RigidWorld::poses, &RigidWorld::velocities, &RigidWorld::clock,
                            &RigidWorld::contact_metadata, &RigidWorld::contact_history,
                            &RigidWorld::pointer_selection})
            rigid_gpu_optimization_require(rigid_gpu_optimization_same(
                rigid_gpu_optimization_read((partitioned.*getter)()),
                rigid_gpu_optimization_read((single.*getter)())), "pointer partition parity");
    };
    for (unsigned i = 0; i < 2; ++i) { partitioned.step(); single.step(); }
    same();
    physics::PointerRay ray{{-7, -7, 6}, {0, 0, -1}, 20};
    partitioned.begin_pointer(ray); single.begin_pointer(ray);
    partitioned.step(); single.step();
    const auto picked = rigid_gpu_optimization_read(partitioned.pointer_selection());
    if (picked[0].x != 1)
        throw std::runtime_error("pointer partition grab kind=" + std::to_string(picked[0].x) +
                                 " error=" + std::to_string(rigid_gpu_optimization_read(partitioned.clock())[0].z));
    same();
    ray.origin.x += .15f;
    partitioned.move_pointer(ray); single.move_pointer(ray);
    partitioned.step(); single.step();
    same();
    partitioned.release_pointer(); single.release_pointer();
    partitioned.step(); single.step();
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(partitioned.pointer_selection())[0].x == 0,
                                   "pointer partition release");
    same();
}
inline void run_rigid_gpu_short_tile_parity_test() {
    using namespace physics::compute;
    // Partitioning is only enabled for >256 bodies.  The ordered 8x8 tower
    // supplies many independent short stacks and dense contact neighborhoods.
    auto scene = rigid_benchmark::tower_grid(8, 0);
    scene.world.iterations = 1;
    scene.world.max_step_halvings = 0;
    // Add two fixed coincident supports beneath the first stack.  They raise
    // that bottom body above eight incident arcs while the neighboring ordered
    // stacks remain small eligible tiles; appended indices avoid cross-tile
    // writable adjacency.
    for (int i = 0; i < 2; ++i) {
        physics::BodyDesc support;
        support.motion = physics::Motion::fixed;
        support.size = {.85f, .85f, .2f};
        support.position = {-7.f, -7.f, -.1f};
        scene.bodies.push_back({"short-tile fixed support", support});
    }
    RigidWorldCapacity optimized;
    optimized.pairs = 1024;
    optimized.contacts = 2048;
    optimized.colors = 32;
    optimized.coloring_rounds = 64;
    optimized.fused_body_limit = 512;
    RigidWorldCapacity reference = optimized;
    reference.partition_contacts = false;
    RigidWorld short_tiles, generic;
    rigid_gpu_optimization_require(short_tiles.setup(scene, optimized) && generic.setup(scene, reference),
                                   "short-tile parity setup");
    for (unsigned i = 0; i < 4; ++i) { short_tiles.step(); generic.step(); }
    rigid_gpu_optimization_require(rigid_gpu_optimization_read(short_tiles.clock())[0].x == 4 &&
                                       rigid_gpu_optimization_read(generic.clock())[0].x == 4,
                                   "mixed short tiles failed to advance");
    const auto contacts = rigid_gpu_optimization_read(short_tiles.contact_metadata())[0].x;
    const auto history = rigid_gpu_optimization_read(short_tiles.contact_history());
    std::vector<unsigned> degree(scene.bodies.size());
    for (unsigned i = 0; i < contacts; ++i) {
        const auto owners = history[ContactCache::records_per_contact * i + 1];
        ++degree.at(owners.x);
        ++degree.at(owners.y);
    }
    // The first stack occupies slots 1..5 and the second 6..10. They share
    // only fixed supports, so neither stack can extend the other's range.
    rigid_gpu_optimization_require(degree[1] > 8 && degree[6] > 0 &&
                                       *std::max_element(degree.begin() + 6, degree.begin() + 11) <= 8,
                                   "expected both high-degree fallback and eligible short stacks");
    for (auto getter : {&RigidWorld::poses, &RigidWorld::velocities, &RigidWorld::clock,
                        &RigidWorld::contact_metadata, &RigidWorld::contact_history})
        rigid_gpu_optimization_require(rigid_gpu_optimization_same(
            rigid_gpu_optimization_read((short_tiles.*getter)()),
            rigid_gpu_optimization_read((generic.*getter)())), "short-tile parity mismatch");
    std::puts("GPU short-tile and high-degree fallback parity passed");
}
inline void run_rigid_gpu_iteration_group_tests(const physics::SceneDescription &scene,
                                                physics::compute::RigidWorldCapacity fused_caps) {
    using namespace physics::compute;
    // Exercise both separated towers and contact edges spanning nominal tile
    // boundaries. Swapping two bodies in the index stream keeps the geometry.
    auto reordered = scene;
    std::swap(reordered.bodies[2], reordered.bodies[reordered.bodies.size()-2]);
    reordered.world.max_step_halvings = 0;
    reordered.world.iterations = 7; // Exercises the final partial batch at both grouped widths.
    RigidWorldCapacity single_group_caps = fused_caps;
    single_group_caps.partition_contacts = false;
    for (unsigned width : {1u, 2u, 4u}) {
        auto tiled_caps = fused_caps;
        tiled_caps.iterations_per_dispatch = width;
        RigidWorld tiled, single_group;
        rigid_gpu_optimization_require(tiled.setup(reordered, tiled_caps) &&
                                       single_group.setup(reordered, single_group_caps),
                                       "contact partition A/B setup");
        for (int i = 0; i < 4; ++i) { tiled.step(); single_group.step(); }
        rigid_gpu_optimization_require(rigid_gpu_optimization_read(tiled.clock())[0].x == 4 &&
                                       rigid_gpu_optimization_read(tiled.contact_metadata())[0].x > 0,
                                       "partitioned tower did not advance with contacts");
        for (auto getter : {&RigidWorld::poses, &RigidWorld::velocities, &RigidWorld::clock,
                            &RigidWorld::contact_metadata, &RigidWorld::contact_history}) {
            rigid_gpu_optimization_require(rigid_gpu_optimization_same(
                rigid_gpu_optimization_read((tiled.*getter)()),
                rigid_gpu_optimization_read((single_group.*getter)())), "partitioned tower state differs");
        }
        // Displace a block into the floor and tighten only the primal trust
        // radius. Prediction still succeeds, so the color solver has to publish
        // its failure before any contact history can be committed.
        for (auto *world : {&tiled, &single_group}) {
            auto pose = rigid_gpu_optimization_read(world->poses());
            const float lower_z = .15f;
            std::memcpy(&pose[1].z, &lower_z, sizeof(lower_z));
            rigid_gpu_optimization_write(world->poses(), pose);
            const auto checkpoints = world->checkpoint_state();
            const auto primal = std::find_if(checkpoints.begin(), checkpoints.end(), [](const Storage *s) {
                return std::strcmp(s->label(), "physics-state-world-primal-settings") == 0;
            });
            rigid_gpu_optimization_require(primal != checkpoints.end(), "missing primal trust radius");
            auto settings = rigid_gpu_optimization_read(**primal);
            const float trust_radius = 1e-6f;
            std::memcpy(&settings[0].y, &trust_radius, sizeof(trust_radius));
            rigid_gpu_optimization_write(**primal, settings);
            const auto history = rigid_gpu_optimization_read(world->contact_history());
            world->step();
            const auto clock = rigid_gpu_optimization_read(world->clock())[0];
            rigid_gpu_optimization_require(clock.x == 4 && clock.z == 32768u && clock.w == 0 &&
                                           rigid_gpu_optimization_read(world->metadata())[0].y == 0,
                                           "color trust-radius failure did not reject the interval");
            rigid_gpu_optimization_require(rigid_gpu_optimization_same(pose, rigid_gpu_optimization_read(world->poses())) &&
                                           rigid_gpu_optimization_same(history, rigid_gpu_optimization_read(world->contact_history())),
                                           "color trust-radius failure changed committed state");
        }
    }
}
inline void run_rigid_gpu_optimization_tests() {
    using namespace physics::compute;
    rigid_gpu_optimization_schedule_tests();
    rigid_gpu_optimization_incremental_schedule_parity();
    rigid_gpu_optimization_rotational_joint_tests();
    rigid_gpu_optimization_parallel_ab_tests();
    rigid_gpu_optimization_fracture_refresh_ab_test();
    // Covers the advertised boundaries even when the scene fixture uses 321.
    rigid_gpu_optimization_require(RigidColor::supports(257, 1, 1, 1) &&
                                       RigidColor::supports(511, 1, 1, 1),
                                   "fused 512-body tier unavailable");
    for(unsigned bodies : {256u,510u}) {
        physics::SceneDescription boundary;boundary.world.gravity_z=0;boundary.world.iterations=2;
        boundary.world.max_step_halvings=0;
        for(unsigned i=0;i<bodies;++i){physics::BodyDesc b;b.position={float(i*3),0,2};
            b.filter.mask=0;boundary.bodies.push_back({"boundary",b});}
        RigidWorldCapacity c;c.pairs=c.contacts=1;c.colors=1;c.coloring_rounds=1;
        RigidWorld world;rigid_gpu_optimization_require(world.setup(boundary,c),"fused boundary setup");
        auto opaque=rigid_gpu_optimization_read(world.poses());opaque[0].w=0x42280000u;
        rigid_gpu_optimization_write(world.poses(),opaque);
        world.step();world.step();auto clock=rigid_gpu_optimization_read(world.clock());
        rigid_gpu_optimization_require(clock[0].x==2 && clock[0].z==0,"fused boundary rejected");
        rigid_gpu_optimization_require(rigid_gpu_optimization_read(world.poses())[0].w==opaque[0].w,"fused boundary changed opaque position lane");
    }
    auto scene = rigid_benchmark::tower_grid(8, 0); // floor + 320 dynamic bodies = 321
    scene.world.iterations = 4; scene.world.max_step_halvings=3;
    RigidWorldCapacity fused_caps;
    fused_caps.pairs = 4096; fused_caps.contacts = 4096; fused_caps.colors = 64;
    fused_caps.coloring_rounds = 128; fused_caps.fused_body_limit = 512;
    fused_caps.cache_topology = true;
    RigidWorld fused;
    rigid_gpu_optimization_require(fused.setup(scene, fused_caps), "fused 321-body world setup failed");
    run_rigid_gpu_iteration_group_tests(scene, fused_caps);
    run_rigid_gpu_pointer_partition_tests();
    run_rigid_gpu_short_tile_parity_test();
    RigidWorldCapacity fallback_caps = fused_caps;
    fallback_caps.fused_body_limit = 0;
    RigidWorld fallback;
    rigid_gpu_optimization_require(fallback.setup(scene, fallback_caps), "fallback 321-body world setup failed");
    for (unsigned step = 0; step < 3; ++step) { fused.step(); fallback.step(); if(rigid_gpu_optimization_read(fused.clock())[0].z)break; }
    auto fp = rigid_gpu_optimization_read(fused.poses()), pp = rigid_gpu_optimization_read(fallback.poses());
    auto fc = rigid_gpu_optimization_read(fused.clock()), pc = rigid_gpu_optimization_read(fallback.clock());
    if (!(fc[0].z == 0 && pc[0].z == 0 && fc[0].x == pc[0].x))
        throw std::runtime_error("fused/fallback acceptance mismatch fused=" + std::to_string(fc[0].x) +
                                 "/" + std::to_string(fc[0].z) + " fallback=" + std::to_string(pc[0].x) +
                                 "/" + std::to_string(pc[0].z));
    for (unsigned i = 0; i < fused.body_capacity() * 2; ++i) {
        float a[4], b[4]; std::memcpy(a, &fp[i], sizeof(a)); std::memcpy(b, &pp[i], sizeof(b));
        for (unsigned k = 0; k < 4; ++k)
            rigid_gpu_optimization_require(std::isfinite(a[k]) && std::isfinite(b[k]) && std::abs(a[k] - b[k]) < .03f,
                                           "fused/fallback pose divergence");
    }
    // The derivative cache is opt-in and must retain accepted, finite motion.
    RigidWorldCapacity derivative_caps = fused_caps;
    derivative_caps.cache_step_derivatives = true;
    RigidWorld derivative;
    rigid_gpu_optimization_require(derivative.setup(scene, derivative_caps), "derivative-cache world setup failed");
    for (unsigned step = 0; step < 3; ++step) derivative.step();
    auto dc = rigid_gpu_optimization_read(derivative.clock());
    auto dp = rigid_gpu_optimization_read(derivative.poses());
    rigid_gpu_optimization_require(dc[0].z == 0 && dc[0].x == 3, "cached derivative step rejected");
    for (const auto &r : dp) { float v[4]; std::memcpy(v, &r, sizeof(v)); for (float x : v) rigid_gpu_optimization_require(std::isfinite(x), "cached derivative non-finite pose"); }
}
} // namespace fidgets::tests
