#pragma once
#include "contacts_fixture.hpp"
#include "joints_fixture.hpp"
#include "physics_engine/compute/rigid_solve.hpp"
namespace fidgets::tests {
constexpr unsigned rigid_solve_case_count = 23;
struct RigidSolveCase {
    ContactsCase contacts;
    std::vector<Record> edges, definitions, history;
    Record joint_settings;
    unsigned joint_count = 0;
    bool appearing_contact = false;
};
inline RigidSolveCase rigid_solve_case(unsigned c, unsigned op) {
    RigidSolveCase f;
    f.appearing_contact = c == 20;
    auto &v = f.contacts;
    v = contacts_case(1, op);
    auto &b = v.bodies;
    auto &g = v.graph;
    b.count = c == 0 ? 0 : c == 4 ? 135 : c == 21 ? 255 : c == 22 ? 258 : 3;
    // Exercise the fused capacity limit (including an inactive lane) and fallback.
    b.capacity = c == 21 ? 256 : std::max(1u, b.count);
    b.pose.assign(2 * b.capacity, {});
    b.velocity.assign(3 * b.capacity, {});
    b.properties.assign(b.capacity, pack({1, .1f, .1f, .1f}));
    g.count = b.count;
    // Case 4 is a valid triangle whose three occupied colors exactly fill
    // this budget. It exercises final-color scratch publication.
    g.config = {b.capacity, 1, c == 10 ? 2u : c == 4 ? 3u : 4u, 64};
    g.vertices.assign(b.capacity, {});
    g.edges.clear();
    v.cache.clear();
    v.iterations = op == 0 ? 1 : op == 1 ? 8 : 32;
    v.steps = c == 9 ? (op == 0 ? 1 : op == 1 ? 4 : 32) : 1;
    if (c == 20)
        v.steps = 2;
    for (unsigned i = 0; i < b.count; ++i) {
        b.pose[i] = pack({float(i / 3) * 3 + (i % 3 == 2 ? 1.f : 0.f), 0, i % 3 == 0 ? 0.f : .98f, 0});
        b.pose[i].w = 0x12345678u ^ i;
        b.pose[b.capacity + i] = pack({0, 0, 0, 1});
        b.velocity[i].w = 1;
        g.vertices[i].x = 1;
    }
    auto joint = [&](unsigned a, unsigned d, avbd::float3 anchor) {
        f.edges.push_back({a, d, 1, 0});
        f.definitions.push_back(
            pack({anchor.x, anchor.y, anchor.z, c == 8 ? std::numeric_limits<float>::infinity() : 200.f}));
        f.definitions.push_back(pack({-anchor.x, -anchor.y, -anchor.z, 0}));
        f.definitions.push_back(pack({1, std::numeric_limits<float>::infinity(), 0, 0}));
    };
    for (unsigned i = 0; i < b.count; i += 3) {
        if (c != 1 && c != 18) {
            joint(i + 1, i + 2, {.5f, 0, 0});
            joint(i, i + 2, {.5f, 0, .49f});
        }
        if (c != 2 && c != 18) {
            g.edges.push_back({i, i + 1, 1, 1});
            auto at = v.cache.size();
            v.cache.resize(at + 11);
            v.cache[at] = {i, i + 1, 1, 1};
            v.cache[at + 1] = {i, i + 1, 1, 1};
            v.cache[at + 2] = cache_pack({0, 0, .5f}, 1);
            v.cache[at + 3] = cache_pack({0, 0, -.5f}, 1);
            v.cache[at + 4] = cache_pack({0, 0, .5f});
            v.cache[at + 5] = cache_pack({0, 0, -.5f});
            v.cache[at + 6] = cache_pack({0, 0, -1});
            v.cache[at + 7] = cache_pack({0, -1, 0});
            v.cache[at + 10] = pack({.5f, .01f, 0, 0});
        }
    }
    f.joint_count = f.edges.size();
    f.edges.resize(std::max(1u, f.joint_count));
    f.definitions.resize(3 * f.edges.size());
    f.history.resize(5 * f.edges.size());
    g.edge_count = g.edges.size();
    g.config.edge_capacity = std::max(1u, g.edge_count);
    g.edges.resize(g.config.edge_capacity);
    v.cache.resize(11 * g.config.edge_capacity);
    f.joint_settings = pack({.95f, 1e6f, 1e6f, .99f});
    v.settings = pack({.95f, 1e6f, .99f, 1e-5f});
    b.settings[0] = pack({.01f, 0, 0, 0});
    b.settings[1] = pack({.5f, 1e-7f, 100, 100});
    b.primal_step = pack({.01f, 2, .5f, 1e-5f});
    if (c == 3 || c == 6 || c == 7 || c == 9) {
        b.properties[0].x = 0;
        g.vertices[0].x = 0;
        b.velocity[0].w = c == 6 ? 2 : 0;
        b.settings[0].w = pack({-1, 0, 0, 0}).x;
    }
    if (c == 5)
        b.properties[2] = pack({10, .4f, .8f, 1.6f});
    if (c == 6)
        b.velocity[0].x = pack({.2f, 0, 0, 0}).x;
    if (c == 7)
        b.velocity[1].x = pack({.3f, 0, 0, 0}).x;
    if (c == 11)
        f.edges[0].z = 0;
    if (c == 12)
        v.cache[6].z = pack({-2, 0, 0, 0}).x;
    if (c == 13)
        b.settings[1].z = pack({1e-6f, 0, 0, 0}).x;
    if (c == 17)
        b.properties[2].x = pack({-1, 0, 0, 0}).x;
    if (c == 19)
        b.primal_step.x = pack({.02f, 0, 0, 0}).x;
    v.error = c == 10                         ? 262144
              : c == 11                       ? 4
              : c == 12 || c == 17 || c == 19 ? 8192
              : c == 13                       ? 32768
              : c == 14 || c == 15            ? 1
              : c == 16                       ? 1048576
                                              : 0;
    return f;
}
struct RigidSolveReference {
    std::vector<Record> pose, velocity, cache, history;
};
inline RigidSolveReference rigid_solve_reference(const RigidSolveCase &input) {
    const auto &f = input.contacts;
    const auto &b = f.bodies;
    RigidSolveReference out{b.pose, b.velocity, f.cache, input.history};
    if (f.error)
        return out;
    avbd::Solver solver;
    auto s = unpack(f.settings);
    solver.alpha = s[0];
    solver.betaLin = s[1];
    solver.betaAng = unpack(input.joint_settings)[2];
    solver.gamma = s[2];
    solver.dt = unpack(b.settings[0])[0];
    solver.gravity = unpack(b.settings[0])[3];
    std::vector<avbd::Rigid *> bodies;
    std::vector<ContactReferenceForce *> forces;
    for (unsigned i = 0; i < b.count; ++i) {
        auto p = unpack(b.pose[i]), q = unpack(b.pose[b.capacity + i]), m = unpack(b.properties[i]);
        auto *r = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {p[0], p[1], p[2]});
        r->positionAng = {q[0], q[1], q[2], q[3]};
        r->mass = m[0];
        r->moment = {m[1], m[2], m[3]};
        r->radius = 0;
        r->velocityLin = cache_vec(b.velocity[i]);
        r->velocityAng = cache_vec(b.velocity[b.capacity + i]);
        r->prevVelocityLin = cache_vec(b.velocity[2 * b.capacity + i]);
        bodies.push_back(r);
    }
    std::vector<ReferenceJoint *> joints;
    for (unsigned i = 0; i < input.joint_count; ++i) {
        auto e = input.edges[i];
        auto a = unpack(input.definitions[3 * i]), d = unpack(input.definitions[3 * i + 1]),
             m = unpack(input.definitions[3 * i + 2]);
        auto *j = new ReferenceJoint(&solver, bodies[e.x], bodies[e.y], {a[0], a[1], a[2]},
                                     {d[0], d[1], d[2]}, a[3], d[3], m[1]);
        j->torqueArm = m[0];
        joints.push_back(j);
    }
    physics::AvbdStages stage(solver);
    for (unsigned frame = 0; frame < f.steps; ++frame) {
        if (frame == (input.appearing_contact ? 1u : 0u))
            for (unsigned i = 0; i < f.graph.edge_count; ++i) {
                auto e = f.cache[11 * i + 1];
                forces.push_back(new ContactReferenceForce(&solver, bodies[e.x], bodies[e.y],
                                                           &f.cache[11 * i], s[3], f.sphere_floor));
            }
        auto graph = f.graph;
        graph.edges.assign(input.edges.begin(), input.edges.begin() + input.joint_count);
        if (!input.appearing_contact || frame > 0)
            graph.edges.insert(graph.edges.end(), f.graph.edges.begin(),
                               f.graph.edges.begin() + f.graph.edge_count);
        graph.edge_count = graph.edges.size();
        graph.config.edge_capacity = std::max(1u, graph.edge_count);
        graph.edges.resize(graph.config.edge_capacity);
        auto schedule = schedule_reference(graph);
        std::vector<unsigned> order(b.count);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](auto a, auto bb) { return schedule.colors[a].x < schedule.colors[bb].x; });
        solver.bodies = order.empty() ? nullptr : bodies[order[0]];
        for (unsigned i = 0; i < order.size(); ++i)
            bodies[order[i]]->next = i + 1 < order.size() ? bodies[order[i + 1]] : nullptr;

        stage.begin();
        for (unsigned i = 0; i < b.count; ++i)
            if (b.velocity[i].w == 2) {
                bodies[i]->positionLin = bodies[i]->inertialLin;
                bodies[i]->positionAng = bodies[i]->inertialAng;
            }
        for (unsigned iteration = 0; iteration < f.iterations; ++iteration) {
            stage.primal();
            stage.dual();
        }
        stage.finish();
    }
    for (unsigned i = 0; i < b.count; ++i) {
        auto *r = bodies[i];
        if (b.velocity[i].w == 0)
            continue;
        out.pose[i] = cache_pack(r->positionLin, b.pose[i].w);
        auto q = r->positionAng;
        out.pose[b.capacity + i] = pack({q.x, q.y, q.z, q.w});
        if (b.velocity[i].w == 1) {
            out.velocity[i] = cache_pack(r->velocityLin, b.velocity[i].w);
            out.velocity[b.capacity + i] = cache_pack(r->velocityAng, b.velocity[b.capacity + i].w);
            out.velocity[2 * b.capacity + i] =
                cache_pack(r->prevVelocityLin, b.velocity[2 * b.capacity + i].w);
        }
    }
    for (unsigned i = 0; i < forces.size(); ++i) {
        auto &c = forces[i]->contacts[0];
        out.cache[11 * i + 7].w = c.stick ? 1 : 0;
        out.cache[11 * i + 8] = cache_pack(c.lambda);
        out.cache[11 * i + 9] = cache_pack(c.penalty);
    }
    for (unsigned i = 0; i < joints.size(); ++i) {
        auto *j = joints[i];
        auto e = input.edges[i];
        out.history[5 * i] = {e.z, e.x, e.y, j->broken ? 1u : 0u};
        avbd::float3 values[] = {j->lambdaLin, j->lambdaAng, j->penaltyLin, j->penaltyAng};
        for (unsigned k = 0; k < 4; ++k)
            out.history[5 * i + 1 + k] = cache_pack(values[k]);
    }
    return out;
}
} // namespace fidgets::tests
