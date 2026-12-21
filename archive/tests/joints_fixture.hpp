#pragma once
#include "physics_engine/compute/rigid_joints.hpp"
#include "rigid_integration_fixture.hpp"
#include "schedule_fixture.hpp"
#include <limits>
namespace fidgets::tests {
constexpr unsigned joints_case_count = 41;
struct JointsCase {
    IntegrationCase bodies;
    ScheduleCase graph;
    std::vector<Record> definitions, history;
    Record settings;
    unsigned error = 0, iterations = 16, steps = 1;
};
inline JointsCase joints_case(unsigned c, unsigned op) {
    JointsCase f;
    auto &b = f.bodies;
    auto &s = f.graph;
    b = integration_case(1, 0);
    b.count = c == 0 ? 0 : (c == 6 ? 17 : (c == 7 || c == 23) ? 130 : c == 8 ? 130 : c == 9 ? 33 : 2);
    b.capacity = std::max(1u, b.count);
    b.pose.assign(2 * b.capacity, {});
    b.velocity.assign(3 * b.capacity, {});
    b.properties.assign(b.capacity, pack({1, 1, 1, 1}));
    s.count = b.count;
    s.config = {b.capacity, 1, 4, 64};
    s.vertices.resize(b.capacity);
    s.edges.clear();
    auto edge = [&](unsigned a, unsigned d) { s.edges.push_back({a, d, c == 11 ? 2u : 1u, 0}); };
    if (c == 8) {
        for (unsigned i = 0; i < b.count; i += 2)
            edge(i, i + 1);
    } else if (c == 9) {
        for (unsigned i = 1; i < b.count; ++i)
            edge(0, i);
    } else
        for (unsigned i = 1; i < b.count; ++i)
            edge(i - 1, i);
    s.edge_count = unsigned(s.edges.size());
    s.config.edge_capacity = std::max(1u, s.edge_count);
    s.edges.resize(s.config.edge_capacity);
    const bool fixed =
        c == 2 || c == 4 || c == 5 || c == 6 || c == 7 || c == 9 || c == 21 || c == 22 || c == 23;
    for (unsigned i = 0; i < b.count; ++i) {
        b.pose[i] = pack({float(i), 0, 0, 0});
        b.pose[i].w = 0x12345678u ^ i;
        b.pose[b.capacity + i] = pack({0, 0, 0, 1});
        b.velocity[i].w = 1;
        s.vertices[i] = {1, 0, 0, 0};
        if ((fixed && i == 0) || c == 22) {
            b.properties[i].x = 0;
            b.velocity[i].w = 0;
            s.vertices[i].x = 0;
        }
        if (c == 9 && i > 0) {
            const float angle = float(i - 1) * 6.28318530718f / 32;
            b.pose[i] = pack({std::cos(angle), std::sin(angle), 0, 0});
        }
    }
    if (c == 1 || c == 11 || c == 13 || c == 25)
        b.pose[1].x = pack({1.2f, 0, 0, 0}).x;
    if (c == 8)
        for (unsigned i = 1; i < b.count; i += 2)
            b.pose[i].x = pack({float(i) + .1f, 0, 0, 0}).x;
    if (c == 3 || c == 4 || c == 14) {
        auto q = avbd::quat{0, 0, 0, 1} + avbd::float3{0, 0, .2f};
        b.pose[b.capacity + 1] = pack({q.x, q.y, q.z, q.w});
    }
    if (c == 25)
        b.pose[b.capacity + 1] = pack({0, 0, 0, -1});
    const float inf = std::numeric_limits<float>::infinity();
    const float linear = c == 3 || c == 14 || c == 10                         ? 0
                         : (c == 1 || c == 5 || c == 8 || c == 11 || c == 13) ? 200
                                                                              : inf;
    const float angular = c == 3 ? 100 : (c == 4 || c == 14 || c == 25) ? inf : 0;
    f.definitions.resize(3 * s.config.edge_capacity);
    f.history.resize(5 * s.config.edge_capacity);
    for (unsigned i = 0; i < s.edge_count; ++i) {
        f.definitions[3 * i] = pack({.5f, 0, 0, linear});
        f.definitions[3 * i + 1] = pack({-.5f, 0, 0, angular});
        f.definitions[3 * i + 2] = pack({1, c == 14 ? .001f : inf, 0, 0});
        if (c == 9) {
            auto p = unpack(b.pose[s.edges[i].y]);
            f.definitions[3 * i] = pack({0, 0, 0, linear});
            f.definitions[3 * i + 1] = pack({-p[0], -p[1], 0, angular});
        }
        if (c == 3 || c == 14) {
            f.definitions[3 * i] = pack({0, 0, 0, linear});
            f.definitions[3 * i + 1] = pack({0, 0, 0, angular});
        }
    }
    if (c == 11) {
        f.history[0] = {1, 0, 1, 1};
        for (unsigned i = 1; i < 5; ++i)
            f.history[i] = {0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0};
    }
    if (c == 12) {
        f.history[0] = {1, 0, 1, 0};
        f.history[1] = pack({.2f, 0, 0, 0});
        f.history[3] = pack({10000, 10000, 10000, 0});
    }
    if (c == 13)
        f.history[0] = {1, 0, 1, 1};
    f.settings = pack({.95f, 1e6f, 1e6f, .99f});
    b.settings[0] = pack({.01f, 0, 0, (fixed && c != 22 && c != 23) ? -1.0f : 0});
    b.settings[1] = pack({.5f, 1e-7f, 100, 100});
    b.primal_step = pack({.01f, 2, .5f, 1e-5f});
    if (c == 15)
        f.definitions[0].x = 0x7fc00000u;
    if (c == 16)
        s.edges[0].z = 0;
    if (c == 17)
        f.settings.x = 0x7fc00000u;
    if (c == 19)
        f.definitions[0].w = pack({-1, 0, 0, 0}).x;
    if (c == 20) {
        f.history[0] = {1, 0, 1, 0};
        f.history[1].x = 0x7fc00000u;
    }
    if (c == 21)
        b.settings[1].z = pack({1e-5f, 0, 0, 0}).x;
    if (c == 22)
        for (auto &p : b.properties)
            p.y = p.z = p.w = 0x7fc00000u;
    if (c == 23)
        f.definitions[3 * (s.edge_count - 1)].x = 0x7fc00000u;
    if (c == 24)
        s.vertices[b.count - 1].x = 0;
    f.error = c == 16 || c == 24                                      ? 4
              : c == 18                                               ? 1048576
              : c == 21                                               ? 32768
              : (c == 15 || c == 17 || c == 19 || c == 20 || c == 23) ? 8192
                                                                      : 0;
    f.steps = op == 0 ? 1 : op == 1 ? 2 : c == 5 ? 32 : c == 6 ? 16 : (c == 7 || c == 8 || c == 23) ? 3 : 8;
    if (c >= 26) {
        // Reuse the mixed graph/CPU reference path, with the retained Spring
        // implementation as the numerical oracle (including its zero-length rule).
        if (c == 37) {
            f = joints_case(6, op); // Fixed support, a hard joint and spring chain.
            f.steps = op == 0 ? 1 : op == 1 ? 2 : 8;
        }
        for (unsigned i = c == 37 ? 1 : 0; i < f.graph.edge_count; ++i) {
            f.definitions[3 * i] = pack({0, 0, 0, 200});
            f.definitions[3 * i + 1] = pack({0, 0, 0, .6f});
            f.definitions[3 * i + 2] = {0, 0, 1, 0};
        }
        if (c == 27) {
            b.properties[0].x = 0;
            b.velocity[0].w = 0;
            s.vertices[0].x = 0;
        }
        if (c == 28) {
            f.definitions[0] = pack({0, .25f, .1f, 200});
            f.definitions[1] = pack({.1f, -.2f, 0, .6f});
            const auto q = avbd::quat{0,0,0,1} + avbd::float3{.1f,.2f,.3f};
            b.pose[b.capacity + 1] = pack({q.x,q.y,q.z,q.w});
        }
        if (c == 29) f.definitions[1].w = pack({1.4f,0,0,0}).x;
        if (c == 30) f.definitions[1].w = 0;
        if (c == 31) b.pose[1].x = 0;
        if (c == 32) f.definitions[0].w = 0;
        if (c == 33) f.definitions[0].w = pack({-1,0,0,0}).x;
        if (c == 34) f.definitions[1].w = pack({-1,0,0,0}).x;
        if (c == 35) f.definitions[0].w = 0x7f800000u;
        if (c == 36) b.settings[1].z = pack({1e-5f,0,0,0}).x;
        if (c == 38) {
            f.history[0] = {1,0,1,1};
            for (unsigned i=1;i<5;++i) f.history[i] = {0x7fc00000u,0x7fc00000u,0x7fc00000u,0};
        }
        if (c == 39) f.definitions[2].z = 4;
        if (c == 40) f.definitions[1].w = 0x7fc00000u;
        f.error = c == 36 ? 32768 : (c >= 33 && c <= 35) || c >= 39 ? 8192 : 0;
    }
    return f;
}
struct ReferenceJoint : avbd::Joint {
    using avbd::Joint::Joint;
    bool initialize() override { return broken ? true : Joint::initialize(); }
};
struct JointsReference {
    std::vector<Record> pose, velocity, history;
};
inline JointsReference joints_reference(const JointsCase &f) {
    auto &b = f.bodies;
    JointsReference out{b.pose, b.velocity, f.history};
    if (f.error)
        return out;
    auto schedule = schedule_reference(f.graph);
    avbd::Solver solver;
    auto settings = unpack(f.settings);
    solver.alpha = settings[0];
    solver.betaLin = settings[1];
    solver.betaAng = settings[2];
    solver.gamma = settings[3];
    solver.dt = unpack(b.settings[0])[0];
    solver.gravity = unpack(b.settings[0])[3];
    std::vector<avbd::Rigid *> bodies;
    std::vector<avbd::Force *> joints;
    for (unsigned i = 0; i < b.count; ++i) {
        auto p = unpack(b.pose[i]), q = unpack(b.pose[b.capacity + i]), m = unpack(b.properties[i]);
        auto *r = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {p[0], p[1], p[2]});
        r->mass = m[0];
        r->moment = {m[1], m[2], m[3]};
        r->positionAng = {q[0], q[1], q[2], q[3]};
        r->radius = 0;
        bodies.push_back(r);
    }
    for (unsigned i = 0; i < f.graph.edge_count; ++i) {
        auto edge = f.graph.edges[i];
        auto a = unpack(f.definitions[3 * i]), bb = unpack(f.definitions[3 * i + 1]),
             m = unpack(f.definitions[3 * i + 2]);
        if (f.definitions[3 * i + 2].z == 1) {
            joints.push_back(new avbd::Spring(&solver, bodies[edge.x], bodies[edge.y],
                {a[0],a[1],a[2]}, {bb[0],bb[1],bb[2]}, a[3], bb[3]));
            continue;
        }
        auto *j = new ReferenceJoint(&solver, bodies[edge.x], bodies[edge.y], {a[0], a[1], a[2]},
                                     {bb[0], bb[1], bb[2]}, a[3], bb[3], m[1]);
        j->torqueArm = m[0];
        auto key = f.history[5 * i];
        if (key.x == edge.z && key.y == edge.x && key.z == edge.y) {
            j->broken = key.w != 0;
            auto l = unpack(f.history[5 * i + 1]), a0 = unpack(f.history[5 * i + 2]),
                 pl = unpack(f.history[5 * i + 3]), pa = unpack(f.history[5 * i + 4]);
            j->lambdaLin = {l[0], l[1], l[2]};
            j->lambdaAng = {a0[0], a0[1], a0[2]};
            j->penaltyLin = {pl[0], pl[1], pl[2]};
            j->penaltyAng = {pa[0], pa[1], pa[2]};
        }
        joints.push_back(j);
    }
    std::vector<unsigned> order(b.count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto bb) { return schedule.colors[a].x < schedule.colors[bb].x; });
    solver.bodies = order.empty() ? nullptr : bodies[order[0]];
    for (unsigned i = 0; i < order.size(); ++i)
        bodies[order[i]]->next = i + 1 < order.size() ? bodies[order[i + 1]] : nullptr;
    physics::AvbdStages stage(solver);
    for (unsigned frame = 0; frame < f.steps; ++frame) {
        stage.begin();
        for (unsigned k = 0; k < f.iterations; ++k) {
            stage.primal();
            stage.dual();
        }
        stage.finish();
    }
    for (unsigned i = 0; i < b.count; ++i) {
        auto *r = bodies[i];
        auto p = r->positionLin;
        auto q = r->positionAng;
        out.pose[i] = pack({p.x, p.y, p.z, 0});
        out.pose[i].w = b.pose[i].w;
        out.pose[b.capacity + i] = pack({q.x, q.y, q.z, q.w});
        auto v = r->velocityLin, w = r->velocityAng, prev = r->prevVelocityLin;
        out.velocity[i] = pack({v.x, v.y, v.z, 0});
        out.velocity[i].w = b.velocity[i].w;
        out.velocity[b.capacity + i] = pack({w.x, w.y, w.z, 0});
        out.velocity[b.capacity + i].w = b.velocity[b.capacity + i].w;
        out.velocity[2 * b.capacity + i] = pack({prev.x, prev.y, prev.z, 0});
        out.velocity[2 * b.capacity + i].w = b.velocity[2 * b.capacity + i].w;
    }
    for (unsigned i = 0; i < joints.size(); ++i) {
        auto e = f.graph.edges[i];
        if (f.definitions[3 * i + 2].z == 1) {
            out.history[5 * i] = {e.z,e.x,e.y,0};
            for (unsigned k=1;k<5;++k) out.history[5*i+k] = {};
            continue;
        }
        auto *j = static_cast<ReferenceJoint *>(joints[i]);
        out.history[5 * i] = {e.z, e.x, e.y, j->broken ? 1u : 0u};
        avbd::float3 v[] = {j->lambdaLin, j->lambdaAng, j->penaltyLin, j->penaltyAng};
        for (unsigned k = 0; k < 4; ++k)
            out.history[5 * i + 1 + k] = pack({v[k].x, v[k].y, v[k].z, 0});
    }
    return out;
}
} // namespace fidgets::tests
