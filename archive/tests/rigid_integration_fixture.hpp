#pragma once
#include "physics_engine/compute/rigid_integration.hpp"
#include "physics_engine/solvers/rotation.hpp"
#include "rigid_primal_fixture.hpp"

namespace fidgets::tests {
constexpr unsigned integration_case_count = 31;
struct IntegrationCase {
    unsigned capacity = 1, count = 1, error = 0, steps = 1;
    std::vector<Record> pose, velocity, properties, forces;
    Record settings[2], primal_step;
};
inline IntegrationCase integration_case(unsigned c, unsigned op) {
    IntegrationCase f;
    f.count = c == 0                           ? 0
              : c == 10                        ? 127
              : c == 11                        ? 128
              : (c == 9 || c == 16 || c == 27) ? 129
              : c == 12                        ? 16385
              : c == 13                        ? 65537
                                               : 1;
    f.capacity = std::max(1u, f.count);
    f.steps = op == 0 ? 1 : op == 1 ? 2 : f.capacity > 1 ? 3 : (c == 5 || c == 6) ? 512 : c == 21 ? 32 : 64;
    f.error = c == 24                                                            ? 1
              : c == 18                                                          ? 131072
              : c == 20                                                          ? 16384
              : (c == 25 || c == 27)                                             ? 32768
              : c == 28                                                          ? 524288
              : (c == 14 || c == 15 || c == 16 || c == 17 || c == 19 || c == 26) ? 8192
                                                                                 : 0;
    f.settings[0] = pack({.01f, 0, 0, c == 3 ? -9.81f : 0});
    f.settings[1] = pack({.5f, 1e-7f, 100, 100});
    f.primal_step = pack({.01f, 2, .5f, 1e-5f});
    f.pose.resize(2 * f.capacity);
    f.velocity.resize(3 * f.capacity);
    f.properties.resize(f.capacity);
    f.forces.resize(7 * f.capacity);
    for (unsigned i = 0; i < f.count; ++i) {
        f.pose[i] = pack({float(i % 31) * .01f, 0, 0, 0});
        f.pose[i].w = 0x12345678u ^ i;
        auto q = c == 6 || c == 23 ? avbd::normalize(avbd::quat{.2f, -.3f, .1f, 1}) : avbd::quat{0, 0, 0, 1};
        if (c == 22)
            q = {0, 0, 0, -1};
        if (c == 23)
            q = {q.x * 1e20f, q.y * 1e20f, q.z * 1e20f, q.w * 1e20f};
        f.pose[f.capacity + i] = pack({q.x, q.y, q.z, q.w});
        f.velocity[i].w = 1;
        f.velocity[f.capacity + i].w = 0x10203040;
        f.velocity[2 * f.capacity + i].w = 0x50607080;
        f.properties[i] =
            pack({1, c == 5 || c == 6 ? .4f : 1, c == 5 || c == 6 ? .8f : 1, c == 5 || c == 6 ? 1.6f : 1});
        if (c == 2 || c == 7 || c == 29)
            f.velocity[i] = pack({.3f, -.2f, .1f, 0});
        f.velocity[i].w = 1;
        if (c == 4 || c == 5 || c == 6 || c == 23)
            f.velocity[f.capacity + i] = pack({1, 2, 3, 0});
        if (c == 7)
            f.velocity[f.capacity + i] = pack({.2f, .3f, .1f, 0});
        if (c >= 9 && c <= 13) {
            f.properties[i] = pack({1, .4f, .8f, 1.6f});
            f.velocity[i] = pack({.1f + float(i % 7) * .01f, -.2f, .3f, 0});
            f.velocity[i].w = 1;
            f.velocity[f.capacity + i] = pack({.1f, .2f + float(i % 11) * .01f, .3f, 0});
        }
        if (c == 7 || (c == 9 && i % 3 == 2)) {
            f.velocity[i].w = 2;
            f.properties[i].x = 0;
        }
        if (c == 8 || (c == 9 && i % 3 == 0)) {
            f.properties[i] = {0, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
            f.velocity[i] = {0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0};
            f.velocity[f.capacity + i] =
                f.velocity[2 * f.capacity + i] = {0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
        }
    }
    auto scalar = [&](unsigned i, unsigned e, float v) {
        auto r = unpack(f.forces[(e / 4) * f.capacity + i]);
        r[e % 4] = v;
        f.forces[(e / 4) * f.capacity + i] = pack(r);
    };
    if (c == 14)
        f.settings[0].x = 0;
    if (c == 15)
        f.velocity[0].w = 3;
    if (c == 16)
        f.velocity[f.count - 1].x = 0x7fc00000u;
    if (c == 17)
        f.properties[0].x = pack({-1, 0, 0, 0}).x;
    if (c == 18)
        f.velocity[f.capacity] = pack({0, 0, 100, 0});
    if (c == 19)
        f.properties[0].y = 0;
    if (c == 20)
        scalar(0, 0, -1e8f);
    if (c == 21) {
        scalar(0, 23, 10);
        scalar(0, 25, -3);
    }
    if (c == 24)
        ++f.count;
    if (c == 25) {
        f.settings[1].z = pack({.001f, 0, 0, 0}).x;
        scalar(0, 23, 10);
    }
    if (c == 26)
        f.settings[1].y = 0x7fc00000u;
    if (c == 27) {
        f.settings[1].z = pack({1, 0, 0, 0}).x;
        scalar(f.count - 1, 23, 1000);
    }
    if (c == 29)
        f.settings[0] = pack({.01f, .2f, -.3f, -.5f});
    if(c==30){
        f.pose[0]=pack({1000,1000,1000,0});f.velocity[0]=pack({.001f,-.002f,.003f,0});f.velocity[0].w=1;
        f.settings[0]=pack({.0001f,0,0,0});f.primal_step.x=f.settings[0].x;
        f.steps=op==0?1:op==1?8:128;
    }
    return f;
}
struct IntegrationReference {
    std::vector<Record> pose, velocity;
};
inline IntegrationReference integration_reference(const IntegrationCase &f) {
    IntegrationReference result{f.pose, f.velocity};
    if (f.error)
        return result;
    avbd::Solver solver;
    solver.dt = unpack(f.settings[0])[0];
    solver.gravity = unpack(f.settings[0])[3];
    auto *body = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
    auto *force = new PrimalReferenceForce(&solver, body);
    physics::AvbdStages stage(solver);
    for (unsigned i = 0; i < f.count; ++i) {
        const auto mode = f.velocity[i].w;
        if (mode == 0)
            continue;
        auto p = unpack(f.pose[i]), q = unpack(f.pose[f.capacity + i]), v = unpack(f.velocity[i]),
             w = unpack(f.velocity[f.capacity + i]), prev = unpack(f.velocity[2 * f.capacity + i]),
             m = unpack(f.properties[i]);
        double qn = 0;
        for (auto x : q)
            qn += double(x) * x;
        qn = std::sqrt(qn);
        body->positionLin = {p[0], p[1], p[2]};
        body->positionAng = {float(q[0] / qn), float(q[1] / qn), float(q[2] / qn), float(q[3] / qn)};
        body->velocityLin = {v[0], v[1], v[2]};
        body->velocityAng = {w[0], w[1], w[2]};
        body->prevVelocityLin = {prev[0], prev[1], prev[2]};
        body->mass = m[0];
        body->moment = {m[1], m[2], m[3]};
        for (unsigned e = 0; e < 27; ++e)
            force->values[e] = unpack(f.forces[(e / 4) * f.capacity + i])[e % 4];
        for (unsigned n = 0; n < f.steps; ++n) {
            if (mode == 2) {
                body->positionLin += body->velocityLin * solver.dt;
                if (avbd::dot(body->velocityAng, body->velocityAng) > 0)
                    body->positionAng = body->positionAng + body->velocityAng * solver.dt;
            } else {
                stage.begin();
                // The CPU wrapper stores gravity as z-only; extend its target for
                // the vector-gravity fixture, whose force block is zero.
                const auto g = unpack(f.settings[0]);
                body->inertialLin += avbd::float3{g[1], g[2], 0} * (solver.dt * solver.dt);
                stage.primal();
                stage.primal();
                stage.finish();
                body->velocityLin += avbd::float3{g[1], g[2], 0} * solver.dt;
            }
        }
        auto x = body->positionLin;
        auto a = body->positionAng;
        result.pose[i] = pack({x.x, x.y, x.z, 0});
        result.pose[i].w = f.pose[i].w;
        result.pose[f.capacity + i] = pack({a.x, a.y, a.z, a.w});
        if (mode == 1) {
            auto l = body->velocityLin, r = body->velocityAng, b = body->prevVelocityLin;
            result.velocity[i] = pack({l.x, l.y, l.z, 0});
            result.velocity[i].w = f.velocity[i].w;
            result.velocity[f.capacity + i] = pack({r.x, r.y, r.z, 0});
            result.velocity[f.capacity + i].w = f.velocity[f.capacity + i].w;
            result.velocity[2 * f.capacity + i] = pack({b.x, b.y, b.z, 0});
            result.velocity[2 * f.capacity + i].w = f.velocity[2 * f.capacity + i].w;
        }
    }
    return result;
}
} // namespace fidgets::tests
