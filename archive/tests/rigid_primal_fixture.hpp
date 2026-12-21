#pragma once
#include "physics_engine/compute/rigid_primal.hpp"
#include "physics_engine/solvers/avbd_stages.hpp"
#include "reduction_fixture.hpp"

namespace fidgets::tests {
constexpr unsigned primal_case_count = 43;
struct PrimalCase {
    unsigned capacity = 0, count = 0, error = 0, initial_error = 0;
    Record step;
    std::vector<Record> current, target, properties, forces;
};
inline void primal_scalar(PrimalCase &f, unsigned body, unsigned element, float value) {
    auto v = unpack(f.forces[(element / 4) * f.capacity + body]);
    v[element % 4] = value;
    f.forces[(element / 4) * f.capacity + body] = pack(v);
}
inline PrimalCase primal_case(unsigned c) {
    PrimalCase f;
    f.count = c == 0 || c == 39                                    ? 0
              : c == 9                                             ? 127
              : c == 10                                            ? 128
              : c == 8 || c == 11 || c == 14 || c == 28 || c == 41 ? 129
              : c == 12                                            ? 16385
              : c == 13 || c == 29                                 ? 65537
              : c == 42                                            ? 2
                                                                   : 1;
    f.capacity = c == 14 ? 65537 : std::max(1u, f.count);
    f.initial_error = c == 30 ? 131072 : 0;
    f.error =
        c == 15                         ? 1
        : c == 21 || c == 22 || c == 23 ? 16384
        : c == 26 || c == 27            ? 32768
        : c == 28                       ? 65536
        : (c >= 16 && c <= 20) || c == 24 || c == 25 || c == 29 || c == 36 || c == 38 || c == 39 || c == 40
            ? 8192
            : f.initial_error;
    const Record poison{0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
    f.current.resize(2 * f.capacity, poison);
    f.target.resize(2 * f.capacity, poison);
    f.properties.resize(f.capacity, poison);
    f.forces.resize(7 * f.capacity, poison);
    f.step = pack({.125f, 2, .5f, 1e-5f});
    for (unsigned i = 0; i < f.count; ++i) {
        auto q = avbd::normalize(avbd::quat{.2f, -.3f, .1f, 1});
        auto qi = q;
        std::array<float, 4> p{float(i % 31) * .5f, float((i / 31) % 31) * .5f, .2f, 0};
        auto t = p;
        if (c != 1 && c != 7 && c != 31 && c != 42) {
            t[0] += .02f;
            t[1] -= .01f;
            t[2] += .03f;
            if (c != 2)
                qi = q + avbd::float3{.025f, -.015f, .02f};
        }
        f.current[i] = pack(p);
        f.current[i].w = 0x12345678u ^ i;
        f.target[i] = pack(t);
        f.current[f.capacity + i] = pack({q.x, q.y, q.z, q.w});
        f.target[f.capacity + i] = pack({qi.x, qi.y, qi.z, qi.w});
        f.properties[i] = pack({1 + float(i % 5) * .125f, .4f, .8f, 1.6f});
        for (unsigned slot = 0; slot < 7; ++slot)
            f.forces[slot * f.capacity + i] = {};
        if (c >= 4 && c != 7 && c != 31 && c != 34 && c != 35 && c != 42) {
            // Independent dense SPD rank-one sums, including translation/rotation
            // cross blocks. This is the supplied force linearisation, not a CPU runtime solver.
            double h[6][6]{};
            for (unsigned k = 0; k < 7; ++k) {
                double j[6];
                for (unsigned a = 0; a < 6; ++a)
                    j[a] = (int((i * 13 + k * 7 + a * 11) % 23) - 11) / 17.0;
                for (unsigned a = 0; a < 6; ++a)
                    for (unsigned b = 0; b < 6; ++b)
                        h[a][b] += (3 + k * .7) * j[a] * j[b];
            }
            unsigned element = 0;
            for (unsigned a = 0; a < 6; ++a)
                for (unsigned b = 0; b <= a; ++b)
                    primal_scalar(f, i, element++, float(h[a][b]));
            for (unsigned a = 0; a < 6; ++a)
                primal_scalar(f, i, 21 + a, float(int((i + a * 3) % 11) - 5) * .17f);
        }
        if (c == 6)
            for (unsigned a = 0; a < 6; ++a)
                primal_scalar(f, i, 21 + a, float(a + 1) * -.4f);
        if (c == 7 || (c == 8 && i % 3 == 0)) {
            f.properties[i] = {0, poison.x, poison.y, poison.z};
            f.target[i] = f.target[f.capacity + i] = poison;
            for (unsigned slot = 0; slot < 7; ++slot)
                f.forces[slot * f.capacity + i] = poison;
        }
        if (c == 31)
            f.target[f.capacity + i] = pack({-q.x, -q.y, -q.z, -q.w});
        if (c == 32 || c == 33) {
            const float scale = c == 32 ? 1e20f : 1e-30f;
            f.current[f.capacity + i] = pack({q.x * scale, q.y * scale, q.z * scale, q.w * scale});
            f.target[f.capacity + i] = pack({qi.x * scale, qi.y * scale, qi.z * scale, qi.w * scale});
        }
    }
    if (c == 15)
        ++f.count;
    if (c == 16)
        f.properties[0].x = pack({-1, 0, 0, 0}).x;
    if (c == 17)
        f.properties[0].y = 0;
    if (c == 18)
        f.current[0].x = 0x7fc00000u;
    if (c == 19)
        f.current[f.capacity] = {};
    if (c == 20)
        f.forces[0].x = 0x7fc00000u;
    if (c == 21)
        primal_scalar(f, 0, 0, -10000);
    if (c == 22)
        primal_scalar(f, 0, 1, 10000);
    if (c == 23) {
        f.step = pack({1, 2, .5f, 1e-5f});
        f.properties[0] = pack({1, 1, 1, 1});
        for (unsigned slot = 0; slot < 7; ++slot)
            f.forces[slot * f.capacity] = {};
        primal_scalar(f, 0, 1, .9999998f);
    }
    if (c == 24 || c == 38 || c == 39)
        f.step.x = 0;
    if (c == 25)
        f.step.z = 0;
    if (c == 26) {
        auto p = unpack(f.current[0]);
        p[0] += 10;
        f.target[0] = pack(p);
    }
    if (c == 27) {
        auto q = unpack(f.current[f.capacity]);
        auto next = avbd::quat{q[0], q[1], q[2], q[3]} + avbd::float3{0, 1.2f, 0};
        f.target[f.capacity] = pack({next.x, next.y, next.z, next.w});
    }
    if (c == 28)
        f.step.w = 0x2b800000u;
    if (c == 29)
        f.forces[f.count - 1].x = 0x7fc00000u;
    if (c == 34)
        f.properties[0] = {0x35800000u, 0x35800000u, 0x35800000u, 0x35800000u};
    if (c == 35) {
        f.properties[0] = {0x49800000u, 0x49800000u, 0x49800000u, 0x49800000u};
        f.step.x = 0x35800000u;
    }
    if (c == 36)
        f.step.w = 0x7fc00000u;
    if (c == 37)
        f.forces[6 * f.capacity].w = 0x7fc00000u;
    if (c == 38)
        f.properties[0].x = 0;
    if (c == 40)
        f.properties[0].x = 0x35000000u;
    if (c == 42) {
        f.step = pack({.1f, 2, .5f, 1e-5f});
        f.current[0] = f.target[0] = pack({0, 0, 1, 0});
        f.current[1] = f.target[1] = pack({0, 0, 0, 0});
        f.current[f.capacity] = f.current[f.capacity + 1] = f.target[f.capacity] = f.target[f.capacity + 1] =
            pack({0, 0, 0, 1});
        f.properties[0] = pack({1, 1, 1, 1});
        f.properties[1] = {};
    }
    return f;
}
struct PrimalReferenceForce : avbd::Force {
    std::array<float, 27> values{};
    PrimalReferenceForce(avbd::Solver *s, avbd::Rigid *b) : Force(s, nullptr, b) {}
    bool initialize() override { return true; }
    void updateDual(float) override {}
    void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &linear, avbd::float3x3 &angular,
                      avbd::float3x3 &cross, avbd::float3 &gl, avbd::float3 &ga) override {
        unsigned e = 0;
        for (unsigned r = 0; r < 6; ++r)
            for (unsigned c = 0; c <= r; ++c) {
                if (r < 3)
                    linear[r][c] += values[e];
                else if (c < 3)
                    cross[r - 3][c] += values[e];
                else
                    angular[r - 3][c - 3] += values[e];
                ++e;
            }
        for (unsigned k = 0; k < 3; ++k) {
            gl[k] += values[21 + k];
            ga[k] += values[24 + k];
        }
    }
};
inline std::vector<Record> primal_reference(const PrimalCase &f, unsigned iterations, bool loaded) {
    auto result = f.current;
    if (f.error)
        return result;
    avbd::Solver solver;
    solver.dt = unpack(f.step)[0];
    auto *body = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
    auto *force = new PrimalReferenceForce(&solver, body);
    physics::AvbdStages stage(solver);
    auto quaternion = [](Record r) {
        auto q = unpack(r);
        double n = 0;
        for (auto v : q)
            n += double(v) * v;
        n = std::sqrt(n);
        return avbd::quat{float(q[0] / n), float(q[1] / n), float(q[2] / n), float(q[3] / n)};
    };
    for (unsigned i = 0; i < f.count; ++i) {
        auto m = unpack(f.properties[i]);
        if (m[0] == 0)
            continue;
        auto p = unpack(f.current[i]), t = unpack(f.target[i]);
        body->mass = m[0];
        body->moment = {m[1], m[2], m[3]};
        body->positionLin = {p[0], p[1], p[2]};
        body->inertialLin = {t[0], t[1], t[2]};
        body->positionAng = quaternion(f.current[f.capacity + i]);
        body->inertialAng = quaternion(f.target[f.capacity + i]);
        for (unsigned e = 0; e < 27; ++e)
            force->values[e] = unpack(f.forces[(e / 4) * f.capacity + i])[e % 4];
        // The fixture supplies the predicted pose directly. Prepare the CPU
        // body's inertia and force list before running the isolated primal stage.
        stage.refresh_constraints();
        for (unsigned j = 0; j < iterations; ++j) {
            if (loaded && j == 1 && i == 0) {
                force->values[23] = 10;
                force->values[25] = -3;
            }
            stage.primal();
        }
        auto q = body->positionAng;
        auto x = body->positionLin;
        result[i] = pack({x.x, x.y, x.z, 0});
        result[i].w = f.current[i].w;
        result[f.capacity + i] = pack({q.x, q.y, q.z, q.w});
    }
    return result;
}
} // namespace fidgets::tests
