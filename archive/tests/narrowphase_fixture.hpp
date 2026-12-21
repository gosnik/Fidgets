#pragma once
#include "physics_engine/compute/narrowphase.hpp"
#include "reduction_fixture.hpp"
#include "solver.h"

namespace fidgets::tests {
constexpr unsigned narrow_case_count = 42;
struct NarrowCase {
    physics::compute::NarrowphaseConfig config;
    unsigned count = 0, proxies = 0, samples = 0, error = 0, initial_error = 0;
    std::vector<Record> descriptions, geometry, current, pairs;
};
inline NarrowCase narrow_case(unsigned c) {
    NarrowCase f;
    f.count = c == 0               ? 0
              : c == 14            ? 64
              : c == 15            ? 127
              : c == 16            ? 128
              : c == 17 || c == 20 ? 129
              : c == 18            ? 16385
              : c == 19 || c == 33 ? 65537
                                   : 1;
    f.config.pair_capacity = c == 20 ? 65537 : std::max(1u, f.count);
    f.config.proxy_capacity = f.config.sample_capacity = 2 * f.config.pair_capacity;
    f.config.contact_capacity = c == 32 ? 1 : std::min(262144u, 4 * f.config.pair_capacity);
    f.proxies = f.samples = 2 * f.count;
    f.initial_error = c == 34 ? 4096 : 0;
    f.error = c >= 21 && c <= 23                                               ? 1
              : c == 24 || c == 25 || c == 31 || c == 39                       ? 4
              : c == 26                                                        ? 1024
              : c == 27                                                        ? 256
              : c == 32                                                        ? 512
              : c == 28 || c == 29 || c == 30 || c == 33 || c == 40 || c == 41 ? 32
                                                                               : f.initial_error;
    const Record poison{0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
    f.descriptions.resize(f.config.proxy_capacity, {0xffffffffu, 0xffffffffu, 0, 0});
    f.geometry.resize(f.config.proxy_capacity, poison);
    f.current.resize(2 * f.config.sample_capacity, poison);
    f.pairs.resize(f.config.pair_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    for (unsigned i = 0; i < f.count; ++i) {
        unsigned ka = 0, kb = 0;
        if (c == 6 || c == 8 || c == 9)
            kb = 1;
        if (c == 7)
            ka = 1;
        if ((c >= 10 && c <= 14) || c == 29 || c == 30 || c == 32 || c == 37 || c == 38)
            ka = kb = 1;
        if (c >= 15 && c <= 17) {
            ka = i % 3 == 1 ? 1 : 0;
            kb = i % 3 != 0 ? 1 : 0;
        }
        std::array<float, 4> a{float(i % 127) * 8, float((i / 127) % 127) * 8, float(i / (127 * 127)) * 8, 0};
        auto b = a;
        b[0] += .75f;
        if (c == 2 || c == 11)
            b[0] = a[0] + 1.5f;
        if (c == 3)
            b[0] = a[0] + 1;
        if (c == 4)
            b[0] = a[0] + 1.006f;
        if (c == 5 || c == 9)
            b = a;
        if (c == 8) {
            b[0] = a[0] + .8f;
            b[1] = a[1] + .8f;
        }
        if (c == 10 || c == 32 || c == 37)
            b[0] = a[0] + .9f;
        if (c == 35)
            b[0] = a[0] + 1.4f;
        if (c == 37) {
            a[0] += 1000;
            b[0] += 1000;
        }
        auto qa = pack({0, 0, 0, 1}), qb = qa;
        if (c == 12) {
            qb = pack({0, 0, std::sin(.15f), std::cos(.15f)});
            b[0] = a[0] + .8f;
            b[1] += .05f;
        }
        if (c == 13 || c == 14 || c == 38) {
            const auto angle = c == 14 ? float(i) * .037f : 0.f;
            qb = pack({.3f + angle, .4f, .2f, .8f});
            auto qv = unpack(qb);
            double norm = 0;
            for (auto v : qv)
                norm += double(v) * v;
            norm = std::sqrt(norm);
            for (auto &v : qv)
                v = float(v / norm);
            qb = pack(qv);
            const avbd::quat q{qv[0], qv[1], qv[2], qv[3]};
            auto axis = avbd::rotate(q, avbd::float3{1, 0, 0});
            auto n = avbd::normalize(avbd::cross(avbd::float3{1, 0, 0}, axis));
            b = {a[0] + n.x * .15f, a[1] + n.y * .15f, a[2] + n.z * .15f, 0};
            if (c == 38) {
                for (auto &v : qv)
                    v *= 1e-20f;
                qb = pack(qv);
            }
        }
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned index = 2 * i + j, kind = j ? kb : ka;
            f.descriptions[index] = {kind, index, 0, 0};
            const auto half = (c == 13 || c == 14 || c == 38) ? std::array<float, 4>{.8f, .1f, .1f, 0}
                                                              : std::array<float, 4>{.5f, .5f, .5f, 0};
            f.geometry[index] = kind ? pack(half) : pack({.5f, 0, 0, .005f});
            f.current[index] = pack(j ? b : a);
            f.current[f.config.sample_capacity + index] = j ? qb : qa;
        }
        f.pairs[i] = {2 * i, 2 * i + 1, 0, 0};
    }
    if (c == 21)
        ++f.count;
    if (c == 22)
        f.proxies = f.config.proxy_capacity + 1;
    if (c == 23)
        f.samples = f.config.sample_capacity + 1;
    if (c == 24)
        f.pairs[0].y = 0;
    if (c == 25)
        f.pairs[0].y = f.proxies;
    if (c == 26)
        f.descriptions[1].x = 2;
    if (c == 27)
        f.descriptions[1].x = 4;
    if (c == 28)
        f.current[0].x = 0x7fc00000u;
    if (c == 29)
        f.current[f.config.sample_capacity] = {};
    if (c == 30)
        f.geometry[0].y = pack({0, -1, 0, 0}).y;
    if (c == 31)
        f.descriptions[1].y = f.samples;
    if (c == 33)
        f.current[2 * (f.count - 1)].z = 0x7fc00000u;
    if (c == 39)
        f.pairs[0] = {1, 0, 0, 0};
    if (c == 40)
        f.geometry[0].x = 0x5e000000u;
    if (c == 41)
        f.geometry[0].w = pack({0, 0, 0, -1}).w;
    return f;
}
inline std::vector<Record> narrow_reference(const NarrowCase &f, bool moved) {
    if (f.error && f.error != 512)
        return {};
    avbd::Solver solver;
    auto *a = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
    auto *b = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
    std::vector<Record> result;
    for (unsigned i = 0; i < f.count; ++i) {
        const auto pair = f.pairs[i];
        for (unsigned j = 0; j < 2; ++j) {
            const auto index = j ? pair.y : pair.x, sample = f.descriptions[index].y;
            auto *body = j ? b : a;
            auto p = unpack(f.current[sample]);
            if (moved && j)
                p[0] -= .6f;
            const auto g = unpack(f.geometry[index]);
            auto q = unpack(f.current[f.config.sample_capacity + sample]);
            double norm = 0;
            for (auto v : q)
                norm += double(v) * v;
            norm = std::sqrt(norm);
            for (auto &v : q)
                v = float(v / norm);
            body->positionLin = {p[0], p[1], p[2]};
            body->positionAng = {q[0], q[1], q[2], q[3]};
            body->shape = f.descriptions[index].x == 0 ? avbd::Rigid::Shape::sphere : avbd::Rigid::Shape::box;
            body->radius = g[0];
            body->size = {2 * g[0], 2 * g[1], 2 * g[2]};
        }
        avbd::Manifold::Contact contacts[8]{};
        avbd::float3x3 basis;
        const auto count = avbd::Manifold::collide(a, b, contacts, basis);
        if (!count)
            continue;
        const auto n = -basis[0];
        for (int j = 0; j < count; ++j) {
            const auto pa = a->positionLin + avbd::rotate(a->positionAng, contacts[j].rA);
            const auto pb = b->positionLin + avbd::rotate(b->positionAng, contacts[j].rB);
            result.push_back({pair.x, pair.y, unsigned(contacts[j].feature.key), 0});
            result.push_back(pack({pa.x, pa.y, pa.z, 0}));
            result.push_back(pack({pb.x, pb.y, pb.z, 0}));
            result.push_back(pack({n.x, n.y, n.z, avbd::dot(pb - pa, n)}));
        }
    }
    return result;
}
} // namespace fidgets::tests
