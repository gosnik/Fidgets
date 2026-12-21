#pragma once
#include "physics_engine/collision/box_triangle.hpp"
#include "physics_engine/compute/surface_narrowphase.hpp"
#include "physics_engine/compute/surface_kinematics.hpp"
#include "physics_engine/compute/surface_reactions.hpp"
#include "physics_engine/compute/surface_loads.hpp"
#include "physics_engine/compute/surface_dem.hpp"
#include "physics_engine/compute/surface_contact_keys.hpp"
#include "physics_engine/compute/surface_contact_reduction.hpp"
#include "physics_engine/compute/dem_history.hpp"
#include "physics_engine/compute/dem_contacts.hpp"
#include "physics_engine/coupling/dem_contact.hpp"
#include "physics_engine/coupling/triangle_kinematics.hpp"
#include "reduction_fixture.hpp"

namespace fidgets::tests {
constexpr unsigned surface_narrow_case_count = 90;
struct SurfaceNarrowCase {
    physics::compute::SurfaceNarrowphaseConfig config;
    unsigned count = 0, proxies = 0, samples = 0, error = 0, initial_error = 0, movement = 0;
    unsigned motion_case = 0, motion_error = 0, reaction_error = 0, dem_case = 0, dem_error = 0,
             key_error = 0, reduce_error = 0, stability_error = 0, load_error = 0;
    std::vector<Record> descriptions, geometry, current, pairs, filters;
};
inline SurfaceNarrowCase surface_narrow_case(unsigned c) {
    SurfaceNarrowCase f;
    if (c >= 56) {
        f.dem_case = c;
        f.load_error = c >= 86 ? 4194304u : 0u;
        f.stability_error = c >= 82 && c <= 84 ? 4194304u : 0u;
        f.reduce_error = c == 81 ? 128u : 0u;
        f.dem_error = c >= 59 && c <= 63 ? (c == 62 ? 8388608u : 4194304u) : 0u;
        f.key_error = c >= 66 && c <= 69 ? 4u : 0u;
        c = c == 65 ? 39 : c == 70 ? 2 : c == 72 ? 3 : c == 73 ? 4 : 22;
    }
    if (c >= 48) {
        f.motion_case = c;
        f.reaction_error = c == 53 || c == 54 ? 4194304u : 0u;
        f.motion_error = c < 51 ? 4194304u : 0u;
        c = 21;
    }
    f.count = c == 0 ? 0 : c == 21 || c == 22 || c == 40 ? 129 : c == 23 ? 16385 : c == 47 ? 32 : 1;
    f.config.pair_capacity = c == 24 ? 129 : std::max(1u, f.count);
    f.config.proxy_capacity = 2 * f.config.pair_capacity;
    f.config.sample_capacity = 4 * f.config.pair_capacity;
    f.config.contact_capacity = c == 36 ? 1 : 4 * f.config.pair_capacity;
    f.proxies = 2 * f.count;
    f.samples = 4 * f.count;
    f.error = c == 11                                    ? 2048
              : c >= 25 && c <= 27                       ? 1
              : c == 28 || c == 29                       ? 4
              : c == 30                                  ? 256
              : c == 31                                  ? 1024
              : c >= 32 && c <= 35 || c == 40 || c == 45 ? 32
              : c == 36                                  ? 512
              : c == 37                                  ? 4096
                                                         : 0;
    f.initial_error = c == 37 ? 4096 : 0;
    f.movement = c == 38 ? 1 : c == 39 ? 2 : 0;
    const Record poison{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u};
    f.descriptions.resize(f.config.proxy_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    f.geometry.resize(f.config.proxy_capacity, poison);
    f.current.resize(2 * f.config.sample_capacity, poison);
    f.pairs.resize(f.config.pair_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    f.filters.resize(f.config.proxy_capacity);
    for (unsigned i = 0; i < f.count; ++i) {
        const bool box = (c >= 12 && c <= 21) || c == 36 || c == 43 || c == 44 || c == 47;
        const unsigned body = 2 * i + (c == 41 ? 1 : 0), face = 2 * i + (c == 41 ? 0 : 1), sample = 4 * i;
        avbd::float3 origin{float(i % 127) * 4, float(i / 127) * 4, 0}, p{0, 0, .45f}, half{.5f, .5f, .5f};
        std::array<avbd::float3, 3> triangle{{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}}};
        avbd::quat q{0, 0, 0, 1};
        if (f.dem_case == 64)
            p.z = .5f;
        if (c == 2)
            p.z = -.45f;
        if (c == 3)
            p = {0, -1.2f, .3f};
        if (c == 4)
            p = {1.2f, -1.2f, .2f};
        if (c == 5 || c == 38)
            p.z = 1;
        if (c == 6)
            p.z = .5f;
        if (c == 7)
            p.z = .506f;
        if (c == 8)
            p.z = 0;
        if (c == 9 || c == 43)
            triangle = {{{-1, 0, 0}, {0, 0, 0}, {1, 0, 0}}};
        if (c == 10 || c == 11)
            triangle = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
        if (c == 11)
            p.z = 0;
        if (c == 13)
            q = {0, 0, std::sin(.15f), std::cos(.15f)};
        if (c == 14 || c == 15 || c == 47) {
            q = avbd::normalize(avbd::quat{.13f + .002f * i, -.08f, .17f, .95f});
            p.z = .4f;
            if (c == 15)
                p.x = .95f;
        }
        if (c == 16)
            p = {1.508f, -1.508f, .1f};
        if (c == 17)
            p.z = .507f;
        if (c == 18)
            origin = {1000, -1000, 500};
        if (c == 19)
            triangle = {{{-.2f, -.2f, .2f}, {.2f, -.2f, .2f}, {0, .2f, .2f}}};
        if (c == 20 || c == 44) {
            const float scale = c == 20 ? .01f : .0001f;
            half = half * scale;
            p = p * scale;
            for (auto &v : triangle)
                v = v * scale;
        }
        if (c == 42)
            p.y = .000002f;
        if (c == 42)
            triangle = {{{-1, 0, 0}, {1, 0, 0}, {1, .00001f, 0}}};
        if (c == 46)
            q = avbd::normalize(avbd::quat{.2f, -.3f, .1f, .9f});
        f.descriptions[body] = {box ? 1u : 0u, sample, 0, 0};
        f.descriptions[face] = {2, sample + 1, sample + 2, sample + 3};
        f.geometry[body] = pack({half.x, half.y, half.z, .005f});
        f.geometry[face] = pack({0, 0, 0, .005f});
        f.current[sample] = pack({p.x + origin.x, p.y + origin.y, p.z + origin.z, 0});
        f.current[f.config.sample_capacity + sample] = pack({q.x, q.y, q.z, q.w});
        for (unsigned k = 0; k < 3; ++k) {
            auto v = triangle[k] + origin;
            f.current[sample + 1 + k] = pack({v.x, v.y, v.z, 0});
        }
        f.filters[body] = {1, 2, 0, 0};
        f.filters[face] = {2, 1, 0, 0};
        f.pairs[i] = {2 * i, 2 * i + 1, 0, 0};
    }
    if (c == 25)
        ++f.count;
    if (c == 26)
        ++f.proxies;
    if (c == 27)
        ++f.samples;
    if (c == 28)
        f.pairs[0] = {1, 0, 0, 0};
    if (c == 29)
        f.descriptions[1].z = f.samples;
    if (c == 30)
        f.descriptions[1].x = 4;
    if (c == 31)
        f.descriptions[1].x = 3;
    if (c == 32)
        f.current[0].x = 0x7fc00011u;
    if (c == 33)
        f.current[f.config.sample_capacity] = {};
    if (c == 34)
        f.geometry[0].x = pack({-1, 0, 0, 0}).x;
    if (c == 35)
        f.geometry[1].w = pack({0, 0, 0, -1}).w;
    if (c == 40)
        f.current[4 * (f.count - 1) + 3].z = 0x7fc00011u;
    if (c == 45)
        f.current[1].x = pack({2097152, 0, 0, 0}).x;
    if (f.dem_case >= 77 && f.dem_case <= 81) {
        for (unsigned i = 0; i < f.count; ++i) {
            f.pairs[i] = {0, 2 * i + 1, 0, 0};
            f.descriptions[2 * i + 1] = {2, 1, 2, 3};
            if (i)
                f.filters[2 * i] = {0, 0, 0, 0};
        }
        if (f.dem_case == 78) {
            f.current[1] = pack({-1, 0, 0, 0});
            f.current[2] = pack({1, 0, 0, 0});
            f.current[3] = pack({0, 1, 0, 0});
            f.current[7] = pack({0, -1, 0, 0});
            for (unsigned i = 1; i < f.count; i += 2)
                f.descriptions[2 * i + 1] = {2, 1, 2, 7};
        }
        if (f.dem_case == 79) {
            for (unsigned k = 0; k < 3; ++k)
                f.current[5 + k] = f.current[1 + k];
            for (unsigned i = 1; i < f.count; i += 2)
                f.descriptions[2 * i + 1] = {2, 5, 6, 7};
        }
        if (f.dem_case == 80) {
            f.current[0].z = pack({0, 0, 0, 0}).x;
            for (unsigned i = 1; i < f.count; i += 2)
                f.descriptions[2 * i + 1] = {2, 3, 2, 1};
        }
    }
    if (f.dem_case == 71)
        for (unsigned i = 0; i < f.count; ++i)
            std::swap(f.descriptions[2 * i + 1].y, f.descriptions[2 * i + 1].w);
    return f;
}
inline std::vector<Record> surface_narrow_reference(const SurfaceNarrowCase &f, bool moved) {
    if (f.error && f.error != 512)
        return {};
    std::vector<Record> result;
    for (unsigned i = 0; i < f.count; ++i) {
        const unsigned first = f.pairs[i].x, second = f.pairs[i].y,
                       body = (f.descriptions[first].x & 255u) == 2 ? second : first,
                       face = body == first ? second : first;
        const auto ids = f.descriptions[face];
        auto p = unpack(f.current[f.descriptions[body].y]),
             qv = unpack(f.current[f.config.sample_capacity + f.descriptions[body].y]),
             g = unpack(f.geometry[body]);
        if (moved && f.movement == 1)
            p[2] -= .6f;
        avbd::float3 center{p[0], p[1], p[2]};
        avbd::quat q{qv[0], qv[1], qv[2], qv[3]};
        std::array<avbd::float3, 3> tri;
        const unsigned samples[] = {ids.y, ids.z, ids.w};
        for (unsigned k = 0; k < 3; ++k) {
            auto v = unpack(f.current[samples[k]]);
            if (moved && f.movement == 2 && k == 2)
                v[2] += .2f;
            tri[k] = {v[0], v[1], v[2]};
        }
        const float margin = g[3] + unpack(f.geometry[face])[3];
        std::vector<physics::BoxTriangleContact> contacts;
        const bool sphere = (f.descriptions[body].x & 255u) == 0;
        if (sphere) {
            auto hit = physics::closest_triangle(center, tri);
            auto delta = center - hit.point;
            float distance = avbd::length(delta);
            if (distance > g[0] + margin)
                continue;
            auto normal = distance > 1e-7f ? delta / distance : avbd::cross(tri[1] - tri[0], tri[2] - tri[0]);
            if (avbd::length(normal) < 1e-7f)
                throw std::runtime_error("Ambiguous CPU sphere/triangle fixture");
            normal = avbd::normalize(normal);
            contacts.push_back(
                {avbd::rotate(avbd::conjugate(q), normal * -g[0]), normal, hit, 0, distance - g[0]});
        } else {
            auto manifold = physics::box_triangle(center, q, {g[0], g[1], g[2]}, tri, margin);
            if (manifold.unresolved)
                throw std::runtime_error("Unresolved CPU box/triangle fixture");
            contacts = std::move(manifold.contacts);
        }
        for (const auto &c : contacts) {
            unsigned mask = 0;
            for (unsigned k = 0; k < 3; ++k)
                if (c.surface.weights[k] > 1e-6f)
                    mask |= 1u << k;
            result.push_back({body, face, c.rigid_feature, mask});
            result.push_back({f.descriptions[body].y, ids.y, ids.z, ids.w});
            result.push_back(pack({c.surface.weights[0], c.surface.weights[1], c.surface.weights[2], c.gap}));
            result.push_back(pack({c.normal.x, c.normal.y, c.normal.z, sphere ? g[0] : 0}));
            auto local = pack({c.local_point.x, c.local_point.y, c.local_point.z, 0});
            local.w = 1;
            result.push_back(local);
            result.push_back(pack({c.surface.point.x, c.surface.point.y, c.surface.point.z, 0}));
        }
    }
    return result;
}
} // namespace fidgets::tests
