#pragma once
#include "physics_engine/collision/filter.hpp"
#include "physics_engine/compute/dem_neighbors.hpp"
#include "rigid_integration_fixture.hpp"
#include <algorithm>
#include <tuple>
namespace fidgets::tests {
constexpr unsigned dem_neighbor_case_count = 41;
struct DemNeighborCase {
    physics::compute::DemNeighborConfig config;
    Record metadata{};
    unsigned error = 0;
    std::vector<Record> spheres, identities, filters, expected;
};
inline DemNeighborCase dem_neighbor_case(unsigned c, unsigned op) {
    DemNeighborCase f;
    unsigned n = c == 0              ? 0
                 : c == 1            ? 1
                 : c == 4            ? 127
                 : c == 5            ? 128
                 : c == 6            ? 129
                 : c == 7            ? 513
                 : c == 8            ? 16385
                 : c == 29           ? 27
                 : c == 20           ? 4
                 : c == 27           ? 10
                 : c >= 9 && c <= 18 ? 129
                                     : 2;
    if (c == 22)
        n = 129;
    if (c == 28)
        n = 257;
    if (c == 33 || c == 34)
        n = 129;
    if (c == 38)
        n = 2;
    f.config = {std::max(1u, n), std::max(1u, 8 * n), c == 14 ? 1u : 4096u};
    if (c == 22)
        f.config.grain_capacity = 257;
    if (c == 10)
        n = f.config.grain_capacity + 1;
    if (c == 15 || c == 34)
        f.config.contact_capacity = 1;
    if (c == 38)
        f.config.max_visits_per_query = 1;
    f.metadata = {n, 0, c == 23 ? 8u : 0u, 0xabcdef01u};
    f.error = c == 10                                    ? 1
              : c == 11 || c == 12 || c == 13 || c == 28 ? 4194304
              : c == 14                                  ? 128
              : c == 15                                  ? 512
              : c == 23                                  ? 8
                                                         : 0;
    const Record poison{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u};
    f.spheres.resize(f.config.grain_capacity, poison);
    f.identities.resize(f.config.grain_capacity, {0, 0, 0, 0});
    f.filters.resize(f.config.grain_capacity, {1, UINT32_MAX, 0, 0});
    for (unsigned i = 0; i < std::min(n, f.config.grain_capacity); ++i) {
        auto p = std::array<float, 4>{float((i / 2) % 32) * 3 + float(i % 2) * .7f, float((i / 64) % 32) * 3,
                                      float(i / 2048) * 3, .45f};
        if (c >= 4 && c <= 7) {
            p = {float((i * 17) % 31) * .15f, float((i * 11) % 29) * .15f, float((i * 7) % 23) * .15f,
                 .06f + float(i % 7) * .017f};
        }
        if (c == 3)
            p = {float(i) * .5f, 0, 0, .25f};
        if (c == 9 && i % 3 == 0) {
            f.spheres[i] = poison;
            continue;
        }
        if (c == 16 || c == 17 || c == 18) {
            p = {float(i % 13) * .21f, float(i / 13) * .21f, 0, .18f};
            if (c == 16)
                f.filters[i] = {1u << (i % 3), 1u << ((i / 3) % 3),
                                i % 5 == 0   ? 7u
                                : i % 5 == 1 ? 0xfffffff9u
                                             : 0u,
                                0};
            if (c == 17)
                f.filters[i] = {0, 0, 7, 0};
            if (c == 18)
                f.filters[i] = {1, UINT32_MAX, 0xfffffff9u, 0};
        }
        if (c == 19)
            p = {-.015f + float(i) * .03f, -.015f + float(i) * .03f, -.015f + float(i) * .03f, .03f};
        if (c == 20) {
            p = i < 2 ? std::array<float, 4>{-187.75f + float(i) * .2f, 10.25f, -499.75f, .5f}
                      : std::array<float, 4>{423.25f + float(i - 2) * .2f, 19.25f, -495.75f, .5f};
        }
        if (c == 21)
            p = {1000.f + float(i) * .00006103515625f, -1000.f, 1000.f, .00004f};
        if (c == 27)
            p = i == 0 ? std::array<float, 4>{0, 0, 0, .1f}
                       : std::array<float, 4>{.09999f, float(int(i) - 5) * .000015f, 0, .00001f};
        if (c == 29) {
            int x = int(i % 3) - 1, y = int((i / 3) % 3) - 1, z = int(i / 9) - 1;
            p = {float(x) * .125f, float(y) * .125f, float(z) * .125f, .125f};
        }
        if (op == 1 && c != 20 && c != 21 && c != 27)
            for (unsigned k = 0; k < 3; ++k)
                p[k] -= 17.125f;
        if (op == 2 && c != 20 && c != 21 && c != 27) {
            for (unsigned k = 0; k < 4; ++k)
                p[k] *= .03125f;
        }
        f.spheres[i] = pack(p);
        f.identities[i] = {1u + i * 7u, 1, 0, 0};
    }
    if (c == 11)
        f.spheres[n - 1].x = op == 0 ? 0x7fc00011u : op == 1 ? 0x7f800000u : pack({1025, 0, 0, 0}).x;
    if (c == 12)
        f.spheres[n - 1].w = op == 0 ? 0 : op == 1 ? 0xbf800000u : 0x7fc00011u;
    if (c == 13) {
        if (op == 0)
            f.identities[0].x = 0;
        else
            f.identities[0].y = op == 1 ? 2 : UINT32_MAX;
    }
    if (c == 24) {
        std::fill(f.identities.begin(), f.identities.end(), Record{});
        std::fill(f.spheres.begin(), f.spheres.end(), poison);
    }
    if (c == 25)
        for (auto &id : f.identities)
            id.x = UINT32_MAX;
    if (c == 26) {
        f.identities[0] = {0, 0, 0, 0};
        f.spheres[0] = poison;
    }
    if (c == 28)
        f.spheres[n - 1].w = 0;
    if (c == 31)
        f.spheres[1] = pack({10, 0, 0, .45f});
    if (c == 32) {
        f.spheres[0] = pack({0, 0, 0, .00002f});
        f.spheres[1] = pack({.00002f, 0, 0, .00002f});
    }
    if (c == 33) {
        f.spheres[n - 1].x = 0x7fc00011u;
        f.error = 4194304;
    }
    if (c == 34)
        f.error = 512;
    if (c == 35) {
        f.identities[0] = {0, 0, 0, 0};
        f.spheres[0] = poison;
        f.spheres[1] = pack({0, 0, 0, .04f});
    }
    if (c == 36)
        for (auto &id : f.identities)
            id.x += 1000;
    if (c == 37)
        for (auto &filter : f.filters)
            filter.y = 0;
    if (c == 38) {
        f.spheres[0] = pack({-187.75f, 10.25f, -499.75f, .5f});
        f.spheres[1] = pack({423.25f, 19.25f, -495.75f, .5f});
        f.error = 128;
    }
    if (c == 39) {
        f.spheres[0] = pack({-.000003f, .000002f, -.000002f, .00001f});
        f.spheres[1] = pack({.000003f, -.000002f, .000002f, .00001f});
    }
    if (c == 40) {
        f.spheres[0] = pack({0, 0, 0, .2f});
        f.spheres[1] = pack({op == 2 ? .4f : std::nextafter(.4f, 0.f),
                             op == 0   ? .0001f
                             : op == 1 ? .00005f
                                       : 0.f,
                             0, .2f});
    }
    if (!f.error) {
        // Independent O(N^2) reference: no cells, hashes, sort or traversal code.
        for (unsigned i = 0; i < n; ++i)
            if (f.identities[i].y)
                for (unsigned j = i + 1; j < n; ++j)
                    if (f.identities[j].y) {
                        const auto a = unpack(f.spheres[i]), b = unpack(f.spheres[j]);
                        float d2 = 0;
                        for (unsigned k = 0; k < 3; ++k) {
                            float d = a[k] - b[k];
                            d2 += d * d;
                        }
                        float r = a[3] + b[3];
                        if (std::sqrt(d2) >= r)
                            continue;
                        const auto x = f.filters[i], y = f.filters[j];
                        std::int32_t gx, gy;
                        std::memcpy(&gx, &x.z, 4);
                        std::memcpy(&gy, &y.z, 4);
                        if (!physics::allows_collision({x.x, x.y, gx}, {y.x, y.y, gy}))
                            continue;
                        f.expected.push_back({i, j, f.identities[i].x, f.identities[j].x});
                    }
    }
    return f;
}
inline bool dem_pair_less(Record a, Record b) {
    return std::tie(a.x, a.y, a.z, a.w) < std::tie(b.x, b.y, b.z, b.w);
}
} // namespace fidgets::tests
