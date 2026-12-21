#pragma once
#include "physics_engine/collision/filter.hpp"
#include "physics_engine/compute/broadphase.hpp"
#include "reduction_fixture.hpp"
#include <numeric>

namespace fidgets::tests {
constexpr unsigned broadphase_case_count = 31;
struct BroadphaseCase {
    physics::compute::BroadphaseConfig config;
    unsigned count = 0, error = 0, initial_error = 0;
    std::vector<Record> minimum, maximum, filters;
};
inline BroadphaseCase broadphase_case(unsigned c) {
    const unsigned counts[] = {0,   1,   2,   3,   127, 128, 129, 513, 16385, 65537, 256, 129, 129, 129,
                               129, 129, 256, 129, 129, 129, 129, 130, 129,   6,     2,   2,   2,   129,
                               257, 512, 513};
    static_assert(sizeof(counts) / sizeof(counts[0]) == broadphase_case_count);
    BroadphaseCase f;
    f.count = counts[c];
    f.config.object_capacity = c == 21 ? 129 : c == 30 ? 512 : c == 27 ? 65537 : std::max(1u, f.count);
    f.config.pair_capacity = c == 16 ? 64 : 65536;
    f.config.max_visits_per_query = c == 17 ? 1 : 4096;
    f.initial_error = c == 22 ? 256 : 0;
    f.error = c == 16                           ? 64
              : c == 17                         ? 128
              : (c >= 18 && c <= 20) || c == 24 ? 32
              : (c == 21 || c == 30)            ? 1
                                                : f.initial_error;
    const Record poison{0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0};
    f.minimum.resize(f.config.object_capacity, poison);
    f.maximum.resize(f.config.object_capacity, poison);
    f.filters.resize(f.config.object_capacity, {1, 0xffffffffu, 0, 0});
    for (unsigned i = 0; i < std::min(f.count, f.config.object_capacity); ++i) {
        std::array<float, 4> p = {float(i) * 3, 0, 0, 0}, h = {.5f, .5f, .5f, 0};
        if (c >= 4 && c <= 7) {
            p = {float((i * 17u) % 43u) * .25f, float((i * 13u) % 37u) * .25f, float((i * 7u) % 31u) * .25f,
                 0};
            h = {float(1u + i % 5u) * .25f, float(1u + i % 3u) * .125f, float(1u + i % 7u) * .125f, 0};
        }
        if (c == 2)
            p[0] = float(i);
        if (c == 10 || (c >= 12 && c <= 17))
            p = {0, 0, 0, 0};
        if (c == 11)
            p[0] = float(i / 2u) * 5 + float(i % 2u) * 2;
        if (c >= 28) {
            p = {float(i / 4u) * 3, 0, 0, 0};
            h = {.75f, .5f, .5f, 0};
        }
        auto a = p, b = p;
        for (unsigned k = 0; k < 3; ++k) {
            a[k] -= h[k];
            b[k] += h[k];
        }
        f.minimum[i] = pack(a);
        f.maximum[i] = pack(b);
        if (c == 12)
            f.filters[i] = {1u << (i % 3u), 1u << ((i / 3u) % 3u),
                            i % 5u == 0   ? 7u
                            : i % 5u == 1 ? 0xfffffff9u
                                          : 0u,
                            0};
        if (c == 13)
            f.filters[i] = {0, 0, 7, 0};
        if (c == 14)
            f.filters[i] = {1, 0xffffffffu, 0xfffffff9u, 0};
        if (c == 15)
            f.filters[i] = {i % 2u ? 2u : 1u, 2, 0, 0};
        if (c >= 28)
            f.filters[i] = {1u << (i & 1u), 1u << (i & 1u), 0, 0};
    }
    if (c == 18)
        f.minimum[0].x = 0x7fc00000u;
    if (c == 19)
        f.maximum[f.count - 1].y = 0x7f800000u;
    if (c == 20)
        f.minimum[64].z = pack({0, 0, 10, 0}).z;
    if (c == 23) {
        f.minimum[0] = {0xff7fffffu, 0xff7fffffu, 0xff7fffffu, 0};
        f.maximum[0] = {0x7f7fffffu, 0x7f7fffffu, 0x7f7fffffu, 0};
        f.minimum[1] = f.maximum[1] = {};
        f.minimum[2] = {1, 0, 0, 0};
        f.maximum[2] = {2, 0, 0, 0};
        f.minimum[3] = {0x80000002u, 0, 0, 0};
        f.maximum[3] = {0x80000001u, 0, 0, 0};
        f.minimum[4] = f.maximum[4] = {0x7f7fffffu, 0, 0, 0};
        f.minimum[5] = f.maximum[5] = {0xff7fffffu, 0, 0, 0};
    }
    if (c == 24) {
        f.minimum[0] = {2, 0, 0, 0};
        f.maximum[0] = {1, 0, 0, 0};
    }
    if (c == 25)
        for (unsigned i = 0; i < 2; ++i) {
            f.minimum[i] = {};
            f.maximum[i] = {0x80000000u, 0x80000000u, 0x80000000u, 0};
        }
    if (c == 26)
        for (unsigned i = 0; i < 2; ++i)
            f.minimum[i] = f.maximum[i] = {0x7f7fffffu, 0x7f7fffffu, 0x7f7fffffu, 0};
    return f;
}
inline std::vector<Record> broadphase_reference(const BroadphaseCase &f, bool moved) {
    if (f.error && f.error != 64)
        return {};
    struct Box {
        std::array<double, 3> low, high;
    };
    std::vector<Box> boxes(f.count);
    for (unsigned i = 0; i < f.count; ++i) {
        auto low = unpack(f.minimum[i]), high = unpack(f.maximum[i]);
        if (moved && i % 2u == 0) {
            low[0] += 1.25f;
            high[0] += 1.25f;
        }
        for (unsigned k = 0; k < 3; ++k) {
            const double normal = std::numeric_limits<float>::min();
            boxes[i].low[k] =
                low[k] != 0 && std::abs(double(low[k])) < normal ? (low[k] < 0 ? -normal : 0) : low[k];
            boxes[i].high[k] =
                high[k] != 0 && std::abs(double(high[k])) < normal ? (high[k] < 0 ? 0 : normal) : high[k];
        }
    }
    std::vector<unsigned> order(f.count);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return boxes[a].low[0] < boxes[b].low[0]; });
    std::vector<Record> result;
    for (unsigned i = 0; i < f.count; ++i)
        for (unsigned j = i + 1; j < f.count && boxes[order[j]].low[0] <= boxes[order[i]].high[0]; ++j) {
            unsigned a = order[i], b = order[j];
            bool hit = true;
            for (unsigned k = 1; k < 3; ++k)
                hit &= boxes[a].low[k] <= boxes[b].high[k] && boxes[b].low[k] <= boxes[a].high[k];
            auto x = f.filters[a], y = f.filters[b];
            std::int32_t gx, gy;
            std::memcpy(&gx, &x.z, 4);
            std::memcpy(&gy, &y.z, 4);
            if (hit && physics::allows_collision({x.x, x.y, gx}, {y.x, y.y, gy}))
                result.push_back({std::min(a, b), std::max(a, b), 0, 0});
        }
    std::sort(result.begin(), result.end(),
              [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    return result;
}
} // namespace fidgets::tests
