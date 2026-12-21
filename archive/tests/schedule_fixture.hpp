#pragma once
#include "physics_engine/compute/constraint_schedule.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fidgets::tests {
using physics::compute::Record;
constexpr unsigned schedule_case_count = 37;
inline unsigned schedule_priority(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
struct ScheduleCase {
    physics::compute::ScheduleConfig config;
    unsigned count = 0, edge_count = 0, error = 0, initial_error = 0;
    std::vector<Record> vertices, edges;
};
inline ScheduleCase schedule_case(unsigned c, bool changed = false) {
    ScheduleCase f;
    f.count = c == 0   ? 0
              : c == 1 ? 1
                       : (c == 8                                                  ? 32
                          : (c == 9 || c == 10)                                   ? 65
                          : c == 7                                                ? 1089
                          : c == 11                                               ? 65537
                          : c == 12                                               ? 131072
                          : c == 13                                               ? 127
                          : c == 14                                               ? 128
                          : c == 20                                               ? 1024
                          : (c == 16 || c == 22 || c == 23 || c == 24 || c == 26) ? 2
                                                                                  : 129);
    if(c>=33){constexpr unsigned boundaries[]={256,257,512,513};f.count=boundaries[c-33];}
    if (c == 31)
        f.count = 64;
    if (c == 32)
        f.count = 2;
    std::vector<Record> edges;
    auto add = [&](unsigned a, unsigned b) {
        edges.push_back({a, b, 0x12340000u ^ unsigned(edges.size()), 0x98765432});
    };
    if (c == 7) {
        for (unsigned y = 0; y < 33; ++y)
            for (unsigned x = 0; x < 33; ++x) {
                unsigned i = y * 33 + x;
                if (x < 32)
                    add(i, i + 1);
                if (y < 32)
                    add(i, i + 33);
            }
    } else if (c == 8 || c == 9 || c == 10 || c == 31) {
        for (unsigned i = 0; i < f.count; ++i)
            for (unsigned j = i + 1; j < f.count; ++j)
                add(i, j);
    } else if (c == 5 || c == 6) {
        for (unsigned i = 1; i < f.count; ++i)
            add(0, i);
    } else if (c == 12) {
        for (unsigned i = 0; i < f.count; i += 2)
            add(i, i + 1);
    } else if (c == 16 || c == 26) {
        for (unsigned i = 0; i < 65537; ++i)
            add(i % 2, 1 - i % 2);
    } else if (c == 20) {
        for (unsigned i = 0; i < 8192; ++i) {
            unsigned a = schedule_priority(i) % f.count;
            add(a, (a + 1 + (i * 17) % (f.count - 1)) % f.count);
        }
    } else if (c > 2 && (c != 30 || changed)) {
        for (unsigned i = 1; i < f.count; ++i)
            add(i - 1, i);
        if (c == 4)
            add(f.count - 1, 0);
    }
    f.edge_count = unsigned(edges.size());
    f.config = {c == 17 ? 65537u : std::max(1u, f.count),
                c == 17   ? 65537u
                : c == 30 ? 128u
                          : std::max(1u, f.edge_count),
                64,
                (c == 9 || c == 20) ? 128u
                : c == 10           ? 4u
                : c == 28           ? 1u
                                    : 64u};
    if (c == 29 || c == 32)
        f.config.max_colors = 1;
    f.error = (c == 21 || c == 22)                                   ? 1
              : (c == 23 || c == 24 || c == 25 || c == 26)           ? 4
              : (c == 9 || c == 10 || c == 28 || c == 29 || c == 32) ? 262144
              : c == 27                                              ? 1048576
                                                                     : 0;
    f.initial_error = c == 27 ? 1048576 : 0;
    f.vertices.resize(f.config.vertex_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    for (unsigned i = 0; i < f.count; ++i)
        f.vertices[i] = {c == 18 || (c == 6 && i == 0) || (c == 19 && i % 2 == 0) ? 0u : 1u, 0xabcdef01,
                         0x98765432, i};
    f.edges = std::move(edges);
    f.edges.resize(f.config.edge_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    if (c == 21)
        ++f.count;
    if (c == 22)
        ++f.edge_count;
    if (c == 23)
        f.edges[0].x = f.count;
    if (c == 24)
        f.edges[0].y = f.edges[0].x;
    if (c == 25)
        f.vertices[f.count - 1].x = 2;
    if (c == 26)
        f.edges[f.edge_count - 1].y = f.count;
    return f;
}
struct ScheduleReference {
    std::vector<Record> colors, adjacency, ranges;
    unsigned color_count = 0, writable = 0, rounds = 0;
};
inline ScheduleReference schedule_reference(const ScheduleCase &f) {
    ScheduleReference r;
    r.colors.resize(f.config.vertex_capacity, {0xffffffffu, 0, 0, 0});
    r.ranges.resize(2 * f.config.vertex_capacity);
    if (f.error)
        return r;
    std::vector<std::vector<unsigned>> neighbors(f.count);
    for (unsigned i = 0; i < f.edge_count; ++i) {
        auto e = f.edges[i];
        neighbors[e.x].push_back(e.y);
        neighbors[e.y].push_back(e.x);
        r.adjacency.push_back({e.x, e.y, i, 0});
        r.adjacency.push_back({e.y, e.x, i, 1});
    }
    std::stable_sort(r.adjacency.begin(), r.adjacency.end(), [](auto a, auto b) { return a.x < b.x; });
    for (unsigned i = 0; i < r.adjacency.size(); ++i) {
        auto v = r.adjacency[i].x;
        if (i == 0 || r.adjacency[i - 1].x != v)
            r.ranges[v].x = i;
        if (i + 1 == r.adjacency.size() || r.adjacency[i + 1].x != v)
            r.ranges[f.config.vertex_capacity + v].x = i + 1;
    }
    std::vector<unsigned> order(f.count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [](auto a, auto b) {
        auto pa = schedule_priority(a), pb = schedule_priority(b);
        return pa == pb ? a > b : pa > pb;
    });
    for (auto i : order) {
        if (!f.vertices[i].x)
            continue;
        bool used[64]{};
        unsigned round = 1;
        for (auto j : neighbors[i])
            if (r.colors[j].x != 0xffffffffu) {
                used[r.colors[j].x] = true;
                round = std::max(round, r.colors[j].z + 1);
            }
        unsigned color = 0;
        while (color < 64 && used[color])
            ++color;
        if (color >= f.config.max_colors || round > f.config.max_rounds)
            throw std::runtime_error("Schedule reference exceeded expected fixture budget");
        r.colors[i] = {color, 1, round, 0};
        r.color_count = std::max(r.color_count, color + 1);
        r.rounds = std::max(r.rounds, round);
        ++r.writable;
    }
    return r;
}
} // namespace fidgets::tests
