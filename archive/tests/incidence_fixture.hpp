#pragma once
#include "physics_engine/compute/incidence_schedule.hpp"
#include "schedule_fixture.hpp"
#include <array>

namespace fidgets::tests {
constexpr unsigned incidence_case_count = 40, incidence_unused = 0xffffffffu;
struct IncidenceCase {
    physics::compute::IncidenceScheduleConfig config;
    unsigned nodes = 0, count = 0, error = 0, initial_error = 0;
    std::vector<Record> vertices, topology;
};
inline IncidenceCase incidence_case(unsigned c, bool changed = false) {
    IncidenceCase f;
    const unsigned U = incidence_unused;
    f.count = c == 0                                                         ? 0
              : c == 1 || c == 2 || c == 16 || c == 27 || c == 33 || c == 39 ? 1
              : c == 3                                                       ? 127
              : c == 4                                                       ? 128
              : c == 6 || c == 34                                            ? 16385
              : c == 7                                                       ? 32768
              : c == 8 || c == 23 || c == 24                                 ? 32
              : c == 9 || c == 10                                            ? 65
              : c == 11                                                      ? 257
              : c == 35                                                      ? 256
              : c == 37                                                      ? 4096
                                                                             : 129;
    f.nodes = c == 0                                                            ? 0
              : c == 1 || c == 35                                               ? 1
              : c == 2 || c == 16 || c == 33 || c == 39                         ? 3
              : c == 7 || c == 15 || c == 38                                    ? 4 * f.count
              : c == 14                                                         ? 5
              : c == 27                                                         ? 4
              : c == 28 || c == 29                                              ? 387
              : c == 36                                                         ? f.count + 3
              : c == 37                                                         ? 2048
              : (c >= 8 && c <= 13) || c == 22 || c == 23 || c == 24 || c == 31 ? 2 * f.count + 1
              : c == 34                                                         ? 3
                                                                                : f.count + 2;
    f.config = {c == 27 ? 131072u : std::max(1u, f.nodes), c == 27 ? 65537u : std::max(1u, f.count),
                c == 10                         ? 128u
                : c == 11 || c == 31 || c == 35 ? 256u
                : c == 26                       ? 1u
                                                : 64u,
                c == 10                         ? 128u
                : c == 11 || c == 31 || c == 35 ? 256u
                : c == 25                       ? 1u
                                                : 64u,
                c == 22   ? 128u
                : c == 23 ? 34u
                : c == 24 ? 33u
                          : 4096u};
    f.vertices.assign(f.config.node_capacity, {U, U, U, U});
    for (unsigned i = 0; i < f.nodes; ++i)
        f.vertices[i] = {c == 12 || (c == 13 && i == 0) || (c == 31 && i == 0 && !changed) || c == 39 ? 0u
                                                                                                      : 1u,
                         0x76543210u, i, 0xabcdef01u};
    f.topology.assign(f.config.constraint_capacity, {U, U, U, U});
    for (unsigned i = 0; i < f.count; ++i) {
        Record t{i, i + 1, i + 2, U};
        if (c == 1 || c == 35)
            t = {0, U, U, U};
        if (c == 7)
            t = {4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3};
        if ((c >= 8 && c <= 13) || c == 22 || c == 23 || c == 24 || c == 31)
            t = {0, 2 * i + 1, 2 * i + 2, U};
        if (c == 14)
            t = {U, U, U, U};
        if (c == 15 || c == 38) {
            t = {U, U, U, U};
            unsigned *ids[] = {&t.x, &t.y, &t.z, &t.w};
            for (unsigned k = 0; k <= i % 4; ++k)
                *ids[(k + i) % 4] = 4 * i + k;
        }
        if (c == 27)
            t = {0, 1, 2, 3};
        if (c == 28 || c == 29)
            t = changed ? Record{i, i + 1, i + 2, U} : Record{3 * i, 3 * i + 1, 3 * i + 2, U};
        if (c == 34)
            t = {0, 1, 2, U};
        if (c == 36)
            t = {i, i + 1, i + 2, i + 3};
        if (c == 37) {
            unsigned start = schedule_priority(i) % f.nodes;
            t = {start, (start + 17) % f.nodes, (start + 91) % f.nodes, (start + 177) % f.nodes};
        }
        f.topology[i] = t;
    }
    if (c == 16 || c == 39)
        f.topology[0] = {0, 0, 2, U};
    if (c == 17)
        f.topology.back().z = f.nodes;
    if (c == 18)
        f.vertices.back().x = 2;
    if (c == 19)
        ++f.nodes;
    if (c == 20)
        ++f.count;
    if (c == 21)
        f.initial_error = 2097152;
    if (c == 29 && !changed)
        f.count = 1;
    if (c == 30 && changed)
        f.count = 0;
    if (c == 32 && changed)
        f.topology[0].x = f.nodes;
    if (c == 33 && !changed)
        f.vertices[0].x = 2;
    f.error = c == 19 || c == 20                                                                          ? 1
              : c == 16 || c == 17 || c == 18 || c == 39 || (c == 32 && changed) || (c == 33 && !changed) ? 4
              : c == 21                                                                  ? 2097152
              : c == 9 || c == 11 || c == 22 || c == 24 || c == 25 || c == 26 || c == 34 ? 262144
                                                                                         : 0;
    return f;
}
inline ScheduleReference incidence_reference(const IncidenceCase &f) {
    const unsigned U = incidence_unused;
    ScheduleReference r;
    r.colors.assign(f.config.constraint_capacity, {U, 0, 0, 0});
    r.ranges.resize(2 * f.config.node_capacity);
    if (f.error)
        return r;
    r.adjacency.assign(4 * f.count, {U, U, U, U});
    std::vector<std::vector<unsigned>> incident(f.nodes);
    for (unsigned i = 0; i < f.count; ++i) {
        const auto t = f.topology[i];
        const unsigned ids[] = {t.x, t.y, t.z, t.w};
        for (unsigned k = 0; k < 4; ++k)
            if (ids[k] != U && f.vertices[ids[k]].x) {
                r.adjacency[4 * i + k] = {ids[k], i, k, 0};
                incident[ids[k]].push_back(i);
                r.colors[i].y = 1;
            }
    }
    std::stable_sort(r.adjacency.begin(), r.adjacency.end(), [](auto a, auto b) { return a.x < b.x; });
    for (unsigned i = 0; i < r.adjacency.size(); ++i) {
        unsigned n = r.adjacency[i].x;
        if (n == U)
            break;
        if (i == 0 || r.adjacency[i - 1].x != n)
            r.ranges[n].x = i;
        if (i + 1 == r.adjacency.size() || r.adjacency[i + 1].x != n)
            r.ranges[f.config.node_capacity + n].x = i + 1;
    }
    std::vector<unsigned> order(f.count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [](auto a, auto b) {
        const auto pa = schedule_priority(a), pb = schedule_priority(b);
        return pa == pb ? a > b : pa > pb;
    });
    for (auto i : order) {
        if (!r.colors[i].y)
            continue;
        const auto t = f.topology[i];
        const unsigned ids[] = {t.x, t.y, t.z, t.w};
        bool used[256]{};
        unsigned round = 1, visits = 0;
        for (auto n : ids)
            if (n != U) {
                visits += incident[n].size();
                for (auto j : incident[n])
                    if (j != i && r.colors[j].x != U) {
                        used[r.colors[j].x] = true;
                        round = std::max(round, r.colors[j].z + 1);
                    }
            }
        unsigned color = 0;
        while (color < 256 && used[color])
            ++color;
        if (color >= f.config.max_colors || round > f.config.max_rounds || visits > f.config.max_visits)
            throw std::runtime_error("Incidence reference exceeded expected fixture budget");
        r.colors[i] = {color, 1, round, 0};
        r.color_count = std::max(r.color_count, color + 1);
        r.rounds = std::max(r.rounds, round);
        ++r.writable;
    }
    return r;
}
} // namespace fidgets::tests
