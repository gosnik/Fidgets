#pragma once
#include "physics_engine/compute/dem_history.hpp"
#include "dem_contact_fixture.hpp"
#include <map>
namespace fidgets::tests {
constexpr unsigned dem_history_case_count = 30;
struct DemHistoryCase {
    unsigned capacity = 0, visits = 4096, error = 0, initial_count = 0, next_count = 0;
    std::vector<Record> initial_keys, next_keys, kinematics, next_kinematics, materials, saved, matched,
        expected_keys, initial_saved;
    Record settings{}, initial_meta{}, next_meta{};
};
inline std::array<unsigned, 12> dem_history_key(const std::vector<Record> &keys, unsigned i) {
    std::array<unsigned, 12> key{};
    std::memcpy(key.data(), &keys[3 * i], 48);
    return key;
}
inline DemHistoryCase dem_history_case(unsigned c, unsigned op) {
    DemHistoryCase f;
    f.capacity = op == 0 ? 2 : op == 1 ? 129 : 257;
    const unsigned n = f.capacity, absent = UINT32_MAX;
    f.initial_count = f.next_count = c == 0 ? 0 : n;
    f.settings = pack({.001f, 0, 0, 0});
    f.error = c == 9 || c == 11 || c == 12 || c == 13 ? 4
              : c == 14 || c == 15                    ? 8
              : c == 16                               ? 4194304
              : c == 17 || c == 18 || c == 27         ? 1
              : c == 20                               ? 128
                                                      : 0;
    f.visits = c == 20 ? 1 : 4096;
    for (unsigned i = 0; i < n; ++i) {
        unsigned id = (c == 19 || c == 20) && i < 2 ? (i == 0 ? 32173u : 36550u) : i;
        f.initial_keys.push_back({2 * id, 1, 0, 2 * id + 1});
        f.initial_keys.push_back({1, absent, absent, absent});
        f.initial_keys.push_back({});
        if (c == 7) {
            f.initial_keys[3 * i].z = 1;
            f.initial_keys[3 * i + 1].y = 5;
        }
        if (c == 8 || c == 22) {
            f.initial_keys[3 * i].z = 2;
            f.initial_keys[3 * i + 1] = {1, 0, 1, 2};
        }
        if (c == 28) {
            f.initial_keys[3 * i].y = UINT32_MAX;
            f.initial_keys[3 * i + 1].x = UINT32_MAX;
        }
        f.kinematics.push_back(pack({0, 0, 1, .01f}));
        f.kinematics.push_back(pack({.02f + float(i) * .0001f, 0, -.1f, 0}));
        f.materials.push_back(pack({1000, 400, 2, 1}));
        f.materials.push_back(pack({.6f, 0, 0, 0}));
    }
    f.next_keys = f.initial_keys;
    f.next_kinematics = f.kinematics;
    for (unsigned i = 0; i < n; ++i) {
        if (c == 2 || c == 19 || c == 20)
            for (unsigned k = 0; k < 3; ++k)
                f.next_keys[3 * i + k] = f.initial_keys[3 * (n - 1 - i) + k];
        if (c == 3 && i % 2 == 0) {
            f.next_keys[3 * i].x += 100000;
            f.next_keys[3 * i].w += 100000;
        }
        if (c == 4)
            f.next_keys[3 * i].y++;
        if (c == 5)
            f.next_keys[3 * i + 1].x++;
        if (c == 6) {
            f.next_kinematics[2 * i] = pack({1, 0, 0, .01f});
            f.next_kinematics[2 * i + 1] = pack({0, 0, 0, 0});
        }
        if (c == 7)
            f.next_keys[3 * i + 1].y = 6;
        if (c == 8)
            f.next_keys[3 * i + 2].x = 1;
        if (c == 21)
            f.next_keys[3 * i].z = 1;
        if (c == 22)
            f.next_keys[3 * i + 1].w = 3;
        if (c == 26 && i == n - 1) {
            f.next_keys[3 * i].x += 100000;
            f.next_keys[3 * i].w += 100000;
        }
    }
    if (c == 9)
        for (unsigned k = 0; k < 3; ++k)
            f.next_keys[3 + k] = f.next_keys[k];
    if (c == 10) {
        f.next_count = n / 2;
        for (unsigned i = 3 * f.next_count; i < 3 * n; ++i)
            f.next_keys[i] = {0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff};
    }
    if (c == 11)
        f.next_keys[3 * (n - 1)].y = 0;
    if (c == 12)
        f.next_keys[3 * (n - 1) + 2].y = 1;
    if (c == 13)
        f.next_keys[3 * (n - 1)].z = 3;
    if (c == 23)
        f.next_count = 0;
    f.initial_meta = {n, f.initial_count, 0, 0xabcdu};
    f.next_meta = {c == 18 ? n + 1 : n, c == 17 ? n + 1 : f.next_count, c == 14 ? 8u : 0u, 0xabcdu};
    f.initial_saved.resize(2 * n);
    f.saved.resize(2 * n);
    f.matched.resize(2 * n);
    f.expected_keys.resize(3 * n);
    std::map<std::array<unsigned, 12>, physics::DemHistory> previous;
    const auto evaluate = [&](unsigned i, const std::vector<Record> &kin, physics::DemHistory h) {
        auto a = unpack(kin[2 * i]), b = unpack(kin[2 * i + 1]);
        return physics::evaluate_dem_contact({1000, 400, 2, 1, .6f},
                                    {{a[0], a[1], a[2]}, {b[0], b[1], b[2]}, a[3], b[3]}, h, .001f)
            .history;
    };
    const auto put = [](std::vector<Record> &out, unsigned i, physics::DemHistory h) {
        out[2 * i] = pack({h.normal.x, h.normal.y, h.normal.z, 0});
        out[2 * i].w = h.active ? 1 : 0;
        out[2 * i + 1] = pack({h.displacement.x, h.displacement.y, h.displacement.z, 0});
    };
    for (unsigned i = 0; i < f.initial_count; ++i) {
        auto h = evaluate(i, f.kinematics, {});
        previous.emplace(dem_history_key(f.initial_keys, i), h);
        put(f.initial_saved, i, h);
    }
    if (c == 24)
        previous.clear();
    if (f.error) {
        f.saved = f.initial_saved;
        for (unsigned i = 0; i < 3 * f.initial_count; ++i)
            f.expected_keys[i] = f.initial_keys[i];
    } else
        for (unsigned i = 0; i < f.next_count; ++i) {
            auto it = previous.find(dem_history_key(f.next_keys, i));
            auto h = it == previous.end() ? physics::DemHistory{} : it->second;
            put(f.matched, i, h);
            put(f.saved, i, evaluate(i, f.next_kinematics, h));
            for (unsigned k = 0; k < 3; ++k)
                f.expected_keys[3 * i + k] = f.next_keys[3 * i + k];
        }
    return f;
}
} // namespace fidgets::tests
