#pragma once
#include "physics_engine/compute/primitives.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace fidgets::tests {
using physics::compute::Record;
constexpr unsigned reduction_case_count = 102;
inline Record pack(std::array<float, 4> value) {
    Record bits;
    std::memcpy(&bits, value.data(), sizeof(bits));
    return bits;
}
inline std::array<float, 4> unpack(Record bits) {
    std::array<float, 4> value;
    std::memcpy(value.data(), &bits, sizeof(bits));
    return value;
}
struct ReductionCase {
    unsigned capacity = 0, count = 0, error = 0, initial_error = 0;
    std::vector<Record> keys, values;
};
inline ReductionCase reduction_case(unsigned c) {
    const unsigned variant=c/34;
    c%=34;
    const unsigned counts[] = {0,     1,   127, 128, 129, 16383, 16384, 16385, 65537, 65537, 65537, 65537,
                               65537, 129, 129, 129, 129, 129,   129,   65538, 65537, 65536, 129,   130,
                               65537, 1,   129, 129, 2,   2,     2,     2,     2,     2};
    static_assert(sizeof(counts) / sizeof(counts[0]) == 34);
    ReductionCase f;
    f.count = counts[c];
    f.capacity = c <= 4 ? std::max(1u, f.count) : 65537;
    if(variant){f.capacity=variant==1?2048:16384;f.count=c==19?f.capacity+1:std::min(f.count,f.capacity);}
    f.initial_error = c == 18 ? 128u : 0u;
    f.error = c == 14 || c == 22   ? 4
              : c == 15 || c == 16 ? 8
              : c == 17 || c == 23 ? 16
              : c == 19            ? 1
              : c == 27            ? 28
              : c == 29 || c == 33 ? 16
                                   : f.initial_error;
    f.keys.resize(f.capacity, {0xffffffffu, 0xffffffffu, 0, 0});
    f.values.resize(f.capacity, {0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u});
    const unsigned n = std::min(f.count, f.capacity);
    for (unsigned i = 0; i < n; ++i) {
        unsigned index = c == 23 ? i : c == 25 ? f.capacity - 1 : (i * 17u) % n;
        unsigned key = i / 129u;
        if (c <= 4 || c == 8 || c == 17 || c == 23 || c == 24 || c == 27 || c >= 28)
            key = 0xffffffffu;
        if (c == 9 || c == 26)
            key = i % 7u;
        if (c == 10)
            key = 0xffffffffu - i;
        if (c == 11)
            key = (i < 127 ? 0 : i < 129 ? 1 : i < 16383 ? 2 : i < 16385 ? 3 : 4);
        if (c == 12)
            key = (i * 1664525u + 1013904223u) % 257u;
        if (c == 20)
            key = i % 13u;
        if (c == 21)
            key = (index / 2u) % 61u + (index % 2u);
        std::array<float, 4> value = {float(int(index % 257u) - 128) / 97.0f,
                                      float(int(index % 61u) - 30) / 31.0f,
                                      float(int((index * 13u) % 101u) - 50) / 113.0f, .125f};
        if (c == 17 || c == 27)
            value = {3.0e38f, 0, 0, 0};
        if (c == 20)
            value[0] = (index % 4u < 2u ? 1000.0f : -1000.0f) + float(index % 7u) / 8192.0f;
        if (c == 21) {
            const auto p = index / 2u;
            const float sign = index % 2u ? -1.0f : 1.0f;
            value = {sign * float(int(p % 257u) - 128) / 97.0f, sign * float(int(p % 61u) - 30) / 31.0f,
                     sign * float(int((p * 13u) % 101u) - 50) / 113.0f, sign * .125f};
        }
        if (c == 23)
            value = {index == 0 || index == 128 ? 3.0e38f : index == 129 ? -3.0e38f : 0.0f, 0, 0, 0};
        if (c == 24)
            value = {index == 0 ? std::numeric_limits<float>::max() : 0.0f, 0, 0, 0};
        if (c == 26)
            value = {0, 0, 0, 0};
        if (c == 28)
            value = {std::numeric_limits<float>::max() * .5f, 0, 0, 0};
        if (c == 29)
            value = {index == 0 ? std::numeric_limits<float>::max() : std::ldexp(1.0f, 103), 0, 0, 0};
        if (c == 30)
            value = {index == 0 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max(), 0,
                     0, 0};
        f.values[index] = pack(value);
        if (c == 31)
            f.values[index] = {1, 0x7fffffu, 0x80000001u, 0x807fffffu};
        if (c == 32)
            f.values[index] = {index == 0 ? 0x00800000u : 0x80800001u, 0, 0, 0};
        if (c == 33)
            f.values[index] = {index == 0 ? 0x7f7fffffu : 0x00800000u, 0, 0, 0};
        f.keys[i] = {key, index, 0, 1};
    }
    if (c == 14)
        f.keys[n - 1].y = f.capacity;
    if (c == 22)
        f.keys[n - 1].y = 0xffffffffu;
    if (c == 15 || c == 16)
        f.values[f.keys[n - 1].y].z = c == 15 ? 0x7fc00000u : 0xff800000u;
    if (c == 27) {
        f.keys[0].y = f.capacity;
        f.values[f.keys[1].y].z = 0x7fc00000u;
    }
    return f;
}
struct ExpectedSegment {
    Record descriptor;
    std::array<double, 4> sum{}, magnitude{};
};
inline std::vector<ExpectedSegment> reduction_reference(const ReductionCase &f, bool sorted) {
    if (f.error)
        return {};
    auto keys = f.keys;
    keys.resize(f.count);
    if (sorted)
        std::stable_sort(keys.begin(), keys.end(), [](auto a, auto b) { return a.x < b.x; });
    std::vector<ExpectedSegment> result;
    for (unsigned i = 0; i < f.count; ++i) {
        if (i == 0 || keys[i].x != keys[i - 1].x)
            result.push_back({{keys[i].x, i, 0, 0}, {}, {}});
        auto &segment = result.back();
        ++segment.descriptor.z;
        auto value = unpack(f.values[keys[i].y]);
        for (unsigned k = 0; k < 4; ++k) {
            if (std::abs(value[k]) < std::numeric_limits<float>::min())
                value[k] = 0;
            segment.sum[k] += value[k];
            segment.magnitude[k] += std::abs(double(value[k]));
        }
    }
    return result;
}
} // namespace fidgets::tests
