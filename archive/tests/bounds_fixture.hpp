#pragma once
#include "physics_engine/compute/bounds.hpp"
#include "reduction_fixture.hpp"
#include <limits>

namespace fidgets::tests {
constexpr unsigned bounds_case_count = 41;
struct BoundsCase {
    physics::compute::BoundsConfig config;
    unsigned count = 0, samples = 0, error = 0, initial_error = 0;
    std::vector<Record> proxies, geometry, current, previous;
};
inline BoundsCase bounds_case(unsigned c) {
    BoundsCase f;
    f.count = c == 0                          ? 0
              : c == 10                       ? 127
              : c == 11                       ? 128
              : c == 12 || c == 15 || c == 40 ? 129
              : c == 13                       ? 16385
              : c == 14 || c == 37            ? 65537
                                              : 1;
    f.config.proxy_capacity = c == 15 ? 65537 : std::max(1u, f.count);
    f.config.sample_capacity = 3 * f.config.proxy_capacity;
    f.samples = 3 * f.count;
    f.initial_error = c == 28 ? 512 : 0;
    f.error = c == 16                                                 ? 256
              : c >= 17 && c <= 19                                    ? 4
              : (c >= 20 && c <= 25) || c == 29 || c == 31 || c == 37 ? 32
              : c == 26 || c == 27                                    ? 1
                                                                      : f.initial_error;
    const Record poison{0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
    f.proxies.resize(f.config.proxy_capacity, {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
    f.geometry.resize(f.config.proxy_capacity, poison);
    f.current.resize(2 * f.config.sample_capacity, poison);
    f.previous.resize(2 * f.config.sample_capacity, poison);
    for (unsigned i = 0; i < f.count; ++i) {
        unsigned kind = c >= 10 && c <= 15 ? i % 4
                        : c == 2 || c == 3 || c == 7 || c == 21 || c == 22 || c == 24 || c == 34 || c == 39
                            ? 1
                        : c == 4 || c == 8 || c == 18 || c == 33 || c == 38 ? 2
                        : c == 5 || c == 9 || c == 19                       ? 3
                                                                            : 0;
        bool swept = (c >= 6 && c <= 9) || c == 29 || (c >= 10 && c <= 15 && i % 7 == 0);
        f.proxies[i] = {kind | (swept ? physics::compute::swept_proxy : 0), 3 * i, 3 * i + 1, 3 * i + 2};
        f.geometry[i] = pack(kind == 1 ? std::array<float, 4>{.75f, .375f, .125f, .03125f}
                                       : std::array<float, 4>{.25f, 0, 0, .03125f});
        if (c == 40)
            f.geometry[i] = pack({.5f, 0, 0, 0});
        const float x = c == 40 ? float(i / 2) * 5 + float(i % 2) * 2 : float(i % 101) * 6;
        const float y = c == 40 ? 0 : float((i / 101) % 101) * 6, z = float(i / 10201) * 6;
        for (unsigned j = 0; j < 3; ++j) {
            auto p = pack({x + (j == 1 ? .75f : 0), y + (j == 2 ? .75f : 0), z, 0});
            f.current[3 * i + j] = p;
            auto old = unpack(p);
            old[1] -= .5f;
            f.previous[3 * i + j] = pack(old);
            f.current[f.config.sample_capacity + 3 * i + j] = pack({0, 0, 0, 1});
        }
        if (kind == 1 && c != 2)
            f.current[f.config.sample_capacity + 3 * i] = pack({.2f, -.3f, .4f, .5f});
    }
    auto &proxy = f.proxies[0];
    auto &geometry = f.geometry[0];
    auto &q = f.current[f.config.sample_capacity];
    if (c == 16)
        proxy.x = 4;
    if (c == 17)
        proxy.y = f.samples;
    if (c == 18)
        proxy.w = 0xffffffffu;
    if (c == 19)
        proxy.z = f.samples;
    if (c == 20)
        f.current[0].y = 0x7fc00000u;
    if (c == 21)
        q.z = 0x7f800000u;
    if (c == 22)
        q = {};
    if (c == 23)
        geometry.x = pack({-1, 0, 0, 0}).x;
    if (c == 24)
        geometry.z = 0;
    if (c == 25)
        geometry.w = pack({0, 0, 0, -1}).w;
    if (c == 26)
        ++f.count;
    if (c == 27)
        f.samples = f.config.sample_capacity + 1;
    if (c == 29)
        f.previous[0].x = 0x7f800000u;
    if (c == 30)
        f.previous[0] = poison;
    if (c == 31)
        f.current[0].x = 0x5e000000u;
    if (c == 32) {
        f.current[0] = {0x5d800000u, 0xdd800000u, 0, 0};
        geometry.x = 0x5d800000u;
    }
    if (c == 33) {
        for (unsigned j = 0; j < 3; ++j)
            f.current[j] = {};
        geometry = {};
    }
    if (c == 34)
        q = pack({1e30f, -2e30f, 3e30f, 4e30f});
    if (c == 35)
        geometry.w = 0x80000000u;
    if (c == 36) {
        f.current[0] = {1, 0x80000001u, 0, 0};
        geometry = {1, 0, 0, 0};
    }
    if (c == 37)
        f.current[3 * (f.count - 1)].z = 0x7fc00000u;
    if (c == 38)
        q = poison;
    if (c == 39)
        q = pack({1e-30f, -2e-30f, 3e-30f, 4e-30f});
    return f;
}
struct ReferenceBounds {
    std::array<double, 3> low{}, high{};
    double tolerance = 0;
};
inline std::vector<ReferenceBounds> bounds_reference(const BoundsCase &f, bool moved) {
    if (f.error)
        return {};
    std::vector<ReferenceBounds> result(f.count);
    for (unsigned i = 0; i < f.count; ++i) {
        const auto p = f.proxies[i];
        const auto g = unpack(f.geometry[i]);
        const unsigned kind = p.x & 255, samples = kind == 2 ? 3 : kind == 3 ? 2 : 1;
        const bool swept = p.x & physics::compute::swept_proxy;
        const unsigned indices[] = {p.y, p.z, p.w};
        auto &b = result[i];
        for (unsigned j = 0; j < samples; ++j) {
            auto v = unpack(f.current[indices[j]]), old = unpack(f.previous[indices[j]]);
            if (moved && i % 2 == 0) {
                v[0] += 1.25f;
                old[0] += 1.25f;
            }
            for (unsigned k = 0; k < 3; ++k) {
                if (j == 0)
                    b.low[k] = b.high[k] = v[k];
                else {
                    b.low[k] = std::min(b.low[k], double(v[k]));
                    b.high[k] = std::max(b.high[k], double(v[k]));
                }
                if (swept) {
                    b.low[k] = std::min(b.low[k], double(old[k]));
                    b.high[k] = std::max(b.high[k], double(old[k]));
                }
            }
        }
        std::array<double, 3> extent{};
        if (kind == 0 || kind == 3)
            extent.fill(g[0]);
        if (kind == 1 && swept)
            extent.fill(std::sqrt(double(g[0]) * g[0] + double(g[1]) * g[1] + double(g[2]) * g[2]));
        if (kind == 1 && !swept) {
            const auto fq = unpack(f.current[f.config.sample_capacity + p.y]);
            double norm = 0;
            for (auto v : fq)
                norm += double(v) * v;
            norm = std::sqrt(norm);
            double x = fq[0] / norm, y = fq[1] / norm, z = fq[2] / norm, w = fq[3] / norm;
            // Independently enumerate all eight rotated corners.
            for (unsigned corner = 0; corner < 8; ++corner) {
                double a = (corner & 1 ? 1 : -1) * g[0], d = (corner & 2 ? 1 : -1) * g[1],
                       e = (corner & 4 ? 1 : -1) * g[2];
                const double dot = x * a + y * d + z * e;
                const double rotated[] = {
                    (w * w - x * x - y * y - z * z) * a + 2 * x * dot + 2 * w * (y * e - z * d),
                    (w * w - x * x - y * y - z * z) * d + 2 * y * dot + 2 * w * (z * a - x * e),
                    (w * w - x * x - y * y - z * z) * e + 2 * z * dot + 2 * w * (x * d - y * a)};
                for (unsigned k = 0; k < 3; ++k)
                    extent[k] = std::max(extent[k], std::abs(rotated[k]));
            }
        }
        double magnitude = 0, largest = 0;
        for (unsigned k = 0; k < 3; ++k) {
            magnitude = std::max({magnitude, std::abs(b.low[k]), std::abs(b.high[k])});
            extent[k] += g[3];
            largest = std::max(largest, extent[k]);
        }
        b.tolerance = (magnitude + largest) * 128 * std::numeric_limits<float>::epsilon() +
                      4 * double(std::numeric_limits<float>::min());
        for (unsigned k = 0; k < 3; ++k) {
            b.low[k] -= extent[k];
            b.high[k] += extent[k];
        }
    }
    return result;
}
} // namespace fidgets::tests
