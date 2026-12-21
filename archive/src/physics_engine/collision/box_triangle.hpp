#pragma once
#include "triangle.hpp"
#include <cstdint>
#include <limits>
#include <vector>

namespace fidgets::physics {
struct BoxTriangleContact {
    avbd::float3 local_point{}, normal{};
    TrianglePoint surface;
    std::uint32_t rigid_feature = 0;
    float gap = 0;
};
struct BoxTriangleManifold {
    std::vector<BoxTriangleContact> contacts;
    bool unresolved = false;
};
namespace box_triangle_detail {
using V = std::array<double, 3>;
inline V operator+(V a, V b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V operator-(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V operator*(V a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V cross(V a, V b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline V convert(avbd::float3 p) { return {p.x, p.y, p.z}; }
inline avbd::float3 convert(V p) { return {float(p[0]), float(p[1]), float(p[2])}; }
struct Pair {
    V box, triangle, weights;
};
inline Pair vertex_triangle(V p, const std::array<V, 3> &t) {
    Pair best{p, t[0], {1, 0, 0}};
    double distance = dot(p - t[0], p - t[0]);
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        V e = t[j] - t[i];
        double length = dot(e, e), s = length > 0 ? std::clamp(dot(p - t[i], e) / length, 0., 1.) : 0;
        V q = t[i] + e * s;
        double d = dot(p - q, p - q);
        if (d < distance) {
            distance = d;
            best = {p, q, {0, 0, 0}};
            best.weights[i] = 1 - s;
            best.weights[j] = s;
        }
    }
    V e = t[1] - t[0], f = t[2] - t[0], d = p - t[0];
    double a = dot(e, e), b = dot(e, f), c = dot(f, f), det = a * c - b * b;
    if (det > 1e-14 * a * c) {
        double u = (c * dot(d, e) - b * dot(d, f)) / det, v = (a * dot(d, f) - b * dot(d, e)) / det;
        if (u >= 0 && v >= 0 && u + v <= 1)
            best = {p, t[0] + e * u + f * v, {1 - u - v, u, v}};
    }
    return best;
}
inline Pair edge_edge(V p, V q, V a, V b, int edge) {
    V d = q - p, e = b - a, r = p - a;
    double dd = dot(d, d), ee = dot(e, e), de = dot(d, e), dr = dot(d, r), er = dot(e, r);
    double s = 0, t = 0;
    if (dd > 0) {
        double det = dd * ee - de * de;
        s = det > 1e-14 * dd * ee ? std::clamp((de * er - ee * dr) / det, 0., 1.) : 0;
    }
    if (ee > 0) {
        t = (de * s + er) / ee;
        if (t < 0) {
            t = 0;
            s = dd > 0 ? std::clamp(-dr / dd, 0., 1.) : 0;
        } else if (t > 1) {
            t = 1;
            s = dd > 0 ? std::clamp((de - dr) / dd, 0., 1.) : 0;
        }
    } else
        s = dd > 0 ? std::clamp(-dr / dd, 0., 1.) : 0;
    Pair result{p + d * s, a + e * t, {0, 0, 0}};
    result.weights[edge] = 1 - t;
    result.weights[(edge + 1) % 3] = t;
    return result;
}
} // namespace box_triangle_detail

// Discrete oriented-box / closed two-sided triangle query. SAT finds the minimum
// translation for overlaps. Closest feature pairs at that separating pose recover
// the contact polygon; points are then mapped back onto the ORIGINAL box.
// Near separated pairs use true feature distances, not SAT's distance lower bound.
// This is engine-owned code; the reference AVBD narrowphase is unchanged.
inline BoxTriangleManifold box_triangle(avbd::float3 centre, avbd::quat rotation, avbd::float3 half,
                                        const std::array<avbd::float3, 3> &triangle, float margin = .01f) {
    using namespace box_triangle_detail;
    BoxTriangleManifold result;
    const double norm = double(rotation.x) * rotation.x + double(rotation.y) * rotation.y +
                        double(rotation.z) * rotation.z + double(rotation.w) * rotation.w;
    if (!std::isfinite(norm) || std::abs(norm - 1) > 1e-4) {
        result.unresolved = true;
        return result;
    }
    const V h = convert(half);
    std::array<V, 3> tri;
    double scale = std::max({h[0], h[1], h[2]});
    for (int i = 0; i < 3; ++i) {
        tri[i] = convert(avbd::rotate(avbd::conjugate(rotation), triangle[i] - centre));
        for (double x : tri[i]) {
            if (!std::isfinite(x)) {
                result.unresolved = true;
                return result;
            }
            scale = std::max(scale, std::abs(x));
        }
    }
    if (!std::isfinite(margin) || margin < 0 || !std::isfinite(scale) || h[0] <= 0 || h[1] <= 0 ||
        h[2] <= 0) {
        result.unresolved = true;
        return result;
    }
    const double epsilon = 1e-9 * std::max(scale, 1e-6);
    double gap = -std::numeric_limits<double>::infinity();
    V normal{};
    auto axis = [&](V n) {
        double len = std::sqrt(dot(n, n));
        if (len <= 1e-30)
            return;
        n = n * (1 / len);
        double radius = std::abs(n[0]) * h[0] + std::abs(n[1]) * h[1] + std::abs(n[2]) * h[2];
        double lo = dot(n, tri[0]), hi = lo;
        for (int i = 1; i < 3; ++i) {
            double p = dot(n, tri[i]);
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
        double positive = -radius - hi, negative = lo - radius;
        double separation = std::max(positive, negative);
        if (separation > gap) {
            gap = separation;
            normal = n * (positive >= negative ? 1 : -1);
        }
    };
    const V face = cross(tri[1] - tri[0], tri[2] - tri[0]);
    axis(face); // Prefer the triangle plane on ties.
    for (int i = 0; i < 3; ++i) {
        V unit{};
        unit[i] = 1;
        axis(unit);
        for (int j = 0; j < 3; ++j)
            axis(cross(unit, tri[(j + 1) % 3] - tri[j]));
    }
    if (gap > margin)
        return result;
    const bool overlap = gap <= 0;
    const V shift = overlap ? normal * (-gap) : V{};
    std::array<V, 8> vertices;
    for (int i = 0; i < 8; ++i)
        vertices[i] = V{(i & 1) ? h[0] : -h[0], (i & 2) ? h[1] : -h[1], (i & 4) ? h[2] : -h[2]} + shift;
    std::vector<Pair> candidates;
    for (auto p : vertices)
        candidates.push_back(vertex_triangle(p, tri));
    for (int i = 0; i < 3; ++i) {
        V q = tri[i] - shift;
        for (int k = 0; k < 3; ++k)
            q[k] = std::clamp(q[k], -h[k], h[k]);
        Pair pair{q + shift, tri[i], {0, 0, 0}};
        pair.weights[i] = 1;
        candidates.push_back(pair);
    }
    for (int i = 0; i < 8; ++i)
        for (int axis = 0; axis < 3; ++axis)
            if (!(i & (1 << axis)))
                for (int edge = 0; edge < 3; ++edge)
                    candidates.push_back(edge_edge(vertices[i], vertices[i | (1 << axis)], tri[edge],
                                                   tri[(edge + 1) % 3], edge));
    double closest = std::numeric_limits<double>::infinity();
    for (const auto &p : candidates)
        closest = std::min(closest, std::sqrt(dot(p.box - p.triangle, p.box - p.triangle)));
    if (overlap && closest > epsilon * 8) {
        result.unresolved = true;
        return result;
    }
    if (!overlap && closest > margin)
        return result;
    for (const auto &pair : candidates) {
        V delta = pair.box - pair.triangle;
        double distance = std::sqrt(dot(delta, delta));
        if (distance > closest + epsilon * 8)
            continue;
        V local = pair.box - shift;
        std::uint32_t feature = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(local[axis] + h[axis]) <= epsilon * 16)
                feature |= 1u << (axis * 2);
            if (std::abs(local[axis] - h[axis]) <= epsilon * 16)
                feature |= 2u << (axis * 2);
        }
        if (!feature)
            continue; // Only actual box-boundary witnesses are contacts.
        V n = overlap || distance <= epsilon ? normal : delta * (1 / distance);
        BoxTriangleContact contact;
        contact.local_point = convert(local);
        contact.normal = avbd::rotate(rotation, convert(n));
        contact.rigid_feature = feature;
        contact.gap = float(overlap ? gap : distance);
        contact.surface.weights = {float(pair.weights[0]), float(pair.weights[1]), float(pair.weights[2])};
        for (int i = 0; i < 3; ++i)
            contact.surface.point += triangle[i] * contact.surface.weights[i];
        bool duplicate = false;
        for (const auto &c : result.contacts)
            if (avbd::lengthSq(c.local_point - contact.local_point) <= float(epsilon * epsilon * 256))
                duplicate = true;
        if (!duplicate)
            result.contacts.push_back(contact);
    }
    if (result.contacts.empty()) {
        result.unresolved = true;
        return result;
    }
    // Bounded spatial coverage, with deterministic feature order on equal distances.
    std::sort(result.contacts.begin(), result.contacts.end(), [](const auto &a, const auto &b) {
        if (a.rigid_feature != b.rigid_feature)
            return a.rigid_feature < b.rigid_feature;
        for (int i = 0; i < 3; ++i)
            if (a.local_point[i] != b.local_point[i])
                return a.local_point[i] < b.local_point[i];
        return false;
    });
    if (result.contacts.size() > 4) {
        auto all = std::move(result.contacts);
        result.contacts.clear();
        result.contacts.push_back(all.front());
        all.erase(all.begin());
        while (result.contacts.size() < 4) {
            std::size_t best = 0;
            float coverage = -1;
            for (std::size_t i = 0; i < all.size(); ++i) {
                float nearest = INFINITY;
                for (const auto &c : result.contacts)
                    nearest = std::min(nearest, avbd::lengthSq(c.local_point - all[i].local_point));
                // Local witnesses are FP32. Preserve feature order for coverage
                // ties within roundoff, including uniformly scaled manifolds.
                const float tie = 1e-5f * std::max(nearest, coverage);
                if (nearest > coverage + tie) {
                    coverage = nearest;
                    best = i;
                }
            }
            result.contacts.push_back(all[best]);
            all.erase(all.begin() + best);
        }
    }
    return result;
}
} // namespace fidgets::physics
