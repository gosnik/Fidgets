#pragma once
#include "maths.h"
#include <algorithm>
#include <array>

namespace fidgets::physics {
struct TrianglePoint {
    avbd::float3 point{};
    std::array<float, 3> weights{};
};
// Closest point on a closed triangle, including its boundary. Segment candidates
// also give a defined result when a simulated triangle temporarily collapses.
inline TrianglePoint closest_triangle(avbd::float3 p, const std::array<avbd::float3, 3> &v) {
    // Compute projection predicates and distances in double precision. Near an
    // edge, float Gram determinants can select a point whose normal does not
    // separate the triangle, invalidating conservative sweep advancement.
    using Vector = std::array<double, 3>;
    auto difference = [](avbd::float3 a, avbd::float3 b) -> Vector {
        return {double(a.x) - b.x, double(a.y) - b.y, double(a.z) - b.z};
    };
    auto dot = [](const Vector &a, const Vector &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    TrianglePoint result{v[0], {1, 0, 0}};
    auto initial_delta = difference(p, v[0]);
    double best = dot(initial_delta, initial_delta);
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        auto edge = difference(v[j], v[i]), delta = difference(p, v[i]);
        double len2 = dot(edge, edge);
        double t = len2 > 0 ? std::clamp(dot(delta, edge) / len2, 0., 1.) : 0;
        Vector residual;
        avbd::float3 q;
        for (int axis = 0; axis < 3; ++axis) {
            residual[axis] = delta[axis] - edge[axis] * t;
            q[axis] = float(double(v[i][axis]) + edge[axis] * t);
        }
        double distance = dot(residual, residual);
        if (distance < best) {
            best = distance;
            result = {q, {0, 0, 0}};
            result.weights[i] = float(1 - t);
            result.weights[j] = float(t);
        }
    }
    auto e0 = difference(v[1], v[0]), e1 = difference(v[2], v[0]), delta = difference(p, v[0]);
    double a = dot(e0, e0), b = dot(e0, e1), c = dot(e1, e1);
    double determinant = a * c - b * b;
    if (determinant > 1e-14 * a * c) {
        double d = dot(delta, e0), e = dot(delta, e1);
        double w1 = (c * d - b * e) / determinant, w2 = (a * e - b * d) / determinant;
        if (w1 >= 0 && w2 >= 0 && w1 + w2 <= 1) {
            avbd::float3 q;
            for (int axis = 0; axis < 3; ++axis)
                q[axis] = float(double(v[0][axis]) + e0[axis] * w1 + e1[axis] * w2);
            // An interior plane projection is necessarily closest. Comparing
            // nearly equal rounded distances can wrongly choose an edge.
            result = {q, {float(1 - w1 - w2), float(w1), float(w2)}};
        }
    }
    return result;
}
} // namespace fidgets::physics
