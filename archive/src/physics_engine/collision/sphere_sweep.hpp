#pragma once
#include "triangle.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fidgets::physics {
enum class SweepStatus { miss, hit, unresolved };
struct SphereSweep {
    SweepStatus status = SweepStatus::miss;
    float time = 0;
    TrianglePoint surface;
    avbd::float3 normal{};
    int iterations = 0;
};
inline bool swept_bounds_overlap(avbd::float3 a, avbd::float3 b, float radius,
                                 const std::array<avbd::float3, 3> &initial,
                                 const std::array<avbd::float3, 3> &final) {
    for (int axis = 0; axis < 3; ++axis) {
        float lo = initial[0][axis], hi = lo;
        for (int i = 0; i < 3; ++i) {
            lo = std::min({lo, initial[i][axis], final[i][axis]});
            hi = std::max({hi, initial[i][axis], final[i][axis]});
        }
        if (std::max(a[axis], b[axis]) + radius < lo || std::min(a[axis], b[axis]) - radius > hi)
            return false;
    }
    return true;
}
// Bounded conservative advancement for LINEAR centre/vertex trajectories. At
// each sample, the closest-point normal separates the sphere and the entire
// triangle. Advance only while all three affine support-plane gaps stay positive.
// Float geometry uses a spatial tolerance; this is not an exact interval predicate.
inline SphereSweep sweep_sphere_triangle(avbd::float3 start, avbd::float3 end,
                                         const std::array<avbd::float3, 3> &initial,
                                         const std::array<avbd::float3, 3> &final, float radius,
                                         int max_iterations = 64) {
    using namespace avbd;
    auto finite = [](float3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
    if (!finite(start) || !finite(end) || !std::isfinite(radius) || radius <= 0 || max_iterations < 1 ||
        max_iterations > 1024)
        throw std::invalid_argument("Invalid sphere sweep");
    for (int i = 0; i < 3; ++i)
        if (!finite(initial[i]) || !finite(final[i]))
            throw std::invalid_argument("Invalid swept triangle");
    const float tolerance = std::max(1e-6f, radius * 1e-4f);
    SphereSweep result;
    if (!swept_bounds_overlap(start, end, radius + tolerance, initial, final))
        return result;
    auto motion = end - start;
    double time = 0;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        std::array<float3, 3> vertices;
        for (int i = 0; i < 3; ++i)
            vertices[i] = initial[i] + (final[i] - initial[i]) * float(time);
        auto centre = start + motion * float(time);
        auto closest = closest_triangle(centre, vertices);
        auto delta = centre - closest.point;
        float distance = length(delta);
        result.time = float(time);
        result.surface = closest;
        result.iterations = iteration + 1;
        if (!std::isfinite(distance)) {
            result.status = SweepStatus::unresolved;
            return result;
        }
        auto normal =
            distance > 1e-7f ? delta / distance : cross(vertices[1] - vertices[0], vertices[2] - vertices[0]);
        float normal_length = length(normal);
        result.normal = normal_length > 1e-7f ? normal / normal_length : float3{0, 0, 1};
        if (distance <= radius + tolerance) {
            result.status = SweepStatus::hit;
            return result;
        }
        double advance = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 3; ++i) {
            double rate = dot(result.normal, motion - (final[i] - initial[i]));
            double gap = dot(result.normal, centre - vertices[i]) - radius - tolerance * .5;
            // Do not interpret an invalid separating plane or overflow as a
            // miss, even if every computed closing rate is non-negative.
            if (!(gap > 0) || !std::isfinite(gap) || !std::isfinite(rate)) {
                result.status = SweepStatus::unresolved;
                return result;
            }
            if (rate < 0) {
                advance = std::min(advance, gap / -rate);
            }
        }
        if (advance > 1 - time) {
            result.status = SweepStatus::miss;
            return result;
        }
        const double next = time + .9 * advance;
        if (!(next > time) || !std::isfinite(next)) {
            result.status = SweepStatus::unresolved;
            return result;
        }
        time = next;
    }
    result.status = SweepStatus::unresolved;
    return result;
}
} // namespace fidgets::physics
