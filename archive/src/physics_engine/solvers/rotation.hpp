#pragma once
#include "../step_failure.hpp"
#include "maths.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace fidgets::physics {
namespace rotation_detail {
using Matrix = std::array<std::array<double, 3>, 3>;
inline Matrix matrix(avbd::quat q) {
    const double x = q.x, y = q.y, z = q.z, w = q.w, norm = x * x + y * y + z * z + w * w;
    if (!std::isfinite(norm) || norm <= 0)
        throw StepRejected(StepFailure::nonfinite, "Invalid angular orientation");
    const double s = 2 / norm;
    return {{{1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)},
             {s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)},
             {s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)}}};
}
inline avbd::float3 apply(avbd::float3 principal, avbd::quat q, avbd::float3 v, bool inverse) {
    const auto r = matrix(q);
    std::array<double, 3> local{}, world{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            local[i] += r[j][i] * v[j];
        local[i] = inverse ? local[i] / principal[i] : local[i] * principal[i];
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            world[i] += r[i][j] * local[j];
    return {float(world[0]), float(world[1]), float(world[2])};
}
} // namespace rotation_detail
inline avbd::float3 inertia_multiply(avbd::float3 principal, avbd::quat q, avbd::float3 omega) {
    return rotation_detail::apply(principal, q, omega, false);
}
inline avbd::float3 inverse_inertia_multiply(avbd::float3 principal, avbd::quat q, avbd::float3 momentum) {
    return rotation_detail::apply(principal, q, momentum, true);
}
inline avbd::float3x3 world_inertia(avbd::float3 principal, avbd::quat q) {
    const auto r = rotation_detail::matrix(q);
    avbd::float3x3 result{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double value = 0;
            for (int k = 0; k < 3; ++k)
                value += r[i][k] * principal[k] * r[j][k];
            result[i][j] = float(value);
        }
    return result;
}
inline avbd::float3 rotation_error(avbd::quat a, avbd::quat b) {
    // Stable 2*vec(a*inverse(b)), choosing the equivalent shortest quaternion.
    // Paired double products give exactly zero for identical input orientations.
    const double norm = double(b.x) * b.x + double(b.y) * b.y + double(b.z) * b.z + double(b.w) * b.w;
    const double sign =
        double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z + double(a.w) * b.w < 0 ? -1 : 1;
    const double scale = 2 * sign / norm;
    return {
        float(scale * ((double(a.x) * b.w - double(a.w) * b.x) + (double(a.z) * b.y - double(a.y) * b.z))),
        float(scale * ((double(a.y) * b.w - double(a.w) * b.y) + (double(a.x) * b.z - double(a.z) * b.x))),
        float(scale * ((double(a.z) * b.w - double(a.w) * b.z) + (double(a.y) * b.x - double(a.x) * b.y)))};
}

// Free Euler-top prediction: implicit midpoint in body coordinates followed by
// the matching Cayley orientation reconstruction. Body midpoint alone is not a
// world angular-momentum conservation algorithm. Newton's solve is bounded; a
// failed solve or excessive angular travel asks the world to retry a smaller dt.
inline avbd::quat predict_rotation(avbd::float3 principal, avbd::quat q, avbd::float3 omega, float dt) {
    const auto rotation = rotation_detail::matrix(q);
    std::array<double, 3> initial{}, inertia{principal.x, principal.y, principal.z};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            initial[i] += rotation[j][i] * omega[j];
    auto end = initial;
    double magnitude = 0;
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(initial[i]) || !std::isfinite(inertia[i]) || inertia[i] <= 0 ||
            !std::isfinite(dt) || dt <= 0)
            throw StepRejected(StepFailure::nonfinite, "Invalid angular prediction state");
        magnitude += initial[i] * initial[i];
    }
    if (double(dt) * std::sqrt(magnitude) > .5)
        throw StepRejected(StepFailure::angular_prediction,
                           "Angular travel exceeds half a radian per substep");
    const double tolerance = 1e-11 * std::max(1., std::sqrt(magnitude));
    bool converged = false;
    std::array<double, 3> mid{};
    for (int iteration = 0; iteration < 9; ++iteration) {
        for (int i = 0; i < 3; ++i)
            mid[i] = (initial[i] + end[i]) * .5;
        double matrix[3][4]{};
        double error = 0;
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            const double factor = double(dt) * (inertia[k] - inertia[j]) / inertia[i];
            double residual = end[i] - initial[i] + factor * mid[j] * mid[k];
            error = std::max(error, std::abs(residual));
            matrix[i][i] = 1;
            matrix[i][j] = factor * mid[k] * .5;
            matrix[i][k] = factor * mid[j] * .5;
            matrix[i][3] = -residual;
        }
        if (error <= tolerance) {
            converged = true;
            break;
        }
        if (iteration == 8)
            break;
        // Pivoted solve: the Euler Jacobian is generally NOT symmetric positive definite.
        for (int column = 0; column < 3; ++column) {
            int pivot = column;
            for (int row = column + 1; row < 3; ++row)
                if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column]))
                    pivot = row;
            if (!std::isfinite(matrix[pivot][column]) || std::abs(matrix[pivot][column]) < 1e-14)
                throw StepRejected(StepFailure::angular_prediction, "Singular angular prediction Jacobian");
            for (int j = column; j < 4; ++j)
                std::swap(matrix[column][j], matrix[pivot][j]);
            for (int row = column + 1; row < 3; ++row) {
                double scale = matrix[row][column] / matrix[column][column];
                for (int j = column; j < 4; ++j)
                    matrix[row][j] -= scale * matrix[column][j];
            }
        }
        std::array<double, 3> correction{};
        for (int row = 2; row >= 0; --row) {
            double value = matrix[row][3];
            for (int j = row + 1; j < 3; ++j)
                value -= matrix[row][j] * correction[j];
            correction[row] = value / matrix[row][row];
            end[row] += correction[row];
        }
    }
    double travel = double(dt) * std::sqrt(mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]);
    if (!converged || !std::isfinite(travel) || travel > .5)
        throw StepRejected(StepFailure::angular_prediction,
                           "Angular midpoint prediction failed its accuracy budget");
    std::array<double, 3> world_average{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            world_average[i] += rotation[i][j] * mid[j];
    return q + avbd::float3{float(world_average[0]), float(world_average[1]), float(world_average[2])} * dt;
}
} // namespace fidgets::physics
