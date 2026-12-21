#pragma once
#include "maths.h"
#include <algorithm>
#include <array>
#include <cmath>
namespace fidgets::physics {
// Least-squares rigid angular component after removing centroid translation.
// Summing all three pair differences is three times the centered normal system;
// it avoids centroid subtraction and does not privilege a face's first vertex.
// Singular/collinear geometry has no unique rigid spin and returns zero.
inline avbd::float3 triangle_angular_velocity(const std::array<avbd::float3, 3> &p,
                                              const std::array<avbd::float3, 3> &v) {
    double m[3][4]{};
    for (unsigned a = 0; a < 3; ++a) {
        const unsigned b = (a + 1) % 3;
        double e[3], dv[3], length = 0;
        for (unsigned i = 0; i < 3; ++i) {
            e[i] = double(p[b][i]) - p[a][i];
            dv[i] = double(v[b][i]) - v[a][i];
            length += e[i] * e[i];
        }
        for (unsigned i = 0; i < 3; ++i) {
            m[i][3] += e[(i + 1) % 3] * dv[(i + 2) % 3] - e[(i + 2) % 3] * dv[(i + 1) % 3];
            for (unsigned j = 0; j < 3; ++j)
                m[i][j] += (i == j ? length : 0) - e[i] * e[j];
        }
    }
    const double scale = std::max({m[0][0], m[1][1], m[2][2]});
    if (scale <= 0)
        return {};
    // Match the GPU's geometric conditioning test. Computing the planar
    // covariance determinant from area avoids subtracting nearly equal terms.
    double e[3], f[3], area2 = 0;
    for (unsigned i = 0; i < 3; ++i) {
        e[i] = double(p[1][i]) - p[0][i];
        f[i] = double(p[2][i]) - p[1][i];
    }
    for (unsigned i = 0; i < 3; ++i) {
        const double area = e[(i + 1) % 3] * f[(i + 2) % 3] - e[(i + 2) % 3] * f[(i + 1) % 3];
        area2 += area * area;
    }
    const double trace = .5 * (m[0][0] + m[1][1] + m[2][2]);
    if (3 * area2 < trace * trace * 1e-12)
        return {};
    for (unsigned k = 0; k < 3; ++k) {
        unsigned pivot = k;
        for (unsigned i = k + 1; i < 3; ++i)
            if (std::abs(m[i][k]) > std::abs(m[pivot][k]))
                pivot = i;
        if (std::abs(m[pivot][k]) < scale * 1e-12)
            return {};
        for (unsigned j = k; j < 4; ++j)
            std::swap(m[k][j], m[pivot][j]);
        for (unsigned i = k + 1; i < 3; ++i) {
            double factor = m[i][k] / m[k][k];
            for (unsigned j = k; j < 4; ++j)
                m[i][j] -= factor * m[k][j];
        }
    }
    double out[3]{};
    for (int i = 2; i >= 0; --i) {
        double x = m[i][3];
        for (int j = i + 1; j < 3; ++j)
            x -= m[i][j] * out[j];
        out[i] = x / m[i][i];
    }
    return {float(out[0]), float(out[1]), float(out[2])};
}
} // namespace fidgets::physics
