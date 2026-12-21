#pragma once
#include "maths.h"

namespace fidgets::physics {
inline avbd::float3 tangent(avbd::float3 v, avbd::float3 normal) { return v - normal * avbd::dot(v, normal); }
// Isotropic Coulomb disk, shared by the two proximal solves and interface dual.
inline avbd::float3 friction_disk(avbd::float3 v, float radius) {
    if (radius <= 0)
        return {};
    float length = avbd::length(v);
    return length > radius ? v * (radius / length) : v;
}
} // namespace fidgets::physics
