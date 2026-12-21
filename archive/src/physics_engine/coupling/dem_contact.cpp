#include "dem_contact.hpp"
#include "../step_failure.hpp"
#include "friction.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fidgets::physics {
namespace {
bool finite(avbd::float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
avbd::float3 transport(const DemHistory &old, avbd::float3 normal, float twist) {
    if (!old.active)
        return {};
    if (!finite(old.normal) || !finite(old.displacement) ||
        std::abs(avbd::lengthSq(old.normal) - 1) > 1e-4f ||
        std::abs(avbd::dot(old.normal, old.displacement)) > 1e-5f * (1 + avbd::length(old.displacement)))
        throw StepRejected(StepFailure::nonfinite, "Invalid DEM tangential history");
    const float cosine = std::clamp(avbd::dot(old.normal, normal), -1.f, 1.f);
    if (cosine < -.999f)
        throw StepRejected(StepFailure::angular_prediction, "DEM contact normal reversed within an interval");
    const auto axis = avbd::cross(old.normal, normal);
    auto value = old.displacement + avbd::cross(axis, old.displacement) +
                 avbd::cross(axis, avbd::cross(axis, old.displacement)) / (1 + cosine);
    value = tangent(value, normal);
    // Minimal rotation transports the changing normal; a supplied contact-frame
    // twist transports rotation about that normal without introducing slip.
    return value * std::cos(twist) + avbd::cross(normal, value) * std::sin(twist);
}
} // namespace
void validate_dem_material(DemMaterial m) {
    for (float v : {m.normal_stiffness, m.tangent_stiffness, m.normal_damping, m.tangent_damping, m.friction})
        if (!std::isfinite(v) || v < 0 || v > 1e10f)
            throw std::invalid_argument("Invalid DEM material coefficient");
    if (m.normal_stiffness <= 0 || m.tangent_stiffness <= 0 || m.friction > 10)
        throw std::invalid_argument("DEM requires positive stiffness and friction in [0,10]");
}
DemMaterial mix_dem_material(DemMaterial a, DemMaterial b) {
    validate_dem_material(a);
    validate_dem_material(b);
    const auto mean = [](float x, float y) { return float(std::sqrt(double(x) * y)); };
    return {mean(a.normal_stiffness, b.normal_stiffness), mean(a.tangent_stiffness, b.tangent_stiffness),
            mean(a.normal_damping, b.normal_damping), mean(a.tangent_damping, b.tangent_damping),
            mean(a.friction, b.friction)};
}
DemResponse evaluate_dem_contact(DemMaterial m, DemKinematics k, const DemHistory &old, float dt) {
    validate_dem_material(m);
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(k.overlap) || !std::isfinite(k.twist_rate) ||
        !finite(k.normal) || !finite(k.relative_velocity) || std::abs(avbd::lengthSq(k.normal) - 1) > 1e-4f)
        throw StepRejected(StepFailure::nonfinite, "Invalid DEM contact kinematics");
    if (k.overlap <= 0)
        return {};
    if (std::abs(double(k.twist_rate) * dt) > .5)
        throw StepRejected(StepFailure::angular_prediction, "DEM contact-frame twist exceeds half a radian");
    const float vn = avbd::dot(k.relative_velocity, k.normal);
    const auto vt = k.relative_velocity - k.normal * vn;
    DemResponse result;
    result.normal_force = std::max(0.f, m.normal_stiffness * k.overlap - m.normal_damping * vn);
    auto displacement = transport(old, k.normal, k.twist_rate * dt) + vt * dt;
    const auto trial = displacement * -m.tangent_stiffness - vt * m.tangent_damping;
    const float bound = m.friction * result.normal_force;
    const auto friction = friction_disk(trial, bound);
    result.sliding = avbd::lengthSq(trial) > double(bound) * bound;
    if (result.sliding)
        displacement = -(friction + vt * m.tangent_damping) / m.tangent_stiffness;
    // A dashpot cannot create an attractive normal force or leave a friction
    // spring armed while the normal contact is unloaded.
    if (result.normal_force == 0)
        displacement = {};
    result.force = k.normal * result.normal_force + friction;
    result.history = {k.normal, displacement, true};
    result.elastic_energy = .5f * (m.normal_stiffness * k.overlap * k.overlap +
                                   m.tangent_stiffness * avbd::lengthSq(displacement));
    if (!finite(result.force) || !finite(displacement) || !std::isfinite(result.elastic_energy))
        throw StepRejected(StepFailure::nonfinite, "DEM contact response exceeds finite range");
    return result;
}
} // namespace fidgets::physics
