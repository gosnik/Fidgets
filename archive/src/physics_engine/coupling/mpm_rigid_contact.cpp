#include "mpm_rigid_contact.hpp"
#include "../solvers/rotation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fidgets::physics {
using namespace avbd;
namespace {
bool finite(float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
double product(float3 a, float3 b) {
    return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
}
} // namespace
MpmRigidExchange exchange_mpm_rigid(const MpmRigidContact &c) {
    if (!std::isfinite(c.grid_mass) || c.grid_mass <= 0 || !std::isfinite(c.body_mass) ||
        c.body_mass < 0 || !std::isfinite(c.friction) || c.friction < 0 ||
        !finite(c.grid_velocity) || !finite(c.body_velocity) || !finite(c.body_angular_velocity) ||
        !finite(c.point) || !finite(c.body_center) || !finite(c.normal) ||
        std::abs(product(c.normal, c.normal) - 1) > 1e-4)
        throw std::invalid_argument("Invalid MPM/rigid contact");
    if (c.body_mass > 0 && (!finite(c.body_inertia) || c.body_inertia.x <= 0 ||
                            c.body_inertia.y <= 0 || c.body_inertia.z <= 0))
        throw std::invalid_argument("Invalid MPM contact body inertia");
    const auto n = normalize(c.normal), r = c.point - c.body_center;
    const auto boundary_velocity = c.body_velocity + cross(c.body_angular_velocity, r);
    const auto relative = c.grid_velocity - boundary_velocity;
    const auto inverse_inertia = [&](float3 v) {
        return c.body_mass > 0 ? inverse_inertia_multiply(c.body_inertia, c.body_rotation, v)
                               : float3{};
    };
    // Solve for impulse / grid_mass. Stencil-edge masses can be subnormal;
    // forming 1/grid_mass would overflow although the velocity response is finite.
    const float inverse_mass = 1 + (c.body_mass > 0 ? c.grid_mass / c.body_mass : 0);
    const auto response = [&](float3 j) {
        return j * inverse_mass + cross(inverse_inertia(cross(r, j * c.grid_mass)), r);
    };
    const auto normal_response = response(n);
    const double normal_mass = product(n, normal_response), closing = product(relative, n);
    if (!finite(relative) || !finite(normal_response) || !std::isfinite(normal_mass) ||
        normal_mass <= 0)
        throw StepRejected(StepFailure::mpm_stability, "Unrepresentable MPM contact response");
    MpmRigidExchange out;
    if (closing >= 0)
        return out;
    // Each update decreases the contact's quadratic kinetic energy. Tangential
    // slip uses its own directional effective mass; a final normal update repairs
    // closing motion introduced by anisotropic translation/rotation coupling.
    float normal_impulse = float(-closing / normal_mass);
    auto impulse = n * normal_impulse;
    auto velocity = relative + response(impulse);
    const auto tangent = velocity - n * dot(velocity, n);
    const double slip = std::sqrt(product(tangent, tangent));
    if (slip > 0 && c.friction > 0) {
        const auto direction = tangent / float(slip);
        const double inverse_tangent_mass = product(direction, response(direction));
        if (!std::isfinite(inverse_tangent_mass) || inverse_tangent_mass <= 0)
            throw StepRejected(StepFailure::mpm_stability, "Invalid MPM tangential response");
        const float amount =
            float(std::min(double(c.friction) * normal_impulse, slip / inverse_tangent_mass));
        impulse = impulse - direction * amount;
        velocity = relative + response(impulse);
        const float repair = float(std::max(0., -product(velocity, n) / normal_mass));
        impulse += n * repair;
        normal_impulse += repair;
    }
    const double energy_change =
        product(relative, impulse) + .5 * product(impulse, response(impulse));
    if (!finite(impulse) || !std::isfinite(energy_change) ||
        energy_change > 1e-6 * (1 + std::abs(product(relative, impulse))))
        throw StepRejected(StepFailure::mpm_stability,
                           "MPM contact increased relative kinetic energy");
    out.normal_impulse = normal_impulse * c.grid_mass;
    out.grid_impulse = impulse * c.grid_mass;
    out.body_impulse = -out.grid_impulse;
    out.body_angular_impulse = -cross(r, out.grid_impulse);
    out.dissipation = -energy_change * c.grid_mass;
    out.boundary_work = c.body_mass == 0 ? product(out.grid_impulse, boundary_velocity) : 0;
    if (!finite(out.grid_impulse) || !finite(out.body_angular_impulse) ||
        !std::isfinite(out.normal_impulse) || !std::isfinite(out.dissipation) ||
        !std::isfinite(out.boundary_work))
        throw StepRejected(StepFailure::mpm_stability, "Unrepresentable MPM contact reaction");
    return out;
}
} // namespace fidgets::physics
