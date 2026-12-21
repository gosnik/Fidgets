#include "granular.hpp"
#include <cmath>
#include <stdexcept>
namespace fidgets::physics {
void validate_granular_config(GranularConfig c) {
    if (!c.max_grains || c.max_grains > 131072 || !c.max_neighbors || c.max_neighbors > 1048576 ||
        !c.max_contacts || c.max_contacts > 1048576 || !c.max_boundary_visits ||
        c.max_boundary_visits > 16777216 || !std::isfinite(c.stability_fraction) ||
        c.stability_fraction <= 0 || c.stability_fraction > .2f || !std::isfinite(c.max_overlap_fraction) ||
        c.max_overlap_fraction <= 0 || c.max_overlap_fraction > .5f ||
        !std::isfinite(c.max_travel_fraction) || c.max_travel_fraction <= 0 || c.max_travel_fraction > .125f)
        throw std::invalid_argument("Invalid granular capacity/stability configuration");
}
GrainState make_grain_state(const GrainDesc &d) {
    validate_dem_material(d.material);
    for (auto v : {d.position, d.velocity, d.angular_velocity})
        for (unsigned k = 0; k < 3; ++k)
            if (!std::isfinite(v[k]) || std::abs(v[k]) > 1024)
                throw std::invalid_argument("Invalid grain vector");
    const double q = double(d.rotation.x) * d.rotation.x + double(d.rotation.y) * d.rotation.y +
                     double(d.rotation.z) * d.rotation.z + double(d.rotation.w) * d.rotation.w;
    if (!std::isfinite(d.radius) || d.radius < 1e-5f || d.radius > 100 || !std::isfinite(d.density) ||
        d.density <= 0 || d.density > 1e8f || !std::isfinite(q) || q < 1e-12)
        throw std::invalid_argument("Invalid grain geometry/material/orientation");
    const double mass = (4.0 / 3.0) * 3.14159265358979323846 * d.radius * d.radius * d.radius * d.density;
    const double inertia = .4 * mass * d.radius * d.radius;
    if (mass < 1e-12 || mass > 1e9 || inertia < 1e-16 || inertia > 1e12)
        throw std::invalid_argument("Grain mass/inertia exceeds operating range");
    const float scale = float(1 / std::sqrt(q));
    return {d.position,
            d.velocity,
            d.angular_velocity,
            {d.rotation.x * scale, d.rotation.y * scale, d.rotation.z * scale, d.rotation.w * scale},
            d.radius,
            float(mass),
            float(inertia)};
}
} // namespace fidgets::physics
