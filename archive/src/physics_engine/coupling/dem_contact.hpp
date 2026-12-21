#pragma once
#include "maths.h"

namespace fidgets::physics {
// SI spring/dashpot coefficients: N/m, N/m, kg/s, kg/s and dimensionless friction.
// Restitution is a consequence of damping and effective mass, not a second impulse.
struct DemMaterial {
    float normal_stiffness = 1000, tangent_stiffness = 400;
    float normal_damping = 2, tangent_damping = 1, friction = .6f;
};
void validate_dem_material(DemMaterial);
DemMaterial mix_dem_material(DemMaterial, DemMaterial);
struct DemHistory {
    avbd::float3 normal{}, displacement{};
    bool active = false;
};
struct DemKinematics {
    // Normal points from B toward A; relative velocity is vA(point)-vB(point).
    avbd::float3 normal{0, 0, 1}, relative_velocity{};
    float overlap = 0, twist_rate = 0;
};
struct DemResponse {
    avbd::float3 force{}; // Force on A; B receives its exact negative at the same point.
    DemHistory history;
    float normal_force = 0, elastic_energy = 0;
    bool sliding = false;
};
// Pure evaluation: never mutates old history. Repeated interface evaluations
// must reuse the interval's saved history; publish the result only on acceptance.
DemResponse evaluate_dem_contact(DemMaterial, DemKinematics, const DemHistory &, float dt);
} // namespace fidgets::physics
