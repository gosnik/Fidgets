#pragma once
#include "maths.h"

namespace fidgets::physics {
struct MpmRigidContact {
    float grid_mass = 1, body_mass = 0, friction = .5f;
    avbd::float3 grid_velocity{}, body_velocity{}, body_angular_velocity{};
    avbd::float3 point{}, body_center{}, normal{0, 0, 1};
    avbd::float3 body_inertia{1, 1, 1};
    avbd::quat body_rotation{0, 0, 0, 1};
};
struct MpmRigidExchange {
    avbd::float3 grid_impulse{}, body_impulse{}, body_angular_impulse{};
    float normal_impulse = 0;
    double dissipation = 0, boundary_work = 0;
};
// Velocity-level, inelastic contact at a supplied grid-node/rigid contact point.
// Body mass zero means prescribed motion. Geometry discovery, persistent contact
// scheduling and application in the world are separate responsibilities.
MpmRigidExchange exchange_mpm_rigid(const MpmRigidContact &);
} // namespace fidgets::physics
