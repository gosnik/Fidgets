#pragma once
#include "friction.hpp"
#include "solver.h"
#include <algorithm>

namespace fidgets::physics {
// Sphere patches use an analytic normal offset (radius > 0). Box patches use
// a material point (radius == 0), including its normal and tangential torque.
class SurfaceContactPenalty final : public avbd::Force {
  public:
    avbd::float3 normal{}, surface{};
    float radius = 0, penalty = 0, dual = 0;
    avbd::float3 initial_surface{}, local_point{}, tangent_dual{}, prescribed_displacement{};
    float friction = 0;
    SurfaceContactPenalty(avbd::Solver *solver, avbd::Rigid *body) : Force(solver, nullptr, body) {}
    bool initialize() override { return true; }
    void updateDual(float) override {} // The world owns the unilateral multiplier.
    float friction_bound() const { return friction * -dual; }
    avbd::float3 contact_point() const {
        return bodyB->positionLin +
               (radius > 0 ? -normal * radius : avbd::rotate(bodyB->positionAng, local_point));
    }
    float gap(avbd::float3 point) const {
        return radius > 0 ? avbd::dot(bodyB->positionLin - point, normal) - radius
                          : avbd::dot(contact_point() - point, normal);
    }
    float plane_limit() const {
        return radius > 0 ? avbd::dot(bodyB->positionLin, normal) - radius
                          : avbd::dot(contact_point(), normal);
    }
    avbd::float3 rigid_displacement() const {
        return bodyB->positionLin - bodyB->initialLin + avbd::rotate(bodyB->positionAng, local_point) -
               avbd::rotate(bodyB->initialAng, local_point) + prescribed_displacement;
    }
    avbd::float3 slip(avbd::float3 point) const {
        return tangent(rigid_displacement() - (point - initial_surface), normal);
    }
    void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &lhs, avbd::float3x3 &lhs_ang,
                      avbd::float3x3 &lhs_cross, avbd::float3 &rhs, avbd::float3 &rhs_ang) override {
        const float separation = gap(surface) + dual;
        if (separation < 0) {
            lhs += avbd::outer(normal, normal) * penalty;
            rhs += normal * (penalty * separation);
            if (radius == 0) {
                const auto r = avbd::rotate(bodyB->positionAng, local_point);
                const auto angular = avbd::cross(r, normal);
                lhs_ang += avbd::outer(angular, angular) * penalty;
                lhs_cross += avbd::outer(angular, normal) * penalty;
                rhs_ang += angular * (penalty * separation);
            }
        }
        if (friction_bound() > 0) {
            const auto force = friction_disk(slip(surface) + tangent_dual, friction_bound()) * penalty;
            const auto r = avbd::rotate(bodyB->positionAng, local_point);
            const auto j_ang = avbd::skew(-r);
            const auto stiffness = (avbd::diagonal(1, 1, 1) - avbd::outer(normal, normal)) * penalty;
            // A positive-semidefinite quadratic majoriser also bounds the
            // sliding branch, whose actual tangential stiffness is smaller.
            lhs += stiffness;
            lhs_ang += avbd::transpose(j_ang) * stiffness * j_ang;
            lhs_cross += avbd::transpose(j_ang) * stiffness;
            rhs += force;
            rhs_ang += avbd::cross(r, force);
        }
    }
};
} // namespace fidgets::physics
