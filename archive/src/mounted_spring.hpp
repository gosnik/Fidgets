#pragma once
#include "solver.h"
#include <cassert>

namespace fidgets {
// A coil attached to a fixed base has shear resistance as well as axial
// compression. A free distance spring alone can swing sideways under load.
// Keep the axial Spring for its force and rendering, and add a compliant mount
// plus an implicitly integrated attachment-point damper to the same AVBD block.
class MountedSpring final : public avbd::Spring {
  public:
    float shear_stiffness() const { return shear_stiffness_; }
    float damping() const { return damping_; }
    MountedSpring(avbd::Solver *solver, avbd::Rigid *base, avbd::Rigid *platform, avbd::float3 base_anchor,
                  avbd::float3 platform_anchor, float stiffness, float rest, float shear_stiffness,
                  float damping)
        : Spring(solver, base, platform, base_anchor, platform_anchor, stiffness, rest),
          shear_stiffness_(shear_stiffness), damping_(damping) {
        assert(base && base->mass == 0);
        offset_ = avbd::transform(platform->positionLin, platform->positionAng, rB) -
                  avbd::transform(base->positionLin, base->positionAng, rA);
        offset_.z = 0;
    }

    void updatePrimal(avbd::Rigid *body, float alpha, avbd::float3x3 &lhsLin, avbd::float3x3 &lhsAng,
                      avbd::float3x3 &lhsCross, avbd::float3 &rhsLin, avbd::float3 &rhsAng) override {
        Spring::updatePrimal(body, alpha, lhsLin, lhsAng, lhsCross, rhsLin, rhsAng);
        if (body != bodyB)
            return;
        using namespace avbd;
        const float3 anchor = transform(bodyA->positionLin, bodyA->positionAng, rA);
        const float3 arm = rotate(bodyB->positionAng, rB);
        const float3 point = bodyB->positionLin + arm;
        const float3 initial = transform(bodyB->initialLin, bodyB->initialAng, rB);
        const float3 shear = {point.x - anchor.x - offset_.x, point.y - anchor.y - offset_.y, 0};
        const float damping_dt = damping_ / solver->dt;
        const float3 force = shear * shear_stiffness_ + (point - initial) * damping_dt;
        const float3x3 stiffness =
            diagonal(shear_stiffness_ + damping_dt, shear_stiffness_ + damping_dt, damping_dt);
        const float3x3 angular = skew(-arm), angular_t = transpose(angular);
        lhsLin += stiffness;
        lhsAng += angular_t * stiffness * angular;
        lhsCross += angular_t * stiffness;
        rhsLin += force;
        rhsAng += angular_t * force;
    }

  private:
    avbd::float3 offset_{};
    float shear_stiffness_, damping_;
};
} // namespace fidgets
