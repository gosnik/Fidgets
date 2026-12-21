#pragma once
#include "solver.h"

namespace fidgets::physics {
// Fixed quadratic interface penalty for the rigid proximal solve. rA is updated
// to the elastic point minus the scaled interface dual, rather than a prescribed
// external target. The elastic proximal solve supplies the opposite response.
class AttachmentPenalty final : public avbd::Joint {
  public:
    AttachmentPenalty(avbd::Solver *solver, avbd::Rigid *rigid, avbd::float3 local, float penalty)
        : Joint(solver, nullptr, rigid, avbd::transform(rigid->positionLin, rigid->positionAng, local), local,
                penalty, 0) {}
    bool initialize() override {
        penaltyLin = {stiffnessLin, stiffnessLin, stiffnessLin};
        penaltyAng = lambdaLin = lambdaAng = {};
        return true;
    }
    void updateDual(float) override {} // Interface multiplier is updated once by the world.
};
} // namespace fidgets::physics
