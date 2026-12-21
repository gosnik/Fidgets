#pragma once
#include "solver.h"
#include <cmath>

namespace fidgets {
// A scalar AVBD angular constraint. The paired point joints constrain each
// axle to world Z; unwrapped angles preserve meshing through full revolutions.
class GearConstraint final : public avbd::Force {
  public:
    float ratio, lambda = 0, penalty = 100, initial = 0, angleA = 0, angleB = 0;
    float lastA = 0, lastB = 0, phase = 0;
    static float angle(avbd::Rigid *b) { return 2 * std::atan2(b->positionAng.z, b->positionAng.w); }
    static float wrap(float a) { return std::remainder(a, 6.28318530718f); }
    GearConstraint(avbd::Solver *s, avbd::Rigid *a, avbd::Rigid *b, float r) : Force(s, a, b), ratio(r) {
        lastA = angle(a);
        lastB = angle(b);
    }
    float error() const {
        return angleA + wrap(angle(bodyA) - lastA) + ratio * (angleB + wrap(angle(bodyB) - lastB)) - phase;
    }
    bool initialize() override {
        angleA += wrap(angle(bodyA) - lastA);
        angleB += wrap(angle(bodyB) - lastB);
        lastA = angle(bodyA);
        lastB = angle(bodyB);
        initial = error();
        lambda *= solver->alpha * solver->gamma;
        penalty = std::max(100.0f, penalty * solver->gamma);
        return true;
    }
    void updatePrimal(avbd::Rigid *b, float alpha, avbd::float3x3 &, avbd::float3x3 &lhs, avbd::float3x3 &,
                      avbd::float3 &, avbd::float3 &rhs) override {
        const float j = b == bodyA ? 1 : ratio;
        lhs[2][2] += penalty * j * j;
        rhs.z += j * (penalty * (error() - alpha * initial) + lambda);
    }
    void updateDual(float alpha) override {
        const float c = error() - alpha * initial;
        lambda += penalty * c;
        penalty = std::min(1e6f, penalty + std::abs(c) * 1000);
    }
};
} // namespace fidgets
