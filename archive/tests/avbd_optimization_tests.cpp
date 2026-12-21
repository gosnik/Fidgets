#include "mounted_spring.hpp"
#include "physics_engine/solvers/avbd_stages.hpp"
#include <cstdlib>
#include <iostream>

using namespace fidgets;
using namespace fidgets::physics;

namespace {
void require(bool value, const char *message) {
  if (!value) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

struct CountingForce final : avbd::Force {
  int primal_calls = 0;
  CountingForce(avbd::Solver *solver, avbd::Rigid *a, avbd::Rigid *b)
      : Force(solver, a, b) {}
  bool initialize() override { return true; }
  void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &, avbd::float3x3 &,
                    avbd::float3x3 &, avbd::float3 &, avbd::float3 &) override {
    ++primal_calls;
  }
  void updateDual(float) override {}
};

// This final Spring subclass is intentionally not treated as avbd::Spring by
// the exact-type dispatch check; its inherited virtual path remains valid.
struct MountedSpringProbe {
  static MountedSpring *add(avbd::Solver *solver, avbd::Rigid *base,
                            avbd::Rigid *platform) {
    return new MountedSpring(solver, base, platform, {0, 0, 0}, {0, 0, 0}, 2, 6,
                             1, 0);
  }
};

void dispatch_and_scratch_reuse() {
  avbd::Solver solver;
  solver.dt = 1.0f / 60.0f;
  auto *a = new avbd::Rigid(&solver, {1, 1, 1}, 0, .5f, {-3, 0, 0});
  auto *b = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {3, 0, 0});
  auto *spring = new CountingForce(&solver, a, b);
  MountedSpringProbe::add(&solver, a, b);
  AvbdStages stages(solver);
  stages.begin();
  stages.primal();
  stages.dual();
  stages.finish();
  require(spring->primal_calls == 1,
          "Custom force bypassed its primal override");
  const auto first = stages.statistics();
  require(first.bodies == 2 && first.forces == 2,
          "Prepared counts were incorrect");
  require(first.last_primal_linear >= 0 && first.last_primal_angular >= 0,
          "Primal corrections were not reported");
  stages.begin();
  const auto second = stages.statistics();
  require(second.buffer_growths == 0,
          "Prepared buffers grew despite unchanged scene");
  require(second.body_capacity == first.body_capacity &&
              second.force_capacity == first.force_capacity,
          "Prepared capacities changed despite unchanged scene");
}

void activity_and_convergence() {
  avbd::Solver solver;
  solver.dt = 1.0f / 60.0f;
  auto *a = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {-3, 0, 0});
  auto *b = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {3, 0, 0});
  new avbd::Spring(&solver, a, b, {0, 0, 0}, {0, 0, 0}, 2);
  AvbdStages stages(solver);
  stages.begin(nullptr, {}, [a](const avbd::Rigid *body) { return body == a; });
  stages.primal();
  require(stages.converged(1e10f, 1e10f),
          "Reported correction did not satisfy loose tolerance");
  require(!stages.converged(-1, -1),
          "Reported correction accepted impossible tolerance");
}
} // namespace

int main() {
  dispatch_and_scratch_reuse();
  activity_and_convergence();
  std::cout << "AVBD optimization checks passed\n";
}
