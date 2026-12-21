#include "physics_engine/world.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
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
class CallbackForce final : public avbd::Force {
public:
  bool reject = false;
  float history = 0;
  CallbackForce(PhysicsWorld &world, BodyId body)
      : Force(&world.reference_solver(), nullptr, &world.reference_body(body)) {
  }
  bool initialize() override { return true; }
  void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &, avbd::float3x3 &,
                    avbd::float3x3 &, avbd::float3 &, avbd::float3 &) override {
  }
  void updateDual(float) override {
    ++history;
    if (reject)
      throw StepRejected(StepFailure::nonfinite,
                         "checkpoint callback rollback");
  }
};
} // namespace

int main() {
  PhysicsWorld world;
  const auto a = world.create_body({});
  auto movable = BodyDesc{};
  movable.position = {0, 0, -2};
  const auto b = world.create_body(movable);
  world.create_joint({a, b});
  world.create_spring({a, b, {}, {}, 5, 2});
  world.register_reference_history<CallbackForce>(
      [](auto &force) { return save_fields(force.history); },
      [](const auto &force) { return std::isfinite(force.history); });
  auto *callback = new CallbackForce(world, a);

  std::array<unsigned char, sizeof(avbd::Rigid)> initial{};
  std::memcpy(initial.data(), &world.reference_body(a), initial.size());
  callback->reject = true;
  bool initial_rejected = false;
  try {
    world.step();
  } catch (const StepRejected &) {
    initial_rejected = true;
  }
  require(initial_rejected &&
              std::memcmp(initial.data(), &world.reference_body(a),
                          initial.size()) == 0,
          "first rejected checkpoint changed opaque rigid scratch state");
  callback->reject = false;
  world.step();
  const auto seeded = world.checkpoint_statistics();
  require(seeded.bytes > 0 && seeded.buffer_growths > 0,
          "checkpoint did not record typed snapshot buffers");
  const auto history = callback->history;
  callback->reject = true;
  bool rejected = false;
  try {
    world.step();
  } catch (const StepRejected &) {
    rejected = true;
  }
  require(rejected && callback->history == history,
          "custom callback history was not restored exactly");
  const auto repeated = world.checkpoint_statistics();
  require(repeated.buffer_growths == seeded.buffer_growths,
          "steady checkpoint grew reusable buffers");
  // A rejected boundary consumes only its due prefix; future commands remain
  // queued exactly once across all retries.
  auto config = WorldConfig{};
  config.gravity_z = config.damping = 0;
  PhysicsWorld queued(config);
  const auto id = queued.create_body({});
  queued.register_reference_history<CallbackForce>(
      [](auto &f) { return save_fields(f.history); },
      [](const auto &f) { return std::isfinite(f.history); });
  auto *failure = new CallbackForce(queued, id);
  failure->reject = true;
  queued.enqueue({id, {1, 0, 0}, {0, 0, 0}, 0});
  queued.enqueue({id, {2, 0, 0}, {0, 0, 0}, 1});
  try {
    queued.step();
  } catch (const StepRejected &) {
  }
  failure->reject = false;
  queued.step();
  queued.step();
  require(std::abs(queued.state(id).velocity.x - 3) < 1e-5f,
          "Rollback lost due command or duplicated future command");
  std::cout << "typed checkpoint reuse and callback rollback passed\n";
}
