#pragma once
#include "world.hpp"

namespace fidgets::physics {
// In-process CPU transaction, not a portable/live-file checkpoint. It retains
// retired forces until acceptance so pointer-based reference history stays
// valid.
class WorldStep {
public:
  explicit WorldStep(PhysicsWorld &world);
  WorldStep(const WorldStep &) = delete;
  WorldStep &operator=(const WorldStep &) = delete;
  ~WorldStep();
  void retire(avbd::Force *force);
  void commit() noexcept;

private:
  static void unlink(avbd::Force &force) noexcept;
  static void link(avbd::Force &force) noexcept;
  static PhysicsWorld::SurfaceContact
  metadata(const PhysicsWorld::SurfaceContact &contact);
  void restore() noexcept;
  PhysicsWorld &world_;
  bool committed_ = false;
};
} // namespace fidgets::physics
