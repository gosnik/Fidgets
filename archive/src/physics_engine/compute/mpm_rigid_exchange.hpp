#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Supplied-contact law, separate from discovery, scheduling and impulse
// application.
class MpmRigidExchangeStage {
public:
  ~MpmRigidExchangeStage() { shutdown(); }
  MpmRigidExchangeStage() = default;
  MpmRigidExchangeStage(const MpmRigidExchangeStage &) = delete;
  MpmRigidExchangeStage &operator=(const MpmRigidExchangeStage &) = delete;
  bool setup(unsigned capacity);
  void shutdown();
  // Eight interleaved FP32 records/contact:
  // grid velocity/mass; body velocity/mass; omega/friction; center/0;
  // point/0; outward normal/0; principal inertia/0; quaternion xyzw.
  // metadata: count, valid output count, sticky errors, opaque.
  void evaluate(const Storage &contacts, const Storage &metadata);
  // Three records/contact: grid impulse/normal impulse; opposite body impulse/
  // dissipation; opposite body torque impulse/prescribed-boundary work.
  const Storage &output() const { return output_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned capacity_ = 0;
  Storage output_, errors_, reduced_;
  std::array<sg_shader, 3> shaders_{};
  std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
