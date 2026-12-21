#pragma once
#include "mpm_contact_solve.hpp"
#include "mpm_transfer.hpp"
#include "rigid_solve.hpp"
namespace fidgets::physics::compute {
struct MpmRigidInput {
  const Storage &points, &grid, &settings, &finish, &material_metadata;
  const Storage &body_shapes, &body_filters, &body_materials;
  RigidSolveInput rigid;
};
struct MpmRigidConfig {
  MpmTransferConfig material;
  RigidSolveConfig rigid;
  unsigned contact_capacity = 0, contact_iterations = 8;
};
// One material domain and an AVBD participant, sharing a GPU commit decision.
class MpmRigidStep {
public:
  MpmRigidStep() = default;
  ~MpmRigidStep() { shutdown(); }
  MpmRigidStep(const MpmRigidStep &) = delete;
  MpmRigidStep &operator=(const MpmRigidStep &) = delete;
  bool setup(MpmRigidConfig, const Storage &body_velocities,
             const Record *joint_history = nullptr);
  void shutdown();
  void prepare(const MpmRigidInput &);
  // Merge every participant before any participant publishes.
  void merge_errors(const MpmRigidInput &);
  void commit(const MpmRigidInput &);
  const MpmTransfer &material() const { return material_; }
  const MpmContactSolve &contacts() const { return contacts_; }
  const RigidSolve &rigid() const { return rigid_; }
  std::uint64_t resident_bytes() const;

private:
  std::array<const Storage *, 21> inputs(const MpmRigidInput &) const;
  void validate(const MpmRigidInput &, unsigned phase) const;
  RigidSolveInput trial_input(const MpmRigidInput &) const;
  MpmRigidConfig config_{};
  unsigned velocity_id_ = 0, phase_ = 0;
  std::array<unsigned, 21> input_ids_{};
  MpmTransfer material_;
  MpmContactSolve contacts_;
  RigidSolve rigid_;
  Storage zero_impulses_, body_metadata_, integration_settings_;
  sg_shader clock_shader_{};
  sg_pipeline clock_pipeline_{};
};
} // namespace fidgets::physics::compute
