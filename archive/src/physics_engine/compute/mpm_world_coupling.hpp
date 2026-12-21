#pragma once
#include "mpm_contact_solve.hpp"
#include "mpm_grain_bridge.hpp"
#include "mpm_transfer.hpp"
#include "rigid_grain_step.hpp"
namespace fidgets::physics::compute {
// One material contact solve against the union of rigid and resolved grain
// boundaries. Only private velocities are modified before the common gate.
class MpmWorldCoupling {
public:
  ~MpmWorldCoupling() { shutdown(); }
  bool setup(MpmTransferConfig, unsigned bodies, unsigned grains,
             unsigned contacts, unsigned iterations);
  void shutdown();
  void prepare(const Storage &points, const Storage &grid,
               const Storage &settings, const Storage &finish,
               const Storage &material_meta, const RigidGrainInput &,
               const Storage *pointer = nullptr);
  void merge_errors(const Storage &gate);
  void commit(const Storage &points, const Storage &grain_motion,
              const Storage &velocities, const Storage &gate);
  const Storage &body_velocity() const { return body_velocity_; }
  const Storage &grain_motion() const { return grain_motion_; }
  const Storage &rigid_settings() const { return rigid_settings_; }
  const Storage &grain_settings() const { return grain_settings_; }
  const Storage &pointer_patch() const { return pointer_patch_; }
  const Storage &reactions() const { return contacts_.boundary_reactions(); }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  void concat(const Storage &, const Storage &, const Storage &,
              unsigned planes);
  unsigned bodies_ = 0, grains_ = 0, iterations_ = 0;
  MpmTransfer material_;
  MpmGrainBridge bridge_;
  MpmContactSolve contacts_;
  Storage poses_, shapes_, properties_, materials_, filters_, velocity_,
      metadata_, impulses_;
  Storage body_velocity_, grain_motion_, rigid_settings_, grain_settings_,
      empty_pointer_, pointer_patch_;
  std::array<Storage, 3> parameters_;
  std::array<sg_shader, 6> shaders_{};
  std::array<sg_pipeline, 6> pipelines_{};
};
} // namespace fidgets::physics::compute
