#pragma once
#include "dem_grains.hpp"
#include "mpm_contact_solve.hpp"
#include "mpm_grain_bridge.hpp"
#include "mpm_transfer.hpp"
namespace fidgets::physics::compute {
struct MpmGrainInput {
  const Storage &points, &grid, &settings, &finish, &material_metadata, &gate;
  DemGrainInput grains;
};
struct MpmGrainConfig {
  MpmTransferConfig material;
  DemNeighborConfig grains;
  unsigned material_contacts = 0, contact_iterations = 8;
};
// Partitioned material contact then DEM force/drift, with one publication gate.
class MpmGrainStep {
public:
  ~MpmGrainStep() { shutdown(); }
  bool setup(MpmGrainConfig, const Storage &grain_motion);
  void shutdown();
  void prepare(const MpmGrainInput &, const Storage *external_forces = nullptr);
  void merge_errors(const MpmGrainInput &);
  void commit(const MpmGrainInput &);
  const MpmTransfer &material() const { return material_; }
  const DemGrainStep &grains() const { return grains_; }
  const MpmContactSolve &contacts() const { return contacts_; }
  // Accepted state only; call at an interval boundary. The outer checkpoint
  // must also cover caller-owned clock/commands and any mutable topology or
  // materials. Immutable inputs and recomputed scratch need no snapshot.
  std::vector<const Storage *> checkpoint_state(const MpmGrainInput &) const;
  std::uint64_t resident_bytes() const;

private:
  friend class MpmGrainRetry;
  std::array<const Storage *, 14> inputs(const MpmGrainInput &) const;
  void validate(const MpmGrainInput &, unsigned) const;
  DemGrainInput trial(const MpmGrainInput &) const;
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  MpmGrainConfig config_{};
  unsigned motion_id_ = 0, phase_ = 0;
  std::array<unsigned, 14> ids_{};
  MpmTransfer material_;
  MpmGrainBridge bridge_;
  MpmContactSolve contacts_;
  DemGrainStep grains_;
  StateCheckpoint motion_;
  Storage zero_, settings_, metadata_;
  std::array<sg_shader, 3> shaders_{};
  std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
