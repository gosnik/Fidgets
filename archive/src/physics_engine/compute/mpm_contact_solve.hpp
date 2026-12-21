#pragma once
#include "mpm_boundaries.hpp"
#include "mpm_contact_apply.hpp"
#include "mpm_contact_pack.hpp"
#include "mpm_contact_reduce.hpp"
#include "mpm_contact_relax.hpp"
#include "mpm_rigid_exchange.hpp"
#include "state_checkpoint.hpp"
namespace fidgets::physics::compute {
// Fixed-geometry contact iterations on private resident velocity copies.
class MpmContactSolve {
public:
  MpmContactSolve() = default;
  ~MpmContactSolve() { shutdown(); }
  MpmContactSolve(const MpmContactSolve &) = delete;
  MpmContactSolve &operator=(const MpmContactSolve &) = delete;
  // Sources must outlive this stage and keep the same allocations.
  bool setup(const Storage &nodes, const Storage &velocities,
             unsigned contacts, unsigned active_nodes = 0);
  void shutdown();
  // Optional dt/gravity kicks dynamic private body velocities once, after
  // copying sources and before contacts. The input grid must already include
  // the same kick; downstream integration must not apply it again.
  void solve(const Storage &geometry, const Storage &poses,
             const Storage &shapes, const Storage &filters,
             const Storage &properties, const Storage &materials,
             const Storage &body_metadata, const Storage &material_metadata,
             unsigned iterations, const Storage *gravity_settings = nullptr);
  void merge_errors(const Storage &world_gate);
  void commit(const Storage &world_gate);
  const Storage &grid_velocity() const { return snapshot_.saved(*nodes_); }
  const Storage &body_velocity() const { return snapshot_.saved(*velocities_); }
  const Storage &metadata() const { return local_gate_; }
  // Last accepted solve, two records per body: impulse.xyz / dissipation bound,
  // angular impulse.xyz / prescribed work. Includes all contact iterations.
  // Divide impulses by the accepted solve duration for average force/torque.
  const Storage &boundary_reactions() const { return reactions_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  void validate_sources() const;
  const Storage *nodes_ = nullptr, *velocities_ = nullptr;
  unsigned nodes_id_ = 0, velocities_id_ = 0, gate_id_ = 0;
  bool solved_ = false;
  std::array<unsigned, 9> input_ids_{};
  StateCheckpoint snapshot_;
  MpmBoundaryCandidates boundaries_;
  MpmContactPack pack_;
  MpmRigidExchangeStage exchange_;
  MpmContactRelax relax_;
  MpmContactReduce reduce_;
  MpmContactApply apply_;
  Storage local_gate_, reaction_trial_, reactions_;
  std::array<sg_shader, 5> shaders_{};
  std::array<sg_pipeline, 5> pipelines_{};
};
} // namespace fidgets::physics::compute
