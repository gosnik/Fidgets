#pragma once
#include "segmented_reduction.hpp"
namespace fidgets::physics::compute {
struct MpmTransferConfig {
  unsigned particles = 0, grid_nodes = 0;
};
// Device-only APIC transfer/material proposals with an explicit gated commit.
// Proposal stages never modify authoritative particles. Result metadata.z must
// be zero before consuming any proposal; commit also checks the common gate.
class MpmTransfer {
public:
  ~MpmTransfer() { shutdown(); }
  MpmTransfer() = default;
  MpmTransfer(const MpmTransfer &) = delete;
  MpmTransfer &operator=(const MpmTransfer &) = delete;
  bool setup(MpmTransferConfig);
  void shutdown();
  // Nine interleaved records/particle (mpm_packing.hpp), two grid records,
  // one settings record dt/acceleration.xyz, and common input metadata.
  // No allocation, host upload, readback, wait or authoritative commit.
  void scatter(const Storage &points, const Storage &grid,
               const Storage &settings, const Storage &input_metadata);
  // Recompute grid velocity from momentum, acceleration and explicit
  // impulse.xyz/zero. The impulse array has one record per grid node, including
  // zero empty-node entries. Call after scatter with its unchanged settings; no
  // damping until particle finish.
  void update_grid(const Storage &settings, const Storage &impulses);
  // Optional contact_velocity supplies a resident G-record trial grid from
  // contact solving. Its errors must join the common gate before publication.
  // Reconstruct particles, advect strain/volume, relax and damp into private
  // storage. finish_settings: damping rate, reserved.xyz; must remain resident
  // and finite.
  void reconstruct(const Storage &points, const Storage &geometry,
                   const Storage &settings, const Storage &finish_settings,
                   const Storage *contact_velocity = nullptr);
  // After all proposals, merge local errors before ANY participant commits.
  // The caller owns reset/retry of the common gate. No host observation.
  void merge_errors(const Storage &world_gate);
  // Publish only when both local diagnostics and an external common gate are
  // clear. External gate: one record with sticky errors in z. No host
  // decision/readback.
  void commit(const Storage &points, const Storage &world_gate);
  const Storage &proposed() const { return proposed_; }
  const Storage &velocities() const { return velocities_; } // velocity.xyz/mass
  const Storage &grid() const { return grid_; } // momentum.xyz/mass, dense
  const Storage &metadata() const {
    return metadata_;
  } // contributions, segments, errors, opaque
  const Storage &keys() const { return keys_; }
  const Storage &values() const { return values_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  MpmTransferConfig config_{};
  Storage keys_, values_, grid_, metadata_, velocities_, proposed_,
      particle_errors_;
  unsigned settings_id_ = 0, points_id_ = 0, geometry_id_ = 0;
  bool updated_ = false, reconstructed_ = false;
  Primitives sort_;
  SegmentedReduction reduce_;
  std::array<sg_shader, 9> shaders_{};
  std::array<sg_pipeline, 9> pipelines_{};
};
} // namespace fidgets::physics::compute
