#pragma once
#include "../collision/rigid_broadphase.hpp"
#include "solver.h"
#include <cstddef>
#include <functional>
#include <vector>

namespace fidgets::physics {
// Engine-owned staged copy of the CPU reference step, so coupled domains may
// refine one timestep without repeatedly predicting or finalising rigid motion.
class AvbdStages {
public:
  enum class RotationModel { world_inertia, retained_reference };
  explicit AvbdStages(avbd::Solver &solver,
                      RotationModel model = RotationModel::world_inertia)
      : solver_(solver), rotation_model_(model) {}
  using Retirement = std::function<bool(avbd::Force *)>;
  using Activity = std::function<bool(const avbd::Rigid *)>;

  struct StageStatistics {
    // Wall-clock stage durations in milliseconds; all remain zero when
    // profiling is disabled.
    double begin_milliseconds = 0, broadphase_milliseconds = 0,
           initialize_milliseconds = 0;
    double primal_milliseconds = 0, dual_milliseconds = 0,
           finish_milliseconds = 0;
    std::size_t bodies = 0, forces = 0, contacts = 0;
    std::size_t body_capacity = 0, force_capacity = 0, adjacency_capacity = 0;
    std::size_t buffer_growths = 0;
    float last_primal_linear = 0, last_primal_angular = 0;
  };
  // Stored with cached force entries; exposed only to permit local, non-virtual
  // dispatch helpers.
  enum class ForceKind : unsigned char {
    custom,
    joint,
    spring,
    manifold,
    ignore_collision
  };

  // Returning true transfers retirement to the owner, which must unlink the
  // force before returning. False (or no callback) deletes it immediately.
  void begin(RigidBroadphase *broadphase = nullptr,
             const Retirement &retired = {}, const Activity &activity = {});
  // Coupled surface contact topology can change after prediction.
  void refresh_constraints() { rebuild_prepared({}); }
  void primal();
  void dual();
  void finish();
  void set_profiling(bool enabled) { profiling_ = enabled; }
  const StageStatistics &statistics() const { return statistics_; }
  float max_correction() const;
  bool converged(float linear_tolerance, float angular_tolerance) const;

private:
  struct PreparedForce {
    avbd::Force *force = nullptr;
    ForceKind kind = ForceKind::custom;
    bool active = false;
  };
  struct PreparedBody {
    avbd::Rigid *body = nullptr;
    avbd::float3x3 linear_inertia_dt2{};
    avbd::float3x3 angular_inertia_dt2{};
    bool active = false;
    std::size_t force_offset = 0, force_count = 0;
  };
  void rebuild_prepared(const Activity &activity);

  avbd::Solver &solver_;
  RotationModel rotation_model_;
  std::vector<PreparedBody> bodies_;
  std::vector<PreparedForce> forces_;
  std::vector<std::size_t> body_forces_;
  struct ForceIndex {
    avbd::Force *force = nullptr;
    std::size_t index = 0;
  };
  std::vector<ForceIndex> force_indices_;
  StageStatistics statistics_;
  bool profiling_ = false;
};
} // namespace fidgets::physics
