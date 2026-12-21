#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Trial velocity response followed by explicit shared-gate publication.
class MpmContactApply {
public:
  MpmContactApply() = default;
  ~MpmContactApply() { shutdown(); }
  MpmContactApply(const MpmContactApply &) = delete;
  MpmContactApply &operator=(const MpmContactApply &) = delete;
  bool setup(unsigned nodes, unsigned bodies);
  void shutdown();
  void propose(const Storage &nodes, const Storage &poses,
               const Storage &velocities, const Storage &properties,
               const Storage &linear, const Storage &angular,
               const Storage &metadata);
  // Merge all participating solvers before any commit in the common interval.
  void merge_errors(const Storage &metadata, const Storage &world_gate);
  void commit(const Storage &nodes, const Storage &velocities,
              const Storage &metadata, const Storage &world_gate);
  const Storage &grid_velocity() const { return grid_; }
  const Storage &body_velocity() const { return body_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned nodes_ = 0, bodies_ = 0;
  Storage grid_, body_, errors_, reduced_;
  std::array<unsigned, 7> input_ids_{};
  unsigned gate_id_ = 0;
  bool proposed_ = false;
  std::array<sg_shader, 6> shaders_{};
  std::array<sg_pipeline, 6> pipelines_{};
};
} // namespace fidgets::physics::compute
