#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Degree-weighted simultaneous contact responses. Requires validated isolated
// exchange proposals. Output dissipation is a lower bound, not measured loss.
class MpmContactRelax {
public:
  MpmContactRelax() = default;
  ~MpmContactRelax() { shutdown(); }
  MpmContactRelax(const MpmContactRelax &) = delete;
  MpmContactRelax &operator=(const MpmContactRelax &) = delete;
  bool setup(unsigned contacts, unsigned nodes, unsigned bodies);
  void shutdown();
  // Freeze degrees for one solve: pair ownership and body motion modes stay
  // fixed.
  void prepare_degrees(const Storage &pairs, const Storage &metadata,
                       const Storage &velocities);
  void relax(const Storage &pairs, const Storage &exchange_metadata,
             const Storage &impulses, const Storage &velocities);
  const Storage &output() const { return output_; }
  std::uint64_t resident_bytes() const;

private:
  void count_degrees(const Storage &pairs, const Storage &metadata,
                     const Storage &velocities);
  unsigned prepared_pairs_ = 0;
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned capacity_ = 0;
  Storage output_, grid_degree_, body_degree_;
  std::array<sg_shader, 3> shaders_{};
  std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
