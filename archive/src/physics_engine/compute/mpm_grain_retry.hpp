#pragma once
#include "mpm_grain_step.hpp"
#include "retry_schedule.hpp"
namespace fidgets::physics::compute {
// Bounded whole-interval restart for the material/grain component. The borrowed
// component and source allocations must outlive this coordinator. This is not a
// multi-family world scheduler; commands/topology must remain fixed during
// step.
class MpmGrainRetry {
public:
  ~MpmGrainRetry() { shutdown(); }
  bool setup(MpmGrainStep &, const MpmGrainInput &, float timestep,
             unsigned max_halvings);
  void shutdown();
  void step(const MpmGrainInput &, const Storage *external_forces = nullptr);
  const Storage &clock() const {
    return clock_;
  } // low/high ticks, error, accepted
  const RetrySchedule &schedule() const { return retry_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>);
  MpmGrainStep *component_ = nullptr;
  StateCheckpoint root_, attempt_gate_;
  RetrySchedule retry_;
  Storage parameters_, inactive_, clock_;
  std::array<const Storage *, 14> input_sources_{};
  std::array<unsigned, 14> input_ids_{};
  std::array<sg_shader, 2> shaders_{};
  std::array<sg_pipeline, 2> pipelines_{};
};
} // namespace fidgets::physics::compute
