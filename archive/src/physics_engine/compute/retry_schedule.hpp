#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Device schedule for restarting a whole interval at successively halved steps.
// The owner restores its root checkpoint whenever rewind()[0].z is nonzero.
class RetrySchedule {
  public:
    RetrySchedule() = default;
    RetrySchedule(const RetrySchedule &) = delete;
    RetrySchedule &operator=(const RetrySchedule &) = delete;
    ~RetrySchedule() { shutdown(); }
    bool setup(float timestep, unsigned max_halvings,
               unsigned retry_mask = dem_step_exceeded | elastic_step_exceeded | rigid_step_exceeded |
                                     interface_residual_exceeded | mpm_step_exceeded);
    void shutdown();
    void begin();
    void prepare();
    void finish(const Storage &metadata);
    unsigned max_attempts() const { return max_attempts_; }
    // {dt bits, active, first subdivision, last subdivision}, {level,index,0,0}.
    const Storage &attempt() const { return attempt_; }
    // {level,index,status(0 running/1 accepted/2 failed),active attempts},
    // {restarts,observed errors,terminal error,0}.
    const Storage &state() const { return state_; }
    // Metadata ABI: z is nonzero iff the last active attempt requires root restore.
    const Storage &rewind() const { return rewind_; }
    std::uint64_t resident_bytes() const {
        return std::uint64_t(parameters_.count() + state_.count() + attempt_.count() + rewind_.count()) *
               sizeof(Record);
    }

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>);
    Storage parameters_, state_, attempt_, rewind_;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
    unsigned max_attempts_ = 0, submitted_ = 0;
    bool begun_ = false, prepared_ = false;
};
} // namespace fidgets::physics::compute
