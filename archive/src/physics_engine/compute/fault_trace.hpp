#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
enum class FaultStage : unsigned {
    surface_prepare,
    rigid_boundary_prepare,
    grain_prepare,
    rigid_elastic_prepare,
    rigid_post_motion,
    rigid_boundary_proposal,
    total_contact_budget,
    surface_proposal,
    world_finish,
    count
};
// Optional resident diagnostic. Retains the first failure until shutdown/reset.
class FaultTrace {
  public:
    ~FaultTrace() { shutdown(); }
    bool setup(const Storage &clock);
    void shutdown();
    void capture(FaultStage, const Storage &metadata);
    const Storage &records() const { return records_; }
    std::uint64_t resident_bytes() const { return 16ull * (records_.count() + parameters_.count()); }

  private:
    const Storage *clock_ = nullptr;
    Storage records_, parameters_;
    std::array<sg_view, unsigned(FaultStage::count)> stages_{};
    sg_shader shader_{};
    sg_pipeline pipeline_{};
};
} // namespace fidgets::physics::compute
