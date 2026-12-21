#pragma once
#include "bounds.hpp"

namespace fidgets::physics::compute {
struct NarrowphaseConfig {
    std::uint32_t proxy_capacity = 0, sample_capacity = 0, pair_capacity = 0, contact_capacity = 0;
};
// Discrete sphere/box contact geometry, in canonical candidate order. Each contact
// occupies four Records: {proxy A, proxy B, reference feature, 0}, witness A xyz,
// witness B xyz, and {normal A->B xyz, signed separation}. Witnesses are world-space.
// This generates geometry only, not impulses, friction history or CCD.
class Narrowphase {
  public:
    Narrowphase() = default;
    ~Narrowphase() { shutdown(); }
    Narrowphase(const Narrowphase &) = delete;
    Narrowphase &operator=(const Narrowphase &) = delete;
    bool setup(NarrowphaseConfig config);
    void shutdown();
    // Inputs use ColliderBounds layouts. Metadata x active proxies, y candidate
    // pairs on entry / contacts on exit, z sticky errors, w active samples.
    // Requires distinct allocations and an unchanged candidate/state snapshot.
    // No allocations, transfers, waits or commit during execution.
    const Storage &build(const Storage &proxies, const Storage &geometry, const Storage &current,
                         const Storage &pairs, const Storage &metadata);
    NarrowphaseConfig config() const { return config_; }
    // required contacts (0 if unknown), pool capacity, errors, input pair count.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint64_t resident_bytes() const;

  private:
    bool owns(sg_buffer buffer) const;
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                  std::uint32_t groups);
    NarrowphaseConfig config_{};
    Primitives worklists_;
    Storage counts_, control_, contacts_, diagnostics_, parameters_;
    std::vector<Storage> errors_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 8> shaders_{};
    std::array<sg_pipeline, 8> pipelines_{};
};
} // namespace fidgets::physics::compute
