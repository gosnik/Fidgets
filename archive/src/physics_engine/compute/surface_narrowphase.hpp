#pragma once
#include "bounds.hpp"

namespace fidgets::physics::compute {
struct SurfaceNarrowphaseConfig {
    std::uint32_t proxy_capacity = 0, sample_capacity = 0, pair_capacity = 0, contact_capacity = 0;
};
// Discrete two-sided sphere/box versus triangle geometry. Uses ColliderBounds
// proxies and combined sample state; candidate pairs may come directly from Broadphase.
// Six records/contact:
// {rigid proxy, triangle proxy, rigid feature, triangle support mask},
// {rigid sample, triangle sample A, B, C},
// FP32 {barycentric weights.xyz, signed gap}, {normal toward rigid.xyz, sphere radius (box=0)},
// {rigid local point.xyz, UINT active=1}, {world surface point.xyz, 0}.
// This stage supplies geometry/indices, not material friction, history, impulses or CCD.
class SurfaceNarrowphase {
  public:
    ~SurfaceNarrowphase() { shutdown(); }
    SurfaceNarrowphase() = default;
    SurfaceNarrowphase(const SurfaceNarrowphase &) = delete;
    SurfaceNarrowphase &operator=(const SurfaceNarrowphase &) = delete;
    bool setup(SurfaceNarrowphaseConfig);
    void shutdown();
    // Metadata: x active proxies, y pairs on input / contacts on output,
    // z sticky errors, w active samples. Any failure invalidates the whole output.
    const Storage &build(const Storage &proxies, const Storage &geometry, const Storage &current,
                         const Storage &pairs, const Storage &metadata);
    SurfaceNarrowphaseConfig config() const { return config_; }
    // {required count (0 if unknown), capacity, errors, input pair count}.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint64_t resident_bytes() const;

  private:
    bool owns(sg_buffer) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t);
    SurfaceNarrowphaseConfig config_{};
    Primitives worklists_;
    Storage counts_, control_, contacts_, diagnostics_, parameters_;
    std::vector<Storage> errors_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 8> shaders_{};
    std::array<sg_pipeline, 8> pipelines_{};
};
} // namespace fidgets::physics::compute
