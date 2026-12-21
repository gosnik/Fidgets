#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct BroadphaseConfig {
    std::uint32_t object_capacity = 0;
    std::uint32_t pair_capacity = 0;
    std::uint32_t max_visits_per_query = 4096;
    // Keep the Morton topology across steps when metadata.w identifies the same
    // indexed proxy stream. A full rebuild is forced at this interval; zero
    // disables the periodic quality rebuild.
    bool refit = false;
    std::uint32_t refit_period = 64;
};

// Conservative AABB candidates, not narrowphase contacts. Coordinates are FP32
// bits in xyz; source w is ignored. Filters: category, mask, signed group, reserved.
// Output: canonical original input indices in xy, zero zw. The caller's stable
// slot/generation mapping supplies persistent object identity to later stages.
class Broadphase {
  public:
    static constexpr std::uint32_t max_objects = Primitives::max_capacity / 2;
    Broadphase() = default;
    ~Broadphase() { shutdown(); }
    Broadphase(const Broadphase &) = delete;
    Broadphase &operator=(const Broadphase &) = delete;
    bool setup(BroadphaseConfig config);
    void shutdown();
    // Outside a Sokol pass. No allocations, transfers, counter reads or commit.
    // Metadata: x input count (preserved), y pair count, z sticky errors, w preserved.
    // With refit enabled, w is the caller's indexed-proxy identity/version and
    // must change whenever slot identity or ordering is replaced.
    // Optional static_flags uses x!=0 for a static indexed proxy. Full builds
    // place static leaves before dynamic leaves; classification changes are
    // validated on GPU and force a safe rebuild before a cached refit.
    // Any error invalidates all output. Inputs cannot alias each other/workspace.
    const Storage &build(const Storage &minimum, const Storage &maximum, const Storage &filters,
                         const Storage &metadata, const Storage *static_flags = nullptr);
    // required pair count (zero if unknown), capacity, errors, visit limit.
    // Explicit asynchronous diagnostic consumption is a caller-controlled slow path.
    const Storage &diagnostics() const { return diagnostics_; }
    // x active count, y cache hit (0 means rebuild), z periodic rebuild,
    // w exact unchanged active leaves retained without a storage write.
    // Like diagnostics(), this is an explicit asynchronous diagnostic read.
    const Storage &refit_diagnostics() const { return refit_; }
    BroadphaseConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    struct TreeLevel {
        std::uint32_t start, count;
    };
    bool owns(sg_buffer buffer) const;
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                  std::uint32_t groups);
    void tree(const Storage &minimum, const Storage &maximum, const Storage &keys, const Storage &metadata,
              bool sorted);
    BroadphaseConfig config_{};
    std::uint32_t leaves_ = 0;
    Primitives worklists_;
    Storage minimum_, maximum_, keys_, static_flags_, order_, cached_order_, cache_state_, refit_, counts_, pair_masks_, pairs_, diagnostics_,
        parameters_;
    std::vector<TreeLevel> levels_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 17> shaders_{};
    std::array<sg_pipeline, 17> pipelines_{};
};
} // namespace fidgets::physics::compute
