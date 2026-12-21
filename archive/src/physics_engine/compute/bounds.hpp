#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
enum class ProxyKind : std::uint32_t { sphere = 0, box = 1, triangle = 2, segment = 3 };
constexpr std::uint32_t swept_proxy = 1u << 8;
struct BoundsConfig {
    std::uint32_t proxy_capacity = 0, sample_capacity = 0;
};
struct BoundsResult {
    const Storage &minimum, &maximum;
};

// Indexed device geometry -> conservative broadphase AABBs. State is SoA inside
// each buffer: sample_capacity position records, then quaternion records (xyzw).
// Vertex proxies only read positions. Current/previous arrays stay authoritative
// on device; no CPU pose reconstruction is required.
class ColliderBounds {
  public:
    ColliderBounds() = default;
    ~ColliderBounds() { shutdown(); }
    ColliderBounds(const ColliderBounds &) = delete;
    ColliderBounds &operator=(const ColliderBounds &) = delete;
    bool setup(BoundsConfig config);
    void shutdown();
    // Proxy: kind|swept_proxy, sample a, sample b, sample c. Geometry: half xyz
    // (box), radius x (sphere/segment), ignored xyz (triangle); margin w >= 0.
    // Metadata: active proxy count, output count, sticky errors, active samples.
    // Only swept proxies read previous state. Linear vertex/centre trajectories
    // are assumed; swept boxes conservatively cover arbitrary intermediate rotation.
    // No allocations, uploads, reads, waits or commit. Call outside a Sokol pass.
    BoundsResult build(const Storage &proxies, const Storage &geometry, const Storage &current,
                       const Storage &previous, const Storage &metadata);
    BoundsConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    bool owns(sg_buffer buffer) const;
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                  std::uint32_t groups);
    BoundsConfig config_{};
    Storage minimum_, maximum_, parameters_;
    std::vector<Storage> errors_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
