#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
class SurfaceContactKeys {
  public:
    SurfaceContactKeys() = default;
    ~SurfaceContactKeys() { shutdown(); }
    SurfaceContactKeys(const SurfaceContactKeys &) = delete;
    SurfaceContactKeys &operator=(const SurfaceContactKeys &) = delete;
    bool setup(unsigned samples, unsigned proxies, unsigned contacts);
    void shutdown();
    // 6C contacts, 2S current, P proxy identities {slot,generation,kind,alive},
    // S node identities {local node,domain slot,domain generation,alive}.
    // Proxy kinds: grain=0, deformable=2. Shared metadata uses surface ABI.
    // Output is the 3C/9-word DemHistoryCache key ABI; errors invalidate all keys.
    const Storage &evaluate(const Storage &contacts, const Storage &current, const Storage &identities,
                            const Storage &nodes, const Storage &metadata);
    const Storage &metadata() const { return metadata_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned samples_ = 0, proxies_ = 0, contacts_ = 0;
    Storage control_, metadata_, keys_;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
