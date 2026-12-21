#pragma once
#include "surface_coupling.hpp"

namespace fidgets::physics::compute {
struct SurfaceContactSlotsConfig {
    unsigned bodies = 0, nodes = 0, proxies = 0, samples = 0, contacts = 0;
};
// Maps SurfaceNarrowphase's generated sample identities and proxy materials to
// the dynamic surface interface. No host observation or persistent warmstart.
class SurfaceContactSlots {
  public:
    SurfaceContactSlots() = default;
    ~SurfaceContactSlots() { shutdown(); }
    SurfaceContactSlots(const SurfaceContactSlots &) = delete;
    SurfaceContactSlots &operator=(const SurfaceContactSlots &) = delete;
    bool setup(SurfaceContactSlotsConfig);
    void shutdown();
    // contacts: six records per capacity slot, from SurfaceNarrowphase.
    // collision_metadata: {active proxies, contacts, sticky errors, active samples}.
    // sample_owners: {domain (1 rigid / 2 elastic), domain index, opaque, opaque}.
    // materials: one FP32 {friction, opaque, opaque, opaque} per proxy.
    // The source prefix must contain active generated contacts. Inactive capacity
    // is ignored. Any error invalidates all output slots through metadata.z.
    void build(const Storage &contacts, const Storage &collision_metadata, const Storage &sample_owners,
               const Storage &materials);
    DynamicSurfaceSlots slots() const { return {definitions_, metadata_}; }
    const Storage &patches() const { return patches_; }
    SurfaceContactSlotsConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    SurfaceContactSlotsConfig config_{};
    Storage definitions_, patches_, metadata_, control_, parameters_;
    std::array<sg_shader, 2> shaders_{};
    std::array<sg_pipeline, 2> pipelines_{};
};
} // namespace fidgets::physics::compute
