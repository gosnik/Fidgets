#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Moving-triangle data for the six-record SurfaceNarrowphase contact ABI.
class SurfaceKinematics {
  public:
    ~SurfaceKinematics() { shutdown(); }
    SurfaceKinematics() = default;
    SurfaceKinematics(const SurfaceKinematics &) = delete;
    SurfaceKinematics &operator=(const SurfaceKinematics &) = delete;
    bool setup(unsigned samples, unsigned contacts);
    void shutdown();
    // current: 2S combined position/orientation records; motion: S velocity.xyz/inverse mass.
    // metadata: active proxies, contacts, sticky errors, active samples.
    // Output: 2C interleaved point velocity.xyz / sum(weight² * inverse mass), spin.xyz / 0.
    // A failed stage invalidates the contact prefix; callers must observe the shared gate.
    const Storage &evaluate(const Storage &contacts, const Storage &current, const Storage &motion,
                            const Storage &metadata);
    std::uint64_t resident_bytes() const;

  private:
    unsigned samples_ = 0, contacts_ = 0;
    Storage control_, errors_, output_;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
};
} // namespace fidgets::physics::compute
