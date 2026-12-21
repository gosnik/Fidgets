#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Adapter from resident sphere/triangle geometry and surface motion to DemContacts.
class SurfaceDem {
  public:
    SurfaceDem() = default;
    ~SurfaceDem() { shutdown(); }
    SurfaceDem(const SurfaceDem &) = delete;
    SurfaceDem &operator=(const SurfaceDem &) = delete;
    bool setup(unsigned samples, unsigned proxies, unsigned contacts);
    void shutdown();
    // current: 2S positions/orientations. grain_motion: 2S interleaved velocity /
    // inverse mass, angular velocity / inverse isotropic inertia. surface_motion:
    // SurfaceKinematics 2C ABI. materials: 2P interleaved kn,kt,cn,ct and mu,0,0,0;
    // only mu is used for the triangle. metadata uses SurfaceNarrowphase ABI.
    void evaluate(const Storage &contacts, const Storage &current, const Storage &grain_motion,
                  const Storage &surface_motion, const Storage &materials, const Storage &metadata);
    // Call after the DEM law and before reactions/publication to merge law errors.
    void merge_errors(const Storage &metadata);
    const Storage &kinematics() const { return kinematics_; } // DemContacts 2C ABI.
    const Storage &materials() const { return materials_; }   // DemContacts 2C ABI.
    const Storage &response() const { return response_; }     // C: response*K, response*D,0,0.
    const Storage &metadata() const { return metadata_; }     // C capacity, active contacts, errors,0.
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned samples_ = 0, proxies_ = 0, contacts_ = 0, shared_id_ = 0;
    Storage control_, metadata_, kinematics_, materials_, response_;
    std::array<sg_shader, 4> shaders_{};
    std::array<sg_pipeline, 4> pipelines_{};
};
} // namespace fidgets::physics::compute
