#pragma once
#include "primitives.hpp"
#include "segmented_reduction.hpp"
namespace fidgets::physics::compute {
// Conservative transfer at the triangle witness. Outputs use combined sample
// owner indices and can be sorted/reduced without CPU counts or floating atomics.
class SurfaceReactions {
  public:
    SurfaceReactions() = default;
    ~SurfaceReactions() { shutdown(); }
    SurfaceReactions(const SurfaceReactions &) = delete;
    SurfaceReactions &operator=(const SurfaceReactions &) = delete;
    bool setup(unsigned samples, unsigned contacts);
    void shutdown();
    // 6C contacts, 2S current, C force.xyz/unused, one surface metadata record.
    // Optional paired inputs: C {response*K,response*D,0,0} and S sample
    // velocity.xyz/inverse-mass records. Bounds go to each affected dynamic
    // owner, without another barycentric scaling (matching the CPU DEM bound).
    // Trial only: caller must merge the shared gate before any state publication.
    void evaluate(const Storage &contacts, const Storage &current, const Storage &forces,
                  const Storage &metadata, const Storage *stability = nullptr,
                  const Storage *sample_motion = nullptr);
    // Four records/contact: rigid sample followed by the three triangle samples.
    // Keys are {owner sample, contribution index, 0, 0}; values are force/0 and
    // torque about the owner's center/0. Node torque is zero; fixed nodes retain
    // their reaction force. metadata = {4C capacity, active contributions, error, 0}.
    const Storage &keys() const { return keys_; }
    const Storage &linear() const { return linear_; }
    const Storage &angular() const { return angular_; }
    const Storage &metadata() const { return metadata_; }
    // Summed values per combined sample; inactive owners are zeroed every call.
    const Storage &owner_forces() const { return owner_forces_; }
    const Storage &owner_torques() const { return owner_torques_; }
    const Storage &owner_stability() const { return owner_stability_; } // K,D,0,0 per sample.
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned samples_ = 0, contacts_ = 0, key_bits_ = 1;
    Storage control_, metadata_, keys_, linear_, angular_, reduce_meta_, owner_forces_, owner_torques_,
        stability_, owner_stability_;
    Primitives sorter_;
    SegmentedReduction reduction_;
    std::array<sg_shader, 6> shaders_{};
    std::array<sg_pipeline, 6> pipelines_{};
};
} // namespace fidgets::physics::compute
