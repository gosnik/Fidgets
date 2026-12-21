#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
// Gather reduced surface reactions into solver-local slots. The immutable maps
// belong to the world's sample packing, not contact identity/history. Rebuild at
// a topology edit; the producer validates live identities before evaluating loads.
class SurfaceLoads {
  public:
    ~SurfaceLoads() { shutdown(); }
    bool setup(unsigned samples, const std::vector<unsigned> &grain_samples,
               const std::vector<unsigned> &elastic_samples);
    void shutdown();
    // S force/0, torque/0, K/D/0/0 records and surface metadata
    // {active proxies, active contacts, sticky errors, active samples}.
    // UINT_MAX mapping slots and samples outside the active prefix produce zero.
    // No publication: errors join metadata before the owner commits any solver.
    void evaluate(const Storage &forces, const Storage &torques, const Storage &stability,
                  const Storage &metadata);
    const Storage &grain_loads() const { return grains_; }    // Interleaved 3G: force/0, torque/0, K/D/0/0.
    const Storage &elastic_forces() const { return forces_; } // N force/0, including fixed reactions.
    const Storage &elastic_stability() const { return stability_; } // N K/D/0/0.
    // Empty domains have one dummy record, never dispatched as a live slot.
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned samples_ = 0, grain_count_ = 0, node_count_ = 0;
    Storage grain_map_, node_map_, control_, errors_, grains_, forces_, stability_;
    std::array<sg_shader, 4> shaders_{};
    std::array<sg_pipeline, 4> pipelines_{};
};
} // namespace fidgets::physics::compute
