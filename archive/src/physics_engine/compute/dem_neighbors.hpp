#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
struct DemNeighborConfig {
    unsigned grain_capacity = 0, contact_capacity = 0, max_visits_per_query = 4096;
};
// Resident mixed-radius sphere contacts. Exact full-cell matching follows hashing.
class DemNeighbors {
  public:
    DemNeighbors() = default;
    ~DemNeighbors() { shutdown(); }
    DemNeighbors(const DemNeighbors &) = delete;
    DemNeighbors &operator=(const DemNeighbors &) = delete;
    bool setup(DemNeighborConfig);
    void shutdown();
    // spheres[N]: FP32 position.xyz,radius. identities[N]: generation,alive(0/1),0,0.
    // filters[N]: category,mask,signed group,0. metadata[1]: slot prefix,contacts,error,opaque.
    // Inactive slots ignore sphere/filter payload; live generation must be nonzero.
    // No input mutation except metadata. Any error invalidates all output and sets count=0.
    const Storage &build(const Storage &spheres, const Storage &identities, const Storage &filters,
                         const Storage &metadata);
    // Canonical slot A < B and generation A/B. Only strictly overlapping spheres.
    const Storage &pairs() const { return pairs_; }
    // FP32 power-of-two cell width, required contact count, errors, visit budget.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    bool owns(sg_buffer) const;
    DemNeighborConfig config_{};
    Primitives sorter_, scanner_;
    Storage parameters_, control_, errors_, keys_, cells_, counts_, sort_meta_, scan_meta_, pairs_,
        diagnostics_;
    std::array<sg_shader, 7> shaders_{};
    std::array<sg_pipeline, 7> pipelines_{};
};
} // namespace fidgets::physics::compute
