#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct GrainSurfaceFace {
    std::array<unsigned, 3> nodes{};
    unsigned domain = 0, generation = 0;
    Record filter{};
    float friction = 0, margin = 0;
};
struct GrainSurfacePackingInput {
    const Storage &spheres, &grain_motion, &rotations, &grain_ids, &grain_materials, &grain_filters;
    const Storage &nodes, &node_velocities, &grain_metadata, &elastic_metadata;
};
// Resident sample/proxy adapter for grain–elastic collision. Setup is the only
// topology/upload boundary; authoritative grain and node state remains external.
class GrainSurfacePacking {
  public:
    ~GrainSurfacePacking() { shutdown(); }
    bool setup(unsigned grains, const std::vector<Record> &node_identities,
               const std::vector<GrainSurfaceFace> &faces);
    void shutdown();
    void pack(const GrainSurfacePackingInput &);
    // Also call after downstream contact validation to propagate errors to both domains.
    void merge_errors(const GrainSurfacePackingInput &);
    const Storage &current() const { return current_; }
    const Storage &sample_motion() const { return sample_motion_; }
    const Storage &grain_motion() const { return grain_motion_; }
    const Storage &proxies() const { return proxies_; }
    const Storage &geometry() const { return geometry_; }
    const Storage &materials() const { return materials_; }
    const Storage &filters() const { return filters_; }
    const Storage &proxy_identities() const { return proxy_ids_; }
    const Storage &node_identities() const { return node_ids_; }
    const Storage &metadata() const { return metadata_; }
    unsigned samples() const { return grains_ + nodes_; }
    std::uint64_t resident_bytes() const;

  private:
    void validate(const GrainSurfacePackingInput &, bool merging) const;
    std::array<const Storage *, 10> inputs(const GrainSurfacePackingInput &) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned grains_ = 0, nodes_ = 0;
    bool packed_ = false;
    std::array<unsigned, 10> ids_{};
    Storage current_, sample_motion_, grain_motion_, proxies_, geometry_, materials_, filters_, proxy_ids_,
        node_ids_, metadata_, parameters_;
    std::array<sg_shader, 5> shaders_{};
    std::array<sg_pipeline, 5> pipelines_{};
};
} // namespace fidgets::physics::compute
