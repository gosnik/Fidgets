#pragma once
#include "bounds.hpp"
#include "broadphase.hpp"
#include "grain_surface_packing.hpp"
#include "surface_dem_step.hpp"
#include "surface_narrowphase.hpp"
namespace fidgets::physics::compute {
struct GrainSurfaceCollisionConfig {
    unsigned pairs = 2048, contacts = 2048, visits = 4096, history_visits = 4096;
    float max_overlap_fraction = .25f;
};
class GrainSurfaceCollision {
  public:
    ~GrainSurfaceCollision() { shutdown(); }
    bool setup(unsigned grains, const std::vector<Record> &nodes, const std::vector<GrainSurfaceFace> &faces,
               GrainSurfaceCollisionConfig = {});
    void shutdown();
    // Both resident settings buffers contain two records with timestep in record 0.x.
    void prepare(const GrainSurfacePackingInput &, const Storage &grain_settings,
                 const Storage &elastic_settings);
    // Discrete final geometry check, preserving force-stage samples and contacts.
    void validate_proposal(const GrainSurfacePackingInput &, const Storage &grain_proposal,
                           const Storage &node_proposal);
    void validate_finish(const GrainSurfacePackingInput &);
    void commit(const GrainSurfacePackingInput &);
    bool ready() const { return pairs_ != 0; }
    const SurfaceLoads &loads() const { return step_.loads(); }
    const DemHistoryCache &history() const { return step_.history(); }
    const Storage &metadata() const { return packing_.metadata(); }
    const Storage &diagnostics() const { return narrowphase_.diagnostics(); }
    const GrainSurfacePacking &packing() const { return packing_; }
    std::uint64_t resident_bytes() const;

  private:
    SurfaceDemStepInput step_input() const;
    const Storage &generate(const Storage &current, const Storage &previous, const Storage &metadata);
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned pairs_ = 0;
    bool prepared_ = false;
    const Storage *contacts_ = nullptr;
    GrainSurfacePacking packing_;
    ColliderBounds bounds_;
    Broadphase broadphase_;
    SurfaceNarrowphase narrowphase_;
    SurfaceDemStep step_;
    Primitives compact_;
    Storage entries_, compact_meta_, settings_, previous_, filtered_pairs_, saved_contacts_, proposal_meta_;
    std::array<sg_shader, 7> shaders_{};
    std::array<sg_pipeline, 7> pipelines_{};
};
} // namespace fidgets::physics::compute
