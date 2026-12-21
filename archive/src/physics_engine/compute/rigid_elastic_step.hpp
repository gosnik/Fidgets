#pragma once
#include "attachment_coupling.hpp"
#include "rigid_solve.hpp"
#include "surface_coupling.hpp"

namespace fidgets::physics::compute {
struct RigidElasticInput {
    const Storage &poses, &velocities, &properties, &integration_settings, &primal_settings, &rigid_metadata;
    ElasticInput elastic;
    const Storage &interface_settings;
};
struct RigidElasticConstraints {
    const Storage &joint_edges, &joint_definitions, &joint_metadata;
    const Storage &contact_cache, &contact_metadata, &joint_settings, &contact_settings;
};
struct DynamicSurfacePoolConfig {
    unsigned capacity = 0, max_colors = 64, max_rounds = 64, max_visits = 4096, max_body_contacts = 4096;
};
// One transaction for rigid bodies and an elastic domain linked by attachments.
// Optional rigid joints/contacts share the same primal solve and acceptance gate.
// The world owns authoritative buffers, collision generation, contact-cache
// commit, accepted clock, lifecycle and render history.
class RigidElasticStep {
  public:
    ~RigidElasticStep() { shutdown(); }
    RigidElasticStep() = default;
    RigidElasticStep(const RigidElasticStep &) = delete;
    RigidElasticStep &operator=(const RigidElasticStep &) = delete;
    bool setup(unsigned bodies, const DeformableDesc &, const std::vector<DeviceAttachment> &,
               unsigned local_iterations = 12, unsigned outer_iterations = 32,
               const std::vector<DeviceSurfaceContact> &surfaces = {}, DynamicSurfacePoolConfig dynamic = {},
               bool external_node_targets = false);
    bool setup(RigidSolveConfig, const DeformableDesc &, const std::vector<DeviceAttachment> &,
               unsigned outer_iterations = 32, const Record *joint_history = nullptr,
               const std::vector<DeviceSurfaceContact> &surfaces = {}, DynamicSurfacePoolConfig dynamic = {},
               bool external_node_targets = false);
    void shutdown();
    // Prepare computes a complete trial interval without publishing motion/history.
    // Optional external node forces and summed K/D use ElasticSolve::begin's ABI.
    // Only error flags may change between prepare and commit. All input Storage
    // objects must remain alive at the same allocations until commit completes.
    void prepare(const RigidElasticInput &, const RigidElasticConstraints * = nullptr,
                 const Storage *surface_patches = nullptr, const DynamicSurfaceSlots *dynamic_slots = nullptr,
                 const Storage *node_targets = nullptr, const Storage *node_forces = nullptr,
                 const Storage *node_stability = nullptr);
    // Refresh every final error gate without publication, for a containing transaction.
    void validate_finish(const RigidElasticInput &);
    void commit(const RigidElasticInput &);
    void step(const RigidElasticInput &, const RigidElasticConstraints * = nullptr,
              const Storage *surface_patches = nullptr, const DynamicSurfaceSlots *dynamic_slots = nullptr,
              const Storage *node_targets = nullptr, const Storage *node_forces = nullptr,
              const Storage *node_stability = nullptr);
    const AttachmentCoupling &attachments() const { return attachments_; }
    const ElasticSolve &elastic() const { return elastic_; }
    const RigidSolve &rigid() const { return rigid_; }
    const SurfaceCoupling &surfaces() const { return surfaces_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    void validate(const RigidElasticInput &) const;
    unsigned bodies_ = 0, nodes_ = 0, local_iterations_ = 0, outer_iterations_ = 0;
    Storage trial_poses_, trial_velocities_;
    RigidSolve rigid_;
    Storage empty_joint_edges_, empty_joint_definitions_, empty_joint_meta_, empty_contact_cache_,
        empty_contact_meta_, empty_joint_settings_, empty_contact_settings_;
    ElasticSolve elastic_;
    AttachmentCoupling attachments_;
    SurfaceCoupling surfaces_;
    Storage interface_forces_, combined_targets_;
    bool external_node_targets_ = false;
    bool has_surfaces_ = false;
    bool dynamic_surfaces_ = false;
    bool prepared_ = false;
    std::array<const Storage *, 21> prepared_buffers_{};
    std::array<unsigned, 21> prepared_ids_{};
    std::array<sg_shader, 6> shaders_{};
    std::array<sg_pipeline, 6> pipelines_{};
};
} // namespace fidgets::physics::compute
