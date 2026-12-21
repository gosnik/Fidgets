#pragma once
#include "fault_trace.hpp"
#include "dem_rigid.hpp"
#include "rigid_elastic_step.hpp"
#include "rigid_solve.hpp"
namespace fidgets::physics::compute {
struct RigidGrainInput {
    DemGrainInput grains;
    RigidSolveInput rigid;
    const Storage &body_shapes, &body_identities, &body_filters, &body_materials;
};
struct RigidGrainConfig {
    RigidSolveConfig rigid;
    DemNeighborConfig grains;
    unsigned boundary_contacts = 0, boundary_visits = 4096, history_visits = 4096;
};
// Optional elastic participant. Setup consumes topology; interval buffers stay resident.
struct RigidGrainElasticConfig {
    DeformableDesc description;
    std::vector<DeviceAttachment> attachments;
    unsigned outer_iterations = 32;
    std::vector<DeviceSurfaceContact> surfaces;
    DynamicSurfacePoolConfig dynamic;
    bool external_node_targets = false;
};
struct RigidGrainElasticInput {
    ElasticInput elastic;
    const Storage &interface_settings;
    const Storage *surface_patches = nullptr;
    const DynamicSurfaceSlots *dynamic_slots = nullptr;
    const Storage *node_targets = nullptr, *node_forces = nullptr, *node_stability = nullptr;
};
// One shared GPU interval: DEM contacts kick both domains once, AVBD resolves
// rigid constraints, then motion and every solver history publish on one gate.
class RigidGrainStep {
  public:
    RigidGrainStep() = default;
    ~RigidGrainStep() { shutdown(); }
    RigidGrainStep(const RigidGrainStep &) = delete;
    RigidGrainStep &operator=(const RigidGrainStep &) = delete;
    bool setup(RigidGrainConfig, const Record *joint_history = nullptr,
               const RigidGrainElasticConfig *elastic = nullptr);
    void shutdown();
    // Optional targets use DemGrainStep's 3N ABI and join the same common gate.
    // They are consumed during prepare; commit publishes the saved proposal.
    // Optional external loads use DemGrainStep's 3N force/energy, torque/zero,
    // K/D/zero/zero ABI. They combine with boundary loads before the grain gate.
    void prepare(const RigidGrainInput &, const Storage *grain_targets = nullptr,
                 const Storage *grain_loads = nullptr, const RigidGrainElasticInput *elastic = nullptr, FaultTrace *trace = nullptr);
    void validate_finish(const RigidGrainInput &);
    void commit(const RigidGrainInput &);
    void step(const RigidGrainInput &in, const RigidGrainElasticInput *elastic = nullptr) {
        prepare(in, nullptr, nullptr, elastic);
        commit(in);
    }
    // Views are trial/diagnostic values. The caller retains authoritative input state.
    const DemGrainStep &grains() const { return grains_; }
    const DemRigidContacts &boundary() const { return boundary_; }
    const RigidSolve &rigid() const { return coupled_mode_ ? coupled_.rigid() : rigid_; }
    const RigidElasticStep &coupled() const { return coupled_; }
    bool has_elastic() const { return coupled_mode_; }
    const Storage &proposed_body_poses() const { return rigid().working(); }
    std::uint64_t resident_bytes() const;

  private:
    enum Kernel {
        Initialize,
        Bodies,
        Ownership,
        Motion,
        Kick,
        Gate,
        Post,
        Publish,
        Loads,
        ElasticBridge,
        KernelCount
    };
    std::array<const Storage *, 25> inputs(const RigidGrainInput &) const;
    void validate(const RigidGrainInput &, bool committing, const Storage *grain_targets = nullptr,
                  const Storage *grain_loads = nullptr) const;
    RigidSolveInput trial_input(const RigidGrainInput &) const;
    RigidElasticInput coupled_input(const RigidGrainInput &) const;
    void bridge(const RigidGrainInput &);
    void check_workspace(const Storage &) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned, bool parameters = false);
    void gate(const RigidGrainInput &);
    RigidGrainConfig config_{};
    bool ready_ = false, coupled_mode_ = false;
    std::array<const Storage *, 5> elastic_inputs_{};
    std::array<unsigned, 5> elastic_ids_{};
    std::array<unsigned, 25> prepared_{};
    DemGrainStep grains_;
    DemRigidContacts boundary_;
    RigidSolve rigid_;
    RigidElasticStep coupled_;
    Storage trial_poses_, trial_velocities_, trial_properties_, control_, errors_, parameters_, grain_loads_;
    std::array<sg_shader, KernelCount> shaders_{};
    std::array<sg_pipeline, KernelCount> pipelines_{};
};
} // namespace fidgets::physics::compute
