#pragma once
#include "bounds.hpp"
#include "broadphase.hpp"
#include "dem_grains.hpp"
namespace fidgets::physics::compute {
struct DemRigidInput {
    const Storage &poses, &velocities, &properties; // RigidSolve 2M/3M/M ABI.
    const Storage &shapes;                          // M: full size.xyz, UINT sphere=0/box=1/hidden=2.
    const Storage &identities, &filters;            // M: generation/alive/0/0; category/mask/group/0.
    const Storage &materials;                       // M: friction.x, other fields ignored.
    const Storage &settings, &metadata;             // RigidIntegration 2/1 ABI; same dt/gravity as grains.
};
struct DemRigidConfig {
    unsigned grains = 0, bodies = 0, contacts = 0;
    unsigned broadphase_visits = 4096, history_visits = 4096;
};
// Resident grain/sphere-or-box boundary contacts. Owns friction history and trial
// load accumulators; motion is integrated by the domain solvers, once per interval.
class DemRigidContacts {
  public:
    ~DemRigidContacts() { shutdown(); }
    DemRigidContacts() = default;
    DemRigidContacts(const DemRigidContacts &) = delete;
    DemRigidContacts &operator=(const DemRigidContacts &) = delete;
    bool setup(DemRigidConfig);
    void shutdown();
    // Fixed body velocity/inertia payload is ignored. Prescribed poses are advanced
    // privately by dt before contact generation, matching the CPU world ordering.
    // Dynamic poses stay at the interval start. No authoritative motion writes.
    void prepare(const DemGrainInput &, const DemRigidInput &);
    // Validate final grain spheres (4N interleaved proposal) against solved body
    // poses (2M). Reuses collision scratch, preserving force-stage contacts/history.
    // Call after every participant has prepared and before any state publishes.
    void validate_proposal(const Storage &grain_proposal, const Storage &body_poses,
                           const Storage &grain_metadata, const Storage &body_metadata);
    // Merge failures after all participants have prepared, before any publishes.
    // Caller must retain the same metadata allocations and input prefixes.
    void merge_errors(const Storage &grain_metadata, const Storage &body_metadata);
    void commit(const Storage &grain_metadata, const Storage &body_metadata);
    const Storage &grain_accumulated() const { return grain_accumulated_; }
    const Storage &body_accumulated() const { return body_accumulated_; }
    // 3 records/owner: force/assigned energy, torque/0, stiffness/damping/0/0.
    // Fixed/prescribed bodies also retain force/torque for reaction diagnostics;
    // their stability contribution is zero and they must not receive a kick.
    const Storage &contact_forces() const { return law_.forces(); }
    const Storage &contact_metadata() const { return contact_meta_; }
    const Storage &geometry() const { return contacts_; } // 4C, documented in gpu-dem-rigid-contacts.md.
    const Storage &history() const { return history_.history(); }
    const Storage &history_keys() const { return history_.history_keys(); }
    const Storage &history_sorted() const { return history_.history_sorted(); }
    const Storage &history_metadata() const { return history_.history_metadata(); }
    const Storage &control() const { return control_; } // record 3.x: FP32 minimum live grain radius.
    const Storage &raw_proxies() const { return raw_; } // Five records per grain, then body.
    std::uint64_t resident_bytes() const;

  private:
    enum Kernel {
        Prepare,
        Grain,
        Minimum,
        Body,
        Properties,
        Keys,
        ProxyGate,
        Pack,
        CollisionGate,
        Geometry,
        ContactGate,
        ContactPack,
        Kinematics,
        Material,
        LawGate,
        Contributions,
        ReduceGate,
        Accumulate,
        Finish,
        Proposal,
        KernelCount
    };
    void validate(const DemGrainInput &, const DemRigidInput &) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned, int parameter = -1);
    std::array<const Storage *, 30> workspace() const;
    DemRigidConfig config_{};
    bool ready_ = false;
    unsigned grain_meta_id_ = 0, body_meta_id_ = 0;
    ColliderBounds bounds_;
    Broadphase broadphase_;
    Primitives proxy_compact_, contact_compact_, sorter_;
    SegmentedReduction reduction_;
    DemHistoryCache history_;
    DemContacts law_;
    Storage control_, errors_, parameters_, law_settings_, raw_, proxy_keys_, proxy_meta_, packed_, proxies_,
        geometry_, samples_, unused_previous_, family_filters_, collision_meta_, candidate_keys_,
        candidate_geometry_, compact_meta_, contacts_, contact_keys_, contact_meta_, kinematics_, arms_,
        materials_, contribution_keys_, force_values_, torque_values_, stability_values_, reduce_meta_,
        grain_accumulated_, body_accumulated_;
    std::array<sg_view, 3> parameter_views_{};
    std::array<sg_shader, KernelCount> shaders_{};
    std::array<sg_pipeline, KernelCount> pipelines_{};
};
} // namespace fidgets::physics::compute
