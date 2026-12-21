#pragma once
#include "dem_contacts.hpp"
#include "dem_history.hpp"
#include "dem_neighbors.hpp"
#include "segmented_reduction.hpp"
namespace fidgets::physics::compute {
struct DemGrainInput {
    const Storage &spheres;              // N: FP32 position.xyz,radius.
    const Storage &motion;               // 2N interleaved: velocity.xyz,mass; omega.xyz,spherical inertia.
    const Storage &rotation;             // N quaternions xyzw.
    const Storage &materials;            // 2N: kn,kt,cn,ct; mu,0,0,0.
    const Storage &identities, &filters; // N, DemNeighbors ABI.
    const Storage &settings;             // 2: dt,gravity.xyz; damping,stability,overlap/radius,travel/radius.
    const Storage &metadata;             // slot prefix,valid prefix,sticky error,opaque.
};
// Resident grain interval, with optional forces from other domains.
class DemGrainStep {
  public:
    DemGrainStep() = default;
    ~DemGrainStep() { shutdown(); }
    DemGrainStep(const DemGrainStep &) = delete;
    DemGrainStep &operator=(const DemGrainStep &) = delete;
    bool setup(DemNeighborConfig, unsigned history_visits = 4096);
    void shutdown();
    // Build private next state and validate history/state, including proposed
    // grain/grain overlap with regenerated neighbours. No authoritative writes.
    // Inputs remain allocated and unchanged until commit, except added metadata errors.
    // Optional 3N interleaved external records: force.xyz/assigned elastic energy;
    // torque.xyz/0; nonnegative stiffness and damping response sums.xy/0/0.
    // These are forces, not impulses. They are consumed once during prepare,
    // before the summed stability test, kick and drift. Inactive lanes are ignored.
    // Boundary owners must merge their errors into metadata before commit.
    // Optional 3N target records: world point/stiffness, local grip/damping,
    // {expected generation, enabled (0/1), 0, 0}. Consumed during prepare only.
    void prepare(const DemGrainInput &, const Storage *external = nullptr, const Storage *targets = nullptr);
    // Call only after all other domains validate against the same common error gate.
    void commit(const DemGrainInput &);
    const Storage &proposed() const {
        return proposed_;
    } // 4N: sphere,linear/mass,angular/inertia,quaternion.
    const Storage &accumulated() const {
        return accumulated_;
    } // 3N: force/half energy,torque,stiffness/damping.
    const Storage &contact_metadata() const { return contact_meta_; }
    const Storage &history() const { return history_.history(); }
    const Storage &history_keys() const { return history_.history_keys(); }
    const Storage &history_sorted() const { return history_.history_sorted(); }
    const Storage &history_metadata() const { return history_.history_metadata(); }
    const Storage &pairs() const { return neighbors_.pairs(); }
    std::uint64_t resident_bytes() const;

  private:
    void validate_inputs(const DemGrainInput &, const Storage *external = nullptr,
                         const Storage *targets = nullptr) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned, int parameter = 0);
    DemNeighborConfig config_{};
    std::array<unsigned, 8> prepared_{};
    bool ready_ = false;
    DemNeighbors neighbors_, proposal_neighbors_;
    DemHistoryCache history_;
    DemContacts law_;
    Primitives sorter_;
    SegmentedReduction reduction_;
    Storage control_, errors_, law_settings_, neighbor_meta_, contact_meta_, reduce_meta_, contact_keys_,
        kinematics_, arms_, materials_, contribution_keys_, force_values_, torque_values_, stability_values_,
        accumulated_, proposed_, parameters_, proposal_spheres_, proposal_meta_;
    std::array<sg_view, 3> parameter_views_{};
    std::array<sg_shader, 19> shaders_{};
    std::array<sg_pipeline, 19> pipelines_{};
};
} // namespace fidgets::physics::compute
