#pragma once
#include "dem_contacts.hpp"
#include "dem_history.hpp"
#include "surface_contact_keys.hpp"
#include "surface_contact_reduction.hpp"
#include "surface_dem.hpp"
#include "surface_kinematics.hpp"
#include "surface_loads.hpp"
#include "surface_reactions.hpp"

namespace fidgets::physics::compute {
struct SurfaceDemStepConfig {
    unsigned samples = 0, proxies = 0, contacts = 0;
    unsigned reduction_visits = 4096, history_visits = 4096;
};
struct SurfaceDemStepInput {
    // SurfaceNarrowphase geometry and metadata; see each producer's record ABI.
    const Storage &contacts, &current, &sample_motion, &grain_motion;
    const Storage &proxy_identities, &node_identities, &materials, &settings, &metadata;
};
// A resident grain/triangle contact interval. Loads are trial outputs; the containing
// world merges every participant's error into metadata before publishing any state.
class SurfaceDemStep {
  public:
    ~SurfaceDemStep() { shutdown(); }
    bool setup(SurfaceDemStepConfig, const std::vector<unsigned> &grain_samples,
               const std::vector<unsigned> &elastic_samples);
    void shutdown();
    void prepare(const SurfaceDemStepInput &);
    void validate_finish(const SurfaceDemStepInput &);
    void commit(const SurfaceDemStepInput &);
    const SurfaceLoads &loads() const { return loads_; }
    const DemHistoryCache &history() const { return history_; }
    const Storage &forces() const { return law_.forces(); }
    const Storage &diagnostics() const { return law_.diagnostics(); }
    std::uint64_t resident_bytes() const;

  private:
    std::array<const Storage *, 9> inputs(const SurfaceDemStepInput &) const;
    void validate(const SurfaceDemStepInput &, bool finishing) const;
    SurfaceDemStepConfig config_{};
    bool prepared_ = false;
    std::array<unsigned, 9> ids_{};
    SurfaceContactReduction reduction_;
    SurfaceKinematics motion_;
    SurfaceContactKeys keys_;
    SurfaceDem dem_;
    DemHistoryCache history_;
    DemContacts law_;
    SurfaceReactions reactions_;
    SurfaceLoads loads_;
};
} // namespace fidgets::physics::compute
