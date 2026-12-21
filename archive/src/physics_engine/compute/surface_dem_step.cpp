#include "surface_dem_step.hpp"
#include <stdexcept>

namespace fidgets::physics::compute {
bool SurfaceDemStep::setup(SurfaceDemStepConfig c, const std::vector<unsigned> &grains,
                           const std::vector<unsigned> &nodes) {
    shutdown();
    if (!reduction_.setup(c.contacts, c.proxies, c.reduction_visits) ||
        !motion_.setup(c.samples, c.contacts) || !keys_.setup(c.samples, c.proxies, c.contacts) ||
        !dem_.setup(c.samples, c.proxies, c.contacts) || !history_.setup(c.contacts, c.history_visits) ||
        !law_.setup(c.contacts) || !reactions_.setup(c.samples, c.contacts) ||
        !loads_.setup(c.samples, grains, nodes)) {
        shutdown();
        return false;
    }
    config_ = c;
    return true;
}
void SurfaceDemStep::shutdown() {
    reduction_.shutdown();
    motion_.shutdown();
    keys_.shutdown();
    dem_.shutdown();
    history_.shutdown();
    law_.shutdown();
    reactions_.shutdown();
    loads_.shutdown();
    config_ = {};
    prepared_ = false;
    ids_ = {};
}
std::array<const Storage *, 9> SurfaceDemStep::inputs(const SurfaceDemStepInput &v) const {
    return {&v.contacts,        &v.current,   &v.sample_motion, &v.grain_motion, &v.proxy_identities,
            &v.node_identities, &v.materials, &v.settings,      &v.metadata};
}
void SurfaceDemStep::validate(const SurfaceDemStepInput &v, bool finishing) const {
    if (finishing != prepared_)
        throw std::logic_error("Surface DEM step phase mismatch");
    const auto in = inputs(v);
    const auto &c = config_;
    const unsigned sizes[] = {
        6 * c.contacts, 2 * c.samples, c.samples, 2 * c.samples, c.proxies, c.samples, 2 * c.proxies, 1, 1};
    for (unsigned i = 0; i < in.size(); ++i) {
        if (!c.samples || in[i]->count() != sizes[i])
            throw std::invalid_argument("Surface DEM step input allocation");
        if (finishing && in[i]->buffer().id != ids_[i])
            throw std::invalid_argument("Surface DEM step prepared allocation changed");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("Surface DEM step input alias");
        // Every externally exposed workspace is excluded before any dispatch.
        for (auto *s :
             {&loads_.grain_loads(), &loads_.elastic_forces(), &loads_.elastic_stability(),
              &history_.working(), &history_.history(), &history_.history_keys(),
              &history_.history_metadata(), &history_.matches(), &law_.forces(), &law_.diagnostics()})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface DEM step workspace alias");
    }
}
void SurfaceDemStep::prepare(const SurfaceDemStepInput &v) {
    validate(v, false);
    const auto in = inputs(v);
    for (unsigned i = 0; i < in.size(); ++i)
        ids_[i] = in[i]->buffer().id;
    const auto &contacts = reduction_.build(v.contacts, v.proxy_identities, v.metadata);
    const auto &motion = motion_.evaluate(contacts, v.current, v.sample_motion, v.metadata);
    const auto &keys = keys_.evaluate(contacts, v.current, v.proxy_identities, v.node_identities, v.metadata);
    dem_.evaluate(contacts, v.current, v.grain_motion, motion, v.materials, v.metadata);
    history_.prepare(keys, dem_.metadata());
    law_.evaluate({dem_.kinematics(), dem_.materials(), history_.working(), v.settings, dem_.metadata()});
    // This publishes only to the private history proposal, never accepted history.
    law_.commit(history_.working(), dem_.metadata());
    dem_.merge_errors(v.metadata);
    reactions_.evaluate(contacts, v.current, law_.forces(), v.metadata, &dem_.response(), &v.sample_motion);
    dem_.merge_errors(v.metadata);
    loads_.evaluate(reactions_.owner_forces(), reactions_.owner_torques(), reactions_.owner_stability(),
                    v.metadata);
    dem_.merge_errors(v.metadata);
    prepared_ = true;
    validate_finish(v);
}
void SurfaceDemStep::validate_finish(const SurfaceDemStepInput &v) {
    validate(v, true);
    dem_.merge_errors(v.metadata);
    history_.validate(dem_.metadata());
    dem_.merge_errors(v.metadata);
}
void SurfaceDemStep::commit(const SurfaceDemStepInput &v) {
    validate_finish(v);
    history_.commit(dem_.metadata());
    prepared_ = false;
    ids_ = {};
}
std::uint64_t SurfaceDemStep::resident_bytes() const {
    return reduction_.resident_bytes() + motion_.resident_bytes() + keys_.resident_bytes() +
           dem_.resident_bytes() + history_.resident_bytes() + law_.resident_bytes() +
           reactions_.resident_bytes() + loads_.resident_bytes();
}
} // namespace fidgets::physics::compute
