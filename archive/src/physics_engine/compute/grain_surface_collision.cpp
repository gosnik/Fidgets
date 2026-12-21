#include "grain_surface_collision.hpp"
#include "../../../shaders/grain_surface_collision.glsl.h"
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
namespace fidgets::physics::compute {
bool GrainSurfaceCollision::setup(unsigned g, const std::vector<Record> &n,
                                  const std::vector<GrainSurfaceFace> &f, GrainSurfaceCollisionConfig c) {
    shutdown();
    if (!std::isfinite(c.max_overlap_fraction) || c.max_overlap_fraction <= 0 || c.max_overlap_fraction > .5f)
        throw std::invalid_argument("Grain/surface overlap limit");
    std::vector<unsigned> grains(g), nodes(n.size());
    std::iota(grains.begin(), grains.end(), 0u);
    std::iota(nodes.begin(), nodes.end(), g);
    const unsigned s = g + n.size(), p = g + f.size();
    if (!packing_.setup(g, n, f) || !bounds_.setup({p, s}) || !broadphase_.setup({p, c.pairs, c.visits}) ||
        !narrowphase_.setup({p, s, c.pairs, c.contacts}) ||
        !step_.setup({s, p, c.contacts, c.visits, c.history_visits}, grains, nodes) ||
        !compact_.setup(c.pairs, "physics-state-grain-surface-pairs")) {
        shutdown();
        return false;
    }
    Record setting{};
    std::memcpy(&setting.y, &c.max_overlap_fraction, 4);
    if (!saved_contacts_.setup(6 * c.contacts, "physics-state-grain-surface-force-contacts") ||
        !proposal_meta_.setup(1, "physics-state-grain-surface-proposal-meta") ||
        !filtered_pairs_.setup(c.pairs, "physics-state-grain-surface-narrow-pairs") ||
        !previous_.setup(2 * s, "physics-state-grain-surface-previous") ||
        !entries_.setup(c.pairs, "physics-state-grain-surface-pair-entries") ||
        !compact_meta_.setup(1, "physics-state-grain-surface-pair-meta") ||
        !settings_.setup(1, "physics-state-grain-surface-dem-settings", &setting)) {
        shutdown();
        return false;
    }
    const auto b = sg_query_backend();
    const sg_shader_desc *desc[] = {gsc_filter_shader_desc(b),   gsc_count_shader_desc(b),
                                    gsc_snapshot_shader_desc(b), gsc_overlap_shader_desc(b),
                                    gsc_proposal_shader_desc(b), gsc_proposal_gate_shader_desc(b),
                                    gsc_timestep_shader_desc(b)};
    for (unsigned i = 0; i < 7; ++i) {
        shaders_[i] = sg_make_shader(desc[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = shaders_[i];
        p.label = desc[i]->label;
        pipelines_[i] = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    pairs_ = c.pairs;
    return true;
}
void GrainSurfaceCollision::shutdown() {
    packing_.shutdown();
    bounds_.shutdown();
    broadphase_.shutdown();
    narrowphase_.shutdown();
    step_.shutdown();
    compact_.shutdown();
    for (auto *s : {&entries_, &compact_meta_, &settings_, &previous_, &filtered_pairs_, &saved_contacts_,
                    &proposal_meta_})
        s->shutdown();
    for (auto &p : pipelines_) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : shaders_) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
    pairs_ = 0;
    prepared_ = false;
    contacts_ = nullptr;
}
void GrainSurfaceCollision::dispatch(unsigned k, std::initializer_list<sg_view> v, unsigned n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto s : v)
        b.views[i++] = s;
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
SurfaceDemStepInput GrainSurfaceCollision::step_input() const {
    return {*contacts_,
            packing_.current(),
            packing_.sample_motion(),
            packing_.grain_motion(),
            packing_.proxy_identities(),
            packing_.node_identities(),
            packing_.materials(),
            settings_,
            packing_.metadata()};
}
void GrainSurfaceCollision::prepare(const GrainSurfacePackingInput &v, const Storage &grain_settings,
                                    const Storage &elastic_settings) {
    if (!ready() || prepared_)
        throw std::logic_error("Grain/surface collision prepare phase");
    if (grain_settings.count() != 2 || elastic_settings.count() != 2 ||
        grain_settings.buffer().id == elastic_settings.buffer().id)
        throw std::invalid_argument("Grain/surface resident timestep allocation");
    for (const auto *source : {&grain_settings, &elastic_settings})
        for (const auto *destination :
             std::initializer_list<const Storage *>{&settings_, &packing_.metadata()})
            if (source->buffer().id == destination->buffer().id)
                throw std::invalid_argument("Grain/surface timestep workspace alias");
    packing_.pack(v);
    const auto &m = packing_.metadata();
    sg_pass snapshot{};
    snapshot.compute = true;
    begin_compute_pass(&snapshot);
    dispatch(6, {grain_settings.view(), elastic_settings.view(), settings_.view(), m.view()}, 1);
    dispatch(2, {packing_.current().view(), previous_.view()}, (previous_.count() + 127) / 128);
    end_compute_pass();
    const auto &generated = generate(packing_.current(), previous_, m);
    begin_compute_pass(&snapshot);
    dispatch(2, {generated.view(), saved_contacts_.view()}, (generated.count() + 127) / 128);
    end_compute_pass();
    contacts_ = &saved_contacts_;
    step_.prepare(step_input());
    prepared_ = true;
    validate_finish(v);
}
const Storage &GrainSurfaceCollision::generate(const Storage &current, const Storage &previous,
                                               const Storage &m) {
    const auto bounds = bounds_.build(packing_.proxies(), packing_.geometry(), current, previous, m);
    const auto &pairs = broadphase_.build(bounds.minimum, bounds.maximum, packing_.filters(), m);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {pairs.view(), packing_.proxies().view(), m.view(), entries_.view(), compact_meta_.view()},
             (pairs_ + 127) / 128);
    end_compute_pass();
    const auto &filtered = compact_.compact(entries_, compact_meta_);
    begin_compute_pass(&p);
    dispatch(1, {m.view(), compact_meta_.view(), filtered.view(), filtered_pairs_.view()},
             (pairs_ + 127) / 128);
    end_compute_pass();
    const auto &contacts =
        narrowphase_.build(packing_.proxies(), packing_.geometry(), current, filtered_pairs_, m);
    begin_compute_pass(&p);
    dispatch(3, {contacts.view(), settings_.view(), m.view()}, (contacts.count() / 6 + 127) / 128);
    end_compute_pass();
    return contacts;
}
void GrainSurfaceCollision::validate_proposal(const GrainSurfacePackingInput &v, const Storage &grains,
                                              const Storage &nodes) {
    if (!prepared_ || grains.count() != 4 * v.spheres.count() || nodes.count() != v.nodes.count() ||
        grains.buffer().id == nodes.buffer().id)
        throw std::invalid_argument("Grain/surface proposal phase or allocation");
    for (const auto *input : {&grains, &nodes})
        for (const auto *scratch : std::initializer_list<const Storage *>{
                 &previous_, &saved_contacts_, &proposal_meta_, &packing_.current(), &packing_.metadata(),
                 &packing_.sample_motion(), &packing_.grain_motion()})
            if (input->buffer().id == scratch->buffer().id)
                throw std::invalid_argument("Grain/surface proposal workspace alias");
    validate_finish(v);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(4,
             {grains.view(), nodes.view(), packing_.current().view(), packing_.metadata().view(),
              previous_.view(), proposal_meta_.view()},
             (packing_.samples() + 127) / 128);
    end_compute_pass();
    generate(previous_, packing_.current(), proposal_meta_);
    begin_compute_pass(&p);
    dispatch(5, {proposal_meta_.view(), packing_.metadata().view()}, 1);
    end_compute_pass();
    validate_finish(v);
}
void GrainSurfaceCollision::validate_finish(const GrainSurfacePackingInput &v) {
    if (!prepared_)
        throw std::logic_error("Grain/surface validation requires prepare");
    packing_.merge_errors(v);
    step_.validate_finish(step_input());
    packing_.merge_errors(v);
}
void GrainSurfaceCollision::commit(const GrainSurfacePackingInput &v) {
    validate_finish(v);
    step_.commit(step_input());
    prepared_ = false;
    contacts_ = nullptr;
}
std::uint64_t GrainSurfaceCollision::resident_bytes() const {
    return packing_.resident_bytes() + bounds_.resident_bytes() + broadphase_.resident_bytes() +
           narrowphase_.resident_bytes() + step_.resident_bytes() + compact_.resident_bytes() +
           std::uint64_t(entries_.count() + compact_meta_.count() + settings_.count() + previous_.count() +
                         filtered_pairs_.count() + saved_contacts_.count() + proposal_meta_.count()) *
               sizeof(Record);
}
} // namespace fidgets::physics::compute
