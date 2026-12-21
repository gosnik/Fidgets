#include "dem_grains.hpp"
#include "../../../shaders/dem_grains.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool DemGrainStep::setup(DemNeighborConfig c, unsigned history_visits) {
    shutdown();
    if (!c.grain_capacity || c.grain_capacity > 131072 || !c.contact_capacity ||
        c.contact_capacity > 262144 || !c.max_visits_per_query || c.max_visits_per_query > 1048576 ||
        !history_visits || history_visits > 1048576)
        throw std::invalid_argument("Invalid DEM grain step capacity");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {
        dem_grain_prepare_shader_desc(b),         dem_grain_validate_shader_desc(b),
        dem_grain_clear_shader_desc(b),           dem_grain_initial_gate_shader_desc(b),
        dem_grain_neighbor_gate_shader_desc(b),   dem_grain_geometry_shader_desc(b),
        dem_grain_material_shader_desc(b),        dem_grain_contact_gate_shader_desc(b),
        dem_grain_contributions_shader_desc(b),   dem_grain_reduce_gate_shader_desc(b),
        dem_grain_accumulate_shader_desc(b),      dem_grain_integrate_gate_shader_desc(b),
        dem_grain_integrate_shader_desc(b),       dem_grain_finish_gate_shader_desc(b),
        dem_grain_publish_shader_desc(b),         dem_grain_external_shader_desc(b),
        dem_grain_targets_shader_desc(b),         dem_grain_proposal_pack_shader_desc(b),
        dem_grain_proposal_overlap_shader_desc(b)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = shaders_[i];
        p.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    bool ok = neighbors_.setup(c);
    ok = proposal_neighbors_.setup(c) && ok;
    ok = history_.setup(c.contact_capacity, history_visits) && ok;
    ok = law_.setup(c.contact_capacity) && ok;
    ok = sorter_.setup(2 * c.contact_capacity, "physics-state-dem-grain-sort") && ok;
    ok = reduction_.setup(2 * c.contact_capacity) && ok;
    const unsigned n = c.grain_capacity, k = c.contact_capacity;
    ok = control_.setup(3, "physics-state-dem-grain-control") && ok;
    ok = errors_.setup(1, "physics-state-dem-grain-errors") && ok;
    ok = law_settings_.setup(1, "physics-state-dem-grain-law-settings") && ok;
    ok = neighbor_meta_.setup(1, "physics-state-dem-grain-neighbor-meta") && ok;
    ok = contact_meta_.setup(1, "physics-state-dem-grain-contact-meta") && ok;
    ok = reduce_meta_.setup(1, "physics-state-dem-grain-reduce-meta") && ok;
    ok = contact_keys_.setup(3 * k, "physics-state-dem-grain-contact-keys") && ok;
    ok = kinematics_.setup(2 * k, "physics-state-dem-grain-kinematics") && ok;
    ok = arms_.setup(2 * k, "physics-state-dem-grain-arms") && ok;
    ok = materials_.setup(2 * k, "physics-state-dem-grain-materials") && ok;
    ok = contribution_keys_.setup(2 * k, "physics-state-dem-grain-contribution-keys") && ok;
    ok = force_values_.setup(2 * k, "physics-state-dem-grain-force-values") && ok;
    ok = torque_values_.setup(2 * k, "physics-state-dem-grain-torque-values") && ok;
    ok = stability_values_.setup(2 * k, "physics-state-dem-grain-stability-values") && ok;
    ok = accumulated_.setup(3 * n, "physics-state-dem-grain-accumulated") && ok;
    ok = proposed_.setup(4 * n, "physics-state-dem-grain-proposed") && ok;
    ok = proposal_spheres_.setup(n, "physics-state-dem-grain-proposal-spheres") && ok;
    ok = proposal_meta_.setup(1, "physics-state-dem-grain-proposal-meta") && ok;
    std::array<Record, 48> params{};
    for (unsigned i = 0; i < 3; ++i)
        params[16 * i] = {n, k, i, 0};
    ok = parameters_.setup(params.size(), "physics-state-dem-grain-parameters", params.data()) && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < 3; ++i) {
        sg_view_desc d{};
        d.storage_buffer.buffer = parameters_.buffer();
        d.storage_buffer.offset = 256 * i;
        parameter_views_[i] = sg_make_view(&d);
        if (sg_query_view_state(parameter_views_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void DemGrainStep::shutdown() {
    for (auto &v : parameter_views_) {
        if (v.id)
            sg_destroy_view(v);
        v = {};
    }
    for (auto *s :
         {&control_, &errors_, &law_settings_, &neighbor_meta_, &contact_meta_, &reduce_meta_, &contact_keys_,
          &kinematics_, &arms_, &materials_, &contribution_keys_, &force_values_, &torque_values_,
          &stability_values_, &accumulated_, &proposed_, &parameters_, &proposal_spheres_, &proposal_meta_})
        s->shutdown();
    neighbors_.shutdown();
    proposal_neighbors_.shutdown();
    history_.shutdown();
    law_.shutdown();
    sorter_.shutdown();
    reduction_.shutdown();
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
    config_ = {};
    prepared_ = {};
    ready_ = false;
}
void DemGrainStep::validate_inputs(const DemGrainInput &in, const Storage *external,
                                   const Storage *targets) const {
    const Storage *inputs[] = {&in.spheres, &in.motion,   &in.rotation, &in.materials, &in.identities,
                               &in.filters, &in.settings, &in.metadata, external,      targets};
    unsigned n = config_.grain_capacity;
    const unsigned counts[] = {n, 2 * n, n, 2 * n, n, n, 2, 1, 3 * n, 3 * n};
    for (unsigned i = 0; i < 10u; ++i) {
        if (!inputs[i])
            continue;
        if (!n || inputs[i]->count() != counts[i])
            throw std::invalid_argument("DEM grain input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[j] && inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("DEM grain input alias");
        for (const auto *s : {&control_,
                              &errors_,
                              &law_settings_,
                              &neighbor_meta_,
                              &contact_meta_,
                              &reduce_meta_,
                              &contact_keys_,
                              &kinematics_,
                              &arms_,
                              &materials_,
                              &contribution_keys_,
                              &force_values_,
                              &torque_values_,
                              &stability_values_,
                              &accumulated_,
                              &proposed_,
                              &parameters_,
                              &proposal_spheres_,
                              &proposal_meta_,
                              &proposal_neighbors_.pairs(),
                              &history_.history(),
                              &history_.history_keys(),
                              &history_.history_metadata(),
                              &neighbors_.pairs()})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("DEM grain input aliases workspace");
    }
}
void DemGrainStep::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned count, int parameter) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (parameter >= 0)
        b.views[7] = parameter_views_[parameter];
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void DemGrainStep::prepare(const DemGrainInput &in, const Storage *external, const Storage *targets) {
    validate_inputs(in, external, targets);
    ready_ = false;
    const Storage *inputs[] = {&in.spheres,    &in.motion,  &in.rotation, &in.materials,
                               &in.identities, &in.filters, &in.settings, &in.metadata};
    for (unsigned i = 0; i < 8; ++i)
        prepared_[i] = inputs[i]->buffer().id;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0,
             {in.metadata.view(), in.settings.view(), control_.view(), errors_.view(), law_settings_.view()},
             1);
    dispatch(2, {accumulated_.view(), proposed_.view()}, groups(config_.grain_capacity));
    dispatch(1,
             {in.spheres.view(), in.motion.view(), in.rotation.view(), in.materials.view(),
              in.identities.view(), control_.view(), errors_.view()},
             groups(config_.grain_capacity));
    dispatch(3, {control_.view(), errors_.view(), neighbor_meta_.view(), contact_meta_.view()}, 1);
    end_compute_pass();
    const auto &pairs = neighbors_.build(in.spheres, in.identities, in.filters, neighbor_meta_);
    begin_compute_pass(&p);
    dispatch(4, {control_.view(), neighbor_meta_.view(), contact_meta_.view()}, 1);
    dispatch(5,
             {in.spheres.view(), in.motion.view(), pairs.view(), control_.view(), contact_keys_.view(),
              kinematics_.view(), arms_.view(), errors_.view()},
             groups(config_.contact_capacity), -1);
    dispatch(6,
             {in.materials.view(), pairs.view(), control_.view(), materials_.view(), arms_.view(),
              stability_values_.view(), errors_.view()},
             groups(config_.contact_capacity));
    dispatch(7, {control_.view(), errors_.view(), contact_meta_.view(), reduce_meta_.view()}, 1);
    end_compute_pass();
    history_.prepare(contact_keys_, contact_meta_);
    law_.evaluate({kinematics_, materials_, history_.working(), law_settings_, contact_meta_});
    law_.commit(history_.working(), contact_meta_);
    begin_compute_pass(&p);
    dispatch(8,
             {pairs.view(), law_.forces().view(), arms_.view(), law_.diagnostics().view(),
              contact_meta_.view(), contribution_keys_.view(), force_values_.view(), torque_values_.view()},
             groups(config_.contact_capacity), -1);
    dispatch(9, {contact_meta_.view(), reduce_meta_.view()}, 1);
    end_compute_pass();
    const auto &sorted = sorter_.radix_sort(contribution_keys_, reduce_meta_);
    const Storage *values[] = {&force_values_, &torque_values_, &stability_values_};
    for (unsigned channel = 0; channel < 3; ++channel) {
        const auto result = reduction_.sum(sorted, *values[channel], reduce_meta_);
        begin_compute_pass(&p);
        dispatch(10,
                 {result.segments.view(), result.sums.view(), reduce_meta_.view(), accumulated_.view(),
                  errors_.view()},
                 groups(2 * config_.contact_capacity), channel);
        end_compute_pass();
    }
    begin_compute_pass(&p);
    if (external)
        dispatch(
            15,
            {external->view(), in.identities.view(), control_.view(), accumulated_.view(), errors_.view()},
            groups(config_.grain_capacity));
    if (targets)
        dispatch(16,
                 {in.spheres.view(), in.motion.view(), in.rotation.view(), in.identities.view(),
                  targets->view(), control_.view(), accumulated_.view(), errors_.view()},
                 groups(config_.grain_capacity), -1);
    dispatch(11, {control_.view(), errors_.view(), contact_meta_.view(), reduce_meta_.view()}, 1);
    dispatch(12,
             {in.spheres.view(), in.motion.view(), in.rotation.view(), in.identities.view(),
              accumulated_.view(), control_.view(), proposed_.view(), errors_.view()},
             groups(config_.grain_capacity), -1);
    end_compute_pass();
    // Generate neighbours from the proposal: a mixed-radius pair may first enter
    // contact during drift. Keep the force-stage pairs/history intact.
    begin_compute_pass(&p);
    dispatch(
        17,
        {proposed_.view(), control_.view(), errors_.view(), proposal_spheres_.view(), proposal_meta_.view()},
        groups(config_.grain_capacity));
    end_compute_pass();
    const auto &proposal_pairs =
        proposal_neighbors_.build(proposal_spheres_, in.identities, in.filters, proposal_meta_);
    begin_compute_pass(&p);
    dispatch(18,
             {proposal_spheres_.view(), proposal_pairs.view(), proposal_meta_.view(), control_.view(),
              errors_.view()},
             groups(config_.contact_capacity));
    end_compute_pass();
    history_.validate(contact_meta_);
    begin_compute_pass(&p);
    dispatch(13,
             {control_.view(), errors_.view(), contact_meta_.view(), reduce_meta_.view(), in.metadata.view()},
             1);
    end_compute_pass();
    ready_ = true;
}
void DemGrainStep::commit(const DemGrainInput &in) {
    validate_inputs(in);
    const Storage *inputs[] = {&in.spheres,    &in.motion,  &in.rotation, &in.materials,
                               &in.identities, &in.filters, &in.settings, &in.metadata};
    if (!ready_)
        throw std::invalid_argument("DEM grain commit requires prepared state");
    for (unsigned i = 0; i < 8; ++i)
        if (inputs[i]->buffer().id != prepared_[i])
            throw std::invalid_argument("DEM grain commit inputs changed");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(13,
             {control_.view(), errors_.view(), contact_meta_.view(), reduce_meta_.view(), in.metadata.view()},
             1);
    end_compute_pass();
    history_.commit(contact_meta_);
    begin_compute_pass(&p);
    dispatch(14, {proposed_.view(), control_.view(), in.spheres.view(), in.motion.view(), in.rotation.view()},
             groups(config_.grain_capacity));
    end_compute_pass();
    ready_ = false;
}
std::uint64_t DemGrainStep::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s :
         {&control_, &errors_, &law_settings_, &neighbor_meta_, &contact_meta_, &reduce_meta_, &contact_keys_,
          &kinematics_, &arms_, &materials_, &contribution_keys_, &force_values_, &torque_values_,
          &stability_values_, &accumulated_, &proposed_, &parameters_, &proposal_spheres_, &proposal_meta_})
        n += s->count();
    return n * sizeof(Record) + neighbors_.resident_bytes() + proposal_neighbors_.resident_bytes() +
           history_.resident_bytes() + law_.resident_bytes() + sorter_.resident_bytes() +
           reduction_.resident_bytes();
}
} // namespace fidgets::physics::compute
