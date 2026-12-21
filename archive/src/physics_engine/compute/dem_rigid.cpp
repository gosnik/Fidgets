#include "dem_rigid.hpp"
#include "../../../shaders/dem_rigid.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
std::array<const Storage *, 30> DemRigidContacts::workspace() const {
    return {&control_,
            &errors_,
            &parameters_,
            &law_settings_,
            &raw_,
            &proxy_keys_,
            &proxy_meta_,
            &packed_,
            &proxies_,
            &geometry_,
            &samples_,
            &unused_previous_,
            &family_filters_,
            &collision_meta_,
            &candidate_keys_,
            &candidate_geometry_,
            &compact_meta_,
            &contacts_,
            &contact_keys_,
            &contact_meta_,
            &kinematics_,
            &arms_,
            &materials_,
            &contribution_keys_,
            &force_values_,
            &torque_values_,
            &stability_values_,
            &reduce_meta_,
            &grain_accumulated_,
            &body_accumulated_};
}
bool DemRigidContacts::setup(DemRigidConfig c) {
    shutdown();
    if (!c.grains || !c.bodies || c.grains > 131071 || c.bodies > 131071 || c.grains + c.bodies > 131072 ||
        !c.contacts || c.contacts > 262144 || !c.broadphase_visits || c.broadphase_visits > 1048576 ||
        !c.history_visits || c.history_visits > 1048576)
        throw std::invalid_argument("Invalid DEM rigid contact capacity");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {
        dr_prepare_shader_desc(b),       dr_grain_shader_desc(b),        dr_minimum_shader_desc(b),
        dr_body_shader_desc(b),          dr_properties_shader_desc(b),   dr_keys_shader_desc(b),
        dr_proxy_gate_shader_desc(b),    dr_pack_shader_desc(b),         dr_collision_gate_shader_desc(b),
        dr_geometry_shader_desc(b),      dr_contact_gate_shader_desc(b), dr_contact_pack_shader_desc(b),
        dr_kinematics_shader_desc(b),    dr_material_shader_desc(b),     dr_law_gate_shader_desc(b),
        dr_contributions_shader_desc(b), dr_reduce_gate_shader_desc(b),  dr_accumulate_shader_desc(b),
        dr_finish_shader_desc(b),        dr_proposal_shader_desc(b)};
    for (unsigned i = 0; i < KernelCount; ++i) {
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc d{};
        d.compute = true;
        d.shader = shaders_[i];
        d.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&d);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    const unsigned n = c.grains, m = c.bodies, p = n + m, k = c.contacts;
    bool ok = bounds_.setup({p, p});
    ok = broadphase_.setup({p, k, c.broadphase_visits}) && ok;
    ok = proxy_compact_.setup(p, "physics-state-dem-rigid-proxy-compact") && ok;
    ok = contact_compact_.setup(k, "physics-state-dem-rigid-contact-compact") && ok;
    ok = sorter_.setup(2 * k, "physics-state-dem-rigid-reaction-sort") && ok;
    ok = reduction_.setup(2 * k) && ok;
    ok = history_.setup(k, c.history_visits) && ok;
    ok = law_.setup(k) && ok;
    struct Allocation {
        Storage *storage;
        unsigned count;
        const char *label;
    };
    for (const auto &a : {Allocation{&control_, 5, "control"},
                          {&errors_, 1, "errors"},
                          {&law_settings_, 1, "law-settings"},
                          {&raw_, 5 * p, "raw"},
                          {&proxy_keys_, p, "proxy-keys"},
                          {&proxy_meta_, 1, "proxy-meta"},
                          {&packed_, 5 * p, "packed"},
                          {&proxies_, p, "proxies"},
                          {&geometry_, p, "geometry"},
                          {&samples_, 2 * p, "samples"},
                          {&unused_previous_, 2 * p, "unused-previous"},
                          {&family_filters_, p, "family-filters"},
                          {&collision_meta_, 1, "collision-meta"},
                          {&candidate_keys_, k, "candidate-keys"},
                          {&candidate_geometry_, 4 * k, "candidate-geometry"},
                          {&compact_meta_, 1, "compact-meta"},
                          {&contacts_, 4 * k, "contacts"},
                          {&contact_keys_, 3 * k, "contact-keys"},
                          {&contact_meta_, 1, "contact-meta"},
                          {&kinematics_, 2 * k, "kinematics"},
                          {&arms_, 2 * k, "arms"},
                          {&materials_, 2 * k, "materials"},
                          {&contribution_keys_, 2 * k, "contribution-keys"},
                          {&force_values_, 2 * k, "force-values"},
                          {&torque_values_, 2 * k, "torque-values"},
                          {&stability_values_, 2 * k, "stability-values"},
                          {&reduce_meta_, 1, "reduce-meta"},
                          {&grain_accumulated_, 3 * n, "grain-accumulated"},
                          {&body_accumulated_, 3 * m, "body-accumulated"}}) {
        const auto label = std::string("physics-state-dem-rigid-") + a.label;
        ok = a.storage->setup(a.count, label.c_str()) && ok;
    }
    std::array<Record, 48> params{};
    for (unsigned i = 0; i < 3; ++i)
        params[16 * i] = {n, m, k, i};
    ok = parameters_.setup(params.size(), "physics-state-dem-rigid-parameters", params.data()) && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < 3; ++i) {
        sg_view_desc v{};
        v.storage_buffer.buffer = parameters_.buffer();
        v.storage_buffer.offset = 256 * i;
        parameter_views_[i] = sg_make_view(&v);
        if (sg_query_view_state(parameter_views_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void DemRigidContacts::shutdown() {
    for (auto &v : parameter_views_) {
        if (v.id)
            sg_destroy_view(v);
        v = {};
    }
    // Workspace owns these storages; the const accessor also supports alias validation.
    for (const auto *s : workspace())
        const_cast<Storage *>(s)->shutdown();
    bounds_.shutdown();
    broadphase_.shutdown();
    proxy_compact_.shutdown();
    contact_compact_.shutdown();
    sorter_.shutdown();
    reduction_.shutdown();
    history_.shutdown();
    law_.shutdown();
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
    ready_ = false;
    grain_meta_id_ = body_meta_id_ = 0;
}
void DemRigidContacts::validate(const DemGrainInput &g, const DemRigidInput &b) const {
    const Storage *in[] = {&g.spheres,    &g.motion,   &g.rotation,  &g.materials,  &g.identities, &g.filters,
                           &g.settings,   &g.metadata, &b.poses,     &b.velocities, &b.properties, &b.shapes,
                           &b.identities, &b.filters,  &b.materials, &b.settings,   &b.metadata};
    unsigned n = config_.grains, m = config_.bodies;
    const unsigned sizes[] = {n, 2 * n, n, 2 * n, n, n, 2, 1, 2 * m, 3 * m, m, m, m, m, m, 2, 1};
    const auto owned = workspace();
    for (unsigned i = 0; i < 17; ++i) {
        if (!n || in[i]->count() != sizes[i])
            throw std::invalid_argument("DEM rigid input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("DEM rigid input alias");
        for (const auto *s : owned)
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("DEM rigid workspace alias");
        for (const auto *s : {&history_.history(), &history_.history_keys(), &history_.history_metadata()})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("DEM rigid history alias");
    }
}
void DemRigidContacts::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned count,
                                int parameter) {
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
void DemRigidContacts::prepare(const DemGrainInput &g, const DemRigidInput &b) {
    validate(g, b);
    ready_ = false;
    grain_meta_id_ = g.metadata.buffer().id;
    body_meta_id_ = b.metadata.buffer().id;
    const unsigned n = config_.grains, m = config_.bodies, k = config_.contacts, p = n + m;
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(Prepare,
             {g.metadata.view(), b.metadata.view(), g.settings.view(), b.settings.view(), control_.view(),
              errors_.view(), law_settings_.view()},
             1, 0);
    dispatch(Grain,
             {g.spheres.view(), g.identities.view(), g.filters.view(), g.motion.view(), control_.view(),
              raw_.view(), errors_.view()},
             groups(n));
    dispatch(Minimum, {control_.view(), errors_.view()}, 1);
    dispatch(Body,
             {b.poses.view(), b.velocities.view(), b.shapes.view(), b.identities.view(), b.filters.view(),
              control_.view(), raw_.view(), errors_.view()},
             groups(m));
    dispatch(Properties,
             {g.materials.view(), b.properties.view(), b.materials.view(), raw_.view(), control_.view(),
              errors_.view()},
             groups(p));
    dispatch(Keys,
             {raw_.view(), proxy_keys_.view(), grain_accumulated_.view(), body_accumulated_.view(),
              control_.view()},
             groups(p));
    dispatch(ProxyGate, {control_.view(), errors_.view(), proxy_meta_.view()}, 1);
    end_compute_pass();
    const auto &active = proxy_compact_.compact(proxy_keys_, proxy_meta_);
    begin_compute_pass(&pass);
    dispatch(Pack,
             {raw_.view(), active.view(), proxy_meta_.view(), proxies_.view(), geometry_.view(),
              samples_.view(), packed_.view(), family_filters_.view()},
             groups(p));
    dispatch(CollisionGate, {proxy_meta_.view(), control_.view(), collision_meta_.view()}, 1);
    end_compute_pass();
    const auto aabb = bounds_.build(proxies_, geometry_, samples_, unused_previous_, collision_meta_);
    const auto &pairs = broadphase_.build(aabb.minimum, aabb.maximum, family_filters_, collision_meta_);
    begin_compute_pass(&pass);
    dispatch(Geometry,
             {pairs.view(), packed_.view(), collision_meta_.view(), control_.view(),
              candidate_geometry_.view(), candidate_keys_.view(), errors_.view()},
             groups(k));
    dispatch(ContactGate, {collision_meta_.view(), errors_.view(), compact_meta_.view(), control_.view()}, 1);
    end_compute_pass();
    const auto &contacts = contact_compact_.compact(candidate_keys_, compact_meta_);
    begin_compute_pass(&pass);
    dispatch(ContactPack,
             {contacts.view(), candidate_geometry_.view(), compact_meta_.view(), contacts_.view(),
              contact_keys_.view(), contact_meta_.view()},
             groups(k));
    dispatch(Kinematics,
             {contacts_.view(), packed_.view(), g.motion.view(), b.velocities.view(), b.properties.view(),
              contact_meta_.view(), kinematics_.view(), arms_.view()},
             groups(k));
    dispatch(Material,
             {g.materials.view(), b.materials.view(), contacts_.view(), contact_meta_.view(), arms_.view(),
              materials_.view(), stability_values_.view(), errors_.view()},
             groups(k));
    dispatch(LawGate, {control_.view(), errors_.view(), contact_meta_.view(), reduce_meta_.view()}, 1);
    end_compute_pass();
    history_.prepare(contact_keys_, contact_meta_);
    law_.evaluate({kinematics_, materials_, history_.working(), law_settings_, contact_meta_});
    law_.commit(history_.working(), contact_meta_);
    begin_compute_pass(&pass);
    dispatch(Contributions,
             {contacts_.view(), law_.forces().view(), arms_.view(), law_.diagnostics().view(),
              contact_meta_.view(), contribution_keys_.view(), force_values_.view(), torque_values_.view()},
             groups(k));
    dispatch(ReduceGate, {contact_meta_.view(), reduce_meta_.view()}, 1);
    end_compute_pass();
    const auto &sorted = sorter_.radix_sort(contribution_keys_, reduce_meta_);
    const Storage *values[] = {&force_values_, &torque_values_, &stability_values_};
    for (unsigned channel = 0; channel < 3; ++channel) {
        auto result = reduction_.sum(sorted, *values[channel], reduce_meta_);
        begin_compute_pass(&pass);
        dispatch(Accumulate,
                 {result.segments.view(), result.sums.view(), reduce_meta_.view(), grain_accumulated_.view(),
                  body_accumulated_.view(), errors_.view(), control_.view()},
                 groups(2 * k), channel);
        end_compute_pass();
    }
    history_.validate(contact_meta_);
    ready_ = true;
    merge_errors(g.metadata, b.metadata);
}
void DemRigidContacts::validate_proposal(const Storage &grains, const Storage &poses, const Storage &g,
                                         const Storage &b) {
    if (grains.count() != 4 * config_.grains || poses.count() != 2 * config_.bodies ||
        grains.buffer().id == poses.buffer().id)
        throw std::invalid_argument("DEM rigid proposal allocations");
    for (auto *input : {&grains, &poses})
        for (auto *scratch : workspace())
            if (input->buffer().id == scratch->buffer().id)
                throw std::invalid_argument("DEM rigid proposal aliases workspace");
    merge_errors(g, b);
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(
        Proposal,
        {grains.view(), poses.view(), packed_.view(), samples_.view(), proxy_meta_.view(), control_.view()},
        groups(config_.grains + config_.bodies));
    dispatch(CollisionGate, {proxy_meta_.view(), control_.view(), collision_meta_.view()}, 1);
    end_compute_pass();
    const auto aabb = bounds_.build(proxies_, geometry_, samples_, unused_previous_, collision_meta_);
    const auto &pairs = broadphase_.build(aabb.minimum, aabb.maximum, family_filters_, collision_meta_);
    begin_compute_pass(&pass);
    dispatch(Geometry,
             {pairs.view(), packed_.view(), collision_meta_.view(), control_.view(),
              candidate_geometry_.view(), candidate_keys_.view(), errors_.view()},
             groups(config_.contacts));
    end_compute_pass();
    // No contact compaction, law evaluation or history update for this geometry.
    merge_errors(g, b);
}
void DemRigidContacts::merge_errors(const Storage &g, const Storage &b) {
    if (!ready_ || g.count() != 1 || b.count() != 1 || g.buffer().id != grain_meta_id_ ||
        b.buffer().id != body_meta_id_)
        throw std::invalid_argument("DEM rigid merge requires prepared metadata");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(Finish,
             {control_.view(), errors_.view(), collision_meta_.view(), compact_meta_.view(),
              contact_meta_.view(), reduce_meta_.view(), g.view(), b.view()},
             1);
    end_compute_pass();
}
void DemRigidContacts::commit(const Storage &g, const Storage &b) {
    merge_errors(g, b);
    history_.commit(contact_meta_);
    ready_ = false;
}
std::uint64_t DemRigidContacts::resident_bytes() const {
    std::uint64_t records = 0;
    for (const auto *s : workspace())
        records += s->count();
    return records * sizeof(Record) + bounds_.resident_bytes() + broadphase_.resident_bytes() +
           proxy_compact_.resident_bytes() + contact_compact_.resident_bytes() + sorter_.resident_bytes() +
           reduction_.resident_bytes() + history_.resident_bytes() + law_.resident_bytes();
}
} // namespace fidgets::physics::compute
