#include "rigid_grain_step.hpp"
#include "../../../shaders/rigid_grain_step.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool RigidGrainStep::setup(RigidGrainConfig c, const Record *joint_history,
                           const RigidGrainElasticConfig *elastic) {
    shutdown();
    if (!boundary_.setup({c.grains.grain_capacity, c.rigid.body_capacity, c.boundary_contacts,
                          c.boundary_visits, c.history_visits}) ||
        !grains_.setup(c.grains, c.history_visits) ||
        !(elastic ? coupled_.setup(c.rigid, elastic->description, elastic->attachments,
                                   elastic->outer_iterations, joint_history, elastic->surfaces,
                                   elastic->dynamic, elastic->external_node_targets)
                  : rigid_.setup(c.rigid, joint_history))) {
        shutdown();
        return false;
    }
    const auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {rg_initialize_shader_desc(b), rg_bodies_shader_desc(b),
                                     rg_ownership_shader_desc(b),  rg_motion_shader_desc(b),
                                     rg_kick_shader_desc(b),       rg_gate_shader_desc(b),
                                     rg_post_shader_desc(b),       rg_publish_shader_desc(b),
                                     rg_loads_shader_desc(b),      rg_elastic_bridge_shader_desc(b)};
    for (unsigned i = 0; i < KernelCount; ++i) {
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
    const Record parameters{c.grains.grain_capacity, c.rigid.body_capacity, c.rigid.joint_capacity,
                            c.rigid.contact_capacity};
    if (!trial_poses_.setup(2 * c.rigid.body_capacity, "physics-state-rigid-grain-trial-poses") ||
        !trial_velocities_.setup(3 * c.rigid.body_capacity, "physics-state-rigid-grain-trial-velocities") ||
        !trial_properties_.setup(c.rigid.body_capacity, "physics-state-rigid-grain-trial-properties") ||
        !grain_loads_.setup(3 * c.grains.grain_capacity, "physics-state-rigid-grain-combined-loads") ||
        !control_.setup(4, "physics-state-rigid-grain-control") ||
        !errors_.setup(1, "physics-state-rigid-grain-errors") ||
        !parameters_.setup(1, "physics-state-rigid-grain-parameters", &parameters)) {
        shutdown();
        return false;
    }
    config_ = c;
    coupled_mode_ = elastic != nullptr;
    return true;
}
void RigidGrainStep::shutdown() {
    boundary_.shutdown();
    grains_.shutdown();
    rigid_.shutdown();
    coupled_.shutdown();
    coupled_mode_ = false;
    elastic_inputs_ = {};
    elastic_ids_ = {};
    for (auto *s : {&trial_poses_, &trial_velocities_, &trial_properties_, &control_, &errors_, &parameters_,
                    &grain_loads_})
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
    config_ = {};
    ready_ = false;
    prepared_ = {};
}
std::array<const Storage *, 25> RigidGrainStep::inputs(const RigidGrainInput &v) const {
    const auto &g = v.grains;
    const auto &r = v.rigid;
    return {&g.spheres,
            &g.motion,
            &g.rotation,
            &g.materials,
            &g.identities,
            &g.filters,
            &g.settings,
            &g.metadata,
            &r.poses,
            &r.velocities,
            &r.properties,
            &r.joint_edges,
            &r.joint_definitions,
            &r.joint_metadata,
            &r.contact_cache,
            &r.contact_metadata,
            &r.integration_settings,
            &r.primal_settings,
            &r.joint_settings,
            &r.contact_settings,
            &r.metadata,
            &v.body_shapes,
            &v.body_identities,
            &v.body_filters,
            &v.body_materials};
}
void RigidGrainStep::validate(const RigidGrainInput &v, bool committing, const Storage *targets,
                              const Storage *loads) const {
    if (committing && !ready_)
        throw std::logic_error("Rigid/grain commit requires preparation");
    if (committing && coupled_mode_)
        for (unsigned i = 0; i < elastic_inputs_.size(); ++i)
            if (!elastic_inputs_[i] || elastic_inputs_[i]->buffer().id != elastic_ids_[i])
                throw std::invalid_argument("Mixed interval elastic allocation changed");
    const auto base = inputs(v);
    std::array<const Storage *, 27> in{};
    std::copy(base.begin(), base.end(), in.begin());
    in[25] = targets;
    in[26] = loads;
    const auto &c = config_;
    const unsigned n = c.grains.grain_capacity, m = c.rigid.body_capacity, j = c.rigid.joint_capacity,
                   k = c.rigid.contact_capacity;
    const unsigned sizes[] = {n,      2 * n, n, 2 * n, n, n, 2, 1, 2 * m, 3 * m, m, j,     3 * j, 1,
                              11 * k, 1,     2, 1,     1, 1, 1, m, m,     m,     m, 3 * n, 3 * n};
    for (unsigned i = 0; i < in.size(); ++i) {
        if (!in[i])
            continue;
        if (!n || !m || in[i]->count() != sizes[i])
            throw std::invalid_argument("Rigid/grain input allocations");
        if (committing && prepared_[i] != in[i]->buffer().id)
            throw std::invalid_argument("Rigid/grain commit allocation changed");
        for (unsigned p = 0; p < i; ++p)
            if (in[p] && in[i]->buffer().id == in[p]->buffer().id)
                throw std::invalid_argument("Rigid/grain input alias");
        check_workspace(*in[i]);
    }
}
void RigidGrainStep::check_workspace(const Storage &input) const {
    for (const auto *s : {&trial_poses_,
                          &trial_velocities_,
                          &trial_properties_,
                          &control_,
                          &errors_,
                          &parameters_,
                          &grain_loads_,
                          &grains_.proposed(),
                          &grains_.accumulated(),
                          &grains_.history(),
                          &grains_.history_keys(),
                          &grains_.history_metadata(),
                          &grains_.contact_metadata(),
                          &grains_.pairs(),
                          &boundary_.grain_accumulated(),
                          &boundary_.body_accumulated(),
                          &boundary_.contact_forces(),
                          &boundary_.contact_metadata(),
                          &boundary_.geometry(),
                          &boundary_.history(),
                          &boundary_.history_keys(),
                          &boundary_.history_metadata(),
                          &boundary_.control(),
                          &rigid().working(),
                          &rigid().joint_history(),
                          &rigid().graph_metadata(),
                          &rigid().graph_diagnostics(),
                          &rigid().union_edges(),
                          &rigid().combined_forces(),
                          &rigid().selected_properties(),
                          &coupled_.elastic().working(),
                          &coupled_.elastic().prediction(),
                          &coupled_.elastic().history(),
                          &coupled_.elastic().multipliers(),
                          &coupled_.elastic().dynamic_surface_schedule().diagnostics(),
                          &coupled_.attachments().history(),
                          &coupled_.attachments().working_state(),
                          &coupled_.attachments().force_blocks(),
                          &coupled_.attachments().target_values(),
                          &coupled_.attachments().diagnostics(),
                          &coupled_.surfaces().working_state(),
                          &coupled_.surfaces().history(),
                          &coupled_.surfaces().force_blocks(),
                          &coupled_.surfaces().target_values(),
                          &coupled_.surfaces().diagnostics(),
                          &coupled_.surfaces().dynamic_topology(),
                          &coupled_.surfaces().dynamic_metadata(),
                          &coupled_.surfaces().slot_diagnostics(),
                          &coupled_.surfaces().body_adjacency()})
        if (input.buffer().id == s->buffer().id)
            throw std::invalid_argument("Rigid/grain input aliases workspace");
}
RigidSolveInput RigidGrainStep::trial_input(const RigidGrainInput &v) const {
    const auto &r = v.rigid;
    return {
        trial_poses_,     trial_velocities_,  trial_properties_,  r.joint_edges,          r.joint_definitions,
        r.joint_metadata, r.contact_cache,    r.contact_metadata, r.integration_settings, r.primal_settings,
        r.joint_settings, r.contact_settings, r.metadata};
}
RigidElasticInput RigidGrainStep::coupled_input(const RigidGrainInput &v) const {
    const auto &e = elastic_inputs_;
    return {trial_poses_,
            trial_velocities_,
            trial_properties_,
            v.rigid.integration_settings,
            v.rigid.primal_settings,
            v.rigid.metadata,
            {*e[0], *e[1], *e[2], *e[3]},
            *e[4]};
}
void RigidGrainStep::bridge(const RigidGrainInput &v) {
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(ElasticBridge,
             {control_.view(), errors_.view(), elastic_inputs_[3]->view(), v.grains.settings.view(),
              elastic_inputs_[2]->view(), v.body_identities.view()},
             groups(config_.rigid.body_capacity));
    end_compute_pass();
    gate(v);
}
void RigidGrainStep::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned count,
                              bool parameters) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (parameters)
        b.views[7] = parameters_.view();
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void RigidGrainStep::gate(const RigidGrainInput &v) {
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(Gate,
             {control_.view(), errors_.view(), v.grains.metadata.view(), v.rigid.metadata.view(),
              v.rigid.joint_metadata.view(), v.rigid.contact_metadata.view()},
             1);
    end_compute_pass();
}
void RigidGrainStep::prepare(const RigidGrainInput &v, const Storage *targets, const Storage *loads,
                             const RigidGrainElasticInput *elastic, FaultTrace *trace) {
    if (coupled_mode_ != bool(elastic))
        throw std::invalid_argument("Mixed elastic participant mismatch");
    if (coupled_mode_ && ready_)
        throw std::logic_error("Mixed interval requires commit before another prepare");
    validate(v, false, targets, loads);
    if (elastic) {
        const auto &e = elastic->elastic;
        const Storage *extra[] = {&e.positions,
                                  &e.velocities,
                                  &e.settings,
                                  &e.metadata,
                                  &elastic->interface_settings,
                                  elastic->surface_patches,
                                  elastic->dynamic_slots ? &elastic->dynamic_slots->definitions : nullptr,
                                  elastic->dynamic_slots ? &elastic->dynamic_slots->metadata : nullptr,
                                  elastic->node_targets,
                                  elastic->node_forces,
                                  elastic->node_stability};
        const auto base = inputs(v);
        for (unsigned i = 0; i < 11; ++i) {
            if (!extra[i])
                continue;
            check_workspace(*extra[i]);
            for (unsigned j = 0; j < i; ++j)
                if (extra[j] && extra[i]->buffer().id == extra[j]->buffer().id)
                    throw std::invalid_argument("Mixed elastic input alias");
            for (auto *s : base)
                if (extra[i]->buffer().id == s->buffer().id)
                    throw std::invalid_argument("Mixed elastic input aliases grain/rigid state");
            for (auto *s : {targets, loads})
                if (s && extra[i]->buffer().id == s->buffer().id)
                    throw std::invalid_argument("Mixed elastic input aliases grain loads/targets");
        }
        if (e.positions.count() != coupled_.elastic().node_count() ||
            e.velocities.count() != e.positions.count() || e.settings.count() != 2 ||
            e.metadata.count() != 1 || elastic->interface_settings.count() != 1)
            throw std::invalid_argument("Mixed elastic input allocations");
        elastic_inputs_ = {&e.positions, &e.velocities, &e.settings, &e.metadata,
                           &elastic->interface_settings};
        for (unsigned i = 0; i < 5; ++i)
            elastic_ids_[i] = elastic_inputs_[i]->buffer().id;
    }
    ready_ = false;
    if (!coupled_mode_)
        rigid_.abandon();
    auto in = inputs(v);
    for (unsigned i = 0; i < in.size(); ++i)
        prepared_[i] = in[i]->buffer().id;
    const auto &g = v.grains;
    const auto &r = v.rigid;
    const unsigned m = config_.rigid.body_capacity;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(Initialize,
             {g.metadata.view(), r.metadata.view(), r.joint_metadata.view(), r.contact_metadata.view(),
              g.settings.view(), control_.view(), errors_.view()},
             1, true);
    end_compute_pass();
    if (coupled_mode_)
        bridge(v);
    boundary_.prepare(g, {r.poses, r.velocities, r.properties, v.body_shapes, v.body_identities,
                          v.body_filters, v.body_materials, r.integration_settings, r.metadata});
    if (trace) trace->capture(FaultStage::rigid_boundary_prepare, g.metadata);
    begin_compute_pass(&p);
    dispatch(Bodies,
             {r.poses.view(), r.velocities.view(), r.properties.view(), v.body_identities.view(),
              control_.view(), trial_poses_.view(), trial_velocities_.view(), trial_properties_.view()},
             groups(m));
    dispatch(Ownership,
             {v.body_identities.view(), r.velocities.view(), r.joint_edges.view(), r.contact_cache.view(),
              control_.view(), errors_.view()},
             groups(std::max({m, config_.rigid.joint_capacity, config_.rigid.contact_capacity})), true);
    dispatch(Motion,
             {r.poses.view(), r.velocities.view(), v.body_shapes.view(), v.body_identities.view(),
              r.integration_settings.view(), boundary_.control().view(), control_.view(), errors_.view()},
             groups(m));
    dispatch(Kick,
             {trial_poses_.view(), trial_velocities_.view(), trial_properties_.view(),
              boundary_.body_accumulated().view(), boundary_.control().view(), control_.view(),
              errors_.view()},
             groups(m));
    end_compute_pass();
    gate(v);
    const Storage *combined = &boundary_.grain_accumulated();
    if (loads) {
        begin_compute_pass(&p);
        dispatch(Loads,
                 {boundary_.grain_accumulated().view(), loads->view(), grain_loads_.view(),
                  g.identities.view(), control_.view(), errors_.view()},
                 groups(config_.grains.grain_capacity));
        end_compute_pass();
        gate(v);
        combined = &grain_loads_;
    }
    grains_.prepare(g, combined, targets);
    if (trace) trace->capture(FaultStage::grain_prepare, g.metadata);
    // Grains can reject their combined boundary/internal response before AVBD starts.
    gate(v);
    auto trial = trial_input(v);
    if (coupled_mode_) {
        const RigidElasticConstraints constraints{r.joint_edges,     r.joint_definitions, r.joint_metadata,
                                                  r.contact_cache,   r.contact_metadata,  r.joint_settings,
                                                  r.contact_settings};
        coupled_.prepare(coupled_input(v), &constraints, elastic->surface_patches, elastic->dynamic_slots,
                         elastic->node_targets, elastic->node_forces, elastic->node_stability);
    } else {
        rigid_.prepare_step(trial);
    }
    if (trace) trace->capture(FaultStage::rigid_elastic_prepare, coupled_mode_ ? *elastic_inputs_[3] : r.metadata);
    begin_compute_pass(&p);
    dispatch(Post,
             {rigid().working().view(), r.poses.view(), r.velocities.view(), v.body_identities.view(),
              boundary_.control().view(), control_.view(), errors_.view(), boundary_.raw_proxies().view()},
             groups(m));
    end_compute_pass();
    gate(v);
    if (trace) trace->capture(FaultStage::rigid_post_motion, errors_);
    boundary_.validate_proposal(grains_.proposed(), rigid().working(), g.metadata, r.metadata);
    if (trace) trace->capture(FaultStage::rigid_boundary_proposal, g.metadata);
    gate(v);
    ready_ = true;
}
void RigidGrainStep::validate_finish(const RigidGrainInput &v) {
    validate(v, true);
    if (coupled_mode_) {
        coupled_.validate_finish(coupled_input(v));
        bridge(v);
    }
    gate(v);
    boundary_.merge_errors(v.grains.metadata, v.rigid.metadata);
    // Boundary validation can add a late failure; refresh the coupled gate before grains publish.
    if (coupled_mode_) {
        coupled_.validate_finish(coupled_input(v));
        gate(v);
    }
}
void RigidGrainStep::commit(const RigidGrainInput &v) {
    validate_finish(v);
    grains_.commit(v.grains);
    if (coupled_mode_)
        coupled_.commit(coupled_input(v));
    else
        rigid_.commit(trial_input(v));
    boundary_.commit(v.grains.metadata, v.rigid.metadata);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(Publish,
             {v.rigid.poses.view(), v.rigid.velocities.view(), trial_poses_.view(), trial_velocities_.view(),
              v.body_identities.view(), control_.view()},
             groups(config_.rigid.body_capacity));
    end_compute_pass();
    ready_ = false;
}
std::uint64_t RigidGrainStep::resident_bytes() const {
    return grains_.resident_bytes() + boundary_.resident_bytes() +
           (coupled_mode_ ? coupled_.resident_bytes() : rigid_.resident_bytes()) +
           std::uint64_t(trial_poses_.count() + trial_velocities_.count() + trial_properties_.count() +
                         control_.count() + errors_.count() + parameters_.count() + grain_loads_.count()) *
               sizeof(Record);
}
} // namespace fidgets::physics::compute
