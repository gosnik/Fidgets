#include "rigid_elastic_step.hpp"
#include "../../../shaders/rigid_elastic_step.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool RigidElasticStep::setup(unsigned bodies, const DeformableDesc &d, const std::vector<DeviceAttachment> &a,
                             unsigned local, unsigned outer, const std::vector<DeviceSurfaceContact> &s,
                             DynamicSurfacePoolConfig dynamic, bool external_node_targets) {
    return setup({bodies, 1, 1, 1, 1, local}, d, a, outer, nullptr, s, dynamic, external_node_targets);
}
bool RigidElasticStep::setup(RigidSolveConfig config, const DeformableDesc &d,
                             const std::vector<DeviceAttachment> &a, unsigned outer,
                             const Record *joint_history, const std::vector<DeviceSurfaceContact> &s,
                             DynamicSurfacePoolConfig dynamic, bool external_node_targets) {
    shutdown();
    const unsigned bodies = config.body_capacity, local = config.iterations;
    if (!local || local > 256 || !outer || outer > 256)
        throw std::invalid_argument("Invalid rigid/elastic iteration budget");
    if (dynamic.capacity && !s.empty())
        throw std::invalid_argument("Supply all surface slots through one topology mode");
    external_node_targets_ = external_node_targets;
    dynamic_surfaces_ = dynamic.capacity != 0;
    has_surfaces_ = !s.empty() || dynamic_surfaces_;
    const DynamicSurfaceConfig elastic_dynamic{dynamic.capacity, dynamic.max_colors, dynamic.max_rounds,
                                               dynamic.max_visits};
    if (!attachments_.setup(bodies, d.nodes.size(), a) ||
        (has_surfaces_ &&
         !(dynamic_surfaces_
               ? surfaces_.setup_dynamic(bodies, d.nodes.size(), dynamic.capacity, dynamic.max_body_contacts)
               : surfaces_.setup(bodies, d.nodes.size(), s)))) {
        shutdown();
        return false;
    }
    auto target_nodes = attachments_.target_nodes();
    if (external_node_targets_)
        for (unsigned i = 0; i < d.nodes.size(); ++i)
            target_nodes.push_back(i);
    if (!elastic_.setup(d, local, target_nodes, surfaces_.surface_nodes(), elastic_dynamic,
                        external_node_targets_ ? unsigned(attachments_.target_nodes().size()) : UINT32_MAX) ||
        !rigid_.setup(config, joint_history) ||
        (external_node_targets_ &&
         !combined_targets_.setup(target_nodes.size(), "physics-state-coupled-point-targets"))) {
        shutdown();
        return false;
    }
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        rigid_elastic_copy_shader_desc(backend),    rigid_elastic_timestep_shader_desc(backend),
        rigid_elastic_publish_shader_desc(backend), rigid_elastic_forces_shader_desc(backend),
        rigid_elastic_targets_shader_desc(backend), rigid_elastic_commit_gate_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if (i == 4 && !external_node_targets_)
            continue;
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
    if (!trial_poses_.setup(2 * bodies, "physics-state-rigid-elastic-trial-poses") ||
        !trial_velocities_.setup(3 * bodies, "physics-state-rigid-elastic-trial-velocities") ||
        (has_surfaces_ &&
         !interface_forces_.setup(7 * bodies, "physics-state-rigid-elastic-interface-forces"))) {
        shutdown();
        return false;
    }
    const Record meta{bodies, 0, 0, 0};
    std::vector<Record> edges(config.joint_capacity), definitions(3 * config.joint_capacity),
        cache(11 * config.contact_capacity);
    // Empty families still use valid solver settings; alpha=.85, beta=1e6, gamma=.99.
    const Record joint_settings{0x3f59999a, 0x49742400, 0x49742400, 0x3f7d70a4};
    const Record contact_settings{0x3f59999a, 0x49742400, 0x3f7d70a4, 0x3727c5ac};
    if (!empty_joint_edges_.setup(edges.size(), "physics-state-coupled-empty-edges", edges.data()) ||
        !empty_joint_definitions_.setup(definitions.size(), "physics-state-coupled-empty-definitions",
                                        definitions.data()) ||
        !empty_contact_cache_.setup(cache.size(), "physics-state-coupled-empty-cache", cache.data()) ||
        !empty_joint_meta_.setup(1, "physics-state-coupled-empty-joint-meta", &meta) ||
        !empty_contact_meta_.setup(1, "physics-state-coupled-empty-contact-meta", &meta) ||
        !empty_joint_settings_.setup(1, "physics-state-coupled-empty-joint-settings", &joint_settings) ||
        !empty_contact_settings_.setup(1, "physics-state-coupled-empty-contact-settings",
                                       &contact_settings)) {
        shutdown();
        return false;
    }
    bodies_ = bodies;
    nodes_ = d.nodes.size();
    local_iterations_ = local;
    outer_iterations_ = a.empty() && !has_surfaces_ ? 1u : outer;
    return true;
}
void RigidElasticStep::shutdown() {
    prepared_ = false;
    prepared_buffers_ = {};
    prepared_ids_ = {};
    attachments_.shutdown();
    surfaces_.shutdown();
    interface_forces_.shutdown();
    combined_targets_.shutdown();
    external_node_targets_ = false;
    has_surfaces_ = dynamic_surfaces_ = false;
    elastic_.shutdown();
    rigid_.shutdown();
    for (auto *s : {&empty_joint_edges_, &empty_joint_definitions_, &empty_joint_meta_, &empty_contact_cache_,
                    &empty_contact_meta_, &empty_joint_settings_, &empty_contact_settings_})
        s->shutdown();
    trial_poses_.shutdown();
    trial_velocities_.shutdown();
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
    bodies_ = nodes_ = local_iterations_ = outer_iterations_ = 0;
}
void RigidElasticStep::validate(const RigidElasticInput &v) const {
    const Storage *in[] = {&v.poses,
                           &v.velocities,
                           &v.properties,
                           &v.integration_settings,
                           &v.primal_settings,
                           &v.rigid_metadata,
                           &v.elastic.positions,
                           &v.elastic.velocities,
                           &v.elastic.settings,
                           &v.elastic.metadata,
                           &v.interface_settings};
    const unsigned sizes[] = {2 * bodies_, 3 * bodies_, bodies_, 2, 1, 1, nodes_, nodes_, 2, 1, 1};
    for (unsigned i = 0; i < 11; ++i) {
        if (!bodies_ || in[i]->count() != sizes[i])
            throw std::invalid_argument("Invalid rigid/elastic input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("Rigid/elastic inputs must not alias");
        for (auto *s : {&attachments_.history(),
                        &attachments_.force_blocks(),
                        &attachments_.target_values(),
                        &attachments_.working_state(),
                        &attachments_.diagnostics(),
                        &elastic_.working(),
                        &elastic_.prediction(),
                        &elastic_.history(),
                        &elastic_.multipliers(),
                        &elastic_.dynamic_surface_schedule().diagnostics(),
                        &trial_poses_,
                        &trial_velocities_,
                        &rigid_.working(),
                        &rigid_.joint_history(),
                        &rigid_.combined_forces(),
                        &rigid_.selected_properties(),
                        &rigid_.graph_metadata(),
                        &rigid_.graph_diagnostics(),
                        &rigid_.union_edges(),
                        &interface_forces_,
                        &combined_targets_,
                        &surfaces_.working_state(),
                        &surfaces_.history(),
                        &surfaces_.force_blocks(),
                        &surfaces_.target_values(),
                        &surfaces_.diagnostics(),
                        &surfaces_.dynamic_topology(),
                        &surfaces_.dynamic_metadata(),
                        &surfaces_.slot_diagnostics(),
                        &surfaces_.body_adjacency()})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Rigid/elastic input aliases workspace");
    }
}
void RigidElasticStep::dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void RigidElasticStep::prepare(const RigidElasticInput &v, const RigidElasticConstraints *constraints,
                               const Storage *surface_patches, const DynamicSurfaceSlots *dynamic_slots,
                               const Storage *node_targets, const Storage *node_forces,
                               const Storage *node_stability) {
    if (prepared_)
        throw std::logic_error("Rigid/elastic interval requires commit before preparation");
    validate(v);
    if ((node_forces && node_forces->count() != nodes_) ||
        (node_stability && (node_stability->count() != nodes_ || !node_forces)))
        throw std::invalid_argument("Rigid/elastic external load allocation mismatch");
    if ((has_surfaces_ && (!surface_patches || surface_patches->count() != 3 * surfaces_.slot_capacity())) ||
        (!has_surfaces_ && surface_patches))
        throw std::invalid_argument("Rigid/elastic surface patch allocation mismatch");
    if (dynamic_surfaces_ != (dynamic_slots != nullptr) ||
        (dynamic_slots && (dynamic_slots->definitions.count() != surfaces_.slot_capacity() ||
                           dynamic_slots->metadata.count() != 1)))
        throw std::invalid_argument("Rigid/elastic dynamic surface allocation mismatch");
    if (external_node_targets_ != (node_targets != nullptr) ||
        (node_targets && node_targets->count() != nodes_))
        throw std::invalid_argument("Rigid/elastic external node target allocation mismatch");
    const Storage *surface_sources[] = {node_targets,
                                        surface_patches,
                                        dynamic_slots ? &dynamic_slots->definitions : nullptr,
                                        dynamic_slots ? &dynamic_slots->metadata : nullptr,
                                        node_forces,
                                        node_stability};
    for (unsigned i = 0; i < 6; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (surface_sources[i] && surface_sources[j] &&
                surface_sources[i]->buffer().id == surface_sources[j]->buffer().id)
                throw std::invalid_argument("Surface slot inputs must not alias");
    const RigidElasticConstraints empty{
        empty_joint_edges_,  empty_joint_definitions_, empty_joint_meta_,      empty_contact_cache_,
        empty_contact_meta_, empty_joint_settings_,    empty_contact_settings_};
    const auto &c = constraints ? *constraints : empty;
    const Storage *constraint_inputs[] = {&c.joint_edges,     &c.joint_definitions, &c.joint_metadata,
                                          &c.contact_cache,   &c.contact_metadata,  &c.joint_settings,
                                          &c.contact_settings};
    const auto config = rigid_.config();
    const unsigned sizes[] = {
        config.joint_capacity, 3 * config.joint_capacity, 1, 11 * config.contact_capacity, 1, 1, 1};
    for (unsigned i = 0; i < 7; ++i) {
        if (constraint_inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Rigid/elastic constraint allocation mismatch");
        for (unsigned j = 0; j < i; ++j)
            if (constraint_inputs[i]->buffer().id == constraint_inputs[j]->buffer().id)
                throw std::invalid_argument("Rigid/elastic constraints must not alias");
        const Storage *other[] = {&v.poses,
                                  &v.velocities,
                                  &v.properties,
                                  &v.integration_settings,
                                  &v.primal_settings,
                                  &v.rigid_metadata,
                                  &v.elastic.positions,
                                  &v.elastic.velocities,
                                  &v.elastic.settings,
                                  &v.elastic.metadata,
                                  &v.interface_settings,
                                  &trial_poses_,
                                  &trial_velocities_,
                                  &rigid_.working(),
                                  &rigid_.joint_history(),
                                  &rigid_.combined_forces(),
                                  &rigid_.selected_properties(),
                                  &rigid_.graph_metadata(),
                                  &rigid_.graph_diagnostics(),
                                  &rigid_.union_edges(),
                                  &elastic_.working(),
                                  &elastic_.prediction(),
                                  &elastic_.history(),
                                  &elastic_.multipliers(),
                                  &elastic_.dynamic_surface_schedule().diagnostics(),
                                  &attachments_.force_blocks(),
                                  &attachments_.target_values(),
                                  &attachments_.working_state(),
                                  &attachments_.history(),
                                  &attachments_.diagnostics(),
                                  &interface_forces_,
                                  &combined_targets_,
                                  &surfaces_.working_state(),
                                  &surfaces_.history(),
                                  &surfaces_.force_blocks(),
                                  &surfaces_.target_values(),
                                  &surfaces_.diagnostics(),
                                  &surfaces_.dynamic_topology(),
                                  &surfaces_.dynamic_metadata(),
                                  &surfaces_.slot_diagnostics(),
                                  &surfaces_.body_adjacency()};
        for (auto *source : surface_sources) {
            if (!source)
                continue;
            if (source->buffer().id == constraint_inputs[i]->buffer().id)
                throw std::invalid_argument("Surface slot inputs alias rigid constraints");
            for (auto *workspace : other)
                if (source->buffer().id == workspace->buffer().id)
                    throw std::invalid_argument("Surface slot inputs alias state/workspace");
        }
        for (auto *s : other)
            if (constraint_inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Rigid/elastic constraints alias state/workspace");
    }
    const RigidSolveInput rigid_input{
        trial_poses_,     trial_velocities_,  v.properties,       c.joint_edges,          c.joint_definitions,
        c.joint_metadata, c.contact_cache,    c.contact_metadata, v.integration_settings, v.primal_settings,
        c.joint_settings, c.contact_settings, v.rigid_metadata};
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0,
             {v.poses.view(), v.velocities.view(), trial_poses_.view(), trial_velocities_.view(),
              v.integration_settings.view(), v.elastic.settings.view(), v.interface_settings.view(),
              v.rigid_metadata.view()},
             groups(bodies_));
    dispatch(1, {v.integration_settings.view(), v.primal_settings.view(), v.rigid_metadata.view()}, 1);
    end_compute_pass();
    rigid_.begin(rigid_input);
    elastic_.begin(v.elastic, node_forces, node_stability);
    const AttachmentInput a{rigid_.working(),     v.properties,     elastic_.working(),
                            v.interface_settings, v.rigid_metadata, v.elastic.metadata};
    attachments_.begin(a);
    // Empty stages never dereference this fallback; their legacy dispatch path is retained.
    const SurfaceCouplingInput s{rigid_.working(),
                                 v.properties,
                                 elastic_.working(),
                                 v.interface_settings,
                                 v.rigid_metadata,
                                 v.elastic.metadata,
                                 surface_patches ? *surface_patches : empty_joint_edges_,
                                 dynamic_slots};
    if (has_surfaces_)
        surfaces_.begin({v.poses, v.properties, v.elastic.positions, v.interface_settings, v.rigid_metadata,
                         v.elastic.metadata, *surface_patches, dynamic_slots});
    const DynamicSurfaceTargets dynamic_targets{surfaces_.dynamic_topology(), surfaces_.target_values(),
                                                surfaces_.dynamic_metadata()};
    for (unsigned outer = 0; outer < outer_iterations_; ++outer) {
        for (unsigned inner = 0; inner < local_iterations_; ++inner) {
            attachments_.assemble(a);
            if (has_surfaces_) {
                surfaces_.assemble(s);
                begin_compute_pass(&p);
                dispatch(3,
                         {attachments_.force_blocks().view(), surfaces_.force_blocks().view(),
                          interface_forces_.view(), v.rigid_metadata.view()},
                         groups(7 * bodies_));
                end_compute_pass();
            }
            rigid_.iterate(rigid_input, has_surfaces_ ? &interface_forces_ : &attachments_.force_blocks());
        }
        attachments_.targets(a);
        if (has_surfaces_)
            surfaces_.targets(s);
        if (external_node_targets_) {
            begin_compute_pass(&p);
            dispatch(4, {attachments_.target_values().view(), node_targets->view(), combined_targets_.view()},
                     groups(combined_targets_.count()));
            end_compute_pass();
        }
        elastic_.solve(v.elastic,
                       external_node_targets_                ? &combined_targets_
                       : attachments_.target_nodes().empty() ? nullptr
                                                             : &attachments_.target_values(),
                       has_surfaces_ && !dynamic_surfaces_ ? &surfaces_.target_values() : nullptr,
                       dynamic_surfaces_ ? &dynamic_targets : nullptr);
        attachments_.dual(a);
        if (has_surfaces_)
            surfaces_.dual(s);
    }
    elastic_.prepare_finish(v.elastic);
    attachments_.finish(a);
    if (has_surfaces_)
        surfaces_.finish(s);
    rigid_.prepare_finish(rigid_input);
    // Integration can reject during velocity reconstruction. Merge that error
    // before either domain publishes its authoritative state or any history.
    attachments_.finish(a);
    if (has_surfaces_)
        surfaces_.finish(s);
    prepared_buffers_ = {&v.poses,
                         &v.velocities,
                         &v.properties,
                         &v.integration_settings,
                         &v.primal_settings,
                         &v.rigid_metadata,
                         &v.elastic.positions,
                         &v.elastic.velocities,
                         &v.elastic.settings,
                         &v.elastic.metadata,
                         &v.interface_settings,
                         &c.joint_edges,
                         &c.joint_definitions,
                         &c.joint_metadata,
                         &c.contact_cache,
                         &c.contact_metadata,
                         &c.joint_settings,
                         &c.contact_settings,
                         surface_patches,
                         dynamic_slots ? &dynamic_slots->definitions : nullptr,
                         dynamic_slots ? &dynamic_slots->metadata : nullptr};
    for (unsigned i = 0; i < prepared_buffers_.size(); ++i)
        prepared_ids_[i] = prepared_buffers_[i] ? prepared_buffers_[i]->buffer().id : 0;
    prepared_ = true;
}
void RigidElasticStep::validate_finish(const RigidElasticInput &v) {
    if (!prepared_)
        throw std::logic_error("Rigid/elastic commit requires preparation");
    validate(v);
    const Storage *inputs[] = {&v.poses,
                               &v.velocities,
                               &v.properties,
                               &v.integration_settings,
                               &v.primal_settings,
                               &v.rigid_metadata,
                               &v.elastic.positions,
                               &v.elastic.velocities,
                               &v.elastic.settings,
                               &v.elastic.metadata,
                               &v.interface_settings};
    for (unsigned i = 0; i < prepared_buffers_.size(); ++i) {
        const auto *source = i < 11 ? inputs[i] : prepared_buffers_[i];
        if ((source ? source->buffer().id : 0) != prepared_ids_[i])
            throw std::invalid_argument("Rigid/elastic prepared allocation changed");
    }
    const auto &b = prepared_buffers_;
    const AttachmentInput a{rigid_.working(),     v.properties,     elastic_.working(),
                            v.interface_settings, v.rigid_metadata, v.elastic.metadata};
    const DynamicSurfaceSlots slots{b[19] ? *b[19] : empty_joint_edges_, b[20] ? *b[20] : empty_joint_meta_};
    const SurfaceCouplingInput s{rigid_.working(),
                                 v.properties,
                                 elastic_.working(),
                                 v.interface_settings,
                                 v.rigid_metadata,
                                 v.elastic.metadata,
                                 b[18] ? *b[18] : empty_joint_edges_,
                                 dynamic_surfaces_ ? &slots : nullptr};
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    // A producer can reject joint/contact metadata after preparation. Merge it
    // before the elastic commit, not only inside the subsequent rigid commit.
    dispatch(5, {v.rigid_metadata.view(), v.elastic.metadata.view(), b[13]->view(), b[15]->view()}, 1);
    end_compute_pass();
    attachments_.finish(a);
    if (has_surfaces_)
        surfaces_.finish(s);
}
void RigidElasticStep::commit(const RigidElasticInput &v) {
    validate_finish(v);
    const auto &b = prepared_buffers_;
    const RigidSolveInput rigid_input{
        trial_poses_, trial_velocities_,      v.properties,      *b[11], *b[12], *b[13],          *b[14],
        *b[15],       v.integration_settings, v.primal_settings, *b[16], *b[17], v.rigid_metadata};
    const AttachmentInput a{rigid_.working(),     v.properties,     elastic_.working(),
                            v.interface_settings, v.rigid_metadata, v.elastic.metadata};
    const DynamicSurfaceSlots slots{b[19] ? *b[19] : empty_joint_edges_, b[20] ? *b[20] : empty_joint_meta_};
    const SurfaceCouplingInput s{rigid_.working(),
                                 v.properties,
                                 elastic_.working(),
                                 v.interface_settings,
                                 v.rigid_metadata,
                                 v.elastic.metadata,
                                 b[18] ? *b[18] : empty_joint_edges_,
                                 dynamic_surfaces_ ? &slots : nullptr};
    sg_pass p{};
    p.compute = true;
    elastic_.commit(v.elastic);
    attachments_.commit(a);
    if (has_surfaces_)
        surfaces_.commit(s);
    rigid_.commit(rigid_input);
    begin_compute_pass(&p);
    dispatch(2,
             {v.poses.view(), v.velocities.view(), trial_poses_.view(), trial_velocities_.view(),
              v.rigid_metadata.view(), v.elastic.settings.view()},
             groups(bodies_));
    end_compute_pass();
    prepared_ = false;
    prepared_buffers_ = {};
    prepared_ids_ = {};
}
void RigidElasticStep::step(const RigidElasticInput &v, const RigidElasticConstraints *constraints,
                            const Storage *surface_patches, const DynamicSurfaceSlots *dynamic_slots,
                            const Storage *node_targets, const Storage *node_forces,
                            const Storage *node_stability) {
    prepare(v, constraints, surface_patches, dynamic_slots, node_targets, node_forces, node_stability);
    commit(v);
}
std::uint64_t RigidElasticStep::resident_bytes() const {
    return (std::uint64_t(trial_poses_.count()) + trial_velocities_.count()) * sizeof(Record) +
           attachments_.resident_bytes() + surfaces_.resident_bytes() +
           (std::uint64_t(interface_forces_.count()) + combined_targets_.count()) * sizeof(Record) +
           elastic_.resident_bytes() + rigid_.resident_bytes() +
           (std::uint64_t(empty_joint_edges_.count()) + empty_joint_definitions_.count() +
            empty_joint_meta_.count() + empty_contact_cache_.count() + empty_contact_meta_.count() +
            empty_joint_settings_.count() + empty_contact_settings_.count()) *
               sizeof(Record);
}
} // namespace fidgets::physics::compute
