#include "rigid_solve.hpp"
#include "../../../shaders/rigid_solve.glsl.h"
#include "../../../shaders/rigid_dual.glsl.h"
#include <algorithm>
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(RigidSolveRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool RigidSolve::setup(RigidSolveConfig c, const Record *history) {
    shutdown();
    if (!c.body_capacity || c.body_capacity > RigidIntegration::max_capacity || !c.joint_capacity ||
        c.joint_capacity > RigidJoints::max_joints || !c.contact_capacity ||
        c.contact_capacity > RigidContacts::max_contacts || !c.max_colors || c.max_colors > 64 ||
        !c.max_rounds || c.max_rounds > 256 || !c.iterations || c.iterations > 256 ||
        (c.iterations_per_dispatch != 1 && c.iterations_per_dispatch != 2 &&
         c.iterations_per_dispatch != 4) ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    if (c.fused_body_limit && c.body_capacity <= c.fused_body_limit &&
        RigidColor::supports(c.body_capacity, c.joint_capacity, c.contact_capacity, c.max_colors) &&
        !color_.setup(c.body_capacity, c.joint_capacity, c.contact_capacity, c.max_colors, c.parallel_islands,
                      c.partition_contacts, c.pointer_tiles, c.iterations_per_dispatch,
                      c.resident_iterations && c.contact_graph_is_union && !c.parallel_constraints,
                      c.spread_contacts)) {
        shutdown();
        return false;
    }
    const auto backend = sg_query_backend();
    const bool shader_guards = c.max_colors > 1 && backend == SG_BACKEND_WGPU &&
                               c.color_dispatch == ColorDispatchPolicy::automatic;
    const JointConfig joint_config{c.body_capacity, c.joint_capacity, c.max_colors, c.cache_step_derivatives,
                                   shader_guards};
    const ContactSolveConfig contact_config{c.body_capacity, c.contact_capacity, c.max_colors,
                                            c.cache_step_derivatives, shader_guards};
    if (!joints_.setup(joint_config, history) ||
        !contacts_.setup(contact_config,
                         color_.uses_contact_tiles(nullptr) && !c.parallel_constraints) ||
        !integration_.setup(c.body_capacity) || !primal_.setup(c.body_capacity) ||
        (!c.contact_graph_is_union &&
         (!joint_schedule_.setup({c.body_capacity, c.joint_capacity, c.max_colors, 1, c.cache_topology},
                                 "physics-state-rigid-solve-joint-graph") ||
          !contact_schedule_.setup({c.body_capacity, c.contact_capacity, c.max_colors, 1, c.cache_topology},
                                   "physics-state-rigid-solve-contact-graph"))) ||
        !union_schedule_.setup(
            {c.body_capacity, c.contact_capacity + (c.contact_graph_is_union ? 0 : c.joint_capacity),
             c.max_colors, c.max_rounds, c.cache_topology},
            "physics-state-rigid-solve-union-graph")) {
        shutdown();
        return false;
    }
    const sg_shader_desc *descs[] = {
        rigid_solve_prepare_shader_desc(backend), rigid_solve_join_shader_desc(backend),
        rigid_solve_combine_shader_desc(backend), rigid_solve_reduce_shader_desc(backend),
        rigid_solve_publish_shader_desc(backend), rigid_solve_timestep_shader_desc(backend),
        rigid_solve_external_shader_desc(backend), rigid_solve_combine_small_shader_desc(backend),
        rigid_solve_color_dispatch_shader_desc(backend), rigid_solve_color_clear_shader_desc(backend),
        rigid_solve_guarded_steps_shader_desc(backend)};
    const bool indirect_colors = c.max_colors > 1 && c.color_dispatch != ColorDispatchPolicy::direct &&
                                 (backend == SG_BACKEND_GLCORE ||
                                  (backend == SG_BACKEND_WGPU && c.color_dispatch == ColorDispatchPolicy::indirect));
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if ((i == 8 && !indirect_colors) || (i == 9 && !indirect_colors && !shader_guards) ||
            (i == 10 && !shader_guards))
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
    if (c.parallel_constraints) {
        dual_shader_ = sg_make_shader(rigid_dual_shader_desc(backend));
        if (sg_query_shader_state(dual_shader_) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = dual_shader_;
        p.label = rigid_dual_shader_desc(backend)->label;
        dual_pipeline_ = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(dual_pipeline_) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    bool ok = control_.setup(1, "physics-state-rigid-solve-control");
    if (c.contact_graph_is_union) {
        const std::vector<Record> zeros(2 * std::max(c.body_capacity, c.joint_capacity));
        ok = empty_joint_ranges_.setup(2 * c.body_capacity, "physics-state-empty-joint-ranges", zeros.data()) && ok;
        ok = empty_joint_arcs_.setup(2 * c.joint_capacity, "physics-state-empty-joint-arcs", zeros.data()) && ok;
        ok = empty_joint_info_.setup(1, "physics-state-empty-joint-diagnostics", zeros.data()) && ok;
    }
    ok = joint_meta_.setup(1, "physics-state-rigid-solve-joint-meta") && ok;
    ok = contact_meta_.setup(1, "physics-state-rigid-solve-contact-meta") && ok;
    ok = union_meta_.setup(1, "physics-state-rigid-solve-union-meta") && ok;
    ok = vertices_.setup(c.body_capacity, "physics-state-rigid-solve-vertices") && ok;
    ok = edges_.setup(c.joint_capacity + c.contact_capacity, "physics-state-rigid-solve-edges") && ok;
    ok = contact_edges_.setup(c.contact_capacity, "physics-state-rigid-solve-contact-edges") && ok;
    ok = forces_.setup(7 * c.body_capacity, "physics-state-rigid-solve-forces") && ok;
    ok = selected_.setup(c.body_capacity, "physics-state-rigid-solve-selected-properties") && ok;
    ok = errors_.setup(c.body_capacity, "physics-state-rigid-solve-errors") && ok;
    const Record dual_parameters{c.joint_capacity, c.contact_capacity, groups(c.joint_capacity), 0};
    ok = dual_parameters_.setup(1, "physics-state-rigid-solve-dual-parameters", &dual_parameters) && ok;
    std::vector<Record> parameters(16);
    // A zero device joint budget enforces the contact-only specialization even on retries.
    parameters[0] = {c.body_capacity, c.contact_graph_is_union ? 0u : c.joint_capacity, c.contact_capacity, c.max_colors};
    if (indirect_colors)
        ok = color_commands_.setup(3 * c.max_colors, "physics-state-rigid-color-dispatch", nullptr, true) && ok;
    if (shader_guards) {
        // Each storage view starts at a backend-aligned 256-byte boundary.
        ok = guarded_steps_.setup(16 * c.max_colors, "physics-state-rigid-guarded-steps") && ok;
        for (unsigned color = 0; ok && color < c.max_colors; ++color) {
            sg_view_desc desc{};
            desc.storage_buffer.buffer = guarded_steps_.buffer();
            desc.storage_buffer.offset = color * 256;
            const auto view = sg_make_view(&desc);
            guarded_step_views_.push_back(view);
            if (sg_query_view_state(view) != SG_RESOURCESTATE_VALID) {
                shutdown();
                return false;
            }
        }
    }
    for (auto n = c.body_capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        reductions_.emplace_back();
        const auto label = "physics-state-rigid-solve-reduction-" + std::to_string(reductions_.size() - 1);
        ok = reductions_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<unsigned>(parameters.size()), "physics-state-rigid-solve-parameters",
                           parameters.data()) &&
         ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < parameters.size() / 16; ++i) {
        sg_view_desc v{};
        v.storage_buffer.buffer = parameters_.buffer();
        v.storage_buffer.offset = i * 256;
        auto view = sg_make_view(&v);
        parameter_views_.push_back(view);
        if (sg_query_view_state(view) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void RigidSolve::shutdown() {
    joints_.shutdown();
    contacts_.shutdown();
    integration_.shutdown();
    primal_.shutdown();
    color_.shutdown();
    joint_schedule_.shutdown();
    contact_schedule_.shutdown();
    union_schedule_.shutdown();
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    for (auto view : guarded_step_views_)
        if (view.id)
            sg_destroy_view(view);
    guarded_step_views_.clear();
    reductions_.clear();
    for (auto *s : {&empty_joint_ranges_, &empty_joint_arcs_, &empty_joint_info_, &control_, &joint_meta_, &contact_meta_, &union_meta_, &vertices_, &edges_,
                    &contact_edges_, &forces_, &selected_, &errors_, &parameters_, &dual_parameters_, &color_commands_, &guarded_steps_})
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
    if (dual_pipeline_.id)
        sg_destroy_pipeline(dual_pipeline_);
    if (dual_shader_.id)
        sg_destroy_shader(dual_shader_);
    dual_pipeline_ = {};
    dual_shader_ = {};
    config_ = {};
    phase_ = 0;
    iterated_ = false;
    inputs_ = {};
}
void RigidSolve::dispatch(unsigned k, std::initializer_list<sg_view> views, int slot, std::uint32_t n, ColorDispatch work) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (slot >= 0)
        b.views[7] = parameter_views_[slot];
    sg_apply_bindings(&b);
    work.run(n);
}
void RigidSolve::validate(const RigidSolveInput &v, unsigned phase) const {
    if (phase_ != phase)
        throw std::logic_error("Rigid solve submission phase mismatch");
    if (v.active) {
        if (v.active->count() < 4 + 3 * config_.body_capacity ||
            (phase && (active_input_ != v.active->buffer().id || active_indirect_ != v.indirect_active)))
            throw std::invalid_argument("Invalid or changed rigid active domain");
    } else if (phase && active_input_) throw std::invalid_argument("Changed rigid active domain");
    const Storage *inputs[] = {&v.poses,           &v.velocities,        &v.properties,
                               &v.joint_edges,     &v.joint_definitions, &v.joint_metadata,
                               &v.contact_cache,   &v.contact_metadata,  &v.integration_settings,
                               &v.primal_settings, &v.joint_settings,    &v.contact_settings,
                               &v.metadata};
    const unsigned sizes[] = {2 * config_.body_capacity,
                              3 * config_.body_capacity,
                              config_.body_capacity,
                              config_.joint_capacity,
                              3 * config_.joint_capacity,
                              1,
                              11 * config_.contact_capacity,
                              1,
                              2,
                              1,
                              1,
                              1,
                              1};
    for (unsigned i = 0; i < 13; ++i) {
        if (v.active && v.active->buffer().id == inputs[i]->buffer().id)
            throw std::invalid_argument("Rigid active domain aliases input");
        if (phase && inputs_[i] != inputs[i]->buffer().id)
            throw std::logic_error("Rigid solve requires matching interval inputs");
        if (!config_.body_capacity || inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Invalid rigid solve input allocation");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Rigid solve inputs must not alias");
        // Only exposed internal allocations can be supplied by a caller.
        for (auto *s : {&joints_.history(), &union_meta_, &union_schedule_.diagnostics(), &edges_, &forces_,
                        &selected_, &integration_.working()}) {
            if (v.active && v.active->buffer().id == s->buffer().id)
                throw std::invalid_argument("Rigid active domain aliases workspace");
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Rigid solve input aliases workspace");
        }
    }
}
void RigidSolve::combine(const Storage &m, ColorDispatch work) {
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    const bool small = config_.body_capacity <= 256 && !work.guarded_step.id;
    dispatch(small ? 7 : 2,
             {joints_.force_blocks().view(), contacts_.force_blocks().view(),
              joints_.selected_properties().view(), contacts_.selected_properties().view(), forces_.view(),
              selected_.view(), errors_.view(), work.guarded_step.id ? joints_.working_state().view() : m.view()},
             -1, small ? 1 : groups(config_.body_capacity), work);
    if (small) {
        end_compute_pass();
        return;
    }
    const Storage *source = &errors_;
    for (unsigned i = 0; errors_.count() > 4096 && i < reductions_.size(); ++i) {
        dispatch(3, {source->view(), reductions_[i].view()}, 1 + i, reductions_[i].count(), work);
        source = &reductions_[i];
    }
    dispatch(4, {source->view(), m.view()}, -1, 1, work);
    end_compute_pass();
}
void RigidSolve::step(const RigidSolveInput &v) {
    prepare_step(v);
    commit(v);
}
void RigidSolve::prepare_step(const RigidSolveInput &v) {
    begin(v);
    // Without an activity domain every body is awake and solved by the one
    // resident workgroup; the dispatch replaces the whole iteration loop.
    if (color_.resident() && !v.active) {
        validate(v, 1);
        color_.iterate_resident(joints_.working_state(), contacts_.working_state(), joints_.packed_graph(),
                                contacts_.packed_graph(), joints_.adjacency(), contacts_.adjacency(),
                                integration_.working(), integration_.target(), v.properties, v.primal_settings,
                                v.metadata, forces_, selected_, joints_.diagnostics(), contacts_.diagnostics(),
                                config_.iterations);
        iterated_ = true;
        prepare_finish(v);
        return;
    }
    // Consume the authored iteration budget using compiled widths 4, 2 and 1.
    for (unsigned iteration = 0; iteration < config_.iterations;) {
        const unsigned batch = !config_.parallel_constraints && !config_.pointer_tiles && color_.uses_contact_tiles(v.active)
                                   ? std::min(config_.iterations_per_dispatch, config_.iterations - iteration)
                                   : 1;
        const unsigned width = batch == 3 ? 2 : batch;
        // Pointer-tile reuse refreshes its mutable temporary joint through the
        // fused refresh pipeline while retaining the device-built topology.
        iterate_impl(v, nullptr, config_.reuse_iteration_pack && iteration != 0, width);
        iteration += width;
    }
    prepare_finish(v);
}
void RigidSolve::begin(const RigidSolveInput &v) {
    validate(v, 0);
    color_commands_ready_ = false;
    active_input_ = v.active ? v.active->buffer().id : 0;
    active_indirect_ = v.indirect_active;
    const auto &m = v.metadata;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(5, {v.integration_settings.view(), v.primal_settings.view(), m.view()}, -1, 1);
    dispatch(0,
             {v.joint_metadata.view(), v.contact_metadata.view(), m.view(), control_.view(),
              joint_meta_.view(), contact_meta_.view(), union_meta_.view()},
             0, 1);
    dispatch(1,
             {v.joint_edges.view(), v.contact_cache.view(), v.properties.view(), vertices_.view(),
              edges_.view(), contact_edges_.view(), control_.view()},
             0, groups(std::max({config_.body_capacity, config_.joint_capacity, config_.contact_capacity})));
    end_compute_pass();
    const bool contact_only = config_.contact_graph_is_union;
    const auto graph = union_schedule_.build(vertices_, contact_only ? contact_edges_ : edges_, union_meta_);
    const auto jgraph = contact_only ? ScheduleResult{graph.colors, empty_joint_arcs_, empty_joint_ranges_}
                                     : joint_schedule_.build_adjacency(vertices_, v.joint_edges, joint_meta_);
    const auto cgraph = contact_only ? graph
                                     : contact_schedule_.build_adjacency(vertices_, contact_edges_, contact_meta_);
    const auto &joint_info = contact_only ? empty_joint_info_ : joint_schedule_.diagnostics();
    const auto &contact_info = contact_only ? union_schedule_.diagnostics() : contact_schedule_.diagnostics();
    joints_.begin(v.poses, v.joint_edges, v.joint_definitions, v.joint_settings,
                  {graph.colors, jgraph.adjacency, jgraph.ranges}, joint_info, union_meta_, m);
    contacts_.begin(v.poses, v.contact_cache, v.contact_settings,
                    {graph.colors, cgraph.adjacency, cgraph.ranges}, contact_info, union_meta_, m);
    integration_.begin(v.poses, v.velocities, v.properties, v.integration_settings, m);
    const Storage *in[] = {&v.poses,           &v.velocities,        &v.properties,
                           &v.joint_edges,     &v.joint_definitions, &v.joint_metadata,
                           &v.contact_cache,   &v.contact_metadata,  &v.integration_settings,
                           &v.primal_settings, &v.joint_settings,    &v.contact_settings,
                           &v.metadata};
    for (unsigned i = 0; i < inputs_.size(); ++i)
        inputs_[i] = in[i]->buffer().id;
    phase_ = 1;
    iterated_ = false;
}
void RigidSolve::iterate(const RigidSolveInput &v, const Storage *external) {
    iterate_impl(v, external, false, 1);
}
void RigidSolve::iterate_impl(const RigidSolveInput &v, const Storage *external, bool reuse_pack,
                              unsigned workgroup_iterations) {
    validate(v, 1);
    if (external) {
        if (external->count() != 7 * config_.body_capacity)
            throw std::invalid_argument("External rigid force allocation mismatch");
        for (auto id : inputs_)
            if (id == external->buffer().id)
                throw std::invalid_argument("External rigid forces alias interval inputs");
        const Storage *workspace[] = {&forces_,
                                      &selected_,
                                      &joints_.history(),
                                      &union_meta_,
                                      &union_schedule_.diagnostics(),
                                      &edges_,
                                      &integration_.working()};
        for (auto *s : workspace)
            if (external->buffer().id == s->buffer().id)
                throw std::invalid_argument("External rigid forces alias workspace");
    }
    const auto &m = v.metadata;
    const bool tiled_dual = !external && !config_.parallel_constraints && color_.uses_contact_tiles(v.active);
    const bool workgroup_dual = tiled_dual && workgroup_iterations > 1;
    if (color_.ready() && !external) {
        color_.iterate(joints_.working_state(), contacts_.working_state(), joints_.packed_graph(),
                       contacts_.packed_graph(), joints_.adjacency(), contacts_.adjacency(),
                       integration_.working(), integration_.target(), v.properties, v.primal_settings,
                       m, forces_, selected_, v.active, v.indirect_active, reuse_pack, tiled_dual && !workgroup_dual,
                       workgroup_iterations);
    } else {
        sweep_colors(v, external);
    }
    if (!config_.parallel_constraints) {
        if (tiled_dual) {
            // Idle contact tiles contain no joints, but a resident pointer can
            // disable tiling for this dispatch by appending its temporary
            // rigid grab joint. Keep the canonical joint dual pass in both
            // cases; it is empty for true tiles and preserves grab fallback.
            if (config_.pointer_tiles) joints_.dual(integration_.working(), m, v.active);
            // Every contact workgroup checks the same tile errors before
            // updating multipliers. Contact publication then gates the interval.
            if (!workgroup_dual)
                contacts_.dual_tiled(integration_.working(), m, color_.packed_state(), color_.island_errors());
        } else {
            joints_.dual(integration_.working(), m, v.active);
            contacts_.dual(integration_.working(), m, v.active);
        }
    } else {
        // Prepare and publish remain separate canonical barriers: no history is
        // accepted until both independent error reductions have reached m.
        joints_.validate_dual(integration_.working(), m, v.active);
        contacts_.validate_dual(integration_.working(), m, v.active);
        const Storage &activity = v.active ? *v.active : joints_.inactive_activity();
        sg_pass p{};
        p.compute = true;
        begin_compute_pass(&p);
        joints_.prepare_dual(m);
        contacts_.prepare_dual(m);
        sg_apply_pipeline(dual_pipeline_);
        sg_bindings b{};
        b.views[0] = integration_.working().view();
        b.views[1] = joints_.working_state().view();
        b.views[2] = contacts_.working_state().view();
        b.views[3] = joints_.diagnostics().view();
        b.views[4] = contacts_.diagnostics().view();
        b.views[5] = activity.view();
        b.views[7] = dual_parameters_.view();
        sg_apply_bindings(&b);
        sg_dispatch(groups(config_.joint_capacity) + groups(config_.contact_capacity), 1, 1);
        joints_.publish_dual(m);
        contacts_.publish_dual(m);
        end_compute_pass();
    }
    iterated_ = true;
}
void RigidSolve::sweep_colors(const RigidSolveInput &v, const Storage *external) {
    const auto &m = v.metadata;
    sg_pass pass{};
    pass.compute = true;
    if (color_commands_.count() && !color_commands_ready_) {
        begin_compute_pass(&pass);
        dispatch(8, {union_meta_.view(), color_commands_.view()}, 0, 1);
        end_compute_pass();
        color_commands_ready_ = true;
    }
    if (guarded_steps_.count()) {
        begin_compute_pass(&pass);
        dispatch(10, {union_meta_.view(), v.primal_settings.view(), guarded_steps_.view()}, -1, 1);
        end_compute_pass();
    }
    for (unsigned color = 0; color < config_.max_colors; ++color) {
        // Color zero also validates the primal settings for an empty graph.
        const ColorDispatch work{color ? color_commands_.buffer() : sg_buffer{}, color,
                                 groups(config_.body_capacity),
                                 color && guarded_steps_.count() ? guarded_step_views_[color] : sg_view{}};
        joints_.assemble(color, integration_.working(), v.properties, m, true, work);
        contacts_.assemble(color, integration_.working(), v.properties, m, true, work);
        combine(m, work);
        if (external) {
            begin_compute_pass(&pass);
            dispatch(6, {external->view(), selected_.view(), forces_.view(), m.view(),
                         work.guarded_step.id ? work.guarded_step : v.primal_settings.view()}, -1,
                     groups(config_.body_capacity), work);
            end_compute_pass();
        }
        primal_.solve(integration_.working(), integration_.target(), selected_, forces_, v.primal_settings,
                      m, work);
    }
    if (color_commands_.count() || guarded_steps_.count()) {
        // Preserve the public scratch buffers' final-color semantics.
        begin_compute_pass(&pass);
        dispatch(9, {union_meta_.view(), forces_.view(), selected_.view()}, 0, groups(config_.body_capacity));
        end_compute_pass();
    }
}
void RigidSolve::prepare_finish(const RigidSolveInput &v) {
    validate(v, 1);
    if (!iterated_)
        throw std::logic_error("Rigid solve finish requires an iteration");
    integration_.prepare_finish(v.poses, v.velocities, v.properties, v.integration_settings, v.metadata);
    phase_ = 2;
}
void RigidSolve::commit(const RigidSolveInput &v) {
    validate(v, 2);
    integration_.commit(v.poses, v.velocities, v.properties, v.integration_settings, v.metadata);
    joints_.commit(v.metadata, v.active);
    contacts_.finish(v.metadata, v.active);
    phase_ = 0;
    inputs_ = {};
}
std::uint64_t RigidSolve::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&empty_joint_ranges_, &empty_joint_arcs_, &empty_joint_info_, &control_, &joint_meta_, &contact_meta_, &union_meta_, &vertices_, &edges_,
                    &contact_edges_, &forces_, &selected_, &errors_, &parameters_, &dual_parameters_, &color_commands_, &guarded_steps_})
        n += s->count();
    for (const auto &s : reductions_)
        n += s.count();
    return n * sizeof(Record) + color_.resident_bytes() + joints_.resident_bytes() + contacts_.resident_bytes() +
           integration_.resident_bytes() + primal_.resident_bytes() + joint_schedule_.resident_bytes() +
           contact_schedule_.resident_bytes() + union_schedule_.resident_bytes();
}
} // namespace fidgets::physics::compute
