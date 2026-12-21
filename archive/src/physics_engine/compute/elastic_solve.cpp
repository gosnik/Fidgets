#include "elastic_solve.hpp"
#include "../../../shaders/elastic_solve.glsl.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(ElasticRecord_t));
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
std::uint32_t bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}
template <class Constraints>
std::vector<std::vector<unsigned>> color(const Constraints &constraints, unsigned nodes) {
    std::vector<std::array<std::uint64_t, 4>> used(nodes);
    std::vector<std::vector<unsigned>> colors;
    for (unsigned i = 0; i < constraints.size(); ++i) {
        std::array<std::uint64_t, 4> blocked{};
        for (auto node : constraints[i])
            for (unsigned k = 0; k < 4; ++k)
                blocked[k] |= used[node][k];
        unsigned c = 0;
        while (c < ElasticSolve::max_colors && (blocked[c / 64] & (std::uint64_t(1) << (c % 64))))
            ++c;
        if (c == ElasticSolve::max_colors)
            throw std::invalid_argument("Elastic topology exceeds the color budget");
        if (colors.size() <= c)
            colors.resize(c + 1);
        colors[c].push_back(i);
        for (auto node : constraints[i])
            used[node][c / 64] |= std::uint64_t(1) << (c % 64);
    }
    return colors;
}
} // namespace
bool ElasticSolve::setup(const DeformableDesc &d, unsigned iterations,
                         const std::vector<unsigned> &target_nodes,
                         const std::vector<std::array<unsigned, 3>> &surface_nodes,
                         DynamicSurfaceConfig dynamic, unsigned optional_target_begin) {
    shutdown();
    if (optional_target_begin != UINT32_MAX && optional_target_begin > target_nodes.size())
        throw std::invalid_argument("Optional elastic target range exceeds capacity");
    if (!iterations || iterations > 256 || d.nodes.size() > max_nodes ||
        d.edges.size() + d.tetrahedra.size() + target_nodes.size() + surface_nodes.size() + dynamic.capacity >
            max_constraints)
        throw std::invalid_argument("Invalid elastic solve capacity/iterations");
    if (d.collision != DeformableDesc::Collision::disabled)
        throw std::invalid_argument("GPU elastic contact must be supplied by a coupling stage");
    // Reuse common geometry/material validation; this temporary domain never steps.
    const DeformableDomain validation(d);
    std::vector<std::array<unsigned, 1>> target_indices;
    for (auto node : target_nodes) {
        if (node >= d.nodes.size())
            throw std::invalid_argument("Elastic target refers to a missing node");
        target_indices.push_back({node});
    }
    for (const auto &face : surface_nodes)
        if (face[0] >= d.nodes.size() || face[1] >= d.nodes.size() || face[2] >= d.nodes.size() ||
            face[0] == face[1] || face[0] == face[2] || face[1] == face[2])
            throw std::invalid_argument("Elastic surface target requires three distinct existing nodes");
    edge_colors_ = color(d.edges, d.nodes.size());
    tet_colors_ = color(d.tetrahedra, d.nodes.size());
    target_colors_ = color(target_indices, d.nodes.size());
    surface_colors_ = color(surface_nodes, d.nodes.size());
    if (edge_colors_.size() + tet_colors_.size() + target_colors_.size() + surface_colors_.size() >
        max_colors)
        throw std::invalid_argument("Elastic topology exceeds the total color budget");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8) {
        shutdown();
        return false;
    }
    std::vector<Record> topology, parameters;
    auto batch = [&](const std::vector<unsigned> &ids, bool volume) {
        const auto offset = topology.size() / 2;
        for (auto index : ids) {
            if (volume) {
                const auto t = d.tetrahedra[index];
                const auto a = d.nodes[t[0]].position, b = d.nodes[t[1]].position, c = d.nodes[t[2]].position,
                           e = d.nodes[t[3]].position;
                const float rest = avbd::dot(b - a, avbd::cross(c - a, e - a)) / 6;
                topology.push_back({t[0], t[1], t[2], t[3]});
                topology.push_back(
                    {bits(rest),
                     bits(d.volume_compliances.empty() ? d.volume_compliance : d.volume_compliances[index]),
                     1, index});
            } else {
                const auto e = d.edges[index];
                const float rest = avbd::length(d.nodes[e[1]].position - d.nodes[e[0]].position);
                topology.push_back({e[0], e[1], 0, 0});
                topology.push_back(
                    {bits(rest),
                     bits(d.edge_compliances.empty() ? d.edge_compliance : d.edge_compliances[index]), 0,
                     index});
            }
        }
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {unsigned(offset), unsigned(ids.size()), 0, 0};
        batch_counts_.push_back(ids.size());
    };
    for (const auto &c : edge_colors_)
        batch(c, false);
    for (const auto &c : tet_colors_)
        batch(c, true);
    for (const auto &ids : target_colors_) {
        const auto offset = topology.size() / 2;
        for (auto index : ids) {
            topology.push_back({target_nodes[index], 0, 0, 0});
            topology.push_back({index, 0, index >= optional_target_begin ? 4u : 2u, 0});
        }
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {unsigned(offset), unsigned(ids.size()), 0, 0};
        batch_counts_.push_back(ids.size());
    }
    surface_batch_begin_ = batch_counts_.size();
    for (const auto &ids : surface_colors_) {
        const auto offset = topology.size() / 2;
        for (auto index : ids) {
            const auto face = surface_nodes[index];
            topology.push_back({face[0], face[1], face[2], 0});
            topology.push_back({index, 0, 3, 0});
        }
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {unsigned(offset), unsigned(ids.size()), 0, 0};
        batch_counts_.push_back(ids.size());
    }
    const auto static_count = topology.size() / 2;
    dynamic_batch_begin_ = batch_counts_.size();
    if (dynamic.capacity) {
        if (!dynamic_schedule_.setup({unsigned(d.nodes.size()), dynamic.capacity, dynamic.max_colors,
                                      dynamic.max_rounds, dynamic.max_visits},
                                     "physics-state-elastic-dynamic-schedule")) {
            shutdown();
            return false;
        }
        topology.resize(2 * (static_count + dynamic.capacity));
        for (unsigned color = 0; color < dynamic.max_colors; ++color) {
            parameters.resize(parameters.size() + 16);
            parameters[parameters.size() - 16] = {unsigned(static_count), dynamic.capacity, 1, color};
            batch_counts_.push_back(dynamic.capacity);
        }
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {unsigned(d.nodes.size()), dynamic.capacity,
                                              unsigned(static_count), 0};
    }
    const auto count = static_count + dynamic.capacity;
    topology.resize(std::max<std::size_t>(2, topology.size()));
    parameters.resize(std::max<std::size_t>(16, parameters.size()));
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        elastic_gate_shader_desc(backend),           elastic_predict_shader_desc(backend),
        elastic_reset_shader_desc(backend),          elastic_project_shader_desc(backend),
        elastic_velocity_shader_desc(backend),       elastic_commit_nodes_shader_desc(backend),
        elastic_commit_history_shader_desc(backend), elastic_dynamic_snapshot_shader_desc(backend),
        elastic_dynamic_pack_shader_desc(backend),   elastic_predict_forces_shader_desc(backend),
        elastic_load_stability_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if (!dynamic.capacity && (i == 7 || i == 8))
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
    bool ok = true;
    if (dynamic.capacity) {
        ok = dynamic_nodes_.setup(d.nodes.size(), "physics-state-elastic-dynamic-nodes") && ok;
        ok = dynamic_topology_.setup(dynamic.capacity, "physics-state-elastic-dynamic-topology") && ok;
        ok = dynamic_meta_.setup(1, "physics-state-elastic-dynamic-meta") && ok;
    }
    ok = working_.setup(d.nodes.size(), "physics-state-elastic-working") && ok;
    ok = prediction_.setup(2 * d.nodes.size(), "physics-state-elastic-prediction") && ok;
    ok = proposed_velocity_.setup(d.nodes.size(), "physics-state-elastic-proposed-velocity") && ok;
    std::vector<Record> zero(std::max<std::size_t>(1, count));
    ok = multipliers_.setup(zero.size(), "physics-state-elastic-multipliers", zero.data()) && ok;
    ok = history_.setup(zero.size(), "physics-state-elastic-history", zero.data()) && ok;
    ok = topology_.setup(topology.size(), "physics-state-elastic-topology", topology.data()) && ok;
    ok = parameters_.setup(parameters.size(), "physics-state-elastic-parameters", parameters.data()) && ok;
    const Record control{unsigned(d.nodes.size()), unsigned(count), 0, 0};
    ok = control_.setup(1, "physics-state-elastic-control", &control) && ok;
    const Record empty{};
    ok = empty_targets_.setup(1, "physics-state-elastic-empty-targets", &empty) && ok;
    for (unsigned i = 0; ok && i < batch_counts_.size() + (dynamic.capacity ? 1 : 0); ++i) {
        sg_view_desc v{};
        v.storage_buffer.buffer = parameters_.buffer();
        v.storage_buffer.offset = i * 256;
        parameter_views_.push_back(sg_make_view(&v));
        ok = sg_query_view_state(parameter_views_.back()) == SG_RESOURCESTATE_VALID;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    dynamic_config_ = dynamic;
    nodes_ = d.nodes.size();
    constraints_ = count;
    targets_ = target_nodes.size();
    surfaces_ = surface_nodes.size();
    iterations_ = iterations;
    return true;
}
void ElasticSolve::shutdown() {
    dynamic_schedule_.shutdown();
    dynamic_ready_ = false;
    dynamic_colors_ = nullptr;
    dynamic_inputs_ = {};
    dynamic_config_ = {};
    dynamic_batch_begin_ = 0;
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    batch_counts_.clear();
    edge_colors_.clear();
    tet_colors_.clear();
    target_colors_.clear();
    surface_colors_.clear();
    for (auto *s :
         {&working_, &prediction_, &proposed_velocity_, &multipliers_, &history_, &topology_, &parameters_,
          &control_, &empty_targets_, &dynamic_nodes_, &dynamic_topology_, &dynamic_meta_})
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
    nodes_ = constraints_ = iterations_ = phase_ = targets_ = surfaces_ = surface_batch_begin_ = 0;
    solved_ = false;
    prepared_ = {};
}
void ElasticSolve::validate(const ElasticInput &in, unsigned phase) const {
    if (!nodes_ || in.positions.count() != nodes_ || in.velocities.count() != nodes_ ||
        in.settings.count() != 2 || in.metadata.count() != 1)
        throw std::invalid_argument("Invalid elastic input allocations");
    const Storage *inputs[] = {&in.positions, &in.velocities, &in.settings, &in.metadata};
    std::array<std::uint32_t, 4> ids{};
    for (unsigned i = 0; i < 4; ++i) {
        ids[i] = inputs[i]->buffer().id;
        for (auto *s :
             {&working_, &prediction_, &proposed_velocity_, &multipliers_, &history_, &topology_,
              &parameters_, &control_, &empty_targets_, &dynamic_nodes_, &dynamic_topology_, &dynamic_meta_})
            if (ids[i] == s->buffer().id)
                throw std::invalid_argument("Elastic input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (ids[i] == ids[j])
                throw std::invalid_argument("Elastic inputs must not alias");
    }
    if (phase_ != phase || (phase && ids != prepared_))
        throw std::logic_error("Elastic interval requires matching inputs and phase");
}
void ElasticSolve::dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count,
                            sg_view parameters) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (parameters.id)
        b.views[7] = parameters;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void ElasticSolve::gate(const ElasticInput &in) {
    dispatch(0, {in.metadata.view(), control_.view(), in.settings.view()}, 1);
}
void ElasticSolve::begin(const ElasticInput &in, const Storage *forces, const Storage *stability) {
    validate(in, 0);
    if (stability && !forces)
        throw std::invalid_argument("Elastic stability requires matching forces");
    if (stability && stability->buffer().id == forces->buffer().id)
        throw std::invalid_argument("Elastic force/stability alias");
    for (auto *input : {forces, stability}) {
        if (!input)
            continue;
        if (input->count() != nodes_)
            throw std::invalid_argument("Elastic force allocation");
        const Storage *buffers[] = {&in.positions,   &in.velocities,  &in.settings,        &in.metadata,
                                    &working_,       &prediction_,    &proposed_velocity_, &multipliers_,
                                    &history_,       &topology_,      &parameters_,        &control_,
                                    &empty_targets_, &dynamic_nodes_, &dynamic_topology_,  &dynamic_meta_};
        for (auto *s : buffers)
            if (input->buffer().id == s->buffer().id)
                throw std::invalid_argument("Elastic force alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    if (stability) {
        dispatch(
            10,
            {in.positions.view(), stability->view(), in.settings.view(), in.metadata.view(), control_.view()},
            groups(nodes_));
        gate(in);
    }
    if (forces)
        dispatch(9,
                 {in.positions.view(), in.velocities.view(), prediction_.view(), in.settings.view(),
                  in.metadata.view(), control_.view(), working_.view(), forces->view()},
                 groups(nodes_));
    else
        dispatch(1,
                 {in.positions.view(), in.velocities.view(), prediction_.view(), in.settings.view(),
                  in.metadata.view(), control_.view(), working_.view()},
                 groups(nodes_));
    gate(in);
    end_compute_pass();
    prepared_ = {in.positions.buffer().id, in.velocities.buffer().id, in.settings.buffer().id,
                 in.metadata.buffer().id};
    phase_ = 1;
    solved_ = false;
    dynamic_ready_ = false;
    dynamic_inputs_ = {};
}
void ElasticSolve::solve(const ElasticInput &in, const Storage *targets, const Storage *surfaces,
                         const DynamicSurfaceTargets *dynamic) {
    validate(in, 1);
    if ((targets_ && (!targets || targets->count() != targets_)) || (!targets_ && targets))
        throw std::invalid_argument("Elastic solve requires its configured target slots");
    if ((surfaces_ && (!surfaces || surfaces->count() != 4 * surfaces_)) || (!surfaces_ && surfaces))
        throw std::invalid_argument("Elastic solve requires its configured surface slots");
    if ((dynamic_config_.capacity &&
         (!dynamic || dynamic->topology.count() != dynamic_config_.capacity ||
          dynamic->values.count() != 4 * dynamic_config_.capacity || dynamic->metadata.count() != 1)) ||
        (!dynamic_config_.capacity && dynamic))
        throw std::invalid_argument("Elastic solve requires its configured dynamic surface pool");
    const Storage *target_inputs[] = {targets, surfaces, dynamic ? &dynamic->topology : nullptr,
                                      dynamic ? &dynamic->values : nullptr,
                                      dynamic ? &dynamic->metadata : nullptr};
    for (unsigned i = 0; i < 5; ++i) {
        const auto *input = target_inputs[i];
        if (!input)
            continue;
        const Storage *others[] = {&working_,
                                   &prediction_,
                                   &proposed_velocity_,
                                   &multipliers_,
                                   &history_,
                                   &topology_,
                                   &parameters_,
                                   &control_,
                                   &empty_targets_,
                                   &dynamic_nodes_,
                                   &dynamic_topology_,
                                   &dynamic_meta_,
                                   &in.positions,
                                   &in.velocities,
                                   &in.settings,
                                   &in.metadata,
                                   &dynamic_schedule_.diagnostics()};
        for (auto *s : others)
            if (input->buffer().id == s->buffer().id)
                throw std::invalid_argument("Elastic targets alias an input or workspace");
        for (unsigned j = 0; j < i; ++j)
            if (target_inputs[j] && input->buffer().id == target_inputs[j]->buffer().id)
                throw std::invalid_argument("Elastic target inputs must not alias");
    }
    if (dynamic)
        prepare_dynamic(in, *dynamic);
    const auto target_view = targets ? targets->view() : empty_targets_.view();
    const auto surface_view = surfaces ? surfaces->view() : empty_targets_.view();
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(2, {prediction_.view(), working_.view(), multipliers_.view(), control_.view()},
             groups(std::max(nodes_, constraints_)));
    for (unsigned iteration = 0; iteration < iterations_; ++iteration)
        for (unsigned batch = 0; batch < batch_counts_.size(); ++batch)
            dispatch(3,
                     {working_.view(), topology_.view(), multipliers_.view(), in.settings.view(),
                      in.metadata.view(), control_.view(),
                      batch >= dynamic_batch_begin_   ? dynamic->values.view()
                      : batch >= surface_batch_begin_ ? surface_view
                                                      : target_view},
                     groups(batch_counts_[batch]), parameter_views_[batch]);
    gate(in);
    end_compute_pass();
    solved_ = true;
}
void ElasticSolve::prepare_dynamic(const ElasticInput &in, const DynamicSurfaceTargets &dynamic) {
    const std::array<std::uint32_t, 2> ids{dynamic.topology.buffer().id, dynamic.metadata.buffer().id};
    if (dynamic_ready_ && ids != dynamic_inputs_)
        throw std::logic_error("Dynamic elastic topology inputs must stay allocated through an interval");
    sg_pass pass{};
    pass.compute = true;
    if (!dynamic_ready_) {
        begin_compute_pass(&pass);
        dispatch(7,
                 {in.positions.view(), dynamic.topology.view(), dynamic.metadata.view(),
                  dynamic_nodes_.view(), dynamic_topology_.view(), dynamic_meta_.view(), in.metadata.view()},
                 groups(std::max(nodes_, dynamic_config_.capacity)), parameter_views_.back());
        end_compute_pass();
        const auto schedule = dynamic_schedule_.build(dynamic_nodes_, dynamic_topology_, dynamic_meta_);
        dynamic_colors_ = &schedule.colors;
        dynamic_ready_ = true;
        dynamic_inputs_ = ids;
    }
    begin_compute_pass(&pass);
    dispatch(8,
             {dynamic_topology_.view(), dynamic_colors_->view(), topology_.view(), dynamic_meta_.view(),
              dynamic.metadata.view(), in.metadata.view(), control_.view()},
             groups(dynamic_config_.capacity), parameter_views_.back());
    end_compute_pass();
}
void ElasticSolve::prepare_finish(const ElasticInput &in) {
    validate(in, 1);
    if (!solved_)
        throw std::logic_error("Elastic finish requires a proximal solve");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(4,
             {in.positions.view(), in.velocities.view(), working_.view(), proposed_velocity_.view(),
              in.settings.view(), in.metadata.view(), control_.view(), prediction_.view()},
             groups(nodes_));
    gate(in);
    end_compute_pass();
    phase_ = 2;
}
void ElasticSolve::commit(const ElasticInput &in) {
    validate(in, 2);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(5,
             {in.positions.view(), in.velocities.view(), working_.view(), proposed_velocity_.view(),
              control_.view()},
             groups(nodes_));
    if (constraints_)
        dispatch(6, {multipliers_.view(), history_.view(), control_.view()}, groups(constraints_));
    end_compute_pass();
    phase_ = 0;
    prepared_ = {};
}
std::uint64_t ElasticSolve::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s :
         {&working_, &prediction_, &proposed_velocity_, &multipliers_, &history_, &topology_, &parameters_,
          &control_, &empty_targets_, &dynamic_nodes_, &dynamic_topology_, &dynamic_meta_})
        n += s->count();
    return n * sizeof(Record) + dynamic_schedule_.resident_bytes();
}
} // namespace fidgets::physics::compute
