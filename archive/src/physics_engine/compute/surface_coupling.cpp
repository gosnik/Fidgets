#include "surface_coupling.hpp"
#include "../../../shaders/surface_coupling.glsl.h"
#include <algorithm>
#include <stdexcept>

namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool SurfaceCoupling::setup(unsigned bodies, unsigned nodes, const std::vector<DeviceSurfaceContact> &d) {
    return setup_impl(bodies, nodes, d, 0, 0);
}
bool SurfaceCoupling::setup_dynamic(unsigned bodies, unsigned nodes, unsigned capacity,
                                    unsigned max_body_contacts) {
    if (!capacity || !max_body_contacts || max_body_contacts > max_surfaces)
        throw std::invalid_argument("Invalid dynamic surface budget");
    return setup_impl(bodies, nodes, {}, capacity, max_body_contacts);
}
bool SurfaceCoupling::setup_impl(unsigned bodies, unsigned nodes, const std::vector<DeviceSurfaceContact> &d,
                                 unsigned capacity, unsigned max_body_contacts) {
    shutdown();
    const unsigned count = capacity ? capacity : unsigned(d.size());
    if (!bodies || bodies > (1u << 17) || !nodes || nodes > ElasticSolve::max_nodes || count > max_surfaces)
        throw std::invalid_argument("Invalid surface interface capacity");
    std::vector<Record> definitions(std::max(1u, count));
    std::vector<std::vector<unsigned>> adjacency(bodies);
    for (unsigned i = 0; i < d.size(); ++i) {
        const auto &a = d[i];
        if (a.body >= bodies || a.nodes[0] >= nodes || a.nodes[1] >= nodes || a.nodes[2] >= nodes ||
            a.nodes[0] == a.nodes[1] || a.nodes[0] == a.nodes[2] || a.nodes[1] == a.nodes[2])
            throw std::invalid_argument("Invalid surface body/triangle slot");
        definitions[i] = {a.body, a.nodes[0], a.nodes[1], a.nodes[2]};
        surface_nodes_.push_back(a.nodes);
        adjacency[a.body].push_back(i);
    }
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8) {
        shutdown();
        return false;
    }
    std::vector<Record> graph(bodies + count);
    unsigned offset = bodies;
    for (unsigned body = 0; body < bodies; ++body) {
        graph[body] = {offset, offset + unsigned(adjacency[body].size()), 0, 0};
        for (auto a : adjacency[body])
            graph[offset++] = {a, 0, 0, 0};
    }
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_gate_shader_desc(backend),           surface_begin_shader_desc(backend),
        surface_assemble_shader_desc(backend),       surface_targets_shader_desc(backend),
        surface_reset_residual_shader_desc(backend), surface_dual_shader_desc(backend),
        surface_finish_shader_desc(backend),         surface_commit_shader_desc(backend),
        surface_clear_shader_desc(backend),          surface_slot_prepare_shader_desc(backend),
        surface_slot_snapshot_shader_desc(backend),  surface_slot_ranges_shader_desc(backend),
        surface_slot_publish_shader_desc(backend)};
    for (unsigned i = 0; i < (capacity ? shaders_.size() : 9); ++i) {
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
    const unsigned n = std::max(1u, count);
    const Record parameters{bodies, nodes, count, max_body_contacts}, zero{};
    std::vector<Record> history(2 * n);
    bool ok = definitions_.setup(definitions.size(), "physics-state-surface-definitions", definitions.data());
    ok = adjacency_.setup(graph.size(), "physics-state-surface-adjacency", graph.data()) && ok;
    ok = state_.setup(8 * n, "physics-state-surface-working") && ok;
    ok = targets_.setup(4 * n, "physics-state-surface-targets") && ok;
    ok = forces_.setup(7 * bodies, "physics-state-surface-forces") && ok;
    ok = history_.setup(2 * n, "physics-state-surface-history", history.data()) && ok;
    ok = diagnostics_.setup(1, "physics-state-surface-diagnostics", &zero) && ok;
    ok = control_.setup(2, "physics-state-surface-control") && ok;
    ok = parameters_.setup(1, "physics-state-surface-parameters", &parameters) && ok;
    if (capacity) {
        ok = slot_sorter_.setup(capacity, "physics-state-surface-slot-sort") && ok;
        ok = slot_keys_.setup(capacity, "physics-state-surface-slot-keys") && ok;
        ok = slot_sort_meta_.setup(1, "physics-state-surface-slot-sort-meta") && ok;
        ok = slot_control_.setup(1, "physics-state-surface-slot-control") && ok;
        ok = slot_diagnostics_.setup(1, "physics-state-surface-slot-diagnostics") && ok;
        ok = patch_snapshot_.setup(3 * capacity, "physics-state-surface-slot-patches") && ok;
        ok = dynamic_topology_.setup(capacity, "physics-state-surface-slot-topology") && ok;
        ok = dynamic_metadata_.setup(1, "physics-state-surface-slot-metadata") && ok;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    bodies_ = bodies;
    nodes_ = nodes;
    count_ = count;
    dynamic_ = capacity != 0;
    return true;
}
void SurfaceCoupling::shutdown() {
    slot_sorter_.shutdown();
    dynamic_ = false;
    for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                    &control_, &parameters_, &slot_keys_, &slot_sort_meta_, &slot_control_,
                    &slot_diagnostics_, &patch_snapshot_, &dynamic_topology_, &dynamic_metadata_})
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
    surface_nodes_.clear();
    bodies_ = nodes_ = count_ = outer_updates_ = 0;
    prepared_ = targets_ready_ = finished_ = false;
    inputs_ = {};
}
void SurfaceCoupling::validate(const SurfaceCouplingInput &v, bool prepared) const {
    const Storage *in[] = {&v.rigid_poses,
                           &v.rigid_properties,
                           &v.elastic_positions,
                           &v.settings,
                           &v.rigid_metadata,
                           &v.elastic_metadata,
                           &v.patches,
                           v.dynamic_slots ? &v.dynamic_slots->definitions : nullptr,
                           v.dynamic_slots ? &v.dynamic_slots->metadata : nullptr};
    if (dynamic_ != (v.dynamic_slots != nullptr))
        throw std::invalid_argument("Surface topology mode mismatch");
    const unsigned sizes[] = {2 * bodies_, bodies_, nodes_, 1, 1, 1, 3 * std::max(1u, count_), count_, 1};
    for (unsigned i = 0; i < (dynamic_ ? 9 : 7); ++i) {
        if (!bodies_ || in[i]->count() != sizes[i])
            throw std::invalid_argument("Invalid surface input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("Surface input aliases");
        for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                        &control_, &parameters_, &slot_keys_, &slot_sort_meta_, &slot_control_,
                        &slot_diagnostics_, &patch_snapshot_, &dynamic_topology_, &dynamic_metadata_})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface input aliases workspace");
    }
    // begin reads authoritative initial poses/nodes; later methods read trial
    // iterates. Patch values are snapshotted once and immutable within an interval.
    const std::array<std::uint32_t, 7> ids{v.rigid_properties.buffer().id,
                                           v.patches.buffer().id,
                                           v.settings.buffer().id,
                                           v.rigid_metadata.buffer().id,
                                           v.elastic_metadata.buffer().id,
                                           v.dynamic_slots ? v.dynamic_slots->definitions.buffer().id : 0u,
                                           v.dynamic_slots ? v.dynamic_slots->metadata.buffer().id : 0u};
    if (prepared_ != prepared || (prepared && ids != inputs_))
        throw std::logic_error("Surface stage requires matching interval inputs");
}
void SurfaceCoupling::dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void SurfaceCoupling::gate(const SurfaceCouplingInput &in, bool finish) {
    if (dynamic_ && prepared_)
        dispatch(12,
                 {in.dynamic_slots->metadata.view(), slot_sort_meta_.view(), slot_diagnostics_.view(),
                  slot_control_.view(), dynamic_metadata_.view(), in.rigid_metadata.view()},
                 1);
    dispatch(finish ? 6 : 0,
             {in.rigid_metadata.view(), in.elastic_metadata.view(), parameters_.view(), control_.view(),
              in.settings.view(), diagnostics_.view()},
             1);
}
void SurfaceCoupling::begin(const SurfaceCouplingInput &in) {
    validate(in, false);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    if (dynamic_) {
        dispatch(9,
                 {in.dynamic_slots->metadata.view(), control_.view(), parameters_.view(),
                  slot_control_.view(), slot_sort_meta_.view(), slot_diagnostics_.view()},
                 1);
        dispatch(10,
                 {in.dynamic_slots->definitions.view(), in.patches.view(), slot_control_.view(),
                  definitions_.view(), patch_snapshot_.view(), slot_keys_.view(), slot_sort_meta_.view(),
                  dynamic_topology_.view()},
                 groups(count_));
        end_compute_pass();
        const auto &sorted = slot_sorter_.radix_sort(slot_keys_, slot_sort_meta_, 32);
        begin_compute_pass(&p);
        dispatch(11,
                 {sorted.view(), slot_sort_meta_.view(), adjacency_.view(), parameters_.view(),
                  slot_diagnostics_.view()},
                 groups(std::max(bodies_, count_)));
        dispatch(12,
                 {in.dynamic_slots->metadata.view(), slot_sort_meta_.view(), slot_diagnostics_.view(),
                  slot_control_.view(), dynamic_metadata_.view(), in.rigid_metadata.view()},
                 1);
        gate(in);
    }
    dispatch(8, {diagnostics_.view(), control_.view()}, 1);
    if (count_)
        dispatch(1,
                 {in.rigid_poses.view(), in.elastic_positions.view(), in.rigid_properties.view(),
                  definitions_.view(), dynamic_ ? patch_snapshot_.view() : in.patches.view(), state_.view(),
                  in.rigid_metadata.view(), control_.view()},
                 groups(count_));
    gate(in);
    end_compute_pass();
    inputs_ = {in.rigid_properties.buffer().id,
               in.patches.buffer().id,
               in.settings.buffer().id,
               in.rigid_metadata.buffer().id,
               in.elastic_metadata.buffer().id,
               in.dynamic_slots ? in.dynamic_slots->definitions.buffer().id : 0u,
               in.dynamic_slots ? in.dynamic_slots->metadata.buffer().id : 0u};
    prepared_ = true;
    targets_ready_ = false;
    finished_ = false;
    outer_updates_ = 0;
}
void SurfaceCoupling::assemble(const SurfaceCouplingInput &in) {
    validate(in, true);
    if (targets_ready_ || finished_)
        throw std::logic_error("Surface assembly requires an open rigid solve phase");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(2,
             {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
              adjacency_.view(), forces_.view(), in.rigid_metadata.view(), control_.view()},
             groups(bodies_));
    gate(in);
    end_compute_pass();
}
void SurfaceCoupling::targets(const SurfaceCouplingInput &in) {
    validate(in, true);
    if (targets_ready_ || finished_ || outer_updates_ == 256)
        throw std::logic_error("Surface targets require a dual update before replacement");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    if (count_)
        dispatch(3,
                 {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
                  targets_.view(), in.rigid_metadata.view(), control_.view()},
                 groups(count_));
    gate(in);
    end_compute_pass();
    targets_ready_ = true;
}
void SurfaceCoupling::dual(const SurfaceCouplingInput &in) {
    validate(in, true);
    if (!targets_ready_)
        throw std::logic_error("Surface dual update requires a preceding target solve");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(4, {diagnostics_.view(), control_.view()}, 1);
    if (count_)
        dispatch(5,
                 {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
                  diagnostics_.view(), in.rigid_metadata.view(), control_.view()},
                 groups(count_));
    gate(in);
    end_compute_pass();
    targets_ready_ = false;
    ++outer_updates_;
}
void SurfaceCoupling::finish(const SurfaceCouplingInput &in) {
    validate(in, true);
    if (targets_ready_ || (count_ && !outer_updates_))
        throw std::logic_error("Surface interval has an unfinished elastic update");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in, true);
    end_compute_pass();
    finished_ = true;
}
void SurfaceCoupling::commit(const SurfaceCouplingInput &in) {
    validate(in, true);
    if (targets_ready_ || !finished_)
        throw std::logic_error("Surface history has an unfinished elastic update");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in, true);
    if (count_)
        dispatch(7, {state_.view(), history_.view(), control_.view()}, groups(count_));
    end_compute_pass();
    prepared_ = false;
    inputs_ = {};
}
std::uint64_t SurfaceCoupling::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                    &control_, &parameters_, &slot_keys_, &slot_sort_meta_, &slot_control_,
                    &slot_diagnostics_, &patch_snapshot_, &dynamic_topology_, &dynamic_metadata_})
        n += s->count();
    return n * sizeof(Record) + slot_sorter_.resident_bytes();
}
} // namespace fidgets::physics::compute
