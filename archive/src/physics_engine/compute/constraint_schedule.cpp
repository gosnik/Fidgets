#include "constraint_schedule.hpp"
#include "../../../shaders/constraint_schedule.glsl.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(ScheduleRecord_t));
static_assert(sizeof(Record) == sizeof(ScheduleAtomic_t));
static_assert(offsetof(ScheduleAtomic_t, flags) == 8);
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool ConstraintSchedule::setup(ScheduleConfig c, const char *label_prefix) {
    const std::string prefix = label_prefix ? label_prefix : "physics-state-schedule";
    shutdown();
    if (!c.vertex_capacity || c.vertex_capacity > max_vertices || !c.edge_capacity ||
        c.edge_capacity > max_edges || !c.max_colors || c.max_colors > 64 || !c.max_rounds ||
        c.max_rounds > 256 || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    // The incremental plan uses one GL workgroup to validate all indexed
    // records. Larger graphs keep the parallel radix schedule.
    island_cache_ = backend == SG_BACKEND_GLCORE && c.cache_topology &&
                    c.vertex_capacity <= 512 && c.edge_capacity <= 4096;
    const sg_shader_desc *descs[] = {
        schedule_prepare_shader_desc(backend),    schedule_initialize_shader_desc(backend),
        schedule_ranges_shader_desc(backend),     schedule_color_shader_desc(backend),
        schedule_finalize_shader_desc(backend),   schedule_reduce_shader_desc(backend),
        schedule_publish_shader_desc(backend),    schedule_adjacency_publish_shader_desc(backend),
        schedule_local_color_shader_desc(backend), schedule_cache_reset_shader_desc(backend),
        schedule_cache_check_shader_desc(backend), schedule_cache_snapshot_shader_desc(backend),
        schedule_cache_adjacency_shader_desc(backend), schedule_island_plan_shader_desc(backend),
        schedule_island_gather_shader_desc(backend), schedule_island_rows_shader_desc(backend),
        schedule_island_finish_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if ((i >= 13) != island_cache_) continue;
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
    bool ok = island_cache_ || sorter_.setup(c.edge_capacity * 2, (prefix + "-sort").c_str());
    ok = arcs_.setup(c.edge_capacity * 2, (prefix + "-arcs").c_str()) && ok;
    ok = ranges_.setup(c.vertex_capacity * 2, (prefix + "-ranges").c_str()) && ok;
    ok = colors_[1].setup(c.vertex_capacity, (prefix + "-colors-1").c_str()) && ok;
    if (!island_cache_) {
        ok = colors_[0].setup(c.vertex_capacity, (prefix + "-colors-0").c_str()) && ok;
        ok = summary_.setup(c.vertex_capacity, (prefix + "-summary").c_str()) && ok;
        ok = control_.setup(1, (prefix + "-control").c_str()) && ok;
        ok = sort_meta_.setup(1, (prefix + "-sort-meta").c_str()) && ok;
    }
    ok = diagnostics_.setup(1, (prefix + "-diagnostics").c_str()) && ok;
    ok = cached_vertices_.setup(c.vertex_capacity, (prefix + "-cached-vertices").c_str()) && ok;
    ok = cached_edges_.setup(c.edge_capacity, (prefix + "-cached-edges").c_str()) && ok;
    ok = cached_adjacency_.setup(c.edge_capacity * 2, (prefix + "-cached-adjacency").c_str()) && ok;
    const Record zero{};
    std::vector<Record> initial_cache(island_cache_ ? c.vertex_capacity + 2 : 1);
    ok = cache_state_.setup(initial_cache.size(), (prefix + "-cache-state").c_str(), initial_cache.data()) && ok;
    ok = cache_probe_.setup(1, (prefix + "-cache-probe").c_str(), &zero) && ok;
    std::vector<Record> parameters;
    for (unsigned round = island_cache_ ? c.max_rounds : 0; round <= c.max_rounds; ++round) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {c.vertex_capacity, c.edge_capacity, c.max_colors, round};
    }
    for (auto n = c.vertex_capacity; !island_cache_; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        reductions_.emplace_back();
        const auto label = prefix + "-reduction-" + std::to_string(reductions_.size() - 1);
        ok = reductions_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    for (unsigned mode : {1u, 2u}) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {mode, 0, 0, 0};
    }
    ok = parameters_.setup(static_cast<std::uint32_t>(parameters.size()), (prefix + "-parameters").c_str(),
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
        parameter_views_.push_back(sg_make_view(&v));
        if (sg_query_view_state(parameter_views_.back()) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void ConstraintSchedule::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    reductions_.clear();
    for (auto *s : {&arcs_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_, &cached_vertices_, &cached_edges_, &cached_adjacency_, &cache_state_, &cache_probe_})
        s->shutdown();
    sorter_.shutdown();
    sorted_buffer_ = {};
    island_cache_ = false;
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
}
bool ConstraintSchedule::owns(sg_buffer b) const {
    if (sorted_buffer_.id == b.id)
        return true;
    for (auto *s : {&arcs_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_, &cached_vertices_, &cached_edges_, &cached_adjacency_, &cache_state_, &cache_probe_})
        if (s->buffer().id == b.id)
            return true;
    for (const auto &s : reductions_)
        if (s.buffer().id == b.id)
            return true;
    return false;
}
void ConstraintSchedule::dispatch(unsigned k, std::initializer_list<sg_view> views, int slot,
                                  std::uint32_t count) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (slot >= 0)
        b.views[7] = parameter_views_[slot];
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
ScheduleResult ConstraintSchedule::build(const Storage &vertices, const Storage &edges,
                                         const Storage &metadata) {
    return build_impl(vertices, edges, metadata, true);
}
ScheduleResult ConstraintSchedule::build_adjacency(const Storage &vertices, const Storage &edges,
                                                   const Storage &metadata) {
    return build_impl(vertices, edges, metadata, false);
}
ScheduleResult ConstraintSchedule::build_impl(const Storage &vertices, const Storage &edges,
                                              const Storage &metadata, bool color) {
    if (!config_.vertex_capacity || vertices.count() != config_.vertex_capacity ||
        edges.count() != config_.edge_capacity || metadata.count() != 1)
        throw std::invalid_argument("Invalid constraint schedule allocations");
    const Storage *inputs[] = {&vertices, &edges, &metadata};
    for (unsigned i = 0; i < 3; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("Constraint schedule input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Constraint schedule inputs must not alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    const unsigned cache_mode = parameter_views_.size() - (color ? 2 : 1);
    if (island_cache_) {
        dispatch(13, {vertices.view(), edges.view(), metadata.view(), cached_vertices_.view(),
                      cached_edges_.view(), cache_state_.view(), cache_probe_.view()}, cache_mode, 1);
        const unsigned row_groups = groups(config_.vertex_capacity);
        dispatch(14, {cache_state_.view(), cache_probe_.view(), edges.view(), ranges_.view(),
                      cached_adjacency_.view(), arcs_.view()}, -1, row_groups);
        dispatch(15, {cache_state_.view(), cache_probe_.view(), arcs_.view(), ranges_.view(),
                      cached_adjacency_.view()}, -1, row_groups);
        dispatch(16, {cache_state_.view(), cache_probe_.view(), ranges_.view(), cached_adjacency_.view(),
                      colors_[1].view(), metadata.view(), diagnostics_.view()}, 0, 1);
        end_compute_pass();
        return {colors_[1], cached_adjacency_, ranges_};
    }
    dispatch(9, {metadata.view(), cache_state_.view(), cache_probe_.view()}, cache_mode, 1);
    if (config_.cache_topology) {
        dispatch(10, {vertices.view(), edges.view(), metadata.view(), cached_vertices_.view(), cached_edges_.view(),
                      cache_probe_.view()}, 0, groups(std::max(config_.vertex_capacity, config_.edge_capacity)));
    }
    dispatch(0, {metadata.view(), control_.view(), sort_meta_.view(), cache_probe_.view()}, 0, 1);
    dispatch(1,
             {vertices.view(), edges.view(), control_.view(), sort_meta_.view(), arcs_.view(), ranges_.view(),
              colors_[0].view()},
             0, groups(std::max(config_.vertex_capacity, config_.edge_capacity)));
    end_compute_pass();
    const auto &adjacency = sorter_.radix_sort(arcs_, sort_meta_, 32);
    // The returned sort output is borrowed workspace too, although its allocation
    // is intentionally private to Primitives. Reject it as future input below.
    sorted_buffer_ = adjacency.buffer();
    begin_compute_pass(&p);
    dispatch(2, {adjacency.view(), sort_meta_.view(), ranges_.view()}, 0, groups(config_.edge_capacity * 2));
    if (!color) {
        dispatch(7, {sort_meta_.view(), metadata.view(), control_.view(), diagnostics_.view()}, -1, 1);
        if (config_.cache_topology) {
            dispatch(11, {vertices.view(), edges.view(), metadata.view(), control_.view(), cached_vertices_.view(), cached_edges_.view(), cache_state_.view()}, cache_mode, groups(std::max(config_.vertex_capacity, config_.edge_capacity)));
            dispatch(12, {adjacency.view(), control_.view(), cached_adjacency_.view(), metadata.view()}, -1, groups(config_.edge_capacity * 2));
        }
        end_compute_pass();
        return {colors_[0], config_.cache_topology ? cached_adjacency_ : adjacency, ranges_};
    }
    unsigned current = 0;
    if (config_.vertex_capacity <= 512) {
        dispatch(8,
                 {colors_[0].view(), colors_[1].view(), ranges_.view(), adjacency.view(), sort_meta_.view()},
                 config_.max_rounds, 1);
        current = 1;
    } else
        for (unsigned round = 1; round <= config_.max_rounds; ++round) {
            dispatch(3,
                     {colors_[current].view(), colors_[1 - current].view(), ranges_.view(), adjacency.view(),
                      sort_meta_.view()},
                     round, groups(config_.vertex_capacity));
            current = 1 - current;
        }
    dispatch(4, {colors_[current].view(), sort_meta_.view(), summary_.view()}, -1,
             groups(config_.vertex_capacity));
    const Storage *source = &summary_;
    for (unsigned i = 0; i < reductions_.size(); ++i) {
        dispatch(5, {source->view(), reductions_[i].view()}, config_.max_rounds + 1 + i,
                 reductions_[i].count());
        source = &reductions_[i];
    }
    dispatch(6, {source->view(), metadata.view(), control_.view(), diagnostics_.view()}, -1, 1);
    if (config_.cache_topology) {
        dispatch(11, {vertices.view(), edges.view(), metadata.view(), control_.view(), cached_vertices_.view(), cached_edges_.view(), cache_state_.view()}, cache_mode, groups(std::max(config_.vertex_capacity, config_.edge_capacity)));
        dispatch(12, {adjacency.view(), control_.view(), cached_adjacency_.view(), metadata.view()}, -1, groups(config_.edge_capacity * 2));
    }
    end_compute_pass();
    return {colors_[current], config_.cache_topology ? cached_adjacency_ : adjacency, ranges_};
}
std::uint64_t ConstraintSchedule::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&arcs_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_, &cached_vertices_, &cached_edges_, &cached_adjacency_, &cache_state_, &cache_probe_})
        n += s->count();
    for (const auto &s : reductions_)
        n += s.count();
    return n * sizeof(Record) + sorter_.resident_bytes();
}
} // namespace fidgets::physics::compute
