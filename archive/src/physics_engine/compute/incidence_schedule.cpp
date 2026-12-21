#include "incidence_schedule.hpp"
#include "../../../shaders/incidence_schedule.glsl.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(IncidenceRecord_t));
static_assert(sizeof(Record) == sizeof(IncidenceAtomic_t));
static_assert(offsetof(IncidenceAtomic_t, flags) == 8);
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool IncidenceSchedule::setup(IncidenceScheduleConfig c, const char *label_prefix) {
    const std::string prefix = label_prefix ? label_prefix : "physics-state-incidence";
    shutdown();
    if (!c.node_capacity || c.node_capacity > max_nodes || !c.constraint_capacity ||
        c.constraint_capacity > max_constraints || !c.max_colors || c.max_colors > 256 || !c.max_rounds ||
        c.max_rounds > 256 || !c.max_visits || c.max_visits > 4 * Primitives::max_capacity ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        incidence_prepare_shader_desc(backend),  incidence_initialize_shader_desc(backend),
        incidence_ranges_shader_desc(backend),   incidence_color_shader_desc(backend),
        incidence_finalize_shader_desc(backend), incidence_reduce_shader_desc(backend),
        incidence_publish_shader_desc(backend)};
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
    bool ok = sorter_.setup(c.constraint_capacity * 4, (prefix + "-sort").c_str());
    ok = incidence_.setup(c.constraint_capacity * 4, (prefix + "-arcs").c_str()) && ok;
    ok = ranges_.setup(c.node_capacity * 2, (prefix + "-ranges").c_str()) && ok;
    ok = colors_[0].setup(c.constraint_capacity, (prefix + "-colors-0").c_str()) && ok;
    ok = colors_[1].setup(c.constraint_capacity, (prefix + "-colors-1").c_str()) && ok;
    ok = summary_.setup(c.constraint_capacity, (prefix + "-summary").c_str()) && ok;
    ok = control_.setup(1, (prefix + "-control").c_str()) && ok;
    ok = sort_meta_.setup(1, (prefix + "-sort-meta").c_str()) && ok;
    ok = diagnostics_.setup(1, (prefix + "-diagnostics").c_str()) && ok;
    std::vector<Record> parameters;
    for (unsigned round = 0; round <= c.max_rounds; ++round) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {c.node_capacity, c.constraint_capacity, c.max_colors, round};
        parameters[parameters.size() - 15] = {c.max_visits, 0, 0, 0};
    }
    for (auto n = c.constraint_capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        reductions_.emplace_back();
        const auto label = prefix + "-reduction-" + std::to_string(reductions_.size() - 1);
        ok = reductions_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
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
void IncidenceSchedule::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    reductions_.clear();
    for (auto *s : {&incidence_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_})
        s->shutdown();
    sorter_.shutdown();
    sorted_buffer_ = {};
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
bool IncidenceSchedule::owns(sg_buffer b) const {
    if (sorted_buffer_.id == b.id)
        return true;
    for (auto *s : {&incidence_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_})
        if (s->buffer().id == b.id)
            return true;
    for (const auto &s : reductions_)
        if (s.buffer().id == b.id)
            return true;
    return false;
}
void IncidenceSchedule::dispatch(unsigned k, std::initializer_list<sg_view> views, int slot,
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
IncidenceScheduleResult IncidenceSchedule::build(const Storage &nodes, const Storage &topology,
                                                 const Storage &metadata) {
    if (!config_.node_capacity || nodes.count() != config_.node_capacity ||
        topology.count() != config_.constraint_capacity || metadata.count() != 1)
        throw std::invalid_argument("Invalid incidence schedule allocations");
    const Storage *inputs[] = {&nodes, &topology, &metadata};
    for (unsigned i = 0; i < 3; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("Incidence schedule input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Incidence schedule inputs must not alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {metadata.view(), control_.view(), sort_meta_.view()}, 0, 1);
    dispatch(1,
             {nodes.view(), topology.view(), control_.view(), sort_meta_.view(), incidence_.view(),
              ranges_.view(), colors_[0].view()},
             0, groups(std::max(config_.node_capacity, config_.constraint_capacity)));
    end_compute_pass();
    const auto &incidence = sorter_.radix_sort(incidence_, sort_meta_, 32);
    // The returned sort output is borrowed workspace too, although its allocation
    // is intentionally private to Primitives. Reject it as future input below.
    sorted_buffer_ = incidence.buffer();
    begin_compute_pass(&p);
    dispatch(2, {incidence.view(), sort_meta_.view(), ranges_.view()}, 0,
             groups(config_.constraint_capacity * 4));
    unsigned current = 0;
    for (unsigned round = 1; round <= config_.max_rounds; ++round) {
        dispatch(3,
                 {colors_[current].view(), colors_[1 - current].view(), ranges_.view(), incidence.view(),
                  sort_meta_.view(), topology.view()},
                 round, groups(config_.constraint_capacity));
        current = 1 - current;
    }
    dispatch(4, {colors_[current].view(), sort_meta_.view(), summary_.view()}, -1,
             groups(config_.constraint_capacity));
    const Storage *source = &summary_;
    for (unsigned i = 0; i < reductions_.size(); ++i) {
        dispatch(5, {source->view(), reductions_[i].view()}, config_.max_rounds + 1 + i,
                 reductions_[i].count());
        source = &reductions_[i];
    }
    dispatch(6, {source->view(), metadata.view(), control_.view(), diagnostics_.view()}, -1, 1);
    end_compute_pass();
    return {colors_[current], incidence, ranges_};
}
std::uint64_t IncidenceSchedule::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&incidence_, &ranges_, &colors_[0], &colors_[1], &summary_, &control_, &sort_meta_,
                    &diagnostics_, &parameters_})
        n += s->count();
    for (const auto &s : reductions_)
        n += s.count();
    return n * sizeof(Record) + sorter_.resident_bytes();
}
} // namespace fidgets::physics::compute
