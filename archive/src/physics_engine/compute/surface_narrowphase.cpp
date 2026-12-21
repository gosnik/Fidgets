#include "surface_narrowphase.hpp"
#include "../../../shaders/surface_narrowphase.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(SurfaceNarrowRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool SurfaceNarrowphase::setup(SurfaceNarrowphaseConfig config) {
    shutdown();
    if (!config.proxy_capacity || config.proxy_capacity > Primitives::max_capacity / 2 ||
        !config.sample_capacity || config.sample_capacity > Primitives::max_capacity / 2 ||
        !config.pair_capacity || config.pair_capacity > Primitives::max_capacity ||
        !config.contact_capacity || config.contact_capacity > Primitives::max_capacity / 6 ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_narrow_prepare_shader_desc(backend), surface_narrow_count_shader_desc(backend),
        surface_narrow_reduce_shader_desc(backend),  surface_narrow_fold_shader_desc(backend),
        surface_narrow_finish_shader_desc(backend),  surface_narrow_scatter_shader_desc(backend),
        surface_narrow_publish_shader_desc(backend), surface_narrow_offsets_shader_desc(backend)};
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
    bool ok = worklists_.setup(config.pair_capacity, "physics-state-surface-narrow-worklists");
    ok = counts_.setup(config.pair_capacity, "physics-state-surface-narrow-counts") && ok;
    ok = control_.setup(1, "physics-state-surface-narrow-control") && ok;
    ok = contacts_.setup(config.contact_capacity * 6, "physics-state-surface-narrow-contacts") && ok;
    ok = diagnostics_.setup(1, "physics-state-surface-narrow-diagnostics") && ok;
    std::vector<Record> parameters(16);
    parameters[0] = {config.proxy_capacity, config.sample_capacity, config.pair_capacity,
                     config.contact_capacity};
    for (auto n = config.pair_capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        errors_.emplace_back();
        auto label = "physics-state-surface-narrow-errors-" + std::to_string(errors_.size() - 1);
        ok = errors_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<std::uint32_t>(parameters.size()),
                           "physics-state-surface-narrow-parameters", parameters.data()) &&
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
    config_ = config;
    return true;
}
void SurfaceNarrowphase::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    errors_.clear();
    worklists_.shutdown();
    for (auto *s : {&counts_, &control_, &contacts_, &diagnostics_, &parameters_})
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
}
bool SurfaceNarrowphase::owns(sg_buffer buffer) const {
    for (const auto *s : {&counts_, &control_, &contacts_, &diagnostics_, &parameters_})
        if (s->buffer().id == buffer.id)
            return true;
    for (const auto &s : errors_)
        if (s.buffer().id == buffer.id)
            return true;
    return false;
}
void SurfaceNarrowphase::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                                  std::uint32_t count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (parameters >= 0)
        b.views[7] = parameter_views_[parameters];
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
const Storage &SurfaceNarrowphase::build(const Storage &proxies, const Storage &geometry,
                                         const Storage &current, const Storage &pairs,
                                         const Storage &metadata) {
    if (!config_.pair_capacity || proxies.count() < config_.proxy_capacity ||
        geometry.count() < config_.proxy_capacity || current.count() < 2 * config_.sample_capacity ||
        pairs.count() < config_.pair_capacity || metadata.count() != 1)
        throw std::invalid_argument("Invalid narrowphase allocations");
    const Storage *inputs[] = {&proxies, &geometry, &current, &pairs, &metadata};
    for (unsigned i = 0; i < 5; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("SurfaceNarrowphase input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("SurfaceNarrowphase inputs must not alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {metadata.view(), control_.view(), diagnostics_.view()}, 0, 1);
    dispatch(1,
             {proxies.view(), geometry.view(), current.view(), pairs.view(), metadata.view(), counts_.view()},
             0, groups(config_.pair_capacity));
    const Storage *source = &counts_;
    for (unsigned i = 0; i < errors_.size(); ++i) {
        dispatch(2, {source->view(), errors_[i].view()}, i + 1, errors_[i].count());
        source = &errors_[i];
    }
    dispatch(3, {source->view(), control_.view()}, -1, 1);
    end_compute_pass();
    const auto &offsets = worklists_.exclusive_scan(counts_, control_);
    begin_compute_pass(&p);
    dispatch(4, {metadata.view(), control_.view(), diagnostics_.view()}, 0, 1);
    dispatch(7, {offsets.view(), counts_.view()}, 0, groups(config_.pair_capacity));
    dispatch(5,
             {proxies.view(), geometry.view(), current.view(), pairs.view(), metadata.view(), counts_.view(),
              contacts_.view()},
             0, groups(config_.pair_capacity));
    source = &counts_;
    for (unsigned i = 0; i < errors_.size(); ++i) {
        dispatch(2, {source->view(), errors_[i].view()}, i + 1, errors_[i].count());
        source = &errors_[i];
    }
    dispatch(6, {metadata.view(), control_.view(), source->view(), diagnostics_.view()}, -1, 1);
    end_compute_pass();
    return contacts_;
}
std::uint64_t SurfaceNarrowphase::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s : {&counts_, &control_, &contacts_, &diagnostics_, &parameters_})
        n += s->count();
    for (const auto &s : errors_)
        n += s.count();
    return n * sizeof(Record) + worklists_.resident_bytes();
}
} // namespace fidgets::physics::compute
