#include "bounds.hpp"
#include "../../../shaders/collider_bounds.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(ColliderRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool ColliderBounds::setup(BoundsConfig config) {
    shutdown();
    if (!config.proxy_capacity || config.proxy_capacity > Primitives::max_capacity / 2 ||
        !config.sample_capacity || config.sample_capacity > Primitives::max_capacity / 2 ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {collider_generate_shader_desc(backend),
                                     collider_reduce_shader_desc(backend),
                                     collider_publish_shader_desc(backend)};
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
    bool ok = minimum_.setup(config.proxy_capacity, "physics-state-collider-minimum");
    ok = maximum_.setup(config.proxy_capacity, "physics-state-collider-maximum") && ok;
    std::vector<Record> parameters(16);
    parameters[0] = {config.proxy_capacity, config.sample_capacity, 0, 0};
    for (auto n = config.proxy_capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        errors_.emplace_back();
        const auto label = "physics-state-collider-errors-" + std::to_string(errors_.size() - 1);
        ok = errors_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<std::uint32_t>(parameters.size()), "physics-state-collider-parameters",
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
    config_ = config;
    return true;
}
void ColliderBounds::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    errors_.clear();
    minimum_.shutdown();
    maximum_.shutdown();
    parameters_.shutdown();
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
bool ColliderBounds::owns(sg_buffer buffer) const {
    for (const auto *s : {&minimum_, &maximum_, &parameters_})
        if (s->buffer().id == buffer.id)
            return true;
    for (const auto &s : errors_)
        if (s.buffer().id == buffer.id)
            return true;
    return false;
}
void ColliderBounds::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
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
BoundsResult ColliderBounds::build(const Storage &proxies, const Storage &geometry, const Storage &current,
                                   const Storage &previous, const Storage &metadata) {
    if (!config_.proxy_capacity || proxies.count() < config_.proxy_capacity ||
        geometry.count() < config_.proxy_capacity || current.count() < 2 * config_.sample_capacity ||
        previous.count() < 2 * config_.sample_capacity || metadata.count() != 1)
        throw std::invalid_argument("Invalid collider bounds allocations");
    const Storage *inputs[] = {&proxies, &geometry, &current, &previous, &metadata};
    for (unsigned i = 0; i < 5; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("Collider bounds input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Collider bounds inputs must not alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0,
             {proxies.view(), geometry.view(), current.view(), previous.view(), minimum_.view(),
              maximum_.view(), metadata.view()},
             0, groups(config_.proxy_capacity));
    const Storage *source = &minimum_;
    for (unsigned i = 0; i < errors_.size(); ++i) {
        dispatch(1, {source->view(), errors_[i].view()}, i + 1, errors_[i].count());
        source = &errors_[i];
    }
    dispatch(2, {source->view(), metadata.view()}, -1, 1);
    end_compute_pass();
    return {minimum_, maximum_};
}
std::uint64_t ColliderBounds::resident_bytes() const {
    std::uint64_t n = minimum_.count() + maximum_.count() + parameters_.count();
    for (const auto &s : errors_)
        n += s.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
