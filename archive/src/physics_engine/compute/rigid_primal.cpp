#include "rigid_primal.hpp"
#include "../../../shaders/rigid_primal.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(PrimalRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool RigidPrimal::setup(std::uint32_t capacity) {
    shutdown();
    if (!capacity || capacity > max_capacity || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {rigid_propose_shader_desc(backend), rigid_reduce_shader_desc(backend),
                                     rigid_publish_shader_desc(backend), rigid_commit_shader_desc(backend),
                                     rigid_small_shader_desc(backend)};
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
    bool ok = proposed_.setup(2 * capacity, "physics-state-rigid-proposed");
    ok = diagnostics_.setup(capacity, "physics-state-rigid-diagnostics") && ok;
    std::vector<Record> parameters;
    for (auto n = capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        errors_.emplace_back();
        const auto label = "physics-state-rigid-errors-" + std::to_string(errors_.size() - 1);
        ok = errors_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<std::uint32_t>(parameters.size()), "physics-state-rigid-parameters",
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
    capacity_ = capacity;
    return true;
}
void RigidPrimal::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    errors_.clear();
    proposed_.shutdown();
    diagnostics_.shutdown();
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
    capacity_ = 0;
}
bool RigidPrimal::owns(sg_buffer buffer) const {
    for (const auto *s : {&proposed_, &diagnostics_, &parameters_})
        if (s->buffer().id == buffer.id)
            return true;
    for (const auto &s : errors_)
        if (s.buffer().id == buffer.id)
            return true;
    return false;
}
void RigidPrimal::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                           std::uint32_t count, ColorDispatch work) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (parameters >= 0)
        b.views[7] = parameter_views_[parameters];
    sg_apply_bindings(&b);
    work.run(count);
}
void RigidPrimal::solve(const Storage &current, const Storage &target, const Storage &properties,
                        const Storage &forces, const Storage &step, const Storage &metadata, ColorDispatch work) {
    if (!capacity_ || current.count() != 2 * capacity_ || target.count() != 2 * capacity_ ||
        properties.count() != capacity_ || forces.count() != 7 * capacity_ || step.count() != 1 ||
        metadata.count() != 1)
        throw std::invalid_argument("Invalid rigid primal allocations");
    const Storage *inputs[] = {&current, &target, &properties, &forces, &step, &metadata};
    for (unsigned i = 0; i < 6; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("Rigid primal input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Rigid primal inputs must not alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    const auto step_view = work.guarded_step.id ? work.guarded_step : step.view();
    if (capacity_ <= 256 && !work.guarded_step.id) {
        dispatch(4,
                 {current.view(), target.view(), properties.view(), forces.view(), step.view(),
                  metadata.view(), proposed_.view(), diagnostics_.view()},
                 -1, 1, work);
        end_compute_pass();
        return;
    }
    dispatch(0,
             {current.view(), target.view(), properties.view(), forces.view(), step_view, metadata.view(),
              proposed_.view(), diagnostics_.view()},
             -1, groups(capacity_), work);
    const Storage *source = &diagnostics_;
    for (unsigned i = 0; diagnostics_.count() > 4096 && i < errors_.size(); ++i) {
        dispatch(1, {source->view(), errors_[i].view()}, i, errors_[i].count(), work);
        source = &errors_[i];
    }
    dispatch(2, {source->view(), metadata.view()}, -1, 1, work);
    dispatch(3, {proposed_.view(), current.view(), metadata.view(), step_view}, -1, groups(capacity_), work);
    end_compute_pass();
}
std::uint64_t RigidPrimal::resident_bytes() const {
    std::uint64_t n = proposed_.count() + diagnostics_.count() + parameters_.count();
    for (const auto &s : errors_)
        n += s.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
