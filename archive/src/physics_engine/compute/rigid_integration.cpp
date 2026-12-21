#include "rigid_integration.hpp"
#include "../../../shaders/rigid_integration.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(IntegrationRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool RigidIntegration::setup(std::uint32_t capacity) {
    shutdown();
    if (!capacity || capacity > max_capacity || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        integration_predict_shader_desc(backend), integration_finish_shader_desc(backend),
        integration_reduce_shader_desc(backend), integration_gate_shader_desc(backend),
        integration_commit_shader_desc(backend)};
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
    bool ok = working_.setup(2 * capacity, "physics-state-integration-working");
    ok = target_.setup(2 * capacity, "physics-state-integration-target") && ok;
    ok = proposed_velocity_.setup(3 * capacity, "physics-state-integration-proposed-velocity") && ok;
    ok = diagnostics_.setup(capacity + 1, "physics-state-integration-diagnostics") && ok;
    std::vector<Record> parameters;
    for (auto n = capacity;; n = groups(n)) {
        parameters.resize(parameters.size() + 16);
        parameters[parameters.size() - 16] = {n, 0, 0, 0};
        errors_.emplace_back();
        const auto label = "physics-state-integration-errors-" + std::to_string(errors_.size() - 1);
        ok = errors_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<std::uint32_t>(parameters.size()),
                           "physics-state-integration-parameters", parameters.data()) &&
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
void RigidIntegration::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    errors_.clear();
    working_.shutdown();
    target_.shutdown();
    proposed_velocity_.shutdown();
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
    prepared_ = {};
    velocity_ready_ = false;
}
void RigidIntegration::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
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
void RigidIntegration::validate(const Storage &current, const Storage &velocity, const Storage &properties,
                                const Storage &settings, const Storage &metadata) const {
    if (!capacity_ || current.count() != 2 * capacity_ || velocity.count() != 3 * capacity_ ||
        properties.count() != capacity_ || settings.count() != 2 || metadata.count() != 1)
        throw std::invalid_argument("Invalid rigid integration allocations");
    const Storage *inputs[] = {&current, &velocity, &properties, &settings, &metadata};
    for (unsigned i = 0; i < 5; ++i) {
        for (auto *s : {&working_, &target_, &proposed_velocity_, &diagnostics_, &parameters_})
            if (s->buffer().id == inputs[i]->buffer().id)
                throw std::invalid_argument("Rigid integration input aliases workspace");
        for (const auto &s : errors_)
            if (s.buffer().id == inputs[i]->buffer().id)
                throw std::invalid_argument("Rigid integration input aliases error workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Rigid integration inputs must not alias");
    }
}
void RigidIntegration::gate(const Storage &metadata, bool reduce) {
    if (reduce) {
        const Storage *source = &diagnostics_;
        for (unsigned i = 0; i < errors_.size(); ++i) {
            dispatch(2, {source->view(), errors_[i].view()}, i, errors_[i].count());
            source = &errors_[i];
        }
    }
    dispatch(3, {errors_.back().view(), metadata.view(), diagnostics_.view()}, -1, 1);
}
void RigidIntegration::begin(const Storage &current, const Storage &velocity, const Storage &properties,
                             const Storage &settings, const Storage &metadata) {
    validate(current, velocity, properties, settings, metadata);
    if (prepared_[0])
        throw std::logic_error("Rigid integration step already prepared");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0,
             {current.view(), velocity.view(), properties.view(), settings.view(), metadata.view(),
              working_.view(), target_.view(), diagnostics_.view()},
             -1, groups(capacity_));
    gate(metadata, true);
    end_compute_pass();
    prepared_ = {current.buffer().id, velocity.buffer().id, properties.buffer().id, settings.buffer().id,
                 metadata.buffer().id};
}
void RigidIntegration::finish(const Storage &current, const Storage &velocity, const Storage &properties,
                              const Storage &settings, const Storage &metadata) {
    prepare_finish(current, velocity, properties, settings, metadata);
    commit(current, velocity, properties, settings, metadata);
}
void RigidIntegration::prepare_finish(const Storage &current, const Storage &velocity,
                                      const Storage &properties, const Storage &settings,
                                      const Storage &metadata) {
    validate(current, velocity, properties, settings, metadata);
    const std::array<std::uint32_t, 5> ids{current.buffer().id, velocity.buffer().id, properties.buffer().id,
                                           settings.buffer().id, metadata.buffer().id};
    if (prepared_ != ids || velocity_ready_)
        throw std::logic_error("Rigid integration finish requires matching begin");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(metadata, false); // Import failures from intervening primal/coupling stages.
    dispatch(1,
             {current.view(), working_.view(), target_.view(), velocity.view(), properties.view(),
              settings.view(), proposed_velocity_.view(), diagnostics_.view()},
             -1, groups(capacity_));
    gate(metadata, true);
    end_compute_pass();
    velocity_ready_ = true;
}
void RigidIntegration::commit(const Storage &current, const Storage &velocity, const Storage &properties,
                              const Storage &settings, const Storage &metadata) {
    validate(current, velocity, properties, settings, metadata);
    const std::array<std::uint32_t, 5> ids{current.buffer().id, velocity.buffer().id, properties.buffer().id,
                                           settings.buffer().id, metadata.buffer().id};
    if (prepared_ != ids || !velocity_ready_)
        throw std::logic_error("Rigid integration commit requires prepared velocities");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(metadata, false);
    dispatch(4,
             {current.view(), working_.view(), velocity.view(), proposed_velocity_.view(), metadata.view()},
             -1, groups(capacity_));
    end_compute_pass();
    prepared_ = {};
    velocity_ready_ = false;
}
std::uint64_t RigidIntegration::resident_bytes() const {
    std::uint64_t n = working_.count() + target_.count() + proposed_velocity_.count() + diagnostics_.count() +
                      parameters_.count();
    for (const auto &s : errors_)
        n += s.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
