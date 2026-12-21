#include "dem_contacts.hpp"
#include "../../../shaders/dem_contacts.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool DemContacts::setup(unsigned capacity) {
    shutdown();
    if (!capacity || capacity > 262144)
        throw std::invalid_argument("Invalid DEM contact capacity");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {dem_prepare_shader_desc(backend), dem_evaluate_shader_desc(backend),
                                     dem_commit_shader_desc(backend)};
    for (unsigned i = 0; i < 3; ++i) {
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
    if (!control_.setup(2, "physics-state-dem-control") ||
        !forces_.setup(capacity, "physics-state-dem-forces") ||
        !history_.setup(2 * capacity, "physics-state-dem-trial-history") ||
        !diagnostics_.setup(capacity, "physics-state-dem-diagnostics")) {
        shutdown();
        return false;
    }
    capacity_ = capacity;
    return true;
}
void DemContacts::shutdown() {
    for (auto *s : {&control_, &forces_, &history_, &diagnostics_})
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
    capacity_ = 0;
    evaluated_history_ = evaluated_metadata_ = {};
}
void DemContacts::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned count) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void DemContacts::evaluate(const DemContactInput &in) {
    const Storage *inputs[] = {&in.kinematics, &in.materials, &in.history, &in.settings, &in.metadata};
    const unsigned counts[] = {2 * capacity_, 2 * capacity_, 2 * capacity_, 1, 1};
    for (unsigned i = 0; i < 5; ++i) {
        if (!capacity_ || inputs[i]->count() != counts[i])
            throw std::invalid_argument("DEM input allocation mismatch");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("DEM inputs alias");
        for (auto *workspace : {&control_, &forces_, &history_, &diagnostics_})
            if (inputs[i]->buffer().id == workspace->buffer().id)
                throw std::invalid_argument("DEM input aliases workspace");
    }
    evaluated_history_ = in.history.buffer();
    evaluated_metadata_ = in.metadata.buffer();
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {in.metadata.view(), in.settings.view(), control_.view(), forces_.view()}, 1);
    dispatch(1,
             {in.kinematics.view(), in.materials.view(), in.history.view(), control_.view(),
              in.metadata.view(), forces_.view(), history_.view(), diagnostics_.view()},
             groups(capacity_));
    end_compute_pass();
}
void DemContacts::commit(const Storage &history, const Storage &metadata) {
    if (history.buffer().id != evaluated_history_.id || metadata.buffer().id != evaluated_metadata_.id)
        throw std::invalid_argument("DEM commit must use the evaluated history and merged acceptance gate");
    if (!capacity_ || history.count() != 2 * capacity_ || metadata.count() != 1 ||
        history.buffer().id == metadata.buffer().id)
        throw std::invalid_argument("DEM commit allocations");
    for (auto *input : {&history, &metadata})
        for (auto *workspace : {&control_, &forces_, &history_, &diagnostics_})
            if (input->buffer().id == workspace->buffer().id)
                throw std::invalid_argument("DEM commit aliases workspace");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(2, {history_.view(), metadata.view(), history.view()}, groups(2 * capacity_));
    end_compute_pass();
}
std::uint64_t DemContacts::resident_bytes() const {
    return sizeof(Record) *
           (std::uint64_t(control_.count()) + forces_.count() + history_.count() + diagnostics_.count());
}
} // namespace fidgets::physics::compute
