#include "surface_kinematics.hpp"
#include "../../../shaders/surface_kinematics.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool SurfaceKinematics::setup(unsigned samples, unsigned contacts) {
    shutdown();
    if (!samples || samples > Primitives::max_capacity / 2 || !contacts ||
        contacts > Primitives::max_capacity / 6)
        throw std::invalid_argument("Surface kinematics capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {surface_motion_prepare_shader_desc(backend),
                                     surface_motion_evaluate_shader_desc(backend),
                                     surface_motion_finish_shader_desc(backend)};
    for (unsigned i = 0; i < 3; i++) {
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
    if (!control_.setup(1, "physics-state-surface-motion-control") ||
        !errors_.setup(1, "physics-state-surface-motion-errors") ||
        !output_.setup(2 * contacts, "physics-state-surface-motion-output")) {
        shutdown();
        return false;
    }
    samples_ = samples;
    contacts_ = contacts;
    return true;
}
void SurfaceKinematics::shutdown() {
    for (auto *s : {&control_, &errors_, &output_})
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
    samples_ = contacts_ = 0;
}
void SurfaceKinematics::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
const Storage &SurfaceKinematics::evaluate(const Storage &contacts, const Storage &current,
                                           const Storage &motion, const Storage &metadata) {
    const Storage *inputs[] = {&contacts, &current, &motion, &metadata};
    const unsigned sizes[] = {6 * contacts_, 2 * samples_, samples_, 1};
    for (unsigned i = 0; i < 4; i++) {
        if (!samples_ || inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Surface kinematics allocation");
        for (unsigned j = 0; j < i; j++)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface kinematics input alias");
        for (auto *s : {&control_, &errors_, &output_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface kinematics workspace alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0, {metadata.view(), control_.view(), errors_.view(), contacts.view(), current.view()}, 1);
    dispatch(
        1, {contacts.view(), current.view(), motion.view(), control_.view(), errors_.view(), output_.view()},
        (contacts_ + 127) / 128);
    dispatch(2, {metadata.view(), control_.view(), errors_.view()}, 1);
    end_compute_pass();
    return output_;
}
std::uint64_t SurfaceKinematics::resident_bytes() const {
    return 16ull * (control_.count() + errors_.count() + output_.count());
}
} // namespace fidgets::physics::compute
