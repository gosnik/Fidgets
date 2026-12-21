#include "surface_reactions.hpp"
#include "../../../shaders/surface_reactions.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool SurfaceReactions::setup(unsigned samples, unsigned contacts) {
    shutdown();
    if (!samples || samples > Primitives::max_capacity / 2 || !contacts ||
        contacts > Primitives::max_capacity / 6)
        throw std::invalid_argument("Surface reactions capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_reaction_prepare_shader_desc(backend), surface_reaction_evaluate_shader_desc(backend),
        surface_reaction_finish_shader_desc(backend),  surface_reaction_reduce_shader_desc(backend),
        surface_reaction_scatter_shader_desc(backend), surface_reaction_stability_shader_desc(backend)};
    for (unsigned i = 0; i < 6; i++) {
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
    if (!control_.setup(1, "physics-state-surface-reaction-control") ||
        !metadata_.setup(1, "physics-state-surface-reaction-meta") ||
        !keys_.setup(4 * contacts, "physics-state-surface-reaction-keys") ||
        !linear_.setup(4 * contacts, "physics-state-surface-reaction-linear") ||
        !angular_.setup(4 * contacts, "physics-state-surface-reaction-angular") ||
        !reduce_meta_.setup(1, "physics-state-surface-reaction-reduce-meta") ||
        !owner_forces_.setup(samples, "physics-state-surface-reaction-owner-forces") ||
        !owner_torques_.setup(samples, "physics-state-surface-reaction-owner-torques") ||
        !stability_.setup(4 * contacts, "physics-state-surface-reaction-stability") ||
        !owner_stability_.setup(samples, "physics-state-surface-reaction-owner-stability") ||
        !sorter_.setup(4 * contacts, "physics-state-surface-reaction-sort") ||
        !reduction_.setup(4 * contacts)) {
        shutdown();
        return false;
    }
    key_bits_ = 1;
    while ((1u << key_bits_) < samples)
        ++key_bits_;
    samples_ = samples;
    contacts_ = contacts;
    return true;
}
void SurfaceReactions::shutdown() {
    sorter_.shutdown();
    reduction_.shutdown();
    for (auto *s : {&control_, &metadata_, &keys_, &linear_, &angular_, &reduce_meta_, &owner_forces_,
                    &owner_torques_, &stability_, &owner_stability_})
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
void SurfaceReactions::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
void SurfaceReactions::evaluate(const Storage &contacts, const Storage &current, const Storage &forces,
                                const Storage &metadata, const Storage *stability,
                                const Storage *sample_motion) {
    if (bool(stability) != bool(sample_motion))
        throw std::invalid_argument("Surface stability inputs must be paired");
    const Storage *inputs[] = {&contacts, &current, &forces, &metadata, stability, sample_motion};
    const unsigned sizes[] = {6 * contacts_, 2 * samples_, contacts_, 1, contacts_, samples_};
    for (unsigned i = 0; i < (stability ? 6u : 4u); i++) {
        if (!samples_ || inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Surface reactions allocation");
        for (unsigned j = 0; j < i; j++)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface reactions input alias");
        for (auto *s : {&control_, &metadata_, &keys_, &linear_, &angular_, &reduce_meta_, &owner_forces_,
                        &owner_torques_, &stability_, &owner_stability_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface reactions workspace alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0, {metadata.view(), control_.view(), metadata_.view(), contacts.view(), current.view()}, 1);
    dispatch(1,
             {contacts.view(), current.view(), forces.view(), control_.view(), metadata_.view(), keys_.view(),
              linear_.view(), angular_.view()},
             (contacts_ + 127) / 128);
    if (stability)
        dispatch(5,
                 {contacts.view(), stability->view(), sample_motion->view(), control_.view(),
                  metadata_.view(), stability_.view()},
                 (contacts_ + 127) / 128);
    dispatch(3,
             {metadata_.view(), reduce_meta_.view(), owner_forces_.view(), owner_torques_.view(),
              owner_stability_.view()},
             (samples_ + 127) / 128);
    end_compute_pass();
    const auto &sorted = sorter_.radix_sort(keys_, reduce_meta_, key_bits_);
    const Storage *values[] = {&linear_, &angular_, &stability_};
    const Storage *owners[] = {&owner_forces_, &owner_torques_, &owner_stability_};
    for (unsigned channel = 0; channel < (stability ? 3u : 2u); ++channel) {
        auto sums = reduction_.sum(sorted, *values[channel], reduce_meta_);
        begin_compute_pass(&pass);
        dispatch(4,
                 {sums.segments.view(), sums.sums.view(), reduce_meta_.view(), metadata_.view(),
                  owners[channel]->view()},
                 (4 * contacts_ + 127) / 128);
        end_compute_pass();
    }
    begin_compute_pass(&pass);
    dispatch(2, {metadata.view(), control_.view(), metadata_.view(), reduce_meta_.view()}, 1);
    end_compute_pass();
}

std::uint64_t SurfaceReactions::resident_bytes() const {
    return 16ull * (control_.count() + metadata_.count() + keys_.count() + linear_.count() +
                    angular_.count() + reduce_meta_.count() + owner_forces_.count() + owner_torques_.count() +
                    stability_.count() + owner_stability_.count()) +
           sorter_.resident_bytes() + reduction_.resident_bytes();
}
} // namespace fidgets::physics::compute
