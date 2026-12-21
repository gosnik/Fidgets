#include "surface_contact_keys.hpp"
#include "../../../shaders/surface_contact_keys.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool SurfaceContactKeys::setup(unsigned samples, unsigned proxies, unsigned contacts) {
    shutdown();
    if (!proxies || proxies > Primitives::max_capacity || !samples ||
        samples > Primitives::max_capacity / 2 || !contacts || contacts > Primitives::max_capacity / 6)
        throw std::invalid_argument("Surface contact keys capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {surface_key_prepare_shader_desc(backend),
                                     surface_key_evaluate_shader_desc(backend),
                                     surface_key_finish_shader_desc(backend)};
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
    if (!control_.setup(1, "physics-state-surface-key-control") ||
        !metadata_.setup(1, "physics-state-surface-key-meta") ||
        !keys_.setup(3 * contacts, "physics-state-surface-key-output")) {
        shutdown();
        return false;
    }
    proxies_ = proxies;
    samples_ = samples;
    contacts_ = contacts;
    return true;
}
void SurfaceContactKeys::shutdown() {
    for (auto *s : {&control_, &metadata_, &keys_})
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
    samples_ = proxies_ = contacts_ = 0;
}
void SurfaceContactKeys::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
const Storage &SurfaceContactKeys::evaluate(const Storage &contacts, const Storage &current,
                                            const Storage &identities, const Storage &nodes,
                                            const Storage &metadata) {
    const Storage *inputs[] = {&contacts, &current, &identities, &nodes, &metadata};
    const unsigned sizes[] = {6 * contacts_, 2 * samples_, proxies_, samples_, 1};
    for (unsigned i = 0; i < 5; ++i) {
        if (!samples_ || inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Surface keys allocation");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface keys input alias");
        for (auto *s : {&control_, &metadata_, &keys_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface keys workspace alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0,
             {metadata.view(), control_.view(), metadata_.view(), contacts.view(), current.view(),
              identities.view()},
             1);
    dispatch(1,
             {contacts.view(), current.view(), identities.view(), nodes.view(), control_.view(),
              metadata_.view(), keys_.view()},
             (contacts_ + 127) / 128);
    dispatch(2, {metadata.view(), control_.view(), metadata_.view()}, 1);
    end_compute_pass();
    return keys_;
}
std::uint64_t SurfaceContactKeys::resident_bytes() const {
    return 16ull * (control_.count() + metadata_.count() + keys_.count());
}
} // namespace fidgets::physics::compute
