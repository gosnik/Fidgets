#include "surface_dem.hpp"
#include "../../../shaders/surface_dem.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool SurfaceDem::setup(unsigned samples, unsigned proxies, unsigned contacts) {
    shutdown();
    if (!proxies || proxies > Primitives::max_capacity / 2 || !samples ||
        samples > Primitives::max_capacity / 2 || !contacts || contacts > Primitives::max_capacity / 6)
        throw std::invalid_argument("Surface DEM capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_dem_prepare_shader_desc(backend), surface_dem_motion_shader_desc(backend),
        surface_dem_material_shader_desc(backend), surface_dem_finish_shader_desc(backend)};
    for (unsigned i = 0; i < 4; i++) {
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
    if (!control_.setup(1, "physics-state-surface-dem-control") ||
        !metadata_.setup(1, "physics-state-surface-dem-meta") ||
        !kinematics_.setup(2 * contacts, "physics-state-surface-dem-kinematics") ||
        !materials_.setup(2 * contacts, "physics-state-surface-dem-materials") ||
        !response_.setup(contacts, "physics-state-surface-dem-response")) {
        shutdown();
        return false;
    }
    proxies_ = proxies;
    samples_ = samples;
    contacts_ = contacts;
    return true;
}
void SurfaceDem::shutdown() {
    for (auto *s : {&control_, &metadata_, &kinematics_, &materials_, &response_})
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
    samples_ = proxies_ = contacts_ = shared_id_ = 0;
}
void SurfaceDem::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
void SurfaceDem::evaluate(const Storage &contacts, const Storage &current, const Storage &grain_motion,
                          const Storage &surface_motion, const Storage &materials, const Storage &metadata) {
    const Storage *inputs[] = {&contacts, &current, &grain_motion, &surface_motion, &materials, &metadata};
    const unsigned sizes[] = {6 * contacts_, 2 * samples_, 2 * samples_, 2 * contacts_, 2 * proxies_, 1};
    for (unsigned i = 0; i < 6; ++i) {
        if (!samples_ || inputs[i]->count() != sizes[i])
            throw std::invalid_argument("Surface DEM allocation");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface DEM input alias");
        for (auto *s : {&control_, &metadata_, &kinematics_, &materials_, &response_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface DEM workspace alias");
    }
    shared_id_ = metadata.buffer().id;
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0,
             {metadata.view(), control_.view(), metadata_.view(), contacts.view(), current.view(),
              materials.view()},
             1);
    dispatch(1,
             {contacts.view(), current.view(), grain_motion.view(), surface_motion.view(), control_.view(),
              metadata_.view(), kinematics_.view(), response_.view()},
             (contacts_ + 127) / 128);
    dispatch(2,
             {contacts.view(), materials.view(), control_.view(), metadata_.view(), materials_.view(),
              response_.view()},
             (contacts_ + 127) / 128);
    end_compute_pass();
    merge_errors(metadata);
}
void SurfaceDem::merge_errors(const Storage &metadata) {
    if (!shared_id_ || metadata.buffer().id != shared_id_ || metadata.count() != 1)
        throw std::invalid_argument("Surface DEM merge requires evaluated shared metadata");
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(3, {metadata.view(), control_.view(), metadata_.view()}, 1);
    end_compute_pass();
}

std::uint64_t SurfaceDem::resident_bytes() const {
    return 16ull * (control_.count() + metadata_.count() + kinematics_.count() + materials_.count() +
                    response_.count());
}
} // namespace fidgets::physics::compute
