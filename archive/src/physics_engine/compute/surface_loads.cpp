#include "surface_loads.hpp"
#include "../../../shaders/surface_loads.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
bool SurfaceLoads::setup(unsigned samples, const std::vector<unsigned> &grain_samples,
                         const std::vector<unsigned> &elastic_samples) {
    shutdown();
    if (!samples || samples > Primitives::max_capacity / 2 ||
        grain_samples.size() > Primitives::max_capacity / 3 ||
        elastic_samples.size() > Primitives::max_capacity)
        throw std::invalid_argument("Surface load capacities");
    std::vector<bool> used(samples);
    for (auto *map : {&grain_samples, &elastic_samples})
        for (auto s : *map) {
            if (s == UINT32_MAX)
                continue;
            if (s >= samples || used[s])
                throw std::invalid_argument("Surface load mapping");
            used[s] = true;
        }
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_load_prepare_shader_desc(backend), surface_load_grains_shader_desc(backend),
        surface_load_nodes_shader_desc(backend), surface_load_finish_shader_desc(backend)};
    for (unsigned i = 0; i < 4; ++i) {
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
    std::vector<Record> gm(std::max(std::size_t(1), grain_samples.size()), {UINT32_MAX, 0, 0, 0});
    std::vector<Record> nm(std::max(std::size_t(1), elastic_samples.size()), {UINT32_MAX, 0, 0, 0});
    for (unsigned i = 0; i < grain_samples.size(); ++i)
        gm[i].x = grain_samples[i];
    for (unsigned i = 0; i < elastic_samples.size(); ++i)
        nm[i].x = elastic_samples[i];
    if (!grain_map_.setup(gm.size(), "physics-state-surface-load-grain-map", gm.data()) ||
        !node_map_.setup(nm.size(), "physics-state-surface-load-node-map", nm.data()) ||
        !control_.setup(1, "physics-state-surface-load-control") ||
        !errors_.setup(1, "physics-state-surface-load-errors") ||
        !grains_.setup(std::max(1u, 3u * unsigned(grain_samples.size())),
                       "physics-state-surface-load-grains") ||
        !forces_.setup(nm.size(), "physics-state-surface-load-forces") ||
        !stability_.setup(nm.size(), "physics-state-surface-load-stability")) {
        shutdown();
        return false;
    }
    samples_ = samples;
    grain_count_ = grain_samples.size();
    node_count_ = elastic_samples.size();
    return true;
}
void SurfaceLoads::shutdown() {
    for (auto *s : {&grain_map_, &node_map_, &control_, &errors_, &grains_, &forces_, &stability_})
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
    samples_ = grain_count_ = node_count_ = 0;
}
void SurfaceLoads::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
void SurfaceLoads::evaluate(const Storage &forces, const Storage &torques, const Storage &stability,
                            const Storage &metadata) {
    const Storage *inputs[] = {&forces, &torques, &stability, &metadata};
    for (unsigned i = 0; i < 4; ++i) {
        if (!samples_ || inputs[i]->count() != (i == 3 ? 1u : samples_))
            throw std::invalid_argument("Surface load allocation");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface load input alias");
        for (auto *s : {&grain_map_, &node_map_, &control_, &errors_, &grains_, &forces_, &stability_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface load workspace alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(0, {metadata.view(), control_.view(), errors_.view(), forces.view()}, 1);
    if (grain_count_)
        dispatch(1,
                 {forces.view(), torques.view(), stability.view(), grain_map_.view(), control_.view(),
                  errors_.view(), grains_.view()},
                 (grain_count_ + 127) / 128);
    if (node_count_)
        dispatch(2,
                 {forces.view(), torques.view(), stability.view(), node_map_.view(), control_.view(),
                  errors_.view(), forces_.view(), stability_.view()},
                 (node_count_ + 127) / 128);
    dispatch(3, {metadata.view(), errors_.view()}, 1);
    end_compute_pass();
}
std::uint64_t SurfaceLoads::resident_bytes() const {
    return 16ull * (grain_map_.count() + node_map_.count() + control_.count() + errors_.count() +
                    grains_.count() + forces_.count() + stability_.count());
}
} // namespace fidgets::physics::compute
