#include "surface_contact_slots.hpp"
#include "../../../shaders/surface_contact_slots.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
bool SurfaceContactSlots::setup(SurfaceContactSlotsConfig c) {
    shutdown();
    if (!c.bodies || c.bodies > (1u << 17) || !c.nodes || c.nodes > ElasticSolve::max_nodes || !c.proxies ||
        c.proxies > Primitives::max_capacity / 2 || !c.samples || c.samples > Primitives::max_capacity / 2 ||
        !c.contacts || c.contacts > SurfaceCoupling::max_surfaces)
        throw std::invalid_argument("Invalid surface contact owner capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {surface_owner_prepare_shader_desc(backend),
                                     surface_owner_map_shader_desc(backend)};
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
    const Record parameters[] = {{c.bodies, c.nodes, c.proxies, c.samples}, {c.contacts, 0, 0, 0}};
    if (!definitions_.setup(c.contacts, "physics-state-surface-owner-definitions") ||
        !patches_.setup(3 * c.contacts, "physics-state-surface-owner-patches") ||
        !metadata_.setup(1, "physics-state-surface-owner-metadata") ||
        !control_.setup(1, "physics-state-surface-owner-control") ||
        !parameters_.setup(2, "physics-state-surface-owner-parameters", parameters)) {
        shutdown();
        return false;
    }
    config_ = c;
    return true;
}
void SurfaceContactSlots::shutdown() {
    for (auto *s : {&definitions_, &patches_, &metadata_, &control_, &parameters_})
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
void SurfaceContactSlots::dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned groups) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
void SurfaceContactSlots::build(const Storage &contacts, const Storage &collision_metadata,
                                const Storage &sample_owners, const Storage &materials) {
    const Storage *inputs[] = {&contacts, &collision_metadata, &sample_owners, &materials};
    const unsigned counts[] = {6 * config_.contacts, 1, config_.samples, config_.proxies};
    for (unsigned i = 0; i < 4; ++i) {
        if (!config_.contacts || inputs[i]->count() != counts[i])
            throw std::invalid_argument("Surface owner input allocation mismatch");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface owner inputs alias");
        for (const auto *s : {&definitions_, &patches_, &metadata_, &control_, &parameters_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface owner input aliases output/workspace");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {collision_metadata.view(), parameters_.view(), control_.view(), metadata_.view()}, 1);
    dispatch(1,
             {contacts.view(), control_.view(), sample_owners.view(), materials.view(), parameters_.view(),
              definitions_.view(), patches_.view(), metadata_.view()},
             (config_.contacts + 127) / 128);
    end_compute_pass();
}
std::uint64_t SurfaceContactSlots::resident_bytes() const {
    return sizeof(Record) * (std::uint64_t(definitions_.count()) + patches_.count() + metadata_.count() +
                             control_.count() + parameters_.count());
}
} // namespace fidgets::physics::compute
