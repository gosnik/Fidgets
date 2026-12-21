#include "grain_surface_packing.hpp"
#include "../../../shaders/grain_surface_packing.glsl.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
Record pack_record(float a, float b, float c, float d) {
    Record r;
    const float v[] = {a, b, c, d};
    std::memcpy(&r, v, sizeof(r));
    return r;
}
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool GrainSurfacePacking::setup(unsigned grains, const std::vector<Record> &nodes,
                                const std::vector<GrainSurfaceFace> &faces) {
    shutdown();
    if (!grains || nodes.empty() || faces.empty() ||
        std::uint64_t(grains) + nodes.size() > Primitives::max_capacity / 2 ||
        std::uint64_t(grains) + faces.size() > Primitives::max_capacity / 2)
        throw std::invalid_argument("Grain/surface packing capacities");
    const unsigned s = grains + nodes.size(), p = grains + faces.size();
    std::vector<Record> proxies(p), geometry(p), materials(2 * p), filters(p), owners(p), node_ids(s);
    for (unsigned i = 0; i < grains; ++i)
        proxies[i] = {0, i, 0, 0};
    for (unsigned i = 0; i < nodes.size(); ++i) {
        const auto id = nodes[i];
        if (id.x == UINT32_MAX || id.y == UINT32_MAX || !id.z || id.w != 1)
            throw std::invalid_argument("Grain/surface node identity");
        node_ids[grains + i] = id;
    }
    for (unsigned i = 0; i < faces.size(); ++i) {
        const auto &f = faces[i];
        if (f.domain == UINT32_MAX || !f.generation || !std::isfinite(f.friction) || f.friction < 0 ||
            f.friction > 10 || !std::isfinite(f.margin) || f.margin < 0 || f.margin > 1)
            throw std::invalid_argument("Grain/surface face material or identity");
        for (auto node : f.nodes)
            if (node >= nodes.size() || nodes[node].y != f.domain || nodes[node].z != f.generation)
                throw std::invalid_argument("Grain/surface face node ownership");
        const unsigned at = grains + i;
        proxies[at] = {2, grains + f.nodes[0], grains + f.nodes[1], grains + f.nodes[2]};
        geometry[at] = pack_record(0, 0, 0, f.margin);
        materials[2 * at + 1] = pack_record(f.friction, 0, 0, 0);
        filters[at] = f.filter;
        owners[at] = {f.domain, f.generation, 2, 1};
    }
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto b = sg_query_backend();
    const sg_shader_desc *desc[] = {gsp_begin_shader_desc(b), gsp_grains_shader_desc(b),
                                    gsp_descriptors_shader_desc(b), gsp_nodes_shader_desc(b),
                                    gsp_merge_shader_desc(b)};
    for (unsigned i = 0; i < 5; ++i) {
        shaders_[i] = sg_make_shader(desc[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc pd{};
        pd.compute = true;
        pd.shader = shaders_[i];
        pd.label = desc[i]->label;
        pipelines_[i] = sg_make_pipeline(&pd);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    const Record parameters{grains, unsigned(nodes.size()), p, 0};
    if (!current_.setup(2 * s, "physics-state-grain-surface-current") ||
        !sample_motion_.setup(s, "physics-state-grain-surface-motion") ||
        !grain_motion_.setup(2 * s, "physics-state-grain-surface-grain-motion") ||
        !proxies_.setup(p, "physics-state-grain-surface-proxies", proxies.data()) ||
        !geometry_.setup(p, "physics-state-grain-surface-geometry", geometry.data()) ||
        !materials_.setup(2 * p, "physics-state-grain-surface-materials", materials.data()) ||
        !filters_.setup(p, "physics-state-grain-surface-filters", filters.data()) ||
        !proxy_ids_.setup(p, "physics-state-grain-surface-proxy-ids", owners.data()) ||
        !node_ids_.setup(s, "physics-state-grain-surface-node-ids", node_ids.data()) ||
        !metadata_.setup(1, "physics-state-grain-surface-meta") ||
        !parameters_.setup(1, "physics-state-grain-surface-parameters", &parameters)) {
        shutdown();
        return false;
    }
    grains_ = grains;
    nodes_ = nodes.size();
    return true;
}
void GrainSurfacePacking::shutdown() {
    for (auto *s : {&current_, &sample_motion_, &grain_motion_, &proxies_, &geometry_, &materials_, &filters_,
                    &proxy_ids_, &node_ids_, &metadata_, &parameters_})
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
    grains_ = nodes_ = 0;
    packed_ = false;
    ids_ = {};
}
std::array<const Storage *, 10> GrainSurfacePacking::inputs(const GrainSurfacePackingInput &v) const {
    return {&v.spheres,       &v.grain_motion, &v.rotations,       &v.grain_ids,      &v.grain_materials,
            &v.grain_filters, &v.nodes,        &v.node_velocities, &v.grain_metadata, &v.elastic_metadata};
}
void GrainSurfacePacking::validate(const GrainSurfacePackingInput &v, bool merging) const {
    if (merging && !packed_)
        throw std::logic_error("Grain/surface merge requires packing");
    const auto in = inputs(v);
    const unsigned sizes[] = {grains_, 2 * grains_, grains_, grains_, 2 * grains_,
                              grains_, nodes_,      nodes_,  1,       1};
    for (unsigned i = 0; i < in.size(); ++i) {
        if (!grains_ || in[i]->count() != sizes[i])
            throw std::invalid_argument("Grain/surface input allocation");
        if (merging && in[i]->buffer().id != ids_[i])
            throw std::invalid_argument("Grain/surface input changed");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("Grain/surface input alias");
        for (auto *s : {&current_, &sample_motion_, &grain_motion_, &proxies_, &geometry_, &materials_,
                        &filters_, &proxy_ids_, &node_ids_, &metadata_})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Grain/surface workspace alias");
    }
}
void GrainSurfacePacking::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
void GrainSurfacePacking::pack(const GrainSurfacePackingInput &v) {
    validate(v, false);
    const auto in = inputs(v);
    for (unsigned i = 0; i < in.size(); ++i)
        ids_[i] = in[i]->buffer().id;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {v.grain_metadata.view(), v.elastic_metadata.view(), metadata_.view(), parameters_.view()},
             1);
    dispatch(1,
             {v.spheres.view(), v.grain_motion.view(), v.rotations.view(), v.grain_ids.view(),
              current_.view(), sample_motion_.view(), grain_motion_.view(), metadata_.view()},
             groups(grains_));
    dispatch(2,
             {v.spheres.view(), v.grain_ids.view(), v.grain_materials.view(), v.grain_filters.view(),
              geometry_.view(), materials_.view(), proxy_ids_.view(), filters_.view()},
             groups(grains_));
    dispatch(3,
             {v.nodes.view(), v.node_velocities.view(), current_.view(), sample_motion_.view(),
              grain_motion_.view(), metadata_.view()},
             groups(nodes_));
    end_compute_pass();
    packed_ = true;
    merge_errors(v);
}
void GrainSurfacePacking::merge_errors(const GrainSurfacePackingInput &v) {
    validate(v, true);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(4, {metadata_.view(), v.grain_metadata.view(), v.elastic_metadata.view()}, 1);
    end_compute_pass();
}
std::uint64_t GrainSurfacePacking::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&current_, &sample_motion_, &grain_motion_, &proxies_, &geometry_, &materials_, &filters_,
                    &proxy_ids_, &node_ids_, &metadata_, &parameters_})
        n += s->count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
