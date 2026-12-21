#include "world_pointer.hpp"
#include "../../../shaders/world_pointer.glsl.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
std::uint32_t bits(float x) {
    std::uint32_t b;
    std::memcpy(&b, &x, 4);
    return b;
}
Record pack(avbd::float3 p, float w = 0) { return {bits(p.x), bits(p.y), bits(p.z), bits(w)}; }
} // namespace
bool WorldPointer::setup(unsigned bodies, unsigned nodes, unsigned joints, PointerSettings settings,
                         const std::vector<std::array<unsigned, 3>> &faces, unsigned grains, unsigned material_points) {
    shutdown();
    validate_pointer_settings(settings);
    if (material_points > 131072 || grains > 131072 || !bodies || bodies > 131072 || nodes > 131072 || joints >= 262144)
        throw std::invalid_argument("Invalid pointer world capacities");
    if (faces.size() > 262144)
        throw std::invalid_argument("Pointer surface capacity exceeded");
    for (auto face : faces)
        if (face[0] >= nodes || face[1] >= nodes || face[2] >= nodes || face[0] == face[1] ||
            face[0] == face[2] || face[1] == face[2])
            throw std::invalid_argument("Invalid pointer triangle");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        pointer_upload_shader_desc(backend),       pointer_prepare_shader_desc(backend),
        pointer_candidates_shader_desc(backend),   pointer_select_shader_desc(backend),
        pointer_joint_shader_desc(backend),        pointer_targets_shader_desc(backend),
        pointer_commit_shader_desc(backend),       pointer_grain_candidates_shader_desc(backend),
        pointer_grain_targets_shader_desc(backend),pointer_material_candidates_shader_desc(backend)};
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
    std::vector<Record> parameters{
        {bodies, nodes, joints, unsigned(faces.size())},
        {0, bits(settings.stiffness), bits(settings.node_radius), bits(settings.max_target_speed)}};
    for (auto face : faces)
        parameters.push_back({face[0], face[1], face[2], 0});
    parameters.push_back({grains+material_points, grains, material_points, 0});
    Record selection[6]{};
    Record command[6]{};
    selection[0].y = UINT32_MAX;
    if (!parameters_.setup(parameters.size(), "physics-state-pointer-parameters", parameters.data()) ||
        !command_.setup(6, "physics-state-pointer-command", command) ||
        !selection_.setup(6, "physics-state-pointer-selection", selection) ||
        !trial_.setup(6, "physics-state-pointer-trial") ||
        !candidates_.setup(bodies + nodes + faces.size() + grains + material_points, "physics-state-pointer-candidates") ||
        !sort_meta_.setup(1, "physics-state-pointer-sort-meta") ||
        !targets_.setup(std::max(1u, nodes), "physics-state-pointer-node-targets") ||
        !empty_nodes_.setup(1, "physics-state-pointer-empty-nodes") ||
        !sort_.setup(bodies + nodes + faces.size() + grains + material_points, "physics-state-pointer-sort")) {
        shutdown();
        return false;
    }
    // WebGPU forbids overlapping writable bindings, even when this branch
    // cannot read a grain. Keep the empty grain view distinct from empty nodes.
    if (!grain_records_.setup(std::max(1u, 3 * (grains+material_points)), "physics-state-pointer-grain-records") ||
        (grains && !grain_targets_.setup(3 * grains, "physics-state-pointer-grain-targets"))) {
        shutdown();
        return false;
    }
    materials_ = material_points;
    grains_ = grains;
    faces_ = faces.size();
    joints_ = joints + 1;
    bodies_ = bodies;
    nodes_ = nodes;
    return true;
}
void WorldPointer::shutdown() {
    for (auto *s : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_, &targets_,
                    &empty_nodes_, &grain_records_, &grain_targets_})
        s->shutdown();
    sort_.shutdown();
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
    materials_ = grains_ = faces_ = joints_ = bodies_ = nodes_ = sequence_ = pending_action_ = 0;
    pending_ = {};
}
void WorldPointer::command(unsigned action, PointerRay ray) {
    if (!bodies_)
        throw std::logic_error("Pointer is not configured");
    ray = validated_pointer_ray(ray);
    if (sequence_ == UINT32_MAX)
        throw std::overflow_error("Pointer command sequence exhausted");
    const bool following = action == 2 && pending_action_ == 1;
    if (!following) {
        pending_action_ = action;
        pending_[3] = {};
    }
    const unsigned at = following ? 3 : 0;
    ++sequence_;
    pending_[at] = {action, sequence_, 0, 0};
    pending_[at + 1] = pack(ray.origin, ray.max_distance);
    pending_[at + 2] = pack(ray.direction);
}
void WorldPointer::begin(PointerRay ray) { command(1, ray); }
void WorldPointer::move(PointerRay ray) { command(2, ray); }
void WorldPointer::release() {
    if (bodies_)
        command(3, {});
}
void WorldPointer::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned count) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void WorldPointer::flush_commands() {
    if (!bodies_)
        throw std::logic_error("Pointer is not configured");
    if (!pending_action_)
        return;
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    if (pending_action_) {
        static_assert(sizeof(pointer_upload_params_t) == 6 * sizeof(Record));
        pointer_upload_params_t packet{};
        std::memcpy(&packet, pending_.data(), sizeof(packet));
        sg_apply_pipeline(pipelines_[0]);
        sg_bindings b{};
        b.views[0] = command_.view();
        sg_apply_bindings(&b);
        const sg_range r{&packet, sizeof(packet)};
        sg_apply_uniforms(UB_pointer_upload_params, &r);
        sg_dispatch(1, 1, 1);
        pending_action_ = 0;
    }
    end_compute_pass();
}
void WorldPointer::prepare(const Storage &poses, const Storage &properties, const Storage &shapes,
                           const Storage &nodes, const Storage &metadata, const Storage &integration_settings,
                           const DemGrainInput *grains, const Storage *material_points) {
    const Storage *inputs[] = {&poses, &properties, &shapes, &nodes, &metadata, &integration_settings};
    const unsigned counts[] = {2 * bodies_, bodies_, bodies_, nodes_, 1, 2};
    for (unsigned i = 0; i < 6; ++i) {
        if (!bodies_ || inputs[i]->count() != counts[i])
            throw std::invalid_argument("Pointer state allocation mismatch");
        if (!counts[i])
            continue;
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Pointer state inputs alias");
        for (auto *s : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_, &targets_,
                        &empty_nodes_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Pointer input aliases workspace");
    }
    if (bool(grains) != bool(grains_))
        throw std::invalid_argument("Pointer grain input presence");
    if (grains) {
        const Storage *used[] = {&grains->spheres, &grains->rotation, &grains->identities, &grains->motion};
        for (unsigned i = 0; i < 4; i++) {
            if (used[i]->count() != (i == 3 ? 2 : 1) * grains_)
                throw std::invalid_argument("Pointer grain allocation");
            for (unsigned j = 0; j < i; j++)
                if (used[i]->buffer().id == used[j]->buffer().id)
                    throw std::invalid_argument("Pointer grain alias");
            for (auto *v : inputs)
                if (used[i]->buffer().id == v->buffer().id)
                    throw std::invalid_argument("Pointer grain/state alias");
            for (auto *v : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_,
                            &targets_, &empty_nodes_, &grain_records_, &grain_targets_})
                if (used[i]->buffer().id == v->buffer().id)
                    throw std::invalid_argument("Pointer grain/workspace alias");
        }
    }
    if (bool(material_points) != bool(materials_) || (material_points && material_points->count()!=9*materials_))
        throw std::invalid_argument("Pointer material allocation");
    flush_commands();
    const auto &points = nodes_ ? nodes : empty_nodes_;
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(1,
             {command_.view(), selection_.view(), trial_.view(), parameters_.view(), metadata.view(),
              sort_meta_.view(), integration_settings.view()},
             1);
    dispatch(2,
             {poses.view(), properties.view(), shapes.view(), points.view(), command_.view(),
              parameters_.view(), sort_meta_.view(), candidates_.view()},
             groups(bodies_ + nodes_ + faces_));
    if (grains)
        dispatch(7,
                 {grains->spheres.view(), grains->rotation.view(), grains->identities.view(), command_.view(),
                  parameters_.view(), sort_meta_.view(), candidates_.view(), grain_records_.view()},
                 groups(grains_));
    if(material_points)dispatch(9,{material_points->view(),command_.view(),parameters_.view(),sort_meta_.view(),candidates_.view(),grain_records_.view()},groups(materials_));
    end_compute_pass();
    const auto &sorted = sort_.radix_sort(candidates_, sort_meta_);
    begin_compute_pass(&pass);
    dispatch(3,
             {sorted.view(), sort_meta_.view(), command_.view(), parameters_.view(), poses.view(),
              points.view(), trial_.view(), grain_records_.view()},
             1);
    dispatch(5, {trial_.view(), targets_.view()}, groups(std::max(1u, nodes_)));
    if (grains)
        dispatch(8, {trial_.view(), grains->motion.view(), grain_targets_.view()}, groups(grains_));
    end_compute_pass();
}
void WorldPointer::constraints(const Storage &shapes, const Storage &edges, const Storage &definitions,
                               const Storage &metadata) {
    if (!bodies_ || shapes.count() != bodies_ || edges.count() != joints_ ||
        definitions.count() != 3 * edges.count() || metadata.count() != 1)
        throw std::invalid_argument("Pointer joint allocations");
    const Storage *inputs[] = {&shapes, &edges, &definitions, &metadata};
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Pointer joint inputs alias");
        for (auto *workspace : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_,
                                &targets_, &empty_nodes_, &grain_records_, &grain_targets_})
            if (inputs[i]->buffer().id == workspace->buffer().id)
                throw std::invalid_argument("Pointer joint input aliases workspace");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(
        4,
        {trial_.view(), parameters_.view(), shapes.view(), edges.view(), definitions.view(), metadata.view()},
        1);
    end_compute_pass();
}
void WorldPointer::commit(const Storage &metadata) {
    if (!bodies_ || metadata.count() != 1 || metadata.buffer().id == selection_.buffer().id)
        throw std::invalid_argument("Pointer commit metadata");
    for (auto *workspace : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_,
                            &targets_, &empty_nodes_, &grain_records_, &grain_targets_})
        if (metadata.buffer().id == workspace->buffer().id)
            throw std::invalid_argument("Pointer commit metadata aliases workspace");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(6, {trial_.view(), metadata.view(), selection_.view()}, 1);
    end_compute_pass();
}
std::uint64_t WorldPointer::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&parameters_, &command_, &selection_, &trial_, &candidates_, &sort_meta_, &targets_,
                    &empty_nodes_, &grain_records_, &grain_targets_})
        n += s->count();
    return n * sizeof(Record) + sort_.resident_bytes();
}
} // namespace fidgets::physics::compute
