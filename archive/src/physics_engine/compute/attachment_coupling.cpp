#include "attachment_coupling.hpp"
#include "../../../shaders/attachment_coupling.glsl.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
Record pack(avbd::float3 p) {
    Record r;
    std::memcpy(&r.x, &p.x, 4);
    std::memcpy(&r.y, &p.y, 4);
    std::memcpy(&r.z, &p.z, 4);
    return r;
}
} // namespace
bool AttachmentCoupling::setup(unsigned bodies, unsigned nodes, const std::vector<DeviceAttachment> &d) {
    shutdown();
    if (!bodies || bodies > (1u << 17) || !nodes || nodes > ElasticSolve::max_nodes ||
        d.size() > max_attachments)
        throw std::invalid_argument("Invalid attachment interface capacity");
    std::vector<Record> definitions(std::max<std::size_t>(2, 2 * d.size()));
    std::vector<std::vector<unsigned>> adjacency(bodies);
    for (unsigned i = 0; i < d.size(); ++i) {
        const auto &a = d[i];
        if (a.body >= bodies || a.node >= nodes || !std::isfinite(a.local.x) || !std::isfinite(a.local.y) ||
            !std::isfinite(a.local.z))
            throw std::invalid_argument("Invalid attachment slot/local anchor");
        definitions[2 * i] = {a.body, a.node, 0, 0};
        definitions[2 * i + 1] = pack(a.local);
        target_nodes_.push_back(a.node);
        adjacency[a.body].push_back(i);
    }
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8) {
        shutdown();
        return false;
    }
    std::vector<Record> graph(bodies + d.size());
    unsigned offset = bodies;
    for (unsigned body = 0; body < bodies; ++body) {
        graph[body] = {offset, offset + unsigned(adjacency[body].size()), 0, 0};
        for (auto a : adjacency[body])
            graph[offset++] = {a, 0, 0, 0};
    }
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        attachment_gate_shader_desc(backend),           attachment_begin_shader_desc(backend),
        attachment_assemble_shader_desc(backend),       attachment_targets_shader_desc(backend),
        attachment_reset_residual_shader_desc(backend), attachment_dual_shader_desc(backend),
        attachment_finish_shader_desc(backend),         attachment_commit_shader_desc(backend)};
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
    const unsigned n = std::max(1u, unsigned(d.size()));
    const Record parameters{bodies, nodes, unsigned(d.size()), 0}, zero{};
    std::vector<Record> history(n);
    bool ok =
        definitions_.setup(definitions.size(), "physics-state-attachment-definitions", definitions.data());
    ok = adjacency_.setup(graph.size(), "physics-state-attachment-adjacency", graph.data()) && ok;
    ok = state_.setup(2 * n, "physics-state-attachment-working") && ok;
    ok = targets_.setup(n, "physics-state-attachment-targets") && ok;
    ok = forces_.setup(7 * bodies, "physics-state-attachment-forces") && ok;
    ok = history_.setup(n, "physics-state-attachment-history", history.data()) && ok;
    ok = diagnostics_.setup(1, "physics-state-attachment-diagnostics", &zero) && ok;
    ok = control_.setup(1, "physics-state-attachment-control", &parameters) && ok;
    ok = parameters_.setup(1, "physics-state-attachment-parameters", &parameters) && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    bodies_ = bodies;
    nodes_ = nodes;
    count_ = d.size();
    return true;
}
void AttachmentCoupling::shutdown() {
    for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                    &control_, &parameters_})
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
    target_nodes_.clear();
    bodies_ = nodes_ = count_ = outer_updates_ = 0;
    prepared_ = targets_ready_ = finished_ = false;
    inputs_ = {};
}
void AttachmentCoupling::validate(const AttachmentInput &v, bool prepared) const {
    const Storage *in[] = {&v.rigid_poses, &v.rigid_properties, &v.elastic_positions,
                           &v.settings,    &v.rigid_metadata,   &v.elastic_metadata};
    const unsigned sizes[] = {2 * bodies_, bodies_, nodes_, 1, 1, 1};
    for (unsigned i = 0; i < 6; ++i) {
        if (!bodies_ || in[i]->count() != sizes[i])
            throw std::invalid_argument("Invalid attachment input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("Attachment input aliases");
        for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                        &control_, &parameters_})
            if (in[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Attachment input aliases workspace");
    }
    // Poses may move between inertial prediction and rigid iterations. All other
    // allocations retain identity for the complete interface interval.
    const std::array<std::uint32_t, 5> ids{v.rigid_properties.buffer().id, v.elastic_positions.buffer().id,
                                           v.settings.buffer().id, v.rigid_metadata.buffer().id,
                                           v.elastic_metadata.buffer().id};
    if (prepared_ != prepared || (prepared && ids != inputs_))
        throw std::logic_error("Attachment stage requires matching interval inputs");
}
void AttachmentCoupling::dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
}
void AttachmentCoupling::gate(const AttachmentInput &in, bool finish) {
    dispatch(finish ? 6 : 0,
             {in.rigid_metadata.view(), in.elastic_metadata.view(), parameters_.view(), control_.view(),
              in.settings.view(), diagnostics_.view()},
             1);
}
void AttachmentCoupling::begin(const AttachmentInput &in) {
    validate(in, false);
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(1,
             {in.rigid_properties.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
              in.settings.view(), in.rigid_metadata.view(), control_.view(), diagnostics_.view()},
             groups(std::max(1u, count_)));
    gate(in);
    end_compute_pass();
    inputs_ = {in.rigid_properties.buffer().id, in.elastic_positions.buffer().id, in.settings.buffer().id,
               in.rigid_metadata.buffer().id, in.elastic_metadata.buffer().id};
    prepared_ = true;
    targets_ready_ = false;
    finished_ = false;
    outer_updates_ = 0;
}
void AttachmentCoupling::assemble(const AttachmentInput &in) {
    validate(in, true);
    if (targets_ready_ || finished_)
        throw std::logic_error("Attachment assembly requires an open rigid solve phase");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(2,
             {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
              adjacency_.view(), forces_.view(), in.rigid_metadata.view(), control_.view()},
             groups(bodies_));
    gate(in);
    end_compute_pass();
}
void AttachmentCoupling::targets(const AttachmentInput &in) {
    validate(in, true);
    if (targets_ready_ || finished_ || outer_updates_ == 256)
        throw std::logic_error("Attachment targets require a dual update before replacement");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    if (count_)
        dispatch(3,
                 {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
                  targets_.view(), in.rigid_metadata.view(), control_.view()},
                 groups(count_));
    gate(in);
    end_compute_pass();
    targets_ready_ = true;
}
void AttachmentCoupling::dual(const AttachmentInput &in) {
    validate(in, true);
    if (!targets_ready_)
        throw std::logic_error("Attachment dual update requires a preceding target solve");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in);
    dispatch(4, {diagnostics_.view(), control_.view()}, 1);
    if (count_)
        dispatch(5,
                 {in.rigid_poses.view(), in.elastic_positions.view(), definitions_.view(), state_.view(),
                  diagnostics_.view(), in.rigid_metadata.view(), control_.view()},
                 groups(count_));
    gate(in);
    end_compute_pass();
    targets_ready_ = false;
    ++outer_updates_;
}
void AttachmentCoupling::finish(const AttachmentInput &in) {
    validate(in, true);
    if (targets_ready_ || (count_ && !outer_updates_))
        throw std::logic_error("Attachment interval has an unfinished elastic update");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in, true);
    end_compute_pass();
    finished_ = true;
}
void AttachmentCoupling::commit(const AttachmentInput &in) {
    validate(in, true);
    if (targets_ready_ || !finished_)
        throw std::logic_error("Attachment history has an unfinished elastic update");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    gate(in, true);
    if (count_)
        dispatch(7, {state_.view(), history_.view(), control_.view()}, groups(count_));
    end_compute_pass();
    prepared_ = false;
    inputs_ = {};
}
std::uint64_t AttachmentCoupling::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&definitions_, &adjacency_, &state_, &targets_, &forces_, &history_, &diagnostics_,
                    &control_, &parameters_})
        n += s->count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
