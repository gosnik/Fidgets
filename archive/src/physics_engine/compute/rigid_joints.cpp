#include "rigid_joints.hpp"
#include "../../../shaders/rigid_joints.glsl.h"
#include "../../../shaders/rigid_joint_dual_fast.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(JointRecord_t));
static_assert(sizeof(Record) == sizeof(JointDualFastRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool RigidJoints::setup(JointConfig c, const Record *history) {
    shutdown();
    if (!c.body_capacity || c.body_capacity > max_bodies || !c.joint_capacity ||
        c.joint_capacity > max_joints || !c.max_colors || c.max_colors > 64 || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {joints_prepare_shader_desc(b), joints_initialize_shader_desc(b),
                                     joints_pack_shader_desc(b),    joints_assemble_shader_desc(b),
                                     joints_dual_shader_desc(b),    joints_reduce_shader_desc(b),
                                     joints_publish_shader_desc(b), joints_commit_shader_desc(b),
                                     joints_dual_fast_shader_desc(b)};
    const unsigned pipeline_count = c.joint_capacity == 1 && c.body_capacity < 4096 ? 9 : 8;
    for (unsigned i = 0; i < pipeline_count; ++i) {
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
    std::vector<Record> zeros;
    if (!history) {
        zeros.resize(5 * c.joint_capacity);
        history = zeros.data();
    }
    bool ok = history_.setup(5 * c.joint_capacity, "physics-state-joints-history", history);
    ok = state_.setup(16 + 16 * c.joint_capacity, "physics-state-joints-working") && ok;
    ok = graph_.setup(c.body_capacity, "physics-state-joints-graph") && ok;
    ok = forces_.setup(7 * c.body_capacity, "physics-state-joints-forces") && ok;
    ok = selected_.setup(c.body_capacity, "physics-state-joints-selected-properties") && ok;
    ok = errors_.setup(c.joint_capacity + c.body_capacity, "physics-state-joints-errors") && ok;
    const Record inactive[2] = {};
    ok = inactive_.setup(2, "physics-state-joints-inactive", inactive) && ok;
    std::vector<Record> params;
    auto parameter = [&](Record r) {
        params.resize(params.size() + 16);
        params[params.size() - 16] = r;
    };
    parameter({c.body_capacity, c.joint_capacity, 0,
               c.max_colors | (c.shader_guarded_colors ? 0x40000000u : 0u) |
                   (c.cache_step_derivatives ? 0x80000000u : 0u)});
    parameter({c.body_capacity, c.joint_capacity, 2, 0});
    parameter({c.body_capacity, c.joint_capacity, 3, 0});
    for (unsigned color = 0; color < c.max_colors; ++color)
        parameter({c.body_capacity, c.joint_capacity, 1, color});
    for (auto n = c.joint_capacity + c.body_capacity;; n = groups(n)) {
        parameter({n, 0, 0, 0});
        reductions_.emplace_back();
        const auto label = "physics-state-joints-reduction-" + std::to_string(reductions_.size() - 1);
        ok = reductions_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(static_cast<unsigned>(params.size()), "physics-state-joints-parameters",
                           params.data()) &&
         ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < params.size() / 16; ++i) {
        sg_view_desc v{};
        v.storage_buffer.buffer = parameters_.buffer();
        v.storage_buffer.offset = i * 256;
        parameter_views_.push_back(sg_make_view(&v));
        if (sg_query_view_state(parameter_views_.back()) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void RigidJoints::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    reductions_.clear();
    for (auto *s : {&state_, &history_, &graph_, &forces_, &selected_, &errors_, &inactive_, &parameters_})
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
    settings_ = schedule_diagnostics_ = schedule_metadata_ = adjacency_ = nullptr;
    metadata_id_ = 0;
}
bool RigidJoints::owns(sg_buffer b) const {
    for (auto *s : {&state_, &history_, &graph_, &forces_, &selected_, &errors_, &inactive_, &parameters_})
        if (s->buffer().id == b.id)
            return true;
    for (const auto &s : reductions_)
        if (s.buffer().id == b.id)
            return true;
    return false;
}
void RigidJoints::validate(const Storage &s, std::uint32_t count) const {
    if (!config_.body_capacity || s.count() != count || owns(s.buffer()))
        throw std::invalid_argument("Invalid rigid joint allocation or workspace alias");
}
void RigidJoints::validate_step(const Storage &m) const {
    validate(m, 1);
    if (!metadata_id_ || m.buffer().id != metadata_id_)
        throw std::logic_error("Rigid joints require matching begin/commit");
}
void RigidJoints::dispatch(unsigned k, std::initializer_list<sg_view> views, int slot, std::uint32_t n,
                           ColorDispatch work) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (slot >= 0)
        b.views[7] = parameter_views_[slot];
    sg_apply_bindings(&b);
    work.run(n);
}
void RigidJoints::prepare(unsigned slot, const Storage &m, ColorDispatch work) {
    dispatch(0,
             {m.view(), settings_->view(), state_.view(), schedule_diagnostics_->view(),
              schedule_metadata_->view()},
             slot, 1, work);
}
void RigidJoints::publish(const Storage &m) {
    const Storage *s = &errors_;
    // Small error sets fit a single workgroup reduction in publish.
    for (unsigned i = 0; errors_.count() > 4096 && i < reductions_.size(); ++i) {
        dispatch(5, {s->view(), reductions_[i].view()}, 3 + config_.max_colors + i, reductions_[i].count());
        s = &reductions_[i];
    }
    dispatch(6, {s->view(), m.view(), state_.view()}, -1, 1);
}
void RigidJoints::begin(const Storage &poses, const Storage &edges, const Storage &definitions,
                        const Storage &settings, const ScheduleResult &schedule, const Storage &info,
                        const Storage &schedule_meta, const Storage &m) {
    if (metadata_id_)
        throw std::logic_error("Rigid joint interval already prepared");
    validate(poses, 2 * config_.body_capacity);
    validate(edges, config_.joint_capacity);
    validate(definitions, 3 * config_.joint_capacity);
    validate(settings, 1);
    validate(schedule.colors, config_.body_capacity);
    validate(schedule.ranges, 2 * config_.body_capacity);
    validate(schedule.adjacency, 2 * config_.joint_capacity);
    validate(info, 1);
    validate(schedule_meta, 1);
    validate(m, 1);
    const Storage *inputs[] = {&poses,
                               &edges,
                               &definitions,
                               &settings,
                               &schedule.colors,
                               &schedule.ranges,
                               &schedule.adjacency,
                               &info,
                               &schedule_meta,
                               &m};
    for (unsigned i = 0; i < 10; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Rigid joint inputs must not alias");
    settings_ = &settings;
    schedule_diagnostics_ = &info;
    schedule_metadata_ = &schedule_meta;
    adjacency_ = &schedule.adjacency;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    prepare(0, m);
    dispatch(1,
             {poses.view(), edges.view(), definitions.view(), history_.view(), state_.view(), errors_.view()},
             0, groups(config_.joint_capacity));
    dispatch(2,
             {schedule.colors.view(), schedule.ranges.view(), graph_.view(), state_.view(), errors_.view()},
             0, groups(config_.body_capacity));
    publish(m);
    end_compute_pass();
    metadata_id_ = m.buffer().id;
}
void RigidJoints::assemble(std::uint32_t color, const Storage &poses, const Storage &properties,
                           const Storage &m, bool defer_publish, ColorDispatch work) {
    if (work.commands.id && !defer_publish)
        throw std::invalid_argument("Indirect color assembly requires a shared publication gate");
    validate_step(m);
    validate(poses, 2 * config_.body_capacity);
    validate(properties, config_.body_capacity);
    if (color >= config_.max_colors)
        throw std::invalid_argument("Joint color exceeds configured budget");
    if (poses.buffer().id == properties.buffer().id || poses.buffer().id == m.buffer().id ||
        properties.buffer().id == m.buffer().id)
        throw std::invalid_argument("Joint assembly inputs alias");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    prepare(3 + color, m, work);
    dispatch(3,
             {poses.view(), properties.view(), graph_.view(), adjacency_->view(), state_.view(),
              forces_.view(), selected_.view(), errors_.view()},
             -1, groups(config_.body_capacity), work);
    if (!defer_publish)
        publish(m);
    end_compute_pass();
}
void RigidJoints::dual(const Storage &poses, const Storage &m, const Storage *active) {
    validate_dual(poses, m, active);
    const Storage &activity = active ? *active : inactive_;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    if (pipelines_[8].id) {
        // The specialized kernel preserves slot-1 prepare, the sole dual update,
        // and full sticky-error publication in one workgroup.
        dispatch(8, {poses.view(), m.view(), state_.view(), errors_.view(), activity.view()}, 1, 1);
    } else {
        prepare_dual(m);
        dispatch(4, {poses.view(), state_.view(), errors_.view(), activity.view()}, -1,
                 groups(config_.joint_capacity));
        publish(m);
    }
    end_compute_pass();
}
void RigidJoints::validate_dual(const Storage &poses, const Storage &m, const Storage *active) {
    validate_step(m);
    validate(poses, 2 * config_.body_capacity);
    if (active && (active->count() < 4 + 3 * config_.body_capacity || owns(active->buffer()) ||
                   active->buffer().id == poses.buffer().id || active->buffer().id == m.buffer().id))
        throw std::invalid_argument("Invalid rigid joint activity allocation");
}
void RigidJoints::prepare_dual(const Storage &m) { prepare(1, m); }
void RigidJoints::publish_dual(const Storage &m) { publish(m); }
void RigidJoints::commit(const Storage &m, const Storage *active) {
    validate_step(m);
    if (active && (active->count() < 4 + 3 * config_.body_capacity || owns(active->buffer()) ||
                   active->buffer().id == m.buffer().id))
        throw std::invalid_argument("Invalid rigid joint activity allocation");
    const Storage &activity = active ? *active : inactive_;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(7, {state_.view(), m.view(), history_.view(), activity.view()}, -1, groups(config_.joint_capacity));
    end_compute_pass();
    metadata_id_ = 0;
    settings_ = schedule_diagnostics_ = schedule_metadata_ = adjacency_ = nullptr;
}
std::uint64_t RigidJoints::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&state_, &history_, &graph_, &forces_, &selected_, &errors_, &inactive_, &parameters_})
        n += s->count();
    for (const auto &s : reductions_)
        n += s.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
