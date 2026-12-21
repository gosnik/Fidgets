#include "rigid_activity.hpp"
#include "../../../shaders/rigid_activity.glsl.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
bool RigidActivity::setup(unsigned n, RigidActivityConfig c) {
    shutdown();
    if (!n || n > 512 || !std::isfinite(c.linear_threshold) || c.linear_threshold <= 0 ||
        !std::isfinite(c.angular_threshold) || c.angular_threshold <= 0 ||
        !std::isfinite(c.delay) || c.delay <= 0 || !sg_query_features().compute)
        return false;
    const auto backend = sg_query_backend();
    if (c.indirect && backend != SG_BACKEND_GLCORE && backend != SG_BACKEND_WGPU)
        return false;
    std::vector<Record> initial(7 + 3 * n);
    const auto bits = [](float f) { unsigned u; std::memcpy(&u, &f, 4); return u; };
    initial[0] = {(n + 127) / 128, 1, 1, n};
    initial[1] = {n, c.sleeping ? 1u : 0u, 0, 0};
    initial[2] = {bits(c.linear_threshold), bits(c.angular_threshold), bits(c.delay),
                  (c.force_awake ? 1u : 0u) | (c.pointer_enabled ? 2u : 0u)};
    for (unsigned i = 0; i < n; ++i) initial[4+i] = {0, 0, i, 0};
    if (!state_.setup(initial.size(), "physics-state-rigid-activity", initial.data(), c.indirect) ||
        !properties_.setup(n, "physics-state-rigid-active-properties")) {
        shutdown(); return false;
    }
    const Record no_pointer[6] = {};
    if (!inactive_pointer_.setup(6, "physics-state-rigid-inactive-pointer", no_pointer)) { shutdown(); return false; }
    const sg_shader_desc *descs[] = {activity_prepare_shader_desc(backend),
                                   activity_mask_shader_desc(backend),
                                   activity_apply_shader_desc(backend),
                                   activity_finish_shader_desc(backend), activity_fields_shader_desc(backend)};
    for (unsigned k = 0; k < 5; ++k) {
        shaders_[k] = sg_make_shader(descs[k]);
        sg_pipeline_desc p{}; p.compute = true; p.shader = shaders_[k]; p.label = descs[k]->label;
        pipelines_[k] = sg_make_pipeline(&p);
        if (sg_query_shader_state(shaders_[k]) != SG_RESOURCESTATE_VALID ||
            sg_query_pipeline_state(pipelines_[k]) != SG_RESOURCESTATE_VALID) {
            shutdown(); return false;
        }
    }
    indirect_ = c.indirect;
    pointer_enabled_ = c.pointer_enabled;
    return true;
}
void RigidActivity::shutdown() {
    state_.shutdown(); properties_.shutdown(); inactive_pointer_.shutdown();
    for (auto &p : pipelines_) { if (p.id) sg_destroy_pipeline(p); p = {}; }
    for (auto &s : shaders_) { if (s.id) sg_destroy_shader(s); s = {}; }
    indirect_ = false;
    pointer_enabled_ = false;
}
void RigidActivity::prepare(const Storage &p, const Storage &v, const Storage &j,
                           const Storage &c, const Storage &cm, const Storage &m,
                           const Storage &live, const Storage *settings, const Storage *pointer_selection) {
    const unsigned n = properties_.count();
    if (!n || p.count()!=n || v.count()!=3*n || !j.count() || c.count()<11 ||
        c.count()%11 || cm.count()!=1 || m.count()!=1 || !live.count() ||
        (settings && settings->count()!=2) || (pointer_enabled_ && (!settings || !pointer_selection)) ||
        (pointer_selection && pointer_selection->count()!=6))
        throw std::invalid_argument("Invalid rigid activity inputs");
    for (auto *input : {&p,&v,&j,&c,&cm,&m,&live})
        if (input->buffer().id==state_.buffer().id || input->buffer().id==properties_.buffer().id)
            throw std::invalid_argument("Rigid activity input aliases workspace");
    if (settings && (settings->buffer().id==state_.buffer().id || settings->buffer().id==properties_.buffer().id))
        throw std::invalid_argument("Rigid activity settings alias workspace");
    if (pointer_selection && (pointer_selection->buffer().id==state_.buffer().id ||
                              pointer_selection->buffer().id==properties_.buffer().id))
        throw std::invalid_argument("Rigid activity pointer aliases workspace");
    const Storage &pointer = pointer_selection ? *pointer_selection : inactive_pointer_;
    sg_pass pass{}; pass.compute = true; begin_compute_pass(&pass);
    sg_bindings b{};
    if (settings) {
        b.views[0] = state_.view(); b.views[1] = settings->view(); b.views[2] = pointer.view();
        sg_apply_pipeline(pipelines_[4]); sg_apply_bindings(&b); sg_dispatch(1,1,1);
        b = {};
    }
    const Storage *inputs[] = {&state_, &p, &v, &j, &c, &cm, &m, &live};
    for (unsigned i=0;i<8;++i) b.views[i]=inputs[i]->view();
    sg_apply_pipeline(pipelines_[0]); sg_apply_bindings(&b); sg_dispatch(1,1,1);
    b = {}; b.views[0]=state_.view(); b.views[1]=p.view();
    b.views[2]=v.view(); b.views[3]=properties_.view();
    sg_apply_pipeline(pipelines_[1]); sg_apply_bindings(&b);
    // Distinct ordered stages: mask the private properties, then restore only
    // compact active indices. There is no cross-workgroup barrier in a shader.
    sg_dispatch((properties_.count()+127)/128,1,1);
    end_compute_pass();
    begin_compute_pass(&pass);
    b = {}; b.views[0]=state_.view(); b.views[1]=p.view();
    b.views[2]=v.view(); b.views[3]=properties_.view();
    sg_apply_pipeline(pipelines_[2]); sg_apply_bindings(&b);
    if (indirect_) sg_dispatch_indirect(state_.buffer(),0);
    else sg_dispatch((properties_.count()+127)/128,1,1);
    end_compute_pass();
}
void RigidActivity::finish(const Storage &v, const Storage &m, const Storage &settings) {
    if (!ready() || v.count()!=3*properties_.count() || m.count()!=1 || !settings.count())
        throw std::invalid_argument("Invalid rigid activity finish inputs");
    sg_pass pass{}; pass.compute=true; begin_compute_pass(&pass);
    sg_bindings b{}; b.views[0]=state_.view(); b.views[1]=v.view();
    b.views[2]=m.view(); b.views[3]=settings.view();
    sg_apply_pipeline(pipelines_[3]); sg_apply_bindings(&b); sg_dispatch(1,1,1);
    end_compute_pass();
}
}
