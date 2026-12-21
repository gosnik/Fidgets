#include "xpbd_gpu.hpp"
#include "../shaders/xpbd.glsl.h"

namespace fidgets {
static_assert(sizeof(Particle) == sizeof(Particle_t));

bool GpuXpbdChain::setup(const XpbdChain& initial) {
#if defined(FIDGETS_DISABLE_GPU_XPBD)
    (void)initial;
    return false;
#endif
    if (!sg_query_features().compute) return false;
    const sg_backend backend = sg_query_backend();
    shaders_[0] = sg_make_shader(predict_shader_desc(backend));
    shaders_[1] = sg_make_shader(solve_shader_desc(backend));
    shaders_[2] = sg_make_shader(finish_shader_desc(backend));
    shaders_[3] = sg_make_shader(chain_shader_desc(backend));
    sg_pipeline* pipelines[] = {&predict_, &solve_, &finish_, &display_};
    for (int i = 0; i < 4; ++i) {
        sg_pipeline_desc desc{};
        desc.compute = i < 3;
        desc.shader = shaders_[i];
        *pipelines[i] = sg_make_pipeline(&desc);
        if (sg_query_pipeline_state(*pipelines[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    sg_buffer_desc buffer{};
    buffer.size = (XpbdChain::count-1) * sizeof(Multiplier_t);
    buffer.usage.storage_buffer = true;
    multipliers_ = sg_make_buffer(&buffer);
    sg_view_desc view{};
    view.storage_buffer.buffer = multipliers_;
    multiplier_view_ = sg_make_view(&view);
    reset(initial);
    ready_ = sg_query_buffer_state(particles_) == SG_RESOURCESTATE_VALID &&
        sg_query_view_state(particle_view_) == SG_RESOURCESTATE_VALID &&
        sg_query_view_state(multiplier_view_) == SG_RESOURCESTATE_VALID;
    if (!ready_) shutdown();
    return ready_;
}

void GpuXpbdChain::reset(const XpbdChain& initial) {
    if (particle_view_.id) sg_destroy_view(particle_view_);
    if (particles_.id) sg_destroy_buffer(particles_);
    sg_buffer_desc buffer{};
    buffer.usage.storage_buffer = true;
    buffer.data = {initial.particles.data(), sizeof(initial.particles)};
    particles_ = sg_make_buffer(&buffer);
    sg_view_desc view{};
    view.storage_buffer.buffer = particles_;
    particle_view_ = sg_make_view(&view);
}

void GpuXpbdChain::step(const XpbdChain& parameters) {
    if (!ready_) return;
    sg_pass pass{};
    pass.compute = true;
    sg_begin_pass(&pass);
    sg_bindings bindings{};
    bindings.views[VIEW_particles] = particle_view_;
    sg_apply_pipeline(predict_);
    sg_apply_bindings(&bindings);
    predict_params_t prediction{{parameters.target_x, parameters.target_y, parameters.held ? 1.0f : 0.0f, 0}};
    sg_apply_uniforms(UB_predict_params, SG_RANGE(prediction));
    sg_dispatch(1, 1, 1);
    sg_apply_pipeline(solve_);
    bindings.views[VIEW_multipliers] = multiplier_view_;
    sg_apply_bindings(&bindings);
    for (int i = 0; i < XpbdChain::iterations; ++i) {
        for (int colour = 0; colour < 2; ++colour) {
            solve_params_t settings{{float(colour), float(i), parameters.compliance, 0}};
            sg_apply_uniforms(UB_solve_params, SG_RANGE(settings));
            sg_dispatch(1, 1, 1);
        }
    }
    sg_apply_pipeline(finish_);
    bindings.views[VIEW_multipliers] = {};
    sg_apply_bindings(&bindings);
    sg_dispatch(1, 1, 1);
    sg_end_pass();
}

void GpuXpbdChain::draw() {
    if (!ready_) return;
    sg_bindings bindings{};
    bindings.views[VIEW_render_particles] = particle_view_;
    sg_apply_pipeline(display_);
    sg_apply_bindings(&bindings);
    sg_draw(0, 6, XpbdChain::count-1);
}

void GpuXpbdChain::shutdown() {
    if (particle_view_.id) sg_destroy_view(particle_view_);
    if (multiplier_view_.id) sg_destroy_view(multiplier_view_);
    if (particles_.id) sg_destroy_buffer(particles_);
    if (multipliers_.id) sg_destroy_buffer(multipliers_);
    for (auto pipeline : {predict_, solve_, finish_, display_}) {
        if (pipeline.id) sg_destroy_pipeline(pipeline);
    }
    for (auto shader : shaders_) { if (shader.id) sg_destroy_shader(shader); }
    *this = {};
}
} // namespace fidgets
