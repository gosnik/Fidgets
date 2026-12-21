#include "fault_trace.hpp"
#include "../../../shaders/fault_trace.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool FaultTrace::setup(const Storage &clock) {
    shutdown();
    if (clock.count() != 1)
        throw std::invalid_argument("Fault trace clock allocation");
    std::array<Record, 16 * unsigned(FaultStage::count)> parameters{};
    for (unsigned i = 0; i < stages_.size(); ++i)
        parameters[16 * i] = {i + 1, 0, 0, 0};
    const std::array<Record, 2> zero{};
    if (!records_.setup(2, "physics-state-world-first-fault", zero.data()) ||
        !parameters_.setup(parameters.size(), "physics-state-world-fault-stages", parameters.data())) {
        shutdown();
        return false;
    }
    shader_ = sg_make_shader(fault_trace_shader_desc(sg_query_backend()));
    sg_pipeline_desc p{};
    p.compute = true;
    p.shader = shader_;
    p.label = "physics-first-fault";
    if (sg_query_shader_state(shader_) == SG_RESOURCESTATE_VALID)
        pipeline_ = sg_make_pipeline(&p);
    if (sg_query_pipeline_state(pipeline_) != SG_RESOURCESTATE_VALID) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < stages_.size(); ++i) {
        sg_view_desc d{};
        d.storage_buffer.buffer = parameters_.buffer();
        d.storage_buffer.offset = 256 * i;
        stages_[i] = sg_make_view(&d);
        if (sg_query_view_state(stages_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    clock_ = &clock;
    return true;
}
void FaultTrace::shutdown() {
    clock_ = nullptr;
    for (auto &v : stages_) {
        if (v.id)
            sg_destroy_view(v);
        v = {};
    }
    if (pipeline_.id)
        sg_destroy_pipeline(pipeline_);
    pipeline_ = {};
    if (shader_.id)
        sg_destroy_shader(shader_);
    shader_ = {};
    records_.shutdown();
    parameters_.shutdown();
}
void FaultTrace::capture(FaultStage stage, const Storage &metadata) {
    const unsigned i = unsigned(stage);
    if (!clock_ || clock_->count() != 1 || metadata.count() != 1 || i >= stages_.size() ||
        metadata.buffer().id == records_.buffer().id || metadata.buffer().id == parameters_.buffer().id ||
        metadata.buffer().id == clock_->buffer().id)
        throw std::invalid_argument("Fault trace input");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    sg_apply_pipeline(pipeline_);
    sg_bindings b{};
    b.views[0] = metadata.view();
    b.views[1] = clock_->view();
    b.views[2] = records_.view();
    b.views[3] = stages_[i];
    sg_apply_bindings(&b);
    sg_dispatch(1, 1, 1);
    end_compute_pass();
}
} // namespace fidgets::physics::compute
