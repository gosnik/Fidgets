#include "retry_schedule.hpp"
#include "../../../shaders/retry_schedule.glsl.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
bool RetrySchedule::setup(float dt, unsigned levels, unsigned mask) {
    shutdown();
    const float smallest = std::ldexp(dt, -int(std::min(levels, 6u)));
    if (levels > 6 || !std::isfinite(dt) || dt <= 0 || !std::isfinite(dt * dt) || !(smallest * smallest > 0))
        throw std::invalid_argument("Retry timestep/range");
    Record p{0, levels, mask, 0};
    std::memcpy(&p.x, &dt, 4);
    const Record zero[2]{};
    if (!parameters_.setup(1, "physics-state-retry-parameters", &p) ||
        !state_.setup(2, "physics-state-retry-state", zero) ||
        !attempt_.setup(2, "physics-state-retry-attempt", zero) ||
        !rewind_.setup(1, "physics-state-retry-rewind", zero)) {
        shutdown();
        return false;
    }
    const auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {retry_begin_shader_desc(b), retry_prepare_shader_desc(b),
                                     retry_finish_shader_desc(b)};
    for (unsigned i = 0; i < 3; ++i) {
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
    max_attempts_ = (1u << (levels + 1)) - 1;
    return true;
}
void RetrySchedule::shutdown() {
    max_attempts_ = submitted_ = 0;
    begun_ = prepared_ = false;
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
    parameters_.shutdown();
    state_.shutdown();
    attempt_.shutdown();
    rewind_.shutdown();
}
void RetrySchedule::dispatch(unsigned k, std::initializer_list<sg_view> views) {
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(1, 1, 1);
    end_compute_pass();
}
void RetrySchedule::begin() {
    if (!max_attempts_ || prepared_)
        throw std::logic_error("Retry begin phase");
    dispatch(0, {state_.view(), attempt_.view(), rewind_.view()});
    begun_ = true;
    submitted_ = 0;
}
void RetrySchedule::prepare() {
    if (!begun_ || prepared_ || submitted_ >= max_attempts_)
        throw std::logic_error("Retry prepare phase/budget");
    dispatch(1, {state_.view(), parameters_.view(), attempt_.view(), rewind_.view()});
    prepared_ = true;
}
void RetrySchedule::finish(const Storage &metadata) {
    if (!prepared_)
        throw std::logic_error("Retry finish phase");
    if (metadata.count() != 1)
        throw std::invalid_argument("Retry metadata allocation");
    for (const auto *s : {&parameters_, &state_, &attempt_, &rewind_})
        if (s->buffer().id == metadata.buffer().id)
            throw std::invalid_argument("Retry metadata alias");
    dispatch(2, {state_.view(), parameters_.view(), attempt_.view(), rewind_.view(), metadata.view()});
    prepared_ = false;
    ++submitted_;
}
} // namespace fidgets::physics::compute
