#include "mpm_grain_retry.hpp"
#include "../../../shaders/mpm_grain_retry.glsl.h"
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmGrainRetry::setup(MpmGrainStep &component, const MpmGrainInput &input,
                          float dt, unsigned levels) {
  shutdown();
  const auto state = component.checkpoint_state(input);
  if (!retry_.setup(dt, levels) ||
      !root_.setup(state, "physics-state-mgs-retry-root") ||
      !attempt_gate_.setup({&input.gate}, "physics-state-mgs-retry-gate")) {
    shutdown();
    return false;
  }
  input_sources_ = component.inputs(input);
  for (unsigned i = 0; i < input_sources_.size(); ++i)
    input_ids_[i] = input_sources_[i]->buffer().id;
  Record parameters{}, zero{};
  std::memcpy(&parameters.x, &dt, 4);
  if (!parameters_.setup(1, "physics-state-mgs-retry-parameters",
                         &parameters) ||
      !inactive_.setup(1, "physics-state-mgs-retry-inactive", &zero) ||
      !clock_.setup(1, "physics-state-mgs-retry-clock", &zero)) {
    shutdown();
    return false;
  }
  const auto backend = sg_query_backend();
  const sg_shader_desc *desc[] = {mgr_prepare_shader_desc(backend),
                                  mgr_finish_shader_desc(backend)};
  for (unsigned i = 0; i < 2; ++i) {
    shaders_[i] = sg_make_shader(desc[i]);
    if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
      shutdown();
      return false;
    }
    sg_pipeline_desc p{};
    p.compute = true;
    p.shader = shaders_[i];
    p.label = desc[i]->label;
    pipelines_[i] = sg_make_pipeline(&p);
    if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
      shutdown();
      return false;
    }
  }
  component_ = &component;
  return true;
}
void MpmGrainRetry::shutdown() {
  component_ = nullptr;
  input_sources_ = {};
  input_ids_ = {};
  root_.shutdown();
  attempt_gate_.shutdown();
  retry_.shutdown();
  parameters_.shutdown();
  inactive_.shutdown();
  clock_.shutdown();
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
}
void MpmGrainRetry::dispatch(unsigned k, std::initializer_list<sg_view> views) {
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto view : views)
    b.views[i++] = view;
  sg_apply_bindings(&b);
  sg_dispatch(1, 1, 1);
  end_compute_pass();
}
void MpmGrainRetry::step(const MpmGrainInput &input, const Storage *forces) {
  if (!component_)
    throw std::logic_error("Material/grain retry requires setup");
  component_->validate(input, 0);
  const auto inputs = component_->inputs(input);
  for (unsigned i = 0; i < inputs.size(); ++i)
    if (inputs[i] != input_sources_[i] || inputs[i]->buffer().id != input_ids_[i])
      throw std::invalid_argument("Material/grain retry input changed");
  root_.save();
  retry_.begin();
  for (unsigned i = 0; i < retry_.max_attempts(); ++i) {
    retry_.prepare();
    // Inactive attempts set the shared gate before prepare. All state and
    // history commits honor it; only the gate needs its previous value back.
    attempt_gate_.save();
    dispatch(0, {retry_.attempt().view(), parameters_.view(),
                 root_.saved(input.settings).view(),
                 root_.saved(input.grains.settings).view(),
                 input.settings.view(), input.grains.settings.view(),
                 input.gate.view(), inactive_.view()});
    component_->prepare(input, forces);
    component_->merge_errors(input);
    component_->commit(input);
    retry_.finish(input.gate);
    root_.restore_if_failed(retry_.rewind());
    attempt_gate_.restore_if_failed(inactive_);
  }
  dispatch(1, {retry_.state().view(), input.gate.view(),
               input.material_metadata.view(), input.grains.metadata.view(),
               clock_.view(), input.settings.view(),
               input.grains.settings.view(), parameters_.view()});
}
std::uint64_t MpmGrainRetry::resident_bytes() const {
  return root_.resident_bytes() + attempt_gate_.resident_bytes() +
         retry_.resident_bytes() +
         16ull * (parameters_.count() + inactive_.count() + clock_.count());
}
} // namespace fidgets::physics::compute
