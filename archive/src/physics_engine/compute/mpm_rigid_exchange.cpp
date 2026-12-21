#include "mpm_rigid_exchange.hpp"
#include "../../../shaders/mpm_rigid_exchange.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmRigidExchangeStage::setup(unsigned capacity) {
  shutdown();
  if (!capacity || capacity > 65536 || !sg_query_features().compute)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[] = {mpm_exchange_shader_desc(backend),
                                   mpm_exchange_reduce_shader_desc(backend),
                                   mpm_exchange_publish_shader_desc(backend)};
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
  if (!output_.setup(3 * capacity, "physics-state-mpm-exchange-output") ||
      !errors_.setup(capacity, "physics-state-mpm-exchange-errors") ||
      !reduced_.setup((capacity + 127) / 128,
                      "physics-state-mpm-exchange-reduced")) {
    shutdown();
    return false;
  }
  capacity_ = capacity;
  return true;
}
void MpmRigidExchangeStage::shutdown() {
  output_.shutdown();
  errors_.shutdown();
  reduced_.shutdown();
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
  capacity_ = 0;
}
void MpmRigidExchangeStage::dispatch(unsigned kernel,
                                     std::initializer_list<sg_view> views,
                                     unsigned n) {
  sg_apply_pipeline(pipelines_[kernel]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(n, 1, 1);
}
void MpmRigidExchangeStage::evaluate(const Storage &contacts,
                                     const Storage &metadata) {
  if (!capacity_ || contacts.count() != 8 * capacity_ ||
      metadata.count() != 1 || contacts.buffer().id == metadata.buffer().id)
    throw std::invalid_argument("Invalid MPM rigid exchange inputs");
  for (const auto *input : {&contacts, &metadata})
    for (const auto *owned : {&output_, &errors_, &reduced_})
      if (input->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM exchange input aliases workspace");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {contacts.view(), metadata.view(), output_.view(), errors_.view()},
           (capacity_ + 127) / 128);
  dispatch(1, {errors_.view(), reduced_.view()}, (capacity_ + 127) / 128);
  dispatch(2, {reduced_.view(), metadata.view()}, 1);
  end_compute_pass();
}
std::uint64_t MpmRigidExchangeStage::resident_bytes() const {
  return std::uint64_t(output_.count() + errors_.count() + reduced_.count()) *
         sizeof(Record);
}
} // namespace fidgets::physics::compute
