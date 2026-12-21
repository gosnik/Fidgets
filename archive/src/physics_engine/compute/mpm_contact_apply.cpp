#include "mpm_contact_apply.hpp"
#include "../../../shaders/mpm_contact_apply.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmContactApply::setup(unsigned nodes, unsigned bodies) {
  shutdown();
  if (!nodes || nodes > 262144 || !bodies || bodies > 65536 ||
      !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{
      mca_grid_shader_desc(backend),   mca_body_shader_desc(backend),
      mca_reduce_shader_desc(backend), mca_publish_shader_desc(backend),
      mca_merge_shader_desc(backend),  mca_commit_shader_desc(backend)};
  for (unsigned i = 0; i < 6; ++i) {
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
  if (!grid_.setup(nodes, "physics-state-mpm-trial-grid") ||
      !body_.setup(3 * bodies, "physics-state-mpm-trial-body") ||
      !errors_.setup(2 * (nodes + bodies), "physics-state-mpm-apply-errors") ||
      !reduced_.setup(2 * ((nodes + bodies + 127) / 128),
                      "physics-state-mpm-apply-reduced")) {
    shutdown();
    return false;
  }
  nodes_ = nodes;
  bodies_ = bodies;
  return true;
}
void MpmContactApply::shutdown() {
  grid_.shutdown();
  body_.shutdown();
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
  nodes_ = bodies_ = 0;
  input_ids_ = {};
  gate_id_ = 0;
  proposed_ = false;
}
void MpmContactApply::dispatch(unsigned kernel,
                               std::initializer_list<sg_view> views,
                               unsigned groups) {
  sg_apply_pipeline(pipelines_[kernel]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(groups, 1, 1);
}
void MpmContactApply::propose(const Storage &nodes, const Storage &poses,
                              const Storage &velocities,
                              const Storage &properties, const Storage &linear,
                              const Storage &angular, const Storage &metadata) {
  const Storage *inputs[]{&nodes,  &poses,   &velocities, &properties,
                          &linear, &angular, &metadata};
  const unsigned counts[]{nodes_,  2 * bodies_,      3 * bodies_,
                          bodies_, nodes_ + bodies_, nodes_ + bodies_,
                          1};
  for (unsigned i = 0; i < 7; ++i) {
    if (!nodes_ || inputs[i]->count() != counts[i])
      throw std::invalid_argument("Invalid MPM trial allocation");
    for (const auto *owned : {&grid_, &body_, &errors_, &reduced_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM trial aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM trial inputs alias");
  }
  for (unsigned i = 0; i < 7; ++i)
    input_ids_[i] = inputs[i]->buffer().id;
  gate_id_ = 0;
  proposed_ = true;
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {nodes.view(), linear.view(), metadata.view(), grid_.view(),
            errors_.view()},
           (nodes_ + 127) / 128);
  dispatch(1,
           {poses.view(), velocities.view(), properties.view(), linear.view(),
            angular.view(), metadata.view(), body_.view(), errors_.view()},
           (bodies_ + 127) / 128);
  dispatch(2, {errors_.view(), reduced_.view()},
           (nodes_ + bodies_ + 127) / 128);
  dispatch(3, {reduced_.view(), metadata.view()}, 1);
  end_compute_pass();
}
void MpmContactApply::merge_errors(const Storage &metadata,
                                   const Storage &world_gate) {
  if (!proposed_ || metadata.buffer().id != input_ids_[6] ||
      world_gate.count() != 1)
    throw std::invalid_argument("MPM merge requires current proposal");
  for (auto id : input_ids_)
    if (id == world_gate.buffer().id)
      throw std::invalid_argument("MPM world gate aliases input");
  for (const auto *owned : {&grid_, &body_, &errors_, &reduced_})
    if (owned->buffer().id == world_gate.buffer().id)
      throw std::invalid_argument("MPM world gate aliases workspace");
  if (gate_id_ && gate_id_ != world_gate.buffer().id)
    throw std::invalid_argument("MPM proposal already merged to another gate");
  gate_id_ = world_gate.buffer().id;
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(4, {metadata.view(), world_gate.view()}, 1);
  end_compute_pass();
}
void MpmContactApply::commit(const Storage &nodes, const Storage &velocities,
                             const Storage &metadata,
                             const Storage &world_gate) {
  if (!proposed_ || !gate_id_ || world_gate.buffer().id != gate_id_ ||
      world_gate.count() != 1 || nodes.buffer().id != input_ids_[0] ||
      nodes.count() != nodes_ || velocities.buffer().id != input_ids_[2] ||
      velocities.count() != 3 * bodies_ ||
      metadata.buffer().id != input_ids_[6])
    throw std::invalid_argument(
        "MPM commit requires merged current proposal and original state");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(5,
           {grid_.view(), body_.view(), nodes.view(), velocities.view(),
            metadata.view(), world_gate.view()},
           (std::max(nodes_, 3 * bodies_) + 127) / 128);
  end_compute_pass();
  proposed_ = false;
}
std::uint64_t MpmContactApply::resident_bytes() const {
  return 16ull *
         (grid_.count() + body_.count() + errors_.count() + reduced_.count());
}
} // namespace fidgets::physics::compute
