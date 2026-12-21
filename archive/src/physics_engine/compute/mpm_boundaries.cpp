#include "mpm_boundaries.hpp"
#include "../../../shaders/mpm_boundaries.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmBoundaryCandidates::setup(unsigned nodes, unsigned bodies, unsigned active_nodes) {
  shutdown();
  if (!nodes || nodes > 262144 || !bodies ||
      std::uint64_t(active_nodes ? active_nodes : nodes) * bodies > Primitives::max_capacity ||
      !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{mb_prepare_shader_desc(backend),
                                mb_candidates_shader_desc(backend), mb_active_reset_shader_desc(backend), mb_active_shader_desc(backend)};
  for (unsigned i = 0; i < 4; ++i) {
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
  active_capacity_ = active_nodes ? std::min(active_nodes,nodes) : nodes;
  const unsigned count = active_capacity_ * bodies;
  const Record params{active_capacity_<nodes?1u:0u,active_capacity_,0,0};
  if(!parameters_.setup(1,"physics-state-mpm-boundary-parameters",&params)||
     !active_meta_.setup(1,"physics-state-mpm-active-meta") ||
     !active_input_.setup(nodes,"physics-state-mpm-active-input") ||
     !active_compact_.setup(nodes,"physics-state-mpm-active-compact")){shutdown();return false;}
  if (!pairs_.setup(count, "physics-state-mpm-boundary-pairs") ||
      !normals_.setup(count, "physics-state-mpm-boundary-normals") ||
      !metadata_.setup(1, "physics-state-mpm-boundary-meta") ||
      !compact_.setup(count, "physics-state-mpm-boundary-compact")) {
    shutdown();
    return false;
  }
  nodes_ = nodes;
  bodies_ = bodies;
  return true;
}
void MpmBoundaryCandidates::shutdown() {
  pairs_.shutdown();
  normals_.shutdown();
  metadata_.shutdown();
  compact_.shutdown();active_compact_.shutdown();active_input_.shutdown();active_meta_.shutdown();parameters_.shutdown();active_capacity_=0;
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
}
void MpmBoundaryCandidates::dispatch(unsigned kernel,
                                     std::initializer_list<sg_view> views,
                                     unsigned count) {
  sg_apply_pipeline(pipelines_[kernel]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(count, 1, 1);
}
const Storage &
MpmBoundaryCandidates::build(const Storage &nodes, const Storage &geometry,
                             const Storage &poses, const Storage &shapes,
                             const Storage &filters, const Storage &body_meta,
                             const Storage &material_meta) {
  if (!nodes_ || nodes.count() != nodes_ || geometry.count() != 2 ||
      poses.count() != 2 * bodies_ || shapes.count() != bodies_ ||
      filters.count() != bodies_ || body_meta.count() != 1 ||
      material_meta.count() != 1)
    throw std::invalid_argument("Invalid MPM boundary allocations");
  const Storage *input[]{&nodes,   &geometry,  &poses,        &shapes,
                         &filters, &body_meta, &material_meta};
  for (unsigned i = 0; i < 7; ++i) {
    for (const auto *owned : {&pairs_, &normals_, &metadata_})
      if (input[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM boundary input aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (input[i]->buffer().id == input[j]->buffer().id)
        throw std::invalid_argument("MPM boundary inputs alias");
  }
  sg_pass pass{};
  pass.compute = true;
  const Storage *active=&nodes;
  if(active_capacity_<nodes_) {
    begin_compute_pass(&pass);
    dispatch(2,{nodes.view(),active_meta_.view(),material_meta.view()},1);
    dispatch(3,{nodes.view(),active_input_.view(),active_meta_.view()},(nodes_+127)/128);
    end_compute_pass();
    active=&active_compact_.compact(active_input_,active_meta_);
  }
  begin_compute_pass(&pass);
  dispatch(0,
           {body_meta.view(), material_meta.view(), geometry.view(),
            poses.view(), metadata_.view(), nodes.view(),active_meta_.view(),parameters_.view()},
           1);
  dispatch(1,
           {active->view(), geometry.view(), poses.view(), shapes.view(),
            filters.view(), metadata_.view(), pairs_.view(), normals_.view()},
           (active_capacity_ * bodies_ + 127) / 128);
  end_compute_pass();
  return compact_.compact(pairs_, metadata_);
}
std::uint64_t MpmBoundaryCandidates::resident_bytes() const {
  return std::uint64_t(pairs_.count() + normals_.count() + metadata_.count()) *
             16 +
         compact_.resident_bytes()+active_compact_.resident_bytes()+16ull*(active_input_.count()+active_meta_.count()+parameters_.count());
}
} // namespace fidgets::physics::compute
