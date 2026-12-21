#include "mpm_contact_pack.hpp"
#include "../../../shaders/mpm_contact_pack.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmContactPack::setup(unsigned capacity) {
  shutdown();
  if (!capacity || capacity > 65536 || !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 7)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{mcp_prepare_shader_desc(backend),
                                mcp_grid_shader_desc(backend),
                                mcp_body_shader_desc(backend)};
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
  if (!contacts_.setup(8 * capacity, "physics-state-mpm-packed-contacts") ||
      !metadata_.setup(1, "physics-state-mpm-packed-meta")) {
    shutdown();
    return false;
  }
  capacity_ = capacity;
  return true;
}
void MpmContactPack::shutdown() {
  contacts_.shutdown();
  metadata_.shutdown();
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
void MpmContactPack::dispatch(unsigned kernel,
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
void MpmContactPack::pack(const Storage &pairs, const Storage &normals,
                          const Storage &discovery, const Storage &nodes,
                          const Storage &geometry, const Storage &poses,
                          const Storage &velocities, const Storage &properties,
                          const Storage &materials) {
  const unsigned bodies = properties.count();
  if (!capacity_ || !pairs.count() || !normals.count() ||
      discovery.count() != 1 || !nodes.count() || geometry.count() != 2 ||
      !bodies || poses.count() != 2 * bodies ||
      velocities.count() != 3 * bodies || materials.count() < bodies)
    throw std::invalid_argument("Invalid MPM contact packing allocations");
  const Storage *inputs[]{&pairs,      &normals,    &discovery,
                          &nodes,      &geometry,   &poses,
                          &velocities, &properties, &materials};
  for (unsigned i = 0; i < 9; ++i) {
    for (const auto *owned : {&contacts_, &metadata_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM contact packing aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM contact packing inputs alias");
  }
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0, {discovery.view(), metadata_.view(), contacts_.view()}, 1);
  dispatch(1,
           {pairs.view(), normals.view(), nodes.view(), geometry.view(),
            metadata_.view(), contacts_.view()},
           (capacity_ + 127) / 128);
  dispatch(2,
           {pairs.view(), poses.view(), velocities.view(), properties.view(),
            materials.view(), metadata_.view(), contacts_.view()},
           (capacity_ + 127) / 128);
  end_compute_pass();
}
std::uint64_t MpmContactPack::resident_bytes() const {
  return std::uint64_t(contacts_.count() + metadata_.count()) * sizeof(Record);
}
} // namespace fidgets::physics::compute
