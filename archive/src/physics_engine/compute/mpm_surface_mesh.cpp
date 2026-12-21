#include "mpm_surface_mesh.hpp"
#include "../../../shaders/mpm_surface_mesh.glsl.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmSurfaceMesh::setup(std::array<unsigned, 3> dimensions, float isovalue) {
  shutdown();
  std::uint64_t nodes = 1, cells = 1;
  for (unsigned n : dimensions) {
    if (n < 2 || n > 128)
      return false;
    nodes *= n;
    cells *= n - 1;
  }
  if (nodes > 262144 || cells * 72 > Primitives::max_capacity ||
      !std::isfinite(isovalue) || isovalue <= 0 ||
      !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 7)
    return false;
  const unsigned capacity = unsigned(cells * 12);
  Record settings[2]{{dimensions[0], dimensions[1], dimensions[2], capacity},
                     {}};
  std::memcpy(&settings[1].x, &isovalue, 4);
  if (!settings_.setup(2, "physics-state-mpm-mesh-settings", settings) ||
      !metadata_.setup(1, "physics-state-mpm-mesh-metadata") ||
      !triangles_data_.setup(6 * capacity,
                             "physics-state-mpm-mesh-uncompacted") ||
      !flags_.setup(capacity, "physics-state-mpm-mesh-flags") ||
      !vertices_.setup(6 * capacity, "physics-state-mpm-mesh-vertices") ||
      !compaction_.setup(capacity, "physics-state-mpm-mesh-compaction")) {
    shutdown();
    return false;
  }
  const auto b = sg_query_backend();
  const sg_shader_desc *descs[]{
      msm_begin_shader_desc(b), msm_extract_shader_desc(b),
      msm_errors_shader_desc(b), msm_pack_shader_desc(b)};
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
  nodes_ = unsigned(nodes);
  triangles_ = capacity;
  return true;
}
void MpmSurfaceMesh::shutdown() {
  nodes_ = triangles_ = 0;
  compaction_.shutdown();
  for (auto *s :
       {&settings_, &metadata_, &triangles_data_, &flags_, &vertices_})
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
}
void MpmSurfaceMesh::dispatch(unsigned k, std::initializer_list<sg_view> views,
                              unsigned n) {
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(n, 1, 1);
}
void MpmSurfaceMesh::build(const Storage &field, const Storage &metadata,
                           const Storage &geometry) {
  if (!nodes_ || field.count() != nodes_ || metadata.count() != 1 ||
      geometry.count() != 3)
    throw std::invalid_argument("Invalid material surface mesh inputs");
  const Storage *inputs[]{&field, &metadata, &geometry};
  for (unsigned i = 0; i < 3; ++i) {
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("Surface mesh inputs alias");
    for (const auto *s :
         {&settings_, &metadata_, &triangles_data_, &flags_, &vertices_})
      if (inputs[i]->buffer().id == s->buffer().id)
        throw std::invalid_argument("Surface mesh workspace alias");
  }
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  dispatch(
      0, {metadata_.view(), settings_.view(), metadata.view(), geometry.view()},
      1);
  dispatch(1,
           {field.view(), geometry.view(), settings_.view(),
            triangles_data_.view(), flags_.view(), metadata_.view()},
           (triangles_ / 2 + 127) / 128);
  dispatch(2, {flags_.view(), metadata_.view()}, (triangles_ + 127) / 128);
  end_compute_pass();
  const auto &selected = compaction_.compact(flags_, metadata_);
  begin_compute_pass(&p);
  dispatch(3,
           {triangles_data_.view(), selected.view(), vertices_.view(),
            metadata_.view()},
           (triangles_ + 127) / 128);
  end_compute_pass();
}
std::uint64_t MpmSurfaceMesh::resident_bytes() const {
  return std::uint64_t(settings_.count() + metadata_.count() +
                       triangles_data_.count() + flags_.count() +
                       vertices_.count()) *
             sizeof(Record) +
         compaction_.resident_bytes();
}
} // namespace fidgets::physics::compute
