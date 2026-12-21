#include "mpm_surface_field.hpp"
#include "../../../shaders/mpm_surface_field.glsl.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmSurfaceField::setup(unsigned particles, MpmSurfaceGrid grid) {
  shutdown();
  std::uint64_t count = 1;
  for (unsigned n : grid.size) {
    if (n < 2 || n > 128)
      return false;
    count *= n;
  }
  if (!particles || particles > 65536 || count > 262144 ||
      count * particles > (1u << 24) || !std::isfinite(grid.spacing) ||
      grid.spacing <= 0 || !std::isfinite(grid.support) || grid.support <= 0 ||
      !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 5)
    return false;
  const float origin[]{grid.origin.x, grid.origin.y, grid.origin.z};
  for (unsigned i = 0; i < 3; ++i)
    if (!std::isfinite(origin[i]) ||
        !std::isfinite(origin[i] + grid.spacing * float(grid.size[i] - 1)))
      return false;
  const double h = grid.support;
  const float kernel[]{float(315 / (64 * 3.14159265358979323846 * h * h * h)),
                       float(6 / (h * h)), float(h * h), 0};
  for (unsigned i = 0; i < 3; ++i)
    if (!std::isfinite(kernel[i]) || kernel[i] <= 0)
      return false;
  Record data[3];
  const float location[]{origin[0], origin[1], origin[2], grid.spacing};
  std::memcpy(&data[0], location, 16);
  data[1] = {grid.size[0], grid.size[1], grid.size[2], particles};
  std::memcpy(&data[2], kernel, 16);
  if (!field_.setup(unsigned(count), "physics-state-mpm-surface-field") ||
      !metadata_.setup(1, "physics-state-mpm-surface-metadata") ||
      !geometry_.setup(3, "physics-state-mpm-surface-geometry", data)) {
    shutdown();
    return false;
  }
  const auto b = sg_query_backend();
  const sg_shader_desc *descs[]{msf_begin_shader_desc(b),
                                msf_build_shader_desc(b),
                                msf_finish_shader_desc(b)};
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
  particles_ = particles;
  return true;
}
void MpmSurfaceField::shutdown() {
  particles_ = 0;
  field_.shutdown();
  metadata_.shutdown();
  geometry_.shutdown();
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
void MpmSurfaceField::dispatch(unsigned k, std::initializer_list<sg_view> views,
                               unsigned n) {
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(n, 1, 1);
}
void MpmSurfaceField::build(const Storage &points, const Storage &material) {
  if (!particles_ || points.count() != 9 * particles_ ||
      material.count() != 1 || points.buffer().id == material.buffer().id)
    throw std::invalid_argument("Invalid MPM surface field inputs");
  for (const auto *input : {&points, &material})
    for (const auto *owned : {&field_, &metadata_, &geometry_})
      if (input->buffer().id == owned->buffer().id)
        throw std::invalid_argument(
            "MPM surface field input aliases workspace");
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  dispatch(0, {metadata_.view(), geometry_.view(), material.view()}, 1);
  dispatch(1,
           {points.view(), material.view(), geometry_.view(), field_.view(),
            metadata_.view()},
           (field_.count() + 127) / 128);
  dispatch(2, {field_.view(), metadata_.view()}, (field_.count() + 127) / 128);
  end_compute_pass();
}
std::uint64_t MpmSurfaceField::resident_bytes() const {
  return std::uint64_t(field_.count() + metadata_.count() + geometry_.count()) *
         sizeof(Record);
}
} // namespace fidgets::physics::compute
