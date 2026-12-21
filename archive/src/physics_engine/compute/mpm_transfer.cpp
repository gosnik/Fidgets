#include "mpm_transfer.hpp"
#include "../../../shaders/mpm_transfer.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool MpmTransfer::setup(MpmTransferConfig c) {
  shutdown();
  if (!c.particles || c.particles > 65536 || !c.grid_nodes ||
      c.grid_nodes > 262144 || 27u * c.particles > Primitives::max_capacity ||
      !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{mpm_gate_shader_desc(backend),
                                mpm_scatter_shader_desc(backend),
                                mpm_clear_shader_desc(backend),
                                mpm_gather_shader_desc(backend),
                                mpm_grid_update_shader_desc(backend),
                                mpm_reconstruct_shader_desc(backend),
                                mpm_reconstruct_gate_shader_desc(backend),
                                mpm_commit_shader_desc(backend),
                                mpm_merge_error_shader_desc(backend)};
  for (unsigned i = 0; i < 9; ++i) {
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
  const bool ok =
      keys_.setup(27 * c.particles, "physics-state-mpm-transfer-keys") &&
      values_.setup(27 * c.particles, "physics-state-mpm-transfer-values") &&
      grid_.setup(c.grid_nodes, "physics-state-mpm-transfer-grid") &&
      metadata_.setup(1, "physics-state-mpm-transfer-meta") &&
      velocities_.setup(c.grid_nodes, "physics-state-mpm-transfer-velocity") &&
      proposed_.setup(9 * c.particles, "physics-state-mpm-proposed") &&
      particle_errors_.setup(c.particles,
                             "physics-state-mpm-particle-errors") &&
      sort_.setup(27 * c.particles, "physics-state-mpm-transfer-sort") &&
      reduce_.setup(27 * c.particles);
  if (!ok) {
    shutdown();
    return false;
  }
  config_ = c;
  return true;
}
void MpmTransfer::shutdown() {
  sort_.shutdown();
  reduce_.shutdown();
  keys_.shutdown();
  values_.shutdown();
  grid_.shutdown();
  metadata_.shutdown();
  velocities_.shutdown();
  settings_id_ = points_id_ = geometry_id_ = 0;
  updated_ = reconstructed_ = false;
  proposed_.shutdown();
  particle_errors_.shutdown();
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
  config_ = {};
}
void MpmTransfer::dispatch(unsigned kernel,
                           std::initializer_list<sg_view> views, unsigned n) {
  sg_apply_pipeline(pipelines_[kernel]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(n, 1, 1);
}
void MpmTransfer::scatter(const Storage &points, const Storage &geometry,
                          const Storage &settings, const Storage &input) {
  if (!config_.particles || points.count() != 9 * config_.particles ||
      geometry.count() != 2 || settings.count() != 1 || input.count() != 1)
    throw std::invalid_argument("Invalid MPM transfer allocations");
  const Storage *inputs[]{&points, &geometry, &settings, &input};
  for (unsigned i = 0; i < 4; ++i) {
    for (auto *owned : {&keys_, &values_, &grid_, &metadata_, &velocities_,
                        &proposed_, &particle_errors_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM transfer input aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM transfer inputs alias");
  }
  settings_id_ = settings.buffer().id;
  points_id_ = points.buffer().id;
  geometry_id_ = geometry.buffer().id;
  updated_ = reconstructed_ = false;
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {points.view(), geometry.view(), settings.view(), input.view(),
            metadata_.view(), grid_.view()},
           1);
  dispatch(1,
           {points.view(), geometry.view(), settings.view(), metadata_.view(),
            keys_.view(), values_.view()},
           groups(config_.particles));
  dispatch(2, {grid_.view()}, groups(config_.grid_nodes));
  end_compute_pass();
  const auto &sorted = sort_.radix_sort(keys_, metadata_);
  const auto reduced = reduce_.sum(sorted, values_, metadata_);
  begin_compute_pass(&pass);
  dispatch(3,
           {reduced.segments.view(), reduced.sums.view(), metadata_.view(),
            grid_.view()},
           groups(27 * config_.particles));
  end_compute_pass();
}
void MpmTransfer::update_grid(const Storage &settings,
                              const Storage &impulses) {
  if (!config_.particles || !settings_id_ ||
      settings.buffer().id != settings_id_ || settings.count() != 1 ||
      impulses.count() != config_.grid_nodes)
    throw std::invalid_argument(
        "Invalid MPM grid update inputs or stage order");
  for (const auto *owned : {&keys_, &values_, &grid_, &metadata_, &velocities_,
                            &proposed_, &particle_errors_})
    if (impulses.buffer().id == owned->buffer().id)
      throw std::invalid_argument("MPM grid impulse aliases workspace");
  if (impulses.buffer().id == settings.buffer().id)
    throw std::invalid_argument("MPM impulse/settings alias");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(4,
           {grid_.view(), settings.view(), impulses.view(), metadata_.view(),
            velocities_.view()},
           groups(config_.grid_nodes));
  end_compute_pass();
  updated_ = true;
  reconstructed_ = false;
}
void MpmTransfer::reconstruct(const Storage &points, const Storage &geometry,
                              const Storage &settings, const Storage &finish,
                              const Storage *contact_velocity) {
  if (!updated_ || points.buffer().id != points_id_ ||
      geometry.buffer().id != geometry_id_ ||
      settings.buffer().id != settings_id_ || finish.count() != 1)
    throw std::invalid_argument(
        "Invalid MPM reconstruction inputs or stage order");
  for (const auto *owned : {&keys_, &values_, &grid_, &metadata_, &velocities_,
                            &proposed_, &particle_errors_})
    if (finish.buffer().id == owned->buffer().id)
      throw std::invalid_argument("MPM finish input aliases workspace");
  for (const auto *input : {&points, &geometry, &settings})
    if (finish.buffer().id == input->buffer().id)
      throw std::invalid_argument("MPM finish input aliases other input");
  const Storage &velocity = contact_velocity ? *contact_velocity : velocities_;
  if (contact_velocity) {
    if (velocity.count() != config_.grid_nodes)
      throw std::invalid_argument("MPM contact grid allocation");
    for (const auto *other : {&points, &geometry, &settings, &finish,
                              static_cast<const Storage *>(&keys_),
                              static_cast<const Storage *>(&values_),
                              static_cast<const Storage *>(&grid_),
                              static_cast<const Storage *>(&metadata_),
                              static_cast<const Storage *>(&proposed_),
                              static_cast<const Storage *>(&particle_errors_)})
      if (velocity.buffer().id == other->buffer().id)
        throw std::invalid_argument(
            "MPM contact grid aliases reconstruction state");
  }
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(5,
           {points.view(), geometry.view(), settings.view(), velocity.view(),
            finish.view(), metadata_.view(), proposed_.view(),
            particle_errors_.view()},
           groups(config_.particles));
  dispatch(6, {particle_errors_.view(), metadata_.view()},
           groups(config_.particles));
  end_compute_pass();
  reconstructed_ = true;
}
void MpmTransfer::merge_errors(const Storage &gate) {
  if (!reconstructed_ || gate.count() != 1)
    throw std::invalid_argument(
        "Invalid MPM error merge inputs or stage order");
  for (const auto *owned : {&keys_, &values_, &grid_, &metadata_, &velocities_,
                            &proposed_, &particle_errors_})
    if (gate.buffer().id == owned->buffer().id)
      throw std::invalid_argument("MPM common gate aliases workspace");
  if (gate.buffer().id == points_id_ || gate.buffer().id == settings_id_ ||
      gate.buffer().id == geometry_id_)
    throw std::invalid_argument("MPM common gate aliases interval input");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(8, {metadata_.view(), gate.view()}, 1);
  end_compute_pass();
}
void MpmTransfer::commit(const Storage &points, const Storage &gate) {
  if (!reconstructed_ || points.buffer().id != points_id_ || gate.count() != 1)
    throw std::invalid_argument("Invalid MPM commit inputs or stage order");
  for (const auto *owned : {&keys_, &values_, &grid_, &metadata_, &velocities_,
                            &proposed_, &particle_errors_})
    if (gate.buffer().id == owned->buffer().id)
      throw std::invalid_argument("MPM world gate aliases workspace");
  if (gate.buffer().id == points_id_)
    throw std::invalid_argument("MPM world gate aliases particles");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(7, {points.view(), proposed_.view(), metadata_.view(), gate.view()},
           groups(9 * config_.particles));
  end_compute_pass();
  settings_id_ = points_id_ = geometry_id_ = 0;
  updated_ = reconstructed_ = false;
}
std::uint64_t MpmTransfer::resident_bytes() const {
  return std::uint64_t(keys_.count() + values_.count() + grid_.count() +
                       metadata_.count() + velocities_.count() +
                       proposed_.count() + particle_errors_.count()) *
             sizeof(Record) +
         sort_.resident_bytes() + reduce_.resident_bytes();
}
} // namespace fidgets::physics::compute
