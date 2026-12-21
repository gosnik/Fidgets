#include "mpm_rigid_step.hpp"
#include "../../../shaders/mpm_rigid_step.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmRigidStep::setup(MpmRigidConfig config, const Storage &velocity,
                         const Record *history) {
  shutdown();
  if (!config.contact_iterations || config.contact_iterations > 32 ||
      velocity.count() != 3 * config.rigid.body_capacity)
    return false;
  if (!material_.setup(config.material) ||
      !contacts_.setup(material_.velocities(), velocity,
                       config.contact_capacity) ||
      !rigid_.setup(config.rigid, history)) {
    shutdown();
    return false;
  }
  std::vector<Record> zero(config.material.grid_nodes);
  if (!zero_impulses_.setup(config.material.grid_nodes,
                            "physics-state-mpm-rigid-zero-impulses",
                            zero.data())) {
    shutdown();
    return false;
  }
  if (!body_metadata_.setup(1, "physics-state-mpm-rigid-body-meta") ||
      !integration_settings_.setup(2,
                                   "physics-state-mpm-rigid-trial-settings")) {
    shutdown();
    return false;
  }
  clock_shader_ = sg_make_shader(mrs_clock_shader_desc(sg_query_backend()));
  if (sg_query_shader_state(clock_shader_) != SG_RESOURCESTATE_VALID) {
    shutdown();
    return false;
  }
  sg_pipeline_desc p{};
  p.compute = true;
  p.shader = clock_shader_;
  p.label = "mpm-rigid-common-clock";
  clock_pipeline_ = sg_make_pipeline(&p);
  if (sg_query_pipeline_state(clock_pipeline_) != SG_RESOURCESTATE_VALID) {
    shutdown();
    return false;
  }
  config_ = config;
  velocity_id_ = velocity.buffer().id;
  return true;
}
void MpmRigidStep::shutdown() {
  rigid_.shutdown();
  contacts_.shutdown();
  material_.shutdown();
  zero_impulses_.shutdown();
  body_metadata_.shutdown();
  integration_settings_.shutdown();
  if (clock_pipeline_.id)
    sg_destroy_pipeline(clock_pipeline_);
  if (clock_shader_.id)
    sg_destroy_shader(clock_shader_);
  clock_pipeline_ = {};
  clock_shader_ = {};
  config_ = {};
  velocity_id_ = phase_ = 0;
  input_ids_ = {};
}
std::array<const Storage *, 21>
MpmRigidStep::inputs(const MpmRigidInput &v) const {
  return {&v.points,
          &v.grid,
          &v.settings,
          &v.finish,
          &v.material_metadata,
          &v.body_shapes,
          &v.body_filters,
          &v.body_materials,
          &v.rigid.poses,
          &v.rigid.velocities,
          &v.rigid.properties,
          &v.rigid.joint_edges,
          &v.rigid.joint_definitions,
          &v.rigid.joint_metadata,
          &v.rigid.contact_cache,
          &v.rigid.contact_metadata,
          &v.rigid.integration_settings,
          &v.rigid.primal_settings,
          &v.rigid.joint_settings,
          &v.rigid.contact_settings,
          &v.rigid.metadata};
}
void MpmRigidStep::validate(const MpmRigidInput &v, unsigned phase) const {
  if (!velocity_id_ || phase_ != phase ||
      v.rigid.velocities.buffer().id != velocity_id_)
    throw std::logic_error("MPM rigid interval stage order or source changed");
  const auto in = inputs(v);
  const auto b = config_.rigid.body_capacity, j = config_.rigid.joint_capacity,
             c = config_.rigid.contact_capacity;
  const unsigned sizes[]{9 * config_.material.particles,
                         2,
                         1,
                         1,
                         1,
                         b,
                         b,
                         v.body_materials.count(),
                         2 * b,
                         3 * b,
                         b,
                         j,
                         3 * j,
                         1,
                         11 * c,
                         1,
                         2,
                         1,
                         1,
                         1,
                         1};
  for (unsigned i = 0; i < in.size(); ++i) {
    if (in[i]->count() != sizes[i] || (i == 7 && in[i]->count() < b))
      throw std::invalid_argument("MPM rigid interval allocation");
    if (phase && in[i]->buffer().id != input_ids_[i])
      throw std::invalid_argument("MPM rigid interval input changed");
    for (unsigned k = 0; k < i; ++k)
      if (in[i]->buffer().id == in[k]->buffer().id)
        throw std::invalid_argument("MPM rigid interval input aliases");
    for (const auto *owned :
         {&material_.velocities(), &material_.grid(), &material_.proposed(),
          &material_.metadata(), &contacts_.grid_velocity(),
          &contacts_.body_velocity(), &contacts_.metadata(), &rigid_.working(),
          static_cast<const Storage *>(&zero_impulses_)})
      if (in[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument(
            "MPM rigid interval input aliases workspace");
  }
}
RigidSolveInput MpmRigidStep::trial_input(const MpmRigidInput &v) const {
  auto r = v.rigid;
  return {r.poses,           contacts_.body_velocity(), r.properties,
          r.joint_edges,     r.joint_definitions,       r.joint_metadata,
          r.contact_cache,   r.contact_metadata,        integration_settings_,
          r.primal_settings, r.joint_settings,          r.contact_settings,
          r.metadata};
}
void MpmRigidStep::prepare(const MpmRigidInput &v) {
  validate(v, 0);
  const auto in = inputs(v);
  for (unsigned i = 0; i < in.size(); ++i)
    input_ids_[i] = in[i]->buffer().id;
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  sg_apply_pipeline(clock_pipeline_);
  sg_bindings b{};
  b.views[0] = v.settings.view();
  b.views[1] = v.rigid.integration_settings.view();
  b.views[2] = v.rigid.metadata.view();
  b.views[3] = body_metadata_.view();
  b.views[4] = integration_settings_.view();
  sg_apply_bindings(&b);
  sg_dispatch(1, 1, 1);
  end_compute_pass();
  material_.scatter(v.points, v.grid, v.settings, v.material_metadata);
  material_.update_grid(v.settings, zero_impulses_);
  contacts_.solve(v.grid, v.rigid.poses, v.body_shapes, v.body_filters,
                  v.rigid.properties, v.body_materials, body_metadata_,
                  material_.metadata(), config_.contact_iterations,
                  &v.settings);
  const auto r = trial_input(v);
  rigid_.prepare_step(r);
  material_.reconstruct(v.points, v.grid, v.settings, v.finish,
                        &contacts_.grid_velocity());
  phase_ = 1;
}
void MpmRigidStep::merge_errors(const MpmRigidInput &v) {
  validate(v, 1);
  contacts_.merge_errors(v.rigid.metadata);
  material_.merge_errors(v.rigid.metadata);
  phase_ = 2;
}
void MpmRigidStep::commit(const MpmRigidInput &v) {
  validate(v, 2);
  rigid_.commit(trial_input(v));
  contacts_.commit(v.rigid.metadata);
  material_.commit(v.points, v.rigid.metadata);
  phase_ = 0;
  input_ids_ = {};
}
std::uint64_t MpmRigidStep::resident_bytes() const {
  return material_.resident_bytes() + contacts_.resident_bytes() +
         rigid_.resident_bytes() +
         16ull * (zero_impulses_.count() + body_metadata_.count() +
                  integration_settings_.count());
}
} // namespace fidgets::physics::compute
