#include "mpm_grain_step.hpp"
#include "../../../shaders/mpm_grain_step.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmGrainStep::setup(MpmGrainConfig config, const Storage &motion) {
  shutdown();
  if (!config.contact_iterations || config.contact_iterations > 32 ||
      motion.count() != 2 * config.grains.grain_capacity)
    return false;
  if (!motion_.setup({&motion}) || !material_.setup(config.material) ||
      !bridge_.setup(config.grains.grain_capacity) ||
      !contacts_.setup(material_.velocities(), bridge_.velocities(),
                       config.material_contacts) ||
      !grains_.setup(config.grains)) {
    shutdown();
    return false;
  }
  std::vector<Record> zeros(config.material.grid_nodes);
  if (!zero_.setup(config.material.grid_nodes, "physics-state-mgs-zero",
                   zeros.data()) ||
      !settings_.setup(2, "physics-state-mgs-settings") ||
      !metadata_.setup(1, "physics-state-mgs-meta")) {
    shutdown();
    return false;
  }
  const auto b = sg_query_backend();
  const sg_shader_desc *desc[] = {mgs_prepare_shader_desc(b),
                                  mgs_merge_shader_desc(b),
                                  mgs_publish_shader_desc(b)};
  for (unsigned i = 0; i < 3; ++i) {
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
  config_ = config;
  motion_id_ = motion.buffer().id;
  return true;
}
void MpmGrainStep::shutdown() {
  grains_.shutdown();
  contacts_.shutdown();
  bridge_.shutdown();
  material_.shutdown();
  motion_.shutdown();
  zero_.shutdown();
  settings_.shutdown();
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
  config_ = {};
  motion_id_ = phase_ = 0;
  ids_ = {};
}
std::array<const Storage *, 14>
MpmGrainStep::inputs(const MpmGrainInput &v) const {
  return {&v.points,
          &v.grid,
          &v.settings,
          &v.finish,
          &v.material_metadata,
          &v.gate,
          &v.grains.spheres,
          &v.grains.motion,
          &v.grains.rotation,
          &v.grains.materials,
          &v.grains.identities,
          &v.grains.filters,
          &v.grains.settings,
          &v.grains.metadata};
}
void MpmGrainStep::validate(const MpmGrainInput &v, unsigned phase) const {
  if (!motion_id_ || phase_ != phase ||
      v.grains.motion.buffer().id != motion_id_)
    throw std::logic_error("MPM grain stage order/source changed");
  const auto in = inputs(v);
  const auto n = config_.grains.grain_capacity;
  const unsigned counts[] = {9 * config_.material.particles,
                             2,
                             1,
                             1,
                             1,
                             1,
                             n,
                             2 * n,
                             n,
                             2 * n,
                             n,
                             n,
                             2,
                             1};
  for (unsigned i = 0; i < in.size(); ++i) {
    if (in[i]->count() != counts[i] || (phase && in[i]->buffer().id != ids_[i]))
      throw std::invalid_argument("MPM grain input allocation changed");
    for (const auto *owned :
         {&material_.velocities(), &material_.grid(), &material_.proposed(),
          &material_.metadata(), &bridge_.poses(), &bridge_.shapes(),
          &bridge_.properties(), &bridge_.materials(), &bridge_.velocities(),
          &bridge_.metadata(), &contacts_.grid_velocity(),
          &contacts_.body_velocity(), &contacts_.metadata(),
          &grains_.proposed(), &grains_.accumulated(),
          static_cast<const Storage *>(&zero_),
          static_cast<const Storage *>(&settings_),
          static_cast<const Storage *>(&metadata_)})
      if (in[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM grain input aliases workspace");
    for (unsigned k = 0; k < i; ++k)
      if (in[i]->buffer().id == in[k]->buffer().id)
        throw std::invalid_argument("MPM grain aliased inputs");
  }
}
DemGrainInput MpmGrainStep::trial(const MpmGrainInput &v) const {
  const auto &g = v.grains;
  return {g.spheres,    motion_.saved(g.motion),
          g.rotation,   g.materials,
          g.identities, g.filters,
          settings_,    metadata_};
}
void MpmGrainStep::dispatch(unsigned k, std::initializer_list<sg_view> views,
                            unsigned groups) {
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(groups, 1, 1);
  end_compute_pass();
}
void MpmGrainStep::prepare(const MpmGrainInput &v, const Storage *external) {
  validate(v, 0);
  const auto in = inputs(v);
  for (unsigned i = 0; i < in.size(); ++i)
    ids_[i] = in[i]->buffer().id;
  motion_.save();
  dispatch(0,
           {v.settings.view(), v.finish.view(), v.grains.settings.view(),
            v.grains.metadata.view(), settings_.view(), metadata_.view(),
            v.gate.view()},
           1);
  material_.scatter(v.points, v.grid, v.settings, v.material_metadata);
  material_.update_grid(v.settings, zero_);
  const auto g = trial(v);
  bridge_.pack(g.spheres, g.motion, g.rotation, g.materials, g.identities,
               v.grid, g.metadata);
  contacts_.solve(v.grid, bridge_.poses(), bridge_.shapes(), g.filters,
                  bridge_.properties(), bridge_.materials(), bridge_.metadata(),
                  material_.metadata(), config_.contact_iterations,
                  &v.settings);
  contacts_.merge_errors(v.gate);
  bridge_.prepare_scatter(contacts_.body_velocity(), g.motion, g.identities,
                          v.gate);
  bridge_.commit(g.motion, v.gate);
  grains_.prepare(g, external);
  material_.reconstruct(v.points, v.grid, v.settings, v.finish,
                        &contacts_.grid_velocity());
  phase_ = 1;
}
void MpmGrainStep::merge_errors(const MpmGrainInput &v) {
  validate(v, 1);
  material_.merge_errors(v.gate);
  contacts_.merge_errors(v.gate);
  dispatch(1, {metadata_.view(), v.gate.view()}, 1);
  phase_ = 2;
}
void MpmGrainStep::commit(const MpmGrainInput &v) {
  validate(v, 2);
  const auto g = trial(v);
  // Another participant may merge an error after our merge phase.
  dispatch(1, {metadata_.view(), v.gate.view()}, 1);
  grains_.commit(g);
  contacts_.commit(v.gate);
  material_.commit(v.points, v.gate);
  dispatch(2,
           {g.motion.view(), v.grains.motion.view(), v.gate.view(),
            metadata_.view(), v.grains.metadata.view()},
           (2 * config_.grains.grain_capacity + 127) / 128);
  phase_ = 0;
  ids_ = {};
}
std::vector<const Storage *>
MpmGrainStep::checkpoint_state(const MpmGrainInput &v) const {
  validate(v, 0);
  return {&v.points,
          &v.material_metadata,
          &v.gate,
          &v.grains.spheres,
          &v.grains.motion,
          &v.grains.rotation,
          &v.grains.metadata,
          &v.settings,
          &v.finish,
          &v.grains.settings,
          &contacts_.boundary_reactions(),
          &grains_.history(),
          &grains_.history_keys(),
          &grains_.history_sorted(),
          &grains_.history_metadata()};
}
std::uint64_t MpmGrainStep::resident_bytes() const {
  return material_.resident_bytes() + bridge_.resident_bytes() +
         contacts_.resident_bytes() + grains_.resident_bytes() +
         motion_.resident_bytes() +
         16ull * (zero_.count() + settings_.count() + metadata_.count());
}
} // namespace fidgets::physics::compute
