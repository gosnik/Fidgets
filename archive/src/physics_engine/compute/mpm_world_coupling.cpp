#include "mpm_world_coupling.hpp"
#include "../../../shaders/mpm_world_coupling.glsl.h"
namespace fidgets::physics::compute {
bool MpmWorldCoupling::setup(MpmTransferConfig c, unsigned b, unsigned g,
                             unsigned contacts, unsigned iterations) {
  shutdown();
  if (!b || !g || !iterations || iterations > 32)
    return false;
  bodies_ = b;
  grains_ = g;
  iterations_ = iterations;
  const unsigned n = b + g;
  if (!material_.setup(c) || !bridge_.setup(g)) {
    shutdown();
    return false;
  }
  bool ok = true;
  auto allocate = [&](Storage &s, unsigned count, const char *label) {
    ok = s.setup(count, label) && ok;
  };
  allocate(poses_, 2 * n, "physics-state-mwc-poses");
  allocate(shapes_, n, "physics-state-mwc-shapes");
  allocate(properties_, n, "physics-state-mwc-properties");
  allocate(materials_, n, "physics-state-mwc-materials");
  allocate(filters_, n, "physics-state-mwc-filters");
  allocate(velocity_, 3 * n, "physics-state-mwc-velocity");
  allocate(metadata_, 1, "physics-state-mwc-meta");
  allocate(impulses_, c.grid_nodes, "physics-state-mwc-impulses");
  allocate(body_velocity_, 3 * b, "physics-state-mwc-body-trial");
  allocate(grain_motion_, 2 * g, "physics-state-mwc-grain-trial");
  allocate(rigid_settings_, 2, "physics-state-mwc-rigid-settings");
  allocate(grain_settings_, 2, "physics-state-mwc-grain-settings");
  // Retained offsets and their bounds limit one common grab translation.
  std::vector<Record> patch(c.particles + 3);
  ok = pointer_patch_.setup(patch.size(), "physics-state-mwc-pointer-patch",
                            patch.data()) &&
       ok;
  Record empty[6]{};
  ok = empty_pointer_.setup(6, "physics-state-mwc-empty-pointer", empty) && ok;
  for (unsigned i = 0; i < 3; ++i) {
    Record p{i + 1, 0, 0, 0};
    ok = parameters_[i].setup(1, "physics-state-mwc-parameters", &p) && ok;
  }
  if (!ok || !contacts_.setup(material_.velocities(), velocity_, contacts,
                              std::min(c.grid_nodes, 27 * c.particles))) {
    shutdown();
    return false;
  }
  auto backend = sg_query_backend();
  const sg_shader_desc *descs[] = {
      mwc_concat_shader_desc(backend),  mwc_prepare_shader_desc(backend),
      mwc_scatter_shader_desc(backend), mwc_publish_shader_desc(backend),
      mwc_pointer_shader_desc(backend), mwc_patch_shader_desc(backend)};
  for (unsigned i = 0; i < 6; ++i) {
    shaders_[i] = sg_make_shader(descs[i]);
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
  return true;
}
void MpmWorldCoupling::shutdown() {
  contacts_.shutdown();
  bridge_.shutdown();
  material_.shutdown();
  for (auto *s :
       {&poses_, &shapes_, &properties_, &materials_, &filters_, &velocity_,
        &metadata_, &impulses_, &body_velocity_, &grain_motion_,
        &rigid_settings_, &grain_settings_, &empty_pointer_, &pointer_patch_})
    s->shutdown();
  for (auto &s : parameters_)
    s.shutdown();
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
  bodies_ = grains_ = iterations_ = 0;
}
void MpmWorldCoupling::dispatch(unsigned k,
                                std::initializer_list<sg_view> views,
                                unsigned count) {
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch((count + 127) / 128, 1, 1);
  end_compute_pass();
}
void MpmWorldCoupling::concat(const Storage &a, const Storage &b,
                              const Storage &out, unsigned planes) {
  dispatch(0, {a.view(), b.view(), out.view(), parameters_[planes - 1].view()},
           out.count());
}
void MpmWorldCoupling::prepare(const Storage &points, const Storage &grid,
                               const Storage &settings, const Storage &finish,
                               const Storage &material_meta,
                               const RigidGrainInput &v,
                               const Storage *pointer) {
  const auto &g = v.grains;
  const auto &r = v.rigid;
  bridge_.pack(g.spheres, g.motion, g.rotation, g.materials, g.identities, grid,
               g.metadata);
  concat(r.poses, bridge_.poses(), poses_, 2);
  concat(v.body_shapes, bridge_.shapes(), shapes_, 1);
  concat(r.properties, bridge_.properties(), properties_, 1);
  concat(v.body_materials, bridge_.materials(), materials_, 1);
  concat(v.body_filters, g.filters, filters_, 1);
  concat(r.velocities, bridge_.velocities(), velocity_, 3);
  dispatch(1,
           {r.metadata.view(), g.metadata.view(), bridge_.metadata().view(),
            r.integration_settings.view(), g.settings.view(), metadata_.view(),
            rigid_settings_.view(), grain_settings_.view()},
           1);
  material_.scatter(points, grid, settings, material_meta);
  dispatch(5,
           {points.view(), grid.view(),
            (pointer ? *pointer : empty_pointer_).view(),
            pointer_patch_.view()},
           1);
  dispatch(4,
           {points.view(), grid.view(), settings.view(),
            (pointer ? *pointer : empty_pointer_).view(), impulses_.view(),
            pointer_patch_.view()},
           impulses_.count());
  material_.update_grid(settings, impulses_);
  contacts_.solve(grid, poses_, shapes_, filters_, properties_, materials_,
                  metadata_, material_.metadata(), iterations_, &settings);
  contacts_.merge_errors(r.metadata);
  dispatch(2,
           {contacts_.body_velocity().view(), g.motion.view(),
            body_velocity_.view(), grain_motion_.view(),
            r.integration_settings.view()},
           std::max(3 * bodies_, 2 * grains_));
  material_.reconstruct(points, grid, settings, finish,
                        &contacts_.grid_velocity());
  merge_errors(r.metadata);
}
void MpmWorldCoupling::merge_errors(const Storage &gate) {
  contacts_.merge_errors(gate);
  material_.merge_errors(gate);
}
void MpmWorldCoupling::commit(const Storage &points, const Storage &motion,
                              const Storage &velocities, const Storage &gate) {
  merge_errors(gate);
  contacts_.commit(gate);
  material_.commit(points, gate);
  dispatch(3, {grain_motion_.view(), motion.view(), gate.view()},
           motion.count());
  dispatch(3, {body_velocity_.view(), velocities.view(), gate.view()},
           velocities.count());
}
std::uint64_t MpmWorldCoupling::resident_bytes() const {
  std::uint64_t n = 0;
  for (auto *s :
       {&poses_, &shapes_, &properties_, &materials_, &filters_, &velocity_,
        &metadata_, &impulses_, &body_velocity_, &grain_motion_,
        &rigid_settings_, &grain_settings_, &empty_pointer_, &pointer_patch_})
    n += s->count();
  return 16 * (n + 3) + material_.resident_bytes() + bridge_.resident_bytes() +
         contacts_.resident_bytes();
}
} // namespace fidgets::physics::compute
