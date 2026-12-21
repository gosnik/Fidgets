#include "mpm_grain_bridge.hpp"
#include "../../../shaders/mpm_grain_bridge.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmGrainBridge::setup(unsigned n) {
  shutdown();
  if (!n || n > 16384 || !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
    return false;
  const auto b = sg_query_backend();
  const sg_shader_desc *desc[] = {
      mgb_prepare_shader_desc(b), mgb_geometry_shader_desc(b),
      mgb_motion_shader_desc(b), mgb_scatter_shader_desc(b),
      mgb_commit_shader_desc(b)};
  for (unsigned i = 0; i < 5; ++i) {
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
  if (!poses_.setup(2 * n, "physics-state-mgb-poses") ||
      !shapes_.setup(n, "physics-state-mgb-shapes") ||
      !properties_.setup(n, "physics-state-mgb-properties") ||
      !materials_.setup(n, "physics-state-mgb-materials") ||
      !velocities_.setup(3 * n, "physics-state-mgb-velocities") ||
      !identities_.setup(n, "physics-state-mgb-identities") ||
      !trial_.setup(2 * n, "physics-state-mgb-trial") ||
      !metadata_.setup(1, "physics-state-mgb-meta")) {
    shutdown();
    return false;
  }
  count_ = n;
  return true;
}
void MpmGrainBridge::shutdown() {
  for (auto *s : {&poses_, &shapes_, &properties_, &materials_, &velocities_,
                  &identities_, &metadata_, &trial_})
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
  count_ = motion_id_ = identity_id_ = gate_id_ = 0;
  prepared_ = false;
}
void MpmGrainBridge::dispatch(unsigned k, std::initializer_list<sg_view> views,
                              unsigned groups) {
  sg_apply_pipeline(pipelines_[k]);
  sg_bindings b{};
  unsigned i = 0;
  for (auto v : views)
    b.views[i++] = v;
  sg_apply_bindings(&b);
  sg_dispatch(groups, 1, 1);
}
void MpmGrainBridge::pack(const Storage &s, const Storage &m, const Storage &r,
                          const Storage &mat, const Storage &ids,
                          const Storage &geometry, const Storage &meta) {
  if (!count_ || s.count() != count_ || m.count() != 2 * count_ ||
      r.count() != count_ || mat.count() != 2 * count_ ||
      ids.count() != count_ || geometry.count() != 2 || meta.count() != 1)
    throw std::invalid_argument("Invalid MPM grain bridge inputs");
  prepared_ = false;
  motion_id_ = m.buffer().id;
  identity_id_ = ids.buffer().id;
  gate_id_ = 0;
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  dispatch(0, {meta.view(), shapes_.view(), metadata_.view()}, 1);
  dispatch(1,
           {s.view(), r.view(), ids.view(), geometry.view(), metadata_.view(),
            poses_.view(), shapes_.view(), m.view()},
           (count_ + 127) / 128);
  dispatch(2,
           {m.view(), mat.view(), ids.view(), metadata_.view(),
            velocities_.view(), properties_.view(), materials_.view(),
            identities_.view()},
           (count_ + 127) / 128);
  end_compute_pass();
}
void MpmGrainBridge::prepare_scatter(const Storage &v, const Storage &m,
                                     const Storage &ids, const Storage &gate) {
  if (!count_ || !motion_id_ || m.buffer().id != motion_id_ ||
      ids.buffer().id != identity_id_ || v.count() != 3 * count_ ||
      gate.count() != 1)
    throw std::invalid_argument("Changed MPM grain bridge sources");
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  dispatch(3,
           {v.view(), m.view(), ids.view(), identities_.view(),
            metadata_.view(), trial_.view(), gate.view()},
           (count_ + 127) / 128);
  end_compute_pass();
  gate_id_ = gate.buffer().id;
  prepared_ = true;
}
void MpmGrainBridge::commit(const Storage &m, const Storage &gate) {
  if (!prepared_ || m.buffer().id != motion_id_ || gate.buffer().id != gate_id_)
    throw std::logic_error("MPM grain bridge commit without matching proposal");
  sg_pass p{};
  p.compute = true;
  begin_compute_pass(&p);
  dispatch(4, {trial_.view(), m.view(), gate.view()}, (2 * count_ + 127) / 128);
  end_compute_pass();
  prepared_ = false;
}
std::uint64_t MpmGrainBridge::resident_bytes() const {
  return std::uint64_t(11 * count_ + 1) * sizeof(Record);
}
} // namespace fidgets::physics::compute
