#include "mpm_contact_relax.hpp"
#include "../../../shaders/mpm_contact_relax.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmContactRelax::setup(unsigned capacity, unsigned nodes,
                            unsigned bodies) {
  shutdown();
  if (!nodes || nodes > 262144 || !bodies || bodies > 65536 || !capacity ||
      capacity > 65536 || !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 7)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{mcr_clear_shader_desc(backend),
                                mcr_count_shader_desc(backend),
                                mcr_scale_shader_desc(backend)};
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
  if (!output_.setup(3 * capacity, "physics-state-mpm-relaxed-output") ||
      !grid_degree_.setup(nodes, "physics-state-mpm-grid-degree") ||
      !body_degree_.setup(bodies, "physics-state-mpm-body-degree")) {
    shutdown();
    return false;
  }
  capacity_ = capacity;
  return true;
}
void MpmContactRelax::shutdown() {
  prepared_pairs_ = 0;
  output_.shutdown();
  grid_degree_.shutdown();
  body_degree_.shutdown();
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
void MpmContactRelax::dispatch(unsigned kernel,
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
void MpmContactRelax::count_degrees(const Storage &pairs,
                                    const Storage &metadata,
                                    const Storage &velocities) {
  dispatch(0, {grid_degree_.view(), body_degree_.view()},
           (std::max(grid_degree_.count(), body_degree_.count()) + 127) / 128);
  dispatch(1,
           {pairs.view(), metadata.view(), grid_degree_.view(),
            body_degree_.view(), output_.view(), velocities.view()},
           (capacity_ + 127) / 128);
}
void MpmContactRelax::prepare_degrees(const Storage &pairs,
                                      const Storage &metadata,
                                      const Storage &velocities) {
  if (!capacity_ || !pairs.count() || metadata.count() != 1 ||
      pairs.buffer().id == metadata.buffer().id ||
      pairs.buffer().id == velocities.buffer().id ||
      metadata.buffer().id == velocities.buffer().id ||
      velocities.count() != 3 * body_degree_.count())
    throw std::invalid_argument("Invalid MPM degree inputs");
  for (auto *input : {&pairs, &metadata, &velocities})
    for (const auto *owned : {&output_, &grid_degree_, &body_degree_})
      if (input->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM degrees alias workspace");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  count_degrees(pairs, metadata, velocities);
  end_compute_pass();
  prepared_pairs_ = pairs.buffer().id;
}
void MpmContactRelax::relax(const Storage &pairs, const Storage &metadata,
                            const Storage &impulses,
                            const Storage &velocities) {
  if (prepared_pairs_ && prepared_pairs_ != pairs.buffer().id)
    throw std::invalid_argument("Prepared MPM degree owners changed");
  if (!capacity_ || !pairs.count() || metadata.count() != 1 ||
      impulses.count() != 3 * capacity_ ||
      velocities.count() != 3 * body_degree_.count())
    throw std::invalid_argument("Invalid MPM relaxation inputs");
  const Storage *inputs[]{&pairs, &metadata, &impulses, &velocities};
  for (unsigned i = 0; i < 4; ++i) {
    for (const auto *owned : {&output_, &grid_degree_, &body_degree_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM relaxation aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM relaxation inputs alias");
  }
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  if (!prepared_pairs_)
    count_degrees(pairs, metadata, velocities);
  dispatch(2,
           {pairs.view(), metadata.view(), grid_degree_.view(),
            body_degree_.view(), impulses.view(), output_.view()},
           (capacity_ + 127) / 128);
  end_compute_pass();
}
std::uint64_t MpmContactRelax::resident_bytes() const {
  return std::uint64_t(output_.count() + grid_degree_.count() +
                       body_degree_.count()) *
         sizeof(Record);
}
} // namespace fidgets::physics::compute
