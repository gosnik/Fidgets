#include "mpm_contact_solve.hpp"
#include "../../../shaders/mpm_contact_solve.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmContactSolve::setup(const Storage &nodes, const Storage &velocities,
                            unsigned contacts, unsigned active_nodes) {
  shutdown();
  const unsigned bodies = velocities.count() / 3;
  if (!nodes.count() || !bodies || velocities.count() != 3 * bodies ||
      nodes.buffer().id == velocities.buffer().id)
    return false;
  const std::vector<Record> zero_reactions(2 * bodies);
  if (!snapshot_.setup({&nodes, &velocities}) ||
      !boundaries_.setup(nodes.count(), bodies,active_nodes) || !pack_.setup(contacts) ||
      !exchange_.setup(contacts) ||
      !relax_.setup(contacts, nodes.count(), bodies) ||
      !reduce_.setup(contacts, nodes.count(), bodies) ||
      !apply_.setup(nodes.count(), bodies) ||
      !local_gate_.setup(1, "physics-state-mpm-solve-gate") ||
      !reaction_trial_.setup(2 * bodies, "physics-state-mpm-reaction-trial") ||
      !reactions_.setup(2 * bodies, "physics-state-mpm-boundary-reactions", zero_reactions.data())) {
    shutdown();
    return false;
  }
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{
      mcs_prepare_shader_desc(backend), mcs_merge_shader_desc(backend),
      mcs_commit_shader_desc(backend), mcs_gravity_shader_desc(backend),
      mcs_reaction_shader_desc(backend)};
  for (unsigned i = 0; i < 5; ++i) {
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
  nodes_ = &nodes;
  velocities_ = &velocities;
  nodes_id_ = nodes.buffer().id;
  velocities_id_ = velocities.buffer().id;
  return true;
}
void MpmContactSolve::shutdown() {
  snapshot_.shutdown();
  boundaries_.shutdown();
  pack_.shutdown();
  exchange_.shutdown();
  relax_.shutdown();
  reduce_.shutdown();
  apply_.shutdown();
  local_gate_.shutdown();
  reaction_trial_.shutdown();
  reactions_.shutdown();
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
  nodes_ = velocities_ = nullptr;
  nodes_id_ = velocities_id_ = gate_id_ = 0;
  solved_ = false;
}
void MpmContactSolve::validate_sources() const {
  if (!nodes_ || !velocities_ || nodes_->buffer().id != nodes_id_ ||
      velocities_->buffer().id != velocities_id_)
    throw std::invalid_argument("MPM contact sources changed");
}
void MpmContactSolve::dispatch(unsigned kernel,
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
void MpmContactSolve::solve(const Storage &geometry, const Storage &poses,
                            const Storage &shapes, const Storage &filters,
                            const Storage &properties, const Storage &materials,
                            const Storage &body_metadata,
                            const Storage &material_metadata,
                            unsigned iterations,
                            const Storage *gravity_settings) {
  validate_sources();
  if (!iterations || iterations > 32)
    throw std::invalid_argument("MPM contact iteration budget");
  const unsigned bodies = velocities_->count() / 3;
  const Storage *inputs[]{
      &geometry,   &poses,     &shapes,        &filters,
      &properties, &materials, &body_metadata, &material_metadata};
  const unsigned counts[]{2,      2 * bodies,        bodies, bodies,
                          bodies, materials.count(), 1,      1};
  for (unsigned i = 0; i < 8; ++i) {
    if (inputs[i]->count() != counts[i] ||
        (i == 5 && materials.count() < bodies))
      throw std::invalid_argument("MPM contact solve allocation");
    for (const auto *owned : std::initializer_list<const Storage *>{
             nodes_, velocities_, &grid_velocity(), &body_velocity(),
             &local_gate_, &reaction_trial_, &reactions_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM contact solve alias");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM contact solve input alias");
  }
  if (gravity_settings) {
    if (gravity_settings->count() != 1)
      throw std::invalid_argument("MPM gravity settings allocation");
    for (auto *input : inputs)
      if (input->buffer().id == gravity_settings->buffer().id)
        throw std::invalid_argument("MPM gravity settings aliases input");
    for (const auto *owned : std::initializer_list<const Storage *>{
             nodes_, velocities_, &grid_velocity(), &body_velocity(),
             &local_gate_, &reaction_trial_, &reactions_})
      if (owned->buffer().id == gravity_settings->buffer().id)
        throw std::invalid_argument("MPM gravity settings aliases state");
  }
  input_ids_[8] = gravity_settings ? gravity_settings->buffer().id : 0;
  for (unsigned i = 0; i < 8; ++i)
    input_ids_[i] = inputs[i]->buffer().id;
  solved_ = false;
  gate_id_ = 0;
  snapshot_.save();
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {body_metadata.view(), material_metadata.view(), local_gate_.view(),
            reaction_trial_.view()},
           (reaction_trial_.count() + 31) / 32);
  if (gravity_settings)
    dispatch(3,
             {body_velocity().view(), gravity_settings->view(),
              local_gate_.view(), body_metadata.view()},
             (bodies + 127) / 128);
  end_compute_pass();
  const auto &pairs =
      boundaries_.build(grid_velocity(), geometry, poses, shapes, filters,
                        body_metadata, material_metadata);
  reduce_.prepare_order(pairs, boundaries_.metadata());
  relax_.prepare_degrees(pairs, boundaries_.metadata(), body_velocity());
  for (unsigned i = 0; i < iterations; ++i) {
    pack_.pack(pairs, boundaries_.normals(), boundaries_.metadata(),
               grid_velocity(), geometry, poses, body_velocity(), properties,
               materials);
    exchange_.evaluate(pack_.contacts(), pack_.metadata());
    relax_.relax(pairs, pack_.metadata(), exchange_.output(), body_velocity());
    reduce_.reduce(pairs, pack_.metadata(), relax_.output());
    apply_.propose(grid_velocity(), poses, body_velocity(), properties,
                   reduce_.linear(), reduce_.angular(), pack_.metadata());
    apply_.merge_errors(pack_.metadata(), local_gate_);
    apply_.commit(grid_velocity(), body_velocity(), pack_.metadata(),
                  local_gate_);
    begin_compute_pass(&pass);
    dispatch(4, {reduce_.linear().view(), reduce_.angular().view(),
                 reaction_trial_.view(), pack_.metadata().view(), local_gate_.view()},
             (bodies + 127) / 128);
    end_compute_pass();
  }
  solved_ = true;
}
void MpmContactSolve::merge_errors(const Storage &world_gate) {
  validate_sources();
  if (!solved_ || world_gate.count() != 1)
    throw std::invalid_argument("MPM contact solve requires proposal");
  for (const auto *owned : std::initializer_list<const Storage *>{
           nodes_, velocities_, &grid_velocity(), &body_velocity(),
           &local_gate_, &reaction_trial_, &reactions_})
    if (world_gate.buffer().id == owned->buffer().id)
      throw std::invalid_argument("MPM contact world gate alias");
  for (auto id : input_ids_)
    if (id == world_gate.buffer().id)
      throw std::invalid_argument("MPM contact world gate aliases input");
  if (gate_id_ && gate_id_ != world_gate.buffer().id)
    throw std::invalid_argument("MPM contact gate changed");
  gate_id_ = world_gate.buffer().id;
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(1, {local_gate_.view(), world_gate.view()}, 1);
  end_compute_pass();
}
void MpmContactSolve::commit(const Storage &world_gate) {
  validate_sources();
  if (!solved_ || !gate_id_ || gate_id_ != world_gate.buffer().id)
    throw std::invalid_argument("MPM contact commit requires merged proposal");
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(2,
           {grid_velocity().view(), body_velocity().view(), nodes_->view(),
            velocities_->view(), local_gate_.view(), world_gate.view(),
            reaction_trial_.view(), reactions_.view()},
           (std::max(nodes_->count(), velocities_->count()) + 127) / 128);
  end_compute_pass();
  solved_ = false;
}
std::uint64_t MpmContactSolve::resident_bytes() const {
  return snapshot_.resident_bytes() + boundaries_.resident_bytes() +
         pack_.resident_bytes() + exchange_.resident_bytes() +
         relax_.resident_bytes() + reduce_.resident_bytes() +
         apply_.resident_bytes() + 16ull * (local_gate_.count() + reaction_trial_.count() + reactions_.count());
}
} // namespace fidgets::physics::compute
