#include "mpm_contact_reduce.hpp"
#include "../../../shaders/mpm_contact_reduce.glsl.h"
#include <algorithm>
#include <stdexcept>
namespace fidgets::physics::compute {
bool MpmContactReduce::setup(unsigned capacity, unsigned nodes,
                             unsigned bodies) {
  shutdown();
  if (!nodes || nodes > 262144 || !bodies || bodies > 65536 || !capacity ||
      capacity > 65536 || !sg_query_features().compute ||
      sg_query_limits().max_storage_buffer_bindings_per_stage < 7)
    return false;
  const auto backend = sg_query_backend();
  const sg_shader_desc *descs[]{
      mci_prepare_shader_desc(backend), mci_gather_shader_desc(backend),
      mci_scatter_shader_desc(backend), mci_finish_shader_desc(backend),
      mci_order_shader_desc(backend),   mci_order_save_shader_desc(backend)};
  for (unsigned i = 0; i < 6; ++i) {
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
  const Record config{nodes, bodies, capacity, 0}, empty{};
  if (!order_metadata_.setup(1, "physics-state-mpm-order-meta", &empty) ||
      !no_order_.setup(1, "physics-state-mpm-no-order", &empty) ||
      !control_.setup(1, "physics-state-mpm-reduce-control", &config) ||
      !metadata_.setup(1, "physics-state-mpm-reduce-meta") ||
      !keys_.setup(2 * capacity, "physics-state-mpm-reduce-keys") ||
      !linear_.setup(2 * capacity, "physics-state-mpm-reduce-linear") ||
      !angular_.setup(2 * capacity, "physics-state-mpm-reduce-angular") ||
      !owner_linear_.setup(nodes + bodies, "physics-state-mpm-owner-linear") ||
      !owner_angular_.setup(nodes + bodies,
                            "physics-state-mpm-owner-angular") ||
      !sorter_.setup(2 * capacity, "physics-state-mpm-contact-sort") ||
      !reduction_.setup(2 * capacity)) {
    shutdown();
    return false;
  }
  key_bits_ = 1;
  while ((1u << key_bits_) < nodes + bodies)
    ++key_bits_;
  capacity_ = capacity;
  return true;
}
void MpmContactReduce::shutdown() {
  sorted_order_ = nullptr;
  prepared_pairs_ = 0;
  order_metadata_.shutdown();
  no_order_.shutdown();
  sorter_.shutdown();
  reduction_.shutdown();
  for (auto *s :
       {&control_, &metadata_, &keys_, &linear_, &angular_, &owner_linear_,
        &owner_angular_, &order_metadata_, &no_order_})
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
  capacity_ = 0;
}
void MpmContactReduce::dispatch(unsigned kernel,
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
void MpmContactReduce::prepare_order(const Storage &pairs,
                                     const Storage &metadata) {
  if (!capacity_ || !pairs.count() || metadata.count() != 1)
    throw std::invalid_argument("Invalid MPM contact ordering inputs");
  for (auto *input : {&pairs, &metadata})
    for (const auto *owned :
         {&control_, &metadata_, &keys_, &linear_, &angular_, &owner_linear_,
          &owner_angular_, &order_metadata_, &no_order_})
      if (input->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM contact ordering aliases workspace");
  if (pairs.buffer().id == metadata.buffer().id)
    throw std::invalid_argument("MPM contact ordering inputs alias");
  sorted_order_ = nullptr;
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {metadata.view(), metadata_.view(), owner_linear_.view(),
            owner_angular_.view(), control_.view(), no_order_.view()},
           (owner_linear_.count() + 127) / 128);
  dispatch(4, {pairs.view(), metadata_.view(), keys_.view(), control_.view()},
           (capacity_ + 127) / 128);
  end_compute_pass();
  sorted_order_ = &sorter_.radix_sort(keys_, metadata_, key_bits_);
  begin_compute_pass(&pass);
  dispatch(5, {metadata_.view(), order_metadata_.view()}, 1);
  end_compute_pass();
  prepared_pairs_ = pairs.buffer().id;
}
void MpmContactReduce::reduce(const Storage &pairs, const Storage &metadata,
                              const Storage &impulses) {
  if (sorted_order_ && prepared_pairs_ != pairs.buffer().id)
    throw std::invalid_argument("Prepared MPM contact owners changed");
  if (!capacity_ || !pairs.count() || metadata.count() != 1 ||
      impulses.count() != 3 * capacity_)
    throw std::invalid_argument("Invalid MPM reduction inputs");
  const Storage *inputs[]{&pairs, &metadata, &impulses};
  for (unsigned i = 0; i < 3; ++i) {
    for (const auto *owned :
         {&control_, &metadata_, &keys_, &linear_, &angular_, &owner_linear_,
          &owner_angular_, &order_metadata_, &no_order_})
      if (inputs[i]->buffer().id == owned->buffer().id)
        throw std::invalid_argument("MPM reduction aliases workspace");
    for (unsigned j = 0; j < i; ++j)
      if (inputs[i]->buffer().id == inputs[j]->buffer().id)
        throw std::invalid_argument("MPM reduction inputs alias");
  }
  sg_pass pass{};
  pass.compute = true;
  begin_compute_pass(&pass);
  dispatch(0,
           {metadata.view(), metadata_.view(), owner_linear_.view(),
            owner_angular_.view(), control_.view(),
            (sorted_order_ ? order_metadata_ : no_order_).view()},
           (owner_linear_.count() + 127) / 128);
  dispatch(1,
           {pairs.view(), impulses.view(), metadata_.view(), keys_.view(),
            linear_.view(), angular_.view(), control_.view()},
           (capacity_ + 127) / 128);
  end_compute_pass();
  const auto &sorted = sorted_order_
                           ? *sorted_order_
                           : sorter_.radix_sort(keys_, metadata_, key_bits_);
  const Storage *values[]{&linear_, &angular_};
  const Storage *outputs[]{&owner_linear_, &owner_angular_};
  for (unsigned channel = 0; channel < 2; ++channel) {
    const auto sums = reduction_.sum(sorted, *values[channel], metadata_);
    begin_compute_pass(&pass);
    dispatch(2,
             {sums.segments.view(), sums.sums.view(), metadata_.view(),
              outputs[channel]->view()},
             (2 * capacity_ + 127) / 128);
    end_compute_pass();
  }
  begin_compute_pass(&pass);
  dispatch(3, {metadata_.view(), metadata.view()}, 1);
  end_compute_pass();
}
std::uint64_t MpmContactReduce::resident_bytes() const {
  return 16ull * (order_metadata_.count() + no_order_.count() +
                  control_.count() + metadata_.count() + keys_.count() +
                  linear_.count() + angular_.count() + owner_linear_.count() +
                  owner_angular_.count()) +
         sorter_.resident_bytes() + reduction_.resident_bytes();
}
} // namespace fidgets::physics::compute
