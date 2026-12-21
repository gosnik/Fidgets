#pragma once
#include "primitives.hpp"
#include "segmented_reduction.hpp"
namespace fidgets::physics::compute {
class MpmContactReduce {
public:
  MpmContactReduce() = default;
  ~MpmContactReduce() { shutdown(); }
  MpmContactReduce(const MpmContactReduce &) = delete;
  MpmContactReduce &operator=(const MpmContactReduce &) = delete;
  bool setup(unsigned contacts, unsigned nodes, unsigned bodies);
  void shutdown();
  // Freeze contact ownership for one solve; impulses may change between reductions.
  // Call again whenever the pair list changes. Errors/counts remain GPU-validated.
  void prepare_order(const Storage &pairs, const Storage &metadata);
  void reduce(const Storage &pairs, const Storage &exchange_metadata,
              const Storage &relaxed_impulses);
  // G grid owners followed by B rigid owners. Linear w: grid normal impulse
  // or rigid dissipation lower bound. Angular w: prescribed boundary work.
  const Storage &linear() const { return owner_linear_; }
  const Storage &angular() const { return owner_angular_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned capacity_ = 0, key_bits_ = 1;
  const Storage *sorted_order_ = nullptr;
  unsigned prepared_pairs_ = 0;
  Storage order_metadata_, no_order_;
  Storage control_, metadata_, keys_, linear_, angular_, owner_linear_,
      owner_angular_;
  Primitives sorter_;
  SegmentedReduction reduction_;
  std::array<sg_shader, 6> shaders_{};
  std::array<sg_pipeline, 6> pipelines_{};
};
} // namespace fidgets::physics::compute
