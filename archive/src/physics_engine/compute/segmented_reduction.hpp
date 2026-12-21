#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct SegmentResult {
    // Segment descriptor: key, begin in ordered input, length, zero.
    const Storage &segments;
    // Four FP32 components, represented as their bits in a Record allocation.
    const Storage &sums;
};

// Independent workspaces permit sorting keys with Primitives, then reducing
// indexed contributions without host counts, state copies or floating atomics.
class SegmentedReduction {
  public:
    SegmentedReduction() = default;
    ~SegmentedReduction() { shutdown(); }
    SegmentedReduction(const SegmentedReduction &) = delete;
    SegmentedReduction &operator=(const SegmentedReduction &) = delete;
    bool setup(std::uint32_t capacity);
    void shutdown();
    // keys.x identifies a run, keys.y indexes values (all capacity entries are
    // addressable). Equal non-adjacent keys form separate runs; sort first for
    // reduce-by-key. metadata uses the same count/error ABI as Primitives.
    // Error results are invalid. Later calls overwrite output; setup invalidates
    // references. Inputs must not alias this workspace or each other/metadata.
    SegmentResult sum(const Storage &keys, const Storage &values, const Storage &metadata);
    std::uint32_t capacity() const { return capacity_; }
    std::uint64_t resident_bytes() const;

  private:
    struct Pair {
        Storage sums, control;
    };
    struct Level {
        std::uint32_t size = 0;
        Pair prefix, totals;
        Storage errors;
    };
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                  std::uint32_t groups);
    bool owns(sg_buffer buffer) const;
    std::uint32_t capacity_ = 0;
    Storage segments_, sums_, parameters_;
    std::vector<Level> levels_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 8> shaders_{};
    std::array<sg_pipeline, 8> pipelines_{};
};
} // namespace fidgets::physics::compute
