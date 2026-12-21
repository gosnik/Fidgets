#pragma once
#include "record.hpp"
#include "compute_batch.hpp"
#include "sokol_gfx.h"
#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace fidgets::physics::compute {

// Shared std430/WGSL ABI. Records: key, payload, unsigned value, predicate.
// Metadata: input count, output count/scan total, sticky error bits, reserved.
enum Error : std::uint32_t {
    capacity_exceeded = 1,
    sum_overflow = 2,
    invalid_index = 4,
    nonfinite_value = 8,
    nonfinite_sum = 16,
    invalid_bounds = 32,
    pair_capacity_exceeded = 64,
    traversal_budget_exceeded = 128,
    unsupported_proxy = 256,
    contact_capacity_exceeded = 512,
    unsupported_pair = 1024,
    manifold_capacity_exceeded = 2048,
    inconsistent_manifold = 4096,
    invalid_rigid_state = 8192,
    non_spd_block = 16384,
    rigid_step_exceeded = 32768,
    rigid_residual_exceeded = 65536,
    angular_prediction_failed = 131072,
    schedule_budget_exceeded = 262144,
    invalid_elastic_state = 524288,
    elastic_step_exceeded = 1048576,
    interface_residual_exceeded = 2097152,
    invalid_dem_state = 4194304,
    dem_step_exceeded = 8388608,
    invalid_mpm_state = 16777216,
    mpm_step_exceeded = 33554432
};

// An explicitly owned device allocation. Creation/upload is a setup/edit boundary;
// algorithms below neither allocate nor upload state. Destroy before sg_shutdown.
class Storage {
  public:
    Storage() = default;
    ~Storage() { shutdown(); }
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    Storage(Storage &&other) noexcept;
    Storage &operator=(Storage &&other) noexcept;
    bool setup(std::uint32_t count, const char *label, const Record *initial = nullptr,
               bool indirect = false);
    bool setup_upload(std::uint32_t count, const char *label);
    void shutdown();
    sg_buffer buffer() const { return buffer_; }
    sg_view view() const { return view_; }
    std::uint32_t count() const { return count_; }
    const char *label() const { return label_.c_str(); }

  private:
    bool allocate(std::uint32_t count, const char *label, sg_buffer_desc desc);
    sg_buffer buffer_{};
    sg_view view_{};
    std::uint32_t count_ = 0;
    std::string label_;
};

class Primitives {
  public:
    static constexpr std::uint32_t workgroup_size = 128;
    static constexpr std::uint32_t max_capacity = 1u << 20;
    Primitives() = default;
    ~Primitives() { shutdown(); }
    Primitives(const Primitives &) = delete;
    Primitives &operator=(const Primitives &) = delete;
    // Give coexisting workspaces distinct labels for capture/profiling tools.
    bool setup(std::uint32_t capacity, const char *label_prefix = "physics-state-primitives");
    void shutdown();
    // Call outside a Sokol pass; these enqueue their own compute pass, not a commit.
    // input has capacity records; metadata has one Record, produced/edited on GPU.
    // All results are invalid when metadata.z != 0. Errors persist until an explicit reset.
    // References remain allocated until setup/shutdown, but later calls reuse scratch/output.
    const Storage &exclusive_scan(const Storage &input, const Storage &metadata);
    const Storage &compact(const Storage &input, const Storage &metadata);
    const Storage &radix_sort(const Storage &input, const Storage &metadata, unsigned key_bits = 32);
    // Feed a generated output count into the next operation without host observation.
    void use_output_count(const Storage &metadata);
    std::uint32_t capacity() const { return capacity_; }
    std::uint64_t resident_bytes() const;

  private:
    struct Level {
        std::uint32_t size = 0;
        Storage prefix, totals;
    };
    void validate(const Storage &input, const Storage &metadata) const;
    void validate_metadata(const Storage &metadata) const;
    void prepare(const Storage &metadata);
    void scan(const Storage &input, const Storage &metadata, std::uint32_t mode, std::uint32_t bit);
    void scatter(const Storage &input, const Storage &output, const Storage &metadata, std::uint32_t mode,
                 std::uint32_t bit);
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameter_slot,
                  std::uint32_t groups);
    std::uint32_t capacity_ = 0;
    Storage values_, output_[2], parameters_;
    std::vector<sg_view> parameter_views_;
    std::vector<Level> levels_;
    std::array<sg_shader, 12> shaders_{};
    std::array<sg_pipeline, 12> pipelines_{};
};
} // namespace fidgets::physics::compute
