#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
// Resident prediction and velocity reconstruction around RigidPrimal iterations.
// Authoritative poses/velocities are committed together only after all checks.
class RigidIntegration {
  public:
    static constexpr std::uint32_t max_capacity = 1u << 17;
    ~RigidIntegration() { shutdown(); }
    RigidIntegration() = default;
    RigidIntegration(const RigidIntegration &) = delete;
    RigidIntegration &operator=(const RigidIntegration &) = delete;
    bool setup(std::uint32_t capacity);
    void shutdown();
    // current: positions then quaternions (2*capacity Records).
    // velocity: linear, angular, previous linear (3*capacity Records).
    // linear.w is integer motion mode: 0 fixed, 1 dynamic, 2 prescribed.
    // properties: mass/principal inertia, as for RigidPrimal.
    // settings: {dt, gravity.xyz}, {max angular travel, angular residual
    // tolerance, max linear speed, max angular speed}, all FP32.
    // metadata: active count, valid count, sticky errors, preserved word.
    void begin(const Storage &current, const Storage &velocity, const Storage &properties,
               const Storage &settings, const Storage &metadata);
    // Between begin/finish, solve on working() with target(). Keep authoritative
    // inputs unchanged; forward the same sticky metadata through every stage.
    void finish(const Storage &current, const Storage &velocity, const Storage &properties,
                const Storage &settings, const Storage &metadata);
    // Split finish for a shared cross-domain transaction. After preparation,
    // working state stays unchanged; only merge errors before commit.
    void prepare_finish(const Storage &current, const Storage &velocity, const Storage &properties,
                        const Storage &settings, const Storage &metadata);
    void commit(const Storage &current, const Storage &velocity, const Storage &properties,
                const Storage &settings, const Storage &metadata);
    // No publication or device wait; a later begin replaces private working data.
    void abandon() {
        prepared_ = {};
        velocity_ready_ = false;
    }
    const Storage &working() const { return working_; }
    const Storage &target() const { return target_; }
    // capacity per-body records plus a private global gate at the end.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint32_t capacity() const { return capacity_; }
    std::uint64_t resident_bytes() const;

  private:
    void validate(const Storage &, const Storage &, const Storage &, const Storage &, const Storage &) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t);
    void gate(const Storage &metadata, bool reduce);
    std::uint32_t capacity_ = 0;
    std::array<std::uint32_t, 5> prepared_{};
    bool velocity_ready_ = false;
    Storage working_, target_, proposed_velocity_, diagnostics_, parameters_;
    std::vector<Storage> errors_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 5> shaders_{};
    std::array<sg_pipeline, 5> pipelines_{};
};
} // namespace fidgets::physics::compute
