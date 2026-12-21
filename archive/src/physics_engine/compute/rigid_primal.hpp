#pragma once
#include "color_dispatch.hpp"
#include "primitives.hpp"

namespace fidgets::physics::compute {
// One AVBD rigid primal iteration: world inertia + supplied force Hessian/gradient,
// coupled 6-DOF solve, Cayley pose correction, and batch-wide checked commit.
// Inertial prediction, force assembly, dual history and velocities are separate stages.
class RigidPrimal {
  public:
    static constexpr std::uint32_t max_capacity = 1u << 17;
    RigidPrimal() = default;
    ~RigidPrimal() { shutdown(); }
    RigidPrimal(const RigidPrimal &) = delete;
    RigidPrimal &operator=(const RigidPrimal &) = delete;
    bool setup(std::uint32_t capacity);
    void shutdown();
    // current/target: exact 2*capacity Records, positions then quaternions xyzw.
    // properties: mass, principal inertia xyz, FP32. Zero mass preserves the body.
    // forces: 7 SoA Records/body. Scalar lanes 0..20 are row-major lower H6x6;
    // 21..26 are the six gradient components. Lane 27 is ignored.
    // step: one FP32 Record {dt, maximum linear correction, maximum angular
    // correction, relative residual tolerance}; device writers may update it.
    // metadata: active body count, valid output count, sticky errors, preserved.
    // No allocations, transfers, waits or commit. Call outside a Sokol pass.
    void solve(const Storage &current, const Storage &target, const Storage &properties,
               const Storage &forces, const Storage &step, const Storage &metadata, ColorDispatch work = {});
    // Per-body {relative residual, linear correction norm, angular correction
    // norm, integer error}. Diagnostic floats are only meaningful for valid blocks.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint32_t capacity() const { return capacity_; }
    std::uint64_t resident_bytes() const;

  private:
    bool owns(sg_buffer buffer) const;
    void dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                  std::uint32_t groups, ColorDispatch work = {});
    std::uint32_t capacity_ = 0;
    Storage proposed_, diagnostics_, parameters_;
    std::vector<Storage> errors_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 5> shaders_{};
    std::array<sg_pipeline, 5> pipelines_{};
};
} // namespace fidgets::physics::compute
