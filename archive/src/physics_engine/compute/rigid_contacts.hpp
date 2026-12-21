#pragma once
#include "color_dispatch.hpp"
#include "constraint_schedule.hpp"

namespace fidgets::physics::compute {
struct ContactSolveConfig {
    std::uint32_t body_capacity = 0, contact_capacity = 0, max_colors = 64;
    // Experimental: freeze pose-derived contact Jacobians at begin().
    bool cache_step_derivatives = false;
    bool shader_guarded_colors = false;
};
// Colored six-DOF AVBD contact assembly, unilateral/friction projection and dual updates.
class RigidContacts {
  public:
    static constexpr std::uint32_t max_bodies = 1u << 17, max_contacts = 1u << 16;
    RigidContacts() = default;
    ~RigidContacts() { shutdown(); }
    RigidContacts(const RigidContacts &) = delete;
    RigidContacts &operator=(const RigidContacts &) = delete;
    bool setup(ContactSolveConfig, bool tiled_dual = false);
    void shutdown();
    // After ContactCache::prepare and graph build, before integration prediction.
    // Cache has 11 AoS Records/contact. Settings: alpha, beta, gamma, stick threshold (FP32).
    // The graph must describe exactly these contact edges and body writable flags.
    void begin(const Storage &poses, const Storage &cache, const Storage &settings, const ScheduleResult &,
               const Storage &schedule_diagnostics, const Storage &schedule_metadata,
               const Storage &physics_metadata);
    // The batch solver may defer publication: force lane 27 then carries each
    // body's assembly error for its combined, batch-wide acceptance gate.
    void assemble(std::uint32_t color, const Storage &poses, const Storage &properties,
                  const Storage &metadata, bool defer_publish = false, ColorDispatch work = {});
    void dual(const Storage &poses, const Storage &metadata, const Storage *active = nullptr);
    // The combined rigid solver owns the compute pass around these hooks.
    // Validate first, then prepare/dispatch/publish in that shared pass.
    void validate_dual(const Storage &poses, const Storage &metadata, const Storage *active);
    void prepare_dual(const Storage &metadata);
    void publish_dual(const Storage &metadata);
    // After rigid integration acceptance: stage accepted lambda/penalty/stick into
    // the same cache working buffer. Then call ContactCache::commit with this gate.
    void finish(const Storage &metadata, const Storage *active = nullptr);
    // Drop a private trial without writing the caller's accepted contact cache.
    void abandon() {
        metadata_id_ = 0;
        settings_ = schedule_diagnostics_ = schedule_metadata_ = adjacency_ = cache_ = nullptr;
    }
    const Storage &force_blocks() const { return forces_; }
    const Storage &selected_properties() const { return selected_; }
    const Storage &working_state() const { return state_; }
    const Storage &packed_graph() const { return graph_; }
    const Storage &adjacency() const { return *adjacency_; }
    const Storage &diagnostics() const { return errors_; }
    const Storage &inactive_activity() const { return inactive_; }
    ContactSolveConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    friend class RigidSolve;
    void dual_tiled(const Storage &poses, const Storage &metadata, const Storage &color_packed,
                    const Storage &color_errors);
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t, ColorDispatch work = {});
    void prepare(unsigned, const Storage &, ColorDispatch work = {});
    void publish(const Storage &);
    void validate(const Storage &, std::uint32_t) const;
    void validate_step(const Storage &) const;
    bool owns(sg_buffer) const;
    ContactSolveConfig config_{};
    Storage state_, graph_, forces_, selected_, errors_, inactive_, parameters_;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 9> shaders_{};
    std::array<sg_pipeline, 9> pipelines_{};
    const Storage *settings_ = nullptr, *schedule_diagnostics_ = nullptr, *schedule_metadata_ = nullptr,
                  *adjacency_ = nullptr, *cache_ = nullptr;
    std::uint32_t metadata_id_ = 0;
};
} // namespace fidgets::physics::compute
