#pragma once
#include "color_dispatch.hpp"
#include "constraint_schedule.hpp"
namespace fidgets::physics::compute {
struct JointConfig {
    std::uint32_t body_capacity = 0, joint_capacity = 0, max_colors = 64;
    // Experimental: freeze pose-derived constraint Jacobians at begin().
    // Disabled by default because this changes nonlinear convergence.
    bool cache_step_derivatives = false;
    bool shader_guarded_colors = false;
};
// Colored six-DOF AVBD joints and distance springs with resident gather and history.
class RigidJoints {
  public:
    static constexpr std::uint32_t max_bodies = 1u << 17, max_joints = 1u << 16;
    ~RigidJoints() { shutdown(); }
    RigidJoints() = default;
    RigidJoints(const RigidJoints &) = delete;
    RigidJoints &operator=(const RigidJoints &) = delete;
    // Optional explicit checkpoint/creation history: five Records per joint.
    bool setup(JointConfig, const Record *history = nullptr);
    void shutdown();
    // Edges {bodyA,bodyB,nonzero generation,opaque}; fixed world anchors use a
    // fixed body. Definitions: three AoS Records/joint {rA.xyz,stiffnessLin},
    // {rB.xyz,stiffnessAng}, {torqueArm,fracture,0,0}. +inf means hard/unbreakable.
    // Distance springs share the graph: {rA.xyz,finite stiffness}, {rB.xyz,rest},
    // {0,0,integer kind=1,0}. Rest must be resolved at creation and nonnegative.
    // They carry no multiplier/penalty history and perform no dual update.
    // settings {alpha,betaLin,betaAng,gamma}, FP32. Call after a matching schedule
    // build, before inertial prediction. All topology/settings stay fixed until commit.
    void begin(const Storage &poses, const Storage &edges, const Storage &definitions,
               const Storage &settings, const ScheduleResult &schedule, const Storage &schedule_diagnostics,
               const Storage &schedule_metadata, const Storage &metadata);
    // For each bounded color: assemble then RigidPrimal::solve using the outputs.
    // The original properties are never mutated. Unselected output masses are zero.
    // The batch solver may defer publication: force lane 27 then carries each
    // body's assembly error for its combined, batch-wide acceptance gate.
    void assemble(std::uint32_t color, const Storage &poses, const Storage &properties,
                  const Storage &metadata, bool defer_publish = false, ColorDispatch work = {});
    // Optional RigidActivity state preserves trial/accepted history when both
    // constraint endpoints are asleep. Null keeps the historic behavior.
    void dual(const Storage &poses, const Storage &metadata, const Storage *active = nullptr);
    // The combined rigid solver owns the compute pass around these hooks.
    // Validate first, then prepare/dispatch/publish in that shared pass.
    void validate_dual(const Storage &poses, const Storage &metadata, const Storage *active);
    void prepare_dual(const Storage &metadata);
    void publish_dual(const Storage &metadata);
    // Call after rigid integration finish. Failed steps preserve committed history.
    void commit(const Storage &metadata, const Storage *active = nullptr);
    // Discard submission bookkeeping; accepted history and sticky errors stay intact.
    void abandon() {
        metadata_id_ = 0;
        settings_ = schedule_diagnostics_ = schedule_metadata_ = adjacency_ = nullptr;
    }
    const Storage &force_blocks() const { return forces_; }
    const Storage &selected_properties() const { return selected_; }
    const Storage &history() const { return history_; }
    const Storage &working_state() const { return state_; }
    const Storage &packed_graph() const { return graph_; }
    const Storage &adjacency() const { return *adjacency_; }
    const Storage &diagnostics() const { return errors_; }
    const Storage &inactive_activity() const { return inactive_; }
    JointConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t, ColorDispatch work = {});
    void prepare(unsigned, const Storage &metadata, ColorDispatch work = {});
    void publish(const Storage &metadata);
    void validate(const Storage &, std::uint32_t) const;
    void validate_step(const Storage &) const;
    bool owns(sg_buffer) const;
    JointConfig config_{};
    Storage state_, history_, graph_, forces_, selected_, errors_, inactive_, parameters_;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 9> shaders_{};
    std::array<sg_pipeline, 9> pipelines_{};
    const Storage *settings_ = nullptr, *schedule_diagnostics_ = nullptr, *schedule_metadata_ = nullptr,
                  *adjacency_ = nullptr;
    std::uint32_t metadata_id_ = 0;
};
} // namespace fidgets::physics::compute
