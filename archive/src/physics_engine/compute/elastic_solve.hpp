#pragma once
#include "../solvers/deformable.hpp"
#include "incidence_schedule.hpp"
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct ElasticInput {
    // Position.xyz / inverse mass in w; velocity.xyz / opaque bits in w.
    const Storage &positions, &velocities;
    // {dt, gravity.xyz}, {damping, max speed, max displacement, explicit load limit}, FP32.
    // The last word is used only when begin receives explicit stability bounds.
    const Storage &settings;
    // {node count, valid count, sticky errors, opaque}; topology uses all nodes.
    const Storage &metadata;
};
struct DynamicSurfaceConfig {
    unsigned capacity = 0, max_colors = 64, max_rounds = 64, max_visits = 4096;
};
struct DynamicSurfaceTargets {
    // One {node A, B, C, UINT_MAX} record per slot, or all UINT_MAX for unused.
    // Four target records per slot, with the same values as static surface targets.
    const Storage &topology, &values;
    // {node count, active slot count, sticky errors, opaque}. Preserved by solve.
    const Storage &metadata;
};
// Global colored XPBD with static internal topology and optional dynamic surfaces.
// The owning world supplies device state.
// Setup is an upload boundary; all interval methods only dispatch resident work.
class ElasticSolve {
  public:
    static constexpr unsigned max_nodes = 1u << 17, max_constraints = 1u << 18, max_colors = 256;
    ElasticSolve() = default;
    ~ElasticSolve() { shutdown(); }
    ElasticSolve(const ElasticSolve &) = delete;
    ElasticSolve &operator=(const ElasticSolve &) = delete;
    // Target slots are immutable node indices; their position/stiffness values
    // are supplied on device for each proximal solve. Repeated nodes are colored.
    bool setup(const DeformableDesc &, unsigned iterations = 12,
               const std::vector<unsigned> &target_nodes = {},
               const std::vector<std::array<unsigned, 3>> &surface_nodes = {},
               DynamicSurfaceConfig dynamic_surfaces = {}, unsigned optional_target_begin = UINT32_MAX);
    void shutdown();
    // Optional N FP32 force.xyz/0 records, consumed once into prediction.
    // Optional N summed {K,D,0,0} bounds already include effective response.
    // Requires forces and a finite settings[1].w limit in (0,1]. Dynamic nodes
    // require dt*sqrt(2*K) <= limit and dt*2*D <= limit before prediction.
    // Fixed nodes validate payloads but do not constrain the explicit timestep.
    // The owner must sum every explicit contribution and merge other domain
    // errors before commit. Implicit XPBD stiffness is not an explicit load.
    void begin(const ElasticInput &, const Storage *forces = nullptr, const Storage *stability = nullptr);
    // Inputs remain unchanged until commit. Coupling may edit working() before
    // prepare_finish; after preparation, only merge errors into metadata.
    // Repeated proximal solves restart from the SAME prediction and reset lambdas.
    // targets: one FP32 {position.xyz, stiffness} record per configured slot.
    // Slots at/after optional_target_begin accept zero stiffness as inactive,
    // ignoring the position payload; earlier slots require positive stiffness.
    // Surface slots have three distinct immutable node indices. Four records/slot:
    // FP32 {weights.xyz, stiffness}, {unit normal.xyz, plane limit},
    // {tangent position.xyz, max tangent multiplier}, UINT {active (0/1), 0, 0, 0}.
    // An inactive slot ignores its payload and applies no normal/tangent force.
    // The coupling owner supplies the friction bound from its normal reaction.
    // Dynamic topology is snapshotted and colored on the first solve of an interval.
    // Subsequent proximal solves reuse it and may refine target values. Changing
    // topology/counts takes effect at the next interval. Failures hold all history.
    void solve(const ElasticInput &, const Storage *targets = nullptr, const Storage *surfaces = nullptr,
               const DynamicSurfaceTargets *dynamic_surfaces = nullptr);
    // Validate reconstructed velocities without publishing any state.
    void prepare_finish(const ElasticInput &);
    // The owner can merge other domain errors before this final commit gate.
    void commit(const ElasticInput &);
    const Storage &working() const { return working_; }
    const Storage &prediction() const { return prediction_; }
    const Storage &multipliers() const { return multipliers_; }
    const Storage &history() const { return history_; }
    // Immutable construction metadata, not CPU mirrors of simulated state.
    const std::vector<std::vector<unsigned>> &edge_colors() const { return edge_colors_; }
    const std::vector<std::vector<unsigned>> &tet_colors() const { return tet_colors_; }
    const std::vector<std::vector<unsigned>> &target_colors() const { return target_colors_; }
    const std::vector<std::vector<unsigned>> &surface_colors() const { return surface_colors_; }
    unsigned node_count() const { return nodes_; }
    const IncidenceSchedule &dynamic_surface_schedule() const { return dynamic_schedule_; }
    std::uint64_t resident_bytes() const;

  private:
    void validate(const ElasticInput &, unsigned phase) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned, sg_view parameters = {});
    void gate(const ElasticInput &);
    void prepare_dynamic(const ElasticInput &, const DynamicSurfaceTargets &);
    unsigned nodes_ = 0, constraints_ = 0, iterations_ = 0, phase_ = 0, targets_ = 0, surfaces_ = 0;
    bool solved_ = false;
    std::array<std::uint32_t, 4> prepared_{};
    Storage working_, prediction_, proposed_velocity_, multipliers_, history_, topology_, parameters_,
        control_, empty_targets_;
    std::vector<sg_view> parameter_views_;
    std::vector<unsigned> batch_counts_;
    unsigned surface_batch_begin_ = 0;
    unsigned dynamic_batch_begin_ = 0;
    DynamicSurfaceConfig dynamic_config_{};
    IncidenceSchedule dynamic_schedule_;
    Storage dynamic_nodes_, dynamic_topology_, dynamic_meta_;
    bool dynamic_ready_ = false;
    std::array<std::uint32_t, 2> dynamic_inputs_{};
    const Storage *dynamic_colors_ = nullptr;
    std::vector<std::vector<unsigned>> edge_colors_, tet_colors_, target_colors_, surface_colors_;
    std::array<sg_shader, 11> shaders_{};
    std::array<sg_pipeline, 11> pipelines_{};
};
} // namespace fidgets::physics::compute
