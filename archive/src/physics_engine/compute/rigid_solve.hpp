#pragma once
#include "color_dispatch.hpp"
#include "rigid_contacts.hpp"
#include "rigid_integration.hpp"
#include "rigid_joints.hpp"
#include "rigid_primal.hpp"
#include "rigid_color.hpp"

namespace fidgets::physics::compute {
struct RigidSolveConfig {
    std::uint32_t body_capacity = 0, joint_capacity = 0, contact_capacity = 0;
    std::uint32_t max_colors = 64, max_rounds = 64, iterations = 16;
    // Opt-in experiment. Each begin()/retry refreshes its cached Jacobians.
    bool cache_step_derivatives = false;
    // Reuse an exactly matched device-resident union graph and coloring.
    bool cache_topology = false;
    // 0 disables fused solving; otherwise the bounded fused body tier limit.
    std::uint32_t fused_body_limit = 512;
    // Keep island workgroups and the combined constraint dual kernel separately
    // switchable for A/B comparisons and conservative fallbacks.
    bool parallel_islands = false;
    bool parallel_constraints = false;
    bool reuse_iteration_pack = true;
    // Full-domain rigid worlds with no authored joints. Every contact must have a dynamic endpoint.
    bool partition_contacts = false;
    // Compile a pointer-capable tile fallback with canonical joint equations.
    bool pointer_tiles = false;
    // Validated fused contact-tile workgroup batch size (1, 2, or 4).
    std::uint32_t iterations_per_dispatch = 1;
    ColorDispatchPolicy color_dispatch = ColorDispatchPolicy::automatic;
    // Immutable scene guarantee. The prepare kernel rejects a nonempty joint input.
    bool contact_graph_is_union = false;
    // Native GL: run all iterations of a contact-only world of at
    // most 256 bodies in one workgroup and one dispatch. Other worlds fall back.
    bool resident_iterations = false;
    // With resident_iterations, evaluate each color's contact arcs one per lane.
    // Reassociates the per-body sums: trajectories agree within rounding only.
    bool spread_contacts = false;
};
struct RigidSolveInput {
    const Storage &poses, &velocities, &properties;
    const Storage &joint_edges, &joint_definitions, &joint_metadata;
    const Storage &contact_cache, &contact_metadata;
    const Storage &integration_settings, &primal_settings, &joint_settings, &contact_settings;
    const Storage &metadata;
    const Storage *active = nullptr; // Optional resident RigidActivity compact domain.
    bool indirect_active = true;
};
// A complete rigid integration interval with joint and contact contributions
// assembled at the same pose, under one device-colored union graph.
class RigidSolve {
  public:
    RigidSolve() = default;
    ~RigidSolve() { shutdown(); }
    RigidSolve(const RigidSolve &) = delete;
    RigidSolve &operator=(const RigidSolve &) = delete;
    bool setup(RigidSolveConfig, const Record *joint_history = nullptr);
    void shutdown();
    // Joint/contact metadata: {active bodies, active constraints, sticky error, opaque}.
    // Input metadata is preserved except the common physics metadata's valid count/error.
    // Contact cache is ContactCache::working(), after prepare; call its commit()
    // after this method. Contact history and joint history change only on acceptance.
    // Counts and body properties derive the union graph entirely on device. No
    // allocation, upload, readback, wait or frame commit occurs during step().
    void step(const RigidSolveInput &);
    // Run the configured interval, leaving publication to the shared commit gate.
    void prepare_step(const RigidSolveInput &);
    // Staged form: predict once, iterate repeatedly with optional resident
    // unary force/Hessian blocks (7N records), prepare velocities, merge other
    // domain failures, then publish state and both constraint histories.
    void begin(const RigidSolveInput &);
    void iterate(const RigidSolveInput &, const Storage *external_forces = nullptr);
    void prepare_finish(const RigidSolveInput &);
    void commit(const RigidSolveInput &);
    // Discard a private iterate without publishing motion or constraint history.
    // This resets submission bookkeeping only; errors remain sticky in caller metadata.
    void abandon() {
        integration_.abandon();
        joints_.abandon();
        contacts_.abandon();
        phase_ = 0;
        inputs_ = {};
        iterated_ = false;
    }
    const Storage &working() const { return integration_.working(); }
    const Storage &joint_history() const { return joints_.history(); }
    const Storage &graph_metadata() const { return union_meta_; }
    const Storage &graph_diagnostics() const { return union_schedule_.diagnostics(); }
    const Storage &union_edges() const { return edges_; }
    const Storage &combined_forces() const { return forces_; }
    const Storage &selected_properties() const { return selected_; }
    RigidSolveConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    void iterate_impl(const RigidSolveInput &, const Storage *, bool reuse_pack, unsigned workgroup_iterations = 1);
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t, ColorDispatch work = {});
    void combine(const Storage &metadata, ColorDispatch work);
    void sweep_colors(const RigidSolveInput &, const Storage *external);
    void validate(const RigidSolveInput &, unsigned phase) const;
    unsigned phase_ = 0;
    bool iterated_ = false;
    unsigned active_input_ = 0;
    bool active_indirect_ = false;
    std::array<std::uint32_t, 13> inputs_{};
    RigidSolveConfig config_{};
    ConstraintSchedule joint_schedule_, contact_schedule_, union_schedule_;
    RigidJoints joints_;
    RigidContacts contacts_;
    RigidIntegration integration_;
    RigidPrimal primal_;
    RigidColor color_;
    Storage empty_joint_ranges_, empty_joint_arcs_, empty_joint_info_;
    Storage control_, joint_meta_, contact_meta_, union_meta_, vertices_, edges_, contact_edges_;
    Storage forces_, selected_, errors_, parameters_;
    Storage dual_parameters_, color_commands_, guarded_steps_;
    bool color_commands_ready_ = false;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_, guarded_step_views_;
    std::array<sg_shader, 11> shaders_{};
    std::array<sg_pipeline, 11> pipelines_{};
    sg_shader dual_shader_{};
    sg_pipeline dual_pipeline_{};
};
} // namespace fidgets::physics::compute
