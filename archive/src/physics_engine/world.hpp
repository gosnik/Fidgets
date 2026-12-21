#pragma once
#include "collision/rigid_broadphase.hpp"
#include "cpu_policy.hpp"
#include "coupling/surface_contact.hpp"
#include "force_history.hpp"
#include "solver.h"
#include "solvers/deformable.hpp"
#include "solvers/granular.hpp"
#include "solvers/mpm.hpp"
#include "step_failure.hpp"
#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace fidgets::physics {
class WorldStep;
class AvbdStages;
class RigidActivity;
struct CheckpointWorkspace;
struct CheckpointWorkspaceDeleter { void operator()(CheckpointWorkspace *) const; };

struct BodyId {
    std::uint32_t world = 0, slot = 0, generation = 0;
    bool operator==(BodyId b) const {
        return world == b.world && slot == b.slot && generation == b.generation;
    }
    bool operator!=(BodyId b) const { return !(*this == b); }
};
enum class Motion { dynamic, fixed, kinematic };
enum class Shape { box, sphere };
enum class Backend { cpu, gpu };
struct ConstraintId {
    std::uint32_t world = 0, slot = 0, generation = 0;
    bool operator==(ConstraintId b) const {
        return world == b.world && slot == b.slot && generation == b.generation;
    }
};
struct JointDesc {
    BodyId a{}, b{}; // Empty A denotes a world anchor; B must exist.
    avbd::float3 anchor_a{}, anchor_b{};
    float linear_stiffness = INFINITY, angular_stiffness = 0;
};
struct SpringDesc {
    BodyId a{}, b{};
    avbd::float3 anchor_a{}, anchor_b{};
    float stiffness = 1, rest_length = -1; // -1 measures rest length on creation.
};
struct WorldNodeTarget {
    DeformableId mesh;
    std::uint32_t node = 0;
    avbd::float3 position{};
    float stiffness = 0;
};

struct WorldMpmTarget {
    MpmId material;
    unsigned point = 0;
    avbd::float3 position{};
    float frequency = 8, max_acceleration = 10;
};

struct WorldGrainTarget {
    GrainId grain;
    avbd::float3 position{}, local_anchor{};
    float stiffness = 0, damping = 0;
};

struct BodyDesc {
    Motion motion = Motion::dynamic;
    Shape shape = Shape::box;
    avbd::float3 size{1, 1, 1};
    float density = 1, friction = .6f;
    avbd::float3 position{}, velocity{}, angular_velocity{};
    avbd::quat rotation{0, 0, 0, 1};
    CollisionFilter filter;
};
struct BodyState {
    avbd::float3 position, velocity, angular_velocity;
    avbd::quat rotation;
    float mass;
    avbd::float3 inertia;
};
struct WorldConfig {
    Backend backend = Backend::cpu;
    double timestep = 1.0 / 120;
    std::uint32_t max_substeps = 12;
    float gravity_z = -4;
    int iterations = 12;
    float damping = .15f;
    // Retry the complete clock interval with 2^level smaller substeps. At most 8 halvings.
    std::uint32_t max_step_halvings = 3;
    // Metres; zero retains the legacy residual-reporting-only policy.
    float max_interface_residual = 0;
    GranularConfig granular;
};
struct StepReport {
    std::uint32_t attempts = 0, attempted_substeps = 0, committed_substeps = 0, subdivision_level = 0;
    bool accepted = false;
    StepFailure last_rejection = StepFailure::none;
};
struct AdvanceResult {
    std::uint32_t steps = 0;
    double simulated_time = 0, pending_time = 0;
};
// Where an impulse is applied: a fixed world point, or a point in the body frame
// relative to its centre of mass, resolved against the pose when it is applied.
enum class PointSpace { world, local };
struct ImpulseCommand {
    BodyId body;
    avbd::float3 impulse, point;
    std::uint64_t step = 0;
    PointSpace point_space = PointSpace::world;
};
struct KinematicVelocityCommand {
    BodyId body;
    avbd::float3 velocity{}, angular_velocity{};
    std::uint64_t step = 0;
};
struct SurfaceContactId {
    std::uint32_t world = 0;
    std::uint64_t sequence = 0;
    bool operator==(SurfaceContactId b) const { return world == b.world && sequence == b.sequence; }
};
struct SurfaceContactState {
    SurfaceContactId id;
    BodyId body;
    DeformableId mesh;
    // Sorted incident vertex IDs; unused entries are UINT32_MAX. Face contacts
    // also distinguish the two sides of the canonical vertex winding.
    std::array<std::uint32_t, 3> feature;
    std::uint32_t side;
    std::uint64_t age;
    avbd::float3 point, normal, tangential_force;
    float normal_force;
    bool active;
    std::uint32_t rigid_feature = 0;
};
struct CollisionStatistics {
    RigidBroadphaseStats rigid;
    std::size_t surface_triangles = 0, surface_candidates = 0, surface_node_visits = 0;
};
struct InteractionGroup {
    std::vector<BodyId> bodies, boundary_bodies;
    std::vector<DeformableId> deformables, boundary_deformables;
    bool world_anchor = false;
    std::vector<GrainId> grains;
    std::vector<MpmId> mpm;
};
struct MpmBoundaryContact {
    MpmId material;
    BodyId body;
    std::uint32_t node = 0;
    avbd::float3 point{}, normal{}, grid_impulse{}, body_angular_impulse{};
    GrainId grain; // Nonzero world selects a granular boundary instead of body.
};
struct MpmBoundaryStatistics {
    std::size_t visits = 0;
    float timestep = 0;
    double dissipation = 0, boundary_work = 0;
};

// CPU reference world. The linked AVBD state is authoritative during migration;
// public handles and commands do not depend on rendering or pointer identity.
// GPU requests fail explicitly until the complete world backend is implemented.
class PhysicsWorld {
  public:
    explicit PhysicsWorld(WorldConfig config = {});
    ~PhysicsWorld();
    void set_cpu_policy(const CpuPolicy &policy);
    const CpuPolicy &cpu_policy() const { return cpu_policy_; }
    const CpuProfile &cpu_profile() const { return cpu_profile_; }
    CheckpointStatistics checkpoint_statistics() const;
    template <class T, class Capture, class Validate>
    void register_reference_history(Capture capture, Validate validate) {
        require_idle();
        histories_.add<T>(capture, validate);
    }
    PhysicsWorld(const PhysicsWorld &) = delete;
    PhysicsWorld &operator=(const PhysicsWorld &) = delete;
    BodyId create_body(const BodyDesc &desc);
    MpmId create_mpm(MpmGridDescription, std::vector<MpmPoint>);
    bool contains(MpmId) const;
    bool remove_mpm(MpmId);
    const MpmDomain &mpm(MpmId) const;
    std::vector<MpmId> mpm_domains() const;
    const std::vector<MpmBoundaryContact> &mpm_contacts() const { return mpm_contacts_; }
    MpmBoundaryStatistics mpm_statistics() const { return mpm_statistics_; }
    GrainId create_grain(const GrainDesc &);
    bool contains(GrainId) const;
    bool remove_grain(GrainId);
    GrainState state(GrainId) const;
    DemMaterial grain_material(GrainId) const;
    std::vector<GrainId> grains() const;
    void set_collision_filter(GrainId, CollisionFilter);
    CollisionFilter collision_filter(GrainId) const;
    GranularStatistics granular_statistics() const { return granular_.statistics; }
    const std::vector<GranularContact> &granular_contacts() const { return granular_.contacts; }
    CollisionFilter collision_filter(BodyId id) const;
    CollisionFilter collision_filter(DeformableId id) const;
    // Synchronous CPU edits at a step boundary; invalidate newly excluded
    // cached contacts immediately. Joints and attachments remain explicit.
    void set_collision_filter(BodyId id, CollisionFilter filter);
    void set_collision_filter(DeformableId id, CollisionFilter filter);
    std::vector<InteractionGroup> interaction_groups() const;
    DeformableId create_deformable(const DeformableDesc &desc);
    bool contains(DeformableId id) const;
    bool remove_deformable(DeformableId id);
    const DeformableDomain &deformable(DeformableId id) const;
    std::vector<DeformableId> deformables() const;
    ConstraintId attach(DeformableId mesh, std::uint32_t node, BodyId rigid, avbd::float3 local_anchor);
    // Zero early-exit tolerance runs the full budget for convergence studies.
    // Default behavior retains the existing one-micrometre stopping criterion.
    void set_coupling_iterations(int iterations, float early_exit_tolerance = 1e-6f);
    float coupling_error() const { return coupling_error_; }
    int coupling_iterations_used() const { return coupling_iterations_used_; }
    bool coupling_converged() const { return coupling_converged_; }
    std::size_t surface_contact_count() const { return surface_contact_count_; }
    CollisionStatistics collision_statistics() const {
        return {rigid_broadphase_.statistics(), surface_triangles_, surface_candidates_,
                surface_node_visits_};
    }
    // CPU diagnostic snapshots. These do not establish synchronous GPU query APIs.
    std::vector<SurfaceContactState> surface_contacts() const;
    void set_surface_warmstarting(bool enabled) {
        require_idle();
        surface_warmstarting_ = enabled;
    }
    std::size_t warmstarted_surface_contacts() const { return warmstarted_surface_contacts_; }
    std::size_t swept_surface_hits() const { return swept_surface_hits_; }
    ConstraintId create_joint(const JointDesc &desc);
    void set_joint_world_anchor(ConstraintId, avbd::float3);
    // Replace externally prescribed elastic point targets at an idle boundary.
    // Targets are inputs, not simulated state; the world validates all handles.
    void set_node_targets(const std::vector<WorldNodeTarget> &);
    // Prescribed spring/damper at a grain-local grip, evaluated inside the
    // transactional DEM interval with contact stability contributions.
    void set_grain_targets(const std::vector<WorldGrainTarget> &);
    void set_mpm_targets(const std::vector<WorldMpmTarget> &);
    ConstraintId create_spring(const SpringDesc &desc);
    ConstraintId create_mounted_spring(const SpringDesc &, float shear, float damping);
    ConstraintId create_gear(BodyId a, BodyId b, float ratio);
    bool contains(ConstraintId id) const;
    bool remove_constraint(ConstraintId id);
    bool contains(BodyId id) const;
    bool remove_body(BodyId id);
    BodyState state(BodyId id) const;
    std::vector<BodyId> bodies() const;
    void clear();
    void step();
    const StepReport &last_step_report() const { return step_report_; }
    AdvanceResult advance(double elapsed, bool paused = false);
    void enqueue(const ImpulseCommand &command);
    void enqueue_kinematic_velocity(const KinematicVelocityCommand &command);
    const std::vector<ImpulseCommand> &command_log() const { return command_log_; }
    std::uint64_t rejected_commands() const { return rejected_commands_; }
    std::uint64_t step_count() const { return step_; }
    double time() const { return step_ * config_.timestep; }
    double pending_time() const { return pending_; }
    const WorldConfig &config() const { return config_; }
    void set_damping(float damping);

    // Explicit migration access to the reference backend. Do not build a GPU
    // API around these pointers or store a second copy of their physical state.
    avbd::Solver &reference_solver() { return solver_; }
    const avbd::Solver &reference_solver() const { return solver_; }
    avbd::Rigid &reference_body(BodyId id);
    const avbd::Rigid &reference_body(BodyId id) const;
    BodyId id_of(const avbd::Rigid *body) const;

  private:
    friend class WorldStep;
    friend struct CheckpointWorkspace;
    struct Slot {
        avbd::Rigid *body = nullptr;
        std::uint32_t generation = 1;
        Motion motion = Motion::fixed;
        CollisionFilter filter;
    };
    struct ConstraintSlot {
        avbd::Force *force = nullptr;
        std::uint32_t generation = 1;
    };
    struct DeformableSlot {
        std::unique_ptr<DeformableDomain> domain;
        std::uint32_t generation = 1;
        BoundsTree surface_tree;
        std::vector<Bounds> surface_bounds;
        std::uint64_t rebuild_age = 0;
    };
    struct Attachment {
        ConstraintId constraint;
        DeformableId deformable;
        std::uint32_t node;
        avbd::float3 dual{};
        float penalty;
    };
    struct MpmSlot {
        std::unique_ptr<MpmDomain> domain;
        std::uint32_t generation = 1;
    };
    struct SurfaceContact {
        SurfaceContactId id;
        BodyId body;
        DeformableId mesh;
        std::array<std::uint32_t, 3> feature, nodes;
        std::uint32_t side;
        std::array<float, 3> weights;
        std::unique_ptr<SurfaceContactPenalty> force;
        avbd::float3 before{};
        std::uint64_t age = 0;
        bool seen = false;
        std::uint32_t rigid_feature = 0;
    };
    void solve_domains();
    void prepare_granular(bool validate_geometry = false);
    void prepare_mpm();
    void finish_mpm();
    void prune_mpm_contacts();
    void finish_granular();
    void prune_granular_contacts();
    void apply_commands();
    void integrate_substep();
    ConstraintId register_constraint(avbd::Force *force);
    void invalidate_constraint(avbd::Force *force);
    avbd::Rigid *anchor_body(BodyId id);
    void prune_filtered_contacts();
    void require_idle() const;
    bool retire_force(avbd::Force *force);
    void validate_step() const;
    unsigned preflight_level();
    void record_rigid_profile(const AvbdStages &);
    WorldConfig config_;
    CpuPolicy cpu_policy_;
    CpuProfile cpu_profile_;
    std::unique_ptr<CheckpointWorkspace, CheckpointWorkspaceDeleter> checkpoint_workspace_;
    std::unique_ptr<AvbdStages> rigid_stages_;
    std::unique_ptr<RigidActivity> rigid_activity_;
    std::vector<avbd::float3> preflight_angular_;
    avbd::Solver solver_;
    ForceHistories histories_;
    WorldStep *active_step_ = nullptr;
    RigidBroadphase rigid_broadphase_;
    std::uint32_t identity_;
    std::vector<Slot> slots_;
    std::unordered_map<const avbd::Rigid *, std::uint32_t> body_slots_;
    std::vector<ConstraintSlot> constraints_;
    std::vector<DeformableSlot> deformables_;
    std::vector<MpmSlot> mpm_;
    std::vector<MpmBoundaryContact> mpm_contacts_;
    MpmBoundaryStatistics mpm_statistics_;
    std::vector<Attachment> attachments_;
    std::vector<WorldNodeTarget> node_targets_;
    std::vector<WorldGrainTarget> grain_targets_;
    std::vector<WorldMpmTarget> mpm_targets_;
    GranularStorage granular_;
    std::vector<SurfaceContact> surface_contacts_;
    std::uint64_t next_surface_contact_ = 1;
    bool surface_warmstarting_ = true;
    std::size_t warmstarted_surface_contacts_ = 0;
    std::size_t swept_surface_hits_ = 0;
    int coupling_iterations_ = 32, coupling_iterations_used_ = 0;
    float coupling_early_exit_tolerance_ = 1e-6f;
    float coupling_error_ = 0;
    float coupling_update_error_ = 0;
    bool coupling_converged_ = true;
    std::size_t surface_contact_count_ = 0;
    std::size_t surface_triangles_ = 0, surface_candidates_ = 0, surface_node_visits_ = 0;
    std::deque<ImpulseCommand> commands_;
    std::deque<KinematicVelocityCommand> kinematic_commands_;
    std::vector<ImpulseCommand> command_log_;
    std::uint64_t step_ = 0, rejected_commands_ = 0;
    double pending_ = 0;
    StepReport step_report_;
};
} // namespace fidgets::physics
