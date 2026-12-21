#pragma once
#include "../scene.hpp"
#include "bounds.hpp"
#include "broadphase.hpp"
#include "contact_cache.hpp"
#include "grain_surface_collision.hpp"
#include "narrowphase.hpp"
#include "retry_schedule.hpp"
#include "rigid_elastic_step.hpp"
#include "rigid_grain_step.hpp"
#include "rigid_solve.hpp"
#include "rigid_activity.hpp"
#include "mpm_rigid_step.hpp"
#include "mpm_world_coupling.hpp"
#include "state_checkpoint.hpp"
#include "surface_contact_reduction.hpp"
#include "surface_contact_slots.hpp"
#include "surface_narrowphase.hpp"
#include "world_pointer.hpp"

namespace fidgets::physics::compute {
struct RigidWorldCapacity {
    std::uint32_t pairs = 1024, contacts = 2048, colors = 16, coloring_rounds = 64;
    std::uint32_t surface_contacts = 256, surface_colors = 16, surface_rounds = 64, surface_visits = 4096,
                  surface_body_contacts = 4096;
    std::uint32_t surface_reduction_visits = 4096;
    bool pointer = false;
    PointerSettings pointer_settings{};
    std::uint32_t grain_contacts = 2048, grain_body_contacts = 2048, grain_visits = 4096,
                  grain_body_visits = 4096, grain_history_visits = 4096;
    std::uint32_t grain_surface_pairs = 2048, grain_surface_contacts = 2048, grain_surface_visits = 4096;
    // Optional first-failure record; detailed stages currently cover mixed grain/elastic worlds.
    bool trace_faults = false;
    std::uint32_t mpm_contacts=4096,mpm_iterations=8;
    bool batch_compute=true;
    bool cache_topology = true, cache_step_derivatives = false;
    std::uint32_t fused_body_limit = 512;
    bool compact_active = false, gpu_sleeping = false, indirect_dispatch = true;
    float sleep_linear_threshold = .01f, sleep_angular_threshold = .01f, sleep_delay = .5f;
    bool refit_broadphase = false;
    bool parallel_islands = false, parallel_constraints = false;
    bool reuse_iteration_pack = true, partition_contacts = true;
    // Validated fused contact-tile workgroup batch size (1, 2, or 4).
    // One retains the conservative dispatch-per-iteration behavior.
    std::uint32_t iterations_per_dispatch = 1;
    // One dispatch per interval for contact-only worlds of at most 256 bodies
    // without sleeping or an active-body domain. Native GL only; other worlds
    // and backends keep the per-iteration dispatches.
    bool resident_iterations = true;
    // With resident_iterations, spread each color's contacts across lanes.
    // Sums are reassociated: trajectories agree with the canonical order within
    // rounding noise, not bit for bit. Disable for bit-exact reproduction.
    bool spread_contacts = true;
    ColorDispatchPolicy color_dispatch = ColorDispatchPolicy::automatic;
};
struct LiveRigidImpulse {
    BodyId body;
    avbd::float3 impulse{}, point{};
    // Impulse is always in world space. A local point follows the current pose.
    enum class PointSpace { local, world };
    PointSpace point_space = PointSpace::local;
};
struct DeviceDeformableRange {
    DeformableId id;
    std::uint32_t first = 0, count = 0;
};
// Device backend for authored rigid, elastic, grain and rigid/MPM scenes.
// No live host state/clock mirror.
// Creation/reset is an explicit upload boundary. step() uploads only queued
// command packets; simulation state and acceptance remain wholly resident.
class RigidWorld {
  public:
    RigidWorld() = default;
    ~RigidWorld() { shutdown(); }
    RigidWorld(const RigidWorld &) = delete;
    RigidWorld &operator=(const RigidWorld &) = delete;
    bool setup(const SceneDescription &, RigidWorldCapacity = {});
    void shutdown();
    void step();
    // Publish pending input before a device checkpoint. No-op without pending input;
    // step() also calls this. Does not advance simulation or consume resident commands.
    void flush_commands();
    // Batch on the host until step(); the device consumes it only on acceptance.
    // No accepted-clock or pose query is needed. Invalid input leaves the batch intact.
    // Callers batch once per display frame to stay within the command upload budget.
    static constexpr std::uint32_t live_command_capacity = 256;
    void enqueue(const LiveRigidImpulse &);
    void enqueue_angular(BodyId, avbd::float3 angular_impulse);
    // Release an authored world-anchored joint; no pair exclusion needs removal.
    void release_constraint(unsigned index);
    void begin_pointer(PointerRay ray) { pointer_.begin(ray); }
    void move_pointer(PointerRay ray) { pointer_.move(ray); }
    void release_pointer() { pointer_.release(); }
    const Storage &pointer_selection() const { return pointer_.selection(); }
    bool ready() const { return body_capacity_ != 0; }
    bool contains(BodyId id) const;
    bool contains(DeformableId id) const;
    bool contains(GrainId id) const;
    const std::vector<BodyId> &bodies() const { return handles_; }
    const std::vector<DeviceDeformableRange> &deformables() const { return deformables_; }
    const std::vector<GrainId> &grains() const { return grain_handles_; }
    bool has_mpm()const{return mpm_enabled_;}
    const Storage &mpm_particles()const{return mpm_points_;}
    const Storage &previous_mpm_particles()const{return previous_mpm_;}
    const Storage &mpm_metadata()const{return mpm_meta_;}
    const MpmRigidStep &mpm_solver()const{return mpm_step_;}
    const Storage &grain_spheres() const { return grain_spheres_; }
    const Storage &previous_grain_spheres() const { return previous_grain_spheres_; }
    const Storage &grain_motion() const { return grain_motion_; }
    const Storage &grain_rotations() const { return grain_rotations_; }
    const Storage &grain_metadata() const { return grain_meta_; }
    const Storage &grain_identities() const { return grain_ids_; }
    const Storage &retry_state() const { return retry_.state(); }
    const Storage &first_fault() const { return fault_trace_.records(); }
    const RigidGrainStep &grain_solver() const { return granular_; }
    const Storage &constraint_edges()const{return joint_edges_;}
    const Storage &constraint_definitions()const{return joint_definitions_;}
    const Storage &poses() const { return poses_; }
    const Storage &previous_poses() const { return previous_; }
    const Storage &velocities() const { return velocities_; }
    const Storage &properties() const { return properties_; }
    const Storage &activity_state() const { return activity_.state(); }
    const Storage &shape_data() const { return shape_data_; }
    // {accepted step low, accepted step high, sticky error, accepted last interval}.
    const Storage &clock() const { return clock_; }
    const Storage &metadata() const { return metadata_; }
    // Resident attempt input; change only between complete step submissions.
    const Storage &integration_settings() const { return integration_settings_; }
    const Storage &contact_history() const { return cache_.history(); }
    const Storage &contact_metadata() const { return cache_.history_metadata(); }
    const Storage &joint_history() const {
        return mpm_enabled_ && !grain_count_ ? mpm_step_.rigid().joint_history() : grain_count_  ? granular_.rigid().joint_history()
               : node_count_ ? coupled_.rigid().joint_history()
                             : solve_.joint_history();
    }
    const Storage &node_positions() const { return nodes_; }
    const Storage &previous_nodes() const { return previous_nodes_; }
    const Storage &node_velocities() const { return node_velocities_; }
    const Storage &elastic_metadata() const { return elastic_meta_; }
    const ElasticSolve &elastic_solver() const { return elastic_step().elastic(); }
    const Storage &attachment_history() const { return elastic_step().attachments().history(); }
    const Storage &surface_history() const { return elastic_step().surfaces().history(); }
    const GrainSurfaceCollision &grain_surface_solver() const { return grain_surface_; }
    const Storage &surface_metadata() const { return surface_owner_.slots().metadata; }
    const Storage &surface_diagnostics() const { return surface_narrowphase_.diagnostics(); }
    const Storage &surface_reduction_diagnostics() const { return surface_reduction_.diagnostics(); }
    const Storage &live_commands() const { return live_commands_; }
    std::uint32_t body_capacity() const { return body_capacity_; }
    // Complete-step device checkpoint inventory. Host input queues are not included;
    // a retry owner must capture after command upload and forbid new input until finish.
    std::vector<const Storage *> checkpoint_state() const;
    std::uint64_t resident_bytes() const;

  private:
    bool batch_compute_=true;
    const RigidElasticStep &elastic_step() const { return grain_count_ ? granular_.coupled() : coupled_; }
    void step_attempt();
    void dispatch(unsigned, std::initializer_list<sg_view>, std::uint32_t);
    std::uint32_t body_capacity_ = 0, pair_capacity_ = 0, node_count_ = 0, grain_count_ = 0;
    bool surface_collision_ = false, pointer_enabled_ = false, prescribed_contacts_empty_ = false;
    std::vector<BodyId> handles_;
    std::vector<bool> releasable_constraints_;
    std::vector<Motion> motions_; // Immutable creation metadata, not a body-state mirror.
    std::vector<DeviceDeformableRange> deformables_;
    std::vector<GrainId> grain_handles_;
    std::array<Record, 3 * live_command_capacity> pending_impulses_{};
    std::uint32_t pending_impulse_count_ = 0;
    Storage poses_, previous_, velocities_, trial_poses_, trial_velocities_, properties_, shape_data_;
    Storage proxies_, geometry_, owners_, materials_, filters_, static_flags_, exclusions_, commands_, parameters_;
    Storage metadata_, collision_meta_, joint_meta_, clock_, control_, filter_meta_, filter_input_, pairs_;
    Storage joint_edges_, joint_definitions_, joint_settings_, contact_settings_, cache_settings_;
    Storage integration_settings_, primal_settings_;
    bool mpm_enabled_=false;
    Storage mpm_points_,previous_mpm_,trial_previous_mpm_,mpm_grid_,mpm_settings_,mpm_finish_,mpm_meta_,mpm_body_filters_,mpm_body_materials_;
    MpmRigidStep mpm_step_;
    MpmWorldCoupling mpm_coupling_;
    Storage live_commands_, command_upload_;
    Storage grain_spheres_, previous_grain_spheres_, trial_previous_grain_spheres_, grain_motion_,
        grain_rotations_, grain_materials_, grain_ids_, grain_filters_, grain_settings_, grain_meta_,
        grain_limits_, grain_body_ids_, grain_body_filters_, grain_body_materials_, grain_collision_poses_;
    Storage nodes_, previous_nodes_, trial_previous_nodes_, node_velocities_, elastic_meta_,
        elastic_settings_, interface_settings_;
    Storage collision_samples_, previous_collision_samples_, sample_owners_, surface_filter_input_,
        surface_filter_meta_, surface_pairs_, surface_collision_meta_;
    StateCheckpoint root_checkpoint_, attempt_checkpoint_;
    RetrySchedule retry_;
    Storage inactive_attempt_;
    WorldPointer pointer_;
    SurfaceNarrowphase surface_narrowphase_;
    SurfaceContactReduction surface_reduction_;
    SurfaceContactSlots surface_owner_;
    ColliderBounds bounds_;
    Broadphase broadphase_;
    Narrowphase narrowphase_;
    ContactCache cache_;
    RigidSolve solve_;
    RigidActivity activity_;
    RigidElasticStep coupled_;
    RigidGrainStep granular_;
    FaultTrace fault_trace_;
    GrainSurfaceCollision grain_surface_;
    Primitives pair_compaction_;
    std::array<sg_shader, 29> shaders_{};
    std::array<sg_pipeline, 29> pipelines_{};
};
} // namespace fidgets::physics::compute
