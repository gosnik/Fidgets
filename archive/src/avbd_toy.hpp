#pragma once
#include "physics_engine/world.hpp"
#include "physics_engine/pointer.hpp"
#include "physics_engine/scene.hpp"
#include <string>
#include <vector>

namespace fidgets {
#ifdef FIDGETS_HAS_BOX3D
class Box3dWorld;
#endif

// Primary mechanism/contact simulation. The reference solver owns its bodies
// and forces; this wrapper owns the interaction joint and fixed-step clock.
class AvbdToy {
  public:
    enum class Scene {
        articulated_chain,
        contact_stack,
        elastic_lattice,
        chain_curtain,
        collapsing_tower,
        pendulum_sculpture,
        spring_platform,
        folding_shapes,
        suspension_bridge,
        ball_bowl_tray,
        chain_reaction_table,
        gear_board,
        shared_assemblies,
        coupled_elastic,
        elastic_sling,
        playground
    };
    static constexpr double timestep = 1.0 / 120.0;
    explicit AvbdToy(physics::WorldConfig config = {});
    ~AvbdToy();
    void set_box3d(bool enabled);
    bool box3d_enabled() const { return box3d_enabled_; }
    bool box3d_ready() const;
    void set_cpu_policy(const physics::CpuPolicy &policy);
    const physics::CpuPolicy &cpu_policy() const { return world_.cpu_policy(); }
    const physics::CpuProfile &cpu_profile() const { return world_.cpu_profile(); }
    double physics_step_ms() const { return physics_step_ms_; }
    static physics::WorldConfig playground_config();
    physics::SceneDescription authored_scene() const;
    int trigger_constraint() const;
    struct NudgeImpulse {unsigned body; avbd::float3 impulse, point; bool angular=false;};
    std::vector<NudgeImpulse> nudge_impulses() const;
    void reset();
    void set_scene(Scene scene);
    void advance(double elapsed, bool paused);
    const std::string &physics_fault() const { return physics_fault_; }
    void retry_physics() { physics_fault_.clear(); }
    bool begin_grab(avbd::float3 origin, avbd::float3 direction);
    void move_grab(avbd::float3 origin, avbd::float3 direction);
    void release_grab();
    void nudge();
    void drop_ball(float density = 2);
    void drop_block();
    void set_tilt(float x, float y);
    void toggle_gears();
    bool gears_connected() const { return gears_connected_; }
    float gear_angle() const;
    struct Visual {
        avbd::Rigid *body;
        int mesh = 0;
        int color = 0;
        float alpha = 1;
        bool hidden = false;
    };
    const std::vector<Visual> &visuals() const { return visuals_; }
    double simulation_rate() const { return playground_rate_; }
    bool grabbing() const { return grab_ != nullptr || playground_held_ || box3d_held_; }
    Scene scene() const { return scene_; }
    const avbd::Solver &solver() const { return solver_; }
    const physics::PhysicsWorld &world() const { return world_; }
    avbd::float3 grab_point() const { return grab_ ? grab_->rA : avbd::float3{}; }
    int iterations = 12;
    float friction = .6f;

  private:
    void build_scene();
    void sync_box3d();
    bool box3d_enabled_ = false, box3d_held_ = false;
    double box3d_accumulator_ = 0, physics_step_ms_ = 0;
#ifdef FIDGETS_HAS_BOX3D
    std::unique_ptr<Box3dWorld> box3d_;
    std::vector<avbd::Rigid *> box3d_bodies_;
#endif
    void build_playground();
    void build_lattice();
    void build_curtain();
    void build_tower();
    void build_pendulums();
    void build_mechanism();
    avbd::Rigid *body(avbd::float3 size, float density, avbd::float3 position, int mesh = 0, int color = 0);
    avbd::Rigid *make_body(avbd::float3 size, float density, float friction, avbd::float3 position,
                           avbd::float3 velocity = {});
    void hinge(avbd::Rigid *a, avbd::Rigid *b, avbd::float3 world, avbd::float3 axis);
    physics::PhysicsWorld world_;
    physics::WorldPointer playground_pointer_;
    bool playground_held_=false;
    double playground_accumulator_=0, playground_rate_=0;
    std::string physics_fault_;
    avbd::Solver &solver_ = world_.reference_solver();
    avbd::Joint *grab_ = nullptr; // owned by solver_ while attached
    avbd::Joint *trigger_ = nullptr;
    avbd::Rigid *nudge_body_ = nullptr;
    std::vector<avbd::Rigid *> pendulum_weights_;
    std::vector<Visual> visuals_;
    std::vector<avbd::Force *> gear_constraints_;
    std::vector<avbd::Rigid *> gears_;
    struct BowlPart {
        avbd::Rigid *body;
        avbd::float3 position;
        avbd::quat rotation;
    };
    std::vector<BowlPart> bowl_parts_;
    bool gears_connected_ = true;
    int dropped_ = 0;
    avbd::float3 grab_plane_point_{}, grab_plane_normal_{};
    Scene scene_ = Scene::articulated_chain;
    float damping_ = .15f;
};
} // namespace fidgets
