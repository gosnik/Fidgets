#pragma once
#include "physics_engine/scene.hpp"

namespace fidgets::scenes {
// GPU combined-sandbox settings validated together for stability and throughput.
struct PlaygroundGpuProfile {
    double timestep=.00375;
    unsigned iterations=1, retry_halvings=0, material_iterations=3, max_intervals=32;
    float grain_scale=7, material_scale=16, grain_damping=.5f, pointer_stiffness=85, grain_drop=.08f;
    bool coarse_material=true;
};
// Apply once to a freshly exported playground, preserving station/body identities.
void apply_playground_gpu_profile(physics::SceneDescription &, const PlaygroundGpuProfile & = {});

physics::SceneDescription material_spring_plate();
// Stationary control or prescribed downward press, authored for 1000 x 1 ms steps.
physics::SceneDescription material_press(bool driven);
physics::SceneDescription material_press_cycle();
// Uncoupled control excludes platen/material contact to isolate actuator inertia.
physics::SceneDescription material_mechanism_press(bool coupled);
physics::SceneDescription rigid_collision_board();
physics::SceneDescription elastic_mechanism_board();
physics::SceneDescription elastic_contact_tray();
physics::SceneDescription granular_contact_tray();
physics::SceneDescription granular_platform();
physics::SceneDescription mixed_granular_tray();
// Zero radius builds the empty control; positive radius adds one test grain.
physics::SceneDescription elastic_granular_sieve(float grain_radius);
// Recipes append objects to a supplied world; they never own a clock or reset it.
std::vector<physics::BodyId> tower(physics::PhysicsWorld &world, avbd::float3 base, int count);
std::vector<physics::BodyId> pendulum(physics::PhysicsWorld &world, avbd::float3 pivot, float length);
physics::BodyId elastic_platform(physics::PhysicsWorld &world);
struct ElasticSling {
    physics::DeformableId mesh;
    std::array<physics::BodyId, 2> supports;
    physics::BodyId ball;
};
ElasticSling elastic_sling(physics::PhysicsWorld &world);
} // namespace fidgets::scenes
