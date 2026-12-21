#pragma once
#include "world.hpp"
#include <memory>
#include <string>
#include <string_view>
#include <variant>

namespace fidgets::physics {
// Scene-local indices are portable; runtime BodyId/ConstraintId values are not.
struct SceneJoint {
    int a = -1, b = -1;
    avbd::float3 anchor_a{}, anchor_b{};
    float linear_stiffness = INFINITY, angular_stiffness = 0;
    float gear_ratio = 0; // Nonzero selects the retained world-Z gear law.
};
struct SceneSpring {
    int a = -1, b = -1;
    avbd::float3 anchor_a{}, anchor_b{};
    float stiffness = 1, rest_length = -1;
    float shear_stiffness = 0, damping = 0; // Nonzero selects a fixed-base mounted spring.
};
struct SceneImpulse {
    std::uint32_t body = 0;
    std::uint64_t step = 0;
    avbd::float3 impulse{}, point{};
    PointSpace point_space = PointSpace::world;
};
struct SceneKinematicVelocity {
    std::uint32_t body = 0;
    std::uint64_t step = 0;
    avbd::float3 velocity{}, angular_velocity{};
};
struct SceneBody {
    std::string name;
    BodyDesc description;
};
struct SceneGrain {
    std::string name;
    GrainDesc description;
};
struct SceneDeformable {
    std::string name;
    DeformableDesc description;
};
struct SceneMpm {
    std::string name;
    MpmGridDescription grid;
    std::vector<MpmPoint> points;
};
struct SceneAttachment {
    std::uint32_t deformable = 0, node = 0, body = 0;
    avbd::float3 local_anchor{};
};
struct SceneDescription {
    static constexpr int version = 9;
    WorldConfig world;
    std::vector<SceneBody> bodies;
    std::vector<SceneGrain> grains;
    std::vector<std::variant<SceneJoint, SceneSpring>> constraints;
    std::vector<SceneImpulse> impulses;
    std::vector<SceneKinematicVelocity> kinematic_velocities;
    std::vector<SceneDeformable> deformables;
    std::vector<SceneAttachment> attachments;
    std::vector<SceneMpm> mpm;
    int coupling_iterations = 32;
    float coupling_early_exit_tolerance = 0; // Explicit fixed-budget authoring default.
};
struct SceneInstance {
    std::unique_ptr<PhysicsWorld> world;
    std::vector<BodyId> bodies;
    std::vector<GrainId> grains;
    std::vector<ConstraintId> constraints;
    std::vector<DeformableId> deformables;
    std::vector<ConstraintId> attachments;
    std::vector<MpmId> mpm;
};

// Authored initial conditions and a deterministic command sequence, not a live
// checkpoint: solver warmstart/history and elapsed time are not in this format.
std::string write_scene(const SceneDescription &scene);
SceneDescription read_scene(std::string_view text);
SceneInstance instantiate_scene(const SceneDescription &scene, Backend backend = Backend::cpu);
} // namespace fidgets::physics
