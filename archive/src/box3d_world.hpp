#pragma once

#include "physics_engine/scene.hpp"
#include <cstddef>
#include <memory>
#include <string>

namespace fidgets {

// Snapshot of the native Box3D profiler for the most recently completed
// outer step. All values are milliseconds and include the adapter's four
// native substeps. Kept independent of Box3D headers for normal clients.
struct Box3dStepProfile {
    float step = 0, pairs = 0, collide = 0, solve = 0, constraints = 0;
};

// Optional adapter for the pinned Box3D library.  Its implementation keeps the
// Box3D headers private so normal fidgets clients do not depend on Box3D.
class Box3dWorld {
  public:
    explicit Box3dWorld(const physics::SceneDescription &, bool enable_sleep = true);
    ~Box3dWorld();
    Box3dWorld(const Box3dWorld &) = delete;
    Box3dWorld &operator=(const Box3dWorld &) = delete;

    static std::string supported(const physics::SceneDescription &);

    void step();
    physics::BodyState state(std::size_t body) const;
    void impulse(std::size_t body, avbd::float3 impulse, avbd::float3 world_point);
    void angular_impulse(std::size_t body, avbd::float3 impulse);
    void transform(std::size_t body, avbd::float3 position, avbd::quat rotation);
    void velocity(std::size_t body, avbd::float3 linear, avbd::float3 angular);
    bool begin_grab(std::size_t body, avbd::float3 local_anchor, avbd::float3 world_target);
    void move_grab(avbd::float3 world_target);
    void release_grab();
    void remove_constraint(std::size_t constraint);
    int awake_count() const;
    std::size_t body_count() const;
    std::size_t add_body(const physics::BodyDesc &);
    void set_friction(float);
    Box3dStepProfile last_step_profile() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fidgets
