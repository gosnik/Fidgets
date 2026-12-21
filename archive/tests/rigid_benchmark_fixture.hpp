#pragma once

#include "avbd_toy.hpp"
#include "physics_engine/scene.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace fidgets::tests::rigid_benchmark {
using namespace fidgets::physics;
constexpr int warmup_steps = 120;
constexpr double dt = 1.0 / 120.0;

struct Workload {
  std::string name;
  SceneDescription scene;
  std::string mode = "settling";
  float floor_limit = -.75f;
};
inline void configure(SceneDescription &scene) {
  scene.world.timestep = dt;
  scene.world.iterations = 12;
  scene.world.max_substeps = 4;
  scene.world.max_step_halvings = 3;
}
inline float mass(const BodyDesc &b) {
  if (b.shape == Shape::sphere) {
    const float r = b.size.x * .5f;
    return b.density * (4.f / 3.f) * 3.14159265358979323846f * r * r * r;
  }
  return b.density * b.size.x * b.size.y * b.size.z;
}
inline void add_impulse(SceneDescription &scene, int measured_steps,
                        int warmup = warmup_steps, bool every = false) {
  std::vector<unsigned> bodies;
  for (unsigned i = 0; i < scene.bodies.size(); ++i)
    if (scene.bodies[i].description.motion == Motion::dynamic) {
      bodies.push_back(i);
      if (!every)
        break;
    }
  if (bodies.empty())
    return;
  for (std::uint64_t step = warmup;
       step < std::uint64_t(warmup + measured_steps); step += 120) {
    const float d = (((step - warmup) / 120) & 1) == 0 ? .03f : .06f;
    for (auto body : bodies) {
      const float impulse = every ? mass(scene.bodies[body].description) * d
                            : (((step - warmup) / 120) & 1) == 0 ? .1f
                                                                 : .2f;
      // Push through the centre of mass wherever the body has moved to. A
      // fixed world point becomes a growing lever arm once the body drifts
      // (metres for a rolled sphere), spinning it far beyond any real push.
      scene.impulses.push_back({body,
                                step,
                                {impulse, every ? impulse * .25f : .05f, 0},
                                {},
                                PointSpace::local});
    }
  }
}
inline SceneDescription tower_grid(int side, int steps,
                                   int warmup = warmup_steps,
                                   bool disturbed = false) {
  SceneDescription scene;
  configure(scene);
  BodyDesc floor;
  floor.motion = Motion::fixed;
  floor.size = {float(side * 2 + 2), float(side * 2 + 2), .2f};
  floor.position.z = -.1f;
  scene.bodies.push_back({"floor", floor});
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x)
      for (int z = 0; z < 5; ++z) {
        BodyDesc b;
        b.size = {.85f, .85f, .6f};
        b.position = {float(2 * x - side + 1), float(2 * y - side + 1),
                      .3f + .6f * z};
        scene.bodies.push_back({"tower block", b});
      }
  if (disturbed)
    add_impulse(scene, steps, warmup, true);
  return scene;
}
inline SceneDescription sphere_pile(int steps, int warmup = warmup_steps) {
  SceneDescription scene;
  configure(scene);
  BodyDesc floor;
  floor.motion = Motion::fixed;
  floor.size = {12, 12, .2f};
  floor.position.z = -.1f;
  scene.bodies.push_back({"floor", floor});
  for (int row = 0; row < 8; ++row)
    for (int x = row; x < 15 - row; ++x) {
      BodyDesc b;
      b.shape = Shape::sphere;
      b.size = {.45f, .45f, .45f};
      b.density = 2;
      b.position = {(x - 7) * .47f, 0, .225f + row * .42f};
      scene.bodies.push_back({"sphere", b});
    }
  add_impulse(scene, steps, warmup);
  return scene;
}
inline SceneDescription authored(AvbdToy::Scene which, int steps,
                                 int warmup = warmup_steps) {
  AvbdToy toy;
  toy.iterations = 12;
  toy.set_scene(which);
  auto scene = toy.authored_scene();
  configure(scene);
  add_impulse(scene, steps, warmup);
  return scene;
}
inline std::vector<Workload> workloads(int steps, int warmup = warmup_steps) {
  std::vector<Workload> out;
  for (auto [side, name] : {std::pair{2, "tower_21"}, std::pair{4, "tower_81"},
                            std::pair{8, "tower_321"}})
    out.push_back({name, tower_grid(side, steps, warmup)});
  out.push_back({"tower-stress-active", tower_grid(8, steps, warmup, true),
                 "actively_disturbed"});
  out.push_back(
      {"sphere_pile", sphere_pile(steps, warmup), "actively_disturbed"});
  for (auto [scene, name] :
       {std::pair{AvbdToy::Scene::pendulum_sculpture, "pendulum_sculpture"},
        std::pair{AvbdToy::Scene::chain_curtain, "chain_curtain"},
        std::pair{AvbdToy::Scene::shared_assemblies, "shared_assemblies"}})
    out.push_back({name, authored(scene, steps, warmup), "actively_disturbed"});
  return out;
}
} // namespace fidgets::tests::rigid_benchmark
