#include "physics_engine/solvers/rigid_linear_solve.hpp"
#include "physics_engine/world.hpp"
#include <cstdlib>
#include <iostream>
using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool ok, const char *message) {
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
WorldConfig inertial() {
  WorldConfig c;
  c.gravity_z = c.damping = 0;
  return c;
}
void profiling_and_adaptive_quality() {
  PhysicsWorld fixed(inertial()), adaptive(inertial());
  BodyDesc d;
  d.position = {0, 0, 3};
  d.velocity = {.2f, -.1f, .3f};
  d.angular_velocity = {.3f, 2, .7f};
  d.size = {3, 1, .3f};
  auto a = fixed.create_body(d), b = adaptive.create_body(d);
  CpuPolicy p;
  p.profiling = p.adaptive_iterations = true;
  adaptive.set_cpu_policy(p);
  for (int i = 0; i < 240; ++i) {
    fixed.step();
    adaptive.step();
  }
  const auto fa = fixed.state(a), ab = adaptive.state(b);
  require(avbd::length(fa.position - ab.position) < 1e-5f &&
              avbd::length(fa.angular_velocity - ab.angular_velocity) < 1e-5f,
          "Adaptive free rotation changed physical trajectory");
  const auto profile = adaptive.cpu_profile();
  require(profile.iterations < 12 && profile.iterations >= p.minimum_iterations,
          "Converged body did not use a bounded adaptive budget");
  require(profile.total_ms > 0 && profile.checkpoint_ms > 0 &&
              profile.preparation_ms > 0 && profile.bodies == 1 &&
              profile.awake_bodies == 1 && profile.buffer_growths == 0,
          "Warm profile did not report stages and stable workspace");
}
void adaptive_joint_quality() {
  WorldConfig config;
  config.damping = .1f;
  PhysicsWorld fixed(config), adaptive(config);
  BodyDesc d;
  d.position = {0, 0, -2};
  d.velocity = {1, 0, 0};
  const auto a = fixed.create_body(d), b = adaptive.create_body(d);
  JointDesc j;
  j.b = a;
  j.anchor_b = {0, 0, 2};
  fixed.create_joint(j);
  j.b = b;
  adaptive.create_joint(j);
  CpuPolicy p;
  p.adaptive_iterations = true;
  adaptive.set_cpu_policy(p);
  float max_delta = 0, max_error = 0, max_fixed_error = 0;
  std::uint32_t min_iterations = UINT32_MAX, max_iterations = 0;
  for (int i = 0; i < 480; ++i) {
    fixed.step();
    adaptive.step();
    const auto ref = fixed.state(a), state = adaptive.state(b);
    max_delta =
        std::max(max_delta, avbd::length(state.position - ref.position));
    max_error = std::max(
        max_error, avbd::length(state.position +
                                avbd::rotate(state.rotation, j.anchor_b)));
    max_fixed_error = std::max(
        max_fixed_error,
        avbd::length(ref.position + avbd::rotate(ref.rotation, j.anchor_b)));
    min_iterations =
        std::min(min_iterations, adaptive.cpu_profile().iterations);
    max_iterations =
        std::max(max_iterations, adaptive.cpu_profile().iterations);
  }
  std::cout << "adaptive joint: fixed anchor " << max_fixed_error
            << ", adaptive anchor " << max_error << ", delta " << max_delta
            << ", iterations " << min_iterations << '-' << max_iterations
            << '\n';
  // The retained fixed 12-iteration reference peaks above 2 mm here, so
  // require adaptive quality relative to that reference and retain a 3 mm
  // absolute guard against a jointly bad trajectory.
  require(
      max_delta < .005f && max_error <= max_fixed_error + 1e-5f &&
          max_fixed_error < .003f,
      "Adaptive pendulum exceeded fixed-reference trajectory/anchor quality");
}
void preflight_matches_retry() {
  auto config = inertial();
  config.timestep = 1. / 60;
  PhysicsWorld predicted(config), retried(config);
  CpuPolicy p;
  p.preflight = false;
  retried.set_cpu_policy(p);
  BodyDesc d;
  d.angular_velocity = {0, 0, 100};
  const auto a = predicted.create_body(d), b = retried.create_body(d);
  predicted.step();
  retried.step();
  require(predicted.last_step_report().attempts == 1 &&
              retried.last_step_report().attempts == 3 &&
              predicted.cpu_profile().preflight_level == 2,
          "Preflight failed to avoid known angular rejections");
  require(avbd::length(predicted.state(a).angular_velocity -
                       retried.state(b).angular_velocity) < 1e-6f &&
              predicted.state(a).rotation.w == retried.state(b).rotation.w,
          "Preflight changed the accepted subdivided result");
}
void sleeping_and_impulse() {
  PhysicsWorld world(inertial());
  CpuPolicy p;
  p.sleeping = true;
  world.set_cpu_policy(p);
  BodyDesc d;
  auto body = world.create_body(d);
  for (int i = 0; i < 65; ++i)
    world.step();
  require(world.cpu_profile().awake_bodies == 0,
          "Quiet free body failed to sleep");
  world.enqueue({body, {1, 0, 0}, {0, 0, 0}, world.step_count()});
  world.step();
  require(world.state(body).velocity.x > .9f &&
              world.cpu_profile().awake_bodies == 1,
          "Scheduled impulse failed to wake body before solve");
}
void sleep_policy_quality() {
  PhysicsWorld world(inertial());
  CpuPolicy p;
  p.sleeping = true;
  world.set_cpu_policy(p);
  BodyDesc moving;
  moving.velocity = {.02f, 0, 0};
  auto id = world.create_body(moving);
  for (int i = 0; i < 120; ++i)
    world.step();
  require(world.cpu_profile().awake_bodies == 1 &&
              std::abs(world.state(id).position.x - .02f) < 1e-5f,
          "Sleep policy froze motion above its configured threshold");
  bool rejected = false;
  p.sleep_delay = 0;
  try {
    world.set_cpu_policy(p);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Invalid sleep delay was accepted");
}
void specialized_equivalence() {
  for (int k = 1; k < 100; ++k) {
    auto a = avbd::diagonal(2.f + k, 3.f + k, 4.f + k);
    a[1][0] = .2f;
    a[2][0] = -.3f;
    a[2][1] = .4f;
    auto b = avbd::diagonal(5.f + k, 7.f + k, 8.f + k);
    b[1][0] = -.6f;
    b[2][0] = .1f;
    b[2][1] = .2f;
    avbd::float3 x, y, refx, refy;
    avbd::float3x3 cross{};
    solve_rigid_system(a, b, cross, {1, 2, 3}, {-2, 1, .5f}, x, y);
    avbd::solve(a, b, cross, {1, 2, 3}, {-2, 1, .5f}, refx, refy);
    require(avbd::length(x - refx) < 1e-6f && avbd::length(y - refy) < 1e-6f,
            "Uncoupled rigid specialization disagreed with general solve");
    cross[0][0] = .1f;
    solve_rigid_system(a, b, cross, {1, 2, 3}, {-2, 1, .5f}, x, y);
    avbd::solve(a, b, cross, {1, 2, 3}, {-2, 1, .5f}, refx, refy);
    require(avbd::length(x - refx) == 0 && avbd::length(y - refy) == 0,
            "Coupled specialization did not preserve general fallback");
  }
}
} // namespace
int main() {
  profiling_and_adaptive_quality();
  adaptive_joint_quality();
  preflight_matches_retry();
  sleeping_and_impulse();
  sleep_policy_quality();
  specialized_equivalence();
}
