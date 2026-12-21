#include "avbd_toy.hpp"
#include "box3d_world.hpp"
#include "physics_engine/scene.hpp"
#include "rigid_benchmark_fixture.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Reproducible CPU solver comparison.  Timings include only step(), never
// scene conversion, construction, state readback, or rendering.
namespace {
using fidgets::physics::BodyDesc;
using fidgets::physics::BodyState;
using fidgets::physics::CpuPolicy;
using fidgets::physics::CpuProfile;
using fidgets::physics::Motion;
using fidgets::physics::SceneDescription;
using fidgets::physics::SceneImpulse;
using fidgets::physics::Shape;

constexpr int warmup_steps = 120;
constexpr double dt = 1.0 / 120.0;
int scheduled_steps = 600;

struct Workload {
  std::string name;
  SceneDescription scene;
  std::string mode = "settling";
  // All supplied workloads have a horizontal floor near z == 0.  This leaves
  // ample tolerance for different contact slop while still catching escapes.
  float floor_limit = -.75f;
};

struct Run {
  std::vector<double> samples_ms;
  double total_ms = 0;
  std::size_t bodies = 0;
  double awake_sum = 0;
  std::size_t awake_samples = 0;
  std::uint64_t attempted_substeps = 0, committed_substeps = 0, retries = 0;
  CpuProfile profile{};
  bool profiled = false;
};

void add_profile(CpuProfile &to, const CpuProfile &from) {
  to.total_ms += from.total_ms;
  to.checkpoint_ms += from.checkpoint_ms;
  to.commands_ms += from.commands_ms;
  to.broadphase_ms += from.broadphase_ms;
  to.preparation_ms += from.preparation_ms;
  to.primal_ms += from.primal_ms;
  to.dual_ms += from.dual_ms;
  to.finish_ms += from.finish_ms;
  to.domains_ms += from.domains_ms;
  to.validation_ms += from.validation_ms;
  to.bodies += from.bodies;
  to.awake_bodies += from.awake_bodies;
  to.forces += from.forces;
  to.contacts += from.contacts;
  to.checkpoint_bytes += from.checkpoint_bytes;
  to.buffer_growths += from.buffer_growths;
  to.moved_proxies += from.moved_proxies;
  to.broadphase_rebuilds += from.broadphase_rebuilds;
  to.manifold_allocations += from.manifold_allocations;
  to.iterations += from.iterations;
  to.attempts += from.attempts;
  to.rejected_attempts += from.rejected_attempts;
  to.preflight_level += from.preflight_level;
}

bool finite(const BodyState &s) {
  return std::isfinite(s.position.x) && std::isfinite(s.position.y) &&
         std::isfinite(s.position.z) && std::isfinite(s.velocity.x) &&
         std::isfinite(s.velocity.y) && std::isfinite(s.velocity.z) &&
         std::isfinite(s.angular_velocity.x) &&
         std::isfinite(s.angular_velocity.y) &&
         std::isfinite(s.angular_velocity.z) && std::isfinite(s.rotation.x) &&
         std::isfinite(s.rotation.y) && std::isfinite(s.rotation.z) &&
         std::isfinite(s.rotation.w);
}

void configure(SceneDescription &scene, unsigned substeps) {
  scene.world.timestep = dt;
  scene.world.iterations = 12;
  scene.world.max_substeps = substeps;
  // Keep the reference world's normal transactional retry budget.
  scene.world.max_step_halvings = 3;
}

float mass(const BodyDesc &body) {
  if (body.shape == Shape::sphere) {
    const float radius = body.size.x * .5f;
    return body.density * (4.f / 3.f) * 3.14159265358979323846f * radius *
           radius * radius;
  }
  return body.density * body.size.x * body.size.y * body.size.z;
}

void add_impulse(SceneDescription &scene, bool every_dynamic = false) {
  std::vector<unsigned> bodies;
  for (unsigned i = 0; i < scene.bodies.size(); ++i)
    if (scene.bodies[i].description.motion == Motion::dynamic) {
      bodies.push_back(i);
      if (!every_dynamic)
        break;
    }
  if (bodies.empty())
    return;
  // Scheduled commands reach both backends through SceneDescription. They
  // begin after warmup and keep the active fixtures from remaining asleep.
  for (std::uint64_t step = warmup_steps;
       step < std::uint64_t(warmup_steps + scheduled_steps); step += 120) {
    const float delta = (((step - warmup_steps) / 120) & 1) == 0 ? .03f : .06f;
    for (const auto body : bodies) {
      const float impulse = every_dynamic
                                ? mass(scene.bodies[body].description) * delta
                            : (((step - warmup_steps) / 120) & 1) == 0 ? .1f
                                                                       : .2f;
      scene.impulses.push_back(
          SceneImpulse{body,
                       step,
                       {impulse, every_dynamic ? impulse * .25f : .05f, 0},
                       scene.bodies[body].description.position});
    }
  }
}

SceneDescription tower_grid(int side, bool disturbed = false) {
  SceneDescription scene;
  configure(scene, 4);
  BodyDesc floor;
  floor.motion = Motion::fixed;
  floor.size = {float(side * 2 + 2), float(side * 2 + 2), .2f};
  floor.position.z = -.1f;
  scene.bodies.push_back({"floor", floor});
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x)
      for (int z = 0; z < 5; ++z) {
        BodyDesc block;
        block.size = {.85f, .85f, .6f};
        block.position = {float(2 * x - side + 1), float(2 * y - side + 1),
                          .3f + .6f * z};
        scene.bodies.push_back({"tower block", block});
      }
  if (disturbed)
    add_impulse(scene, true);
  return scene;
}

SceneDescription sphere_pile() {
  SceneDescription scene;
  configure(scene, 4);
  BodyDesc floor;
  floor.motion = Motion::fixed;
  floor.size = {12, 12, .2f};
  floor.position.z = -.1f;
  scene.bodies.push_back({"floor", floor});
  // 15 + 13 + ... + 1 = 64 spheres: a compact contact-heavy workload.
  for (int row = 0; row < 8; ++row)
    for (int x = row; x < 15 - row; ++x) {
      BodyDesc sphere;
      sphere.shape = Shape::sphere;
      sphere.size = {.45f, .45f, .45f};
      sphere.density = 2;
      sphere.position = {(x - 7) * .47f, 0, .225f + row * .42f};
      scene.bodies.push_back({"sphere", sphere});
    }
  add_impulse(scene);
  return scene;
}

SceneDescription authored(fidgets::AvbdToy::Scene which) {
  fidgets::AvbdToy toy;
  toy.iterations = 12;
  toy.set_scene(which);
  auto scene = toy.authored_scene();
  configure(scene, 4);
  add_impulse(scene);
  return scene;
}

std::size_t avbd_dynamic_bodies_processed(const SceneDescription &scene) {
  return static_cast<std::size_t>(std::count_if(
      scene.bodies.begin(), scene.bodies.end(), [](const auto &body) {
        return body.description.motion == Motion::dynamic;
      }));
}

bool valid(const fidgets::physics::SceneInstance &instance, float floor_limit) {
  for (const auto id : instance.bodies) {
    const auto state = instance.world->state(id);
    if (!finite(state) || state.position.z < floor_limit)
      return false;
  }
  return true;
}

bool valid(const fidgets::Box3dWorld &world, float floor_limit) {
  for (std::size_t i = 0; i < world.body_count(); ++i) {
    const auto state = world.state(i);
    if (!finite(state) || state.position.z < floor_limit)
      return false;
  }
  return true;
}

struct StepCounts {
  std::uint32_t attempted = 0, committed = 0, retries = 0;
};

template <class Step, class Awake, class Counts, class Validate, class Profile>
Run run(int steps, Step step, Awake awake, Counts counts, Validate validate,
        Profile profile, std::size_t body_count) {
  for (int i = 0; i < warmup_steps; ++i)
    step();
  if (!validate())
    throw std::runtime_error(
        "warmup failed finite-state/floor containment validation");
  Run result;
  result.bodies = body_count;
  result.samples_ms.reserve(steps);
  for (int i = 0; i < steps; ++i) {
    const auto start = std::chrono::steady_clock::now();
    step();
    const auto end = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double, std::milli>(end - start).count();
    result.samples_ms.push_back(elapsed);
    result.total_ms += elapsed;
    result.awake_sum += awake();
    ++result.awake_samples;
    const auto count = counts();
    result.attempted_substeps += count.attempted;
    result.committed_substeps += count.committed;
    result.retries += count.retries;
    profile(result);
  }
  if (!validate())
    throw std::runtime_error(
        "measured run failed finite-state/floor containment validation");
  return result;
}

Run avbd_run(const Workload &workload, int steps, const CpuPolicy &policy) {
  auto instance = fidgets::physics::instantiate_scene(workload.scene);
  instance.world->set_cpu_policy(policy);
  return run(
      steps, [&] { instance.world->step(); },
      [&] {
        return policy.sleeping ? instance.world->cpu_profile().awake_bodies
                               : avbd_dynamic_bodies_processed(workload.scene);
      },
      [&] {
        const auto &report = instance.world->last_step_report();
        return StepCounts{report.attempted_substeps, report.committed_substeps,
                          report.attempts > 0 ? report.attempts - 1 : 0};
      },
      [&] { return valid(instance, workload.floor_limit); },
      [&](Run &result) {
        if (policy.profiling) {
          add_profile(result.profile, instance.world->cpu_profile());
          result.profiled = true;
        }
      },
      instance.bodies.size());
}

Run box3d_run(const Workload &workload, int steps, bool sleep) {
  fidgets::Box3dWorld world(workload.scene, sleep);
  return run(
      steps, [&] { world.step(); }, [&] { return world.awake_count(); },
      [] { return StepCounts{4, 4, 0}; },
      [&] { return valid(world, workload.floor_limit); }, [](Run &) {},
      world.body_count());
}

struct Aggregate {
  std::vector<double> samples_ms;
  double total_ms = 0, awake_sum = 0;
  std::size_t awake_samples = 0, bodies = 0;
  std::uint64_t attempted_substeps = 0, committed_substeps = 0, retries = 0;
  CpuProfile profile{};
  bool profiled = false;
};

void append(Aggregate &to, Run &&from) {
  to.samples_ms.insert(to.samples_ms.end(), from.samples_ms.begin(),
                       from.samples_ms.end());
  to.total_ms += from.total_ms;
  to.awake_sum += from.awake_sum;
  to.awake_samples += from.awake_samples;
  to.bodies = from.bodies;
  to.attempted_substeps += from.attempted_substeps;
  to.committed_substeps += from.committed_substeps;
  to.retries += from.retries;
  if (from.profiled) {
    add_profile(to.profile, from.profile);
    to.profiled = true;
  }
}

double percentile(std::vector<double> samples, double fraction) {
  std::sort(samples.begin(), samples.end());
  return samples[std::min(samples.size() - 1,
                          static_cast<std::size_t>(fraction * samples.size()))];
}

std::string json_string(const std::string &value) {
  std::string result;
  result.reserve(value.size() + 2);
  result += '"';
  for (const char c : value) {
    switch (c) {
    case '"':
      result += "\\\"";
      break;
    case '\\':
      result += "\\\\";
      break;
    case '\n':
      result += "\\n";
      break;
    case '\r':
      result += "\\r";
      break;
    case '\t':
      result += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20)
        result += ' ';
      else
        result += c;
    }
  }
  result += '"';
  return result;
}

void print_result(std::ostream &out, const char *name,
                  const char *activity_label, const Aggregate &result,
                  int steps, int repeats) {
  const double simulated_ms = dt * 1000.0 * steps * repeats;
  out << "{\"backend\":\"" << name << "\",\"bodies\":" << result.bodies
      << ",\"step_ms\":{\"p50\":" << percentile(result.samples_ms, .5)
      << ",\"p95\":" << percentile(result.samples_ms, .95)
      << "},\"total_ms\":" << result.total_ms
      << ",\"real_time\":" << simulated_ms / result.total_ms << ",\""
      << activity_label << "\":" << result.awake_sum / result.awake_samples
      << ",\"substeps\":{\"attempted\":" << result.attempted_substeps
      << ",\"committed\":" << result.committed_substeps
      << ",\"retries\":" << result.retries << "}";
  if (result.profiled) {
    const auto n = double(steps) * repeats;
    const auto &p = result.profile;
    out << ",\"profile\":{\"phase_ms\":{\"total\":" << p.total_ms / n
        << ",\"checkpoint\":" << p.checkpoint_ms / n
        << ",\"commands\":" << p.commands_ms / n
        << ",\"broadphase\":" << p.broadphase_ms / n
        << ",\"preparation\":" << p.preparation_ms / n
        << ",\"primal\":" << p.primal_ms / n << ",\"dual\":" << p.dual_ms / n
        << ",\"finish\":" << p.finish_ms / n
        << ",\"domains\":" << p.domains_ms / n
        << ",\"validation\":" << p.validation_ms / n
        << "},\"counters\":{\"bodies\":" << p.bodies / n
        << ",\"awake_bodies\":" << p.awake_bodies / n
        << ",\"forces\":" << p.forces / n << ",\"contacts\":" << p.contacts / n
        << ",\"checkpoint_bytes\":" << p.checkpoint_bytes / n
        << ",\"buffer_growths\":" << p.buffer_growths / n
        << ",\"moved_proxies\":" << p.moved_proxies / n
        << ",\"broadphase_rebuilds\":" << p.broadphase_rebuilds / n
        << ",\"manifold_allocations\":" << p.manifold_allocations / n
        << ",\"iterations\":" << p.iterations / n
        << ",\"attempts\":" << p.attempts / n
        << ",\"rejected_attempts\":" << p.rejected_attempts / n
        << ",\"preflight_level\":" << p.preflight_level / n << "}}";
  }
  out << '}';
}

struct BackendResult {
  Aggregate aggregate;
  bool failed = false;
  std::string reason;
};

void print_backend(std::ostream &out, const char *name,
                   const char *activity_label, const BackendResult &result,
                   int steps, int repeats) {
  if (result.failed) {
    out << "{\"backend\":" << json_string(name)
        << ",\"failed\":true,\"reason\":" << json_string(result.reason) << '}';
    return;
  }
  print_result(out, name, activity_label, result.aggregate, steps, repeats);
}

} // namespace

int main(int argc, char **argv) {
  const int steps = argc > 1 ? std::atoi(argv[1]) : 600;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
  const std::string cpu_mode = argc > 3 ? argv[3] : "fixed";
  // The active 321-body fixture writes one command per dynamic body every
  // 120 steps; stay within SceneDescription's 65536-command safety bound.
  if (argc > 4 || steps < 60 || steps > 24000 || repeats < 1 || repeats > 100 ||
      (cpu_mode != "fixed" && cpu_mode != "adaptive" && cpu_mode != "sleep" &&
       cpu_mode != "optimized" && cpu_mode != "profile")) {
    std::cerr << "Usage: fidgets_box3d_benchmark [STEPS 60..24000] [REPEATS "
                 "1..100] [fixed|adaptive|sleep|optimized|profile]\n";
    return 1;
  }
  scheduled_steps = steps;
  CpuPolicy avbd_policy;
  if (cpu_mode == "adaptive" || cpu_mode == "optimized")
    avbd_policy.adaptive_iterations = true;
  if (cpu_mode == "sleep" || cpu_mode == "optimized")
    avbd_policy.sleeping = true;
  if (cpu_mode == "profile")
    avbd_policy.profiling = true;

  std::ostringstream output;
  output << std::setprecision(9);
  bool failed = false;
  try {
    const auto shared_workloads =
        fidgets::tests::rigid_benchmark::workloads(steps);
    std::vector<Workload> workloads;
    workloads.reserve(shared_workloads.size());
    for (const auto &item : shared_workloads)
      workloads.push_back({item.name, item.scene, item.mode, item.floor_limit});

    output << "{\"dt\":" << dt
           << ",\"avbd_iterations\":12,\"avbd_max_step_halvings\":3"
           << ",\"avbd_cpu_mode\":" << json_string(cpu_mode)
           << ",\"avbd_policy\":{\"sleeping\":"
           << (avbd_policy.sleeping ? "true" : "false")
           << ",\"adaptive_iterations\":"
           << (avbd_policy.adaptive_iterations ? "true" : "false")
           << ",\"preflight\":" << (avbd_policy.preflight ? "true" : "false")
           << ",\"sleep_linear_velocity\":" << avbd_policy.sleep_linear_velocity
           << ",\"sleep_angular_velocity\":"
           << avbd_policy.sleep_angular_velocity
           << ",\"sleep_delay\":" << avbd_policy.sleep_delay
           << ",\"minimum_iterations\":" << avbd_policy.minimum_iterations
           << ",\"converged_iterations\":" << avbd_policy.converged_iterations
           << ",\"linear_tolerance\":" << avbd_policy.linear_tolerance
           << ",\"angular_tolerance\":" << avbd_policy.angular_tolerance << "}"
           << ",\"box3d_substeps\":4,\"warmup_steps\":" << warmup_steps
           << ",\"steps\":" << steps << ",\"repeats\":" << repeats
           << ",\"fixtures\":[";
    bool first_fixture = true;
    for (const auto &workload : workloads) {
      const std::string support_error =
          fidgets::Box3dWorld::supported(workload.scene);
      if (!first_fixture)
        output << ',';
      first_fixture = false;
      output << "{\"name\":\"" << workload.name << "\",\"mode\":\""
             << workload.mode << "\"";
      if (!support_error.empty()) {
        output << ",\"skipped\":true,\"reason\":" << json_string(support_error)
               << '}';
        continue;
      }
      BackendResult avbd, box_no_sleep, box_sleep;
      const auto record = [&](BackendResult &result, const auto &operation) {
        if (result.failed)
          return;
        try {
          append(result.aggregate, operation());
        } catch (const std::exception &error) {
          result.failed = true;
          result.reason = error.what();
          failed = true;
        } catch (...) {
          result.failed = true;
          result.reason = "non-standard exception";
          failed = true;
        }
      };
      for (int repeat = 0; repeat < repeats; ++repeat) {
        // Rotate each backend through the first, middle and final slot.
        // Every run gets a fresh scene/world.
        if (repeat % 3 == 0) {
          record(avbd, [&] { return avbd_run(workload, steps, avbd_policy); });
          record(box_no_sleep,
                 [&] { return box3d_run(workload, steps, false); });
          record(box_sleep, [&] { return box3d_run(workload, steps, true); });
        } else if (repeat % 3 == 1) {
          record(box_sleep, [&] { return box3d_run(workload, steps, true); });
          record(box_no_sleep,
                 [&] { return box3d_run(workload, steps, false); });
          record(avbd, [&] { return avbd_run(workload, steps, avbd_policy); });
        } else {
          record(box_no_sleep,
                 [&] { return box3d_run(workload, steps, false); });
          record(avbd, [&] { return avbd_run(workload, steps, avbd_policy); });
          record(box_sleep, [&] { return box3d_run(workload, steps, true); });
        }
      }
      output << ",\"results\":[";
      print_backend(output, "AVBD CPU",
                    avbd_policy.sleeping ? "mean_awake_bodies"
                                         : "mean_dynamic_bodies_processed",
                    avbd, steps, repeats);
      output << ',';
      print_backend(output, "Box3D sleep disabled", "mean_awake", box_no_sleep,
                    steps, repeats);
      output << ',';
      print_backend(output, "Box3D sleep enabled", "mean_awake", box_sleep,
                    steps, repeats);
      output << "]}";
    }
    output << "]}";
  } catch (const std::exception &error) {
    std::cout << "{\"failed\":true,\"reason\":" << json_string(error.what())
              << "}\n";
    return 1;
  }
  std::cout << output.str() << '\n';
  return failed ? 1 : 0;
}
