#include "physics_engine/collision/bvh.hpp"
#include "physics_engine/collision/rigid_broadphase.hpp"
#include "physics_engine/rigid_activity.hpp"
#include <cstdlib>
#include <iostream>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool value, const char *message) {
  if (!value) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
void settle_and_wake_island() {
  avbd::Solver solver;
  auto *a = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {-4, 0, 0});
  auto *b = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {4, 0, 0});
  new avbd::Spring(&solver, a, b, {}, {}, 1, 8);
  RigidActivity activity;
  for (int i = 0; i < 31; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  require(activity.sleep_count() == 2, "Quiet dynamic island did not sleep");
  b->velocityLin = {1, 0, 0};
  activity.prepare(solver, true, 1. / 60);
  require(activity.awake_count() == 2,
          "Active island member did not wake sleeping neighbour");
  b->velocityLin = {};
  for (int i = 0; i < 31; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  activity.wake(a);
  require(activity.awake_count() == 2,
          "Waking one dynamic island member did not wake the island");
  activity.accepted(solver, 1. / 60);
  b->mass = 2;
  activity.prepare(solver, true, 1. / 60);
  require(activity.active(a) && activity.active(b),
          "External mass edit did not wake the island");
}
void gravity_change_wakes_before_solve() {
  avbd::Solver solver;
  auto *body = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
  RigidActivity activity;
  for (int i = 0; i < 31; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  require(!activity.active(body),
          "Quiet body did not sleep before gravity edit");
  solver.gravity += 1;
  activity.prepare(solver, true, 1. / 60);
  require(activity.active(body), "Gravity edit did not wake before solve");
}
void released_constraint_and_deleted_body_are_safe() {
  avbd::Solver solver;
  auto *a = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {-4, 0, 0});
  auto *b = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {4, 0, 0});
  auto *joint = new avbd::Joint(&solver, a, b, {}, {});
  RigidActivity activity;
  for (int i = 0; i < 31; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  require(activity.sleep_count() == 2,
          "Jointed island did not settle before release");
  delete joint;
  activity.prepare(solver, true, 1. / 60);
  require(activity.awake_count() == 2,
          "Released constraint did not wake prior island");
  delete b;
  activity.prepare(solver, true, 1. / 60);
  require(activity.awake_count() == 1,
          "Deleted body left stale activity state");
}
void moving_static_boundary_wakes() {
  avbd::Solver solver;
  auto *floor = new avbd::Rigid(&solver, {2, 2, 1}, 0, .5f, {0, 0, 0});
  auto *body = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {0, 0, 1});
  new avbd::Joint(&solver, floor, body, {}, {});
  RigidActivity activity;
  for (int i = 0; i < 31; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  require(!activity.active(body), "Dynamic body unexpectedly remained awake");
  floor->positionLin.x += 1;
  activity.prepare(solver, true, 1. / 60);
  require(activity.active(body),
          "Moving static boundary did not wake attached dynamic body");
}
void history_restores_sleep_and_quiet_time() {
  avbd::Solver solver;
  auto *body = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {});
  RigidActivity activity;
  for (int i = 0; i < 20; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  RigidActivity::History history;
  activity.capture(history);
  activity.wake(body);
  activity.restore(history);
  for (int i = 0; i < 11; ++i) {
    activity.prepare(solver, true, 1. / 60);
    activity.accepted(solver, 1. / 60);
  }
  require(activity.sleep_count() == 1, "Rollback lost accumulated quiet time");
  activity.capture(history);
  activity.wake(body);
  require(activity.active(body), "Wake test failed");
  activity.restore(history);
  require(!activity.active(body), "Rollback lost sleeping activity state");
  // A newly inserted fixed obstacle must participate in wake detection.
  auto *fixed = new avbd::Rigid(&solver, {1, 1, 1}, 0, .5f, {.9f, 0, 0});
  activity.prepare(solver, true, 1. / 60);
  require(activity.active(fixed),
          "New fixed obstacle did not mark moved boundary");
}
void incremental_tree_matches_rebuild() {
  std::vector<Bounds> bounds{{{-1, -1, -1}, {1, 1, 1}},
                             {{4, -1, -1}, {6, 1, 1}},
                             {{9, -1, -1}, {11, 1, 1}}};
  BoundsTree incremental, rebuilt;
  incremental.build(bounds);
  bounds[1] = {{-.5f, -1, -1}, {.5f, 1, 1}};
  incremental.update(bounds, {1});
  rebuilt.build(bounds);
  std::vector<std::uint32_t> a, b;
  incremental.query({{-1, -1, -1}, {1, 1, 1}}, [&](auto i) { a.push_back(i); });
  rebuilt.query({{-1, -1, -1}, {1, 1, 1}}, [&](auto i) { b.push_back(i); });
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  require(a == b, "Incremental BVH update differed from topology rebuild");
}
} // namespace
int main() {
  settle_and_wake_island();
  moving_static_boundary_wakes();
  gravity_change_wakes_before_solve();
  released_constraint_and_deleted_body_are_safe();
  history_restores_sleep_and_quiet_time();
  incremental_tree_matches_rebuild();
  std::cout << "Rigid activity checks passed\n";
}
