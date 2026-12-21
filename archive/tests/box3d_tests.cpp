#include "avbd_toy.hpp"
#include "box3d_world.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace fidgets;
using namespace fidgets::physics;

namespace {
void check(bool value, const char *message) {
    if (!value) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
SceneBody dynamic_body(avbd::float3 position = {}) {
    SceneBody result;
    result.description.shape = Shape::sphere;
    result.description.size = {.4f, .4f, .4f};
    result.description.position = position;
    result.description.density = 2;
    return result;
}
} // namespace

int main() {
    SceneDescription scene;
    scene.world.gravity_z = 0;
    scene.world.timestep = 1.0 / 120;
    scene.bodies.push_back(dynamic_body());
    scene.impulses.push_back({0, 0, {1, 0, 0}, {0, 0, 0}});
    check(Box3dWorld::supported(scene).empty(), "minimal rigid scene should be supported");
    Box3dWorld world(scene, false);
    const auto initial = world.state(0);
    world.step();
    check(world.state(0).velocity.x > initial.velocity.x, "scheduled impulse must apply before step zero");
    world.angular_impulse(0, {0, 0, .01f});
    check(world.state(0).angular_velocity.z > 0, "angular impulse must reach Box3D body");
    world.transform(0, {1, 2, 3}, {0, 0, 0, 1});
    check(std::abs(world.state(0).position.y - 2) < 1e-5f, "transform must be observable");
    check(world.begin_grab(0, {}, {1, 2, 3}), "valid body must begin a grab");
    world.move_grab({2, 2, 3});
    world.step();
    check(world.state(0).position.x > 1, "moving a grab target must move its body");
    world.release_grab();
    check(world.body_count() == 1 && world.awake_count() >= 0, "world queries must remain valid after grab");
    SceneDescription fixed_scene;
    fixed_scene.bodies.push_back(dynamic_body());
    fixed_scene.bodies[0].description.motion = Motion::fixed;
    Box3dWorld fixed_world(fixed_scene, false);
    check(!fixed_world.begin_grab(0, {}, {}), "static body must reject a grab");
    SceneDescription damped = scene;
    damped.impulses.clear();
    damped.world.damping = 4;
    damped.bodies[0].description.velocity = {1, 0, 0};
    Box3dWorld damped_world(damped, false);
    const auto added = damped_world.add_body(damped.bodies[0].description);
    damped_world.step();
    check(damped_world.state(added).velocity.x < 1, "added body must inherit world damping");

    auto scheduled = scene;
    scheduled.world.damping = 0;
    scheduled.impulses = {{0, 2, {1, 0, 0}, {}}, {0, 0, {1, 0, 0}, {}}};
    Box3dWorld scheduled_world(scheduled, false);
    scheduled_world.step();
    const float first_impulse = scheduled_world.state(0).velocity.x;
    scheduled_world.step();
    check(std::abs(scheduled_world.state(0).velocity.x - first_impulse) < 1e-5f,
          "future command must wait for its authored step");
    scheduled_world.step();
    check(std::abs(scheduled_world.state(0).velocity.x - 2 * first_impulse) < 1e-5f,
          "unsorted commands must apply once at the correct step");

    SceneDescription invalid = scene;
    invalid.grains.emplace_back();
    check(!Box3dWorld::supported(invalid).empty(), "grains require explicit Box3D rejection");
    invalid = scene;
    invalid.constraints.push_back(SceneJoint{-1, 0, {}, {}, INFINITY, 0, 2});
    check(!Box3dWorld::supported(invalid).empty(), "gear joints require explicit Box3D rejection");
    invalid = scene;
    invalid.constraints.push_back(SceneSpring{-1, 0, {}, {}, 1, -1, 1, 0});
    check(!Box3dWorld::supported(invalid).empty(), "mounted springs require explicit Box3D rejection");
    invalid = scene;
    invalid.kinematic_velocities.push_back({0, 0, {}, {}});
    check(!Box3dWorld::supported(invalid).empty(), "kinematic commands require kinematic body targets");
    invalid = scene;
    invalid.constraints.push_back(SceneJoint{-1, 0, {}, {}, 0, 10});
    check(!Box3dWorld::supported(invalid).empty(),
          "zero linear stiffness must not silently become a rigid weld");

    invalid = scene;
    invalid.constraints.push_back(SceneJoint{0, 0, {}, {}});
    check(!Box3dWorld::supported(invalid).empty(), "self joint must be rejected before Box3D asserts");
    try {
        Box3dWorld rejected(invalid);
        check(false, "self joint constructor must throw");
    } catch (const std::invalid_argument &) {
    }
    invalid.constraints.clear();
    invalid.constraints.push_back(SceneSpring{0, 0});
    check(!Box3dWorld::supported(invalid).empty(), "self spring must be rejected");
    invalid = scene;
    invalid.world.timestep = std::numeric_limits<double>::denorm_min();
    check(!Box3dWorld::supported(invalid).empty(), "underflowing timestep must be rejected");
    invalid.world.timestep = std::numeric_limits<double>::max();
    check(!Box3dWorld::supported(invalid).empty(), "overflowing timestep must be rejected");
    auto normalized = scene;
    normalized.bodies[0].description.rotation = {0, 0, 0, 2};
    Box3dWorld normalized_world(normalized);
    check(std::abs(normalized_world.state(0).rotation.w - 1) < 1e-6f, "creation normalizes rotation");
    normalized_world.transform(0, {}, {0, 0, 0, 2});
    check(std::abs(normalized_world.state(0).rotation.w - 1) < 1e-6f, "transform normalizes rotation");
    const auto must_reject = [&](auto operation) {
        try {
            operation();
            check(false, "invalid public input must throw");
        } catch (const std::invalid_argument &) {
        }
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    must_reject([&] { world.impulse(0, {nan, 0, 0}, {}); });
    must_reject([&] { world.impulse(0, {}, {inf, 0, 0}); });
    must_reject([&] { world.angular_impulse(0, {inf, 0, 0}); });
    must_reject([&] { world.transform(0, {}, {0, 0, 0, 0}); });

    SceneDescription joint_scene;
    joint_scene.world.gravity_z = 0;
    joint_scene.bodies.push_back(dynamic_body());
    joint_scene.bodies.push_back(dynamic_body({0, 0, 1}));
    joint_scene.constraints.push_back(SceneJoint{0, 1, {0, 0, .2f}, {0, 0, -.2f}});
    check(Box3dWorld::supported(joint_scene).empty(), "paired ball anchors should be representable");
    Box3dWorld joint_world(joint_scene, false);
    joint_world.remove_constraint(0);
    check(joint_world.body_count() == 2, "constraint removal must retain bodies");
    joint_scene.constraints.clear();
    joint_scene.constraints.push_back(SceneJoint{0, 1, {}, {}, 0, 0});
    check(Box3dWorld::supported(joint_scene).empty(), "serialized IgnoreCollision pair should be supported");
    Box3dWorld filter_world(joint_scene, false);
    filter_world.step();

    AvbdToy toy;
    toy.set_scene(AvbdToy::Scene::shared_assemblies);
    check(Box3dWorld::supported(toy.authored_scene()).empty(), "shared assemblies must be Box3D-compatible");
    toy.set_box3d(true);
    check(toy.box3d_ready(), "AvbdToy must construct its Box3D backend");
    const auto dynamic = *std::find_if(toy.world().bodies().begin(), toy.world().bodies().end(),
                                       [&](BodyId id) { return toy.world().state(id).mass > 0; });
    const auto before_move = toy.world().state(dynamic);
    toy.advance(.1, false);
    const auto moved = toy.world().state(dynamic);
    check(avbd::length(moved.position - before_move.position) > 1e-5f ||
              avbd::length(moved.velocity - before_move.velocity) > 1e-5f,
          "selected dynamic body must advance through Box3D");
    const auto before_pause = moved;
    toy.advance(1, true);
    const auto after_pause = toy.world().state(dynamic);
    check(avbd::length(after_pause.position - before_pause.position) == 0 &&
              avbd::length(after_pause.velocity - before_pause.velocity) == 0,
          "paused Box3D backend must retain dynamic pose and velocity");
    toy.nudge();
    toy.advance(1.0 / 60, false);
    const auto count = toy.world().bodies().size();
    toy.drop_ball(1);
    check(toy.world().bodies().size() == count + 1, "drop_ball must bridge a new body into Box3D");
    toy.advance(1.0 / 30, false);
    toy.reset();
    check(toy.box3d_ready(), "reset must recreate the selected Box3D backend");
    toy.set_box3d(false);
    check(!toy.box3d_ready(), "backend toggle must restore AVBD");

    toy.set_scene(AvbdToy::Scene::chain_reaction_table);
    toy.set_box3d(true);
    check(toy.box3d_ready() && toy.trigger_constraint() >= 0,
          "Box3D chain reaction needs a releasable trigger constraint");
    toy.nudge();
    toy.advance(1.0 / 60, false);
}
