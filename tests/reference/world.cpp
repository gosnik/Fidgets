// States of the C++ PhysicsWorld, read by tests/robot_features.rs.
#include "physics_engine/world.hpp"
#include <cstdio>
#include <vector>
using namespace fidgets;
using namespace fidgets::physics;

static void print(const char *kind, unsigned step, const PhysicsWorld &w, const std::vector<BodyId> &ids) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto b = w.state(ids[i]);
        std::printf("%s %u %zu %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", kind, step, i,
                    b.position.x, b.position.y, b.position.z, b.rotation.x, b.rotation.y, b.rotation.z, b.rotation.w,
                    b.velocity.x, b.velocity.y, b.velocity.z, b.angular_velocity.x, b.angular_velocity.y,
                    b.angular_velocity.z, b.mass, b.inertia.x, b.inertia.y, b.inertia.z);
    }
}

static BodyDesc box(avbd::float3 position, Motion motion = Motion::dynamic) {
    BodyDesc d;
    d.size = {.6f, .3f, .2f};
    d.density = 2;
    d.position = position;
    d.motion = motion;
    return d;
}

int main() {
    WorldConfig config;
    config.timestep = 1.0 / 120;
    config.gravity_z = -10;
    config.iterations = 40;
    {
        config.damping = .7f;
        PhysicsWorld w(config);
        auto d = box({0, 0, 5});
        d.velocity = {1, 0, 0};
        d.rotation = {0.f, 0.19866933f, 0.f, 0.98006658f};
        const std::vector<BodyId> ids{w.create_body(d)};
        std::printf("case impulses\n");
        print("initial", 0, w, ids);
        w.enqueue(ImpulseCommand{ids[0], {.02f, .05f, .1f}, {.2f, .1f, 0}, 3, PointSpace::local});
        w.enqueue(ImpulseCommand{ids[0], {0, -.03f, 0}, {}, 3, PointSpace::local});
        w.enqueue(ImpulseCommand{ids[0], {.05f, 0, 0}, {.1f, .2f, 4.7f}, 30, PointSpace::world});
        for (unsigned step = 1; step <= 60; ++step) {
            w.step();
            if (step % 15 == 0 || step == 4) print("body", step, w, ids);
        }
    }
    {
        config.damping = 0;
        config.gravity_z = 0;
        PhysicsWorld w(config);
        auto spinner = box({0, 0, 0});
        spinner.angular_velocity = {0, 90, 3};
        const std::vector<BodyId> ids{w.create_body(spinner)};
        std::printf("case subdivided\n");
        print("initial", 0, w, ids);
        for (unsigned step = 1; step <= 6; ++step) {
            w.step();
            std::printf("report %u 0 %u\n", step, w.last_step_report().subdivision_level);
            print("body", step, w, ids);
        }
    }
    {
        // A rod on a kinematic turntable that also rises, joined at its rim.
        config.gravity_z = -10;
        PhysicsWorld w(config);
        auto table = box({0, 0, 0}, Motion::kinematic);
        table.angular_velocity = {0, 0, 2};
        auto rod = box({.6f, 0, 0});
        rod.velocity = {0, 1.2f, 0};
        rod.angular_velocity = {0, 0, 2};
        const std::vector<BodyId> ids{w.create_body(table), w.create_body(rod)};
        JointDesc joint;
        joint.a = ids[0];
        joint.b = ids[1];
        joint.anchor_a = {.3f, 0, 0};
        joint.anchor_b = {-.3f, 0, 0};
        joint.angular_stiffness = INFINITY;
        w.create_joint(joint);
        std::printf("case turntable\n");
        print("initial", 0, w, ids);
        w.enqueue_kinematic_velocity(KinematicVelocityCommand{ids[0], {0, 0, .5f}, {0, 0, 1}, 60});
        for (unsigned step = 1; step <= 120; ++step) {
            w.step();
            if (step % 30 == 0) print("body", step, w, ids);
        }
    }
}
