#include "physics_engine/world.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
DeformableDesc sheet(float mass, float friction) {
    DeformableDesc desc;
    desc.collision = DeformableDesc::Collision::frictional_spheres;
    desc.friction = friction;
    desc.nodes = {{{-2, -1, 0}, {}, mass}, {{2, -1, 0}, {}, mass}, {{0, 2, 0}, {}, mass}};
    desc.surface = {{0, 1, 2}};
    return desc;
}
BodyDesc sphere(float friction) {
    BodyDesc desc;
    desc.shape = Shape::sphere;
    desc.density = 1 / .5235987756f;
    desc.position = {0, 0, .5f};
    desc.friction = friction;
    return desc;
}
avbd::float3 spin(const BodyState &s) {
    auto w = avbd::rotate(avbd::conjugate(s.rotation), s.angular_velocity);
    return avbd::rotate(s.rotation, {s.inertia.x * w.x, s.inertia.y * w.y, s.inertia.z * w.z});
}
void analytic_impact() {
    for (float vertex_mass : {0.f, 1.f})
        for (float mu : {0.f, .1f, 1.f}) {
            WorldConfig config;
            config.gravity_z = config.damping = 0;
            PhysicsWorld world(config);
            world.set_coupling_iterations(128);
            auto mesh = world.create_deformable(sheet(vertex_mass, mu));
            auto desc = sphere(mu);
            desc.velocity = {1, 0, -1};
            auto body = world.create_body(desc);
            world.step();
            const auto s = world.state(body);
            const float surface_inverse_mass = vertex_mass > 0 ? 1.f / 3 : 0;
            const float normal_impulse = 1 / (1 + surface_inverse_mass);
            const float tangent_impulse = std::min(mu * normal_impulse, 1 / (3.5f + surface_inverse_mass));
            auto momentum = s.velocity * s.mass;
            auto angular = avbd::cross(s.position, momentum) + spin(s);
            float energy =
                .5f * s.mass * avbd::lengthSq(s.velocity) + .5f * avbd::dot(spin(s), s.angular_velocity);
            for (auto &node : world.deformable(mesh).nodes())
                if (node.inverse_mass > 0) {
                    momentum += node.velocity / node.inverse_mass;
                    angular += avbd::cross(node.position, node.velocity / node.inverse_mass);
                    energy += .5f * avbd::lengthSq(node.velocity) / node.inverse_mass;
                }
            std::cout << "friction mass " << vertex_mass << " mu " << mu << " vx " << s.velocity.x << " wy "
                      << s.angular_velocity.y << " expected impulse " << tangent_impulse << " residual "
                      << world.coupling_error() << '\n';
            require(std::abs(s.velocity.x - (1 - tangent_impulse)) < .003f,
                    "Friction impulse differs from analytic sticking/sliding response");
            require(std::abs(s.angular_velocity.y - 5 * tangent_impulse) < .005f,
                    "Friction failed to transfer the sphere surface torque");
            require(std::abs(s.velocity.z - (-1 + normal_impulse)) < .002f,
                    "Friction corrupted the normal impact response");
            require(energy < 1.0001f, "Frictional impact added energy");
            require(world.coupling_converged(), "Friction impact exhausted the interface budget");
            if (vertex_mass > 0) {
                require(avbd::length(momentum - avbd::float3{1, 0, -1}) < .001f,
                        "Frictional surface failed equal/opposite linear exchange");
                // Impacts have an O(dt) angular residual with the implicit
                // position update and frozen patch. Also require refinement.
                require(avbd::length(angular - avbd::float3{0, .5f, 0}) < .008f,
                        "Frictional surface angular momentum residual is excessive");
            }
        }
}
void isotropic_and_separating() {
    for (float vz : {-1.f, 1.f}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        world.create_deformable(sheet(0, .1f));
        auto desc = sphere(.1f);
        desc.velocity = {1.2f, 1.6f, vz};
        auto body = world.create_body(desc);
        world.step();
        auto s = world.state(body);
        if (vz < 0) {
            auto impulse = avbd::float3{desc.velocity.x - s.velocity.x, desc.velocity.y - s.velocity.y, 0};
            require(std::abs(avbd::length(impulse) - .1f) < .001f,
                    "Diagonal sliding exceeded the circular Coulomb bound");
            require(std::abs(impulse.x / impulse.y - .75f) < .002f,
                    "Coulomb friction depends on tangent coordinate axes");
        } else {
            require(avbd::length(s.velocity - desc.velocity) < 1e-5f &&
                        avbd::length(s.angular_velocity) < 1e-5f,
                    "Separated contact exerted friction or attraction");
        }
    }
}
void rolling() {
    WorldConfig config;
    config.damping = 0;
    PhysicsWorld world(config);
    world.set_coupling_iterations(128);
    auto desc = sheet(0, .6f);
    desc.nodes = {{{-10, -10, 0}, {}, 0}, {{10, -10, 0}, {}, 0}, {{0, 10, 0}, {}, 0}};
    world.create_deformable(desc);
    auto ball = sphere(.6f);
    ball.velocity = {1, 0, 0};
    ball.angular_velocity = {0, 2, 0};
    auto body = world.create_body(ball);
    for (int i = 0; i < 240; ++i)
        world.step();
    auto state = world.state(body);
    std::cout << "rolling vx " << state.velocity.x << " wy " << state.angular_velocity.y << '\n';
    require(std::abs(state.velocity.x - 1) < .004f && std::abs(state.angular_velocity.y - 2) < .006f,
            "Resting rolling sphere lost its no-slip motion");
    require(std::abs(state.position.z - .5f) < .0001f, "Rolling sphere lost surface support");
}
void kinematic_drive() {
    for (bool rotate : {false, true}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        auto desc = sheet(1, 1);
        for (auto &node : desc.nodes)
            node.velocity = {0, 0, 1};
        auto mesh = world.create_deformable(desc);
        auto ball = sphere(1);
        ball.motion = Motion::kinematic;
        if (rotate)
            ball.angular_velocity = {0, -2, 0};
        else
            ball.velocity = {1, 0, 0};
        auto body = world.create_body(ball);
        world.step();
        float vx = 0, vz = 0;
        for (auto &node : world.deformable(mesh).nodes()) {
            vx += node.velocity.x / 3;
            vz += node.velocity.z / 3;
        }
        std::cout << "kinematic mesh vx " << vx << " vz " << vz << '\n';
        require(vx > .99f && std::abs(vz) < .001f, "Kinematic sphere did not drive surface through friction");
        require(std::abs(world.state(body).position.x - (rotate ? 0.f : float(config.timestep))) < 1e-6f,
                "Friction changed prescribed rigid motion");
        require(avbd::length(world.state(body).angular_velocity - ball.angular_velocity) < 1e-6f,
                "Friction changed prescribed angular velocity");
    }
}
void angular_refinement() {
    for (float mu : {.1f, 1.f}) {
        float previous = .02f;
        for (double dt : {1.0 / 120, 1.0 / 240, 1.0 / 480}) {
            WorldConfig config;
            config.timestep = dt;
            config.gravity_z = config.damping = 0;
            PhysicsWorld world(config);
            world.set_coupling_iterations(128);
            auto mesh = world.create_deformable(sheet(1, mu));
            auto ball = sphere(mu);
            ball.velocity = {1, 0, -1};
            auto body = world.create_body(ball);
            world.step();
            auto s = world.state(body);
            auto angular = avbd::cross(s.position, s.velocity * s.mass) + spin(s);
            for (const auto &node : world.deformable(mesh).nodes())
                angular += avbd::cross(node.position, node.velocity / node.inverse_mass);
            float error = avbd::length(angular - avbd::float3{0, .5f, 0});
            std::cout << "friction angular mu " << mu << " dt " << dt << " error " << error << '\n';
            require(error < previous * .7f,
                    "Friction angular residual did not decrease under timestep refinement");
            previous = error;
        }
    }
}
void static_friction() {
    // Prevent spin to isolate static/sliding friction from a sphere's rolling
    // acceleration down the incline. The angular joint supplies external torque.
    for (float mu : {.1f, .8f}) {
        WorldConfig config;
        config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        auto desc = sheet(0, mu);
        constexpr float slope = .3f;
        desc.nodes = {{{-10, -10, -10 * slope}, {}, 0}, {{10, -10, 10 * slope}, {}, 0}, {{0, 10, 0}, {}, 0}};
        world.create_deformable(desc);
        auto ball = sphere(mu);
        ball.position = avbd::normalize(avbd::float3{-slope, 0, 1}) * .5f;
        auto body = world.create_body(ball);
        world.create_joint({{}, body, {}, {}, 0, INFINITY});
        for (int i = 0; i < 240; ++i)
            world.step();
        auto s = world.state(body);
        float travel = avbd::length(s.position - ball.position);
        std::cout << "incline friction " << mu << " travel " << travel << '\n';
        require(std::isfinite(travel), "Friction on incline produced invalid state");
        if (mu > slope)
            require(travel < .003f, "Static Coulomb friction failed to hold the non-rotating sphere");
        else
            require(travel > 1, "Below-threshold friction incorrectly glued the sphere to the incline");
    }
}
} // namespace
int main() {
    analytic_impact();
    isotropic_and_separating();
    rolling();
    kinematic_drive();
    angular_refinement();
    static_friction();
    std::cout << "Surface friction checks passed\n";
}
