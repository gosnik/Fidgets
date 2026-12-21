#include "avbd_toy.hpp"
#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool yes, const char *message) {
    if (!yes) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
void rigid_and_domain_schedule() {
    PhysicsWorld reference, staged;
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.size = {8, 8, .2f};
    floor.position = {0, 0, -.1f};
    reference.create_body(floor);
    staged.create_body(floor);
    auto a = scenes::tower(reference, {0, 0, 0}, 5), b = scenes::tower(staged, {0, 0, 0}, 5);
    auto p = scenes::pendulum(reference, {2, 0, 3}, 1.1f).front(),
         q = scenes::pendulum(staged, {2, 0, 3}, 1.1f).front();
    reference.enqueue({p, {.1f, 0, 0}, {2, 0, 1.9f}, 0});
    staged.enqueue({q, {.1f, 0, 0}, {2, 0, 1.9f}, 0});
    DeformableDesc fixed;
    fixed.nodes.push_back({{10, 10, 10}, {}, 0});
    staged.create_deformable(fixed);
    for (int step = 0; step < 600; ++step) {
        reference.step();
        staged.step();
        for (std::size_t i = 0; i < a.size(); ++i)
            require(avbd::length(reference.state(a[i]).position - staged.state(b[i]).position) < 1e-6f,
                    "Adding an uncoupled domain changed rigid contact scheduling");
        require(avbd::length(reference.state(p).position - staged.state(q).position) < 1e-6f,
                "Adding an uncoupled domain changed rigid joint scheduling");
    }
}
void shared_clock() {
    PhysicsWorld world;
    BodyDesc rigid;
    rigid.position = {0, 0, 5};
    auto body = world.create_body(rigid);
    DeformableDesc desc;
    desc.nodes = {{{5, 0, 5}, {}, 1}, {{6, 0, 5}, {}, 1}};
    desc.edges = {{0, 1}};
    auto mesh = world.create_deformable(desc);
    for (int i = 0; i < 120; ++i)
        world.advance(1.0 / 120);
    const auto &nodes = world.deformable(mesh).nodes();
    std::cout << "shared z " << world.state(body).position.z << ' ' << nodes[0].position.z << '\n';
    require(std::abs(world.state(body).position.z - nodes[0].position.z) < 1e-4f,
            "Rigid and deformable domains advanced different intervals");
    require(std::abs(avbd::length(nodes[0].position - nodes[1].position) - 1) < 1e-5f,
            "Unloaded deformable edge changed rest length");
    auto before = nodes[0].position;
    world.advance(1, true);
    require(avbd::length(world.deformable(mesh).nodes()[0].position - before) == 0,
            "Pause advanced deformable domain");
}
void attachment_exchange() {
    for (float mass : {.01f, .1f, 1.f, 10.f, 100.f}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        BodyDesc rigid;
        rigid.density = mass;
        rigid.velocity = {1, 0, 0};
        auto body = world.create_body(rigid);
        DeformableDesc desc;
        desc.nodes.push_back({{0, 0, 0}, {}, 1});
        auto mesh = world.create_deformable(desc);
        auto attachment = world.attach(mesh, 0, body, {});
        world.step();
        const auto r = world.state(body);
        const auto &node = world.deformable(mesh).nodes()[0];
        const auto momentum = r.velocity * mass + node.velocity;
        const float expected = mass / (mass + 1);
        std::cout << "mass " << mass << " velocities " << r.velocity.x << ' ' << node.velocity.x
                  << " residual " << world.coupling_error() << " iterations "
                  << world.coupling_iterations_used() << '\n';
        require(avbd::length(momentum - avbd::float3{mass, 0, 0}) < .001f * std::max(1.f, mass),
                "Attachment did not conserve pair linear momentum");
        require(std::abs(r.velocity.x - expected) < .002f && std::abs(node.velocity.x - expected) < .002f,
                "Attachment did not produce two-way inertial response");
        require(world.coupling_error() < 2e-5f, "Attachment failed to converge");
        require(world.coupling_converged(), "Attachment exhausted its iteration budget");
        require(world.remove_deformable(mesh) && !world.contains(attachment),
                "Removing deformable left attachment force");
        world.step();
    }
}
void elastic_load() {
    WorldConfig config;
    config.damping = .8f;
    PhysicsWorld world(config);
    world.set_coupling_iterations(64);
    BodyDesc rigid;
    rigid.position = {0, 0, 2};
    rigid.density = 2;
    auto body = world.create_body(rigid);
    // A vertical compliant strand carries both its own mass and the rigid load.
    DeformableDesc desc;
    desc.edge_compliance = .002f;
    desc.nodes = {{{0, 0, 3}, {}, 0}, {{0, 0, 2}, {}, .1f}};
    desc.edges = {{0, 1}};
    auto mesh = world.create_deformable(desc);
    world.attach(mesh, 1, body, {});
    float min_z = 2;
    for (int step = 0; step < 1200; ++step) {
        world.step();
        auto z = world.state(body).position.z;
        min_z = std::min(min_z, z);
        require(std::isfinite(z) && z > 1.8f, "Elastic support lost its rigid load");
    }
    const float extension = 2 - world.state(body).position.z;
    std::cout << "loaded strand extension " << extension << " min z " << min_z << '\n';
    require(extension > .01f && extension < .025f, "Rigid weight did not stretch the elastic support");
    require(world.coupling_error() < 1e-4f, "Loaded support detached at interface");
}
void attachment_torque() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    PhysicsWorld world(config);
    world.set_coupling_iterations(128);
    BodyDesc rigid;
    rigid.density = 2;
    auto body = world.create_body(rigid);
    DeformableDesc desc;
    desc.nodes.push_back({{.5f, 0, 0}, {0, 2, 0}, .3f});
    auto mesh = world.create_deformable(desc);
    world.attach(mesh, 0, body, {.5f, 0, 0});
    world.step();
    const auto state = world.state(body);
    const auto &node = world.deformable(mesh).nodes()[0];
    const auto local_w = avbd::rotate(avbd::conjugate(state.rotation), state.angular_velocity);
    const auto spin = avbd::rotate(state.rotation, {state.inertia.x * local_w.x, state.inertia.y * local_w.y,
                                                    state.inertia.z * local_w.z});
    const auto momentum = state.velocity * state.mass + node.velocity * .3f;
    const auto angular = spin + avbd::cross(state.position, state.velocity * state.mass) +
                         avbd::cross(node.position, node.velocity * .3f);
    const float energy = .5f * state.mass * avbd::lengthSq(state.velocity) +
                         .15f * avbd::lengthSq(node.velocity) + .5f * avbd::dot(spin, state.angular_velocity);
    std::cout << "attachment angular momentum " << angular.z << " linear " << momentum.y << " energy "
              << energy << '\n';
    require(state.angular_velocity.z > .1f && state.velocity.y > .05f,
            "Deformable did not apply torque/force to rigid body");
    require(avbd::length(momentum - avbd::float3{0, .6f, 0}) < .003f,
            "Off-centre attachment lost linear momentum");
    require(avbd::length(angular - avbd::float3{0, 0, .3f}) < .003f,
            "Off-centre attachment lost angular momentum");
    require(energy <= .601f, "Attachment introduced artificial energy");
}
void coupled_platform() {
    AvbdToy toy;
    toy.set_scene(AvbdToy::Scene::coupled_elastic);
    avbd::Rigid *platform = nullptr;
    for (auto *body = toy.solver().bodies; body; body = body->next)
        if (body->mass > 0)
            platform = body;
    require(platform != nullptr, "Coupled platform missing");
    float min_height = platform->positionLin.z, max_error = 0;
    bool ball_contact = false;
    for (int i = 0; i < 2400; ++i) {
        if (i == 240 || i == 600 || i == 960)
            toy.drop_ball(5);
        toy.advance(AvbdToy::timestep, false);
        min_height = std::min(min_height, platform->positionLin.z);
        max_error = std::max(max_error, toy.world().coupling_error());
        for (auto *force = toy.solver().forces; force; force = force->next)
            if (dynamic_cast<avbd::Manifold *>(force))
                if ((force->bodyA == platform && force->bodyB->shape == avbd::Rigid::Shape::sphere) ||
                    (force->bodyB == platform && force->bodyA->shape == avbd::Rigid::Shape::sphere))
                    ball_contact = true;
        require(std::isfinite(platform->positionLin.z) && platform->positionLin.z > 1.0f,
                "Coupled platform lost elastic support under load");
    }
    std::cout << "coupled platform min height " << min_height << " residual " << max_error << '\n';
    require(min_height < 1.67f, "Dropped balls did not load coupled elastic supports");
    require(ball_contact, "Dropped balls never contacted the coupled platform");
    require(max_error < .01f, "Coupled platform attachment drift under impacts");
    toy.reset();
    require(toy.world().deformables().size() == 4, "Reset retained or lost elastic strands");
}
void tetrahedral_domain() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    PhysicsWorld world(config);
    DeformableDesc desc;
    desc.nodes = {{{0, 0, 0}, {}, 1}, {{1, 0, 0}, {}, 1}, {{0, 1, 0}, {}, 1}, {{0, 0, 1}, {0, 0, -.2f}, 1}};
    desc.edges = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    desc.tetrahedra = {{0, 1, 2, 3}};
    auto mesh = world.create_deformable(desc);
    for (int i = 0; i < 120; ++i)
        world.step();
    const auto &n = world.deformable(mesh).nodes();
    const float volume =
        avbd::dot(n[1].position - n[0].position,
                  avbd::cross(n[2].position - n[0].position, n[3].position - n[0].position)) /
        6;
    avbd::float3 momentum{};
    for (const auto &p : n)
        momentum += p.velocity;
    require(std::abs(volume - 1.f / 6) < .002f, "World tetrahedron lost volume");
    require(avbd::length(momentum - avbd::float3{0, 0, -.2f}) < .002f,
            "Deformable internal forces lost momentum");
    world.clear();
    require(!world.contains(mesh), "Reset revived deformable handle");
}
void sphere_surface_exchange() {
    for (float mass : {.01f, .1f, 1.f, 10.f, 100.f}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        DeformableDesc desc;
        desc.collision = DeformableDesc::Collision::frictionless_spheres;
        desc.nodes = {{{-2, -1, 0}, {}, 1}, {{2, -1, 0}, {}, 1}, {{0, 2, 0}, {}, 1}};
        desc.surface = {{0, 1, 2}};
        auto mesh = world.create_deformable(desc);
        BodyDesc sphere;
        sphere.shape = Shape::sphere;
        sphere.density = mass / .5235987756f;
        sphere.position = {0, 0, .5f};
        sphere.velocity = {0, 0, -1};
        auto body = world.create_body(sphere);
        world.step();
        auto state = world.state(body);
        avbd::float3 momentum = state.velocity * state.mass;
        float energy = .5f * state.mass * avbd::lengthSq(state.velocity);
        for (const auto &node : world.deformable(mesh).nodes()) {
            momentum += node.velocity;
            energy += .5f * avbd::lengthSq(node.velocity);
        }
        const float expected = -mass / (mass + 3);
        std::cout << "surface mass " << mass << " velocity " << state.velocity.z << " expected " << expected
                  << " momentum " << momentum.z << " residual " << world.coupling_error() << '\n';
        require(world.surface_contact_count() == 1, "Sphere did not contact deformable triangle");
        require(std::abs(state.velocity.z - expected) < .002f,
                "Surface contact failed two-way inertial response");
        require(avbd::length(momentum - avbd::float3{0, 0, -mass}) < .001f * std::max(1.f, mass),
                "Surface contact lost linear momentum");
        require(energy <= .5f * mass + .0001f, "Surface impact added energy");
        require(world.coupling_converged(), "Surface contact exhausted interface budget");
        require(world.remove_deformable(mesh), "Surface removal failed");
        world.step();
        require(world.surface_contact_count() == 0, "Surface removal retained contact");
    }
}
void surface_separation_and_support() {
    for (float direction : {-1.f, 1.f}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        DeformableDesc desc;
        desc.collision = DeformableDesc::Collision::frictionless_spheres;
        desc.nodes = {{{-2, -2, 0}, {}, 0}, {{2, -2, 0}, {}, 0}, {{2, 2, 0}, {}, 0}, {{-2, 2, 0}, {}, 0}};
        desc.surface = {{0, 1, 2}, {0, 2, 3}};
        world.create_deformable(desc);
        BodyDesc sphere;
        sphere.shape = Shape::sphere;
        sphere.position = {0, 0, .5f};
        sphere.velocity = {.2f, .2f, direction};
        auto body = world.create_body(sphere);
        world.step();
        const auto state = world.state(body);
        require(std::abs(state.velocity.x - .2f) < 1e-5f && std::abs(state.velocity.y - .2f) < 1e-5f,
                "Frictionless surface changed tangential velocity");
        if (direction > 0) {
            require(std::abs(state.velocity.z - 1) < 1e-5f && world.surface_contact_count() == 0,
                    "Separating surface contact attracted sphere");
        } else {
            require(std::abs(state.velocity.z) < .0002f && world.surface_contact_count() == 1,
                    "Shared triangle edge applied duplicate contact or lost sphere");
        }
    }
    PhysicsWorld world;
    DeformableDesc desc;
    desc.collision = DeformableDesc::Collision::frictionless_spheres;
    desc.nodes = {{{-2, -1, 0}, {}, 0}, {{2, -1, 0}, {}, 0}, {{0, 2, 0}, {}, 0}};
    desc.surface = {{0, 1, 2}};
    world.create_deformable(desc);
    BodyDesc sphere;
    sphere.shape = Shape::sphere;
    sphere.position = {0, 0, 1};
    auto body = world.create_body(sphere);
    for (int i = 0; i < 1200; ++i) {
        world.step();
        require(world.state(body).position.z > .4999f, "Sphere penetrated fixed surface");
    }
    require(std::abs(world.state(body).position.z - .5f) < .0001f, "Sphere failed to settle on surface");
}
void ball_catching_sling() {
    WorldConfig config;
    config.damping = .8f;
    PhysicsWorld loaded(config), empty(config);
    loaded.set_coupling_iterations(96);
    empty.set_coupling_iterations(96);
    auto sling = scenes::elastic_sling(loaded), control = scenes::elastic_sling(empty);
    empty.remove_body(control.ball);
    bool touched = false;
    float max_support_response = 0, min_ball_z = 3.2f, max_error = 0;
    for (int step = 0; step < 1200; ++step) {
        loaded.step();
        empty.step();
        touched |= loaded.surface_contact_count() > 0;
        auto ball = loaded.state(sling.ball);
        min_ball_z = std::min(min_ball_z, ball.position.z);
        max_error = std::max(max_error, loaded.coupling_error());
        max_support_response =
            std::max(max_support_response, avbd::length(loaded.state(sling.supports[0]).position -
                                                        empty.state(control.supports[0]).position));
        require(std::isfinite(ball.position.z) && ball.position.z > 1,
                "Elastic sling failed to catch and retain ball");
    }
    std::cout << "sling min ball z " << min_ball_z << " support response " << max_support_response
              << " max residual " << max_error << '\n';
    require(touched && min_ball_z < 2.5f, "Ball did not load sling surface");
    require(max_support_response > .01f, "Sling contact did not transmit ball load to moving rigid support");
    require(max_error < .01f, "Loaded sling interface failed to converge within tolerance");
}
void oblique_surface_momentum() {
    float previous_error = 1;
    for (double dt : {1.0 / 120, 1.0 / 240, 1.0 / 480}) {
        WorldConfig config;
        config.timestep = dt;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        DeformableDesc desc;
        desc.collision = DeformableDesc::Collision::frictionless_spheres;
        desc.nodes = {{{-2, -1, 0}, {}, .5f}, {{2, -1, 0}, {}, 2}, {{0, 2, 0}, {}, 1}};
        desc.surface = {{0, 1, 2}};
        auto mesh = world.create_deformable(desc);
        BodyDesc sphere;
        sphere.shape = Shape::sphere;
        sphere.position = {.35f, .15f, .5f};
        sphere.velocity = {.2f, -.1f, -1};
        auto body = world.create_body(sphere);
        const auto before = world.state(body);
        const auto initial_momentum = before.velocity * before.mass;
        const auto initial_angular = avbd::cross(before.position, initial_momentum);
        world.step();
        auto state = world.state(body);
        auto momentum = state.velocity * state.mass;
        auto angular = avbd::cross(state.position, momentum);
        for (const auto &node : world.deformable(mesh).nodes()) {
            momentum += node.velocity / node.inverse_mass;
            angular += avbd::cross(node.position, node.velocity / node.inverse_mass);
        }
        std::cout << "surface oblique momentum error " << avbd::length(momentum - initial_momentum)
                  << " angular error " << avbd::length(angular - initial_angular) << '\n';
        require(avbd::length(momentum - initial_momentum) < .001f,
                "Unequal-mass surface lost linear momentum");
        require(avbd::length(angular - initial_angular) < .001f,
                "Surface barycentric reaction lost angular momentum");
        require(avbd::length(state.angular_velocity) < 1e-6f,
                "Normal sphere contact applied artificial spin torque");
        float error = avbd::length(angular - initial_angular);
        require(error < previous_error * .7f,
                "Surface angular error did not decrease with timestep refinement");
        previous_error = error;
    }
}
} // namespace
void coupling_stopping_policy() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    PhysicsWorld world(config);
    const auto body = world.create_body({});
    DeformableDesc mesh;
    mesh.nodes = {{{0, 0, 0}, {1, 0, 0}, 1}};
    const auto domain = world.create_deformable(mesh);
    world.attach(domain, 0, body, {});
    world.set_coupling_iterations(16, 0);
    world.step();
    require(world.coupling_iterations_used() == 16, "Fixed coupling budget stopped early");
    world.set_coupling_iterations(16, .1f);
    world.step();
    require(world.coupling_iterations_used() == 2, "Configured coupling tolerance was ignored");
    for (float tolerance : {-1.f, float(INFINITY), float(NAN)}) {
        bool rejected = false;
        try {
            world.set_coupling_iterations(16, tolerance);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "Invalid coupling tolerance accepted");
    }
    world.step();
    require(world.coupling_iterations_used() == 2, "Rejected edit changed coupling policy");
}
void external_elastic_force() {
    DeformableDesc d;
    d.nodes = {{{0, 0, 0}, {}, 2}, {{1, 0, 0}, {}, 0}};
    DeformableDomain domain(d);
    const std::vector<avbd::float3> forces{{4, 0, 0}, {10, 0, 0}};
    const auto before = domain.nodes();
    for (const auto invalid : {std::vector<avbd::float3>{}, std::vector<avbd::float3>{{NAN, 0, 0}, {}}}) {
        bool rejected = false;
        try {
            domain.predict(.1f, 0, &invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "Invalid external elastic force accepted");
        require(avbd::length(domain.nodes()[0].position - before[0].position) == 0,
                "Invalid force changed state");
    }
    domain.predict(.1f, 0, &forces);
    std::vector<NodeTarget> targets;
    std::vector<SurfaceTarget> contacts;
    for (unsigned i = 0; i < 5; i++)
        domain.solve(.1f, 4, targets, contacts);
    domain.finish(.1f, 0);
    const auto &nodes = domain.nodes();
    require(std::abs(nodes[0].position.x - .02f) < 1e-6f && std::abs(nodes[0].velocity.x - .2f) < 1e-6f,
            "External force must obey mass and apply once across repeated solves");
    require(avbd::length(nodes[1].position - d.nodes[1].position) == 0 &&
                avbd::length(nodes[1].velocity) == 0,
            "External force moved fixed support");
}
int main() {
    external_elastic_force();
    coupling_stopping_policy();
    rigid_and_domain_schedule();
    shared_clock();
    attachment_exchange();
    elastic_load();
    attachment_torque();
    coupled_platform();
    tetrahedral_domain();
    sphere_surface_exchange();
    surface_separation_and_support();
    ball_catching_sling();
    oblique_surface_momentum();
    std::cout << "Coupled domain checks passed\n";
}
