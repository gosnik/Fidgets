#include "physics_engine/world.hpp"
#include <cmath>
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
DeformableDesc sheet() {
    DeformableDesc d;
    d.collision = DeformableDesc::Collision::frictional_spheres;
    d.nodes = {{{-2, -2, 0}, {}, 0}, {{2, -2, 0}, {}, 0}, {{2, 2, 0}, {}, 0}, {{-2, 2, 0}, {}, 0}};
    // Reversed duplicate faces deliberately exercise canonical feature identity.
    d.surface = {{0, 1, 2}, {0, 2, 3}, {2, 1, 0}, {3, 2, 0}};
    return d;
}
BodyDesc ball() {
    BodyDesc b;
    b.shape = Shape::sphere;
    b.density = 1 / .5235987756f;
    b.position = {0, 0, .5f};
    return b;
}
SurfaceContactState only_contact(const PhysicsWorld &world) {
    auto contacts = world.surface_contacts();
    require(contacts.size() == 1 && contacts[0].active, "Expected one active canonical surface contact");
    return contacts[0];
}
void persistence_and_warmstart() {
    PhysicsWorld warm, cold;
    cold.set_surface_warmstarting(false);
    warm.create_deformable(sheet());
    cold.create_deformable(sheet());
    auto a = warm.create_body(ball()), b = cold.create_body(ball());
    warm.step();
    cold.step();
    const auto first = only_contact(warm);
    require(first.feature == std::array<std::uint32_t, 3>{0, 2, UINT32_MAX},
            "Shared-edge contact did not use canonical vertex identity");
    require(first.age == 1 && warm.warmstarted_surface_contacts() == 0,
            "New contact reused nonexistent history");
    int warm_iterations = 0, cold_iterations = 0;
    for (int i = 1; i < 240; ++i) {
        warm.step();
        cold.step();
        auto contact = only_contact(warm);
        require(contact.id == first.id && contact.age == std::uint64_t(i + 1),
                "Resting contact identity or age was not persistent");
        require(warm.warmstarted_surface_contacts() == 1 && cold.warmstarted_surface_contacts() == 0,
                "Contact history reuse switch was not respected");
        require(avbd::length(warm.state(a).position - cold.state(b).position) < 1e-5f,
                "Warmstarting changed the settled contact solution");
        require(std::abs(contact.normal_force - 4) < .03f,
                "Cached contact reaction does not support the body's weight");
        if (i > 20) {
            warm_iterations += warm.coupling_iterations_used();
            cold_iterations += cold.coupling_iterations_used();
        }
    }
    std::cout << "contact iteration totals warm " << warm_iterations << " cold " << cold_iterations << '\n';
    require(warm_iterations < .9f * cold_iterations,
            "Persistent force history did not improve this resting solve");
}
void removal_and_reset() {
    PhysicsWorld world;
    auto mesh = world.create_deformable(sheet());
    auto body = world.create_body(ball());
    world.step();
    auto old = only_contact(world).id;
    require(world.remove_body(body) && world.surface_contacts().empty(),
            "Body removal retained cached contact state");
    require(world.reference_solver().forces == nullptr, "Body removal retained a linked contact force");
    body = world.create_body(ball());
    world.step();
    require(!(only_contact(world).id == old), "Reused body slot revived an old contact identity");
    old = only_contact(world).id;
    require(world.remove_deformable(mesh) && world.surface_contacts().empty(),
            "Mesh removal retained cached contact state");
    require(world.reference_solver().forces == nullptr, "Mesh removal retained a linked contact force");
    mesh = world.create_deformable(sheet());
    world.step();
    require(!(only_contact(world).id == old), "Reused mesh slot revived an old contact identity");
    old = only_contact(world).id;
    world.clear();
    require(world.surface_contacts().empty() && world.reference_solver().forces == nullptr,
            "Reset retained contact state or forces");
    world.create_deformable(sheet());
    world.create_body(ball());
    world.step();
    require(!(only_contact(world).id == old), "Reset reused a stale contact identity");
    PhysicsWorld other;
    other.create_deformable(sheet());
    other.create_body(ball());
    other.step();
    require(!(only_contact(other).id == only_contact(world).id), "Contact identities alias across worlds");
}
void separation_and_recontact() {
    PhysicsWorld world;
    world.create_deformable(sheet());
    auto body = world.create_body(ball());
    world.step();
    auto old = only_contact(world).id;
    world.enqueue({body, {0, 0, 2}, world.state(body).position, world.step_count()});
    for (int i = 0; i < 10; ++i)
        world.step();
    require(world.surface_contacts().empty() && world.reference_solver().forces == nullptr,
            "Separated contact failed to expire and unlink");
    world.enqueue({body, {0, 0, -3}, world.state(body).position, world.step_count()});
    bool returned = false;
    for (int i = 0; i < 120; ++i) {
        world.step();
        if (world.surface_contact_count() > 0) {
            returned = true;
            require(!(only_contact(world).id == old), "Recontact revived expired history");
        }
    }
    require(returned, "Recontact fixture did not return to sheet");
}
void face_transition_and_reversal() {
    PhysicsWorld world;
    world.create_deformable(sheet());
    auto desc = ball();
    desc.position = {-.1f, .1f, .5f};
    desc.velocity = {.6f, 0, 0};
    desc.friction = 0;
    auto body = world.create_body(desc);
    world.step();
    auto start = only_contact(world);
    bool transitioned = false;
    for (int i = 0; i < 120; ++i) {
        world.step();
        for (const auto &contact : world.surface_contacts())
            if (contact.active && contact.feature != start.feature) {
                transitioned = true;
                require(!(contact.id == start.id), "Different mesh feature inherited old identity");
            }
        require(std::abs(world.state(body).position.z - .5f) < .0001f,
                "Feature transition introduced excessive penetration");
    }
    require(transitioned, "Sliding fixture failed to cross a mesh feature");
    // Deliberate reference-state edit tests history invalidation on a side change;
    // a general teleport command remains part of the world API migration.
    auto before = world.surface_contacts();
    auto &rigid = world.reference_body(body);
    rigid.positionLin = {-.1f, .1f, -.5f};
    rigid.velocityLin = {0, 0, 1};
    world.step();
    auto underside = only_contact(world);
    require(underside.normal.z < -.99f && world.warmstarted_surface_contacts() == 0,
            "Face reversal reused oppositely oriented contact force");
    for (const auto &previous : before)
        require(!(underside.id == previous.id), "Face sides share contact identity");
}
void moving_contact_plane() {
    PhysicsWorld warm, cold;
    warm.set_coupling_iterations(96);
    cold.set_coupling_iterations(96);
    cold.set_surface_warmstarting(false);
    auto desc = sheet();
    desc.nodes = {{{-2, -1, 0}, {}, 0}, {{2, -1, 0}, {}, 0}, {{0, 2, 0}, {}, 10}};
    desc.surface = {{0, 1, 2}};
    desc.edges = {{0, 1}, {0, 2}, {1, 2}};
    desc.edge_compliance = 0;
    warm.create_deformable(desc);
    cold.create_deformable(desc);
    auto a = warm.create_body(ball()), b = cold.create_body(ball());
    int reused = 0;
    float largest_tilt = 0, difference = 0;
    for (int i = 0; i < 80; ++i) {
        warm.step();
        cold.step();
        reused += static_cast<int>(warm.warmstarted_surface_contacts());
        difference = std::max(difference, avbd::length(warm.state(a).position - cold.state(b).position));
        for (const auto &contact : warm.surface_contacts()) {
            largest_tilt = std::max(largest_tilt, avbd::length(contact.normal - avbd::float3{0, 0, 1}));
            require(std::abs(avbd::dot(contact.normal, contact.tangential_force)) < 1e-4f,
                    "Transported friction history left the contact tangent plane");
            require(avbd::length(contact.tangential_force) <= .6f * contact.normal_force + 1e-4f,
                    "Transported friction history exceeded the current Coulomb cone");
        }
    }
    std::cout << "moving patch reused " << reused << " tilt " << largest_tilt << " warm/cold difference "
              << difference << '\n';
    require(reused > 20 && largest_tilt > .02f, "Fixture did not transport history over a moving normal");
    require(difference < .003f, "Normal transport changed the coupled trajectory excessively");
}
} // namespace
int main() {
    persistence_and_warmstart();
    removal_and_reset();
    separation_and_recontact();
    face_transition_and_reversal();
    moving_contact_plane();
    std::cout << "Persistent contact checks passed\n";
}
