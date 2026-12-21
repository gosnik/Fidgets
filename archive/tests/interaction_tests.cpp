#include "physics_engine/interaction_graph.hpp"
#include "physics_engine/scene.hpp"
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
template <class F> void rejects(F f, const char *message) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, message);
}
std::size_t manifolds(const PhysicsWorld &world) {
    std::size_t count = 0;
    for (auto *force = world.reference_solver().forces; force; force = force->next)
        count += dynamic_cast<const avbd::Manifold *>(force) != nullptr;
    return count;
}
WorldConfig inertial() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    return config;
}
void filter_law() {
    struct Case {
        CollisionFilter a, b;
        bool expected;
    };
    const Case cases[] = {{{}, {}, true},
                          {{1, 2, 0}, {2, 1, 0}, true},
                          {{1, 2, 0}, {2, 0, 0}, false},
                          {{1, 0, 7}, {2, 0, 7}, true},
                          {{1, UINT32_MAX, -7}, {2, UINT32_MAX, -7}, false},
                          {{1, 2, -7}, {2, 1, -8}, true},
                          {{0, UINT32_MAX, 0}, {}, false},
                          {{1, 0, INT32_MIN}, {2, 0, INT32_MIN}, false},
                          {{1, 0, INT32_MAX}, {2, 0, INT32_MAX}, true}};
    for (const auto &c : cases)
        require(allows_collision(c.a, c.b) == c.expected && allows_collision(c.b, c.a) == c.expected,
                "Collision filter violated its symmetric mask/group policy");
}
void rigid_filter_lifecycle() {
    PhysicsWorld world(inertial());
    BodyDesc desc;
    desc.shape = Shape::sphere;
    desc.position = {-.45f, 0, 0};
    auto a = world.create_body(desc);
    desc.position.x = .45f;
    auto b = world.create_body(desc);
    world.step();
    require(manifolds(world) == 1 && world.interaction_groups().size() == 1,
            "Rigid contact failed to connect responsive bodies");
    world.set_collision_filter(a, {1, 0, 0});
    require(manifolds(world) == 0 && world.interaction_groups().size() == 2,
            "Filter edit retained a cached rigid contact or graph edge");
    for (auto id : {a, b}) {
        auto &body = world.reference_body(id);
        body.positionLin = {id == a ? -.45f : .45f, 0, 0};
        body.velocityLin = {};
    }
    world.step();
    require(manifolds(world) == 0 && std::abs(world.state(a).position.x + .45f) < 1e-6f,
            "Excluded rigid pair still received collision response");
    world.set_collision_filter(a, {});
    world.step();
    require(manifolds(world) == 1, "Re-enabled rigid pair failed to regenerate contact");
    world.set_collision_filter(a, {1, 0, 9});
    world.set_collision_filter(b, {2, 0, 9});
    const auto joint = world.create_joint({a, b, {.5f, 0, 0}, {-.5f, 0, 0}});
    world.step();
    require(world.contains(joint) && world.interaction_groups().size() == 1,
            "Collision group override removed an explicit joint");
    world.set_collision_filter(a, {1, 0, -9});
    world.set_collision_filter(b, {2, 0, -9});
    require(world.contains(joint) && manifolds(world) == 0 && world.interaction_groups().size() == 1,
            "Filtering suppressed a mechanical connection");
    PhysicsWorld foreign;
    rejects([&] { foreign.set_collision_filter(a, {}); }, "Foreign world accepted a filter edit");
    const auto *pointer = &world.reference_body(a);
    world.remove_body(a);
    require(world.id_of(pointer) == BodyId{}, "Removed body remained in the reverse handle registry");
    rejects([&] { world.set_collision_filter(a, {}); }, "Stale body accepted a filter edit");
    auto replacement = world.create_body(desc);
    require(world.collision_filter(replacement) == CollisionFilter{}, "Reused body slot inherited a filter");
    require(world.id_of(&world.reference_body(replacement)) == replacement,
            "Reverse handle registry lost a reused slot");
    world.clear();
    require(world.interaction_groups().empty(), "Reset retained interaction groups");
}
void boundary_groups() {
    PhysicsWorld world;
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.size = {12, 12, .2f};
    floor.position = {0, 0, -.1f};
    const auto ground = world.create_body(floor);
    BodyDesc box;
    box.position = {-2, 0, .49f};
    const auto a = world.create_body(box);
    box.position.x = 2;
    const auto b = world.create_body(box);
    for (int i = 0; i < 10; ++i)
        world.step();
    auto groups = world.interaction_groups();
    require(groups.size() == 2, "A shared fixed floor merged independent assemblies");
    for (const auto &g : groups)
        require(g.bodies.size() == 1 && g.boundary_bodies == std::vector<BodyId>{ground},
                "Contact group lost its fixed boundary");
    floor.motion = Motion::kinematic;
    floor.position.z = 5;
    floor.velocity.x = .1f;
    const auto driver = world.create_body(floor);
    world.create_joint({driver, a, {-2, 0, -4.5f}, {}});
    world.create_joint({driver, b, {2, 0, -4.5f}, {}});
    groups = world.interaction_groups();
    require(groups.size() == 2 && groups[0].boundary_bodies.size() == 2 &&
                groups[1].boundary_bodies.size() == 2,
            "A shared prescribed driver merged independent responsive groups");
    const auto bridge = world.create_spring({a, b, {}, {}, 10, 4});
    groups = world.interaction_groups();
    require(groups.size() == 1 && groups[0].bodies.size() == 2 && groups[0].boundary_bodies.size() == 2,
            "A responsive spring failed to merge groups or duplicated boundaries");
    world.remove_constraint(bridge);
    new avbd::IgnoreCollision(&world.reference_solver(), &world.reference_body(a), &world.reference_body(b));
    require(world.interaction_groups().size() == 2, "Collision exclusion was treated as a force connection");
    world.create_joint({{}, a, {-2, 0, .5f}, {}});
    require(world.interaction_groups()[0].world_anchor, "World-anchor constraint was absent from its group");
}
void retired_joint_handle() {
    PhysicsWorld world(inertial());
    BodyDesc desc;
    const auto a = world.create_body(desc);
    desc.position.x = 3;
    const auto b = world.create_body(desc);
    const auto id = world.create_joint({a, b, {1.5f, 0, 0}, {-1.5f, 0, 0}});
    auto *joint = dynamic_cast<avbd::Joint *>(world.reference_body(a).forces);
    require(joint && world.interaction_groups().size() == 1, "Joint fixture did not connect bodies");
    joint->broken = true; // Exercise the reference solver's internal retirement path.
    require(world.interaction_groups().size() == 2, "Broken joint retained a graph connection");
    world.step();
    require(!world.contains(id) && !world.remove_constraint(id),
            "Solver retirement left a stale managed handle");
    auto replacement = world.create_spring({a, b, {}, {}, 1, 3});
    require(world.contains(replacement) && !world.contains(id), "Retired constraint handle revived on reuse");
}
DeformableDesc surface(bool fixed) {
    DeformableDesc desc;
    desc.collision = DeformableDesc::Collision::frictional_spheres;
    const float mass = fixed ? 0.f : 1.f;
    desc.nodes = {{{-2, -1, 0}, {}, mass}, {{2, -1, 0}, {}, mass}, {{0, 2, 0}, {}, mass}};
    desc.surface = {{0, 1, 2}};
    return desc;
}
void coupled_groups() {
    for (bool fixed : {false, true}) {
        PhysicsWorld world(inertial());
        const auto mesh = world.create_deformable(surface(fixed));
        BodyDesc ball;
        ball.shape = Shape::sphere;
        ball.position.z = .45f;
        const auto body = world.create_body(ball);
        world.step();
        auto groups = world.interaction_groups();
        require(groups.size() == 1 && groups[0].bodies == std::vector<BodyId>{body},
                "Surface contact failed to connect its rigid participant");
        require((fixed ? groups[0].boundary_deformables : groups[0].deformables) ==
                    std::vector<DeformableId>{mesh},
                "Surface contact misclassified responsive and fixed domains");
        world.set_collision_filter(mesh, {1, 0, 0});
        require(world.surface_contacts().empty() && world.interaction_groups().size() == (fixed ? 1 : 2),
                "Surface filter retained cached response or connectivity");
        world.step();
        require(world.surface_contact_count() == 0 && world.collision_statistics().surface_candidates == 0,
                "Excluded sphere/surface pair entered narrowphase");
        world.set_collision_filter(mesh, {});
        world.set_collision_filter(body, {1, 0, 0});
        world.step();
        require(world.surface_contacts().empty() && world.collision_statistics().surface_candidates == 0,
                "Rigid-side filtering failed to exclude a sphere/surface pair");
        if (!fixed) {
            const auto attachment = world.attach(mesh, 0, body, {-2, -1, -.45f});
            require(world.interaction_groups().size() == 1 && world.contains(attachment),
                    "Collision filtering incorrectly excluded an attachment");
        }
        world.remove_deformable(mesh);
        groups = world.interaction_groups();
        require(groups.size() == 1 && groups[0].deformables.empty() && groups[0].boundary_deformables.empty(),
                "Removed deformable retained graph participants");
        rejects([&] { world.set_collision_filter(mesh, {}); }, "Stale deformable accepted a filter edit");
        const auto replacement = world.create_deformable(surface(fixed));
        require(world.collision_filter(replacement) == CollisionFilter{},
                "Reused mesh slot inherited a filter");
    }
    PhysicsWorld anchored(inertial());
    auto desc = surface(false);
    desc.nodes[0].mass = 0;
    anchored.create_deformable(desc);
    require(anchored.interaction_groups().size() == 1 && anchored.interaction_groups()[0].world_anchor,
            "A fixed mesh node failed to mark its domain's world boundary");
}
void scene_filters() {
    const std::string old = "FIDGETS_SCENE 1\nworld 0.008333333333333333 12 0 12 0\nbodies 1\n"
                            "body \"ball\" 0 1 1 1 1 1 .6 0 0 2 0 0 0 0 0 0 0 0 0 1\n"
                            "constraints 0\nimpulses 0\nend\n";
    auto scene = read_scene(old);
    require(scene.world.max_step_halvings == 0, "Version 1 unexpectedly enabled timestep retries");
    require(scene.bodies[0].description.filter == CollisionFilter{},
            "Version 1 scene did not get default filters");
    scene.bodies[0].description.filter = {UINT32_MAX, 2147483648u, INT32_MIN};
    const auto encoded = write_scene(scene);
    require(encoded.rfind("FIDGETS_SCENE 9\n", 0) == 0,
            "Scene writer did not version collision filter fields");
    auto decoded = read_scene(encoded);
    auto version2 = encoded;
    version2.replace(0, std::string("FIDGETS_SCENE 9").size(), "FIDGETS_SCENE 2");
    version2.erase(version2.find("coupling "), version2.find("end\n") - version2.find("coupling "));
    const auto world_end = version2.find('\n', version2.find("world "));
    version2.erase(world_end - 4, 4); // Version 2 omits the two zero retry-policy fields.
    require(read_scene(version2).world.max_step_halvings == 0,
            "Version 2 unexpectedly enabled timestep retries");
    require(write_scene(decoded) == encoded, "Scene round trip changed filter bits or signed groups");
    auto instance = instantiate_scene(decoded);
    require(instance.world->collision_filter(instance.bodies[0]) == scene.bodies[0].description.filter,
            "Scene instantiation lost collision filters");
    const std::string fields = "4294967295 2147483648 -2147483648";
    for (const auto *bad : {"-1 1 0", "1 4294967296 0", "1 1 2147483648", "1 1 -2147483649"}) {
        auto malformed = encoded;
        malformed.replace(malformed.find(fields), fields.size(), bad);
        rejects([&] { read_scene(malformed); }, "Scene parser accepted an out-of-range filter field");
    }
}
} // namespace
// A local impulse point is resolved against the body's pose when applied, so a
// centre push on a body that has moved stays a pure push; the format keeps it.
void scene_impulse_point_space() {
    SceneDescription scene;
    scene.world.gravity_z = 0;
    BodyDesc body;
    body.position = {3, 1, 2};
    scene.bodies.push_back({"box", body});
    scene.impulses.push_back({0, 0, {1, 0, 0}, {}, PointSpace::local});
    scene.impulses.push_back({0, 1, {0, 1, 0}, {.5f, 0, 0}, PointSpace::world});
    const auto encoded = write_scene(scene);
    require(encoded.find(" local\n") != std::string::npos && encoded.find(" world\n") != std::string::npos,
            "Scene writer omitted impulse point spaces");
    const auto decoded = read_scene(encoded);
    require(decoded.impulses[0].point_space == PointSpace::local &&
                decoded.impulses[1].point_space == PointSpace::world && write_scene(decoded) == encoded,
            "Scene round trip changed impulse point spaces");
    auto version8 = encoded;
    version8.replace(0, std::string("FIDGETS_SCENE 9").size(), "FIDGETS_SCENE 8");
    for (const char *token : {" local\n", " world\n"})
        version8.replace(version8.find(token), std::string(token).size(), "\n");
    require(read_scene(version8).impulses[0].point_space == PointSpace::world,
            "Version 8 impulses did not default to world points");
    auto malformed = encoded;
    malformed.replace(malformed.find(" local\n"), 7, " body\n");
    rejects([&] { read_scene(malformed); }, "Scene parser accepted an unknown impulse point space");
    auto instance = instantiate_scene(decoded);
    instance.world->step();
    const auto pushed = instance.world->state(instance.bodies[0]);
    require(pushed.angular_velocity.x == 0 && pushed.angular_velocity.y == 0 && pushed.angular_velocity.z == 0 &&
                pushed.velocity.x > 0,
            "A local centre impulse applied torque");
    instance.world->step(); // World point (.5, 0, 0) is off the moved centre: it must spin the box.
    const auto spun = instance.world->state(instance.bodies[0]);
    require(spun.angular_velocity.z != 0, "A world-point impulse lost its lever arm");
}
int main() {
    filter_law();
    rigid_filter_lifecycle();
    boundary_groups();
    retired_joint_handle();
    coupled_groups();
    scene_filters();
    scene_impulse_point_space();
    std::cout << "Collision filtering and interaction group checks passed\n";
}
