#include "physics_engine/collision/box_triangle.hpp"
#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
#include <cstdlib>
#include <iostream>
#include <random>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool value, const char *message) {
    if (!value) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
using Triangle = std::array<avbd::float3, 3>;
bool clipped_overlap(Triangle t, avbd::float3 half) {
    std::vector<avbd::float3> polygon(t.begin(), t.end());
    for (int axis = 0; axis < 3; ++axis)
        for (float sign : {-1.f, 1.f}) {
            std::vector<avbd::float3> next;
            for (std::size_t i = 0; i < polygon.size(); ++i) {
                auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
                float da = sign * a[axis] - half[axis], db = sign * b[axis] - half[axis];
                if (da <= 0)
                    next.push_back(a);
                if ((da < 0 && db > 0) || (da > 0 && db < 0))
                    next.push_back(a + (b - a) * (da / (da - db)));
            }
            polygon = std::move(next);
        }
    return !polygon.empty();
}
void witnesses(const BoxTriangleManifold &m, avbd::float3 centre, avbd::quat q, avbd::float3 half,
               const Triangle &tri, float tolerance = 2e-5f) {
    require(!m.unresolved, "Box/triangle query unexpectedly unresolved");
    require(m.contacts.size() <= 4, "Box/triangle manifold exceeded its bound");
    for (const auto &c : m.contacts) {
        auto p = avbd::transform(centre, q, c.local_point), surface = avbd::float3{};
        float sum = 0;
        bool boundary = false;
        for (int i = 0; i < 3; ++i) {
            require(std::abs(c.local_point[i]) <= half[i] + tolerance, "Rigid witness left the box");
            boundary |= std::abs(std::abs(c.local_point[i]) - half[i]) < tolerance;
            require(c.surface.weights[i] >= -tolerance, "Surface witness has a negative weight");
            surface += tri[i] * c.surface.weights[i];
            sum += c.surface.weights[i];
        }
        require(boundary && c.rigid_feature, "Box witness has no boundary feature");
        require(std::abs(sum - 1) < tolerance && avbd::length(surface - c.surface.point) < tolerance,
                "Triangle witness does not reconstruct from barycentric weights");
        require(std::abs(avbd::length(c.normal) - 1) < tolerance, "Contact normal is not unit length");
        require(avbd::length(p - surface - c.normal * c.gap) < tolerance,
                "Contact witnesses do not reproduce the signed normal gap");
    }
}
void geometry() {
    Triangle floor = {avbd::float3{-5, -5, 0}, {5, -5, 0}, {0, 5, 0}};
    auto q = avbd::quat{0, 0, 0, 1};
    auto m = box_triangle({0, 0, .4f}, q, {.5f, .5f, .5f}, floor, 0);
    require(m.contacts.size() == 4, "Flat box needs four separated support points");
    witnesses(m, {0, 0, .4f}, q, {.5f, .5f, .5f}, floor);
    for (const auto &c : m.contacts)
        require(std::abs(c.gap + .1f) < 1e-6f && c.normal.z > .999f,
                "Flat-box penetration or normal is incorrect");
    auto separated = box_triangle({0, 0, .505f}, q, {.5f, .5f, .5f}, floor, .01f);
    require(separated.contacts.size() == 4, "Near separated box lost its contact manifold");
    witnesses(separated, {0, 0, .505f}, q, {.5f, .5f, .5f}, floor);
    require(box_triangle({0, 0, .52f}, q, {.5f, .5f, .5f}, floor, .01f).contacts.empty(),
            "Distant box generated proximity contacts");
    Triangle small = {avbd::float3{-.1f, -.1f, 0}, {.1f, -.1f, 0}, {0, .1f, 0}};
    m = box_triangle({0, 0, .4f}, q, {.5f, .5f, .5f}, small, 0);
    require(m.contacts.size() == 3, "Triangle contained under a box face lost its witnesses");
    witnesses(m, {0, 0, .4f}, q, {.5f, .5f, .5f}, small);
    for (const Triangle collapsed :
         {Triangle{avbd::float3{-.2f, 0, 0}, {.2f, 0, 0}, {0, 0, 0}}, Triangle{avbd::float3{}, {}, {}}}) {
        auto contact = box_triangle({}, q, {.5f, .5f, .3f}, collapsed, 0);
        require(!contact.contacts.empty(), "Temporarily collapsed triangle lost a box overlap");
        witnesses(contact, {}, q, {.5f, .5f, .3f}, collapsed);
    }
    require(box_triangle({}, {0, 0, 0, 0}, {.5f, .5f, .5f}, floor).unresolved,
            "Invalid box orientation was silently accepted");
    // This clipped support polygon has tied farthest-point coverage. Uniform
    // scaling must preserve its selected features, including submillimetre toys.
    const Triangle clipped = {avbd::float3{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}};
    const auto baseline = box_triangle({0, 0, .45f}, q, {.5f, .5f, .5f}, clipped, 0);
    require(baseline.contacts.size() == 4, "Clipped box needs a four-point manifold");
    for (float scale : {.0001f, .001f, .01f, .1f, 10.f, 100.f}) {
        Triangle scaled;
        for (int i = 0; i < 3; ++i)
            scaled[i] = clipped[i] * scale;
        const auto centre = avbd::float3{0, 0, .45f} * scale;
        const auto half = avbd::float3{.5f, .5f, .5f} * scale;
        const auto manifold = box_triangle(centre, q, half, scaled, 0);
        require(manifold.contacts.size() == baseline.contacts.size(), "Scaling changed manifold size");
        witnesses(manifold, centre, q, half, scaled, 2e-5f * scale);
        for (unsigned i = 0; i < manifold.contacts.size(); ++i) {
            require(manifold.contacts[i].rigid_feature == baseline.contacts[i].rigid_feature,
                    "Scaling changed a tied contact feature");
            require(avbd::length(manifold.contacts[i].local_point / scale -
                                 baseline.contacts[i].local_point) < 2e-5f,
                    "Scaling changed a tied contact witness");
        }
    }
    for (float scale : {.01f, 1.f, 100.f}) {
        auto rotation = avbd::normalize(avbd::quat{.2f, -.3f, .1f, 1});
        avbd::float3 offset{1, -2, 3};
        Triangle moved;
        for (int i = 0; i < 3; ++i)
            moved[i] = offset + avbd::rotate(rotation, floor[i] * scale);
        auto centre = offset + avbd::rotate(rotation, {0, 0, .4f * scale});
        auto half = avbd::float3{.5f, .5f, .5f} * scale;
        auto result = box_triangle(centre, rotation, half, moved, 0);
        require(!result.contacts.empty(), "Rotating/scaling both shapes lost an overlap");
        witnesses(result, centre, rotation, half, moved, 3e-5f * std::max(1.f, scale));
    }
    std::mt19937 random(742);
    std::uniform_real_distribution<float> coordinate(-2, 2);
    int overlaps = 0;
    for (int sample = 0; sample < 600; ++sample) {
        Triangle tri;
        for (auto &p : tri)
            p = {coordinate(random), coordinate(random), coordinate(random)};
        auto result = box_triangle({}, q, {.5f, .7f, .3f}, tri, 0);
        witnesses(result, {}, q, {.5f, .7f, .3f}, tri);
        bool overlap = clipped_overlap(tri, {.5f, .7f, .3f});
        overlaps += overlap;
        require(overlap == !result.contacts.empty(),
                "SAT manifold disagrees with independent polygon clipping");
    }
    require(overlaps > 100, "Random geometry fixture did not exercise enough intersections");
    std::cout << "Box/triangle clipping comparisons: " << overlaps << " intersections\n";
}
void fixed_surface() {
    WorldConfig config;
    config.damping = 0;
    config.iterations = 16;
    PhysicsWorld world(config);
    world.set_coupling_iterations(96);
    DeformableDesc sheet;
    sheet.collision = DeformableDesc::Collision::frictional_shapes;
    sheet.nodes = {{{-5, -5, 0}, {}, 0}, {{5, -5, 0}, {}, 0}, {{0, 5, 0}, {}, 0}};
    sheet.surface = {{0, 1, 2}};
    world.create_deformable(sheet);
    BodyDesc box;
    box.position = {0, 0, .6f};
    box.size = {1, 1, 1};
    auto body = world.create_body(box);
    std::uint64_t reused = 0;
    for (int step = 0; step < 360; ++step) {
        world.step();
        require(world.state(body).position.z > .48f, "Box fell through the fixed triangle");
        for (const auto &c : world.surface_contacts()) {
            require(c.rigid_feature != 0, "Box cache lacks rigid features");
            reused += c.age > 1;
        }
    }
    auto state = world.state(body);
    require(std::abs(state.position.z - .5f) < .003f && avbd::length(state.velocity) < .03f,
            "Box did not settle on the triangle");
    require(reused > 100, "Box feature history did not persist while resting");
    std::cout << "Resting box: z=" << state.position.z << " residual=" << world.coupling_error() << '\n';
    const auto original = world.surface_contacts();
    const auto time = world.time();
    world.reference_body(body).velocityLin.x = NAN;
    bool caught = false;
    try {
        world.step();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    const auto restored = world.surface_contacts();
    require(caught && world.time() == time && restored.size() == original.size(),
            "Failed box step changed its contact cache or clock");
    for (std::size_t i = 0; i < original.size(); ++i)
        require(restored[i].id == original[i].id && restored[i].rigid_feature == original[i].rigid_feature &&
                    restored[i].normal_force == original[i].normal_force,
                "Failed box step changed persistent feature history");
    world.reference_body(body).velocityLin = state.velocity;
    world.set_collision_filter(body, {1, 0, 0});
    require(world.surface_contacts().empty() && world.reference_solver().forces == nullptr,
            "Box filter edit retained excluded surface contacts");
}
struct Totals {
    avbd::float3 linear{}, angular{};
    float kinetic = 0;
};
Totals totals(const PhysicsWorld &world) {
    Totals result;
    for (auto id : world.bodies()) {
        auto b = world.state(id);
        if (b.mass == 0)
            continue;
        auto local = avbd::rotate(avbd::conjugate(b.rotation), b.angular_velocity);
        auto spin =
            avbd::rotate(b.rotation, {b.inertia.x * local.x, b.inertia.y * local.y, b.inertia.z * local.z});
        result.linear += b.velocity * b.mass;
        result.angular += avbd::cross(b.position, b.velocity * b.mass) + spin;
        result.kinetic += .5f * (b.mass * avbd::lengthSq(b.velocity) + avbd::dot(b.angular_velocity, spin));
    }
    for (auto id : world.deformables())
        for (const auto &n : world.deformable(id).nodes())
            if (n.inverse_mass > 0) {
                auto momentum = n.velocity / n.inverse_mass;
                result.linear += momentum;
                result.angular += avbd::cross(n.position, momentum);
                result.kinetic += .5f * avbd::dot(n.velocity, momentum);
            }
    return result;
}
float free_impact(double dt, float node_mass, bool elastic = false, bool anisotropic = false) {
    WorldConfig config;
    config.timestep = dt;
    config.gravity_z = config.damping = 0;
    config.iterations = 16;
    PhysicsWorld world(config);
    world.set_coupling_iterations(128);
    DeformableDesc sheet;
    sheet.collision = DeformableDesc::Collision::frictional_shapes;
    sheet.nodes = {{{-2, -2, 0}, {}, node_mass}, {{2, -2, 0}, {}, node_mass}, {{0, 2, 0}, {}, node_mass}};
    sheet.surface = {{0, 1, 2}};
    // Isolate the interface for refinement; separately exercise elastic edges.
    if (elastic)
        sheet.edges = {{0, 1}, {1, 2}, {2, 0}};
    sheet.edge_compliance = .0001f;
    auto mesh = world.create_deformable(sheet);
    BodyDesc box;
    box.position = {.2f, 0, .75f};
    if (anisotropic) {
        box.size = {1, .6f, .3f};
        box.density = 1 / (.6f * .3f); // Retain the 1 kg mass with unequal principal inertias.
    }
    box.velocity = {.6f, 0, -2};
    box.rotation = avbd::normalize(avbd::quat{0, .15f, 0, 1});
    auto body = world.create_body(box);
    const auto initial = totals(world);
    float max_linear = 0, max_angular = 0, max_kinetic = 0;
    int contacts = 0;
    for (int i = 0; i < int(.35 / dt); ++i) {
        world.step();
        auto current = totals(world);
        max_linear = std::max(max_linear, avbd::length(current.linear - initial.linear));
        max_angular = std::max(max_angular, avbd::length(current.angular - initial.angular));
        max_kinetic = std::max(max_kinetic, current.kinetic);
        contacts += world.surface_contact_count() > 0;
    }
    avbd::float3 reaction{};
    for (const auto &node : world.deformable(mesh).nodes())
        reaction += node.velocity / node.inverse_mass;
    require(contacts > 0 && reaction.z < -.05f && world.state(body).velocity.z > -1.95f,
            "Box/surface impact failed to react on both participants");
    require(avbd::length(world.state(body).angular_velocity) > .01f,
            "Off-centre normal contact failed to rotate the box");
    std::cout << "Free box mass " << node_mass << " dt " << dt << " linear " << max_linear << " angular "
              << max_angular << " kinetic ratio " << max_kinetic / initial.kinetic << '\n';
    require(max_linear < .002f && max_angular < .005f, "Box/surface exchange lost momentum");
    require(max_kinetic < initial.kinetic * 1.01f, "Box/surface exchange generated excessive kinetic energy");
    return max_angular;
}
void friction() {
    float speeds[2]{};
    for (int enabled = 0; enabled < 2; ++enabled) {
        WorldConfig config;
        config.damping = 0;
        config.timestep = 1. / 240;
        PhysicsWorld world(config);
        world.set_coupling_iterations(96);
        DeformableDesc sheet;
        sheet.collision = DeformableDesc::Collision::frictional_shapes;
        sheet.friction = enabled;
        sheet.nodes = {{{-5, -5, 0}, {}, 0}, {{5, -5, 0}, {}, 0}, {{0, 5, 0}, {}, 0}};
        sheet.surface = {{0, 1, 2}};
        world.create_deformable(sheet);
        BodyDesc box;
        box.position.z = .5f;
        box.velocity.x = 1;
        box.friction = enabled;
        auto body = world.create_body(box);
        for (int i = 0; i < 120; ++i) {
            world.step();
            for (const auto &c : world.surface_contacts())
                require(avbd::length(c.tangential_force) <= enabled * c.normal_force + 1e-5f,
                        "Box contact exceeded its Coulomb force disk");
        }
        speeds[enabled] = std::abs(world.state(body).velocity.x);
    }
    require(speeds[0] > .98f && speeds[1] < .2f,
            "Box friction failed to distinguish free sliding and stopping");
}
void rollback() {
    WorldConfig config;
    config.max_step_halvings = 0;
    config.max_interface_residual = 1e-12f;
    PhysicsWorld world(config);
    world.set_coupling_iterations(1);
    DeformableDesc sheet;
    sheet.collision = DeformableDesc::Collision::frictional_shapes;
    sheet.nodes = {{{-5, -5, 0}, {}, 1}, {{5, -5, 0}, {}, 1}, {{0, 5, 0}, {}, 1}};
    sheet.surface = {{0, 1, 2}};
    world.create_deformable(sheet);
    BodyDesc box;
    box.position.z = .49f;
    auto body = world.create_body(box);
    auto before = world.state(body);
    bool caught = false;
    try {
        world.step();
    } catch (const StepRejected &) {
        caught = true;
    }
    require(caught && world.surface_contacts().empty() && world.reference_solver().forces == nullptr,
            "Rejected box manifold retained newly generated contacts");
    require(avbd::lengthSq(world.state(body).position - before.position) == 0 && world.time() == 0,
            "Rejected box manifold changed accepted pose/time");
}
void sling_load() {
    WorldConfig config;
    config.damping = .8f;
    PhysicsWorld loaded(config), empty(config);
    loaded.set_coupling_iterations(96);
    empty.set_coupling_iterations(96);
    auto sling = scenes::elastic_sling(loaded), control = scenes::elastic_sling(empty);
    loaded.remove_body(sling.ball);
    empty.remove_body(control.ball);
    BodyDesc box;
    box.size = {.4f, .4f, .4f};
    box.density = 6;
    box.position = {0, 0, 3.2f};
    box.rotation = avbd::normalize(avbd::quat{.08f, .12f, .05f, 1});
    auto body = loaded.create_body(box);
    float response = 0, minimum = box.position.z;
    std::size_t contact_steps = 0;
    for (int i = 0; i < 600; ++i) {
        loaded.step();
        empty.step();
        minimum = std::min(minimum, loaded.state(body).position.z);
        response = std::max(response, avbd::length(loaded.state(sling.supports[0]).position -
                                                   empty.state(control.supports[0]).position));
        contact_steps += loaded.surface_contact_count() > 0;
        require(loaded.state(body).position.z > 1, "Sling did not retain the dropped block");
    }
    require(contact_steps > 100 && response > .01f, "Block load failed to reach the moving sling supports");
    std::cout << "Sling block minimum z " << minimum << " support response " << response << '\n';
}
} // namespace
int main() {
    geometry();
    fixed_surface();
    const float coarse = free_impact(1. / 120, 1), fine = free_impact(1. / 240, 1);
    const float finer = free_impact(1. / 480, 1);
    require(fine < coarse * .85f && finer < fine * .85f,
            "Isolated box interface angular residual did not improve under timestep refinement");
    free_impact(1. / 240, 1, true);
    free_impact(1. / 240, .1f);
    free_impact(1. / 240, 10);
    free_impact(1. / 240, 1, false, true);
    free_impact(1. / 240, 1, true, true);
    friction();
    rollback();
    sling_load();
    std::cout << "Box/surface checks passed\n";
}
